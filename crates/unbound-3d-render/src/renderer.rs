//! 核心 Vulkan 1.3 PBR 渲染器（[`PbrRenderer`]）：
//! - 前置单向主光阴影贴图 Pass（按 [`RenderQualityTier`] 控制 0 / 1024² / 2048² 与 PCF 软阴影）；
//! - 内部线性 HDR（`R16G16B16A16_SFLOAT`）+ 4x MSAA（不支持时回退 1x）+ `D32_SFLOAT` Reverse-Z 深度缓冲（清屏 `0.0`、`GREATER_OR_EQUAL`）；
//! - 全套 11 种 [`DebugShadingMode`] 调试着色模式 + 单槽 `MatCap`；
//! - 动态光栅化状态（[`CullMode`] + [`FrontFace`]）；
//! - Y-Up / Z-Up 世界地面网格与 AABB 包围盒框线叠加；
//! - 独立 ACES Filmic Tonemap + `linear_to_srgb()` 全屏后处理 Pass。

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{
    Aabb, AlphaMode, CameraProjection, CameraState, CullMode, DebugShadingMode, EnvironmentSource,
    FrameVertexUpdate, FrontFace, LightingConfig, MeshData, PbrMaterial, RenderQualityTier,
};

use crate::error::{RenderError, RenderResult};
use crate::helpers::{
    GroundGridConfig, LineVertex, UpAxis, append_aabb_wireframe, append_ground_grid,
};
use crate::ibl::ProceduralIblResources;
use crate::math::{Mat4, camera_view_proj, look_at_rh, mul_mat4, normalize3, orthographic_rh_zo};
use crate::mesh_gpu::GpuMesh;
use crate::texture::{TextureRgba8, TextureStore};
use crate::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    create_shader_module, submit_one_time,
};

const PBR_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.vert.spv"));
const PBR_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.frag.spv"));
const SHADOW_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shadow.vert.spv"));
const LINE_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line.vert.spv"));
const LINE_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line.frag.spv"));
const TONEMAP_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.vert.spv"));
const TONEMAP_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.frag.spv"));

/// 每帧渲染输入参数。
#[derive(Debug, Clone)]
pub struct RenderPassInput {
    /// 当前帧相机状态快照。
    pub camera: CameraState,
    /// 当前帧光照、环境与曝光配置。
    pub lighting: LightingConfig,
    /// 渲染画质档位（控制阴影开关、阴影分辨率与默认抗锯齿档位）。
    pub quality_tier: RenderQualityTier,
    /// 是否允许渲染主光阴影贴图（与 `quality_tier` 共同决定实际阴影状态）。
    pub shadows_enabled: bool,
    /// 当前调试着色模式（全 11 种诊断模式 + `MatCap`）。
    pub debug_mode: DebugShadingMode,
    /// 动态面剔除模式（材质 `double_sided = true` 时强制不剔除）。
    pub cull_mode: CullMode,
    /// 动态正面绕序约定。
    pub front_face: FrontFace,
    /// 单槽 `MatCap` 纹理逻辑 ID（`None` 时使用内置程序化陶瓷球面 MatCap）。
    pub matcap_texture_id: Option<u32>,
    /// 是否叠加世界坐标地面网格。
    pub show_ground_grid: bool,
    /// 是否叠加模型 AABB 包围盒框线。
    pub show_aabb_bounds: bool,
    /// 地面网格对齐的世界坐标系上轴（Y-Up 或 Z-Up）。
    pub up_axis: UpAxis,
    /// 地面网格沿上轴的高程坐标。
    pub ground_elevation: f32,
    /// HDR 离屏背景清屏颜色（线性 RGBA）。
    pub clear_color: [f32; 4],
    /// 最终输出目标宽度（像素）。
    pub target_width: u32,
    /// 最终输出目标高度（像素）。
    pub target_height: u32,
    /// 动态渲染分辨率缩放系数（范围 `[0.25, 2.0]`）。
    pub render_scale: f32,
    /// 期望的 MSAA 采样数（`1` 或 `4`，不支持 4x 时自动回退 `1`）。
    pub requested_msaa: u32,
    /// 可选全局 PBR 粗糙度调试覆盖（`None` 保留网格原生材质；`Some(r)` 钳制至 `[0.04, 1.0]`）。
    pub roughness_override: Option<f32>,
    /// 可选全局 PBR 金属度调试覆盖（`None` 保留网格原生材质；`Some(m)` 钳制至 `[0.0, 1.0]`）。
    pub metallic_override: Option<f32>,
    /// 线框着色颜色（线性 RGBA，用于 `Wireframe` 与 `SolidWithWireframe` 模式）。
    pub wireframe_color: [f32; 4],
    /// 线框叠加不透明度（`0.0..=1.0`，与 `wireframe_color[3]` 相乘生效）。
    pub wireframe_opacity: f32,
}

impl RenderPassInput {
    /// 创建给定输出分辨率的默认渲染输入（`Studio` 档位、4x MSAA、`render_scale = 1.0`）。
    #[must_use]
    pub fn new(target_width: u32, target_height: u32) -> Self {
        Self {
            camera: CameraState::default(),
            lighting: LightingConfig::default(),
            quality_tier: RenderQualityTier::Studio,
            shadows_enabled: true,
            debug_mode: DebugShadingMode::SolidLit,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            matcap_texture_id: None,
            show_ground_grid: false,
            show_aabb_bounds: false,
            up_axis: UpAxis::YUp,
            ground_elevation: 0.0,
            clear_color: [0.02, 0.02, 0.03, 1.0],
            target_width,
            target_height,
            render_scale: 1.0,
            requested_msaa: 4,
            roughness_override: None,
            metallic_override: None,
            wireframe_color: [0.10, 0.85, 0.95, 1.0],
            wireframe_opacity: 0.75,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos_exposure: [f32; 4],
    light_dir_intensity: [f32; 4],
    light_color_env_intensity: [f32; 4],
    env_params: [f32; 4],
    shadow_params: [f32; 4],
    debug_params: [f32; 4],
    wireframe_color_opacity: [f32; 4],
    material_override_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MaterialUniform {
    base_color: [f32; 4],
    emissive_strength: [f32; 4],
    pbr_params: [f32; 4],
    alpha_flags: [f32; 4],
    extra_flags: [f32; 4],
}

struct HdrTargets {
    width: u32,
    height: u32,
    samples: vk::SampleCountFlags,
    msaa_color: Option<GpuImage>,
    resolved_color: GpuImage,
    depth: GpuImage,
}

impl HdrTargets {
    fn create(
        ctx: &DeviceContext,
        width: u32,
        height: u32,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<Self> {
        let msaa_color = if samples != vk::SampleCountFlags::TYPE_1 {
            Some(GpuImage::new(
                ctx,
                ImageDesc {
                    width,
                    height,
                    mip_levels: 1,
                    array_layers: 1,
                    samples,
                    format: vk::Format::R16G16B16A16_SFLOAT,
                    usage: vk::ImageUsageFlags::COLOR_ATTACHMENT,
                    view_type: vk::ImageViewType::TYPE_2D,
                    flags: vk::ImageCreateFlags::empty(),
                    aspect: vk::ImageAspectFlags::COLOR,
                },
            )?)
        } else {
            None
        };

        let resolved_color = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R16G16B16A16_SFLOAT,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;

        let depth = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples,
                format: vk::Format::D32_SFLOAT,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::DEPTH,
            },
        )?;

        Ok(Self {
            width,
            height,
            samples,
            msaa_color,
            resolved_color,
            depth,
        })
    }

    fn vram_bytes(&self) -> u64 {
        let msaa = self.msaa_color.as_ref().map_or(0, |img| img.size);
        msaa + self.resolved_color.size + self.depth.size
    }

    fn destroy(&mut self, device: &ash::Device) {
        if let Some(mut img) = self.msaa_color.take() {
            img.destroy(device);
        }
        self.resolved_color.destroy(device);
        self.depth.destroy(device);
    }
}

struct ShadowTarget {
    resolution: u32,
    depth: GpuImage,
    initialized: bool,
}

impl ShadowTarget {
    fn create(ctx: &DeviceContext, resolution: u32) -> RenderResult<Self> {
        let dim = resolution.max(1);
        let depth = GpuImage::new(
            ctx,
            ImageDesc {
                width: dim,
                height: dim,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::D32_SFLOAT,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::DEPTH,
            },
        )?;
        Ok(Self {
            resolution: dim,
            depth,
            initialized: false,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        self.depth.destroy(device);
    }
}

#[derive(Clone, Copy)]
struct PbrPipelineSpec {
    samples: vk::SampleCountFlags,
    topology: vk::PrimitiveTopology,
    polygon_mode: vk::PolygonMode,
    depth_test: bool,
    depth_write: bool,
    depth_bias: bool,
    blend_mode: BlendMode,
}

#[derive(Clone, Copy)]
enum BlendMode {
    Opaque,
    Alpha,
    Additive,
}

struct PbrPipelineSet {
    samples: vk::SampleCountFlags,
    opaque_fill: vk::Pipeline,
    blend_fill: vk::Pipeline,
    wireframe: vk::Pipeline,
    point_cloud: vk::Pipeline,
    overdraw: vk::Pipeline,
    line_overlay: vk::Pipeline,
}

impl PbrPipelineSet {
    #[allow(clippy::too_many_arguments)]
    fn create(
        ctx: &DeviceContext,
        pbr_layout: vk::PipelineLayout,
        line_layout: vk::PipelineLayout,
        pbr_vert: vk::ShaderModule,
        pbr_frag: vk::ShaderModule,
        line_vert: vk::ShaderModule,
        line_frag: vk::ShaderModule,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<Self> {
        let device = &ctx.device;
        let wire_mode = if ctx.device_features.fill_mode_non_solid == vk::TRUE {
            vk::PolygonMode::LINE
        } else {
            vk::PolygonMode::FILL
        };

        let opaque_fill = build_pbr_pipeline(
            device,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            PbrPipelineSpec {
                samples,
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                polygon_mode: vk::PolygonMode::FILL,
                depth_test: true,
                depth_write: true,
                depth_bias: false,
                blend_mode: BlendMode::Opaque,
            },
        )?;
        let blend_fill = build_pbr_pipeline(
            device,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            PbrPipelineSpec {
                samples,
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                polygon_mode: vk::PolygonMode::FILL,
                depth_test: true,
                depth_write: false,
                depth_bias: false,
                blend_mode: BlendMode::Alpha,
            },
        )?;
        let wireframe = build_pbr_pipeline(
            device,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            PbrPipelineSpec {
                samples,
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                polygon_mode: wire_mode,
                depth_test: true,
                depth_write: false,
                depth_bias: true,
                blend_mode: BlendMode::Alpha,
            },
        )?;
        let point_cloud = build_pbr_pipeline(
            device,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            PbrPipelineSpec {
                samples,
                topology: vk::PrimitiveTopology::POINT_LIST,
                polygon_mode: vk::PolygonMode::FILL,
                depth_test: true,
                depth_write: true,
                depth_bias: false,
                blend_mode: BlendMode::Opaque,
            },
        )?;
        let overdraw = build_pbr_pipeline(
            device,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            PbrPipelineSpec {
                samples,
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                polygon_mode: vk::PolygonMode::FILL,
                depth_test: false,
                depth_write: false,
                depth_bias: false,
                blend_mode: BlendMode::Additive,
            },
        )?;
        let line_overlay = build_line_pipeline(device, line_layout, line_vert, line_frag, samples)?;

        Ok(Self {
            samples,
            opaque_fill,
            blend_fill,
            wireframe,
            point_cloud,
            overdraw,
            line_overlay,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for p in [
                &mut self.opaque_fill,
                &mut self.blend_fill,
                &mut self.wireframe,
                &mut self.point_cloud,
                &mut self.overdraw,
                &mut self.line_overlay,
            ] {
                if *p != vk::Pipeline::null() {
                    device.destroy_pipeline(*p, None);
                    *p = vk::Pipeline::null();
                }
            }
        }
    }
}

struct MaterialGpuTable {
    pool: vk::DescriptorPool,
    ubo_buffer: GpuBuffer,
    sets: Vec<vk::DescriptorSet>,
}

impl MaterialGpuTable {
    fn destroy(&mut self, device: &ash::Device) {
        if self.pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.pool, None) };
            self.pool = vk::DescriptorPool::null();
        }
        self.sets.clear();
        self.ubo_buffer.destroy(device);
    }
}

enum RetiredGpuResource {
    Buffer(GpuBuffer),
    Image(GpuImage),
    Mesh(GpuMesh),
    MaterialTable(MaterialGpuTable),
    HdrTargets(HdrTargets),
    ShadowTarget(ShadowTarget),
    PbrPipelines(PbrPipelineSet),
}

impl RetiredGpuResource {
    fn destroy(&mut self, device: &ash::Device) {
        match self {
            Self::Buffer(b) => b.destroy(device),
            Self::Image(img) => img.destroy(device),
            Self::Mesh(m) => m.destroy(device),
            Self::MaterialTable(t) => t.destroy(device),
            Self::HdrTargets(h) => h.destroy(device),
            Self::ShadowTarget(s) => s.destroy(device),
            Self::PbrPipelines(p) => p.destroy(device),
        }
    }
}

type TonemapPipelineKey = (vk::Format, vk::Format, vk::SampleCountFlags);

/// 独立或宿主可嵌入的 Vulkan 1.3 PBR 渲染器。
pub struct PbrRenderer {
    ctx: DeviceContext,
    upload_pool: vk::CommandPool,
    ibl: ProceduralIblResources,
    textures: TextureStore,
    mesh: Option<GpuMesh>,
    hdr_targets: Option<HdrTargets>,
    hdr_sampler: vk::Sampler,

    shadow_target: ShadowTarget,
    shadow_sampler: vk::Sampler,
    shadow_active_resolution: u32,
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,

    line_pipeline_layout: vk::PipelineLayout,
    line_vert_module: vk::ShaderModule,
    line_frag_module: vk::ShaderModule,
    line_vbo: Option<GpuBuffer>,

    frame_ubo: GpuBuffer,
    static_pool: vk::DescriptorPool,
    frame_set_layout: vk::DescriptorSetLayout,
    frame_set: vk::DescriptorSet,
    material_set_layout: vk::DescriptorSetLayout,
    tonemap_set_layout: vk::DescriptorSetLayout,
    tonemap_set: vk::DescriptorSet,
    bound_matcap_id: Option<u32>,

    pbr_pipeline_layout: vk::PipelineLayout,
    pbr_vert_module: vk::ShaderModule,
    pbr_frag_module: vk::ShaderModule,
    pbr_pipelines: Option<PbrPipelineSet>,

    tonemap_pipeline_layout: vk::PipelineLayout,
    tonemap_pipeline: vk::Pipeline,
    tonemap_pipelines: Vec<(TonemapPipelineKey, vk::Pipeline)>,

    material_table: Option<MaterialGpuTable>,
    materials_dirty: bool,
    current_generation: u64,
    retired: Vec<(u64, RetiredGpuResource)>,
    destroyed: bool,
}

impl PbrRenderer {
    /// 使用无头或自持队列的 [`DeviceContext`] 构造 PBR 渲染器。
    pub fn new(ctx: DeviceContext, output_format: vk::Format) -> RenderResult<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.graphics_queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let upload_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };
        Self::new_internal(ctx, upload_pool, output_format, &mut |ctx_ref, record| {
            submit_one_time(ctx_ref, upload_pool, |cmd| {
                record(cmd);
                Ok(())
            })
        })
    }

    /// 通过外部加锁一次性命令提交器构造 PBR 渲染器（供宿主集成零队列冲突调用）。
    pub fn new_with_submit<F>(
        ctx: DeviceContext,
        output_format: vk::Format,
        submit: &mut F,
    ) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        Self::new_internal(
            ctx,
            vk::CommandPool::null(),
            output_format,
            &mut |_c, record| submit(record),
        )
    }

    fn new_internal<F>(
        ctx: DeviceContext,
        upload_pool: vk::CommandPool,
        output_format: vk::Format,
        submit: &mut F,
    ) -> RenderResult<Self>
    where
        F: FnMut(&DeviceContext, &mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        let ibl =
            ProceduralIblResources::create_with_submit(&ctx, &mut |record| submit(&ctx, record))?;
        let textures = TextureStore::create_with_submit(&ctx, &mut |record| submit(&ctx, record))?;

        let frame_ubo = GpuBuffer::new(
            &ctx,
            core::mem::size_of::<FrameUniform>() as vk::DeviceSize,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let hdr_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        let hdr_sampler = unsafe { ctx.device.create_sampler(&hdr_sampler_info, None)? };

        let shadow_sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE);
        let shadow_sampler = unsafe { ctx.device.create_sampler(&shadow_sampler_info, None)? };
        let shadow_target = ShadowTarget::create(&ctx, 1)?;

        let frame_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let frame_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&frame_bindings),
                None,
            )?
        };

        let material_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let material_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&material_bindings),
                None,
            )?
        };

        let tonemap_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let tonemap_set_layout = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&tonemap_bindings),
                None,
            )?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(2),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(6),
        ];
        let static_pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(2)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let set_layouts = [frame_set_layout, tonemap_set_layout];
        let static_sets = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(static_pool)
                    .set_layouts(&set_layouts),
            )?
        };
        let frame_set = static_sets[0];
        let tonemap_set = static_sets[1];

        let (matcap_view, matcap_sampler) = textures.resolve_matcap(None);
        write_frame_descriptor_set(
            &ctx.device,
            frame_set,
            frame_ubo.buffer,
            &ibl,
            shadow_target.depth.view,
            shadow_sampler,
            matcap_view,
            matcap_sampler,
        );

        let pbr_push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(core::mem::size_of::<u32>() as u32);
        let pbr_layouts = [frame_set_layout, material_set_layout];
        let pbr_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&pbr_layouts)
                    .push_constant_ranges(std::slice::from_ref(&pbr_push_range)),
                None,
            )?
        };
        let pbr_vert_module = create_shader_module(&ctx.device, PBR_VERT_SPV)?;
        let pbr_frag_module = create_shader_module(&ctx.device, PBR_FRAG_SPV)?;

        let shadow_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&frame_set_layout)),
                None,
            )?
        };
        let shadow_pipeline = build_shadow_pipeline(&ctx.device, shadow_pipeline_layout)?;

        let line_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&frame_set_layout)),
                None,
            )?
        };
        let line_vert_module = create_shader_module(&ctx.device, LINE_VERT_SPV)?;
        let line_frag_module = create_shader_module(&ctx.device, LINE_FRAG_SPV)?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(core::mem::size_of::<f32>() as u32);
        let tonemap_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&tonemap_set_layout))
                    .push_constant_ranges(std::slice::from_ref(&push_range)),
                None,
            )?
        };
        let tonemap_pipeline = build_tonemap_pipeline(
            &ctx.device,
            tonemap_pipeline_layout,
            output_format,
            vk::Format::UNDEFINED,
            vk::SampleCountFlags::TYPE_1,
        )?;

        Ok(Self {
            ctx,
            upload_pool,
            ibl,
            textures,
            mesh: None,
            hdr_targets: None,
            hdr_sampler,
            shadow_target,
            shadow_sampler,
            shadow_active_resolution: 0,
            shadow_pipeline_layout,
            shadow_pipeline,
            line_pipeline_layout,
            line_vert_module,
            line_frag_module,
            line_vbo: None,
            frame_ubo,
            static_pool,
            frame_set_layout,
            frame_set,
            material_set_layout,
            tonemap_set_layout,
            tonemap_set,
            bound_matcap_id: None,
            pbr_pipeline_layout,
            pbr_vert_module,
            pbr_frag_module,
            pbr_pipelines: None,
            tonemap_pipeline_layout,
            tonemap_pipeline,
            tonemap_pipelines: Vec::new(),
            material_table: None,
            materials_dirty: false,
            current_generation: 0,
            retired: Vec::new(),
            destroyed: false,
        })
    }

    /// 推进宿主帧代数并安全回收 GPU 已执行完毕的延迟销毁资源。
    pub fn set_frame_generation(&mut self, current_generation: u64, completed_generation: u64) {
        self.current_generation = current_generation;
        let device = &self.ctx.device;
        let mut idx = 0;
        while idx < self.retired.len() {
            if self.retired[idx].0 <= completed_generation {
                let (_, mut res) = self.retired.swap_remove(idx);
                res.destroy(device);
            } else {
                idx += 1;
            }
        }
    }

    fn retire_or_destroy(&mut self, mut resource: RetiredGpuResource) {
        if self.upload_pool == vk::CommandPool::null() {
            self.retired.push((self.current_generation, resource));
        } else {
            resource.destroy(&self.ctx.device);
        }
    }

    /// 上传或更新指定逻辑 ID 的 RGBA8 纹理（可用于 PBR 贴图槽或单槽 `MatCap`）。
    pub fn upload_texture(&mut self, texture_id: u32, tex: &TextureRgba8) -> RenderResult<()> {
        self.textures
            .upload_rgba8(&self.ctx, self.upload_pool, texture_id, tex)?;
        self.materials_dirty = true;
        if self.bound_matcap_id == Some(texture_id) {
            self.refresh_matcap_binding(self.bound_matcap_id);
        }
        Ok(())
    }

    /// 通过外部加锁一次性命令提交器上传或更新 RGBA8 纹理（适用于宿主 `on_attach` 阶段）。
    pub fn upload_texture_with_submit<F>(
        &mut self,
        texture_id: u32,
        tex: &TextureRgba8,
        submit: &mut F,
    ) -> RenderResult<()>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        self.textures
            .upload_rgba8_with_submit(&self.ctx, submit, texture_id, tex)?;
        self.materials_dirty = true;
        if self.bound_matcap_id == Some(texture_id) {
            self.refresh_matcap_binding(self.bound_matcap_id);
        }
        Ok(())
    }

    /// 在已有帧命令缓冲上录制 RGBA8 纹理上传，暂存缓冲与被替换旧纹理交由帧代数延迟回收。
    pub fn upload_texture_on_cmd(
        &mut self,
        cmd: vk::CommandBuffer,
        texture_id: u32,
        tex: &TextureRgba8,
    ) -> RenderResult<()> {
        let (staging, old_img) = self
            .textures
            .upload_rgba8_on_cmd(&self.ctx, cmd, texture_id, tex)?;
        self.retired
            .push((self.current_generation, RetiredGpuResource::Buffer(staging)));
        if let Some(old) = old_img {
            self.retire_or_destroy(RetiredGpuResource::Image(old));
        }
        self.materials_dirty = true;
        if self.bound_matcap_id == Some(texture_id) {
            self.refresh_matcap_binding(self.bound_matcap_id);
        }
        Ok(())
    }

    /// 上传网格数据（初始化持久化 IBO 与多帧 `vbo_ring`）。
    pub fn upload_mesh(&mut self, mesh: MeshData) -> RenderResult<()> {
        let gpu_mesh = GpuMesh::upload(&self.ctx, mesh)?;
        if let Some(old) = self.mesh.replace(gpu_mesh) {
            self.retire_or_destroy(RetiredGpuResource::Mesh(old));
        }
        self.materials_dirty = true;
        Ok(())
    }

    /// 清空当前已上传的网格。
    pub fn clear_mesh(&mut self) {
        if let Some(old) = self.mesh.take() {
            self.retire_or_destroy(RetiredGpuResource::Mesh(old));
        }
        self.materials_dirty = true;
    }

    /// 帧间动画顶点热更新：轮转 `vbo_ring` 槽位并写入新顶点，零重建 IBO。
    pub fn update_frame_vertices(&mut self, update: &FrameVertexUpdate) -> RenderResult<usize> {
        let mesh = self
            .mesh
            .as_mut()
            .ok_or_else(|| RenderError::InvalidInput("no mesh uploaded".to_owned()))?;
        mesh.update_frame_vertices(&self.ctx.device, update)
    }

    /// 返回 `(ibo_rebuild_count, vbo_hot_update_count, active_vbo_slot)` 诊断信息。
    #[must_use]
    pub fn mesh_ring_stats(&self) -> Option<(u64, u64, usize)> {
        self.mesh.as_ref().map(|m| {
            (
                m.ibo_rebuild_count(),
                m.vbo_hot_update_count(),
                m.active_vbo_slot(),
            )
        })
    }

    /// 返回当前实际生效的 HDR MSAA 采样数（`1` 或 `4`）。
    #[must_use]
    pub fn effective_msaa_samples(&self) -> u32 {
        match self.hdr_targets.as_ref().map(|t| t.samples) {
            Some(vk::SampleCountFlags::TYPE_4) => 4,
            _ => 1,
        }
    }

    /// 返回当前内部 HDR 渲染缓冲的实际分辨率 `(width, height)`。
    #[must_use]
    pub fn hdr_extent(&self) -> Option<(u32, u32)> {
        self.hdr_targets.as_ref().map(|t| (t.width, t.height))
    }

    /// 返回最近一帧实际生效的主光阴影贴图分辨率（关闭时为 `0`，`Studio` 为 `1024`，`Ultra` 为 `2048`）。
    #[must_use]
    pub const fn shadow_map_resolution(&self) -> u32 {
        self.shadow_active_resolution
    }

    /// 录制前置主光阴影深度 Pass + 离屏线性 HDR PBR/调试/辅助几何 Pass（供宿主 `pre_render` 或无头管线调用）。
    pub fn pre_render(
        &mut self,
        cmd: vk::CommandBuffer,
        input: &RenderPassInput,
    ) -> RenderResult<()> {
        if input.target_width == 0 || input.target_height == 0 {
            return Err(RenderError::InvalidInput(
                "render target dimensions must be non-zero".to_owned(),
            ));
        }

        let scale = input.render_scale.clamp(0.25, 2.0);
        let hdr_w = ((input.target_width as f32) * scale).round().max(1.0) as u32;
        let hdr_h = ((input.target_height as f32) * scale).round().max(1.0) as u32;
        let samples = self.ctx.resolve_msaa_samples(input.requested_msaa);

        let shadow_cfg = input.quality_tier.shadow_settings();
        let shadow_active =
            input.shadows_enabled && shadow_cfg.enabled && shadow_cfg.resolution > 0;
        let desired_shadow_res = if shadow_active {
            shadow_cfg.resolution
        } else {
            1
        };
        self.shadow_active_resolution = if shadow_active {
            shadow_cfg.resolution
        } else {
            0
        };

        self.ensure_hdr_targets(hdr_w, hdr_h, samples)?;
        self.ensure_shadow_target(desired_shadow_res)?;
        self.ensure_pbr_pipelines(samples)?;
        if self.bound_matcap_id != input.matcap_texture_id {
            self.refresh_matcap_binding(input.matcap_texture_id);
        }
        if self.materials_dirty {
            self.rebuild_material_table()?;
            self.materials_dirty = false;
        }

        // 准备辅助几何线段顶点（地面网格 + AABB 框线）。
        let line_vertices = self.collect_helper_lines(input);
        let line_vertex_count = line_vertices.len() as u32;
        if !line_vertices.is_empty() {
            self.upload_line_vertices(&line_vertices)?;
        }

        // 更新 FrameUniform。
        let aspect = (hdr_w as f32) / (hdr_h as f32);
        let view = look_at_rh(input.camera.position, input.camera.target, input.camera.up);
        let view_proj = camera_view_proj(&input.camera, aspect);
        let light_dir = normalize3(input.lighting.key_light_direction, [0.55, 0.78, 0.55]);
        let scene_aabb = self
            .mesh
            .as_ref()
            .and_then(GpuMesh::bounds)
            .unwrap_or_else(|| Aabb::new([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]));
        let light_view_proj = compute_light_view_proj(scene_aabb, light_dir);

        let (env_intensity, env_rotation) = match input.lighting.environment {
            EnvironmentSource::ProceduralStudio {
                intensity,
                rotation_rad,
            }
            | EnvironmentSource::ExternalCubemap {
                intensity,
                rotation_rad,
                ..
            } => (intensity, rotation_rad),
        };
        let is_ortho = matches!(
            input.camera.projection,
            CameraProjection::Orthographic { .. }
        );
        let point_size = if self.ctx.device_features.large_points == vk::TRUE {
            4.0
        } else {
            1.0
        };
        let normal_bias = compute_shadow_normal_bias(scene_aabb);
        let texel_step = if shadow_active {
            shadow_cfg.pcf_radius / (shadow_cfg.resolution as f32)
        } else {
            0.0
        };

        let sanitize_unit = |v: f32, fallback: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                fallback
            }
        };
        let wire_opacity = sanitize_unit(input.wireframe_opacity, 1.0);
        let wire_alpha = sanitize_unit(input.wireframe_color[3], 1.0) * wire_opacity;
        let wireframe_color_opacity = [
            sanitize_unit(input.wireframe_color[0], 0.10),
            sanitize_unit(input.wireframe_color[1], 0.85),
            sanitize_unit(input.wireframe_color[2], 0.95),
            wire_alpha,
        ];
        let roughness_override = input
            .roughness_override
            .filter(|v| v.is_finite())
            .map_or(-1.0, |v| v.clamp(0.04, 1.0));
        let metallic_override = input
            .metallic_override
            .filter(|v| v.is_finite())
            .map_or(-1.0, |v| v.clamp(0.0, 1.0));

        let frame_ubo_data = FrameUniform {
            view_proj,
            view,
            light_view_proj,
            camera_pos_exposure: [
                input.camera.position[0],
                input.camera.position[1],
                input.camera.position[2],
                input.lighting.exposure,
            ],
            light_dir_intensity: [
                light_dir[0],
                light_dir[1],
                light_dir[2],
                input.lighting.key_light_intensity,
            ],
            light_color_env_intensity: [
                input.lighting.key_light_color[0],
                input.lighting.key_light_color[1],
                input.lighting.key_light_color[2],
                env_intensity,
            ],
            env_params: [
                env_rotation,
                input.debug_mode.shader_mode_id() as f32,
                input.camera.near,
                input.camera.far,
            ],
            shadow_params: [
                if shadow_active { 1.0 } else { 0.0 },
                texel_step,
                shadow_cfg.depth_bias,
                normal_bias,
            ],
            debug_params: [point_size, 0.0, if is_ortho { 1.0 } else { 0.0 }, 0.0],
            wireframe_color_opacity,
            material_override_params: [roughness_override, metallic_override, 0.0, 0.0],
        };
        self.frame_ubo
            .write_bytes(&self.ctx.device, bytemuck::bytes_of(&frame_ubo_data))?;

        // Pass 1：前置单向主光阴影深度 Pass（或初始化 1x1 占位深度贴图）。
        self.record_shadow_pass(cmd, shadow_active);

        // Pass 2：主线性 HDR PBR / 调试着色 / 辅助线框 Pass。
        let targets = self.hdr_targets.as_ref().expect("hdr targets ensured");
        let pipelines = self.pbr_pipelines.as_ref().expect("pbr pipelines ensured");

        if let Some(msaa) = &targets.msaa_color {
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: msaa.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
        }
        cmd_transition_image(
            &self.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: targets.resolved_color.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                src_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        cmd_transition_image(
            &self.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: targets.depth.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        let clear_color = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: input.clear_color,
            },
        };
        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            },
        };

        let color_attachment = if let Some(msaa) = &targets.msaa_color {
            vk::RenderingAttachmentInfo::default()
                .image_view(msaa.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(targets.resolved_color.view)
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .clear_value(clear_color)
        } else {
            vk::RenderingAttachmentInfo::default()
                .image_view(targets.resolved_color.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_color)
        };

        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(targets.depth.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(clear_depth);

        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: targets.width,
                height: targets.height,
            },
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment))
            .depth_attachment(&depth_attachment);

        unsafe {
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            // 负视口高度：世界 +Y 朝向图像顶部且保持逆时针正面绕序。
            let viewport = vk::Viewport {
                x: 0.0,
                y: targets.height as f32,
                width: targets.width as f32,
                height: -(targets.height as f32),
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);

            if let (Some(mesh), Some(mat_table)) = (&self.mesh, &self.material_table) {
                let vbo = mesh.active_vbo();
                self.ctx
                    .device
                    .cmd_bind_vertex_buffers(cmd, 0, &[vbo], &[0]);
                self.ctx
                    .device
                    .cmd_bind_index_buffer(cmd, mesh.ibo(), 0, vk::IndexType::UINT32);
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pbr_pipeline_layout,
                    0,
                    &[self.frame_set],
                    &[],
                );

                let order = mesh.sorted_submesh_indices(input.camera.position);
                let base_front = map_front_face(input.front_face);
                self.ctx.device.cmd_set_front_face(cmd, base_front);

                let primary_mode_id = match input.debug_mode {
                    DebugShadingMode::SolidWithWireframe => {
                        DebugShadingMode::SolidLit.shader_mode_id()
                    }
                    other => other.shader_mode_id(),
                };
                self.draw_submeshes(
                    cmd,
                    mesh,
                    mat_table,
                    pipelines,
                    &order,
                    input.debug_mode,
                    primary_mode_id,
                    input.cull_mode,
                );

                // SolidWithWireframe 第二遍：叠加线框。
                if input.debug_mode == DebugShadingMode::SolidWithWireframe {
                    self.draw_submeshes(
                        cmd,
                        mesh,
                        mat_table,
                        pipelines,
                        &order,
                        DebugShadingMode::Wireframe,
                        DebugShadingMode::Wireframe.shader_mode_id(),
                        CullMode::None,
                    );
                }
            }

            // 辅助线框叠加（世界地面网格 + 模型 AABB 包围盒），与主场景深度缓冲交互。
            if line_vertex_count > 0
                && let Some(line_vbo) = &self.line_vbo
            {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipelines.line_overlay,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.line_pipeline_layout,
                    0,
                    &[self.frame_set],
                    &[],
                );
                self.ctx
                    .device
                    .cmd_bind_vertex_buffers(cmd, 0, &[line_vbo.buffer], &[0]);
                self.ctx.device.cmd_draw(cmd, line_vertex_count, 1, 0, 0);
            }

            self.ctx.device.cmd_end_rendering(cmd);
        }

        // 将解析后的 HDR 图像切换为片元着色器只读布局供 Tonemap Pass 采样。
        cmd_transition_image(
            &self.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: targets.resolved_color.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        Ok(())
    }

    /// 录制全屏 ACES Filmic Tonemap + `linear_to_srgb()` 后处理 Pass 至目标颜色附件。
    pub fn record_tonemap_pass(
        &self,
        cmd: vk::CommandBuffer,
        target_view: vk::ImageView,
        target_extent: vk::Extent2D,
        exposure: f32,
    ) -> RenderResult<()> {
        if self.hdr_targets.is_none() {
            return Err(RenderError::InvalidInput(
                "pre_render must be called before record_tonemap_pass".to_owned(),
            ));
        }

        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(target_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE);

        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: target_extent,
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment));

        unsafe {
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: target_extent.width as f32,
                height: target_extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);
            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_pipeline_layout,
                0,
                &[self.tonemap_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.tonemap_pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&exposure),
            );
            self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
            self.ctx.device.cmd_end_rendering(cmd);
        }

        Ok(())
    }

    /// 在宿主已开启的 Dynamic Rendering Pass 内录制全屏 ACES Filmic Tonemap + `linear_to_srgb()` 绘制。
    ///
    /// 供 `RenderTargetMode::HostManaged` 宿主桥接路径调用：不调用 `cmd_begin_rendering` / `cmd_end_rendering`，
    /// 并按 `(color_format, depth_format, samples)` 懒创建与缓存兼容的图形管线。
    pub fn record_tonemap_draw_in_active_pass(
        &mut self,
        cmd: vk::CommandBuffer,
        color_format: vk::Format,
        depth_format: vk::Format,
        samples: vk::SampleCountFlags,
        target_extent: vk::Extent2D,
        exposure: f32,
    ) -> RenderResult<()> {
        if self.hdr_targets.is_none() {
            return Err(RenderError::InvalidInput(
                "pre_render must be called before record_tonemap_draw_in_active_pass".to_owned(),
            ));
        }
        let pipeline = self.ensure_host_tonemap_pipeline(color_format, depth_format, samples)?;
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: target_extent,
        };
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: target_extent.width as f32,
            height: target_extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        unsafe {
            self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);
            self.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_pipeline_layout,
                0,
                &[self.tonemap_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.tonemap_pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&exposure),
            );
            self.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
        }
        Ok(())
    }

    fn ensure_host_tonemap_pipeline(
        &mut self,
        color_format: vk::Format,
        depth_format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<vk::Pipeline> {
        let key = (color_format, depth_format, samples);
        if let Some((_, pipe)) = self.tonemap_pipelines.iter().find(|(k, _)| *k == key) {
            return Ok(*pipe);
        }
        let pipe = build_tonemap_pipeline(
            &self.ctx.device,
            self.tonemap_pipeline_layout,
            color_format,
            depth_format,
            samples,
        )?;
        self.tonemap_pipelines.push((key, pipe));
        Ok(pipe)
    }

    /// 返回当前渲染器持有的显存占用总字节数（IBL + 纹理 + 网格 + 阴影 + HDR/Depth + 辅助线框 + UBO）。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        if self.destroyed {
            return 0;
        }
        let mesh_bytes = self.mesh.as_ref().map_or(0, GpuMesh::vram_bytes);
        let hdr_bytes = self.hdr_targets.as_ref().map_or(0, HdrTargets::vram_bytes);
        let mat_bytes = self
            .material_table
            .as_ref()
            .map_or(0, |t| t.ubo_buffer.size);
        let line_bytes = self.line_vbo.as_ref().map_or(0, |b| b.size);
        self.ibl.vram_bytes()
            + self.textures.vram_bytes()
            + mesh_bytes
            + hdr_bytes
            + self.shadow_target.depth.size
            + line_bytes
            + self.frame_ubo.size
            + mat_bytes
    }

    /// 显式销毁渲染器全部 GPU 资源（幂等）。
    pub fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        let device = &self.ctx.device;

        if let Some(mut mat_table) = self.material_table.take() {
            mat_table.destroy(device);
        }
        if let Some(mut mesh) = self.mesh.take() {
            mesh.destroy(device);
        }
        if let Some(mut hdr) = self.hdr_targets.take() {
            hdr.destroy(device);
        }
        if let Some(mut pipes) = self.pbr_pipelines.take() {
            pipes.destroy(device);
        }
        if let Some(mut line_vbo) = self.line_vbo.take() {
            line_vbo.destroy(device);
        }
        for (_, mut res) in self.retired.drain(..) {
            res.destroy(device);
        }

        self.shadow_target.destroy(device);
        self.textures.destroy(device);
        self.ibl.destroy(device);
        self.frame_ubo.destroy(device);

        unsafe {
            for (_, pipe) in self.tonemap_pipelines.drain(..) {
                device.destroy_pipeline(pipe, None);
            }
            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            device.destroy_shader_module(self.line_vert_module, None);
            device.destroy_shader_module(self.line_frag_module, None);
            device.destroy_pipeline_layout(self.line_pipeline_layout, None);
            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_pipeline_layout(self.tonemap_pipeline_layout, None);
            device.destroy_shader_module(self.pbr_vert_module, None);
            device.destroy_shader_module(self.pbr_frag_module, None);
            device.destroy_pipeline_layout(self.pbr_pipeline_layout, None);
            device.destroy_descriptor_pool(self.static_pool, None);
            device.destroy_descriptor_set_layout(self.tonemap_set_layout, None);
            device.destroy_descriptor_set_layout(self.material_set_layout, None);
            device.destroy_descriptor_set_layout(self.frame_set_layout, None);
            device.destroy_sampler(self.shadow_sampler, None);
            device.destroy_sampler(self.hdr_sampler, None);
            if self.upload_pool != vk::CommandPool::null() {
                device.destroy_command_pool(self.upload_pool, None);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_submeshes(
        &self,
        cmd: vk::CommandBuffer,
        mesh: &GpuMesh,
        mat_table: &MaterialGpuTable,
        pipelines: &PbrPipelineSet,
        order: &[usize],
        mode: DebugShadingMode,
        push_mode_id: u32,
        cull_mode: CullMode,
    ) {
        unsafe {
            self.ctx.device.cmd_push_constants(
                cmd,
                self.pbr_pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&push_mode_id),
            );
        }

        let mut bound_pipeline = vk::Pipeline::null();
        for &sub_idx in order {
            let sub = &mesh.submeshes()[sub_idx];
            if sub.index_count == 0 {
                continue;
            }
            let mat_idx = sub.material_index.min(mat_table.sets.len() - 1);
            let mat = mesh.materials().get(mat_idx).copied().unwrap_or_default();
            let is_blend = matches!(mat.alpha_mode, AlphaMode::Blend);

            let pipeline = match mode {
                DebugShadingMode::Wireframe => pipelines.wireframe,
                DebugShadingMode::PointCloud => pipelines.point_cloud,
                DebugShadingMode::Overdraw => pipelines.overdraw,
                _ if is_blend => pipelines.blend_fill,
                _ => pipelines.opaque_fill,
            };
            if pipeline != bound_pipeline {
                unsafe {
                    self.ctx.device.cmd_bind_pipeline(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        pipeline,
                    );
                }
                bound_pipeline = pipeline;
            }

            let effective_cull = if mat.double_sided
                || matches!(
                    mode,
                    DebugShadingMode::Overdraw | DebugShadingMode::Wireframe
                ) {
                vk::CullModeFlags::NONE
            } else {
                map_cull_mode(cull_mode)
            };

            unsafe {
                self.ctx.device.cmd_set_cull_mode(cmd, effective_cull);
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pbr_pipeline_layout,
                    1,
                    &[mat_table.sets[mat_idx]],
                    &[],
                );
                self.ctx
                    .device
                    .cmd_draw_indexed(cmd, sub.index_count, 1, sub.index_offset, 0, 0);
            }
        }
    }

    fn record_shadow_pass(&mut self, cmd: vk::CommandBuffer, shadow_active: bool) {
        if !shadow_active && self.shadow_target.initialized {
            return;
        }
        let res = self.shadow_target.resolution;
        cmd_transition_image(
            &self.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: self.shadow_target.depth.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                src_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        let clear_depth = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: 1.0,
                stencil: 0,
            },
        };
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.shadow_target.depth.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear_depth);
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: res,
                height: res,
            },
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .depth_attachment(&depth_attachment);

        unsafe {
            self.ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            if shadow_active && let Some(mesh) = &self.mesh {
                let viewport = vk::Viewport {
                    x: 0.0,
                    y: 0.0,
                    width: res as f32,
                    height: res as f32,
                    min_depth: 0.0,
                    max_depth: 1.0,
                };
                self.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
                self.ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipeline_layout,
                    0,
                    &[self.frame_set],
                    &[],
                );
                let vbo = mesh.active_vbo();
                self.ctx
                    .device
                    .cmd_bind_vertex_buffers(cmd, 0, &[vbo], &[0]);
                self.ctx
                    .device
                    .cmd_bind_index_buffer(cmd, mesh.ibo(), 0, vk::IndexType::UINT32);

                for sub in mesh.submeshes() {
                    if sub.index_count == 0 {
                        continue;
                    }
                    let mat = mesh
                        .materials()
                        .get(sub.material_index)
                        .copied()
                        .unwrap_or_default();
                    if matches!(mat.alpha_mode, AlphaMode::Blend) {
                        continue;
                    }
                    self.ctx.device.cmd_draw_indexed(
                        cmd,
                        sub.index_count,
                        1,
                        sub.index_offset,
                        0,
                        0,
                    );
                }
            }
            self.ctx.device.cmd_end_rendering(cmd);
        }

        cmd_transition_image(
            &self.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: self.shadow_target.depth.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                src_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        self.shadow_target.initialized = true;
    }

    fn collect_helper_lines(&self, input: &RenderPassInput) -> Vec<LineVertex> {
        let mut lines = Vec::new();
        if input.show_ground_grid {
            let cfg = GroundGridConfig {
                up_axis: input.up_axis,
                elevation: input.ground_elevation,
                ..GroundGridConfig::default()
            };
            append_ground_grid(&mut lines, &cfg);
        }
        if input.show_aabb_bounds
            && let Some(aabb) = self.mesh.as_ref().and_then(GpuMesh::bounds)
        {
            append_aabb_wireframe(&mut lines, aabb, [1.0, 0.82, 0.12, 1.0]);
        }
        lines
    }

    fn upload_line_vertices(&mut self, vertices: &[LineVertex]) -> RenderResult<()> {
        let bytes: &[u8] = bytemuck::cast_slice(vertices);
        let needed = bytes.len() as vk::DeviceSize;
        let needs_alloc = self.line_vbo.as_ref().is_none_or(|b| b.size < needed);
        if needs_alloc {
            let buf = GpuBuffer::new(
                &self.ctx,
                needed.max(1024),
                vk::BufferUsageFlags::VERTEX_BUFFER,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            if let Some(old) = self.line_vbo.replace(buf) {
                self.retire_or_destroy(RetiredGpuResource::Buffer(old));
            }
        }
        self.line_vbo
            .as_ref()
            .expect("line vbo ensured")
            .write_bytes(&self.ctx.device, bytes)
    }

    fn ensure_shadow_target(&mut self, resolution: u32) -> RenderResult<()> {
        if self.shadow_target.resolution == resolution {
            return Ok(());
        }
        let mut new_target = ShadowTarget::create(&self.ctx, resolution)?;
        core::mem::swap(&mut self.shadow_target, &mut new_target);
        self.retire_or_destroy(RetiredGpuResource::ShadowTarget(new_target));

        let shadow_info = vk::DescriptorImageInfo::default()
            .sampler(self.shadow_sampler)
            .image_view(self.shadow_target.depth.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.frame_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&shadow_info));
        unsafe { self.ctx.device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }

    fn refresh_matcap_binding(&mut self, texture_id: Option<u32>) {
        self.bound_matcap_id = texture_id;
        let (view, sampler) = self.textures.resolve_matcap(texture_id);
        let info = vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.frame_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&info));
        unsafe { self.ctx.device.update_descriptor_sets(&[write], &[]) };
    }

    fn ensure_hdr_targets(
        &mut self,
        width: u32,
        height: u32,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<()> {
        let needs_rebuild = match &self.hdr_targets {
            Some(t) => t.width != width || t.height != height || t.samples != samples,
            None => true,
        };
        if !needs_rebuild {
            return Ok(());
        }

        let new_targets = HdrTargets::create(&self.ctx, width, height, samples)?;
        if let Some(old) = self.hdr_targets.replace(new_targets) {
            self.retire_or_destroy(RetiredGpuResource::HdrTargets(old));
        }

        let resolved_view = self
            .hdr_targets
            .as_ref()
            .expect("hdr targets present")
            .resolved_color
            .view;
        let img_info = vk::DescriptorImageInfo::default()
            .sampler(self.hdr_sampler)
            .image_view(resolved_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.tonemap_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));
        unsafe { self.ctx.device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }

    fn ensure_pbr_pipelines(&mut self, samples: vk::SampleCountFlags) -> RenderResult<()> {
        let needs_rebuild = match &self.pbr_pipelines {
            Some(p) => p.samples != samples,
            None => true,
        };
        if !needs_rebuild {
            return Ok(());
        }

        let new_pipes = PbrPipelineSet::create(
            &self.ctx,
            self.pbr_pipeline_layout,
            self.line_pipeline_layout,
            self.pbr_vert_module,
            self.pbr_frag_module,
            self.line_vert_module,
            self.line_frag_module,
            samples,
        )?;
        if let Some(old) = self.pbr_pipelines.replace(new_pipes) {
            self.retire_or_destroy(RetiredGpuResource::PbrPipelines(old));
        }
        Ok(())
    }

    fn rebuild_material_table(&mut self) -> RenderResult<()> {
        if let Some(old) = self.material_table.take() {
            self.retire_or_destroy(RetiredGpuResource::MaterialTable(old));
        }
        let Some(mesh) = &self.mesh else {
            return Ok(());
        };

        let materials: Vec<PbrMaterial> = if mesh.materials().is_empty() {
            vec![PbrMaterial::default()]
        } else {
            mesh.materials().to_vec()
        };
        let count = materials.len();

        let min_align = self
            .ctx
            .device_properties
            .limits
            .min_uniform_buffer_offset_alignment
            .max(16) as usize;
        let mat_size = core::mem::size_of::<MaterialUniform>();
        let stride = mat_size.div_ceil(min_align) * min_align;
        let total_bytes = (stride * count) as vk::DeviceSize;

        let ubo_buffer = GpuBuffer::new(
            &self.ctx,
            total_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let mut cpu_ubo = vec![0_u8; stride * count];

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(count as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count((count * 4) as u32),
        ];
        let pool = unsafe {
            self.ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(count as u32)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };
        let layouts = vec![self.material_set_layout; count];
        let sets = unsafe {
            self.ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )?
        };

        for (idx, mat) in materials.iter().enumerate() {
            let (bc_view, bc_sampler, has_bc) =
                self.textures.resolve_slot(mat.base_color_texture, false);
            let (nm_view, nm_sampler, has_nm) =
                self.textures.resolve_slot(mat.normal_texture, true);
            let (orm_view, orm_sampler, has_orm) =
                self.textures.resolve_slot(mat.orm_texture, false);
            let (em_view, em_sampler, has_em) =
                self.textures.resolve_slot(mat.emissive_texture, false);

            let alpha_cutoff = match mat.alpha_mode {
                AlphaMode::Mask { cutoff } => cutoff.clamp(0.0, 1.0),
                AlphaMode::Opaque | AlphaMode::Blend => -1.0,
            };

            let ubo = MaterialUniform {
                base_color: mat.base_color,
                emissive_strength: [
                    mat.emissive[0],
                    mat.emissive[1],
                    mat.emissive[2],
                    mat.emissive_strength.max(0.0),
                ],
                pbr_params: [
                    mat.clamped_metallic(),
                    mat.clamped_roughness(),
                    mat.normal_scale,
                    mat.occlusion_strength.clamp(0.0, 1.0),
                ],
                alpha_flags: [
                    alpha_cutoff,
                    if has_bc { 1.0 } else { 0.0 },
                    if has_nm { 1.0 } else { 0.0 },
                    if has_orm { 1.0 } else { 0.0 },
                ],
                extra_flags: [if has_em { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0],
            };
            let dst_offset = idx * stride;
            cpu_ubo[dst_offset..dst_offset + mat_size].copy_from_slice(bytemuck::bytes_of(&ubo));

            let buf_info = vk::DescriptorBufferInfo::default()
                .buffer(ubo_buffer.buffer)
                .offset(dst_offset as vk::DeviceSize)
                .range(mat_size as vk::DeviceSize);
            let bc_info = vk::DescriptorImageInfo::default()
                .sampler(bc_sampler)
                .image_view(bc_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let nm_info = vk::DescriptorImageInfo::default()
                .sampler(nm_sampler)
                .image_view(nm_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let orm_info = vk::DescriptorImageInfo::default()
                .sampler(orm_sampler)
                .image_view(orm_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let em_info = vk::DescriptorImageInfo::default()
                .sampler(em_sampler)
                .image_view(em_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(std::slice::from_ref(&buf_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&bc_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&nm_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&orm_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(sets[idx])
                    .dst_binding(4)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(std::slice::from_ref(&em_info)),
            ];
            unsafe { self.ctx.device.update_descriptor_sets(&writes, &[]) };
        }

        ubo_buffer.write_bytes(&self.ctx.device, &cpu_ubo)?;
        self.material_table = Some(MaterialGpuTable {
            pool,
            ubo_buffer,
            sets,
        });
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_frame_descriptor_set(
    device: &ash::Device,
    frame_set: vk::DescriptorSet,
    frame_ubo: vk::Buffer,
    ibl: &ProceduralIblResources,
    shadow_view: vk::ImageView,
    shadow_sampler: vk::Sampler,
    matcap_view: vk::ImageView,
    matcap_sampler: vk::Sampler,
) {
    let frame_buf_info = vk::DescriptorBufferInfo::default()
        .buffer(frame_ubo)
        .offset(0)
        .range(core::mem::size_of::<FrameUniform>() as vk::DeviceSize);
    let brdf_img_info = vk::DescriptorImageInfo::default()
        .sampler(ibl.brdf_sampler)
        .image_view(ibl.brdf_lut.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let env_img_info = vk::DescriptorImageInfo::default()
        .sampler(ibl.env_sampler)
        .image_view(ibl.prefilter_env.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let shadow_img_info = vk::DescriptorImageInfo::default()
        .sampler(shadow_sampler)
        .image_view(shadow_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let matcap_img_info = vk::DescriptorImageInfo::default()
        .sampler(matcap_sampler)
        .image_view(matcap_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(std::slice::from_ref(&frame_buf_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&brdf_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&env_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&shadow_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(frame_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&matcap_img_info)),
    ];
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

/// 按场景包围球半径动态计算定向光阴影法线偏移，避免微尺度模型偏移超过自身尺寸。
fn compute_shadow_normal_bias(bounds: Aabb) -> f32 {
    let radius = bounds.radius().max(1e-5);
    (radius * 0.008).clamp(1e-6, 0.05)
}

/// 构建定向光标准 `[0, 1]` 正交阴影视图投影矩阵（解除大尺度半径与近平面硬地板）。
fn compute_light_view_proj(bounds: Aabb, light_dir: [f32; 3]) -> Mat4 {
    let center = bounds.center();
    let radius = bounds.radius().max(1e-5);
    let dir = normalize3(light_dir, [0.55, 0.78, 0.55]);
    let eye = [
        center[0] + dir[0] * radius * 2.5,
        center[1] + dir[1] * radius * 2.5,
        center[2] + dir[2] * radius * 2.5,
    ];
    let up = if dir[1].abs() > 0.98 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let view = look_at_rh(eye, center, up);
    let shadow_near = (radius * 0.05).max(1e-6);
    let shadow_far = (radius * 6.0).max(shadow_near * 1.001 + 1e-6);
    let proj = orthographic_rh_zo(radius * 1.35, 1.0, shadow_near, shadow_far);
    mul_mat4(proj, view)
}

const fn map_cull_mode(mode: CullMode) -> vk::CullModeFlags {
    match mode {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

const fn map_front_face(face: FrontFace) -> vk::FrontFace {
    match face {
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
    }
}

fn build_pbr_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    spec: PbrPipelineSpec,
) -> RenderResult<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let (binding, attrs) = GpuMesh::vertex_input_descriptions();
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding))
        .vertex_attribute_descriptions(&attrs);

    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(spec.topology);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(spec.polygon_mode)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(spec.depth_bias)
        .depth_bias_constant_factor(if spec.depth_bias { 1.5 } else { 0.0 })
        .depth_bias_slope_factor(if spec.depth_bias { 1.5 } else { 0.0 })
        .line_width(1.0);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(spec.samples);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(spec.depth_test)
        .depth_write_enable(spec.depth_write)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

    let color_blend_attachment = match spec.blend_mode {
        BlendMode::Opaque => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false),
        BlendMode::Alpha => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD),
        BlendMode::Additive => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD),
    };
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));

    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
    ];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))?
    };
    Ok(pipelines[0])
}

fn build_shadow_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
) -> RenderResult<vk::Pipeline> {
    let vert = create_shader_module(device, SHADOW_VERT_SPV)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert)
        .name(c"main");

    let (binding, attrs) = GpuMesh::vertex_input_descriptions();
    let pos_attr = [attrs[0]];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding))
        .vertex_attribute_descriptions(&pos_attr);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.25)
        .depth_bias_slope_factor(1.75)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D32_SFLOAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(std::slice::from_ref(&stage))
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let res = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))
    };
    unsafe { device.destroy_shader_module(vert, None) };
    Ok(res?[0])
}

fn build_line_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    samples: vk::SampleCountFlags,
) -> RenderResult<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let binding = vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(core::mem::size_of::<LineVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX);
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(core::mem::offset_of!(LineVertex, position) as u32),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(core::mem::offset_of!(LineVertex, color) as u32),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding))
        .vertex_attribute_descriptions(&attrs);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::LINE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))?
    };
    Ok(pipelines[0])
}

fn build_tonemap_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    output_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> RenderResult<vk::Pipeline> {
    let vert = create_shader_module(device, TONEMAP_VERT_SPV)?;
    let frag = create_shader_module(device, TONEMAP_FRAG_SPV)?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::ALWAYS);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [output_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    if depth_format != vk::Format::UNDEFINED {
        rendering_info = rendering_info.depth_attachment_format(depth_format);
    }

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let res = unsafe {
        device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))
    };

    unsafe {
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
    }

    Ok(res?[0])
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::Aabb;

    use super::{compute_light_view_proj, compute_shadow_normal_bias};

    fn transform_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
        let x = m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0];
        let y = m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1];
        let z = m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2];
        let w = m[0][3] * p[0] + m[1][3] * p[1] + m[2][3] * p[2] + m[3][3];
        [x / w, y / w, z / w]
    }

    #[test]
    fn micro_scale_shadow_frustum_frames_bounds_without_clipping() {
        let scales = [1e-4_f32, 0.01_f32, 1.0_f32, 1e5_f32];
        let light_dir = [0.55_f32, 0.78, 0.55];

        for r in scales {
            let aabb = Aabb::new([-r, -r, -r], [r, r, r]);
            let light_vp = compute_light_view_proj(aabb, light_dir);
            let center_ndc = transform_point(light_vp, [0.0, 0.0, 0.0]);
            let corner_ndc = transform_point(light_vp, [r, r, r]);

            assert!(
                center_ndc[0].abs() < 1e-4 && center_ndc[1].abs() < 1e-4,
                "scale={r} center should project near origin, got {center_ndc:?}"
            );
            assert!(
                center_ndc[2] > 0.1 && center_ndc[2] < 0.9,
                "scale={r} center depth must stay well inside [0, 1], got {}",
                center_ndc[2]
            );
            assert!(
                corner_ndc[0].abs() < 1.0
                    && corner_ndc[1].abs() < 1.0
                    && corner_ndc[2] > 0.0
                    && corner_ndc[2] < 1.0,
                "scale={r} corner must stay inside shadow frustum, got {corner_ndc:?}"
            );
        }
    }

    #[test]
    fn shadow_normal_bias_scales_proportionally_with_scene_radius() {
        let micro = Aabb::new([-1e-4, -1e-4, -1e-4], [1e-4, 1e-4, 1e-4]);
        let cm = Aabb::new([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]);
        let unit = Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let huge = Aabb::new([-1e5, -1e5, -1e5], [1e5, 1e5, 1e5]);

        let b_micro = compute_shadow_normal_bias(micro);
        let b_cm = compute_shadow_normal_bias(cm);
        let b_unit = compute_shadow_normal_bias(unit);
        let b_huge = compute_shadow_normal_bias(huge);

        assert!(
            b_micro >= 1e-6 && b_micro < micro.radius(),
            "micro normal_bias must stay below micro radius: bias={b_micro} radius={}",
            micro.radius()
        );
        assert!(
            b_cm < 0.004 && b_cm < cm.radius(),
            "cm normal_bias must drop below legacy 0.004 floor: bias={b_cm}"
        );
        assert!(
            b_unit > b_cm && b_unit <= 0.05,
            "unit normal_bias expected in (b_cm, 0.05], got {b_unit}"
        );
        assert!(
            (b_huge - 0.05).abs() < 1e-6,
            "huge normal_bias expected clamped at 0.05, got {b_huge}"
        );
    }
}
