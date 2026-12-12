//! 核心 Vulkan 1.3 PBR 渲染器（[`PbrRenderer`]）：
//! - 内部线性 HDR（`R16G16B16A16_SFLOAT`）+ 4x MSAA（设备不支持时回退 1x）+ `D32_SFLOAT` 深度缓冲；
//! - 支持动态 `render_scale` 内部渲染分辨率缩放；
//! - 完整 Metallic-Roughness PBR + 切线空间 Normal + 线性 ORM + 程序化棚拍 IBL；
//! - `Opaque` / `Mask` / `Blend` 排序渲染与 `double_sided` 管线切换；
//! - 独立 ACES Filmic Tonemap + `linear_to_srgb()` 全屏后处理 Pass，支持嵌入外部宿主命令缓冲。

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{
    AlphaMode, CameraState, EnvironmentSource, FrameVertexUpdate, LightingConfig, MeshData,
    PbrMaterial,
};

use crate::error::{RenderError, RenderResult};
use crate::ibl::ProceduralIblResources;
use crate::math::{camera_view_proj, normalize3};
use crate::mesh_gpu::GpuMesh;
use crate::texture::{TextureRgba8, TextureStore};
use crate::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    create_shader_module,
};

const PBR_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.vert.spv"));
const PBR_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pbr.frag.spv"));
const TONEMAP_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.vert.spv"));
const TONEMAP_FRAG_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.frag.spv"));

/// 每帧渲染输入参数。
#[derive(Debug, Clone)]
pub struct RenderPassInput {
    /// 当前帧相机状态快照。
    pub camera: CameraState,
    /// 当前帧光照、环境与曝光配置。
    pub lighting: LightingConfig,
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
}

impl RenderPassInput {
    /// 创建给定输出分辨率的默认渲染输入（4x MSAA、`render_scale = 1.0`）。
    #[must_use]
    pub fn new(target_width: u32, target_height: u32) -> Self {
        Self {
            camera: CameraState::default(),
            lighting: LightingConfig::default(),
            clear_color: [0.02, 0.02, 0.03, 1.0],
            target_width,
            target_height,
            render_scale: 1.0,
            requested_msaa: 4,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos_exposure: [f32; 4],
    light_dir_intensity: [f32; 4],
    light_color_env_intensity: [f32; 4],
    env_params: [f32; 4],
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

struct PbrPipelineSet {
    samples: vk::SampleCountFlags,
    opaque_cull_back: vk::Pipeline,
    opaque_double_sided: vk::Pipeline,
    blend_cull_back: vk::Pipeline,
    blend_double_sided: vk::Pipeline,
}

impl PbrPipelineSet {
    fn create(
        device: &ash::Device,
        layout: vk::PipelineLayout,
        vert: vk::ShaderModule,
        frag: vk::ShaderModule,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<Self> {
        let opaque_cull_back =
            build_pbr_pipeline(device, layout, vert, frag, samples, false, false)?;
        let opaque_double_sided =
            build_pbr_pipeline(device, layout, vert, frag, samples, false, true)?;
        let blend_cull_back = build_pbr_pipeline(device, layout, vert, frag, samples, true, false)?;
        let blend_double_sided =
            build_pbr_pipeline(device, layout, vert, frag, samples, true, true)?;

        Ok(Self {
            samples,
            opaque_cull_back,
            opaque_double_sided,
            blend_cull_back,
            blend_double_sided,
        })
    }

    fn select(&self, is_blend: bool, double_sided: bool) -> vk::Pipeline {
        match (is_blend, double_sided) {
            (false, false) => self.opaque_cull_back,
            (false, true) => self.opaque_double_sided,
            (true, false) => self.blend_cull_back,
            (true, true) => self.blend_double_sided,
        }
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for p in [
                &mut self.opaque_cull_back,
                &mut self.opaque_double_sided,
                &mut self.blend_cull_back,
                &mut self.blend_double_sided,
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

/// 独立或宿主可嵌入的 Vulkan 1.3 PBR 渲染器。
pub struct PbrRenderer {
    ctx: DeviceContext,
    upload_pool: vk::CommandPool,
    ibl: ProceduralIblResources,
    textures: TextureStore,
    mesh: Option<GpuMesh>,
    hdr_targets: Option<HdrTargets>,
    hdr_sampler: vk::Sampler,

    frame_ubo: GpuBuffer,
    static_pool: vk::DescriptorPool,
    frame_set_layout: vk::DescriptorSetLayout,
    frame_set: vk::DescriptorSet,
    material_set_layout: vk::DescriptorSetLayout,
    tonemap_set_layout: vk::DescriptorSetLayout,
    tonemap_set: vk::DescriptorSet,

    pbr_pipeline_layout: vk::PipelineLayout,
    pbr_vert_module: vk::ShaderModule,
    pbr_frag_module: vk::ShaderModule,
    pbr_pipelines: Option<PbrPipelineSet>,

    tonemap_pipeline_layout: vk::PipelineLayout,
    tonemap_pipeline: vk::Pipeline,

    material_table: Option<MaterialGpuTable>,
    materials_dirty: bool,
    destroyed: bool,
}

impl PbrRenderer {
    /// 使用外部注入或无头创建的 [`DeviceContext`] 构造 PBR 渲染器。
    pub fn new(ctx: DeviceContext, output_format: vk::Format) -> RenderResult<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(ctx.graphics_queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let upload_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };

        let ibl = ProceduralIblResources::create(&ctx, upload_pool)?;
        let textures = TextureStore::create(&ctx, upload_pool)?;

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
                .descriptor_count(4),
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

        // 绑定 FrameUniform + IBL BRDF LUT + IBL Prefilter Cubemap 至 Set 0。
        let frame_buf_info = vk::DescriptorBufferInfo::default()
            .buffer(frame_ubo.buffer)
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
        let frame_writes = [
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
        ];
        unsafe { ctx.device.update_descriptor_sets(&frame_writes, &[]) };

        let pbr_layouts = [frame_set_layout, material_set_layout];
        let pbr_pipeline_layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&pbr_layouts),
                None,
            )?
        };

        let pbr_vert_module = create_shader_module(&ctx.device, PBR_VERT_SPV)?;
        let pbr_frag_module = create_shader_module(&ctx.device, PBR_FRAG_SPV)?;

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
        let tonemap_pipeline =
            build_tonemap_pipeline(&ctx.device, tonemap_pipeline_layout, output_format)?;

        Ok(Self {
            ctx,
            upload_pool,
            ibl,
            textures,
            mesh: None,
            hdr_targets: None,
            hdr_sampler,
            frame_ubo,
            static_pool,
            frame_set_layout,
            frame_set,
            material_set_layout,
            tonemap_set_layout,
            tonemap_set,
            pbr_pipeline_layout,
            pbr_vert_module,
            pbr_frag_module,
            pbr_pipelines: None,
            tonemap_pipeline_layout,
            tonemap_pipeline,
            material_table: None,
            materials_dirty: false,
            destroyed: false,
        })
    }

    /// 上传或更新指定逻辑 ID 的 RGBA8 纹理。
    pub fn upload_texture(&mut self, texture_id: u32, tex: &TextureRgba8) -> RenderResult<()> {
        self.textures
            .upload_rgba8(&self.ctx, self.upload_pool, texture_id, tex)?;
        self.materials_dirty = true;
        Ok(())
    }

    /// 上传网格数据（初始化持久化 IBO 与多帧 `vbo_ring`）。
    pub fn upload_mesh(&mut self, mesh: MeshData) -> RenderResult<()> {
        let gpu_mesh = GpuMesh::upload(&self.ctx, mesh)?;
        if let Some(mut old) = self.mesh.replace(gpu_mesh) {
            old.destroy(&self.ctx.device);
        }
        self.materials_dirty = true;
        Ok(())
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

    /// 录制离屏线性 HDR PBR 渲染 Pass（含 MSAA 4x 解析与布局切换，供宿主 `pre_render` 或无头管线调用）。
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

        self.ensure_hdr_targets(hdr_w, hdr_h, samples)?;
        self.ensure_pbr_pipelines(samples)?;
        if self.materials_dirty {
            self.rebuild_material_table()?;
            self.materials_dirty = false;
        }

        // 更新 FrameUniform。
        let aspect = (hdr_w as f32) / (hdr_h as f32);
        let view_proj = camera_view_proj(&input.camera, aspect);
        let light_dir = normalize3(input.lighting.key_light_direction, [0.55, 0.78, 0.55]);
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
        let frame_ubo_data = FrameUniform {
            view_proj,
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
            env_params: [env_rotation, 0.0, 0.0, 0.0],
        };
        self.frame_ubo
            .write_bytes(&self.ctx.device, bytemuck::bytes_of(&frame_ubo_data))?;

        let targets = self.hdr_targets.as_ref().expect("hdr targets ensured");
        let pipelines = self.pbr_pipelines.as_ref().expect("pbr pipelines ensured");

        // 将 HDR 颜色、深度附件转换至渲染附件布局。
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
                depth: 1.0,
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
                let mut bound_pipeline = vk::Pipeline::null();
                for sub_idx in order {
                    let sub = &mesh.submeshes()[sub_idx];
                    if sub.index_count == 0 {
                        continue;
                    }
                    let mat_idx = sub.material_index.min(mat_table.sets.len() - 1);
                    let mat = mesh.materials().get(mat_idx).copied().unwrap_or_default();
                    let is_blend = matches!(mat.alpha_mode, AlphaMode::Blend);
                    let pipeline = pipelines.select(is_blend, mat.double_sided);
                    if pipeline != bound_pipeline {
                        self.ctx.device.cmd_bind_pipeline(
                            cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            pipeline,
                        );
                        bound_pipeline = pipeline;
                    }
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::GRAPHICS,
                        self.pbr_pipeline_layout,
                        1,
                        &[mat_table.sets[mat_idx]],
                        &[],
                    );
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

    /// 返回当前渲染器持有的显存占用总字节数（IBL + 纹理 + 网格 + HDR/Depth + UBO）。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let mesh_bytes = self.mesh.as_ref().map_or(0, GpuMesh::vram_bytes);
        let hdr_bytes = self.hdr_targets.as_ref().map_or(0, HdrTargets::vram_bytes);
        let mat_bytes = self
            .material_table
            .as_ref()
            .map_or(0, |t| t.ubo_buffer.size);
        self.ibl.vram_bytes()
            + self.textures.vram_bytes()
            + mesh_bytes
            + hdr_bytes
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

        self.textures.destroy(device);
        self.ibl.destroy(device);
        self.frame_ubo.destroy(device);

        unsafe {
            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_pipeline_layout(self.tonemap_pipeline_layout, None);
            device.destroy_shader_module(self.pbr_vert_module, None);
            device.destroy_shader_module(self.pbr_frag_module, None);
            device.destroy_pipeline_layout(self.pbr_pipeline_layout, None);
            device.destroy_descriptor_pool(self.static_pool, None);
            device.destroy_descriptor_set_layout(self.tonemap_set_layout, None);
            device.destroy_descriptor_set_layout(self.material_set_layout, None);
            device.destroy_descriptor_set_layout(self.frame_set_layout, None);
            device.destroy_sampler(self.hdr_sampler, None);
            device.destroy_command_pool(self.upload_pool, None);
        }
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
        if let Some(mut old) = self.hdr_targets.replace(new_targets) {
            old.destroy(&self.ctx.device);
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
            &self.ctx.device,
            self.pbr_pipeline_layout,
            self.pbr_vert_module,
            self.pbr_frag_module,
            samples,
        )?;
        if let Some(mut old) = self.pbr_pipelines.replace(new_pipes) {
            old.destroy(&self.ctx.device);
        }
        Ok(())
    }

    fn rebuild_material_table(&mut self) -> RenderResult<()> {
        if let Some(mut old) = self.material_table.take() {
            old.destroy(&self.ctx.device);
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

fn build_pbr_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    samples: vk::SampleCountFlags,
    enable_blend: bool,
    double_sided: bool,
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

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let cull_mode = if double_sided {
        vk::CullModeFlags::NONE
    } else {
        vk::CullModeFlags::BACK
    };
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(cull_mode)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(!enable_blend)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let color_blend_attachment = if enable_blend {
        vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
    } else {
        vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false)
    };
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
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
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

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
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
