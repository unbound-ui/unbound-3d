//! `RenderGraph` 零回读中间 Pass 实时检视契约与纯 GPU `debug_inspect_blit` 渲染器。
//!
//! 本模块提供画风中立、零裸 Vulkan 句柄泄漏的实时中间画布检视数据结构与纯 GPU 全屏映射管线：
//! - [`PassChannelRemap`]：定义 RGB、Alpha、线性深度、世界法线、CSM 级联切片、AO 灰度与 HDR 伪彩色映射；
//! - [`PassInspectionTarget`]：复用 [`PassCaptureTarget`] 定位目标 Pass 与画布，并携带通道映射与深度/HDR 参数；
//! - [`InspectablePassEntry`]：自动枚举任意 `StrategyFramePlan` 中可检视的中间画布，不硬编码任何 PBR Pass 名称；
//! - [`DebugInspectBlitRenderer`]：基于 Vulkan 1.3 Dynamic Rendering 的纯 GPU 全屏三角形 Blit，
//!   直接将任意中间画布可视化输出为 `OutputColorContract::SrgbEncodedUnorm8`，全程零 `vkCmdCopyImageToBuffer` CPU 回读。

use std::collections::BTreeMap;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::contract::pass_desc::{
    CanvasDimension, CanvasFormat, CanvasId, CanvasLifetime, PassKind,
};
use crate::error::{RenderError, RenderResult};
use crate::render_graph::ResourceState;
use crate::render_graph::canvas_pool::ResolvedCanvas;
use crate::render_graph::capture::PassCaptureTarget;
use crate::vk_helpers::{
    DeviceContext, ImageBarrierDesc, cmd_transition_image, cmd_transition_images,
};

/// 中间 Pass 实时检视的纯 GPU 通道可视化重映射模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassChannelRemap {
    /// 直接输出 RGB 颜色（目标为 UNORM 时自动执行线性到 sRGB 编码）。
    Rgb,
    /// 将 Alpha 通道可视化为灰度图。
    Alpha,
    /// 线性化深度缓冲（支持 Reverse-Z 与标准 Z，输出近白远黑灰度）。
    LinearDepth,
    /// 世界空间法线解码（将 `[-1, 1]` 归一化后映射至 `[0, 1]` 伪彩色）。
    WorldNormal,
    /// `D2Array` 级联阴影指定层切片可视化（单通道灰度）。
    ShadowCascade {
        /// 目标级联数组层索引。
        layer: u32,
    },
    /// 单通道 AO / 遮罩灰度可视化（取 R 通道）。
    AoGrayscale,
    /// HDR 浮点亮度伪彩色热力图（基于 `hdr_max_luminance` 归一化映射）。
    HdrFalseColor,
}

impl PassChannelRemap {
    /// 转换为 `debug_inspect_blit` 片元着色器使用的模式编号。
    #[must_use]
    pub const fn as_shader_mode(self) -> u32 {
        match self {
            Self::Rgb => 0,
            Self::Alpha => 1,
            Self::LinearDepth => 2,
            Self::WorldNormal => 3,
            Self::ShadowCascade { .. } => 4,
            Self::AoGrayscale => 5,
            Self::HdrFalseColor => 6,
        }
    }

    /// 若为 [`Self::ShadowCascade`]，返回其指定的级联层索引。
    #[must_use]
    pub const fn cascade_layer(self) -> Option<u32> {
        match self {
            Self::ShadowCascade { layer } => Some(layer),
            _ => None,
        }
    }
}

/// 中间 Pass 实时检视目标配置（复用 [`PassCaptureTarget`] 定位逻辑 Pass 与画布）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassInspectionTarget {
    /// 目标 Pass、画布与数组层定位描述。
    pub capture: PassCaptureTarget,
    /// GPU 通道可视化重映射模式。
    pub remap: PassChannelRemap,
    /// 深度线性化近裁剪面距离（`> 0.0`）。
    pub depth_near: f32,
    /// 深度线性化远裁剪面距离（`> depth_near`）。
    pub depth_far: f32,
    /// 是否按 Reverse-Z（近平面 `1.0`、远平面 `0.0`）解算深度。
    pub reverse_z: bool,
    /// HDR 伪彩色热力图满量程亮度上限（`> 0.0`）。
    pub hdr_max_luminance: f32,
}

impl PassInspectionTarget {
    /// 默认深度线性化近裁剪面距离。
    pub const DEFAULT_DEPTH_NEAR: f32 = 0.1;
    /// 默认深度线性化远裁剪面距离。
    pub const DEFAULT_DEPTH_FAR: f32 = 100.0;
    /// 默认 HDR 伪彩色满量程亮度上限。
    pub const DEFAULT_HDR_MAX_LUMINANCE: f32 = 4.0;

    /// 基于已有 [`PassCaptureTarget`] 与通道重映射模式构造实时检视目标。
    #[must_use]
    pub const fn new(capture: PassCaptureTarget, remap: PassChannelRemap) -> Self {
        Self {
            capture,
            remap,
            depth_near: Self::DEFAULT_DEPTH_NEAR,
            depth_far: Self::DEFAULT_DEPTH_FAR,
            reverse_z: true,
            hdr_max_luminance: Self::DEFAULT_HDR_MAX_LUMINANCE,
        }
    }

    /// 显式检视指定命名 Pass 写入的指定命名画布。
    #[must_use]
    pub fn pass_canvas(
        pass_name: impl Into<String>,
        canvas_name: impl Into<String>,
        remap: PassChannelRemap,
    ) -> Self {
        Self::new(
            PassCaptureTarget::pass_canvas(pass_name, canvas_name),
            remap,
        )
    }

    /// 检视指定命名 Pass 的主输出画布。
    #[must_use]
    pub fn primary_output(pass_name: impl Into<String>, remap: PassChannelRemap) -> Self {
        Self::new(PassCaptureTarget::primary_output(pass_name), remap)
    }

    /// 指定目标数组层索引（`ShadowCascade` 模式优先使用其内置 `layer`）。
    #[must_use]
    pub const fn with_array_layer(mut self, array_layer: u32) -> Self {
        self.capture.array_layer = array_layer;
        self
    }

    /// 配置深度线性化的近远裁剪面范围。
    #[must_use]
    pub const fn with_depth_range(mut self, near: f32, far: f32) -> Self {
        self.depth_near = near;
        self.depth_far = far;
        self
    }

    /// 配置是否按 Reverse-Z 解算深度缓冲。
    #[must_use]
    pub const fn with_reverse_z(mut self, reverse_z: bool) -> Self {
        self.reverse_z = reverse_z;
        self
    }

    /// 配置 HDR 伪彩色热力图的满量程亮度上限。
    #[must_use]
    pub const fn with_hdr_max_luminance(mut self, max_luminance: f32) -> Self {
        self.hdr_max_luminance = max_luminance;
        self
    }

    /// 返回实际生效的数组切片层索引（`ShadowCascade { layer }` 优先于 `capture.array_layer`）。
    #[must_use]
    pub const fn effective_array_layer(&self) -> u32 {
        match self.remap {
            PassChannelRemap::ShadowCascade { layer } => layer,
            _ => self.capture.array_layer,
        }
    }

    /// 显式校验检视参数的合法性（空名称、非法裁剪面或非正亮度上限立即失败）。
    pub fn validate(&self) -> RenderResult<()> {
        if self.capture.pass_name.trim().is_empty() {
            return Err(RenderError::InvalidInput(
                "inspection target pass_name must not be empty".to_owned(),
            ));
        }
        if let Some(ref canvas_name) = self.capture.canvas_name
            && canvas_name.trim().is_empty()
        {
            return Err(RenderError::InvalidInput(
                "inspection target canvas_name must not be empty".to_owned(),
            ));
        }
        if !self.depth_near.is_finite()
            || !self.depth_far.is_finite()
            || self.depth_near <= 0.0
            || self.depth_far <= self.depth_near
        {
            return Err(RenderError::InvalidInput(format!(
                "invalid inspection depth range: near={}, far={} (expected 0 < near < far)",
                self.depth_near, self.depth_far
            )));
        }
        if !self.hdr_max_luminance.is_finite() || self.hdr_max_luminance <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "invalid inspection hdr_max_luminance: {} (expected finite > 0)",
                self.hdr_max_luminance
            )));
        }
        Ok(())
    }
}

/// 从任意 `StrategyFramePlan` 自动枚举出的单条可检视中间画布元数据。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectablePassEntry {
    /// 产出该画布的 Pass 唯一名称。
    pub pass_name: String,
    /// Pass 执行类型（Graphics 或 Compute）。
    pub pass_kind: PassKind,
    /// 该 Pass 在拓扑执行序列中的位置索引。
    pub execution_order: u32,
    /// 画布在 `StrategyFramePlan` 中的句柄。
    pub canvas_id: CanvasId,
    /// 画布逻辑名称。
    pub canvas_name: String,
    /// 画布像素格式。
    pub format: CanvasFormat,
    /// 画布维度类型（`D2` / `D2Array` / `D3` / `Cube`）。
    pub dimension: CanvasDimension,
    /// 数组层数（`D2` 为 `1`，`D2Array` 为层数，`Cube` 为 `6`）。
    pub array_layers: u32,
    /// 画布生命周期类型（`Transient` / `History` / `External`）。
    pub lifetime: CanvasLifetime,
    /// MSAA 采样数。
    pub msaa_samples: u8,
    /// 当前 GPU `debug_inspect_blit` 是否可直接采样检视该画布。
    pub inspectable: bool,
    /// 按格式与维度自动推荐的默认重映射模式。
    pub default_remap: PassChannelRemap,
    /// 该画布支持的重映射模式列表。
    pub supported_remaps: Vec<PassChannelRemap>,
}

impl InspectablePassEntry {
    /// 将该枚举项直接转换为使用默认重映射模式的 [`PassInspectionTarget`]。
    #[must_use]
    pub fn to_inspection_target(&self) -> PassInspectionTarget {
        PassInspectionTarget::pass_canvas(
            self.pass_name.clone(),
            self.canvas_name.clone(),
            self.default_remap,
        )
    }
}

/// 判断画布格式、维度与 MSAA 配置是否可由纯 GPU `debug_inspect_blit` 直接采样检视。
#[must_use]
pub const fn is_canvas_live_inspectable(
    format: CanvasFormat,
    dimension: CanvasDimension,
    msaa_samples: u8,
) -> bool {
    msaa_samples <= 1
        && !matches!(format, CanvasFormat::R32Uint)
        && matches!(
            dimension,
            CanvasDimension::D2 | CanvasDimension::D2Array { .. }
        )
}

/// 根据画风中立的格式、维度与通用命名语义自动推荐默认 [`PassChannelRemap`]（严禁硬编码 PBR Pass 名称）。
#[must_use]
pub fn recommend_remap_for_canvas(
    format: CanvasFormat,
    dimension: CanvasDimension,
    canvas_name: &str,
) -> PassChannelRemap {
    match format {
        CanvasFormat::D32Float | CanvasFormat::D24UnormS8Uint | CanvasFormat::D32FloatS8Uint => {
            match dimension {
                CanvasDimension::D2Array { .. } => PassChannelRemap::ShadowCascade { layer: 0 },
                _ => PassChannelRemap::LinearDepth,
            }
        }
        CanvasFormat::R8Unorm | CanvasFormat::R16Float | CanvasFormat::R32Float => {
            PassChannelRemap::AoGrayscale
        }
        CanvasFormat::Rgba16Float
        | CanvasFormat::Rgba32Float
        | CanvasFormat::Rg16Float
        | CanvasFormat::Rg32Float => {
            let lower = canvas_name.to_ascii_lowercase();
            if lower.contains("normal") || lower.contains("nrm") {
                PassChannelRemap::WorldNormal
            } else {
                PassChannelRemap::HdrFalseColor
            }
        }
        CanvasFormat::Rgba8Unorm
        | CanvasFormat::Rgba8Srgb
        | CanvasFormat::Bgra8Unorm
        | CanvasFormat::Bgra8Srgb
        | CanvasFormat::R32Uint => PassChannelRemap::Rgb,
    }
}

/// 返回指定画布格式与维度支持的可视化重映射模式集合。
#[must_use]
pub fn supported_remaps_for_canvas(
    format: CanvasFormat,
    dimension: CanvasDimension,
) -> Vec<PassChannelRemap> {
    match format {
        CanvasFormat::D32Float | CanvasFormat::D24UnormS8Uint | CanvasFormat::D32FloatS8Uint => {
            match dimension {
                CanvasDimension::D2Array { .. } => vec![
                    PassChannelRemap::ShadowCascade { layer: 0 },
                    PassChannelRemap::LinearDepth,
                ],
                _ => vec![
                    PassChannelRemap::LinearDepth,
                    PassChannelRemap::ShadowCascade { layer: 0 },
                ],
            }
        }
        CanvasFormat::R8Unorm | CanvasFormat::R16Float | CanvasFormat::R32Float => {
            vec![PassChannelRemap::AoGrayscale, PassChannelRemap::Rgb]
        }
        CanvasFormat::Rgba16Float
        | CanvasFormat::Rgba32Float
        | CanvasFormat::Rg16Float
        | CanvasFormat::Rg32Float => vec![
            PassChannelRemap::HdrFalseColor,
            PassChannelRemap::WorldNormal,
            PassChannelRemap::Rgb,
            PassChannelRemap::Alpha,
        ],
        CanvasFormat::Rgba8Unorm
        | CanvasFormat::Rgba8Srgb
        | CanvasFormat::Bgra8Unorm
        | CanvasFormat::Bgra8Srgb => vec![
            PassChannelRemap::Rgb,
            PassChannelRemap::Alpha,
            PassChannelRemap::WorldNormal,
        ],
        CanvasFormat::R32Uint => Vec::new(),
    }
}

/// `debug_inspect_blit` 片元着色器 Push Constants 布局（严格 32 字节对齐）。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DebugInspectPushConstants {
    mode: u32,
    array_layer: u32,
    flags: u32,
    _pad0: u32,
    depth_near: f32,
    depth_far: f32,
    hdr_max_luminance: f32,
    _pad1: f32,
}

const FLAG_ENCODE_SRGB: u32 = 1 << 0;
const FLAG_REVERSE_Z: u32 = 1 << 1;
const FLAG_SOURCE_ALREADY_SRGB: u32 = 1 << 2;

/// 自检视 `output_canvas` 自身时使用的纯 GPU 临时拷贝图像，避免同一图像读写冒险。
struct ScratchCopyImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    format: vk::Format,
    extent: (u32, u32, u32),
    array_layers: u32,
    is_array: bool,
    aspect: vk::ImageAspectFlags,
}

impl ScratchCopyImage {
    fn create(
        ctx: &DeviceContext,
        format: vk::Format,
        extent: (u32, u32, u32),
        array_layers: u32,
        is_array: bool,
        aspect: vk::ImageAspectFlags,
    ) -> RenderResult<Self> {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: extent.0.max(1),
                height: extent.1.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(array_layers.max(1))
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { ctx.device.create_image(&image_info, None)? };
        let req = unsafe { ctx.device.get_image_memory_requirements(image) };
        let mem_type = match ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            Ok(idx) => idx,
            Err(err) => {
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(err);
            }
        };
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(err.into());
            }
        };
        if let Err(err) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                ctx.device.destroy_image(image, None);
                ctx.device.free_memory(memory, None);
            }
            return Err(err.into());
        }

        let sample_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) {
            vk::ImageAspectFlags::DEPTH
        } else {
            aspect
        };
        let view_type = if is_array {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: sample_aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: array_layers.max(1),
            });
        let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                unsafe {
                    ctx.device.destroy_image(image, None);
                    ctx.device.free_memory(memory, None);
                }
                return Err(err.into());
            }
        };

        Ok(Self {
            image,
            memory,
            view,
            format,
            extent,
            array_layers: array_layers.max(1),
            is_array,
            aspect,
        })
    }

    fn matches(
        &self,
        format: vk::Format,
        extent: (u32, u32, u32),
        array_layers: u32,
        is_array: bool,
        aspect: vk::ImageAspectFlags,
    ) -> bool {
        self.format == format
            && self.extent == extent
            && self.array_layers == array_layers.max(1)
            && self.is_array == is_array
            && self.aspect == aspect
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// 纯 GPU `debug_inspect_blit` 渲染器（零 CPU staging 回读，支持 2D 与 `D2Array` 中间画布可视化）。
pub(crate) struct DebugInspectBlitRenderer {
    vert_module: vk::ShaderModule,
    frag_2d_module: vk::ShaderModule,
    frag_2d_array_module: vk::ShaderModule,
    sampler: vk::Sampler,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    pipelines: BTreeMap<(vk::Format, bool), vk::Pipeline>,
    scratch_copy: Option<ScratchCopyImage>,
    destroyed: bool,
}

impl DebugInspectBlitRenderer {
    /// 初始化 `debug_inspect_blit` 共享着色器模块、采样器、描述符集与管线布局。
    pub(crate) fn new(device: &ash::Device) -> RenderResult<Self> {
        let create_module = |words: &[u32]| -> RenderResult<vk::ShaderModule> {
            let info = vk::ShaderModuleCreateInfo::default().code(words);
            Ok(unsafe { device.create_shader_module(&info, None)? })
        };

        let vert_module = create_module(DEBUG_INSPECT_VERT_SPV)?;
        let frag_2d_module = match create_module(DEBUG_INSPECT_FRAG_2D_SPV) {
            Ok(m) => m,
            Err(err) => {
                unsafe { device.destroy_shader_module(vert_module, None) };
                return Err(err);
            }
        };
        let frag_2d_array_module = match create_module(DEBUG_INSPECT_FRAG_2D_ARRAY_SPV) {
            Ok(m) => m,
            Err(err) => {
                unsafe {
                    device.destroy_shader_module(frag_2d_module, None);
                    device.destroy_shader_module(vert_module, None);
                }
                return Err(err);
            }
        };

        // 使用 NEAREST 采样器确保所有深度与浮点格式在全平台（含 Lavapipe）均满足采样过滤约束。
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(0.0);
        let sampler = match unsafe { device.create_sampler(&sampler_info, None) } {
            Ok(s) => s,
            Err(err) => {
                unsafe {
                    device.destroy_shader_module(frag_2d_array_module, None);
                    device.destroy_shader_module(frag_2d_module, None);
                    device.destroy_shader_module(vert_module, None);
                }
                return Err(err.into());
            }
        };

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        let dsl_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));
        let descriptor_set_layout =
            match unsafe { device.create_descriptor_set_layout(&dsl_info, None) } {
                Ok(l) => l,
                Err(err) => {
                    unsafe {
                        device.destroy_sampler(sampler, None);
                        device.destroy_shader_module(frag_2d_array_module, None);
                        device.destroy_shader_module(frag_2d_module, None);
                        device.destroy_shader_module(vert_module, None);
                    }
                    return Err(err.into());
                }
            };

        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(std::mem::size_of::<DebugInspectPushConstants>() as u32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&descriptor_set_layout))
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        let pipeline_layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
            Ok(pl) => pl,
            Err(err) => {
                unsafe {
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                    device.destroy_sampler(sampler, None);
                    device.destroy_shader_module(frag_2d_array_module, None);
                    device.destroy_shader_module(frag_2d_module, None);
                    device.destroy_shader_module(vert_module, None);
                }
                return Err(err.into());
            }
        };

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
        };
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(std::slice::from_ref(&pool_size));
        let descriptor_pool = match unsafe { device.create_descriptor_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                unsafe {
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                    device.destroy_sampler(sampler, None);
                    device.destroy_shader_module(frag_2d_array_module, None);
                    device.destroy_shader_module(frag_2d_module, None);
                    device.destroy_shader_module(vert_module, None);
                }
                return Err(err.into());
            }
        };

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&descriptor_set_layout));
        let descriptor_sets = match unsafe { device.allocate_descriptor_sets(&alloc_info) } {
            Ok(sets) => sets,
            Err(err) => {
                unsafe {
                    device.destroy_descriptor_pool(descriptor_pool, None);
                    device.destroy_pipeline_layout(pipeline_layout, None);
                    device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                    device.destroy_sampler(sampler, None);
                    device.destroy_shader_module(frag_2d_array_module, None);
                    device.destroy_shader_module(frag_2d_module, None);
                    device.destroy_shader_module(vert_module, None);
                }
                return Err(err.into());
            }
        };
        let Some(&descriptor_set) = descriptor_sets.first() else {
            unsafe {
                device.destroy_descriptor_pool(descriptor_pool, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(descriptor_set_layout, None);
                device.destroy_sampler(sampler, None);
                device.destroy_shader_module(frag_2d_array_module, None);
                device.destroy_shader_module(frag_2d_module, None);
                device.destroy_shader_module(vert_module, None);
            }
            return Err(RenderError::InvalidInput(
                "failed to allocate descriptor set for debug_inspect_blit".to_owned(),
            ));
        };

        Ok(Self {
            vert_module,
            frag_2d_module,
            frag_2d_array_module,
            sampler,
            descriptor_set_layout,
            pipeline_layout,
            descriptor_pool,
            descriptor_set,
            pipelines: BTreeMap::new(),
            scratch_copy: None,
            destroyed: false,
        })
    }

    /// 录制纯 GPU `debug_inspect_blit`（零 CPU 回读），返回源画布在 Blit 完成后的实际语义状态。
    #[expect(
        clippy::too_many_arguments,
        reason = "debug_inspect_blit requires explicit source/destination layout and format metadata"
    )]
    pub(crate) fn record_blit(
        &mut self,
        ctx: &DeviceContext,
        cmd: vk::CommandBuffer,
        source: ResolvedCanvas,
        source_format: CanvasFormat,
        source_dimension: CanvasDimension,
        source_current_state: ResourceState,
        destination: ResolvedCanvas,
        destination_current_state: ResourceState,
        target: &PassInspectionTarget,
    ) -> RenderResult<ResourceState> {
        let is_array = match source_dimension {
            CanvasDimension::D2 => false,
            CanvasDimension::D2Array { .. } => true,
            other => {
                return Err(RenderError::InvalidInput(format!(
                    "debug_inspect_blit only supports D2 and D2Array canvases, got {other:?}"
                )));
            }
        };
        let array_layer = target.effective_array_layer();
        if array_layer >= source.array_layers {
            return Err(RenderError::InvalidInput(format!(
                "inspection target array_layer {} out of bounds (layers = {})",
                array_layer, source.array_layers
            )));
        }

        let same_image = source.image == destination.image;
        let sample_view = if same_image {
            let needs_recreate = self.scratch_copy.as_ref().is_none_or(|s| {
                !s.matches(
                    source.format,
                    source.extent,
                    source.array_layers,
                    is_array,
                    source.aspect,
                )
            });
            if needs_recreate {
                if let Some(mut old) = self.scratch_copy.take() {
                    old.destroy(&ctx.device);
                }
                self.scratch_copy = Some(ScratchCopyImage::create(
                    ctx,
                    source.format,
                    source.extent,
                    source.array_layers,
                    is_array,
                    source.aspect,
                )?);
            }
            let scratch = self.scratch_copy.as_ref().ok_or_else(|| {
                RenderError::InvalidInput(
                    "debug_inspect_blit scratch copy image missing".to_owned(),
                )
            })?;

            let (src_old_layout, src_old_stage, src_old_access) = source_current_state.to_vk_sync();
            let (tsrc_layout, tsrc_stage, tsrc_access) = ResourceState::TransferSrc.to_vk_sync();
            let (tdst_layout, tdst_stage, tdst_access) = ResourceState::TransferDst.to_vk_sync();
            cmd_transition_images(
                &ctx.device,
                cmd,
                &[
                    ImageBarrierDesc {
                        image: source.image,
                        aspect: source.aspect,
                        src_stage: src_old_stage,
                        src_access: src_old_access,
                        dst_stage: tsrc_stage,
                        dst_access: tsrc_access,
                        old_layout: src_old_layout,
                        new_layout: tsrc_layout,
                        mip_levels: 1,
                        array_layers: source.array_layers,
                    },
                    ImageBarrierDesc {
                        image: scratch.image,
                        aspect: scratch.aspect,
                        src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                        src_access: vk::AccessFlags2::NONE,
                        dst_stage: tdst_stage,
                        dst_access: tdst_access,
                        old_layout: vk::ImageLayout::UNDEFINED,
                        new_layout: tdst_layout,
                        mip_levels: 1,
                        array_layers: scratch.array_layers,
                    },
                ],
            );

            let copy_region = vk::ImageCopy {
                src_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: source.aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: source.array_layers,
                },
                src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                dst_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: scratch.aspect,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: scratch.array_layers,
                },
                dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                extent: vk::Extent3D {
                    width: source.extent.0.max(1),
                    height: source.extent.1.max(1),
                    depth: 1,
                },
            };
            unsafe {
                ctx.device.cmd_copy_image(
                    cmd,
                    source.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    scratch.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    std::slice::from_ref(&copy_region),
                );
            }

            let (read_layout, read_stage, read_access) =
                ResourceState::FragmentShaderRead.to_vk_sync();
            let (write_layout, write_stage, write_access) =
                ResourceState::ColorAttachmentWrite.to_vk_sync();
            cmd_transition_images(
                &ctx.device,
                cmd,
                &[
                    ImageBarrierDesc {
                        image: scratch.image,
                        aspect: scratch.aspect,
                        src_stage: tdst_stage,
                        src_access: tdst_access,
                        dst_stage: read_stage,
                        dst_access: read_access,
                        old_layout: tdst_layout,
                        new_layout: read_layout,
                        mip_levels: 1,
                        array_layers: scratch.array_layers,
                    },
                    ImageBarrierDesc {
                        image: destination.image,
                        aspect: destination.aspect,
                        src_stage: tsrc_stage,
                        src_access: tsrc_access,
                        dst_stage: write_stage,
                        dst_access: write_access,
                        old_layout: tsrc_layout,
                        new_layout: write_layout,
                        mip_levels: 1,
                        array_layers: destination.array_layers,
                    },
                ],
            );
            scratch.view
        } else {
            let mut barriers = Vec::with_capacity(2);
            if source_current_state != ResourceState::FragmentShaderRead {
                let (old_layout, src_stage, src_access) = source_current_state.to_vk_sync();
                let (new_layout, dst_stage, dst_access) =
                    ResourceState::FragmentShaderRead.to_vk_sync();
                barriers.push(ImageBarrierDesc {
                    image: source.image,
                    aspect: source.aspect,
                    src_stage,
                    src_access,
                    dst_stage,
                    dst_access,
                    old_layout,
                    new_layout,
                    mip_levels: 1,
                    array_layers: source.array_layers,
                });
            }
            if destination_current_state != ResourceState::ColorAttachmentWrite {
                let (old_layout, src_stage, src_access) = destination_current_state.to_vk_sync();
                let (new_layout, dst_stage, dst_access) =
                    ResourceState::ColorAttachmentWrite.to_vk_sync();
                barriers.push(ImageBarrierDesc {
                    image: destination.image,
                    aspect: destination.aspect,
                    src_stage,
                    src_access,
                    dst_stage,
                    dst_access,
                    old_layout,
                    new_layout,
                    mip_levels: 1,
                    array_layers: destination.array_layers,
                });
            } else {
                // 目标画布虽已处于 COLOR_ATTACHMENT_OPTIMAL，仍需确保前序写入对 Blit 覆盖可见。
                let (layout, stage, access) = ResourceState::ColorAttachmentWrite.to_vk_sync();
                barriers.push(ImageBarrierDesc {
                    image: destination.image,
                    aspect: destination.aspect,
                    src_stage: stage,
                    src_access: access,
                    dst_stage: stage,
                    dst_access: access,
                    old_layout: layout,
                    new_layout: layout,
                    mip_levels: 1,
                    array_layers: destination.array_layers,
                });
            }
            if !barriers.is_empty() {
                cmd_transition_images(&ctx.device, cmd, &barriers);
            }
            source.sampled_view
        };

        let image_info = vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(sample_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&image_info));
        unsafe {
            ctx.device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }

        let pipeline = self.ensure_pipeline(&ctx.device, destination.format, is_array)?;

        let mut flags = 0_u32;
        if !is_vk_srgb_format(destination.format) {
            flags |= FLAG_ENCODE_SRGB;
        }
        if target.reverse_z {
            flags |= FLAG_REVERSE_Z;
        }
        if matches!(
            source_format,
            CanvasFormat::Rgba8Srgb | CanvasFormat::Bgra8Srgb
        ) {
            // 硬件 sRGB 格式在采样时已由 Vulkan 自动解码为线性，不需要额外反解码。
            flags &= !FLAG_SOURCE_ALREADY_SRGB;
        }

        let push = DebugInspectPushConstants {
            mode: target.remap.as_shader_mode(),
            array_layer,
            flags,
            _pad0: 0,
            depth_near: target.depth_near,
            depth_far: target.depth_far,
            hdr_max_luminance: target.hdr_max_luminance,
            _pad1: 0.0,
        };

        let out_w = destination.extent.0.max(1);
        let out_h = destination.extent.1.max(1);
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: out_w,
                height: out_h,
            },
        };
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(destination.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE);
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: out_w as f32,
            height: out_h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };

        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            ctx.device
                .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            ctx.device
                .cmd_set_scissor(cmd, 0, std::slice::from_ref(&render_area));
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                std::slice::from_ref(&self.descriptor_set),
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&push),
            );
            ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
            ctx.device.cmd_end_rendering(cmd);
        }

        // 若目标画布原终态并非 ColorAttachmentWrite（例如 ComputeStorageWrite / TransferDst），恢复其终态布局。
        let destination_final_state = if destination_current_state
            != ResourceState::ColorAttachmentWrite
            && destination_current_state != ResourceState::Undefined
        {
            let (old_layout, src_stage, src_access) =
                ResourceState::ColorAttachmentWrite.to_vk_sync();
            let (new_layout, dst_stage, dst_access) = destination_current_state.to_vk_sync();
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: destination.image,
                    aspect: destination.aspect,
                    src_stage,
                    src_access,
                    dst_stage,
                    dst_access,
                    old_layout,
                    new_layout,
                    mip_levels: 1,
                    array_layers: destination.array_layers,
                },
            );
            destination_current_state
        } else {
            ResourceState::ColorAttachmentWrite
        };

        Ok(if same_image {
            destination_final_state
        } else {
            ResourceState::FragmentShaderRead
        })
    }

    fn ensure_pipeline(
        &mut self,
        device: &ash::Device,
        color_format: vk::Format,
        is_array: bool,
    ) -> RenderResult<vk::Pipeline> {
        let key = (color_format, is_array);
        if let Some(&pipeline) = self.pipelines.get(&key) {
            return Ok(pipeline);
        }

        let entry_name = c"main";
        let frag_module = if is_array {
            self.frag_2d_array_module
        } else {
            self.frag_2d_module
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vert_module)
                .name(entry_name),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_module)
                .name(entry_name),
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
        let color_blend_att = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false);
        let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&color_blend_att));
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        let color_formats = [color_format];
        let mut rendering_info =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

        let create_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .color_blend_state(&color_blending)
            .dynamic_state(&dynamic_state)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering_info);

        let pipelines = unsafe {
            device
                .create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&create_info),
                    None,
                )
                .map_err(|(_, err)| RenderError::Vulkan(err))?
        };
        let Some(&pipeline) = pipelines.first() else {
            return Err(RenderError::InvalidInput(
                "create_graphics_pipelines returned empty slice for debug_inspect_blit".to_owned(),
            ));
        };
        self.pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    /// 显式销毁全部 Vulkan 管线、描述符池、采样器、着色器模块与可选自拷贝图像（可幂等调用）。
    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        if let Some(mut scratch) = self.scratch_copy.take() {
            scratch.destroy(device);
        }
        for pipeline in std::mem::take(&mut self.pipelines).into_values() {
            unsafe { device.destroy_pipeline(pipeline, None) };
        }
        unsafe {
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_shader_module(self.frag_2d_array_module, None);
            device.destroy_shader_module(self.frag_2d_module, None);
            device.destroy_shader_module(self.vert_module, None);
        }
    }
}

/// 判断目标 Vulkan 像素格式是否为硬件自动 sRGB 编码格式。
const fn is_vk_srgb_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB | vk::Format::A8B8G8R8_SRGB_PACK32
    )
}

#[rustfmt::skip]
const DEBUG_INSPECT_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000031, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001f, 0x0000002a,
    0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00030047, 0x0000001d, 0x00000002, 0x00050048,
    0x0000001d, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000001d, 0x00000001, 0x0000000b,
    0x00000001, 0x00050048, 0x0000001d, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001d,
    0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000002a, 0x0000001e, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020,
    0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b,
    0x0000000a, 0x0000000e, 0x00000001, 0x00020014, 0x0000000f, 0x0004002b, 0x00000006, 0x00000011,
    0x40400000, 0x0004002b, 0x00000006, 0x00000012, 0xbf800000, 0x0004002b, 0x0000000a, 0x00000015,
    0x00000002, 0x00040017, 0x00000019, 0x00000006, 0x00000004, 0x00040015, 0x0000001a, 0x00000020,
    0x00000000, 0x0004002b, 0x0000001a, 0x0000001b, 0x00000001, 0x0004001c, 0x0000001c, 0x00000006,
    0x0000001b, 0x0006001e, 0x0000001d, 0x00000019, 0x00000006, 0x0000001c, 0x0000001c, 0x00040020,
    0x0000001e, 0x00000003, 0x0000001d, 0x0004003b, 0x0000001e, 0x0000001f, 0x00000003, 0x0004002b,
    0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x00000006, 0x00000022, 0x00000000, 0x0004002b,
    0x00000006, 0x00000023, 0x3f800000, 0x00040020, 0x00000027, 0x00000003, 0x00000019, 0x00040020,
    0x00000029, 0x00000003, 0x00000007, 0x0004003b, 0x00000029, 0x0000002a, 0x00000003, 0x0004002b,
    0x00000006, 0x0000002c, 0x3f000000, 0x0005002c, 0x00000007, 0x00000030, 0x0000002c, 0x0000002c,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d,
    0x0000000a, 0x0000000d, 0x0000000c, 0x000500aa, 0x0000000f, 0x00000010, 0x0000000d, 0x0000000e,
    0x000600a9, 0x00000006, 0x00000013, 0x00000010, 0x00000011, 0x00000012, 0x000500aa, 0x0000000f,
    0x00000016, 0x0000000d, 0x00000015, 0x000600a9, 0x00000006, 0x00000017, 0x00000016, 0x00000011,
    0x00000012, 0x00050050, 0x00000007, 0x00000018, 0x00000013, 0x00000017, 0x00070050, 0x00000019,
    0x00000026, 0x00000013, 0x00000017, 0x00000022, 0x00000023, 0x00050041, 0x00000027, 0x00000028,
    0x0000001f, 0x00000020, 0x0003003e, 0x00000028, 0x00000026, 0x0005008e, 0x00000007, 0x0000002d,
    0x00000018, 0x0000002c, 0x00050081, 0x00000007, 0x0000002f, 0x0000002d, 0x00000030, 0x0003003e,
    0x0000002a, 0x0000002f, 0x000100fd, 0x00010038,
];
// DEBUG_INSPECT_VERT_SPV: 228 words
#[rustfmt::skip]
const DEBUG_INSPECT_FRAG_2D_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000035c, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x000000c1, 0x000001ba, 0x000001be,
    0x000001c2, 0x00030010, 0x00000004, 0x00000007, 0x00030047, 0x000000bf, 0x00000002, 0x00050048,
    0x000000bf, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x000000bf, 0x00000001, 0x00000023,
    0x00000008, 0x00050048, 0x000000bf, 0x00000002, 0x00000023, 0x00000010, 0x00050048, 0x000000bf,
    0x00000003, 0x00000023, 0x00000014, 0x00050048, 0x000000bf, 0x00000004, 0x00000023, 0x00000018,
    0x00040047, 0x000001ba, 0x0000001e, 0x00000000, 0x00040047, 0x000001be, 0x00000021, 0x00000000,
    0x00040047, 0x000001be, 0x00000022, 0x00000000, 0x00040047, 0x000001c2, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000003, 0x00040017, 0x00000015, 0x00000006, 0x00000004,
    0x0004002b, 0x00000006, 0x0000001d, 0x00000000, 0x0006002c, 0x00000007, 0x0000001e, 0x0000001d,
    0x0000001d, 0x0000001d, 0x0004002b, 0x00000006, 0x0000001f, 0x3f800000, 0x0006002c, 0x00000007,
    0x00000020, 0x0000001f, 0x0000001f, 0x0000001f, 0x00020014, 0x00000022, 0x00040017, 0x00000023,
    0x00000022, 0x00000003, 0x0004002b, 0x00000006, 0x00000027, 0x3b4d2e1c, 0x0006002c, 0x00000007,
    0x00000028, 0x00000027, 0x00000027, 0x00000027, 0x0004002b, 0x00000006, 0x0000002c, 0x414eb852,
    0x0004002b, 0x00000006, 0x0000002f, 0x3f870a3d, 0x0004002b, 0x00000006, 0x00000031, 0x3ed55555,
    0x0006002c, 0x00000007, 0x00000032, 0x00000031, 0x00000031, 0x00000031, 0x0004002b, 0x00000006,
    0x00000035, 0x3d6147ae, 0x0004002b, 0x00000006, 0x00000043, 0x3d25aee6, 0x0006002c, 0x00000007,
    0x00000044, 0x00000043, 0x00000043, 0x00000043, 0x0004002b, 0x00000006, 0x00000050, 0x4019999a,
    0x0006002c, 0x00000007, 0x00000051, 0x00000050, 0x00000050, 0x00000050, 0x0004002b, 0x00000006,
    0x0000005a, 0x3ca3d70a, 0x0004002b, 0x00000006, 0x0000005b, 0x3d23d70a, 0x0004002b, 0x00000006,
    0x0000005c, 0x3e4ccccd, 0x0006002c, 0x00000007, 0x0000005d, 0x0000005a, 0x0000005b, 0x0000005c,
    0x0004002b, 0x00000006, 0x0000005f, 0x3eb33333, 0x0004002b, 0x00000006, 0x00000060, 0x3f666666,
    0x0006002c, 0x00000007, 0x00000061, 0x0000001d, 0x0000005f, 0x00000060, 0x0004002b, 0x00000006,
    0x00000063, 0x3f4ccccd, 0x0004002b, 0x00000006, 0x00000064, 0x3f400000, 0x0006002c, 0x00000007,
    0x00000065, 0x0000001d, 0x00000063, 0x00000064, 0x0006002c, 0x00000007, 0x00000067, 0x0000005c,
    0x00000060, 0x0000005c, 0x0004002b, 0x00000006, 0x00000069, 0x3f59999a, 0x0004002b, 0x00000006,
    0x0000006a, 0x3d4ccccd, 0x0006002c, 0x00000007, 0x0000006b, 0x0000001f, 0x00000069, 0x0000006a,
    0x0004002b, 0x00000006, 0x0000006d, 0x3e19999a, 0x0006002c, 0x00000007, 0x0000006e, 0x0000001f,
    0x0000006d, 0x0000006a, 0x0004002b, 0x00000006, 0x0000007d, 0x3ecccccd, 0x0004002b, 0x00000006,
    0x0000008b, 0x3f19999a, 0x0004002b, 0x00000006, 0x000000a6, 0x3f733333, 0x00040015, 0x000000be,
    0x00000020, 0x00000000, 0x0007001e, 0x000000bf, 0x000000be, 0x000000be, 0x00000006, 0x00000006,
    0x00000006, 0x00040020, 0x000000c0, 0x00000009, 0x000000bf, 0x0004003b, 0x000000c0, 0x000000c1,
    0x00000009, 0x00040015, 0x000000c2, 0x00000020, 0x00000001, 0x00040020, 0x000000c4, 0x00000009,
    0x000000be, 0x0004002b, 0x000000be, 0x000000c7, 0x00000001, 0x0004002b, 0x000000be, 0x000000c9,
    0x00000000, 0x0004002b, 0x000000be, 0x000000ce, 0x00000002, 0x0004002b, 0x000000be, 0x000000d4,
    0x00000004, 0x0003002a, 0x00000022, 0x000000d9, 0x0004002b, 0x000000c2, 0x000000da, 0x00000000,
    0x00030029, 0x00000022, 0x000000e9, 0x0004002b, 0x000000be, 0x000000f5, 0x00000003, 0x00040020,
    0x00000107, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x0000010a, 0x358637bd, 0x0004002b,
    0x00000006, 0x00000111, 0x3f8020c5, 0x0004002b, 0x00000006, 0x0000011a, 0x33d6bf95, 0x0004002b,
    0x00000006, 0x00000139, 0x3f7ffffe, 0x0004002b, 0x00000006, 0x00000166, 0x322bcc77, 0x0004002b,
    0x00000006, 0x0000016d, 0x3f000000, 0x0004002b, 0x000000be, 0x00000182, 0x00000005, 0x0004002b,
    0x00000006, 0x00000193, 0x3e59b3d0, 0x0004002b, 0x00000006, 0x00000194, 0x3f371759, 0x0004002b,
    0x00000006, 0x00000195, 0x3d93dd98, 0x0006002c, 0x00000007, 0x00000196, 0x00000193, 0x00000194,
    0x00000195, 0x00040020, 0x000001b9, 0x00000003, 0x00000015, 0x0004003b, 0x000001b9, 0x000001ba,
    0x00000003, 0x00090019, 0x000001bb, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000,
    0x00000001, 0x00000000, 0x0003001b, 0x000001bc, 0x000001bb, 0x00040020, 0x000001bd, 0x00000000,
    0x000001bc, 0x0004003b, 0x000001bd, 0x000001be, 0x00000000, 0x00040017, 0x000001c0, 0x00000006,
    0x00000002, 0x00040020, 0x000001c1, 0x00000001, 0x000001c0, 0x0004003b, 0x000001c1, 0x000001c2,
    0x00000001, 0x0006002c, 0x00000007, 0x00000351, 0x00000035, 0x00000035, 0x00000035, 0x0006002c,
    0x00000007, 0x00000353, 0x0000016d, 0x0000016d, 0x0000016d, 0x0004002b, 0x00000006, 0x00000354,
    0x41a00000, 0x0004002b, 0x00000006, 0x00000355, 0x40d55555, 0x0004002b, 0x00000006, 0x00000356,
    0x40a00000, 0x0004002b, 0x00000006, 0x00000357, 0x3d9e8391, 0x0006002c, 0x00000007, 0x00000358,
    0x00000357, 0x00000357, 0x00000357, 0x0004002b, 0x00000006, 0x00000359, 0x3f72a76f, 0x0006002c,
    0x00000007, 0x0000035a, 0x00000359, 0x00000359, 0x00000359, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x000001bc, 0x000001bf, 0x000001be,
    0x0004003d, 0x000001c0, 0x000001c3, 0x000001c2, 0x00050057, 0x00000015, 0x000001c4, 0x000001bf,
    0x000001c3, 0x00050041, 0x000000c4, 0x000001e8, 0x000000c1, 0x000000c7, 0x0004003d, 0x000000be,
    0x000001e9, 0x000001e8, 0x000500c7, 0x000000be, 0x000001ea, 0x000001e9, 0x000000c7, 0x000500ab,
    0x00000022, 0x000001eb, 0x000001ea, 0x000000c9, 0x000500c7, 0x000000be, 0x000001ee, 0x000001e9,
    0x000000ce, 0x000500ab, 0x00000022, 0x000001ef, 0x000001ee, 0x000000c9, 0x000500c7, 0x000000be,
    0x000001f2, 0x000001e9, 0x000000d4, 0x000500ab, 0x00000022, 0x000001f3, 0x000001f2, 0x000000c9,
    0x00050041, 0x000000c4, 0x000001f4, 0x000000c1, 0x000000da, 0x0004003d, 0x000000be, 0x000001f5,
    0x000001f4, 0x000500aa, 0x00000022, 0x000001f6, 0x000001f5, 0x000000c9, 0x000300f7, 0x0000029c,
    0x00000000, 0x000400fa, 0x000001f6, 0x000001f7, 0x00000204, 0x000200f8, 0x00000204, 0x000500aa,
    0x00000022, 0x00000207, 0x000001f5, 0x000000c7, 0x000300f7, 0x0000029b, 0x00000000, 0x000400fa,
    0x00000207, 0x00000208, 0x0000020e, 0x000200f8, 0x0000020e, 0x000500aa, 0x00000022, 0x00000211,
    0x000001f5, 0x000000ce, 0x000300f7, 0x0000029a, 0x00000000, 0x000400fa, 0x00000211, 0x00000212,
    0x0000025b, 0x000200f8, 0x0000025b, 0x000500aa, 0x00000022, 0x0000025e, 0x000001f5, 0x000000f5,
    0x000300f7, 0x00000299, 0x00000000, 0x000400fa, 0x0000025e, 0x0000025f, 0x00000270, 0x000200f8,
    0x00000270, 0x000500aa, 0x00000022, 0x00000273, 0x000001f5, 0x000000d4, 0x000300f7, 0x00000298,
    0x00000000, 0x000400fa, 0x00000273, 0x00000274, 0x0000027a, 0x000200f8, 0x0000027a, 0x000500aa,
    0x00000022, 0x0000027d, 0x000001f5, 0x00000182, 0x000300f7, 0x00000297, 0x00000000, 0x000400fa,
    0x0000027d, 0x0000027e, 0x00000284, 0x000200f8, 0x00000284, 0x0008004f, 0x00000007, 0x00000286,
    0x000001c4, 0x000001c4, 0x00000000, 0x00000001, 0x00000002, 0x0007000c, 0x00000007, 0x00000287,
    0x00000001, 0x00000028, 0x00000286, 0x0000001e, 0x00050094, 0x00000006, 0x00000289, 0x00000287,
    0x00000196, 0x00050041, 0x00000107, 0x0000028a, 0x000000c1, 0x000000d4, 0x0004003d, 0x00000006,
    0x0000028b, 0x0000028a, 0x0007000c, 0x00000006, 0x0000028c, 0x00000001, 0x00000028, 0x0000028b,
    0x0000001f, 0x00050081, 0x00000006, 0x0000028e, 0x0000001f, 0x00000289, 0x0006000c, 0x00000006,
    0x0000028f, 0x00000001, 0x0000001e, 0x0000028e, 0x00050081, 0x00000006, 0x00000291, 0x0000001f,
    0x0000028c, 0x0006000c, 0x00000006, 0x00000292, 0x00000001, 0x0000001e, 0x00000291, 0x00050088,
    0x00000006, 0x00000293, 0x0000028f, 0x00000292, 0x0008000c, 0x00000006, 0x00000294, 0x00000001,
    0x0000002b, 0x00000293, 0x0000001d, 0x0000001f, 0x000300f7, 0x0000030f, 0x00000000, 0x000300fb,
    0x000000c9, 0x000002cc, 0x000200f8, 0x000002cc, 0x000500b8, 0x00000022, 0x000002ce, 0x00000294,
    0x0000005c, 0x000300f7, 0x0000030e, 0x00000000, 0x000400fa, 0x000002ce, 0x000002cf, 0x000002d6,
    0x000200f8, 0x000002d6, 0x000500b8, 0x00000022, 0x000002d8, 0x00000294, 0x0000007d, 0x000300f7,
    0x0000030d, 0x00000000, 0x000400fa, 0x000002d8, 0x000002d9, 0x000002e1, 0x000200f8, 0x000002e1,
    0x000500b8, 0x00000022, 0x000002e3, 0x00000294, 0x0000008b, 0x000300f7, 0x0000030c, 0x00000000,
    0x000400fa, 0x000002e3, 0x000002e4, 0x000002ec, 0x000200f8, 0x000002ec, 0x000500b8, 0x00000022,
    0x000002ee, 0x00000294, 0x00000063, 0x000300f7, 0x0000030b, 0x00000000, 0x000400fa, 0x000002ee,
    0x000002ef, 0x000002f7, 0x000200f8, 0x000002f7, 0x000500b8, 0x00000022, 0x000002f9, 0x00000294,
    0x000000a6, 0x000300f7, 0x0000030a, 0x00000000, 0x000400fa, 0x000002f9, 0x000002fa, 0x00000302,
    0x000200f8, 0x00000302, 0x00050083, 0x00000006, 0x00000306, 0x00000294, 0x000000a6, 0x00050085,
    0x00000006, 0x00000307, 0x00000306, 0x00000354, 0x00060050, 0x00000007, 0x00000308, 0x00000307,
    0x00000307, 0x00000307, 0x0008000c, 0x00000007, 0x00000309, 0x00000001, 0x0000002e, 0x0000006e,
    0x00000020, 0x00000308, 0x000200f9, 0x0000030f, 0x000200f8, 0x000002fa, 0x00050083, 0x00000006,
    0x000002fe, 0x00000294, 0x00000063, 0x00050085, 0x00000006, 0x000002ff, 0x000002fe, 0x00000355,
    0x00060050, 0x00000007, 0x00000300, 0x000002ff, 0x000002ff, 0x000002ff, 0x0008000c, 0x00000007,
    0x00000301, 0x00000001, 0x0000002e, 0x0000006b, 0x0000006e, 0x00000300, 0x000200f9, 0x0000030f,
    0x000200f8, 0x0000030a, 0x000100ff, 0x000200f8, 0x000002ef, 0x00050083, 0x00000006, 0x000002f3,
    0x00000294, 0x0000008b, 0x00050085, 0x00000006, 0x000002f4, 0x000002f3, 0x00000356, 0x00060050,
    0x00000007, 0x000002f5, 0x000002f4, 0x000002f4, 0x000002f4, 0x0008000c, 0x00000007, 0x000002f6,
    0x00000001, 0x0000002e, 0x00000067, 0x0000006b, 0x000002f5, 0x000200f9, 0x0000030f, 0x000200f8,
    0x0000030b, 0x000100ff, 0x000200f8, 0x000002e4, 0x00050083, 0x00000006, 0x000002e8, 0x00000294,
    0x0000007d, 0x00050085, 0x00000006, 0x000002e9, 0x000002e8, 0x00000356, 0x00060050, 0x00000007,
    0x000002ea, 0x000002e9, 0x000002e9, 0x000002e9, 0x0008000c, 0x00000007, 0x000002eb, 0x00000001,
    0x0000002e, 0x00000065, 0x00000067, 0x000002ea, 0x000200f9, 0x0000030f, 0x000200f8, 0x0000030c,
    0x000100ff, 0x000200f8, 0x000002d9, 0x00050083, 0x00000006, 0x000002dd, 0x00000294, 0x0000005c,
    0x00050085, 0x00000006, 0x000002de, 0x000002dd, 0x00000356, 0x00060050, 0x00000007, 0x000002df,
    0x000002de, 0x000002de, 0x000002de, 0x0008000c, 0x00000007, 0x000002e0, 0x00000001, 0x0000002e,
    0x00000061, 0x00000065, 0x000002df, 0x000200f9, 0x0000030f, 0x000200f8, 0x0000030d, 0x000100ff,
    0x000200f8, 0x000002cf, 0x00050085, 0x00000006, 0x000002d3, 0x00000294, 0x00000356, 0x00060050,
    0x00000007, 0x000002d4, 0x000002d3, 0x000002d3, 0x000002d3, 0x0008000c, 0x00000007, 0x000002d5,
    0x00000001, 0x0000002e, 0x0000005d, 0x00000061, 0x000002d4, 0x000200f9, 0x0000030f, 0x000200f8,
    0x0000030e, 0x000100ff, 0x000200f8, 0x0000030f, 0x000f00f5, 0x00000007, 0x00000326, 0x000002d5,
    0x000002cf, 0x000002e0, 0x000002d9, 0x000002eb, 0x000002e4, 0x000002f6, 0x000002ef, 0x00000301,
    0x000002fa, 0x00000309, 0x00000302, 0x000200f9, 0x00000297, 0x000200f8, 0x0000027e, 0x00050051,
    0x00000006, 0x00000280, 0x000001c4, 0x00000000, 0x0008000c, 0x00000006, 0x00000281, 0x00000001,
    0x0000002b, 0x00000280, 0x0000001d, 0x0000001f, 0x00060050, 0x00000007, 0x00000283, 0x00000281,
    0x00000281, 0x00000281, 0x000200f9, 0x00000297, 0x000200f8, 0x00000297, 0x000700f5, 0x00000007,
    0x0000034c, 0x00000283, 0x0000027e, 0x00000326, 0x0000030f, 0x000200f9, 0x00000298, 0x000200f8,
    0x00000274, 0x00050051, 0x00000006, 0x00000276, 0x000001c4, 0x00000000, 0x0008000c, 0x00000006,
    0x00000277, 0x00000001, 0x0000002b, 0x00000276, 0x0000001d, 0x0000001f, 0x00060050, 0x00000007,
    0x00000279, 0x00000277, 0x00000277, 0x00000277, 0x000200f9, 0x00000298, 0x000200f8, 0x00000298,
    0x000700f5, 0x00000007, 0x0000034b, 0x00000279, 0x00000274, 0x0000034c, 0x00000297, 0x000200f9,
    0x00000299, 0x000200f8, 0x0000025f, 0x0008004f, 0x00000007, 0x00000261, 0x000001c4, 0x000001c4,
    0x00000000, 0x00000001, 0x00000002, 0x00050094, 0x00000006, 0x00000264, 0x00000261, 0x00000261,
    0x000500ba, 0x00000022, 0x00000266, 0x00000264, 0x00000166, 0x000300f7, 0x0000026e, 0x00000000,
    0x000400fa, 0x00000266, 0x00000267, 0x0000026d, 0x000200f8, 0x0000026d, 0x000200f9, 0x0000026e,
    0x000200f8, 0x00000267, 0x0006000c, 0x00000007, 0x00000269, 0x00000001, 0x00000045, 0x00000261,
    0x0005008e, 0x00000007, 0x0000026a, 0x00000269, 0x0000016d, 0x00050081, 0x00000007, 0x0000026c,
    0x0000026a, 0x00000353, 0x000200f9, 0x0000026e, 0x000200f8, 0x0000026e, 0x000700f5, 0x00000007,
    0x00000327, 0x0000026c, 0x00000267, 0x0000001e, 0x0000026d, 0x000200f9, 0x00000299, 0x000200f8,
    0x00000299, 0x000700f5, 0x00000007, 0x0000034a, 0x00000327, 0x0000026e, 0x0000034b, 0x00000298,
    0x000200f9, 0x0000029a, 0x000200f8, 0x00000212, 0x00050051, 0x00000006, 0x00000214, 0x000001c4,
    0x00000000, 0x0008000c, 0x00000006, 0x00000215, 0x00000001, 0x0000002b, 0x00000214, 0x0000001d,
    0x0000001f, 0x00050041, 0x00000107, 0x00000216, 0x000000c1, 0x000000ce, 0x0004003d, 0x00000006,
    0x00000217, 0x00000216, 0x0007000c, 0x00000006, 0x00000218, 0x00000001, 0x00000028, 0x00000217,
    0x0000010a, 0x00050041, 0x00000107, 0x00000219, 0x000000c1, 0x000000f5, 0x0004003d, 0x00000006,
    0x0000021a, 0x00000219, 0x00050085, 0x00000006, 0x0000021c, 0x00000218, 0x00000111, 0x00050081,
    0x00000006, 0x0000021d, 0x0000021c, 0x0000010a, 0x0007000c, 0x00000006, 0x0000021e, 0x00000001,
    0x00000028, 0x0000021a, 0x0000021d, 0x000300f7, 0x00000258, 0x00000000, 0x000400fa, 0x000001ef,
    0x00000220, 0x0000023c, 0x000200f8, 0x0000023c, 0x000500b8, 0x00000022, 0x0000023e, 0x00000215,
    0x00000139, 0x000300f7, 0x00000257, 0x00000000, 0x000400fa, 0x0000023e, 0x0000023f, 0x00000257,
    0x000200f8, 0x0000023f, 0x00050085, 0x00000006, 0x00000242, 0x00000218, 0x0000021e, 0x00050083,
    0x00000006, 0x00000247, 0x0000021e, 0x00000218, 0x00050085, 0x00000006, 0x00000248, 0x00000215,
    0x00000247, 0x00050083, 0x00000006, 0x00000249, 0x0000021e, 0x00000248, 0x0007000c, 0x00000006,
    0x0000024a, 0x00000001, 0x00000028, 0x00000249, 0x0000010a, 0x00050088, 0x00000006, 0x0000024b,
    0x00000242, 0x0000024a, 0x00050083, 0x00000006, 0x0000024e, 0x0000024b, 0x00000218, 0x0007000c,
    0x00000006, 0x00000252, 0x00000001, 0x00000028, 0x00000247, 0x0000010a, 0x00050088, 0x00000006,
    0x00000253, 0x0000024e, 0x00000252, 0x0008000c, 0x00000006, 0x00000254, 0x00000001, 0x0000002b,
    0x00000253, 0x0000001d, 0x0000001f, 0x00050083, 0x00000006, 0x00000256, 0x0000001f, 0x00000254,
    0x000200f9, 0x00000257, 0x000200f8, 0x00000257, 0x000700f5, 0x00000006, 0x0000032a, 0x0000001d,
    0x0000023c, 0x00000256, 0x0000023f, 0x000200f9, 0x00000258, 0x000200f8, 0x00000220, 0x000500ba,
    0x00000022, 0x00000222, 0x00000215, 0x0000011a, 0x000300f7, 0x0000023b, 0x00000000, 0x000400fa,
    0x00000222, 0x00000223, 0x0000023b, 0x000200f8, 0x00000223, 0x00050085, 0x00000006, 0x00000226,
    0x00000218, 0x0000021e, 0x00050083, 0x00000006, 0x0000022b, 0x0000021e, 0x00000218, 0x00050085,
    0x00000006, 0x0000022c, 0x00000215, 0x0000022b, 0x00050081, 0x00000006, 0x0000022d, 0x00000218,
    0x0000022c, 0x0007000c, 0x00000006, 0x0000022e, 0x00000001, 0x00000028, 0x0000022d, 0x0000010a,
    0x00050088, 0x00000006, 0x0000022f, 0x00000226, 0x0000022e, 0x00050083, 0x00000006, 0x00000232,
    0x0000022f, 0x00000218, 0x0007000c, 0x00000006, 0x00000236, 0x00000001, 0x00000028, 0x0000022b,
    0x0000010a, 0x00050088, 0x00000006, 0x00000237, 0x00000232, 0x00000236, 0x0008000c, 0x00000006,
    0x00000238, 0x00000001, 0x0000002b, 0x00000237, 0x0000001d, 0x0000001f, 0x00050083, 0x00000006,
    0x0000023a, 0x0000001f, 0x00000238, 0x000200f9, 0x0000023b, 0x000200f8, 0x0000023b, 0x000700f5,
    0x00000006, 0x00000329, 0x0000001d, 0x00000220, 0x0000023a, 0x00000223, 0x000200f9, 0x00000258,
    0x000200f8, 0x00000258, 0x000700f5, 0x00000006, 0x00000328, 0x00000329, 0x0000023b, 0x0000032a,
    0x00000257, 0x00060050, 0x00000007, 0x0000025a, 0x00000328, 0x00000328, 0x00000328, 0x000200f9,
    0x0000029a, 0x000200f8, 0x0000029a, 0x000700f5, 0x00000007, 0x00000349, 0x0000025a, 0x00000258,
    0x0000034a, 0x00000299, 0x000200f9, 0x0000029b, 0x000200f8, 0x00000208, 0x00050051, 0x00000006,
    0x0000020a, 0x000001c4, 0x00000003, 0x0008000c, 0x00000006, 0x0000020b, 0x00000001, 0x0000002b,
    0x0000020a, 0x0000001d, 0x0000001f, 0x00060050, 0x00000007, 0x0000020d, 0x0000020b, 0x0000020b,
    0x0000020b, 0x000200f9, 0x0000029b, 0x000200f8, 0x0000029b, 0x000700f5, 0x00000007, 0x00000348,
    0x0000020d, 0x00000208, 0x00000349, 0x0000029a, 0x000200f9, 0x0000029c, 0x000200f8, 0x000001f7,
    0x0008004f, 0x00000007, 0x000001f9, 0x000001c4, 0x000001c4, 0x00000000, 0x00000001, 0x00000002,
    0x0008000c, 0x00000007, 0x000001fa, 0x00000001, 0x0000002b, 0x000001f9, 0x0000001e, 0x00000020,
    0x000300f7, 0x00000203, 0x00000000, 0x000400fa, 0x000001f3, 0x000001fc, 0x00000203, 0x000200f8,
    0x000001fc, 0x000300f7, 0x00000202, 0x00000000, 0x000400fa, 0x000001eb, 0x000001fe, 0x000001ff,
    0x000200f8, 0x000001ff, 0x0008000c, 0x00000007, 0x000002b1, 0x00000001, 0x0000002b, 0x000001fa,
    0x0000001e, 0x00000020, 0x000500bc, 0x00000023, 0x000002b3, 0x000002b1, 0x00000044, 0x00050085,
    0x00000007, 0x000002b6, 0x000002b1, 0x00000358, 0x00050081, 0x00000007, 0x000002b9, 0x000002b1,
    0x00000351, 0x00050085, 0x00000007, 0x000002bb, 0x000002b9, 0x0000035a, 0x0007000c, 0x00000007,
    0x000002bc, 0x00000001, 0x0000001a, 0x000002bb, 0x00000051, 0x000600a9, 0x00000007, 0x000002c0,
    0x000002b3, 0x000002b6, 0x000002bc, 0x000200f9, 0x00000202, 0x000200f8, 0x000001fe, 0x000200f9,
    0x00000202, 0x000200f8, 0x00000202, 0x000700f5, 0x00000007, 0x00000347, 0x000001fa, 0x000001fe,
    0x000002c0, 0x000001ff, 0x000200f9, 0x00000203, 0x000200f8, 0x00000203, 0x000700f5, 0x00000007,
    0x00000346, 0x000001fa, 0x000001f7, 0x00000347, 0x00000202, 0x000600a9, 0x00000022, 0x0000035b,
    0x000001f3, 0x000000e9, 0x000000d9, 0x000200f9, 0x0000029c, 0x000200f8, 0x0000029c, 0x000700f5,
    0x00000007, 0x00000345, 0x00000346, 0x00000203, 0x00000348, 0x0000029b, 0x000700f5, 0x00000022,
    0x00000338, 0x0000035b, 0x00000203, 0x000000d9, 0x0000029b, 0x000400a8, 0x00000022, 0x0000029f,
    0x00000338, 0x000500a7, 0x00000022, 0x000002a0, 0x000001eb, 0x0000029f, 0x000300f7, 0x000002a4,
    0x00000000, 0x000400fa, 0x000002a0, 0x000002a1, 0x000002a4, 0x000200f8, 0x000002a1, 0x0008000c,
    0x00000007, 0x00000318, 0x00000001, 0x0000002b, 0x00000345, 0x0000001e, 0x00000020, 0x000500bc,
    0x00000023, 0x0000031a, 0x00000318, 0x00000028, 0x0005008e, 0x00000007, 0x0000031c, 0x00000318,
    0x0000002c, 0x0007000c, 0x00000007, 0x0000031e, 0x00000001, 0x0000001a, 0x00000318, 0x00000032,
    0x0005008e, 0x00000007, 0x0000031f, 0x0000031e, 0x0000002f, 0x00050083, 0x00000007, 0x00000321,
    0x0000031f, 0x00000351, 0x000600a9, 0x00000007, 0x00000325, 0x0000031a, 0x0000031c, 0x00000321,
    0x000200f9, 0x000002a4, 0x000200f8, 0x000002a4, 0x000700f5, 0x00000007, 0x0000034d, 0x00000345,
    0x0000029c, 0x00000325, 0x000002a1, 0x00050051, 0x00000006, 0x000002a6, 0x0000034d, 0x00000000,
    0x00050051, 0x00000006, 0x000002a7, 0x0000034d, 0x00000001, 0x00050051, 0x00000006, 0x000002a8,
    0x0000034d, 0x00000002, 0x00070050, 0x00000015, 0x000002a9, 0x000002a6, 0x000002a7, 0x000002a8,
    0x0000001f, 0x0003003e, 0x000001ba, 0x000002a9, 0x000100fd, 0x00010038,
];
// DEBUG_INSPECT_FRAG_2D_SPV: 1614 words
#[rustfmt::skip]
const DEBUG_INSPECT_FRAG_2D_ARRAY_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000363, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x000000c1, 0x000001ba, 0x000001be,
    0x000001c2, 0x00030010, 0x00000004, 0x00000007, 0x00030047, 0x000000bf, 0x00000002, 0x00050048,
    0x000000bf, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x000000bf, 0x00000001, 0x00000023,
    0x00000004, 0x00050048, 0x000000bf, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x000000bf,
    0x00000003, 0x00000023, 0x00000010, 0x00050048, 0x000000bf, 0x00000004, 0x00000023, 0x00000014,
    0x00050048, 0x000000bf, 0x00000005, 0x00000023, 0x00000018, 0x00040047, 0x000001ba, 0x0000001e,
    0x00000000, 0x00040047, 0x000001be, 0x00000021, 0x00000000, 0x00040047, 0x000001be, 0x00000022,
    0x00000000, 0x00040047, 0x000001c2, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000003, 0x00040017, 0x00000015, 0x00000006, 0x00000004, 0x0004002b, 0x00000006, 0x0000001d,
    0x00000000, 0x0006002c, 0x00000007, 0x0000001e, 0x0000001d, 0x0000001d, 0x0000001d, 0x0004002b,
    0x00000006, 0x0000001f, 0x3f800000, 0x0006002c, 0x00000007, 0x00000020, 0x0000001f, 0x0000001f,
    0x0000001f, 0x00020014, 0x00000022, 0x00040017, 0x00000023, 0x00000022, 0x00000003, 0x0004002b,
    0x00000006, 0x00000027, 0x3b4d2e1c, 0x0006002c, 0x00000007, 0x00000028, 0x00000027, 0x00000027,
    0x00000027, 0x0004002b, 0x00000006, 0x0000002c, 0x414eb852, 0x0004002b, 0x00000006, 0x0000002f,
    0x3f870a3d, 0x0004002b, 0x00000006, 0x00000031, 0x3ed55555, 0x0006002c, 0x00000007, 0x00000032,
    0x00000031, 0x00000031, 0x00000031, 0x0004002b, 0x00000006, 0x00000035, 0x3d6147ae, 0x0004002b,
    0x00000006, 0x00000043, 0x3d25aee6, 0x0006002c, 0x00000007, 0x00000044, 0x00000043, 0x00000043,
    0x00000043, 0x0004002b, 0x00000006, 0x00000050, 0x4019999a, 0x0006002c, 0x00000007, 0x00000051,
    0x00000050, 0x00000050, 0x00000050, 0x0004002b, 0x00000006, 0x0000005a, 0x3ca3d70a, 0x0004002b,
    0x00000006, 0x0000005b, 0x3d23d70a, 0x0004002b, 0x00000006, 0x0000005c, 0x3e4ccccd, 0x0006002c,
    0x00000007, 0x0000005d, 0x0000005a, 0x0000005b, 0x0000005c, 0x0004002b, 0x00000006, 0x0000005f,
    0x3eb33333, 0x0004002b, 0x00000006, 0x00000060, 0x3f666666, 0x0006002c, 0x00000007, 0x00000061,
    0x0000001d, 0x0000005f, 0x00000060, 0x0004002b, 0x00000006, 0x00000063, 0x3f4ccccd, 0x0004002b,
    0x00000006, 0x00000064, 0x3f400000, 0x0006002c, 0x00000007, 0x00000065, 0x0000001d, 0x00000063,
    0x00000064, 0x0006002c, 0x00000007, 0x00000067, 0x0000005c, 0x00000060, 0x0000005c, 0x0004002b,
    0x00000006, 0x00000069, 0x3f59999a, 0x0004002b, 0x00000006, 0x0000006a, 0x3d4ccccd, 0x0006002c,
    0x00000007, 0x0000006b, 0x0000001f, 0x00000069, 0x0000006a, 0x0004002b, 0x00000006, 0x0000006d,
    0x3e19999a, 0x0006002c, 0x00000007, 0x0000006e, 0x0000001f, 0x0000006d, 0x0000006a, 0x0004002b,
    0x00000006, 0x0000007d, 0x3ecccccd, 0x0004002b, 0x00000006, 0x0000008b, 0x3f19999a, 0x0004002b,
    0x00000006, 0x000000a6, 0x3f733333, 0x00040015, 0x000000be, 0x00000020, 0x00000000, 0x0008001e,
    0x000000bf, 0x000000be, 0x000000be, 0x000000be, 0x00000006, 0x00000006, 0x00000006, 0x00040020,
    0x000000c0, 0x00000009, 0x000000bf, 0x0004003b, 0x000000c0, 0x000000c1, 0x00000009, 0x00040015,
    0x000000c2, 0x00000020, 0x00000001, 0x0004002b, 0x000000c2, 0x000000c3, 0x00000002, 0x00040020,
    0x000000c4, 0x00000009, 0x000000be, 0x0004002b, 0x000000be, 0x000000c7, 0x00000001, 0x0004002b,
    0x000000be, 0x000000c9, 0x00000000, 0x0004002b, 0x000000be, 0x000000ce, 0x00000002, 0x0004002b,
    0x000000be, 0x000000d4, 0x00000004, 0x0003002a, 0x00000022, 0x000000d9, 0x0004002b, 0x000000c2,
    0x000000da, 0x00000000, 0x00030029, 0x00000022, 0x000000e9, 0x0004002b, 0x000000be, 0x000000f5,
    0x00000003, 0x00040020, 0x00000107, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x0000010a,
    0x358637bd, 0x0004002b, 0x00000006, 0x00000111, 0x3f8020c5, 0x0004002b, 0x00000006, 0x0000011a,
    0x33d6bf95, 0x0004002b, 0x00000006, 0x00000139, 0x3f7ffffe, 0x0004002b, 0x00000006, 0x00000166,
    0x322bcc77, 0x0004002b, 0x00000006, 0x0000016d, 0x3f000000, 0x0004002b, 0x000000be, 0x00000182,
    0x00000005, 0x0004002b, 0x00000006, 0x00000193, 0x3e59b3d0, 0x0004002b, 0x00000006, 0x00000194,
    0x3f371759, 0x0004002b, 0x00000006, 0x00000195, 0x3d93dd98, 0x0006002c, 0x00000007, 0x00000196,
    0x00000193, 0x00000194, 0x00000195, 0x00040020, 0x000001b9, 0x00000003, 0x00000015, 0x0004003b,
    0x000001b9, 0x000001ba, 0x00000003, 0x00090019, 0x000001bb, 0x00000006, 0x00000001, 0x00000000,
    0x00000001, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x000001bc, 0x000001bb, 0x00040020,
    0x000001bd, 0x00000000, 0x000001bc, 0x0004003b, 0x000001bd, 0x000001be, 0x00000000, 0x00040017,
    0x000001c0, 0x00000006, 0x00000002, 0x00040020, 0x000001c1, 0x00000001, 0x000001c0, 0x0004003b,
    0x000001c1, 0x000001c2, 0x00000001, 0x0004002b, 0x000000c2, 0x000001c4, 0x00000001, 0x0006002c,
    0x00000007, 0x00000358, 0x00000035, 0x00000035, 0x00000035, 0x0006002c, 0x00000007, 0x0000035a,
    0x0000016d, 0x0000016d, 0x0000016d, 0x0004002b, 0x00000006, 0x0000035b, 0x41a00000, 0x0004002b,
    0x00000006, 0x0000035c, 0x40d55555, 0x0004002b, 0x00000006, 0x0000035d, 0x40a00000, 0x0004002b,
    0x00000006, 0x0000035e, 0x3d9e8391, 0x0006002c, 0x00000007, 0x0000035f, 0x0000035e, 0x0000035e,
    0x0000035e, 0x0004002b, 0x00000006, 0x00000360, 0x3f72a76f, 0x0006002c, 0x00000007, 0x00000361,
    0x00000360, 0x00000360, 0x00000360, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0004003d, 0x000001bc, 0x000001bf, 0x000001be, 0x0004003d, 0x000001c0,
    0x000001c3, 0x000001c2, 0x00050041, 0x000000c4, 0x000001c5, 0x000000c1, 0x000001c4, 0x0004003d,
    0x000000be, 0x000001c6, 0x000001c5, 0x00040070, 0x00000006, 0x000001c7, 0x000001c6, 0x00050051,
    0x00000006, 0x000001c8, 0x000001c3, 0x00000000, 0x00050051, 0x00000006, 0x000001c9, 0x000001c3,
    0x00000001, 0x00060050, 0x00000007, 0x000001ca, 0x000001c8, 0x000001c9, 0x000001c7, 0x00050057,
    0x00000015, 0x000001cb, 0x000001bf, 0x000001ca, 0x00050041, 0x000000c4, 0x000001ef, 0x000000c1,
    0x000000c3, 0x0004003d, 0x000000be, 0x000001f0, 0x000001ef, 0x000500c7, 0x000000be, 0x000001f1,
    0x000001f0, 0x000000c7, 0x000500ab, 0x00000022, 0x000001f2, 0x000001f1, 0x000000c9, 0x000500c7,
    0x000000be, 0x000001f5, 0x000001f0, 0x000000ce, 0x000500ab, 0x00000022, 0x000001f6, 0x000001f5,
    0x000000c9, 0x000500c7, 0x000000be, 0x000001f9, 0x000001f0, 0x000000d4, 0x000500ab, 0x00000022,
    0x000001fa, 0x000001f9, 0x000000c9, 0x00050041, 0x000000c4, 0x000001fb, 0x000000c1, 0x000000da,
    0x0004003d, 0x000000be, 0x000001fc, 0x000001fb, 0x000500aa, 0x00000022, 0x000001fd, 0x000001fc,
    0x000000c9, 0x000300f7, 0x000002a3, 0x00000000, 0x000400fa, 0x000001fd, 0x000001fe, 0x0000020b,
    0x000200f8, 0x0000020b, 0x000500aa, 0x00000022, 0x0000020e, 0x000001fc, 0x000000c7, 0x000300f7,
    0x000002a2, 0x00000000, 0x000400fa, 0x0000020e, 0x0000020f, 0x00000215, 0x000200f8, 0x00000215,
    0x000500aa, 0x00000022, 0x00000218, 0x000001fc, 0x000000ce, 0x000300f7, 0x000002a1, 0x00000000,
    0x000400fa, 0x00000218, 0x00000219, 0x00000262, 0x000200f8, 0x00000262, 0x000500aa, 0x00000022,
    0x00000265, 0x000001fc, 0x000000f5, 0x000300f7, 0x000002a0, 0x00000000, 0x000400fa, 0x00000265,
    0x00000266, 0x00000277, 0x000200f8, 0x00000277, 0x000500aa, 0x00000022, 0x0000027a, 0x000001fc,
    0x000000d4, 0x000300f7, 0x0000029f, 0x00000000, 0x000400fa, 0x0000027a, 0x0000027b, 0x00000281,
    0x000200f8, 0x00000281, 0x000500aa, 0x00000022, 0x00000284, 0x000001fc, 0x00000182, 0x000300f7,
    0x0000029e, 0x00000000, 0x000400fa, 0x00000284, 0x00000285, 0x0000028b, 0x000200f8, 0x0000028b,
    0x0008004f, 0x00000007, 0x0000028d, 0x000001cb, 0x000001cb, 0x00000000, 0x00000001, 0x00000002,
    0x0007000c, 0x00000007, 0x0000028e, 0x00000001, 0x00000028, 0x0000028d, 0x0000001e, 0x00050094,
    0x00000006, 0x00000290, 0x0000028e, 0x00000196, 0x00050041, 0x00000107, 0x00000291, 0x000000c1,
    0x00000182, 0x0004003d, 0x00000006, 0x00000292, 0x00000291, 0x0007000c, 0x00000006, 0x00000293,
    0x00000001, 0x00000028, 0x00000292, 0x0000001f, 0x00050081, 0x00000006, 0x00000295, 0x0000001f,
    0x00000290, 0x0006000c, 0x00000006, 0x00000296, 0x00000001, 0x0000001e, 0x00000295, 0x00050081,
    0x00000006, 0x00000298, 0x0000001f, 0x00000293, 0x0006000c, 0x00000006, 0x00000299, 0x00000001,
    0x0000001e, 0x00000298, 0x00050088, 0x00000006, 0x0000029a, 0x00000296, 0x00000299, 0x0008000c,
    0x00000006, 0x0000029b, 0x00000001, 0x0000002b, 0x0000029a, 0x0000001d, 0x0000001f, 0x000300f7,
    0x00000316, 0x00000000, 0x000300fb, 0x000000c9, 0x000002d3, 0x000200f8, 0x000002d3, 0x000500b8,
    0x00000022, 0x000002d5, 0x0000029b, 0x0000005c, 0x000300f7, 0x00000315, 0x00000000, 0x000400fa,
    0x000002d5, 0x000002d6, 0x000002dd, 0x000200f8, 0x000002dd, 0x000500b8, 0x00000022, 0x000002df,
    0x0000029b, 0x0000007d, 0x000300f7, 0x00000314, 0x00000000, 0x000400fa, 0x000002df, 0x000002e0,
    0x000002e8, 0x000200f8, 0x000002e8, 0x000500b8, 0x00000022, 0x000002ea, 0x0000029b, 0x0000008b,
    0x000300f7, 0x00000313, 0x00000000, 0x000400fa, 0x000002ea, 0x000002eb, 0x000002f3, 0x000200f8,
    0x000002f3, 0x000500b8, 0x00000022, 0x000002f5, 0x0000029b, 0x00000063, 0x000300f7, 0x00000312,
    0x00000000, 0x000400fa, 0x000002f5, 0x000002f6, 0x000002fe, 0x000200f8, 0x000002fe, 0x000500b8,
    0x00000022, 0x00000300, 0x0000029b, 0x000000a6, 0x000300f7, 0x00000311, 0x00000000, 0x000400fa,
    0x00000300, 0x00000301, 0x00000309, 0x000200f8, 0x00000309, 0x00050083, 0x00000006, 0x0000030d,
    0x0000029b, 0x000000a6, 0x00050085, 0x00000006, 0x0000030e, 0x0000030d, 0x0000035b, 0x00060050,
    0x00000007, 0x0000030f, 0x0000030e, 0x0000030e, 0x0000030e, 0x0008000c, 0x00000007, 0x00000310,
    0x00000001, 0x0000002e, 0x0000006e, 0x00000020, 0x0000030f, 0x000200f9, 0x00000316, 0x000200f8,
    0x00000301, 0x00050083, 0x00000006, 0x00000305, 0x0000029b, 0x00000063, 0x00050085, 0x00000006,
    0x00000306, 0x00000305, 0x0000035c, 0x00060050, 0x00000007, 0x00000307, 0x00000306, 0x00000306,
    0x00000306, 0x0008000c, 0x00000007, 0x00000308, 0x00000001, 0x0000002e, 0x0000006b, 0x0000006e,
    0x00000307, 0x000200f9, 0x00000316, 0x000200f8, 0x00000311, 0x000100ff, 0x000200f8, 0x000002f6,
    0x00050083, 0x00000006, 0x000002fa, 0x0000029b, 0x0000008b, 0x00050085, 0x00000006, 0x000002fb,
    0x000002fa, 0x0000035d, 0x00060050, 0x00000007, 0x000002fc, 0x000002fb, 0x000002fb, 0x000002fb,
    0x0008000c, 0x00000007, 0x000002fd, 0x00000001, 0x0000002e, 0x00000067, 0x0000006b, 0x000002fc,
    0x000200f9, 0x00000316, 0x000200f8, 0x00000312, 0x000100ff, 0x000200f8, 0x000002eb, 0x00050083,
    0x00000006, 0x000002ef, 0x0000029b, 0x0000007d, 0x00050085, 0x00000006, 0x000002f0, 0x000002ef,
    0x0000035d, 0x00060050, 0x00000007, 0x000002f1, 0x000002f0, 0x000002f0, 0x000002f0, 0x0008000c,
    0x00000007, 0x000002f2, 0x00000001, 0x0000002e, 0x00000065, 0x00000067, 0x000002f1, 0x000200f9,
    0x00000316, 0x000200f8, 0x00000313, 0x000100ff, 0x000200f8, 0x000002e0, 0x00050083, 0x00000006,
    0x000002e4, 0x0000029b, 0x0000005c, 0x00050085, 0x00000006, 0x000002e5, 0x000002e4, 0x0000035d,
    0x00060050, 0x00000007, 0x000002e6, 0x000002e5, 0x000002e5, 0x000002e5, 0x0008000c, 0x00000007,
    0x000002e7, 0x00000001, 0x0000002e, 0x00000061, 0x00000065, 0x000002e6, 0x000200f9, 0x00000316,
    0x000200f8, 0x00000314, 0x000100ff, 0x000200f8, 0x000002d6, 0x00050085, 0x00000006, 0x000002da,
    0x0000029b, 0x0000035d, 0x00060050, 0x00000007, 0x000002db, 0x000002da, 0x000002da, 0x000002da,
    0x0008000c, 0x00000007, 0x000002dc, 0x00000001, 0x0000002e, 0x0000005d, 0x00000061, 0x000002db,
    0x000200f9, 0x00000316, 0x000200f8, 0x00000315, 0x000100ff, 0x000200f8, 0x00000316, 0x000f00f5,
    0x00000007, 0x0000032d, 0x000002dc, 0x000002d6, 0x000002e7, 0x000002e0, 0x000002f2, 0x000002eb,
    0x000002fd, 0x000002f6, 0x00000308, 0x00000301, 0x00000310, 0x00000309, 0x000200f9, 0x0000029e,
    0x000200f8, 0x00000285, 0x00050051, 0x00000006, 0x00000287, 0x000001cb, 0x00000000, 0x0008000c,
    0x00000006, 0x00000288, 0x00000001, 0x0000002b, 0x00000287, 0x0000001d, 0x0000001f, 0x00060050,
    0x00000007, 0x0000028a, 0x00000288, 0x00000288, 0x00000288, 0x000200f9, 0x0000029e, 0x000200f8,
    0x0000029e, 0x000700f5, 0x00000007, 0x00000353, 0x0000028a, 0x00000285, 0x0000032d, 0x00000316,
    0x000200f9, 0x0000029f, 0x000200f8, 0x0000027b, 0x00050051, 0x00000006, 0x0000027d, 0x000001cb,
    0x00000000, 0x0008000c, 0x00000006, 0x0000027e, 0x00000001, 0x0000002b, 0x0000027d, 0x0000001d,
    0x0000001f, 0x00060050, 0x00000007, 0x00000280, 0x0000027e, 0x0000027e, 0x0000027e, 0x000200f9,
    0x0000029f, 0x000200f8, 0x0000029f, 0x000700f5, 0x00000007, 0x00000352, 0x00000280, 0x0000027b,
    0x00000353, 0x0000029e, 0x000200f9, 0x000002a0, 0x000200f8, 0x00000266, 0x0008004f, 0x00000007,
    0x00000268, 0x000001cb, 0x000001cb, 0x00000000, 0x00000001, 0x00000002, 0x00050094, 0x00000006,
    0x0000026b, 0x00000268, 0x00000268, 0x000500ba, 0x00000022, 0x0000026d, 0x0000026b, 0x00000166,
    0x000300f7, 0x00000275, 0x00000000, 0x000400fa, 0x0000026d, 0x0000026e, 0x00000274, 0x000200f8,
    0x00000274, 0x000200f9, 0x00000275, 0x000200f8, 0x0000026e, 0x0006000c, 0x00000007, 0x00000270,
    0x00000001, 0x00000045, 0x00000268, 0x0005008e, 0x00000007, 0x00000271, 0x00000270, 0x0000016d,
    0x00050081, 0x00000007, 0x00000273, 0x00000271, 0x0000035a, 0x000200f9, 0x00000275, 0x000200f8,
    0x00000275, 0x000700f5, 0x00000007, 0x0000032e, 0x00000273, 0x0000026e, 0x0000001e, 0x00000274,
    0x000200f9, 0x000002a0, 0x000200f8, 0x000002a0, 0x000700f5, 0x00000007, 0x00000351, 0x0000032e,
    0x00000275, 0x00000352, 0x0000029f, 0x000200f9, 0x000002a1, 0x000200f8, 0x00000219, 0x00050051,
    0x00000006, 0x0000021b, 0x000001cb, 0x00000000, 0x0008000c, 0x00000006, 0x0000021c, 0x00000001,
    0x0000002b, 0x0000021b, 0x0000001d, 0x0000001f, 0x00050041, 0x00000107, 0x0000021d, 0x000000c1,
    0x000000f5, 0x0004003d, 0x00000006, 0x0000021e, 0x0000021d, 0x0007000c, 0x00000006, 0x0000021f,
    0x00000001, 0x00000028, 0x0000021e, 0x0000010a, 0x00050041, 0x00000107, 0x00000220, 0x000000c1,
    0x000000d4, 0x0004003d, 0x00000006, 0x00000221, 0x00000220, 0x00050085, 0x00000006, 0x00000223,
    0x0000021f, 0x00000111, 0x00050081, 0x00000006, 0x00000224, 0x00000223, 0x0000010a, 0x0007000c,
    0x00000006, 0x00000225, 0x00000001, 0x00000028, 0x00000221, 0x00000224, 0x000300f7, 0x0000025f,
    0x00000000, 0x000400fa, 0x000001f6, 0x00000227, 0x00000243, 0x000200f8, 0x00000243, 0x000500b8,
    0x00000022, 0x00000245, 0x0000021c, 0x00000139, 0x000300f7, 0x0000025e, 0x00000000, 0x000400fa,
    0x00000245, 0x00000246, 0x0000025e, 0x000200f8, 0x00000246, 0x00050085, 0x00000006, 0x00000249,
    0x0000021f, 0x00000225, 0x00050083, 0x00000006, 0x0000024e, 0x00000225, 0x0000021f, 0x00050085,
    0x00000006, 0x0000024f, 0x0000021c, 0x0000024e, 0x00050083, 0x00000006, 0x00000250, 0x00000225,
    0x0000024f, 0x0007000c, 0x00000006, 0x00000251, 0x00000001, 0x00000028, 0x00000250, 0x0000010a,
    0x00050088, 0x00000006, 0x00000252, 0x00000249, 0x00000251, 0x00050083, 0x00000006, 0x00000255,
    0x00000252, 0x0000021f, 0x0007000c, 0x00000006, 0x00000259, 0x00000001, 0x00000028, 0x0000024e,
    0x0000010a, 0x00050088, 0x00000006, 0x0000025a, 0x00000255, 0x00000259, 0x0008000c, 0x00000006,
    0x0000025b, 0x00000001, 0x0000002b, 0x0000025a, 0x0000001d, 0x0000001f, 0x00050083, 0x00000006,
    0x0000025d, 0x0000001f, 0x0000025b, 0x000200f9, 0x0000025e, 0x000200f8, 0x0000025e, 0x000700f5,
    0x00000006, 0x00000331, 0x0000001d, 0x00000243, 0x0000025d, 0x00000246, 0x000200f9, 0x0000025f,
    0x000200f8, 0x00000227, 0x000500ba, 0x00000022, 0x00000229, 0x0000021c, 0x0000011a, 0x000300f7,
    0x00000242, 0x00000000, 0x000400fa, 0x00000229, 0x0000022a, 0x00000242, 0x000200f8, 0x0000022a,
    0x00050085, 0x00000006, 0x0000022d, 0x0000021f, 0x00000225, 0x00050083, 0x00000006, 0x00000232,
    0x00000225, 0x0000021f, 0x00050085, 0x00000006, 0x00000233, 0x0000021c, 0x00000232, 0x00050081,
    0x00000006, 0x00000234, 0x0000021f, 0x00000233, 0x0007000c, 0x00000006, 0x00000235, 0x00000001,
    0x00000028, 0x00000234, 0x0000010a, 0x00050088, 0x00000006, 0x00000236, 0x0000022d, 0x00000235,
    0x00050083, 0x00000006, 0x00000239, 0x00000236, 0x0000021f, 0x0007000c, 0x00000006, 0x0000023d,
    0x00000001, 0x00000028, 0x00000232, 0x0000010a, 0x00050088, 0x00000006, 0x0000023e, 0x00000239,
    0x0000023d, 0x0008000c, 0x00000006, 0x0000023f, 0x00000001, 0x0000002b, 0x0000023e, 0x0000001d,
    0x0000001f, 0x00050083, 0x00000006, 0x00000241, 0x0000001f, 0x0000023f, 0x000200f9, 0x00000242,
    0x000200f8, 0x00000242, 0x000700f5, 0x00000006, 0x00000330, 0x0000001d, 0x00000227, 0x00000241,
    0x0000022a, 0x000200f9, 0x0000025f, 0x000200f8, 0x0000025f, 0x000700f5, 0x00000006, 0x0000032f,
    0x00000330, 0x00000242, 0x00000331, 0x0000025e, 0x00060050, 0x00000007, 0x00000261, 0x0000032f,
    0x0000032f, 0x0000032f, 0x000200f9, 0x000002a1, 0x000200f8, 0x000002a1, 0x000700f5, 0x00000007,
    0x00000350, 0x00000261, 0x0000025f, 0x00000351, 0x000002a0, 0x000200f9, 0x000002a2, 0x000200f8,
    0x0000020f, 0x00050051, 0x00000006, 0x00000211, 0x000001cb, 0x00000003, 0x0008000c, 0x00000006,
    0x00000212, 0x00000001, 0x0000002b, 0x00000211, 0x0000001d, 0x0000001f, 0x00060050, 0x00000007,
    0x00000214, 0x00000212, 0x00000212, 0x00000212, 0x000200f9, 0x000002a2, 0x000200f8, 0x000002a2,
    0x000700f5, 0x00000007, 0x0000034f, 0x00000214, 0x0000020f, 0x00000350, 0x000002a1, 0x000200f9,
    0x000002a3, 0x000200f8, 0x000001fe, 0x0008004f, 0x00000007, 0x00000200, 0x000001cb, 0x000001cb,
    0x00000000, 0x00000001, 0x00000002, 0x0008000c, 0x00000007, 0x00000201, 0x00000001, 0x0000002b,
    0x00000200, 0x0000001e, 0x00000020, 0x000300f7, 0x0000020a, 0x00000000, 0x000400fa, 0x000001fa,
    0x00000203, 0x0000020a, 0x000200f8, 0x00000203, 0x000300f7, 0x00000209, 0x00000000, 0x000400fa,
    0x000001f2, 0x00000205, 0x00000206, 0x000200f8, 0x00000206, 0x0008000c, 0x00000007, 0x000002b8,
    0x00000001, 0x0000002b, 0x00000201, 0x0000001e, 0x00000020, 0x000500bc, 0x00000023, 0x000002ba,
    0x000002b8, 0x00000044, 0x00050085, 0x00000007, 0x000002bd, 0x000002b8, 0x0000035f, 0x00050081,
    0x00000007, 0x000002c0, 0x000002b8, 0x00000358, 0x00050085, 0x00000007, 0x000002c2, 0x000002c0,
    0x00000361, 0x0007000c, 0x00000007, 0x000002c3, 0x00000001, 0x0000001a, 0x000002c2, 0x00000051,
    0x000600a9, 0x00000007, 0x000002c7, 0x000002ba, 0x000002bd, 0x000002c3, 0x000200f9, 0x00000209,
    0x000200f8, 0x00000205, 0x000200f9, 0x00000209, 0x000200f8, 0x00000209, 0x000700f5, 0x00000007,
    0x0000034e, 0x00000201, 0x00000205, 0x000002c7, 0x00000206, 0x000200f9, 0x0000020a, 0x000200f8,
    0x0000020a, 0x000700f5, 0x00000007, 0x0000034d, 0x00000201, 0x000001fe, 0x0000034e, 0x00000209,
    0x000600a9, 0x00000022, 0x00000362, 0x000001fa, 0x000000e9, 0x000000d9, 0x000200f9, 0x000002a3,
    0x000200f8, 0x000002a3, 0x000700f5, 0x00000007, 0x0000034c, 0x0000034d, 0x0000020a, 0x0000034f,
    0x000002a2, 0x000700f5, 0x00000022, 0x0000033f, 0x00000362, 0x0000020a, 0x000000d9, 0x000002a2,
    0x000400a8, 0x00000022, 0x000002a6, 0x0000033f, 0x000500a7, 0x00000022, 0x000002a7, 0x000001f2,
    0x000002a6, 0x000300f7, 0x000002ab, 0x00000000, 0x000400fa, 0x000002a7, 0x000002a8, 0x000002ab,
    0x000200f8, 0x000002a8, 0x0008000c, 0x00000007, 0x0000031f, 0x00000001, 0x0000002b, 0x0000034c,
    0x0000001e, 0x00000020, 0x000500bc, 0x00000023, 0x00000321, 0x0000031f, 0x00000028, 0x0005008e,
    0x00000007, 0x00000323, 0x0000031f, 0x0000002c, 0x0007000c, 0x00000007, 0x00000325, 0x00000001,
    0x0000001a, 0x0000031f, 0x00000032, 0x0005008e, 0x00000007, 0x00000326, 0x00000325, 0x0000002f,
    0x00050083, 0x00000007, 0x00000328, 0x00000326, 0x00000358, 0x000600a9, 0x00000007, 0x0000032c,
    0x00000321, 0x00000323, 0x00000328, 0x000200f9, 0x000002ab, 0x000200f8, 0x000002ab, 0x000700f5,
    0x00000007, 0x00000354, 0x0000034c, 0x000002a3, 0x0000032c, 0x000002a8, 0x00050051, 0x00000006,
    0x000002ad, 0x00000354, 0x00000000, 0x00050051, 0x00000006, 0x000002ae, 0x00000354, 0x00000001,
    0x00050051, 0x00000006, 0x000002af, 0x00000354, 0x00000002, 0x00070050, 0x00000015, 0x000002b0,
    0x000002ad, 0x000002ae, 0x000002af, 0x0000001f, 0x0003003e, 0x000001ba, 0x000002b0, 0x000100fd,
    0x00010038,
];
// DEBUG_INSPECT_FRAG_2D_ARRAY_SPV: 1657 words

#[cfg(test)]
mod tests {
    use super::{
        PassChannelRemap, PassInspectionTarget, is_canvas_live_inspectable,
        recommend_remap_for_canvas, supported_remaps_for_canvas,
    };
    use crate::contract::pass_desc::{CanvasDimension, CanvasFormat};

    #[test]
    fn recommend_remap_adapts_to_format_and_dimension_without_pass_name_hardcoding() {
        assert_eq!(
            recommend_remap_for_canvas(CanvasFormat::D32Float, CanvasDimension::D2, "custom_z"),
            PassChannelRemap::LinearDepth
        );
        assert_eq!(
            recommend_remap_for_canvas(
                CanvasFormat::D32FloatS8Uint,
                CanvasDimension::D2,
                "stencil_depth"
            ),
            PassChannelRemap::LinearDepth
        );
        assert_eq!(
            recommend_remap_for_canvas(
                CanvasFormat::D32Float,
                CanvasDimension::D2Array { layers: 4 },
                "cascade_atlas"
            ),
            PassChannelRemap::ShadowCascade { layer: 0 }
        );
        assert_eq!(
            recommend_remap_for_canvas(CanvasFormat::R8Unorm, CanvasDimension::D2, "occlusion"),
            PassChannelRemap::AoGrayscale
        );
        assert_eq!(
            recommend_remap_for_canvas(
                CanvasFormat::Rgba16Float,
                CanvasDimension::D2,
                "world_normal_rt"
            ),
            PassChannelRemap::WorldNormal
        );
        assert_eq!(
            recommend_remap_for_canvas(
                CanvasFormat::Rgba16Float,
                CanvasDimension::D2,
                "radiance_buffer"
            ),
            PassChannelRemap::HdrFalseColor
        );
        assert_eq!(
            recommend_remap_for_canvas(CanvasFormat::Rgba8Unorm, CanvasDimension::D2, "albedo"),
            PassChannelRemap::Rgb
        );
    }

    #[test]
    fn inspection_target_validation_rejects_invalid_inputs() {
        let valid = PassInspectionTarget::pass_canvas(
            "custom_pass",
            "custom_depth",
            PassChannelRemap::LinearDepth,
        )
        .with_depth_range(0.1, 200.0)
        .with_hdr_max_luminance(8.0);
        assert!(valid.validate().is_ok());

        let empty_pass = PassInspectionTarget::primary_output("  ", PassChannelRemap::Rgb);
        assert!(empty_pass.validate().is_err());

        let bad_depth = PassInspectionTarget::primary_output("p", PassChannelRemap::LinearDepth)
            .with_depth_range(10.0, 5.0);
        assert!(bad_depth.validate().is_err());

        let bad_hdr = PassInspectionTarget::primary_output("p", PassChannelRemap::HdrFalseColor)
            .with_hdr_max_luminance(0.0);
        assert!(bad_hdr.validate().is_err());

        let cascade = PassInspectionTarget::pass_canvas(
            "shadow",
            "csm",
            PassChannelRemap::ShadowCascade { layer: 3 },
        )
        .with_array_layer(1);
        assert_eq!(cascade.effective_array_layer(), 3);

        assert!(!is_canvas_live_inspectable(
            CanvasFormat::Rgba8Unorm,
            CanvasDimension::D2,
            4
        ));
        assert!(!is_canvas_live_inspectable(
            CanvasFormat::R32Uint,
            CanvasDimension::D2,
            1
        ));
        assert!(supported_remaps_for_canvas(CanvasFormat::R32Uint, CanvasDimension::D2).is_empty());
    }
}
