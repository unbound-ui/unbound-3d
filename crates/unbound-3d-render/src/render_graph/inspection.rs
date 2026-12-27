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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassChannelRemap {
    Rgb,
    Alpha,
    LinearDepth,
    WorldNormal,
    ShadowCascade { layer: u32 },
    AoGrayscale,
    HdrFalseColor,
    OctahedralNormal,
}

impl PassChannelRemap {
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
            Self::OctahedralNormal => 7,
        }
    }

    #[must_use]
    pub const fn cascade_layer(self) -> Option<u32> {
        match self {
            Self::ShadowCascade { layer } => Some(layer),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassInspectionTarget {
    pub capture: PassCaptureTarget,
    pub remap: PassChannelRemap,
    pub depth_near: f32,
    pub depth_far: f32,
    pub reverse_z: bool,
    pub hdr_max_luminance: f32,
    #[serde(default)]
    pub mip_level: u32,
}

impl PassInspectionTarget {
    pub const DEFAULT_DEPTH_NEAR: f32 = 0.1;
    pub const DEFAULT_DEPTH_FAR: f32 = 100.0;
    pub const DEFAULT_HDR_MAX_LUMINANCE: f32 = 4.0;

    #[must_use]
    pub const fn new(capture: PassCaptureTarget, remap: PassChannelRemap) -> Self {
        Self {
            capture,
            remap,
            depth_near: Self::DEFAULT_DEPTH_NEAR,
            depth_far: Self::DEFAULT_DEPTH_FAR,
            reverse_z: true,
            hdr_max_luminance: Self::DEFAULT_HDR_MAX_LUMINANCE,
            mip_level: 0,
        }
    }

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

    #[must_use]
    pub fn primary_output(pass_name: impl Into<String>, remap: PassChannelRemap) -> Self {
        Self::new(PassCaptureTarget::primary_output(pass_name), remap)
    }

    #[must_use]
    pub const fn with_array_layer(mut self, array_layer: u32) -> Self {
        self.capture.array_layer = array_layer;
        self
    }

    #[must_use]
    pub const fn with_depth_range(mut self, near: f32, far: f32) -> Self {
        self.depth_near = near;
        self.depth_far = far;
        self
    }

    #[must_use]
    pub const fn with_reverse_z(mut self, reverse_z: bool) -> Self {
        self.reverse_z = reverse_z;
        self
    }

    #[must_use]
    pub const fn with_hdr_max_luminance(mut self, max_luminance: f32) -> Self {
        self.hdr_max_luminance = max_luminance;
        self
    }

    #[must_use]
    pub const fn with_mip_level(mut self, mip_level: u32) -> Self {
        self.mip_level = mip_level;
        self
    }

    #[must_use]
    pub const fn effective_array_layer(&self) -> u32 {
        match self.remap {
            PassChannelRemap::ShadowCascade { layer } => layer,
            _ => self.capture.array_layer,
        }
    }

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectablePassEntry {
    pub pass_name: String,
    pub pass_kind: PassKind,
    pub execution_order: u32,
    pub canvas_id: CanvasId,
    pub canvas_name: String,
    pub format: CanvasFormat,
    pub dimension: CanvasDimension,
    pub array_layers: u32,
    pub lifetime: CanvasLifetime,
    pub msaa_samples: u8,
    pub inspectable: bool,
    pub default_remap: PassChannelRemap,
    pub supported_remaps: Vec<PassChannelRemap>,
}

impl InspectablePassEntry {
    #[must_use]
    pub fn to_inspection_target(&self) -> PassInspectionTarget {
        PassInspectionTarget::pass_canvas(
            self.pass_name.clone(),
            self.canvas_name.clone(),
            self.default_remap,
        )
    }
}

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
            PassChannelRemap::OctahedralNormal,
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
            PassChannelRemap::OctahedralNormal,
        ],
        CanvasFormat::R32Uint => Vec::new(),
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DebugInspectPushConstants {
    mode: u32,
    array_layer: u32,
    flags: u32,
    mip_level: u32,
    depth_near: f32,
    depth_far: f32,
    hdr_max_luminance: f32,
    _pad1: f32,
}

const FLAG_ENCODE_SRGB: u32 = 1 << 0;
const FLAG_REVERSE_Z: u32 = 1 << 1;
const FLAG_SOURCE_ALREADY_SRGB: u32 = 1 << 2;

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

pub(crate) struct DebugInspectBlitRenderer {
    vert_module: vk::ShaderModule,
    frag_2d_module: vk::ShaderModule,
    frag_2d_array_module: vk::ShaderModule,
    sampler: vk::Sampler,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    pipeline_cache: vk::PipelineCache,
    owns_pipeline_cache: bool,
    pipelines: BTreeMap<(vk::Format, bool), vk::Pipeline>,
    scratch_copy: Option<ScratchCopyImage>,
    destroyed: bool,
}

impl DebugInspectBlitRenderer {
    pub(crate) fn new(
        device: &ash::Device,
        external_pipeline_cache: Option<vk::PipelineCache>,
    ) -> RenderResult<Self> {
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

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_lod(0.0)
            .max_lod(vk::LOD_CLAMP_NONE);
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

        let (pipeline_cache, owns_pipeline_cache) = match external_pipeline_cache {
            Some(cache) if cache != vk::PipelineCache::null() => (cache, false),
            _ => match unsafe {
                device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
            } {
                Ok(cache) => (cache, true),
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
            },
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
            pipeline_cache,
            owns_pipeline_cache,
            pipelines: BTreeMap::new(),
            scratch_copy: None,
            destroyed: false,
        })
    }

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

        let source_mips = source.mip_levels.max(1);
        let destination_mips = destination.mip_levels.max(1);
        let clamped_mip = target.mip_level.min(source_mips - 1);

        let same_image = source.image == destination.image;
        let sample_view = if same_image {
            let mip_extent = (
                (source.extent.0 >> clamped_mip).max(1),
                (source.extent.1 >> clamped_mip).max(1),
                1,
            );
            let needs_recreate = self.scratch_copy.as_ref().is_none_or(|s| {
                !s.matches(
                    source.format,
                    mip_extent,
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
                    mip_extent,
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
                        mip_levels: source_mips,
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
                    mip_level: clamped_mip,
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
                    width: mip_extent.0,
                    height: mip_extent.1,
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
                        mip_levels: destination_mips,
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
                    mip_levels: source_mips,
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
                    mip_levels: destination_mips,
                    array_layers: destination.array_layers,
                });
            } else {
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
                    mip_levels: destination_mips,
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
            flags &= !FLAG_SOURCE_ALREADY_SRGB;
        }

        let push = DebugInspectPushConstants {
            mode: target.remap.as_shader_mode(),
            array_layer,
            flags,
            mip_level: if same_image { 0 } else { clamped_mip },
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
                    mip_levels: destination_mips,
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
                    self.pipeline_cache,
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
        if self.owns_pipeline_cache && self.pipeline_cache != vk::PipelineCache::null() {
            unsafe { device.destroy_pipeline_cache(self.pipeline_cache, None) };
            self.pipeline_cache = vk::PipelineCache::null();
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
#[rustfmt::skip]
const DEBUG_INSPECT_FRAG_2D_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x0000016d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00000004, 0x00000005,
    0x00000006, 0x00030010, 0x00000002, 0x00000007, 0x00030003, 0x0000000b, 0x00000001, 0x00080005,
    0x00000007, 0x68737550, 0x736e6f43, 0x746e6174, 0x74735f73, 0x30333464, 0x00000000, 0x00050006,
    0x00000007, 0x00000000, 0x65646f6d, 0x00000000, 0x00060006, 0x00000007, 0x00000001, 0x61727261,
    0x616c5f79, 0x00726579, 0x00050006, 0x00000007, 0x00000002, 0x67616c66, 0x00000073, 0x00060006,
    0x00000007, 0x00000003, 0x5f70696d, 0x6576656c, 0x0000006c, 0x00060006, 0x00000007, 0x00000004,
    0x74706564, 0x656e5f68, 0x00007261, 0x00060006, 0x00000007, 0x00000005, 0x74706564, 0x61665f68,
    0x00000072, 0x00080006, 0x00000007, 0x00000006, 0x5f726468, 0x5f78616d, 0x696d756c, 0x636e616e,
    0x00000065, 0x00050006, 0x00000007, 0x00000007, 0x6461705f, 0x00000031, 0x00030005, 0x00000003,
    0x00006370, 0x00030005, 0x00000006, 0x00007675, 0x00040005, 0x00000004, 0x5f637273, 0x00786574,
    0x00050005, 0x00000008, 0x61735f5f, 0x656c706d, 0x00000064, 0x00050005, 0x00000009, 0x6f636e65,
    0x735f6564, 0x00626772, 0x00050005, 0x0000000a, 0x65766572, 0x5f657372, 0x0000007a, 0x00070005,
    0x0000000b, 0x72756f73, 0x615f6563, 0x6165726c, 0x735f7964, 0x00626772, 0x00030005, 0x0000000c,
    0x00626772, 0x00030005, 0x0000000d, 0x00626772, 0x00030005, 0x0000000e, 0x006e696c, 0x00040005,
    0x0000000f, 0x6d726f6e, 0x00000000, 0x00030005, 0x00000010, 0x006e696c, 0x00040005, 0x00000011,
    0x6d726f6e, 0x00000000, 0x00040005, 0x00000012, 0x6d726f6e, 0x00000000, 0x00030005, 0x00000013,
    0x0000006e, 0x00030005, 0x00000014, 0x00626772, 0x00030005, 0x00000015, 0x00626772, 0x00030005,
    0x00000016, 0x00626772, 0x00030005, 0x00000017, 0x00626772, 0x00030005, 0x00000018, 0x00626772,
    0x00030005, 0x00000019, 0x00626772, 0x00070005, 0x0000001a, 0x70696b73, 0x636e655f, 0x5f65646f,
    0x62677273, 0x00000000, 0x00030005, 0x0000001b, 0x00626772, 0x00030005, 0x0000001c, 0x00626772,
    0x00080005, 0x00000005, 0x72746e65, 0x696f5079, 0x6150746e, 0x5f6d6172, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000002, 0x6e69616d, 0x00000000, 0x00030047, 0x00000007, 0x00000002, 0x00050048,
    0x00000007, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000007, 0x00000001, 0x00000023,
    0x00000004, 0x00050048, 0x00000007, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x00000007,
    0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x00000007, 0x00000004, 0x00000023, 0x00000010,
    0x00050048, 0x00000007, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x00000007, 0x00000006,
    0x00000023, 0x00000018, 0x00050048, 0x00000007, 0x00000007, 0x00000023, 0x0000001c, 0x00040047,
    0x00000006, 0x0000001e, 0x00000000, 0x00040047, 0x00000004, 0x00000021, 0x00000000, 0x00040047,
    0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000005, 0x0000001e, 0x00000000, 0x00020013,
    0x0000001d, 0x00030021, 0x0000001e, 0x0000001d, 0x00040015, 0x0000001f, 0x00000020, 0x00000000,
    0x00030016, 0x00000020, 0x00000020, 0x000a001e, 0x00000007, 0x0000001f, 0x0000001f, 0x0000001f,
    0x0000001f, 0x00000020, 0x00000020, 0x00000020, 0x00000020, 0x00040020, 0x00000021, 0x00000009,
    0x00000007, 0x00040015, 0x00000022, 0x00000020, 0x00000001, 0x0004002b, 0x00000022, 0x00000023,
    0x00000003, 0x00040020, 0x00000024, 0x00000009, 0x0000001f, 0x00040017, 0x00000025, 0x00000020,
    0x00000002, 0x00040020, 0x00000026, 0x00000001, 0x00000025, 0x00090019, 0x00000027, 0x00000020,
    0x00000001, 0x00000002, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x00000028,
    0x00000027, 0x00040020, 0x00000029, 0x00000000, 0x00000028, 0x00040017, 0x0000002a, 0x00000020,
    0x00000004, 0x0004002b, 0x00000022, 0x0000002b, 0x00000002, 0x0004002b, 0x0000001f, 0x0000002c,
    0x00000001, 0x00020014, 0x0000002d, 0x0004002b, 0x0000001f, 0x0000002e, 0x00000000, 0x0004002b,
    0x0000001f, 0x0000002f, 0x00000002, 0x0004002b, 0x0000001f, 0x00000030, 0x00000004, 0x0004002b,
    0x00000022, 0x00000031, 0x00000000, 0x00040017, 0x00000032, 0x00000020, 0x00000003, 0x0004002b,
    0x00000020, 0x00000033, 0x00000000, 0x0006002c, 0x00000032, 0x00000034, 0x00000033, 0x00000033,
    0x00000033, 0x0004002b, 0x00000020, 0x00000035, 0x3f800000, 0x0006002c, 0x00000032, 0x00000036,
    0x00000035, 0x00000035, 0x00000035, 0x0006002c, 0x00000032, 0x00000037, 0x00000033, 0x00000033,
    0x00000033, 0x0006002c, 0x00000032, 0x00000038, 0x00000035, 0x00000035, 0x00000035, 0x0004002b,
    0x00000020, 0x00000039, 0x3d9e8391, 0x0004002b, 0x00000020, 0x0000003a, 0x3d6147ae, 0x0006002c,
    0x00000032, 0x0000003b, 0x0000003a, 0x0000003a, 0x0000003a, 0x0004002b, 0x00000020, 0x0000003c,
    0x3f72a76f, 0x0004002b, 0x00000020, 0x0000003d, 0x4019999a, 0x0006002c, 0x00000032, 0x0000003e,
    0x0000003d, 0x0000003d, 0x0000003d, 0x00040017, 0x0000003f, 0x0000002d, 0x00000003, 0x0004002b,
    0x00000020, 0x00000040, 0x3d25aee6, 0x0006002c, 0x00000032, 0x00000041, 0x00000040, 0x00000040,
    0x00000040, 0x0003002a, 0x0000002d, 0x00000042, 0x00030029, 0x0000002d, 0x00000043, 0x0004002b,
    0x00000022, 0x00000044, 0x00000004, 0x00040020, 0x00000045, 0x00000009, 0x00000020, 0x0004002b,
    0x00000020, 0x00000046, 0x358637bd, 0x0004002b, 0x00000022, 0x00000047, 0x00000005, 0x0004002b,
    0x00000020, 0x00000048, 0x3f8020c5, 0x0004002b, 0x00000020, 0x00000049, 0x33d6bf95, 0x0004002b,
    0x00000020, 0x0000004a, 0x3f7ffffe, 0x0004002b, 0x0000001f, 0x0000004b, 0x00000003, 0x0004002b,
    0x00000020, 0x0000004c, 0x322bcc77, 0x0004002b, 0x00000020, 0x0000004d, 0x3f000000, 0x0006002c,
    0x00000032, 0x0000004e, 0x0000004d, 0x0000004d, 0x0000004d, 0x0006002c, 0x00000032, 0x0000004f,
    0x00000033, 0x00000033, 0x00000033, 0x0004002b, 0x0000001f, 0x00000050, 0x00000005, 0x0004002b,
    0x0000001f, 0x00000051, 0x00000007, 0x0004002b, 0x00000020, 0x00000052, 0x40000000, 0x0006002c,
    0x00000032, 0x00000053, 0x00000033, 0x00000035, 0x00000033, 0x0006002c, 0x00000032, 0x00000054,
    0x0000004d, 0x0000004d, 0x0000004d, 0x0006002c, 0x00000032, 0x00000055, 0x00000033, 0x00000033,
    0x00000033, 0x0006002c, 0x00000032, 0x00000056, 0x00000035, 0x00000035, 0x00000035, 0x0006002c,
    0x00000032, 0x00000057, 0x00000033, 0x00000033, 0x00000033, 0x0004002b, 0x00000020, 0x00000058,
    0x3e59b3d0, 0x0004002b, 0x00000020, 0x00000059, 0x3f371759, 0x0004002b, 0x00000020, 0x0000005a,
    0x3d93dd98, 0x0006002c, 0x00000032, 0x0000005b, 0x00000058, 0x00000059, 0x0000005a, 0x0004002b,
    0x00000022, 0x0000005c, 0x00000006, 0x0004002b, 0x00000020, 0x0000005d, 0x3e4ccccd, 0x0004002b,
    0x00000020, 0x0000005e, 0x40a00000, 0x0004002b, 0x00000020, 0x0000005f, 0x3ca3d70a, 0x0004002b,
    0x00000020, 0x00000060, 0x3d23d70a, 0x0006002c, 0x00000032, 0x00000061, 0x0000005f, 0x00000060,
    0x0000005d, 0x0004002b, 0x00000020, 0x00000062, 0x3eb33333, 0x0004002b, 0x00000020, 0x00000063,
    0x3f666666, 0x0006002c, 0x00000032, 0x00000064, 0x00000033, 0x00000062, 0x00000063, 0x0004002b,
    0x00000020, 0x00000065, 0x3ecccccd, 0x0004002b, 0x00000020, 0x00000066, 0x3f4ccccd, 0x0004002b,
    0x00000020, 0x00000067, 0x3f400000, 0x0006002c, 0x00000032, 0x00000068, 0x00000033, 0x00000066,
    0x00000067, 0x0004002b, 0x00000020, 0x00000069, 0x3f19999a, 0x0006002c, 0x00000032, 0x0000006a,
    0x0000005d, 0x00000063, 0x0000005d, 0x0004002b, 0x00000020, 0x0000006b, 0x3f59999a, 0x0004002b,
    0x00000020, 0x0000006c, 0x3d4ccccd, 0x0006002c, 0x00000032, 0x0000006d, 0x00000035, 0x0000006b,
    0x0000006c, 0x0004002b, 0x00000020, 0x0000006e, 0x3f733333, 0x0004002b, 0x00000020, 0x0000006f,
    0x40d55555, 0x0004002b, 0x00000020, 0x00000070, 0x3e19999a, 0x0006002c, 0x00000032, 0x00000071,
    0x00000035, 0x00000070, 0x0000006c, 0x0004002b, 0x00000020, 0x00000072, 0x41a00000, 0x0006002c,
    0x00000032, 0x00000073, 0x00000035, 0x00000035, 0x00000035, 0x0006002c, 0x00000032, 0x00000074,
    0x00000033, 0x00000033, 0x00000033, 0x0006002c, 0x00000032, 0x00000075, 0x00000035, 0x00000035,
    0x00000035, 0x0004002b, 0x00000020, 0x00000076, 0x414eb852, 0x0004002b, 0x00000020, 0x00000077,
    0x3ed55555, 0x0006002c, 0x00000032, 0x00000078, 0x00000077, 0x00000077, 0x00000077, 0x0004002b,
    0x00000020, 0x00000079, 0x3f870a3d, 0x0006002c, 0x00000032, 0x0000007a, 0x0000003a, 0x0000003a,
    0x0000003a, 0x0004002b, 0x00000020, 0x0000007b, 0x3b4d2e1c, 0x0006002c, 0x00000032, 0x0000007c,
    0x0000007b, 0x0000007b, 0x0000007b, 0x00040020, 0x0000007d, 0x00000003, 0x0000002a, 0x0004003b,
    0x00000021, 0x00000003, 0x00000009, 0x0004003b, 0x00000026, 0x00000006, 0x00000001, 0x0004003b,
    0x00000029, 0x00000004, 0x00000000, 0x0004003b, 0x0000007d, 0x00000005, 0x00000003, 0x0005002c,
    0x00000025, 0x0000007e, 0x00000035, 0x00000035, 0x00050036, 0x0000001d, 0x00000002, 0x00000000,
    0x0000001e, 0x000200f8, 0x0000007f, 0x00050041, 0x00000024, 0x00000080, 0x00000003, 0x00000023,
    0x0004003d, 0x0000001f, 0x00000081, 0x00000080, 0x00040070, 0x00000020, 0x00000082, 0x00000081,
    0x0004003d, 0x00000025, 0x00000083, 0x00000006, 0x0004003d, 0x00000028, 0x00000084, 0x00000004,
    0x00070058, 0x0000002a, 0x00000008, 0x00000084, 0x00000083, 0x00000002, 0x00000082, 0x00050041,
    0x00000024, 0x00000085, 0x00000003, 0x0000002b, 0x0004003d, 0x0000001f, 0x00000086, 0x00000085,
    0x000500c7, 0x0000001f, 0x00000087, 0x00000086, 0x0000002c, 0x000500ab, 0x0000002d, 0x00000009,
    0x00000087, 0x0000002e, 0x000500c7, 0x0000001f, 0x00000088, 0x00000086, 0x0000002f, 0x000500ab,
    0x0000002d, 0x0000000a, 0x00000088, 0x0000002e, 0x000500c7, 0x0000001f, 0x00000089, 0x00000086,
    0x00000030, 0x000500ab, 0x0000002d, 0x0000000b, 0x00000089, 0x0000002e, 0x00050041, 0x00000024,
    0x0000008a, 0x00000003, 0x00000031, 0x0004003d, 0x0000001f, 0x0000008b, 0x0000008a, 0x000500aa,
    0x0000002d, 0x0000008c, 0x0000008b, 0x0000002e, 0x000300f7, 0x0000008d, 0x00000000, 0x000400fa,
    0x0000008c, 0x0000008e, 0x0000008f, 0x000200f8, 0x0000008f, 0x000500aa, 0x0000002d, 0x00000090,
    0x0000008b, 0x0000002c, 0x000300f7, 0x00000091, 0x00000000, 0x000400fa, 0x00000090, 0x00000092,
    0x00000093, 0x000200f8, 0x00000093, 0x000500aa, 0x0000002d, 0x00000094, 0x0000008b, 0x0000002f,
    0x000300f7, 0x00000095, 0x00000000, 0x000400fa, 0x00000094, 0x00000096, 0x00000097, 0x000200f8,
    0x00000097, 0x000500aa, 0x0000002d, 0x00000098, 0x0000008b, 0x0000004b, 0x000300f7, 0x00000099,
    0x00000000, 0x000400fa, 0x00000098, 0x0000009a, 0x0000009b, 0x000200f8, 0x0000009b, 0x000500aa,
    0x0000002d, 0x0000009c, 0x0000008b, 0x00000030, 0x000300f7, 0x0000009d, 0x00000000, 0x000400fa,
    0x0000009c, 0x0000009e, 0x0000009f, 0x000200f8, 0x0000009f, 0x000500aa, 0x0000002d, 0x000000a0,
    0x0000008b, 0x00000050, 0x000200f9, 0x0000009d, 0x000200f8, 0x0000009e, 0x000200f9, 0x0000009d,
    0x000200f8, 0x0000009d, 0x000700f5, 0x0000002d, 0x000000a1, 0x000000a0, 0x0000009f, 0x00000043,
    0x0000009e, 0x000300f7, 0x000000a2, 0x00000000, 0x000400fa, 0x000000a1, 0x000000a3, 0x000000a4,
    0x000200f8, 0x000000a4, 0x000500aa, 0x0000002d, 0x000000a5, 0x0000008b, 0x00000051, 0x000300f7,
    0x000000a6, 0x00000000, 0x000400fa, 0x000000a5, 0x000000a7, 0x000000a8, 0x000200f8, 0x000000a8,
    0x0008004f, 0x00000032, 0x000000a9, 0x00000008, 0x00000008, 0x00000000, 0x00000001, 0x00000002,
    0x0007000c, 0x00000032, 0x000000aa, 0x00000001, 0x00000050, 0x000000a9, 0x00000057, 0x00050094,
    0x00000020, 0x000000ab, 0x000000aa, 0x0000005b, 0x00050041, 0x00000045, 0x000000ac, 0x00000003,
    0x0000005c, 0x0004003d, 0x00000020, 0x000000ad, 0x000000ac, 0x0007000c, 0x00000020, 0x000000ae,
    0x00000001, 0x00000050, 0x000000ad, 0x00000035, 0x00050081, 0x00000020, 0x000000af, 0x00000035,
    0x000000ab, 0x0006000c, 0x00000020, 0x000000b0, 0x00000001, 0x0000001e, 0x000000af, 0x00050081,
    0x00000020, 0x000000b1, 0x00000035, 0x000000ae, 0x0006000c, 0x00000020, 0x000000b2, 0x00000001,
    0x0000001e, 0x000000b1, 0x00050088, 0x00000020, 0x000000b3, 0x000000b0, 0x000000b2, 0x0008000c,
    0x00000020, 0x000000b4, 0x00000001, 0x0000002b, 0x000000b3, 0x00000033, 0x00000035, 0x000300f7,
    0x000000b5, 0x00000000, 0x000300fb, 0x0000002e, 0x000000b6, 0x000200f8, 0x000000b6, 0x000500b8,
    0x0000002d, 0x000000b7, 0x000000b4, 0x0000005d, 0x000300f7, 0x000000b8, 0x00000000, 0x000400fa,
    0x000000b7, 0x000000b9, 0x000000ba, 0x000200f8, 0x000000ba, 0x000500b8, 0x0000002d, 0x000000bb,
    0x000000b4, 0x00000065, 0x000300f7, 0x000000bc, 0x00000000, 0x000400fa, 0x000000bb, 0x000000bd,
    0x000000be, 0x000200f8, 0x000000be, 0x000500b8, 0x0000002d, 0x000000bf, 0x000000b4, 0x00000069,
    0x000300f7, 0x000000c0, 0x00000000, 0x000400fa, 0x000000bf, 0x000000c1, 0x000000c2, 0x000200f8,
    0x000000c2, 0x000500b8, 0x0000002d, 0x000000c3, 0x000000b4, 0x00000066, 0x000300f7, 0x000000c4,
    0x00000000, 0x000400fa, 0x000000c3, 0x000000c5, 0x000000c6, 0x000200f8, 0x000000c6, 0x000500b8,
    0x0000002d, 0x000000c7, 0x000000b4, 0x0000006e, 0x000300f7, 0x000000c8, 0x00000000, 0x000400fa,
    0x000000c7, 0x000000c9, 0x000000ca, 0x000200f8, 0x000000ca, 0x00050083, 0x00000020, 0x000000cb,
    0x000000b4, 0x0000006e, 0x00050085, 0x00000020, 0x000000cc, 0x000000cb, 0x00000072, 0x00060050,
    0x00000032, 0x000000cd, 0x000000cc, 0x000000cc, 0x000000cc, 0x0008000c, 0x00000032, 0x000000ce,
    0x00000001, 0x0000002e, 0x00000071, 0x00000073, 0x000000cd, 0x000200f9, 0x000000b5, 0x000200f8,
    0x000000c9, 0x00050083, 0x00000020, 0x000000cf, 0x000000b4, 0x00000066, 0x00050085, 0x00000020,
    0x000000d0, 0x000000cf, 0x0000006f, 0x00060050, 0x00000032, 0x000000d1, 0x000000d0, 0x000000d0,
    0x000000d0, 0x0008000c, 0x00000032, 0x000000d2, 0x00000001, 0x0000002e, 0x0000006d, 0x00000071,
    0x000000d1, 0x000200f9, 0x000000b5, 0x000200f8, 0x000000c8, 0x000100ff, 0x000200f8, 0x000000c5,
    0x00050083, 0x00000020, 0x000000d3, 0x000000b4, 0x00000069, 0x00050085, 0x00000020, 0x000000d4,
    0x000000d3, 0x0000005e, 0x00060050, 0x00000032, 0x000000d5, 0x000000d4, 0x000000d4, 0x000000d4,
    0x0008000c, 0x00000032, 0x000000d6, 0x00000001, 0x0000002e, 0x0000006a, 0x0000006d, 0x000000d5,
    0x000200f9, 0x000000b5, 0x000200f8, 0x000000c4, 0x000100ff, 0x000200f8, 0x000000c1, 0x00050083,
    0x00000020, 0x000000d7, 0x000000b4, 0x00000065, 0x00050085, 0x00000020, 0x000000d8, 0x000000d7,
    0x0000005e, 0x00060050, 0x00000032, 0x000000d9, 0x000000d8, 0x000000d8, 0x000000d8, 0x0008000c,
    0x00000032, 0x000000da, 0x00000001, 0x0000002e, 0x00000068, 0x0000006a, 0x000000d9, 0x000200f9,
    0x000000b5, 0x000200f8, 0x000000c0, 0x000100ff, 0x000200f8, 0x000000bd, 0x00050083, 0x00000020,
    0x000000db, 0x000000b4, 0x0000005d, 0x00050085, 0x00000020, 0x000000dc, 0x000000db, 0x0000005e,
    0x00060050, 0x00000032, 0x000000dd, 0x000000dc, 0x000000dc, 0x000000dc, 0x0008000c, 0x00000032,
    0x000000de, 0x00000001, 0x0000002e, 0x00000064, 0x00000068, 0x000000dd, 0x000200f9, 0x000000b5,
    0x000200f8, 0x000000bc, 0x000100ff, 0x000200f8, 0x000000b9, 0x00050085, 0x00000020, 0x000000df,
    0x000000b4, 0x0000005e, 0x00060050, 0x00000032, 0x000000e0, 0x000000df, 0x000000df, 0x000000df,
    0x0008000c, 0x00000032, 0x000000e1, 0x00000001, 0x0000002e, 0x00000061, 0x00000064, 0x000000e0,
    0x000200f9, 0x000000b5, 0x000200f8, 0x000000b8, 0x000100ff, 0x000200f8, 0x000000b5, 0x000f00f5,
    0x00000032, 0x000000e2, 0x000000e1, 0x000000b9, 0x000000de, 0x000000bd, 0x000000da, 0x000000c1,
    0x000000d6, 0x000000c5, 0x000000d2, 0x000000c9, 0x000000ce, 0x000000ca, 0x000200f9, 0x000000a6,
    0x000200f8, 0x000000a7, 0x0007004f, 0x00000025, 0x000000e3, 0x00000008, 0x00000008, 0x00000000,
    0x00000001, 0x000300f7, 0x000000e4, 0x00000000, 0x000300fb, 0x0000002e, 0x000000e5, 0x000200f8,
    0x000000e5, 0x0005008e, 0x00000025, 0x000000e6, 0x000000e3, 0x00000052, 0x00050083, 0x00000025,
    0x000000e7, 0x000000e6, 0x0000007e, 0x00050051, 0x00000020, 0x000000e8, 0x000000e7, 0x00000000,
    0x00050051, 0x00000020, 0x000000e9, 0x000000e7, 0x00000001, 0x0006000c, 0x00000020, 0x000000ea,
    0x00000001, 0x00000004, 0x000000e8, 0x00050083, 0x00000020, 0x000000eb, 0x00000035, 0x000000ea,
    0x0006000c, 0x00000020, 0x000000ec, 0x00000001, 0x00000004, 0x000000e9, 0x00050083, 0x00000020,
    0x000000ed, 0x000000eb, 0x000000ec, 0x00060050, 0x00000032, 0x000000ee, 0x000000e8, 0x000000e9,
    0x000000ed, 0x0004007f, 0x00000020, 0x000000ef, 0x000000ed, 0x0007000c, 0x00000020, 0x000000f0,
    0x00000001, 0x00000050, 0x000000ef, 0x00000033, 0x000500be, 0x0000002d, 0x000000f1, 0x000000e8,
    0x00000033, 0x000300f7, 0x000000f2, 0x00000000, 0x000400fa, 0x000000f1, 0x000000f3, 0x000000f4,
    0x000200f8, 0x000000f4, 0x000200f9, 0x000000f2, 0x000200f8, 0x000000f3, 0x0004007f, 0x00000020,
    0x000000f5, 0x000000f0, 0x000200f9, 0x000000f2, 0x000200f8, 0x000000f2, 0x000700f5, 0x00000020,
    0x000000f6, 0x000000f0, 0x000000f4, 0x000000f5, 0x000000f3, 0x00050081, 0x00000020, 0x000000f7,
    0x000000e8, 0x000000f6, 0x00060052, 0x00000032, 0x000000f8, 0x000000f7, 0x000000ee, 0x00000000,
    0x000500be, 0x0000002d, 0x000000f9, 0x000000e9, 0x00000033, 0x000300f7, 0x000000fa, 0x00000000,
    0x000400fa, 0x000000f9, 0x000000fb, 0x000000fc, 0x000200f8, 0x000000fc, 0x000200f9, 0x000000fa,
    0x000200f8, 0x000000fb, 0x0004007f, 0x00000020, 0x000000fd, 0x000000f0, 0x000200f9, 0x000000fa,
    0x000200f8, 0x000000fa, 0x000700f5, 0x00000020, 0x000000fe, 0x000000f0, 0x000000fc, 0x000000fd,
    0x000000fb, 0x00050081, 0x00000020, 0x000000ff, 0x000000e9, 0x000000fe, 0x00060052, 0x00000032,
    0x00000100, 0x000000ff, 0x000000f8, 0x00000001, 0x00050094, 0x00000020, 0x00000101, 0x00000100,
    0x00000100, 0x0004009d, 0x0000002d, 0x00000102, 0x00000101, 0x000300f7, 0x00000103, 0x00000000,
    0x000400fa, 0x00000102, 0x00000104, 0x00000105, 0x000200f8, 0x00000105, 0x0004009c, 0x0000002d,
    0x00000106, 0x00000101, 0x000200f9, 0x00000103, 0x000200f8, 0x00000104, 0x000200f9, 0x00000103,
    0x000200f8, 0x00000103, 0x000700f5, 0x0000002d, 0x00000107, 0x00000106, 0x00000105, 0x00000043,
    0x00000104, 0x000300f7, 0x00000108, 0x00000000, 0x000400fa, 0x00000107, 0x00000109, 0x0000010a,
    0x000200f8, 0x0000010a, 0x000500bc, 0x0000002d, 0x0000010b, 0x00000101, 0x0000004c, 0x000200f9,
    0x00000108, 0x000200f8, 0x00000109, 0x000200f9, 0x00000108, 0x000200f8, 0x00000108, 0x000700f5,
    0x0000002d, 0x0000010c, 0x0000010b, 0x0000010a, 0x00000043, 0x00000109, 0x000300f7, 0x0000010d,
    0x00000000, 0x000400fa, 0x0000010c, 0x0000010e, 0x0000010d, 0x000200f8, 0x0000010e, 0x000200f9,
    0x000000e4, 0x000200f8, 0x0000010d, 0x0006000c, 0x00000020, 0x0000010f, 0x00000001, 0x00000020,
    0x00000101, 0x0005008e, 0x00000032, 0x00000110, 0x00000100, 0x0000010f, 0x000200f9, 0x000000e4,
    0x000200f8, 0x000000e4, 0x000700f5, 0x00000032, 0x00000111, 0x00000053, 0x0000010e, 0x00000110,
    0x0000010d, 0x0005008e, 0x00000032, 0x00000112, 0x00000111, 0x0000004d, 0x00050081, 0x00000032,
    0x00000113, 0x00000112, 0x00000054, 0x0008000c, 0x00000032, 0x00000114, 0x00000001, 0x0000002b,
    0x00000113, 0x00000055, 0x00000056, 0x000200f9, 0x000000a6, 0x000200f8, 0x000000a6, 0x000700f5,
    0x00000032, 0x00000015, 0x000000e2, 0x000000b5, 0x00000114, 0x000000e4, 0x000200f9, 0x000000a2,
    0x000200f8, 0x000000a3, 0x00050051, 0x00000020, 0x00000115, 0x00000008, 0x00000000, 0x0008000c,
    0x00000020, 0x00000116, 0x00000001, 0x0000002b, 0x00000115, 0x00000033, 0x00000035, 0x00060050,
    0x00000032, 0x00000117, 0x00000116, 0x00000116, 0x00000116, 0x000200f9, 0x000000a2, 0x000200f8,
    0x000000a2, 0x000700f5, 0x00000032, 0x00000016, 0x00000015, 0x000000a6, 0x00000117, 0x000000a3,
    0x000200f9, 0x00000099, 0x000200f8, 0x0000009a, 0x0008004f, 0x00000032, 0x00000013, 0x00000008,
    0x00000008, 0x00000000, 0x00000001, 0x00000002, 0x00050094, 0x00000020, 0x00000118, 0x00000013,
    0x00000013, 0x000500ba, 0x0000002d, 0x00000119, 0x00000118, 0x0000004c, 0x000300f7, 0x0000011a,
    0x00000000, 0x000400fa, 0x00000119, 0x0000011b, 0x0000011c, 0x000200f8, 0x0000011c, 0x000200f9,
    0x0000011a, 0x000200f8, 0x0000011b, 0x0006000c, 0x00000032, 0x0000011d, 0x00000001, 0x00000045,
    0x00000013, 0x0005008e, 0x00000032, 0x0000011e, 0x0000011d, 0x0000004d, 0x00050081, 0x00000032,
    0x0000011f, 0x0000011e, 0x0000004e, 0x000200f9, 0x0000011a, 0x000200f8, 0x0000011a, 0x000700f5,
    0x00000032, 0x00000014, 0x0000004f, 0x0000011c, 0x0000011f, 0x0000011b, 0x000200f9, 0x00000099,
    0x000200f8, 0x00000099, 0x000700f5, 0x00000032, 0x00000017, 0x00000016, 0x000000a2, 0x00000014,
    0x0000011a, 0x000200f9, 0x00000095, 0x000200f8, 0x00000096, 0x00050051, 0x00000020, 0x00000120,
    0x00000008, 0x00000000, 0x0008000c, 0x00000020, 0x00000121, 0x00000001, 0x0000002b, 0x00000120,
    0x00000033, 0x00000035, 0x00050041, 0x00000045, 0x00000122, 0x00000003, 0x00000044, 0x0004003d,
    0x00000020, 0x00000123, 0x00000122, 0x0007000c, 0x00000020, 0x00000124, 0x00000001, 0x00000050,
    0x00000123, 0x00000046, 0x00050041, 0x00000045, 0x00000125, 0x00000003, 0x00000047, 0x0004003d,
    0x00000020, 0x00000126, 0x00000125, 0x00050085, 0x00000020, 0x00000127, 0x00000124, 0x00000048,
    0x00050081, 0x00000020, 0x00000128, 0x00000127, 0x00000046, 0x0007000c, 0x00000020, 0x00000129,
    0x00000001, 0x00000050, 0x00000126, 0x00000128, 0x000300f7, 0x0000012a, 0x00000000, 0x000400fa,
    0x0000000a, 0x0000012b, 0x0000012c, 0x000200f8, 0x0000012c, 0x000500b8, 0x0000002d, 0x0000012d,
    0x00000121, 0x0000004a, 0x000300f7, 0x0000012e, 0x00000000, 0x000400fa, 0x0000012d, 0x0000012f,
    0x00000130, 0x000200f8, 0x00000130, 0x000200f9, 0x0000012e, 0x000200f8, 0x0000012f, 0x00050085,
    0x00000020, 0x00000131, 0x00000124, 0x00000129, 0x00050083, 0x00000020, 0x00000132, 0x00000129,
    0x00000124, 0x00050085, 0x00000020, 0x00000133, 0x00000121, 0x00000132, 0x00050083, 0x00000020,
    0x00000134, 0x00000129, 0x00000133, 0x0007000c, 0x00000020, 0x00000135, 0x00000001, 0x00000050,
    0x00000134, 0x00000046, 0x00050088, 0x00000020, 0x00000010, 0x00000131, 0x00000135, 0x00050083,
    0x00000020, 0x00000136, 0x00000010, 0x00000124, 0x0007000c, 0x00000020, 0x00000137, 0x00000001,
    0x00000050, 0x00000132, 0x00000046, 0x00050088, 0x00000020, 0x00000138, 0x00000136, 0x00000137,
    0x0008000c, 0x00000020, 0x00000139, 0x00000001, 0x0000002b, 0x00000138, 0x00000033, 0x00000035,
    0x00050083, 0x00000020, 0x0000013a, 0x00000035, 0x00000139, 0x000200f9, 0x0000012e, 0x000200f8,
    0x0000012e, 0x000700f5, 0x00000020, 0x00000011, 0x00000033, 0x00000130, 0x0000013a, 0x0000012f,
    0x000200f9, 0x0000012a, 0x000200f8, 0x0000012b, 0x000500ba, 0x0000002d, 0x0000013b, 0x00000121,
    0x00000049, 0x000300f7, 0x0000013c, 0x00000000, 0x000400fa, 0x0000013b, 0x0000013d, 0x0000013e,
    0x000200f8, 0x0000013e, 0x000200f9, 0x0000013c, 0x000200f8, 0x0000013d, 0x00050085, 0x00000020,
    0x0000013f, 0x00000124, 0x00000129, 0x00050083, 0x00000020, 0x00000140, 0x00000129, 0x00000124,
    0x00050085, 0x00000020, 0x00000141, 0x00000121, 0x00000140, 0x00050081, 0x00000020, 0x00000142,
    0x00000124, 0x00000141, 0x0007000c, 0x00000020, 0x00000143, 0x00000001, 0x00000050, 0x00000142,
    0x00000046, 0x00050088, 0x00000020, 0x0000000e, 0x0000013f, 0x00000143, 0x00050083, 0x00000020,
    0x00000144, 0x0000000e, 0x00000124, 0x0007000c, 0x00000020, 0x00000145, 0x00000001, 0x00000050,
    0x00000140, 0x00000046, 0x00050088, 0x00000020, 0x00000146, 0x00000144, 0x00000145, 0x0008000c,
    0x00000020, 0x00000147, 0x00000001, 0x0000002b, 0x00000146, 0x00000033, 0x00000035, 0x00050083,
    0x00000020, 0x00000148, 0x00000035, 0x00000147, 0x000200f9, 0x0000013c, 0x000200f8, 0x0000013c,
    0x000700f5, 0x00000020, 0x0000000f, 0x00000033, 0x0000013e, 0x00000148, 0x0000013d, 0x000200f9,
    0x0000012a, 0x000200f8, 0x0000012a, 0x000700f5, 0x00000020, 0x00000012, 0x00000011, 0x0000012e,
    0x0000000f, 0x0000013c, 0x00060050, 0x00000032, 0x00000149, 0x00000012, 0x00000012, 0x00000012,
    0x000200f9, 0x00000095, 0x000200f8, 0x00000095, 0x000700f5, 0x00000032, 0x00000018, 0x00000017,
    0x00000099, 0x00000149, 0x0000012a, 0x000200f9, 0x00000091, 0x000200f8, 0x00000092, 0x00050051,
    0x00000020, 0x0000014a, 0x00000008, 0x00000003, 0x0008000c, 0x00000020, 0x0000014b, 0x00000001,
    0x0000002b, 0x0000014a, 0x00000033, 0x00000035, 0x00060050, 0x00000032, 0x0000014c, 0x0000014b,
    0x0000014b, 0x0000014b, 0x000200f9, 0x00000091, 0x000200f8, 0x00000091, 0x000700f5, 0x00000032,
    0x00000019, 0x00000018, 0x00000095, 0x0000014c, 0x00000092, 0x000200f9, 0x0000008d, 0x000200f8,
    0x0000008e, 0x0008004f, 0x00000032, 0x0000014d, 0x00000008, 0x00000008, 0x00000000, 0x00000001,
    0x00000002, 0x0008000c, 0x00000032, 0x0000014e, 0x00000001, 0x0000002b, 0x0000014d, 0x00000034,
    0x00000036, 0x000300f7, 0x0000014f, 0x00000000, 0x000400fa, 0x0000000b, 0x00000150, 0x00000151,
    0x000200f8, 0x00000151, 0x000200f9, 0x0000014f, 0x000200f8, 0x00000150, 0x000400a8, 0x0000002d,
    0x00000152, 0x00000009, 0x000300f7, 0x00000153, 0x00000000, 0x000400fa, 0x00000152, 0x00000154,
    0x00000155, 0x000200f8, 0x00000155, 0x000200f9, 0x00000153, 0x000200f8, 0x00000154, 0x0008000c,
    0x00000032, 0x00000156, 0x00000001, 0x0000002b, 0x0000014e, 0x00000037, 0x00000038, 0x0005008e,
    0x00000032, 0x00000157, 0x00000156, 0x00000039, 0x00050081, 0x00000032, 0x00000158, 0x00000156,
    0x0000003b, 0x0005008e, 0x00000032, 0x00000159, 0x00000158, 0x0000003c, 0x0007000c, 0x00000032,
    0x0000015a, 0x00000001, 0x0000001a, 0x00000159, 0x0000003e, 0x000500bc, 0x0000003f, 0x0000015b,
    0x00000156, 0x00000041, 0x000600a9, 0x00000032, 0x0000015c, 0x0000015b, 0x00000157, 0x0000015a,
    0x000200f9, 0x00000153, 0x000200f8, 0x00000153, 0x000700f5, 0x00000032, 0x0000000c, 0x0000014e,
    0x00000155, 0x0000015c, 0x00000154, 0x000200f9, 0x0000014f, 0x000200f8, 0x0000014f, 0x000700f5,
    0x00000032, 0x0000000d, 0x0000014e, 0x00000151, 0x0000000c, 0x00000153, 0x000200f9, 0x0000008d,
    0x000200f8, 0x0000008d, 0x000700f5, 0x0000002d, 0x0000001a, 0x00000042, 0x00000091, 0x0000000b,
    0x0000014f, 0x000700f5, 0x00000032, 0x0000001b, 0x00000019, 0x00000091, 0x0000000d, 0x0000014f,
    0x000300f7, 0x0000015d, 0x00000000, 0x000400fa, 0x00000009, 0x0000015e, 0x0000015f, 0x000200f8,
    0x0000015f, 0x000200f9, 0x0000015d, 0x000200f8, 0x0000015e, 0x000400a8, 0x0000002d, 0x00000160,
    0x0000001a, 0x000200f9, 0x0000015d, 0x000200f8, 0x0000015d, 0x000700f5, 0x0000002d, 0x00000161,
    0x00000042, 0x0000015f, 0x00000160, 0x0000015e, 0x000300f7, 0x00000162, 0x00000000, 0x000400fa,
    0x00000161, 0x00000163, 0x00000164, 0x000200f8, 0x00000164, 0x000200f9, 0x00000162, 0x000200f8,
    0x00000163, 0x0008000c, 0x00000032, 0x00000165, 0x00000001, 0x0000002b, 0x0000001b, 0x00000074,
    0x00000075, 0x0005008e, 0x00000032, 0x00000166, 0x00000165, 0x00000076, 0x0007000c, 0x00000032,
    0x00000167, 0x00000001, 0x0000001a, 0x00000165, 0x00000078, 0x0005008e, 0x00000032, 0x00000168,
    0x00000167, 0x00000079, 0x00050083, 0x00000032, 0x00000169, 0x00000168, 0x0000007a, 0x000500bc,
    0x0000003f, 0x0000016a, 0x00000165, 0x0000007c, 0x000600a9, 0x00000032, 0x0000016b, 0x0000016a,
    0x00000166, 0x00000169, 0x000200f9, 0x00000162, 0x000200f8, 0x00000162, 0x000700f5, 0x00000032,
    0x0000001c, 0x0000001b, 0x00000164, 0x0000016b, 0x00000163, 0x00050050, 0x0000002a, 0x0000016c,
    0x0000001c, 0x00000035, 0x0003003e, 0x00000005, 0x0000016c, 0x000100fd, 0x00010038,
];
#[rustfmt::skip]
const DEBUG_INSPECT_FRAG_2D_ARRAY_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x00000172, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00000004, 0x00000005,
    0x00000006, 0x00030010, 0x00000002, 0x00000007, 0x00030003, 0x0000000b, 0x00000001, 0x00080005,
    0x00000007, 0x68737550, 0x736e6f43, 0x746e6174, 0x74735f73, 0x30333464, 0x00000000, 0x00050006,
    0x00000007, 0x00000000, 0x65646f6d, 0x00000000, 0x00060006, 0x00000007, 0x00000001, 0x61727261,
    0x616c5f79, 0x00726579, 0x00050006, 0x00000007, 0x00000002, 0x67616c66, 0x00000073, 0x00060006,
    0x00000007, 0x00000003, 0x5f70696d, 0x6576656c, 0x0000006c, 0x00060006, 0x00000007, 0x00000004,
    0x74706564, 0x656e5f68, 0x00007261, 0x00060006, 0x00000007, 0x00000005, 0x74706564, 0x61665f68,
    0x00000072, 0x00080006, 0x00000007, 0x00000006, 0x5f726468, 0x5f78616d, 0x696d756c, 0x636e616e,
    0x00000065, 0x00050006, 0x00000007, 0x00000007, 0x6461705f, 0x00000031, 0x00030005, 0x00000003,
    0x00006370, 0x00030005, 0x00000006, 0x00007675, 0x00040005, 0x00000004, 0x5f637273, 0x00786574,
    0x00050005, 0x00000008, 0x61735f5f, 0x656c706d, 0x00000064, 0x00050005, 0x00000009, 0x6f636e65,
    0x735f6564, 0x00626772, 0x00050005, 0x0000000a, 0x65766572, 0x5f657372, 0x0000007a, 0x00070005,
    0x0000000b, 0x72756f73, 0x615f6563, 0x6165726c, 0x735f7964, 0x00626772, 0x00030005, 0x0000000c,
    0x00626772, 0x00030005, 0x0000000d, 0x00626772, 0x00030005, 0x0000000e, 0x006e696c, 0x00040005,
    0x0000000f, 0x6d726f6e, 0x00000000, 0x00030005, 0x00000010, 0x006e696c, 0x00040005, 0x00000011,
    0x6d726f6e, 0x00000000, 0x00040005, 0x00000012, 0x6d726f6e, 0x00000000, 0x00030005, 0x00000013,
    0x0000006e, 0x00030005, 0x00000014, 0x00626772, 0x00030005, 0x00000015, 0x00626772, 0x00030005,
    0x00000016, 0x00626772, 0x00030005, 0x00000017, 0x00626772, 0x00030005, 0x00000018, 0x00626772,
    0x00030005, 0x00000019, 0x00626772, 0x00070005, 0x0000001a, 0x70696b73, 0x636e655f, 0x5f65646f,
    0x62677273, 0x00000000, 0x00030005, 0x0000001b, 0x00626772, 0x00030005, 0x0000001c, 0x00626772,
    0x00080005, 0x00000005, 0x72746e65, 0x696f5079, 0x6150746e, 0x5f6d6172, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000002, 0x6e69616d, 0x00000000, 0x00030047, 0x00000007, 0x00000002, 0x00050048,
    0x00000007, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000007, 0x00000001, 0x00000023,
    0x00000004, 0x00050048, 0x00000007, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x00000007,
    0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x00000007, 0x00000004, 0x00000023, 0x00000010,
    0x00050048, 0x00000007, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x00000007, 0x00000006,
    0x00000023, 0x00000018, 0x00050048, 0x00000007, 0x00000007, 0x00000023, 0x0000001c, 0x00040047,
    0x00000006, 0x0000001e, 0x00000000, 0x00040047, 0x00000004, 0x00000021, 0x00000000, 0x00040047,
    0x00000004, 0x00000022, 0x00000000, 0x00040047, 0x00000005, 0x0000001e, 0x00000000, 0x00020013,
    0x0000001d, 0x00030021, 0x0000001e, 0x0000001d, 0x00040015, 0x0000001f, 0x00000020, 0x00000000,
    0x00030016, 0x00000020, 0x00000020, 0x000a001e, 0x00000007, 0x0000001f, 0x0000001f, 0x0000001f,
    0x0000001f, 0x00000020, 0x00000020, 0x00000020, 0x00000020, 0x00040020, 0x00000021, 0x00000009,
    0x00000007, 0x00040015, 0x00000022, 0x00000020, 0x00000001, 0x0004002b, 0x00000022, 0x00000023,
    0x00000001, 0x00040020, 0x00000024, 0x00000009, 0x0000001f, 0x00040017, 0x00000025, 0x00000020,
    0x00000002, 0x00040020, 0x00000026, 0x00000001, 0x00000025, 0x00040017, 0x00000027, 0x00000020,
    0x00000003, 0x0004002b, 0x00000022, 0x00000028, 0x00000003, 0x00090019, 0x00000029, 0x00000020,
    0x00000001, 0x00000002, 0x00000001, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x0000002a,
    0x00000029, 0x00040020, 0x0000002b, 0x00000000, 0x0000002a, 0x00040017, 0x0000002c, 0x00000020,
    0x00000004, 0x0004002b, 0x00000022, 0x0000002d, 0x00000002, 0x0004002b, 0x0000001f, 0x0000002e,
    0x00000001, 0x00020014, 0x0000002f, 0x0004002b, 0x0000001f, 0x00000030, 0x00000000, 0x0004002b,
    0x0000001f, 0x00000031, 0x00000002, 0x0004002b, 0x0000001f, 0x00000032, 0x00000004, 0x0004002b,
    0x00000022, 0x00000033, 0x00000000, 0x0004002b, 0x00000020, 0x00000034, 0x00000000, 0x0006002c,
    0x00000027, 0x00000035, 0x00000034, 0x00000034, 0x00000034, 0x0004002b, 0x00000020, 0x00000036,
    0x3f800000, 0x0006002c, 0x00000027, 0x00000037, 0x00000036, 0x00000036, 0x00000036, 0x0006002c,
    0x00000027, 0x00000038, 0x00000034, 0x00000034, 0x00000034, 0x0006002c, 0x00000027, 0x00000039,
    0x00000036, 0x00000036, 0x00000036, 0x0004002b, 0x00000020, 0x0000003a, 0x3d9e8391, 0x0004002b,
    0x00000020, 0x0000003b, 0x3d6147ae, 0x0006002c, 0x00000027, 0x0000003c, 0x0000003b, 0x0000003b,
    0x0000003b, 0x0004002b, 0x00000020, 0x0000003d, 0x3f72a76f, 0x0004002b, 0x00000020, 0x0000003e,
    0x4019999a, 0x0006002c, 0x00000027, 0x0000003f, 0x0000003e, 0x0000003e, 0x0000003e, 0x00040017,
    0x00000040, 0x0000002f, 0x00000003, 0x0004002b, 0x00000020, 0x00000041, 0x3d25aee6, 0x0006002c,
    0x00000027, 0x00000042, 0x00000041, 0x00000041, 0x00000041, 0x0003002a, 0x0000002f, 0x00000043,
    0x00030029, 0x0000002f, 0x00000044, 0x0004002b, 0x00000022, 0x00000045, 0x00000004, 0x00040020,
    0x00000046, 0x00000009, 0x00000020, 0x0004002b, 0x00000020, 0x00000047, 0x358637bd, 0x0004002b,
    0x00000022, 0x00000048, 0x00000005, 0x0004002b, 0x00000020, 0x00000049, 0x3f8020c5, 0x0004002b,
    0x00000020, 0x0000004a, 0x33d6bf95, 0x0004002b, 0x00000020, 0x0000004b, 0x3f7ffffe, 0x0004002b,
    0x0000001f, 0x0000004c, 0x00000003, 0x0004002b, 0x00000020, 0x0000004d, 0x322bcc77, 0x0004002b,
    0x00000020, 0x0000004e, 0x3f000000, 0x0006002c, 0x00000027, 0x0000004f, 0x0000004e, 0x0000004e,
    0x0000004e, 0x0006002c, 0x00000027, 0x00000050, 0x00000034, 0x00000034, 0x00000034, 0x0004002b,
    0x0000001f, 0x00000051, 0x00000005, 0x0004002b, 0x0000001f, 0x00000052, 0x00000007, 0x0004002b,
    0x00000020, 0x00000053, 0x40000000, 0x0006002c, 0x00000027, 0x00000054, 0x00000034, 0x00000036,
    0x00000034, 0x0006002c, 0x00000027, 0x00000055, 0x0000004e, 0x0000004e, 0x0000004e, 0x0006002c,
    0x00000027, 0x00000056, 0x00000034, 0x00000034, 0x00000034, 0x0006002c, 0x00000027, 0x00000057,
    0x00000036, 0x00000036, 0x00000036, 0x0006002c, 0x00000027, 0x00000058, 0x00000034, 0x00000034,
    0x00000034, 0x0004002b, 0x00000020, 0x00000059, 0x3e59b3d0, 0x0004002b, 0x00000020, 0x0000005a,
    0x3f371759, 0x0004002b, 0x00000020, 0x0000005b, 0x3d93dd98, 0x0006002c, 0x00000027, 0x0000005c,
    0x00000059, 0x0000005a, 0x0000005b, 0x0004002b, 0x00000022, 0x0000005d, 0x00000006, 0x0004002b,
    0x00000020, 0x0000005e, 0x3e4ccccd, 0x0004002b, 0x00000020, 0x0000005f, 0x40a00000, 0x0004002b,
    0x00000020, 0x00000060, 0x3ca3d70a, 0x0004002b, 0x00000020, 0x00000061, 0x3d23d70a, 0x0006002c,
    0x00000027, 0x00000062, 0x00000060, 0x00000061, 0x0000005e, 0x0004002b, 0x00000020, 0x00000063,
    0x3eb33333, 0x0004002b, 0x00000020, 0x00000064, 0x3f666666, 0x0006002c, 0x00000027, 0x00000065,
    0x00000034, 0x00000063, 0x00000064, 0x0004002b, 0x00000020, 0x00000066, 0x3ecccccd, 0x0004002b,
    0x00000020, 0x00000067, 0x3f4ccccd, 0x0004002b, 0x00000020, 0x00000068, 0x3f400000, 0x0006002c,
    0x00000027, 0x00000069, 0x00000034, 0x00000067, 0x00000068, 0x0004002b, 0x00000020, 0x0000006a,
    0x3f19999a, 0x0006002c, 0x00000027, 0x0000006b, 0x0000005e, 0x00000064, 0x0000005e, 0x0004002b,
    0x00000020, 0x0000006c, 0x3f59999a, 0x0004002b, 0x00000020, 0x0000006d, 0x3d4ccccd, 0x0006002c,
    0x00000027, 0x0000006e, 0x00000036, 0x0000006c, 0x0000006d, 0x0004002b, 0x00000020, 0x0000006f,
    0x3f733333, 0x0004002b, 0x00000020, 0x00000070, 0x40d55555, 0x0004002b, 0x00000020, 0x00000071,
    0x3e19999a, 0x0006002c, 0x00000027, 0x00000072, 0x00000036, 0x00000071, 0x0000006d, 0x0004002b,
    0x00000020, 0x00000073, 0x41a00000, 0x0006002c, 0x00000027, 0x00000074, 0x00000036, 0x00000036,
    0x00000036, 0x0006002c, 0x00000027, 0x00000075, 0x00000034, 0x00000034, 0x00000034, 0x0006002c,
    0x00000027, 0x00000076, 0x00000036, 0x00000036, 0x00000036, 0x0004002b, 0x00000020, 0x00000077,
    0x414eb852, 0x0004002b, 0x00000020, 0x00000078, 0x3ed55555, 0x0006002c, 0x00000027, 0x00000079,
    0x00000078, 0x00000078, 0x00000078, 0x0004002b, 0x00000020, 0x0000007a, 0x3f870a3d, 0x0006002c,
    0x00000027, 0x0000007b, 0x0000003b, 0x0000003b, 0x0000003b, 0x0004002b, 0x00000020, 0x0000007c,
    0x3b4d2e1c, 0x0006002c, 0x00000027, 0x0000007d, 0x0000007c, 0x0000007c, 0x0000007c, 0x00040020,
    0x0000007e, 0x00000003, 0x0000002c, 0x0004003b, 0x00000021, 0x00000003, 0x00000009, 0x0004003b,
    0x00000026, 0x00000006, 0x00000001, 0x0004003b, 0x0000002b, 0x00000004, 0x00000000, 0x0004003b,
    0x0000007e, 0x00000005, 0x00000003, 0x0005002c, 0x00000025, 0x0000007f, 0x00000036, 0x00000036,
    0x00050036, 0x0000001d, 0x00000002, 0x00000000, 0x0000001e, 0x000200f8, 0x00000080, 0x00050041,
    0x00000024, 0x00000081, 0x00000003, 0x00000023, 0x0004003d, 0x0000001f, 0x00000082, 0x00000081,
    0x00040070, 0x00000020, 0x00000083, 0x00000082, 0x0004003d, 0x00000025, 0x00000084, 0x00000006,
    0x00050050, 0x00000027, 0x00000085, 0x00000084, 0x00000083, 0x00050041, 0x00000024, 0x00000086,
    0x00000003, 0x00000028, 0x0004003d, 0x0000001f, 0x00000087, 0x00000086, 0x00040070, 0x00000020,
    0x00000088, 0x00000087, 0x0004003d, 0x0000002a, 0x00000089, 0x00000004, 0x00070058, 0x0000002c,
    0x00000008, 0x00000089, 0x00000085, 0x00000002, 0x00000088, 0x00050041, 0x00000024, 0x0000008a,
    0x00000003, 0x0000002d, 0x0004003d, 0x0000001f, 0x0000008b, 0x0000008a, 0x000500c7, 0x0000001f,
    0x0000008c, 0x0000008b, 0x0000002e, 0x000500ab, 0x0000002f, 0x00000009, 0x0000008c, 0x00000030,
    0x000500c7, 0x0000001f, 0x0000008d, 0x0000008b, 0x00000031, 0x000500ab, 0x0000002f, 0x0000000a,
    0x0000008d, 0x00000030, 0x000500c7, 0x0000001f, 0x0000008e, 0x0000008b, 0x00000032, 0x000500ab,
    0x0000002f, 0x0000000b, 0x0000008e, 0x00000030, 0x00050041, 0x00000024, 0x0000008f, 0x00000003,
    0x00000033, 0x0004003d, 0x0000001f, 0x00000090, 0x0000008f, 0x000500aa, 0x0000002f, 0x00000091,
    0x00000090, 0x00000030, 0x000300f7, 0x00000092, 0x00000000, 0x000400fa, 0x00000091, 0x00000093,
    0x00000094, 0x000200f8, 0x00000094, 0x000500aa, 0x0000002f, 0x00000095, 0x00000090, 0x0000002e,
    0x000300f7, 0x00000096, 0x00000000, 0x000400fa, 0x00000095, 0x00000097, 0x00000098, 0x000200f8,
    0x00000098, 0x000500aa, 0x0000002f, 0x00000099, 0x00000090, 0x00000031, 0x000300f7, 0x0000009a,
    0x00000000, 0x000400fa, 0x00000099, 0x0000009b, 0x0000009c, 0x000200f8, 0x0000009c, 0x000500aa,
    0x0000002f, 0x0000009d, 0x00000090, 0x0000004c, 0x000300f7, 0x0000009e, 0x00000000, 0x000400fa,
    0x0000009d, 0x0000009f, 0x000000a0, 0x000200f8, 0x000000a0, 0x000500aa, 0x0000002f, 0x000000a1,
    0x00000090, 0x00000032, 0x000300f7, 0x000000a2, 0x00000000, 0x000400fa, 0x000000a1, 0x000000a3,
    0x000000a4, 0x000200f8, 0x000000a4, 0x000500aa, 0x0000002f, 0x000000a5, 0x00000090, 0x00000051,
    0x000200f9, 0x000000a2, 0x000200f8, 0x000000a3, 0x000200f9, 0x000000a2, 0x000200f8, 0x000000a2,
    0x000700f5, 0x0000002f, 0x000000a6, 0x000000a5, 0x000000a4, 0x00000044, 0x000000a3, 0x000300f7,
    0x000000a7, 0x00000000, 0x000400fa, 0x000000a6, 0x000000a8, 0x000000a9, 0x000200f8, 0x000000a9,
    0x000500aa, 0x0000002f, 0x000000aa, 0x00000090, 0x00000052, 0x000300f7, 0x000000ab, 0x00000000,
    0x000400fa, 0x000000aa, 0x000000ac, 0x000000ad, 0x000200f8, 0x000000ad, 0x0008004f, 0x00000027,
    0x000000ae, 0x00000008, 0x00000008, 0x00000000, 0x00000001, 0x00000002, 0x0007000c, 0x00000027,
    0x000000af, 0x00000001, 0x00000050, 0x000000ae, 0x00000058, 0x00050094, 0x00000020, 0x000000b0,
    0x000000af, 0x0000005c, 0x00050041, 0x00000046, 0x000000b1, 0x00000003, 0x0000005d, 0x0004003d,
    0x00000020, 0x000000b2, 0x000000b1, 0x0007000c, 0x00000020, 0x000000b3, 0x00000001, 0x00000050,
    0x000000b2, 0x00000036, 0x00050081, 0x00000020, 0x000000b4, 0x00000036, 0x000000b0, 0x0006000c,
    0x00000020, 0x000000b5, 0x00000001, 0x0000001e, 0x000000b4, 0x00050081, 0x00000020, 0x000000b6,
    0x00000036, 0x000000b3, 0x0006000c, 0x00000020, 0x000000b7, 0x00000001, 0x0000001e, 0x000000b6,
    0x00050088, 0x00000020, 0x000000b8, 0x000000b5, 0x000000b7, 0x0008000c, 0x00000020, 0x000000b9,
    0x00000001, 0x0000002b, 0x000000b8, 0x00000034, 0x00000036, 0x000300f7, 0x000000ba, 0x00000000,
    0x000300fb, 0x00000030, 0x000000bb, 0x000200f8, 0x000000bb, 0x000500b8, 0x0000002f, 0x000000bc,
    0x000000b9, 0x0000005e, 0x000300f7, 0x000000bd, 0x00000000, 0x000400fa, 0x000000bc, 0x000000be,
    0x000000bf, 0x000200f8, 0x000000bf, 0x000500b8, 0x0000002f, 0x000000c0, 0x000000b9, 0x00000066,
    0x000300f7, 0x000000c1, 0x00000000, 0x000400fa, 0x000000c0, 0x000000c2, 0x000000c3, 0x000200f8,
    0x000000c3, 0x000500b8, 0x0000002f, 0x000000c4, 0x000000b9, 0x0000006a, 0x000300f7, 0x000000c5,
    0x00000000, 0x000400fa, 0x000000c4, 0x000000c6, 0x000000c7, 0x000200f8, 0x000000c7, 0x000500b8,
    0x0000002f, 0x000000c8, 0x000000b9, 0x00000067, 0x000300f7, 0x000000c9, 0x00000000, 0x000400fa,
    0x000000c8, 0x000000ca, 0x000000cb, 0x000200f8, 0x000000cb, 0x000500b8, 0x0000002f, 0x000000cc,
    0x000000b9, 0x0000006f, 0x000300f7, 0x000000cd, 0x00000000, 0x000400fa, 0x000000cc, 0x000000ce,
    0x000000cf, 0x000200f8, 0x000000cf, 0x00050083, 0x00000020, 0x000000d0, 0x000000b9, 0x0000006f,
    0x00050085, 0x00000020, 0x000000d1, 0x000000d0, 0x00000073, 0x00060050, 0x00000027, 0x000000d2,
    0x000000d1, 0x000000d1, 0x000000d1, 0x0008000c, 0x00000027, 0x000000d3, 0x00000001, 0x0000002e,
    0x00000072, 0x00000074, 0x000000d2, 0x000200f9, 0x000000ba, 0x000200f8, 0x000000ce, 0x00050083,
    0x00000020, 0x000000d4, 0x000000b9, 0x00000067, 0x00050085, 0x00000020, 0x000000d5, 0x000000d4,
    0x00000070, 0x00060050, 0x00000027, 0x000000d6, 0x000000d5, 0x000000d5, 0x000000d5, 0x0008000c,
    0x00000027, 0x000000d7, 0x00000001, 0x0000002e, 0x0000006e, 0x00000072, 0x000000d6, 0x000200f9,
    0x000000ba, 0x000200f8, 0x000000cd, 0x000100ff, 0x000200f8, 0x000000ca, 0x00050083, 0x00000020,
    0x000000d8, 0x000000b9, 0x0000006a, 0x00050085, 0x00000020, 0x000000d9, 0x000000d8, 0x0000005f,
    0x00060050, 0x00000027, 0x000000da, 0x000000d9, 0x000000d9, 0x000000d9, 0x0008000c, 0x00000027,
    0x000000db, 0x00000001, 0x0000002e, 0x0000006b, 0x0000006e, 0x000000da, 0x000200f9, 0x000000ba,
    0x000200f8, 0x000000c9, 0x000100ff, 0x000200f8, 0x000000c6, 0x00050083, 0x00000020, 0x000000dc,
    0x000000b9, 0x00000066, 0x00050085, 0x00000020, 0x000000dd, 0x000000dc, 0x0000005f, 0x00060050,
    0x00000027, 0x000000de, 0x000000dd, 0x000000dd, 0x000000dd, 0x0008000c, 0x00000027, 0x000000df,
    0x00000001, 0x0000002e, 0x00000069, 0x0000006b, 0x000000de, 0x000200f9, 0x000000ba, 0x000200f8,
    0x000000c5, 0x000100ff, 0x000200f8, 0x000000c2, 0x00050083, 0x00000020, 0x000000e0, 0x000000b9,
    0x0000005e, 0x00050085, 0x00000020, 0x000000e1, 0x000000e0, 0x0000005f, 0x00060050, 0x00000027,
    0x000000e2, 0x000000e1, 0x000000e1, 0x000000e1, 0x0008000c, 0x00000027, 0x000000e3, 0x00000001,
    0x0000002e, 0x00000065, 0x00000069, 0x000000e2, 0x000200f9, 0x000000ba, 0x000200f8, 0x000000c1,
    0x000100ff, 0x000200f8, 0x000000be, 0x00050085, 0x00000020, 0x000000e4, 0x000000b9, 0x0000005f,
    0x00060050, 0x00000027, 0x000000e5, 0x000000e4, 0x000000e4, 0x000000e4, 0x0008000c, 0x00000027,
    0x000000e6, 0x00000001, 0x0000002e, 0x00000062, 0x00000065, 0x000000e5, 0x000200f9, 0x000000ba,
    0x000200f8, 0x000000bd, 0x000100ff, 0x000200f8, 0x000000ba, 0x000f00f5, 0x00000027, 0x000000e7,
    0x000000e6, 0x000000be, 0x000000e3, 0x000000c2, 0x000000df, 0x000000c6, 0x000000db, 0x000000ca,
    0x000000d7, 0x000000ce, 0x000000d3, 0x000000cf, 0x000200f9, 0x000000ab, 0x000200f8, 0x000000ac,
    0x0007004f, 0x00000025, 0x000000e8, 0x00000008, 0x00000008, 0x00000000, 0x00000001, 0x000300f7,
    0x000000e9, 0x00000000, 0x000300fb, 0x00000030, 0x000000ea, 0x000200f8, 0x000000ea, 0x0005008e,
    0x00000025, 0x000000eb, 0x000000e8, 0x00000053, 0x00050083, 0x00000025, 0x000000ec, 0x000000eb,
    0x0000007f, 0x00050051, 0x00000020, 0x000000ed, 0x000000ec, 0x00000000, 0x00050051, 0x00000020,
    0x000000ee, 0x000000ec, 0x00000001, 0x0006000c, 0x00000020, 0x000000ef, 0x00000001, 0x00000004,
    0x000000ed, 0x00050083, 0x00000020, 0x000000f0, 0x00000036, 0x000000ef, 0x0006000c, 0x00000020,
    0x000000f1, 0x00000001, 0x00000004, 0x000000ee, 0x00050083, 0x00000020, 0x000000f2, 0x000000f0,
    0x000000f1, 0x00060050, 0x00000027, 0x000000f3, 0x000000ed, 0x000000ee, 0x000000f2, 0x0004007f,
    0x00000020, 0x000000f4, 0x000000f2, 0x0007000c, 0x00000020, 0x000000f5, 0x00000001, 0x00000050,
    0x000000f4, 0x00000034, 0x000500be, 0x0000002f, 0x000000f6, 0x000000ed, 0x00000034, 0x000300f7,
    0x000000f7, 0x00000000, 0x000400fa, 0x000000f6, 0x000000f8, 0x000000f9, 0x000200f8, 0x000000f9,
    0x000200f9, 0x000000f7, 0x000200f8, 0x000000f8, 0x0004007f, 0x00000020, 0x000000fa, 0x000000f5,
    0x000200f9, 0x000000f7, 0x000200f8, 0x000000f7, 0x000700f5, 0x00000020, 0x000000fb, 0x000000f5,
    0x000000f9, 0x000000fa, 0x000000f8, 0x00050081, 0x00000020, 0x000000fc, 0x000000ed, 0x000000fb,
    0x00060052, 0x00000027, 0x000000fd, 0x000000fc, 0x000000f3, 0x00000000, 0x000500be, 0x0000002f,
    0x000000fe, 0x000000ee, 0x00000034, 0x000300f7, 0x000000ff, 0x00000000, 0x000400fa, 0x000000fe,
    0x00000100, 0x00000101, 0x000200f8, 0x00000101, 0x000200f9, 0x000000ff, 0x000200f8, 0x00000100,
    0x0004007f, 0x00000020, 0x00000102, 0x000000f5, 0x000200f9, 0x000000ff, 0x000200f8, 0x000000ff,
    0x000700f5, 0x00000020, 0x00000103, 0x000000f5, 0x00000101, 0x00000102, 0x00000100, 0x00050081,
    0x00000020, 0x00000104, 0x000000ee, 0x00000103, 0x00060052, 0x00000027, 0x00000105, 0x00000104,
    0x000000fd, 0x00000001, 0x00050094, 0x00000020, 0x00000106, 0x00000105, 0x00000105, 0x0004009d,
    0x0000002f, 0x00000107, 0x00000106, 0x000300f7, 0x00000108, 0x00000000, 0x000400fa, 0x00000107,
    0x00000109, 0x0000010a, 0x000200f8, 0x0000010a, 0x0004009c, 0x0000002f, 0x0000010b, 0x00000106,
    0x000200f9, 0x00000108, 0x000200f8, 0x00000109, 0x000200f9, 0x00000108, 0x000200f8, 0x00000108,
    0x000700f5, 0x0000002f, 0x0000010c, 0x0000010b, 0x0000010a, 0x00000044, 0x00000109, 0x000300f7,
    0x0000010d, 0x00000000, 0x000400fa, 0x0000010c, 0x0000010e, 0x0000010f, 0x000200f8, 0x0000010f,
    0x000500bc, 0x0000002f, 0x00000110, 0x00000106, 0x0000004d, 0x000200f9, 0x0000010d, 0x000200f8,
    0x0000010e, 0x000200f9, 0x0000010d, 0x000200f8, 0x0000010d, 0x000700f5, 0x0000002f, 0x00000111,
    0x00000110, 0x0000010f, 0x00000044, 0x0000010e, 0x000300f7, 0x00000112, 0x00000000, 0x000400fa,
    0x00000111, 0x00000113, 0x00000112, 0x000200f8, 0x00000113, 0x000200f9, 0x000000e9, 0x000200f8,
    0x00000112, 0x0006000c, 0x00000020, 0x00000114, 0x00000001, 0x00000020, 0x00000106, 0x0005008e,
    0x00000027, 0x00000115, 0x00000105, 0x00000114, 0x000200f9, 0x000000e9, 0x000200f8, 0x000000e9,
    0x000700f5, 0x00000027, 0x00000116, 0x00000054, 0x00000113, 0x00000115, 0x00000112, 0x0005008e,
    0x00000027, 0x00000117, 0x00000116, 0x0000004e, 0x00050081, 0x00000027, 0x00000118, 0x00000117,
    0x00000055, 0x0008000c, 0x00000027, 0x00000119, 0x00000001, 0x0000002b, 0x00000118, 0x00000056,
    0x00000057, 0x000200f9, 0x000000ab, 0x000200f8, 0x000000ab, 0x000700f5, 0x00000027, 0x00000015,
    0x000000e7, 0x000000ba, 0x00000119, 0x000000e9, 0x000200f9, 0x000000a7, 0x000200f8, 0x000000a8,
    0x00050051, 0x00000020, 0x0000011a, 0x00000008, 0x00000000, 0x0008000c, 0x00000020, 0x0000011b,
    0x00000001, 0x0000002b, 0x0000011a, 0x00000034, 0x00000036, 0x00060050, 0x00000027, 0x0000011c,
    0x0000011b, 0x0000011b, 0x0000011b, 0x000200f9, 0x000000a7, 0x000200f8, 0x000000a7, 0x000700f5,
    0x00000027, 0x00000016, 0x00000015, 0x000000ab, 0x0000011c, 0x000000a8, 0x000200f9, 0x0000009e,
    0x000200f8, 0x0000009f, 0x0008004f, 0x00000027, 0x00000013, 0x00000008, 0x00000008, 0x00000000,
    0x00000001, 0x00000002, 0x00050094, 0x00000020, 0x0000011d, 0x00000013, 0x00000013, 0x000500ba,
    0x0000002f, 0x0000011e, 0x0000011d, 0x0000004d, 0x000300f7, 0x0000011f, 0x00000000, 0x000400fa,
    0x0000011e, 0x00000120, 0x00000121, 0x000200f8, 0x00000121, 0x000200f9, 0x0000011f, 0x000200f8,
    0x00000120, 0x0006000c, 0x00000027, 0x00000122, 0x00000001, 0x00000045, 0x00000013, 0x0005008e,
    0x00000027, 0x00000123, 0x00000122, 0x0000004e, 0x00050081, 0x00000027, 0x00000124, 0x00000123,
    0x0000004f, 0x000200f9, 0x0000011f, 0x000200f8, 0x0000011f, 0x000700f5, 0x00000027, 0x00000014,
    0x00000050, 0x00000121, 0x00000124, 0x00000120, 0x000200f9, 0x0000009e, 0x000200f8, 0x0000009e,
    0x000700f5, 0x00000027, 0x00000017, 0x00000016, 0x000000a7, 0x00000014, 0x0000011f, 0x000200f9,
    0x0000009a, 0x000200f8, 0x0000009b, 0x00050051, 0x00000020, 0x00000125, 0x00000008, 0x00000000,
    0x0008000c, 0x00000020, 0x00000126, 0x00000001, 0x0000002b, 0x00000125, 0x00000034, 0x00000036,
    0x00050041, 0x00000046, 0x00000127, 0x00000003, 0x00000045, 0x0004003d, 0x00000020, 0x00000128,
    0x00000127, 0x0007000c, 0x00000020, 0x00000129, 0x00000001, 0x00000050, 0x00000128, 0x00000047,
    0x00050041, 0x00000046, 0x0000012a, 0x00000003, 0x00000048, 0x0004003d, 0x00000020, 0x0000012b,
    0x0000012a, 0x00050085, 0x00000020, 0x0000012c, 0x00000129, 0x00000049, 0x00050081, 0x00000020,
    0x0000012d, 0x0000012c, 0x00000047, 0x0007000c, 0x00000020, 0x0000012e, 0x00000001, 0x00000050,
    0x0000012b, 0x0000012d, 0x000300f7, 0x0000012f, 0x00000000, 0x000400fa, 0x0000000a, 0x00000130,
    0x00000131, 0x000200f8, 0x00000131, 0x000500b8, 0x0000002f, 0x00000132, 0x00000126, 0x0000004b,
    0x000300f7, 0x00000133, 0x00000000, 0x000400fa, 0x00000132, 0x00000134, 0x00000135, 0x000200f8,
    0x00000135, 0x000200f9, 0x00000133, 0x000200f8, 0x00000134, 0x00050085, 0x00000020, 0x00000136,
    0x00000129, 0x0000012e, 0x00050083, 0x00000020, 0x00000137, 0x0000012e, 0x00000129, 0x00050085,
    0x00000020, 0x00000138, 0x00000126, 0x00000137, 0x00050083, 0x00000020, 0x00000139, 0x0000012e,
    0x00000138, 0x0007000c, 0x00000020, 0x0000013a, 0x00000001, 0x00000050, 0x00000139, 0x00000047,
    0x00050088, 0x00000020, 0x00000010, 0x00000136, 0x0000013a, 0x00050083, 0x00000020, 0x0000013b,
    0x00000010, 0x00000129, 0x0007000c, 0x00000020, 0x0000013c, 0x00000001, 0x00000050, 0x00000137,
    0x00000047, 0x00050088, 0x00000020, 0x0000013d, 0x0000013b, 0x0000013c, 0x0008000c, 0x00000020,
    0x0000013e, 0x00000001, 0x0000002b, 0x0000013d, 0x00000034, 0x00000036, 0x00050083, 0x00000020,
    0x0000013f, 0x00000036, 0x0000013e, 0x000200f9, 0x00000133, 0x000200f8, 0x00000133, 0x000700f5,
    0x00000020, 0x00000011, 0x00000034, 0x00000135, 0x0000013f, 0x00000134, 0x000200f9, 0x0000012f,
    0x000200f8, 0x00000130, 0x000500ba, 0x0000002f, 0x00000140, 0x00000126, 0x0000004a, 0x000300f7,
    0x00000141, 0x00000000, 0x000400fa, 0x00000140, 0x00000142, 0x00000143, 0x000200f8, 0x00000143,
    0x000200f9, 0x00000141, 0x000200f8, 0x00000142, 0x00050085, 0x00000020, 0x00000144, 0x00000129,
    0x0000012e, 0x00050083, 0x00000020, 0x00000145, 0x0000012e, 0x00000129, 0x00050085, 0x00000020,
    0x00000146, 0x00000126, 0x00000145, 0x00050081, 0x00000020, 0x00000147, 0x00000129, 0x00000146,
    0x0007000c, 0x00000020, 0x00000148, 0x00000001, 0x00000050, 0x00000147, 0x00000047, 0x00050088,
    0x00000020, 0x0000000e, 0x00000144, 0x00000148, 0x00050083, 0x00000020, 0x00000149, 0x0000000e,
    0x00000129, 0x0007000c, 0x00000020, 0x0000014a, 0x00000001, 0x00000050, 0x00000145, 0x00000047,
    0x00050088, 0x00000020, 0x0000014b, 0x00000149, 0x0000014a, 0x0008000c, 0x00000020, 0x0000014c,
    0x00000001, 0x0000002b, 0x0000014b, 0x00000034, 0x00000036, 0x00050083, 0x00000020, 0x0000014d,
    0x00000036, 0x0000014c, 0x000200f9, 0x00000141, 0x000200f8, 0x00000141, 0x000700f5, 0x00000020,
    0x0000000f, 0x00000034, 0x00000143, 0x0000014d, 0x00000142, 0x000200f9, 0x0000012f, 0x000200f8,
    0x0000012f, 0x000700f5, 0x00000020, 0x00000012, 0x00000011, 0x00000133, 0x0000000f, 0x00000141,
    0x00060050, 0x00000027, 0x0000014e, 0x00000012, 0x00000012, 0x00000012, 0x000200f9, 0x0000009a,
    0x000200f8, 0x0000009a, 0x000700f5, 0x00000027, 0x00000018, 0x00000017, 0x0000009e, 0x0000014e,
    0x0000012f, 0x000200f9, 0x00000096, 0x000200f8, 0x00000097, 0x00050051, 0x00000020, 0x0000014f,
    0x00000008, 0x00000003, 0x0008000c, 0x00000020, 0x00000150, 0x00000001, 0x0000002b, 0x0000014f,
    0x00000034, 0x00000036, 0x00060050, 0x00000027, 0x00000151, 0x00000150, 0x00000150, 0x00000150,
    0x000200f9, 0x00000096, 0x000200f8, 0x00000096, 0x000700f5, 0x00000027, 0x00000019, 0x00000018,
    0x0000009a, 0x00000151, 0x00000097, 0x000200f9, 0x00000092, 0x000200f8, 0x00000093, 0x0008004f,
    0x00000027, 0x00000152, 0x00000008, 0x00000008, 0x00000000, 0x00000001, 0x00000002, 0x0008000c,
    0x00000027, 0x00000153, 0x00000001, 0x0000002b, 0x00000152, 0x00000035, 0x00000037, 0x000300f7,
    0x00000154, 0x00000000, 0x000400fa, 0x0000000b, 0x00000155, 0x00000156, 0x000200f8, 0x00000156,
    0x000200f9, 0x00000154, 0x000200f8, 0x00000155, 0x000400a8, 0x0000002f, 0x00000157, 0x00000009,
    0x000300f7, 0x00000158, 0x00000000, 0x000400fa, 0x00000157, 0x00000159, 0x0000015a, 0x000200f8,
    0x0000015a, 0x000200f9, 0x00000158, 0x000200f8, 0x00000159, 0x0008000c, 0x00000027, 0x0000015b,
    0x00000001, 0x0000002b, 0x00000153, 0x00000038, 0x00000039, 0x0005008e, 0x00000027, 0x0000015c,
    0x0000015b, 0x0000003a, 0x00050081, 0x00000027, 0x0000015d, 0x0000015b, 0x0000003c, 0x0005008e,
    0x00000027, 0x0000015e, 0x0000015d, 0x0000003d, 0x0007000c, 0x00000027, 0x0000015f, 0x00000001,
    0x0000001a, 0x0000015e, 0x0000003f, 0x000500bc, 0x00000040, 0x00000160, 0x0000015b, 0x00000042,
    0x000600a9, 0x00000027, 0x00000161, 0x00000160, 0x0000015c, 0x0000015f, 0x000200f9, 0x00000158,
    0x000200f8, 0x00000158, 0x000700f5, 0x00000027, 0x0000000c, 0x00000153, 0x0000015a, 0x00000161,
    0x00000159, 0x000200f9, 0x00000154, 0x000200f8, 0x00000154, 0x000700f5, 0x00000027, 0x0000000d,
    0x00000153, 0x00000156, 0x0000000c, 0x00000158, 0x000200f9, 0x00000092, 0x000200f8, 0x00000092,
    0x000700f5, 0x0000002f, 0x0000001a, 0x00000043, 0x00000096, 0x0000000b, 0x00000154, 0x000700f5,
    0x00000027, 0x0000001b, 0x00000019, 0x00000096, 0x0000000d, 0x00000154, 0x000300f7, 0x00000162,
    0x00000000, 0x000400fa, 0x00000009, 0x00000163, 0x00000164, 0x000200f8, 0x00000164, 0x000200f9,
    0x00000162, 0x000200f8, 0x00000163, 0x000400a8, 0x0000002f, 0x00000165, 0x0000001a, 0x000200f9,
    0x00000162, 0x000200f8, 0x00000162, 0x000700f5, 0x0000002f, 0x00000166, 0x00000043, 0x00000164,
    0x00000165, 0x00000163, 0x000300f7, 0x00000167, 0x00000000, 0x000400fa, 0x00000166, 0x00000168,
    0x00000169, 0x000200f8, 0x00000169, 0x000200f9, 0x00000167, 0x000200f8, 0x00000168, 0x0008000c,
    0x00000027, 0x0000016a, 0x00000001, 0x0000002b, 0x0000001b, 0x00000075, 0x00000076, 0x0005008e,
    0x00000027, 0x0000016b, 0x0000016a, 0x00000077, 0x0007000c, 0x00000027, 0x0000016c, 0x00000001,
    0x0000001a, 0x0000016a, 0x00000079, 0x0005008e, 0x00000027, 0x0000016d, 0x0000016c, 0x0000007a,
    0x00050083, 0x00000027, 0x0000016e, 0x0000016d, 0x0000007b, 0x000500bc, 0x00000040, 0x0000016f,
    0x0000016a, 0x0000007d, 0x000600a9, 0x00000027, 0x00000170, 0x0000016f, 0x0000016b, 0x0000016e,
    0x000200f9, 0x00000167, 0x000200f8, 0x00000167, 0x000700f5, 0x00000027, 0x0000001c, 0x0000001b,
    0x00000169, 0x00000170, 0x00000168, 0x00050050, 0x0000002c, 0x00000171, 0x0000001c, 0x00000036,
    0x0003003e, 0x00000005, 0x00000171, 0x000100fd, 0x00010038,
];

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
