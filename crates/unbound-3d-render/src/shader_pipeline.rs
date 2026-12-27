use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::CString;
use std::fmt;

use ash::vk;
use ash::vk::Handle as _;
use unbound_3d_core::{CullMode, FrontFace};

use crate::contract::pass_desc::CanvasFormat;
use crate::contract::shader_pipeline::{
    BlendFactor, BlendOp, BlendState, ColorWriteMask, CompareOp, ComputePipelineDesc, DepthState,
    GraphicsPipelineDesc, PolygonMode, PrimitiveTopology, ShaderBindingDesc, ShaderBindingKind,
    ShaderModuleDesc, ShaderPipelineCacheKey, ShaderPipelineDesc, ShaderReflectionDesc,
    ShaderStage, StencilFaceState, StencilOp, StencilState, VertexAttributeFormat,
    VertexInputLayout,
};
use crate::error::{RenderError, RenderResult};
use crate::vk_helpers::DeviceContext;

#[path = "pipeline_cache_store.rs"]
pub mod cache_store;

pub const SPIRV_MAGIC_NUMBER: u32 = 0x0723_0203;

#[inline]
#[must_use]
pub const fn canvas_format_to_vk(format: CanvasFormat) -> vk::Format {
    match format {
        CanvasFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        CanvasFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        CanvasFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        CanvasFormat::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
        CanvasFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        CanvasFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        CanvasFormat::R16Float => vk::Format::R16_SFLOAT,
        CanvasFormat::R32Float => vk::Format::R32_SFLOAT,
        CanvasFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
        CanvasFormat::Rg32Float => vk::Format::R32G32_SFLOAT,
        CanvasFormat::R8Unorm => vk::Format::R8_UNORM,
        CanvasFormat::R32Uint => vk::Format::R32_UINT,
        CanvasFormat::D32Float => vk::Format::D32_SFLOAT,
        CanvasFormat::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        CanvasFormat::D32FloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
    }
}

#[inline]
#[must_use]
pub const fn compare_op_to_vk(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

#[inline]
#[must_use]
pub const fn stencil_op_to_vk(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

#[inline]
pub fn stencil_face_to_vk(face: StencilFaceState) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(stencil_op_to_vk(face.fail_op))
        .pass_op(stencil_op_to_vk(face.pass_op))
        .depth_fail_op(stencil_op_to_vk(face.depth_fail_op))
        .compare_op(compare_op_to_vk(face.compare_op))
        .compare_mask(u32::from(face.compare_mask))
        .write_mask(u32::from(face.write_mask))
        .reference(u32::from(face.reference))
}

#[inline]
pub fn depth_stencil_state_to_vk(
    depth: DepthState,
    stencil: StencilState,
) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth.test_enabled)
        .depth_write_enable(depth.write_enabled)
        .depth_compare_op(compare_op_to_vk(depth.compare_op))
        .depth_bounds_test_enable(false)
        .stencil_test_enable(stencil.enabled)
        .front(stencil_face_to_vk(stencil.front))
        .back(stencil_face_to_vk(stencil.back))
}

#[inline]
#[must_use]
pub const fn blend_factor_to_vk(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
    }
}

#[inline]
#[must_use]
pub const fn blend_op_to_vk(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

#[inline]
#[must_use]
pub fn color_write_mask_to_vk(mask: ColorWriteMask) -> vk::ColorComponentFlags {
    let mut flags = vk::ColorComponentFlags::empty();
    if mask.contains(ColorWriteMask::R) {
        flags |= vk::ColorComponentFlags::R;
    }
    if mask.contains(ColorWriteMask::G) {
        flags |= vk::ColorComponentFlags::G;
    }
    if mask.contains(ColorWriteMask::B) {
        flags |= vk::ColorComponentFlags::B;
    }
    if mask.contains(ColorWriteMask::A) {
        flags |= vk::ColorComponentFlags::A;
    }
    flags
}

#[inline]
pub fn blend_state_to_vk(blend: BlendState) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(blend.enabled)
        .src_color_blend_factor(blend_factor_to_vk(blend.src_color))
        .dst_color_blend_factor(blend_factor_to_vk(blend.dst_color))
        .color_blend_op(blend_op_to_vk(blend.color_op))
        .src_alpha_blend_factor(blend_factor_to_vk(blend.src_alpha))
        .dst_alpha_blend_factor(blend_factor_to_vk(blend.dst_alpha))
        .alpha_blend_op(blend_op_to_vk(blend.alpha_op))
        .color_write_mask(color_write_mask_to_vk(blend.write_mask))
}

#[inline]
#[must_use]
pub const fn cull_mode_to_vk(cull: CullMode) -> vk::CullModeFlags {
    match cull {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

#[inline]
#[must_use]
pub const fn front_face_to_vk(front_face: FrontFace) -> vk::FrontFace {
    match front_face {
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
    }
}

#[inline]
#[must_use]
pub const fn primitive_topology_to_vk(topology: PrimitiveTopology) -> vk::PrimitiveTopology {
    match topology {
        PrimitiveTopology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        PrimitiveTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        PrimitiveTopology::LineList => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::PointList => vk::PrimitiveTopology::POINT_LIST,
    }
}

#[inline]
#[must_use]
pub const fn polygon_mode_to_vk(mode: PolygonMode) -> vk::PolygonMode {
    match mode {
        PolygonMode::Fill => vk::PolygonMode::FILL,
        PolygonMode::Line => vk::PolygonMode::LINE,
        PolygonMode::Point => vk::PolygonMode::POINT,
    }
}

#[inline]
#[must_use]
pub const fn vertex_attribute_format_to_vk(format: VertexAttributeFormat) -> vk::Format {
    match format {
        VertexAttributeFormat::Float2 => vk::Format::R32G32_SFLOAT,
        VertexAttributeFormat::Float3 => vk::Format::R32G32B32_SFLOAT,
        VertexAttributeFormat::Float4 => vk::Format::R32G32B32A32_SFLOAT,
        VertexAttributeFormat::Unorm8x4 => vk::Format::R8G8B8A8_UNORM,
        VertexAttributeFormat::Uint1 => vk::Format::R32_UINT,
        VertexAttributeFormat::Uint4 => vk::Format::R32G32B32A32_UINT,
    }
}

#[must_use]
pub fn vertex_input_layout_to_vk(
    layout: &VertexInputLayout,
) -> (
    Vec<vk::VertexInputBindingDescription>,
    Vec<vk::VertexInputAttributeDescription>,
) {
    let bindings = layout
        .bindings
        .iter()
        .map(|binding| {
            vk::VertexInputBindingDescription::default()
                .binding(binding.binding)
                .stride(binding.stride)
                .input_rate(if binding.per_instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                })
        })
        .collect();

    let attributes = layout
        .attributes
        .iter()
        .map(|attr| {
            vk::VertexInputAttributeDescription::default()
                .location(attr.location)
                .binding(attr.binding)
                .format(vertex_attribute_format_to_vk(attr.format))
                .offset(attr.offset)
        })
        .collect();

    (bindings, attributes)
}

pub fn msaa_samples_to_vk(samples: u8) -> RenderResult<vk::SampleCountFlags> {
    match samples {
        1 => Ok(vk::SampleCountFlags::TYPE_1),
        2 => Ok(vk::SampleCountFlags::TYPE_2),
        4 => Ok(vk::SampleCountFlags::TYPE_4),
        8 => Ok(vk::SampleCountFlags::TYPE_8),
        other => Err(RenderError::InvalidInput(format!(
            "unsupported msaa_samples value {other}; expected one of 1, 2, 4, 8"
        ))),
    }
}

#[inline]
#[must_use]
pub const fn shader_stage_to_vk(stage: ShaderStage) -> vk::ShaderStageFlags {
    match stage {
        ShaderStage::Vertex => vk::ShaderStageFlags::VERTEX,
        ShaderStage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        ShaderStage::Compute => vk::ShaderStageFlags::COMPUTE,
    }
}

#[inline]
#[must_use]
pub const fn shader_binding_kind_to_vk(kind: ShaderBindingKind) -> vk::DescriptorType {
    match kind {
        ShaderBindingKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        ShaderBindingKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        ShaderBindingKind::Sampler => vk::DescriptorType::SAMPLER,
        ShaderBindingKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        ShaderBindingKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
    }
}

fn validate_shader_module_desc(module: &ShaderModuleDesc) -> RenderResult<CString> {
    if module.spirv_words.len() < 5 {
        return Err(RenderError::InvalidInput(format!(
            "shader '{}' spirv_words length ({}) is shorter than SPIR-V header (5 words)",
            module.source_label,
            module.spirv_words.len()
        )));
    }
    if module.spirv_words[0] != SPIRV_MAGIC_NUMBER {
        return Err(RenderError::InvalidInput(format!(
            "shader '{}' has invalid SPIR-V magic 0x{:08x} (expected 0x{:08x})",
            module.source_label, module.spirv_words[0], SPIRV_MAGIC_NUMBER
        )));
    }
    if module.entry_point.is_empty() {
        return Err(RenderError::InvalidInput(format!(
            "shader '{}' entry_point must not be empty",
            module.source_label
        )));
    }
    CString::new(module.entry_point.as_str()).map_err(|_| {
        RenderError::InvalidInput(format!(
            "shader '{}' entry_point contains interior NUL byte",
            module.source_label
        ))
    })
}

pub fn validate_graphics_pipeline_runtime_invariants(
    desc: &GraphicsPipelineDesc,
    fill_mode_non_solid_supported: bool,
) -> RenderResult<()> {
    if desc.polygon_mode != PolygonMode::Fill && !fill_mode_non_solid_supported {
        return Err(RenderError::InvalidInput(format!(
            "graphics pipeline requests polygon_mode {:?} but device fill_mode_non_solid feature is disabled",
            desc.polygon_mode
        )));
    }
    if (desc.depth_state.test_enabled || desc.depth_state.write_enabled)
        && !desc
            .depth_stencil_format
            .is_some_and(CanvasFormat::has_depth)
    {
        return Err(RenderError::InvalidInput(
            "graphics pipeline enables depth test or write without a depth-capable depth_stencil_format"
                .to_owned(),
        ));
    }
    if desc.stencil_state.enabled
        && !desc
            .depth_stencil_format
            .is_some_and(CanvasFormat::has_stencil)
    {
        return Err(RenderError::InvalidInput(
            "graphics pipeline enables stencil test without a stencil-capable depth_stencil_format"
                .to_owned(),
        ));
    }
    if !desc.push_constant_size.is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "graphics pipeline push_constant_size ({}) must be 4-byte aligned",
            desc.push_constant_size
        )));
    }
    Ok(())
}

pub fn validate_compute_pipeline_runtime_invariants(
    desc: &ComputePipelineDesc,
) -> RenderResult<()> {
    if !desc.push_constant_size.is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "compute pipeline push_constant_size ({}) must be 4-byte aligned",
            desc.push_constant_size
        )));
    }
    Ok(())
}

#[must_use]
pub fn default_push_constant_stages(desc: &ShaderPipelineDesc) -> vk::ShaderStageFlags {
    match desc {
        ShaderPipelineDesc::Graphics(g) => {
            if g.fragment_shader.is_some() {
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
            } else {
                vk::ShaderStageFlags::VERTEX
            }
        }
        ShaderPipelineDesc::Compute(_) => vk::ShaderStageFlags::COMPUTE,
    }
}

pub fn build_pipeline_layout(
    device: &ash::Device,
    set_layouts: &[vk::DescriptorSetLayout],
    push_constant_size: u32,
    push_constant_stages: vk::ShaderStageFlags,
) -> RenderResult<vk::PipelineLayout> {
    if !push_constant_size.is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "pipeline layout push_constant_size ({push_constant_size}) must be 4-byte aligned"
        )));
    }
    let push_range = vk::PushConstantRange::default()
        .stage_flags(push_constant_stages)
        .offset(0)
        .size(push_constant_size);
    let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(set_layouts);
    if push_constant_size > 0 {
        info = info.push_constant_ranges(std::slice::from_ref(&push_range));
    }
    let layout = unsafe { device.create_pipeline_layout(&info, None)? };
    Ok(layout)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledPipelineInfo {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub bind_point: vk::PipelineBindPoint,
    pub cache_key: ShaderPipelineCacheKey,
    pub push_constant_size: u32,
    pub push_constant_stages: vk::ShaderStageFlags,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShaderPipelineCacheStats {
    pub entries: usize,
    pub hits: u64,
    pub misses: u64,
    pub graphics_count: usize,
    pub compute_count: usize,
}

#[derive(Debug)]
pub enum PipelineHotSwapError {
    TargetPipelineNotFound {
        cache_key: ShaderPipelineCacheKey,
    },
    PipelineKindMismatch {
        expected: vk::PipelineBindPoint,
        actual: vk::PipelineBindPoint,
    },
    IncompatibleReflectionLayout {
        reasons: Vec<String>,
    },
    CompilationFailed {
        source: RenderError,
    },
}

impl fmt::Display for PipelineHotSwapError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TargetPipelineNotFound { cache_key } => {
                write!(
                    f,
                    "hot-swap target pipeline not found in cache (cache_key={cache_key:?})"
                )
            }
            Self::PipelineKindMismatch { expected, actual } => {
                write!(
                    f,
                    "hot-swap pipeline kind mismatch: expected {expected:?}, got {actual:?}"
                )
            }
            Self::IncompatibleReflectionLayout { reasons } => {
                write!(
                    f,
                    "hot-swap reflection layout incompatible: {}",
                    reasons.join("; ")
                )
            }
            Self::CompilationFailed { source } => {
                write!(f, "hot-swap pipeline compilation failed: {source}")
            }
        }
    }
}

impl std::error::Error for PipelineHotSwapError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::CompilationFailed { source } => Some(source),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotSwapPipelineResult {
    pub active: CompiledPipelineInfo,
    pub retired_pipeline: vk::Pipeline,
    pub pending_retired_count: usize,
}

pub fn validate_reflection_layout_compatibility(
    old_desc: &ShaderPipelineDesc,
    new_desc: &ShaderPipelineDesc,
) -> Result<(), PipelineHotSwapError> {
    match (old_desc, new_desc) {
        (ShaderPipelineDesc::Graphics(old_g), ShaderPipelineDesc::Graphics(new_g)) => {
            let mut reasons = Vec::new();
            if old_g.fragment_shader.is_some() != new_g.fragment_shader.is_some() {
                reasons.push(
                    "graphics pipeline fragment stage presence changed across hot-swap".to_owned(),
                );
            }
            if old_g.push_constant_size != new_g.push_constant_size {
                reasons.push(format!(
                    "graphics push_constant_size changed from {} to {}",
                    old_g.push_constant_size, new_g.push_constant_size
                ));
            }
            if new_g.vertex_shader.reflection.push_constant_size > old_g.push_constant_size {
                reasons.push(format!(
                    "vertex shader reflection push_constant_size ({}) exceeds pipeline layout size ({})",
                    new_g.vertex_shader.reflection.push_constant_size, old_g.push_constant_size
                ));
            }
            if let Some(frag) = &new_g.fragment_shader
                && frag.reflection.push_constant_size > old_g.push_constant_size
            {
                reasons.push(format!(
                    "fragment shader reflection push_constant_size ({}) exceeds pipeline layout size ({})",
                    frag.reflection.push_constant_size, old_g.push_constant_size
                ));
            }

            let old_bindings = collect_graphics_bindings(old_g, &mut reasons, "old");
            let new_bindings = collect_graphics_bindings(new_g, &mut reasons, "new");
            compare_binding_maps(&old_bindings, &new_bindings, &mut reasons);

            if !reasons.is_empty() {
                return Err(PipelineHotSwapError::IncompatibleReflectionLayout { reasons });
            }
            Ok(())
        }
        (ShaderPipelineDesc::Compute(old_c), ShaderPipelineDesc::Compute(new_c)) => {
            let mut reasons = Vec::new();
            if old_c.push_constant_size != new_c.push_constant_size {
                reasons.push(format!(
                    "compute push_constant_size changed from {} to {}",
                    old_c.push_constant_size, new_c.push_constant_size
                ));
            }
            if new_c.compute_shader.reflection.push_constant_size > old_c.push_constant_size {
                reasons.push(format!(
                    "compute shader reflection push_constant_size ({}) exceeds pipeline layout size ({})",
                    new_c.compute_shader.reflection.push_constant_size, old_c.push_constant_size
                ));
            }

            let old_bindings = collect_reflection_bindings(
                &[&old_c.compute_shader.reflection],
                &mut reasons,
                "old",
            );
            let new_bindings = collect_reflection_bindings(
                &[&new_c.compute_shader.reflection],
                &mut reasons,
                "new",
            );
            compare_binding_maps(&old_bindings, &new_bindings, &mut reasons);

            if !reasons.is_empty() {
                return Err(PipelineHotSwapError::IncompatibleReflectionLayout { reasons });
            }
            Ok(())
        }
        (ShaderPipelineDesc::Graphics(_), ShaderPipelineDesc::Compute(_)) => {
            Err(PipelineHotSwapError::PipelineKindMismatch {
                expected: vk::PipelineBindPoint::GRAPHICS,
                actual: vk::PipelineBindPoint::COMPUTE,
            })
        }
        (ShaderPipelineDesc::Compute(_), ShaderPipelineDesc::Graphics(_)) => {
            Err(PipelineHotSwapError::PipelineKindMismatch {
                expected: vk::PipelineBindPoint::COMPUTE,
                actual: vk::PipelineBindPoint::GRAPHICS,
            })
        }
    }
}

fn collect_graphics_bindings(
    desc: &GraphicsPipelineDesc,
    reasons: &mut Vec<String>,
    label: &str,
) -> BTreeMap<(u32, u32), ShaderBindingDesc> {
    let mut reflections = vec![&desc.vertex_shader.reflection];
    if let Some(frag) = &desc.fragment_shader {
        reflections.push(&frag.reflection);
    }
    collect_reflection_bindings(&reflections, reasons, label)
}

fn collect_reflection_bindings(
    reflections: &[&ShaderReflectionDesc],
    reasons: &mut Vec<String>,
    label: &str,
) -> BTreeMap<(u32, u32), ShaderBindingDesc> {
    let mut map: BTreeMap<(u32, u32), ShaderBindingDesc> = BTreeMap::new();
    for refl in reflections {
        for binding in &refl.bindings {
            let key = (binding.set, binding.binding);
            match map.get_mut(&key) {
                Some(existing) => {
                    if existing.kind != binding.kind || existing.count != binding.count {
                        reasons.push(format!(
                            "{label} pipeline has conflicting stage bindings at set={}, binding={}",
                            binding.set, binding.binding
                        ));
                    }
                    existing.stage_mask |= binding.stage_mask;
                }
                None => {
                    map.insert(key, binding.clone());
                }
            }
        }
    }
    map
}

fn compare_binding_maps(
    old_map: &BTreeMap<(u32, u32), ShaderBindingDesc>,
    new_map: &BTreeMap<(u32, u32), ShaderBindingDesc>,
    reasons: &mut Vec<String>,
) {
    for (&(set, binding), new_b) in new_map {
        let Some(old_b) = old_map.get(&(set, binding)) else {
            reasons.push(format!(
                "new shader introduces undeclared descriptor binding (set={set}, binding={binding}, kind={:?})",
                new_b.kind
            ));
            continue;
        };
        if new_b.kind != old_b.kind {
            reasons.push(format!(
                "descriptor binding (set={set}, binding={binding}) kind changed from {:?} to {:?}",
                old_b.kind, new_b.kind
            ));
        }
        if new_b.count != old_b.count {
            reasons.push(format!(
                "descriptor binding (set={set}, binding={binding}) count changed from {} to {}",
                old_b.count, new_b.count
            ));
        }
        if (new_b.stage_mask & !old_b.stage_mask) != 0 {
            reasons.push(format!(
                "descriptor binding (set={set}, binding={binding}) expanded stage_mask from 0x{:x} to 0x{:x}",
                old_b.stage_mask, new_b.stage_mask
            ));
        }
    }
}

struct CacheEntry {
    desc: ShaderPipelineDesc,
    info: CompiledPipelineInfo,
}

struct RetiredPipeline {
    pipeline: vk::Pipeline,
    retire_fence: Option<vk::Fence>,
}

type FullPipelineCacheKey = (ShaderPipelineCacheKey, u64);

pub struct ShaderPipelineCache {
    vk_cache: vk::PipelineCache,
    entries: HashMap<FullPipelineCacheKey, Vec<CacheEntry>>,
    retired_pipelines: VecDeque<RetiredPipeline>,
    hits: u64,
    misses: u64,
    graphics_count: usize,
    compute_count: usize,
    load_outcome: cache_store::PipelineCacheLoadOutcome,
}

impl ShaderPipelineCache {
    pub fn new(device: &ash::Device) -> RenderResult<Self> {
        let vk_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)? };
        Ok(Self {
            vk_cache,
            entries: HashMap::new(),
            retired_pipelines: VecDeque::new(),
            hits: 0,
            misses: 0,
            graphics_count: 0,
            compute_count: 0,
            load_outcome: cache_store::PipelineCacheLoadOutcome::Rebuilt(
                cache_store::PipelineCacheInvalidateReason::EmptyInput,
            ),
        })
    }

    pub fn new_with_persisted_bytes(ctx: &DeviceContext, bytes: &[u8]) -> RenderResult<Self> {
        let validated =
            cache_store::validate_persisted_pipeline_cache(bytes, &ctx.device_properties);
        if let Some(payload) = validated.payload_bytes.as_deref() {
            let create_info = vk::PipelineCacheCreateInfo::default().initial_data(payload);
            // SAFETY: Valid logical device and validated initial_data slice remains alive for the Vulkan call.
            if let Ok(vk_cache) = unsafe { ctx.device.create_pipeline_cache(&create_info, None) } {
                return Ok(Self {
                    vk_cache,
                    entries: HashMap::new(),
                    retired_pipelines: VecDeque::new(),
                    hits: 0,
                    misses: 0,
                    graphics_count: 0,
                    compute_count: 0,
                    load_outcome: cache_store::PipelineCacheLoadOutcome::Loaded,
                });
            }
            // SAFETY: Falling back to an empty pipeline cache on a valid logical device.
            let vk_cache = unsafe {
                ctx.device
                    .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?
            };
            return Ok(Self {
                vk_cache,
                entries: HashMap::new(),
                retired_pipelines: VecDeque::new(),
                hits: 0,
                misses: 0,
                graphics_count: 0,
                compute_count: 0,
                load_outcome: cache_store::PipelineCacheLoadOutcome::Rebuilt(
                    cache_store::PipelineCacheInvalidateReason::DriverRejected,
                ),
            });
        }

        // SAFETY: Creating an empty pipeline cache on a valid logical device after validation fallback.
        let vk_cache = unsafe {
            ctx.device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)?
        };
        Ok(Self {
            vk_cache,
            entries: HashMap::new(),
            retired_pipelines: VecDeque::new(),
            hits: 0,
            misses: 0,
            graphics_count: 0,
            compute_count: 0,
            load_outcome: validated.outcome,
        })
    }

    pub fn export_persisted_bytes(&self, ctx: &DeviceContext) -> RenderResult<Vec<u8>> {
        if self.vk_cache == vk::PipelineCache::null() {
            return Err(RenderError::InvalidInput(
                "pipeline cache has already been destroyed".to_owned(),
            ));
        }
        // SAFETY: Valid logical device and live non-null vk_cache handle.
        let raw_payload = unsafe { ctx.device.get_pipeline_cache_data(self.vk_cache)? };
        Ok(cache_store::encode_persisted_pipeline_cache(
            &ctx.device_properties,
            &raw_payload,
        ))
    }

    #[inline]
    #[must_use]
    pub const fn load_outcome(&self) -> cache_store::PipelineCacheLoadOutcome {
        self.load_outcome
    }

    #[inline]
    #[must_use]
    pub const fn vk_pipeline_cache(&self) -> vk::PipelineCache {
        self.vk_cache
    }

    #[must_use]
    pub fn stats(&self) -> ShaderPipelineCacheStats {
        let entries = self.entries.values().map(Vec::len).sum();
        ShaderPipelineCacheStats {
            entries,
            hits: self.hits,
            misses: self.misses,
            graphics_count: self.graphics_count,
            compute_count: self.compute_count,
        }
    }

    #[must_use]
    pub fn lookup(
        &self,
        cache_key: ShaderPipelineCacheKey,
        layout: vk::PipelineLayout,
    ) -> Option<CompiledPipelineInfo> {
        let full_key: FullPipelineCacheKey = (cache_key, layout.as_raw());
        self.entries
            .get(&full_key)
            .and_then(|bucket| bucket.first())
            .map(|entry| entry.info)
    }

    #[inline]
    #[must_use]
    pub fn pending_retired_pipeline_count(&self) -> usize {
        self.retired_pipelines.len()
    }

    pub fn get_or_create(
        &mut self,
        ctx: &DeviceContext,
        desc: &ShaderPipelineDesc,
        layout: vk::PipelineLayout,
    ) -> RenderResult<CompiledPipelineInfo> {
        if layout == vk::PipelineLayout::null() {
            return Err(RenderError::InvalidInput(
                "pipeline layout must not be null".to_owned(),
            ));
        }

        let cache_key = desc.cache_key();
        let full_key: FullPipelineCacheKey = (cache_key, layout.as_raw());

        if let Some(bucket) = self.entries.get(&full_key)
            && let Some(found) = bucket.iter().find(|entry| entry.desc == *desc)
        {
            self.hits = self.hits.saturating_add(1);
            return Ok(found.info);
        }

        desc.validate()?;
        let push_constant_stages = default_push_constant_stages(desc);
        let compiled = match desc {
            ShaderPipelineDesc::Graphics(g) => build_graphics_shader_pipeline(
                ctx,
                self.vk_cache,
                layout,
                cache_key,
                g,
                push_constant_stages,
            )?,
            ShaderPipelineDesc::Compute(c) => build_compute_shader_pipeline(
                ctx,
                self.vk_cache,
                layout,
                cache_key,
                c,
                push_constant_stages,
            )?,
        };

        self.misses = self.misses.saturating_add(1);
        match desc {
            ShaderPipelineDesc::Graphics(_) => self.graphics_count += 1,
            ShaderPipelineDesc::Compute(_) => self.compute_count += 1,
        }
        self.entries.entry(full_key).or_default().push(CacheEntry {
            desc: desc.clone(),
            info: compiled,
        });

        Ok(compiled)
    }

    pub fn try_hot_swap_pipeline(
        &mut self,
        ctx: &DeviceContext,
        old_cache_key: ShaderPipelineCacheKey,
        layout: vk::PipelineLayout,
        new_desc: &ShaderPipelineDesc,
        retire_fence: Option<vk::Fence>,
    ) -> Result<HotSwapPipelineResult, PipelineHotSwapError> {
        if layout == vk::PipelineLayout::null() {
            return Err(PipelineHotSwapError::CompilationFailed {
                source: RenderError::InvalidInput("pipeline layout must not be null".to_owned()),
            });
        }

        let old_full_key: FullPipelineCacheKey = (old_cache_key, layout.as_raw());
        let old_desc_snapshot = self
            .entries
            .get(&old_full_key)
            .and_then(|bucket| bucket.first())
            .map(|entry| entry.desc.clone())
            .ok_or(PipelineHotSwapError::TargetPipelineNotFound {
                cache_key: old_cache_key,
            })?;

        validate_reflection_layout_compatibility(&old_desc_snapshot, new_desc)?;

        new_desc
            .validate()
            .map_err(|source| PipelineHotSwapError::CompilationFailed { source })?;
        let new_cache_key = new_desc.cache_key();
        let push_constant_stages = default_push_constant_stages(new_desc);
        let new_compiled = match new_desc {
            ShaderPipelineDesc::Graphics(g) => build_graphics_shader_pipeline(
                ctx,
                self.vk_cache,
                layout,
                new_cache_key,
                g,
                push_constant_stages,
            ),
            ShaderPipelineDesc::Compute(c) => build_compute_shader_pipeline(
                ctx,
                self.vk_cache,
                layout,
                new_cache_key,
                c,
                push_constant_stages,
            ),
        }
        .map_err(|source| PipelineHotSwapError::CompilationFailed { source })?;

        let old_entry = self
            .entries
            .get_mut(&old_full_key)
            .and_then(|bucket| {
                if bucket.is_empty() {
                    None
                } else {
                    Some(bucket.remove(0))
                }
            })
            .ok_or(PipelineHotSwapError::TargetPipelineNotFound {
                cache_key: old_cache_key,
            })?;
        if self.entries.get(&old_full_key).is_some_and(Vec::is_empty) {
            self.entries.remove(&old_full_key);
        }

        if old_entry.info.pipeline != vk::Pipeline::null() {
            self.retired_pipelines.push_back(RetiredPipeline {
                pipeline: old_entry.info.pipeline,
                retire_fence,
            });
        }

        let new_full_key: FullPipelineCacheKey = (new_cache_key, layout.as_raw());
        let new_bucket = self.entries.entry(new_full_key).or_default();
        if let Some(existing_same) = new_bucket.iter_mut().find(|e| e.desc == *new_desc) {
            if existing_same.info.pipeline != vk::Pipeline::null() {
                self.retired_pipelines.push_back(RetiredPipeline {
                    pipeline: existing_same.info.pipeline,
                    retire_fence,
                });
            }
            existing_same.info = new_compiled;
            match new_desc {
                ShaderPipelineDesc::Graphics(_) => {
                    self.graphics_count = self.graphics_count.saturating_sub(1);
                }
                ShaderPipelineDesc::Compute(_) => {
                    self.compute_count = self.compute_count.saturating_sub(1);
                }
            }
        } else {
            new_bucket.push(CacheEntry {
                desc: new_desc.clone(),
                info: new_compiled,
            });
        }

        Ok(HotSwapPipelineResult {
            active: new_compiled,
            retired_pipeline: old_entry.info.pipeline,
            pending_retired_count: self.retired_pipelines.len(),
        })
    }

    pub fn reclaim_retired_pipelines(&mut self, device: &ash::Device) -> RenderResult<usize> {
        let mut destroyed = 0usize;
        let mut still_pending = VecDeque::with_capacity(self.retired_pipelines.len());

        while let Some(item) = self.retired_pipelines.pop_front() {
            let ready = match item.retire_fence {
                None => true,
                Some(fence) if fence == vk::Fence::null() => true,
                Some(fence) => unsafe { device.get_fence_status(fence)? },
            };
            if ready {
                if item.pipeline != vk::Pipeline::null() {
                    unsafe {
                        device.destroy_pipeline(item.pipeline, None);
                    }
                    destroyed += 1;
                }
            } else {
                still_pending.push_back(item);
            }
        }

        self.retired_pipelines = still_pending;
        Ok(destroyed)
    }

    pub fn clear_pipelines(&mut self, device: &ash::Device) {
        for bucket in self.entries.values_mut() {
            for entry in bucket.drain(..) {
                if entry.info.pipeline != vk::Pipeline::null() {
                    unsafe {
                        device.destroy_pipeline(entry.info.pipeline, None);
                    }
                }
            }
        }
        self.entries.clear();
        while let Some(retired) = self.retired_pipelines.pop_front() {
            if retired.pipeline != vk::Pipeline::null() {
                unsafe {
                    device.destroy_pipeline(retired.pipeline, None);
                }
            }
        }
        self.graphics_count = 0;
        self.compute_count = 0;
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.clear_pipelines(device);
        if self.vk_cache != vk::PipelineCache::null() {
            unsafe {
                device.destroy_pipeline_cache(self.vk_cache, None);
            }
            self.vk_cache = vk::PipelineCache::null();
        }
    }
}

fn create_shader_module_from_words(
    device: &ash::Device,
    words: &[u32],
) -> RenderResult<vk::ShaderModule> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    let module = unsafe { device.create_shader_module(&info, None)? };
    Ok(module)
}

fn build_graphics_shader_pipeline(
    ctx: &DeviceContext,
    vk_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    cache_key: ShaderPipelineCacheKey,
    desc: &GraphicsPipelineDesc,
    push_constant_stages: vk::ShaderStageFlags,
) -> RenderResult<CompiledPipelineInfo> {
    let fill_non_solid = ctx.device_features.fill_mode_non_solid == vk::TRUE;
    validate_graphics_pipeline_runtime_invariants(desc, fill_non_solid)?;

    let samples = msaa_samples_to_vk(desc.msaa_samples)?;
    let vert_entry = validate_shader_module_desc(&desc.vertex_shader)?;
    let frag_entry = match &desc.fragment_shader {
        Some(frag) => Some(validate_shader_module_desc(frag)?),
        None => None,
    };

    let vert_module =
        create_shader_module_from_words(&ctx.device, &desc.vertex_shader.spirv_words)?;
    let frag_module = match &desc.fragment_shader {
        Some(frag) => match create_shader_module_from_words(&ctx.device, &frag.spirv_words) {
            Ok(module) => Some(module),
            Err(err) => {
                unsafe { ctx.device.destroy_shader_module(vert_module, None) };
                return Err(err);
            }
        },
        None => None,
    };

    let mut stages = Vec::with_capacity(if frag_module.is_some() { 2 } else { 1 });
    stages.push(
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_module)
            .name(vert_entry.as_c_str()),
    );
    if let (Some(module), Some(entry)) = (frag_module, frag_entry.as_ref()) {
        stages.push(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(module)
                .name(entry.as_c_str()),
        );
    }

    let (bindings, attributes) = vertex_input_layout_to_vk(&desc.vertex_layout);
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(primitive_topology_to_vk(desc.topology))
        .primitive_restart_enable(false);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(false)
        .rasterizer_discard_enable(false)
        .polygon_mode(polygon_mode_to_vk(desc.polygon_mode))
        .cull_mode(cull_mode_to_vk(desc.cull_mode))
        .front_face(front_face_to_vk(desc.front_face))
        .depth_bias_enable(false)
        .line_width(1.0);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);

    let depth_stencil = depth_stencil_state_to_vk(desc.depth_state, desc.stencil_state);

    let vk_blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc
        .blend_states
        .iter()
        .copied()
        .map(blend_state_to_vk)
        .collect();
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&vk_blend_attachments);

    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let vk_color_formats: Vec<vk::Format> = desc
        .color_formats
        .iter()
        .copied()
        .map(canvas_format_to_vk)
        .collect();
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&vk_color_formats);
    if let Some(ds_format) = desc.depth_stencil_format {
        let vk_ds = canvas_format_to_vk(ds_format);
        if ds_format.has_depth() {
            rendering_info = rendering_info.depth_attachment_format(vk_ds);
        }
        if ds_format.has_stencil() {
            rendering_info = rendering_info.stencil_attachment_format(vk_ds);
        }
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

    let create_res = unsafe {
        ctx.device
            .create_graphics_pipelines(vk_cache, &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))
    };

    unsafe {
        if let Some(module) = frag_module {
            ctx.device.destroy_shader_module(module, None);
        }
        ctx.device.destroy_shader_module(vert_module, None);
    }

    let pipeline = create_res?.into_iter().next().ok_or_else(|| {
        RenderError::InvalidInput("vulkan returned empty graphics pipeline list".to_owned())
    })?;

    Ok(CompiledPipelineInfo {
        pipeline,
        layout,
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        cache_key,
        push_constant_size: desc.push_constant_size,
        push_constant_stages,
    })
}

fn build_compute_shader_pipeline(
    ctx: &DeviceContext,
    vk_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    cache_key: ShaderPipelineCacheKey,
    desc: &ComputePipelineDesc,
    push_constant_stages: vk::ShaderStageFlags,
) -> RenderResult<CompiledPipelineInfo> {
    validate_compute_pipeline_runtime_invariants(desc)?;

    let entry = validate_shader_module_desc(&desc.compute_shader)?;
    let module = create_shader_module_from_words(&ctx.device, &desc.compute_shader.spirv_words)?;

    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry.as_c_str());

    let create_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);

    let create_res = unsafe {
        ctx.device
            .create_compute_pipelines(vk_cache, &[create_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))
    };

    unsafe {
        ctx.device.destroy_shader_module(module, None);
    }

    let pipeline = create_res?.into_iter().next().ok_or_else(|| {
        RenderError::InvalidInput("vulkan returned empty compute pipeline list".to_owned())
    })?;
    Ok(CompiledPipelineInfo {
        pipeline,
        layout,
        bind_point: vk::PipelineBindPoint::COMPUTE,
        cache_key,
        push_constant_size: desc.push_constant_size,
        push_constant_stages,
    })
}

#[cfg(test)]
mod tests {
    use ash::vk;
    use unbound_3d_core::{CullMode, FrontFace};

    use super::{
        SPIRV_MAGIC_NUMBER, blend_factor_to_vk, blend_op_to_vk, blend_state_to_vk,
        canvas_format_to_vk, color_write_mask_to_vk, compare_op_to_vk, cull_mode_to_vk,
        depth_stencil_state_to_vk, front_face_to_vk, msaa_samples_to_vk, polygon_mode_to_vk,
        primitive_topology_to_vk, shader_binding_kind_to_vk, shader_stage_to_vk,
        stencil_face_to_vk, stencil_op_to_vk, validate_compute_pipeline_runtime_invariants,
        validate_graphics_pipeline_runtime_invariants, vertex_attribute_format_to_vk,
        vertex_input_layout_to_vk,
    };
    use crate::contract::pass_desc::CanvasFormat;
    use crate::contract::shader_pipeline::{
        BlendFactor, BlendOp, BlendState, ColorWriteMask, CompareOp, ComputePipelineDesc,
        DepthState, GraphicsPipelineDesc, PolygonMode, PrimitiveTopology, ShaderBindingKind,
        ShaderModuleDesc, ShaderReflectionDesc, ShaderStage, StencilFaceState, StencilOp,
        StencilState, VertexAttributeDesc, VertexAttributeFormat, VertexBindingDesc,
        VertexInputLayout,
    };

    fn dummy_module(stage: ShaderStage) -> ShaderModuleDesc {
        ShaderModuleDesc {
            stage,
            entry_point: "main".to_owned(),
            spirv_words: vec![SPIRV_MAGIC_NUMBER, 0x0001_0600, 0, 1, 0],
            source_label: "test.spv".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        }
    }

    #[test]
    fn all_state_enums_translate_accurately_to_vulkan() {
        assert_eq!(
            canvas_format_to_vk(CanvasFormat::Rgba8Unorm),
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            canvas_format_to_vk(CanvasFormat::Rgba16Float),
            vk::Format::R16G16B16A16_SFLOAT
        );
        assert_eq!(
            canvas_format_to_vk(CanvasFormat::D32FloatS8Uint),
            vk::Format::D32_SFLOAT_S8_UINT
        );
        assert_eq!(
            canvas_format_to_vk(CanvasFormat::D24UnormS8Uint),
            vk::Format::D24_UNORM_S8_UINT
        );
        assert_eq!(
            canvas_format_to_vk(CanvasFormat::R32Uint),
            vk::Format::R32_UINT
        );

        assert_eq!(compare_op_to_vk(CompareOp::Never), vk::CompareOp::NEVER);
        assert_eq!(compare_op_to_vk(CompareOp::Equal), vk::CompareOp::EQUAL);
        assert_eq!(
            compare_op_to_vk(CompareOp::NotEqual),
            vk::CompareOp::NOT_EQUAL
        );
        assert_eq!(
            compare_op_to_vk(CompareOp::GreaterOrEqual),
            vk::CompareOp::GREATER_OR_EQUAL
        );
        assert_eq!(compare_op_to_vk(CompareOp::Always), vk::CompareOp::ALWAYS);

        assert_eq!(stencil_op_to_vk(StencilOp::Keep), vk::StencilOp::KEEP);
        assert_eq!(stencil_op_to_vk(StencilOp::Zero), vk::StencilOp::ZERO);
        assert_eq!(stencil_op_to_vk(StencilOp::Replace), vk::StencilOp::REPLACE);
        assert_eq!(
            stencil_op_to_vk(StencilOp::IncrementClamp),
            vk::StencilOp::INCREMENT_AND_CLAMP
        );
        assert_eq!(
            stencil_op_to_vk(StencilOp::DecrementWrap),
            vk::StencilOp::DECREMENT_AND_WRAP
        );

        assert_eq!(
            blend_factor_to_vk(BlendFactor::SrcAlpha),
            vk::BlendFactor::SRC_ALPHA
        );
        assert_eq!(
            blend_factor_to_vk(BlendFactor::OneMinusSrcAlpha),
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        );
        assert_eq!(blend_op_to_vk(BlendOp::Add), vk::BlendOp::ADD);
        assert_eq!(blend_op_to_vk(BlendOp::Subtract), vk::BlendOp::SUBTRACT);
        assert_eq!(blend_op_to_vk(BlendOp::Max), vk::BlendOp::MAX);

        assert_eq!(
            color_write_mask_to_vk(ColorWriteMask::NONE),
            vk::ColorComponentFlags::empty()
        );
        assert_eq!(
            color_write_mask_to_vk(ColorWriteMask::R | ColorWriteMask::B),
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::B
        );
        assert_eq!(
            color_write_mask_to_vk(ColorWriteMask::ALL),
            vk::ColorComponentFlags::RGBA
        );

        assert_eq!(cull_mode_to_vk(CullMode::None), vk::CullModeFlags::NONE);
        assert_eq!(cull_mode_to_vk(CullMode::Front), vk::CullModeFlags::FRONT);
        assert_eq!(cull_mode_to_vk(CullMode::Back), vk::CullModeFlags::BACK);

        assert_eq!(
            front_face_to_vk(FrontFace::CounterClockwise),
            vk::FrontFace::COUNTER_CLOCKWISE
        );
        assert_eq!(
            front_face_to_vk(FrontFace::Clockwise),
            vk::FrontFace::CLOCKWISE
        );

        assert_eq!(
            primitive_topology_to_vk(PrimitiveTopology::TriangleStrip),
            vk::PrimitiveTopology::TRIANGLE_STRIP
        );
        assert_eq!(polygon_mode_to_vk(PolygonMode::Line), vk::PolygonMode::LINE);
        assert_eq!(
            vertex_attribute_format_to_vk(VertexAttributeFormat::Float2),
            vk::Format::R32G32_SFLOAT
        );
        assert_eq!(
            vertex_attribute_format_to_vk(VertexAttributeFormat::Unorm8x4),
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            shader_stage_to_vk(ShaderStage::Compute),
            vk::ShaderStageFlags::COMPUTE
        );
        assert_eq!(
            shader_binding_kind_to_vk(ShaderBindingKind::StorageBuffer),
            vk::DescriptorType::STORAGE_BUFFER
        );

        assert_eq!(
            msaa_samples_to_vk(1).ok(),
            Some(vk::SampleCountFlags::TYPE_1)
        );
        assert_eq!(
            msaa_samples_to_vk(4).ok(),
            Some(vk::SampleCountFlags::TYPE_4)
        );
        assert!(msaa_samples_to_vk(3).is_err());
    }

    #[test]
    fn depth_stencil_blend_and_vertex_layout_translate_with_full_precision() {
        let stencil = StencilState {
            enabled: true,
            front: StencilFaceState {
                fail_op: StencilOp::Keep,
                pass_op: StencilOp::Replace,
                depth_fail_op: StencilOp::Zero,
                compare_op: CompareOp::NotEqual,
                compare_mask: 0x0f,
                write_mask: 0xf0,
                reference: 0x05,
            },
            back: StencilFaceState {
                fail_op: StencilOp::Invert,
                pass_op: StencilOp::IncrementWrap,
                depth_fail_op: StencilOp::DecrementClamp,
                compare_op: CompareOp::Equal,
                compare_mask: 0xff,
                write_mask: 0x01,
                reference: 0x02,
            },
        };
        let vk_front = stencil_face_to_vk(stencil.front);
        assert_eq!(vk_front.pass_op, vk::StencilOp::REPLACE);
        assert_eq!(vk_front.depth_fail_op, vk::StencilOp::ZERO);
        assert_eq!(vk_front.compare_mask, 0x0f);
        assert_eq!(vk_front.write_mask, 0xf0);
        assert_eq!(vk_front.reference, 0x05);

        let vk_ds = depth_stencil_state_to_vk(DepthState::REVERSE_Z_READ_ONLY, stencil);
        assert_eq!(vk_ds.depth_test_enable, vk::TRUE);
        assert_eq!(vk_ds.depth_write_enable, vk::FALSE);
        assert_eq!(vk_ds.depth_compare_op, vk::CompareOp::GREATER_OR_EQUAL);
        assert_eq!(vk_ds.stencil_test_enable, vk::TRUE);
        assert_eq!(vk_ds.back.fail_op, vk::StencilOp::INVERT);
        assert_eq!(vk_ds.back.reference, 0x02);

        let custom_blend = BlendState {
            enabled: true,
            src_color: BlendFactor::SrcAlpha,
            dst_color: BlendFactor::One,
            color_op: BlendOp::ReverseSubtract,
            src_alpha: BlendFactor::One,
            dst_alpha: BlendFactor::Zero,
            alpha_op: BlendOp::Max,
            write_mask: ColorWriteMask::RGB,
        };
        let vk_blend = blend_state_to_vk(custom_blend);
        assert_eq!(vk_blend.blend_enable, vk::TRUE);
        assert_eq!(vk_blend.color_blend_op, vk::BlendOp::REVERSE_SUBTRACT);
        assert_eq!(vk_blend.alpha_blend_op, vk::BlendOp::MAX);
        assert_eq!(
            vk_blend.color_write_mask,
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G | vk::ColorComponentFlags::B
        );

        let (empty_b, empty_a) = vertex_input_layout_to_vk(&VertexInputLayout::default());
        assert!(empty_b.is_empty());
        assert!(empty_a.is_empty());

        let layout = VertexInputLayout {
            bindings: vec![
                VertexBindingDesc {
                    binding: 0,
                    stride: 16,
                    per_instance: false,
                },
                VertexBindingDesc {
                    binding: 1,
                    stride: 32,
                    per_instance: true,
                },
            ],
            attributes: vec![
                VertexAttributeDesc {
                    location: 0,
                    binding: 0,
                    offset: 0,
                    format: VertexAttributeFormat::Float2,
                },
                VertexAttributeDesc {
                    location: 1,
                    binding: 1,
                    offset: 8,
                    format: VertexAttributeFormat::Float4,
                },
            ],
        };
        let (vk_b, vk_a) = vertex_input_layout_to_vk(&layout);
        assert_eq!(vk_b.len(), 2);
        assert_eq!(vk_b[0].input_rate, vk::VertexInputRate::VERTEX);
        assert_eq!(vk_b[1].input_rate, vk::VertexInputRate::INSTANCE);
        assert_eq!(vk_a.len(), 2);
        assert_eq!(vk_a[1].offset, 8);
        assert_eq!(vk_a[1].format, vk::Format::R32G32B32A32_SFLOAT);
    }

    #[test]
    fn runtime_invariants_reject_missing_stencil_attachment_and_unsupported_polygon_mode() {
        let base = GraphicsPipelineDesc {
            vertex_shader: dummy_module(ShaderStage::Vertex),
            fragment_shader: Some(dummy_module(ShaderStage::Fragment)),
            vertex_layout: VertexInputLayout::default(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            depth_state: DepthState::DISABLED,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::OPAQUE],
            color_formats: vec![CanvasFormat::Rgba8Unorm],
            depth_stencil_format: None,
            msaa_samples: 1,
            push_constant_size: 16,
        };
        assert!(validate_graphics_pipeline_runtime_invariants(&base, false).is_ok());

        let mut bad_stencil = base.clone();
        bad_stencil.stencil_state.enabled = true;
        bad_stencil.depth_stencil_format = Some(CanvasFormat::D32Float);
        assert!(validate_graphics_pipeline_runtime_invariants(&bad_stencil, true).is_err());

        bad_stencil.depth_stencil_format = Some(CanvasFormat::D32FloatS8Uint);
        assert!(validate_graphics_pipeline_runtime_invariants(&bad_stencil, true).is_ok());

        let mut bad_depth = base.clone();
        bad_depth.depth_state = DepthState::REVERSE_Z_READ_WRITE;
        assert!(validate_graphics_pipeline_runtime_invariants(&bad_depth, true).is_err());

        let mut bad_poly = base;
        bad_poly.polygon_mode = PolygonMode::Line;
        assert!(validate_graphics_pipeline_runtime_invariants(&bad_poly, false).is_err());
        assert!(validate_graphics_pipeline_runtime_invariants(&bad_poly, true).is_ok());

        let bad_compute = ComputePipelineDesc {
            compute_shader: dummy_module(ShaderStage::Compute),
            workgroup_size: [8, 8, 1],
            push_constant_size: 6,
        };
        assert!(validate_compute_pipeline_runtime_invariants(&bad_compute).is_err());
    }

    #[test]
    fn reflection_layout_compatibility_detects_breaking_changes() {
        use super::{PipelineHotSwapError, validate_reflection_layout_compatibility};
        use crate::contract::shader_pipeline::{ShaderBindingDesc, ShaderPipelineDesc};

        let mut old_frag = dummy_module(ShaderStage::Fragment);
        old_frag.reflection = ShaderReflectionDesc {
            push_constant_size: 16,
            workgroup_size: [0, 0, 0],
            bindings: vec![ShaderBindingDesc {
                set: 0,
                binding: 0,
                kind: ShaderBindingKind::UniformBuffer,
                count: 1,
                stage_mask: 1 << 1,
            }],
        };

        let base_gfx = GraphicsPipelineDesc {
            vertex_shader: dummy_module(ShaderStage::Vertex),
            fragment_shader: Some(old_frag.clone()),
            vertex_layout: VertexInputLayout::default(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            depth_state: DepthState::DISABLED,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::OPAQUE],
            color_formats: vec![CanvasFormat::Rgba8Unorm],
            depth_stencil_format: None,
            msaa_samples: 1,
            push_constant_size: 16,
        };
        let old_desc = ShaderPipelineDesc::graphics(base_gfx.clone());

        let mut compatible_gfx = base_gfx.clone();
        if let Some(frag) = compatible_gfx.fragment_shader.as_mut() {
            frag.spirv_words.push(0x0001_0038);
        }
        assert!(
            validate_reflection_layout_compatibility(
                &old_desc,
                &ShaderPipelineDesc::graphics(compatible_gfx)
            )
            .is_ok()
        );

        let mut added_binding_gfx = base_gfx.clone();
        if let Some(frag) = added_binding_gfx.fragment_shader.as_mut() {
            frag.reflection.bindings.push(ShaderBindingDesc {
                set: 1,
                binding: 0,
                kind: ShaderBindingKind::SampledImage,
                count: 1,
                stage_mask: 1 << 1,
            });
        }
        assert!(matches!(
            validate_reflection_layout_compatibility(
                &old_desc,
                &ShaderPipelineDesc::graphics(added_binding_gfx)
            ),
            Err(PipelineHotSwapError::IncompatibleReflectionLayout { .. })
        ));

        let mut changed_kind_gfx = base_gfx.clone();
        if let Some(frag) = changed_kind_gfx.fragment_shader.as_mut() {
            frag.reflection.bindings[0].kind = ShaderBindingKind::StorageBuffer;
        }
        assert!(matches!(
            validate_reflection_layout_compatibility(
                &old_desc,
                &ShaderPipelineDesc::graphics(changed_kind_gfx)
            ),
            Err(PipelineHotSwapError::IncompatibleReflectionLayout { .. })
        ));

        let mut bigger_pc_gfx = base_gfx;
        if let Some(frag) = bigger_pc_gfx.fragment_shader.as_mut() {
            frag.reflection.push_constant_size = 32;
        }
        assert!(matches!(
            validate_reflection_layout_compatibility(
                &old_desc,
                &ShaderPipelineDesc::graphics(bigger_pc_gfx)
            ),
            Err(PipelineHotSwapError::IncompatibleReflectionLayout { .. })
        ));

        let compute_desc = ShaderPipelineDesc::Compute(ComputePipelineDesc {
            compute_shader: dummy_module(ShaderStage::Compute),
            workgroup_size: [8, 8, 1],
            push_constant_size: 16,
        });
        assert!(matches!(
            validate_reflection_layout_compatibility(&old_desc, &compute_desc),
            Err(PipelineHotSwapError::PipelineKindMismatch { .. })
        ));
    }
}
