use core::fmt;
use core::hash::Hash;
use core::ops::{BitAnd, BitOr};

use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace};

use crate::contract::pass_desc::CanvasFormat;
use crate::error::{RenderError, RenderResult};

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ShaderPipelineHandle(pub u32);

impl Default for ShaderPipelineHandle {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl ShaderPipelineHandle {
    pub const INVALID: Self = Self(u32::MAX);

    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != Self::INVALID.0
    }
}

impl fmt::Display for ShaderPipelineHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_valid() {
            write!(f, "ShaderPipelineHandle({})", self.0)
        } else {
            f.write_str("ShaderPipelineHandle(INVALID)")
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderBindingKind {
    SampledImage,
    StorageImage,
    Sampler,
    UniformBuffer,
    StorageBuffer,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShaderBindingDesc {
    pub set: u32,
    pub binding: u32,
    pub kind: ShaderBindingKind,
    pub count: u32,
    pub stage_mask: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShaderReflectionDesc {
    pub push_constant_size: u32,
    pub workgroup_size: [u32; 3],
    pub bindings: Vec<ShaderBindingDesc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShaderModuleDesc {
    pub stage: ShaderStage,
    pub entry_point: String,
    pub spirv_words: Vec<u32>,
    pub source_label: String,
    pub reflection: ShaderReflectionDesc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CompareOp {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    #[default]
    GreaterOrEqual,
    Always,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StencilOp {
    #[default]
    Keep,
    Zero,
    Replace,
    IncrementClamp,
    DecrementClamp,
    Invert,
    IncrementWrap,
    DecrementWrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilFaceState {
    pub fail_op: StencilOp,
    pub pass_op: StencilOp,
    pub depth_fail_op: StencilOp,
    pub compare_op: CompareOp,
    pub compare_mask: u8,
    pub write_mask: u8,
    pub reference: u8,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self {
            fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            compare_op: CompareOp::Always,
            compare_mask: 0xff,
            write_mask: 0xff,
            reference: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilState {
    pub enabled: bool,
    pub front: StencilFaceState,
    pub back: StencilFaceState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DepthState {
    pub test_enabled: bool,
    pub write_enabled: bool,
    pub compare_op: CompareOp,
}

impl Default for DepthState {
    fn default() -> Self {
        Self::REVERSE_Z_READ_WRITE
    }
}

impl DepthState {
    pub const DISABLED: Self = Self {
        test_enabled: false,
        write_enabled: false,
        compare_op: CompareOp::Always,
    };

    pub const REVERSE_Z_READ_WRITE: Self = Self {
        test_enabled: true,
        write_enabled: true,
        compare_op: CompareOp::GreaterOrEqual,
    };

    pub const REVERSE_Z_READ_ONLY: Self = Self {
        test_enabled: true,
        write_enabled: false,
        compare_op: CompareOp::GreaterOrEqual,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendFactor {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BlendOp {
    #[default]
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColorWriteMask(pub u8);

impl Default for ColorWriteMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl ColorWriteMask {
    pub const NONE: Self = Self(0);
    pub const R: Self = Self(1 << 0);
    pub const G: Self = Self(1 << 1);
    pub const B: Self = Self(1 << 2);
    pub const A: Self = Self(1 << 3);
    pub const RGB: Self = Self(0b0111);
    pub const ALL: Self = Self(0b1111);

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl BitOr for ColorWriteMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for ColorWriteMask {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlendState {
    pub enabled: bool,
    pub src_color: BlendFactor,
    pub dst_color: BlendFactor,
    pub color_op: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub alpha_op: BlendOp,
    pub write_mask: ColorWriteMask,
}

impl Default for BlendState {
    fn default() -> Self {
        Self::OPAQUE
    }
}

impl BlendState {
    pub const OPAQUE: Self = Self {
        enabled: false,
        src_color: BlendFactor::One,
        dst_color: BlendFactor::Zero,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOp::Add,
        write_mask: ColorWriteMask::ALL,
    };

    pub const ALPHA_BLEND: Self = Self {
        enabled: true,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::OneMinusSrcAlpha,
        alpha_op: BlendOp::Add,
        write_mask: ColorWriteMask::ALL,
    };

    pub const ADDITIVE: Self = Self {
        enabled: true,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::One,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::One,
        alpha_op: BlendOp::Add,
        write_mask: ColorWriteMask::ALL,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PrimitiveTopology {
    #[default]
    TriangleList,
    TriangleStrip,
    LineList,
    LineStrip,
    PointList,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PolygonMode {
    #[default]
    Fill,
    Line,
    Point,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VertexAttributeFormat {
    Float2,
    Float3,
    Float4,
    Unorm8x4,
    Uint1,
    Uint4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexAttributeDesc {
    pub location: u32,
    pub binding: u32,
    pub offset: u32,
    pub format: VertexAttributeFormat,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexBindingDesc {
    pub binding: u32,
    pub stride: u32,
    pub per_instance: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexInputLayout {
    pub bindings: Vec<VertexBindingDesc>,
    pub attributes: Vec<VertexAttributeDesc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GraphicsPipelineDesc {
    pub vertex_shader: ShaderModuleDesc,
    pub fragment_shader: Option<ShaderModuleDesc>,
    pub vertex_layout: VertexInputLayout,
    pub topology: PrimitiveTopology,
    pub polygon_mode: PolygonMode,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub depth_state: DepthState,
    pub stencil_state: StencilState,
    pub blend_states: Vec<BlendState>,
    pub color_formats: Vec<CanvasFormat>,
    pub depth_stencil_format: Option<CanvasFormat>,
    pub msaa_samples: u8,
    pub push_constant_size: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ComputePipelineDesc {
    pub compute_shader: ShaderModuleDesc,
    pub workgroup_size: [u32; 3],
    pub push_constant_size: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderPipelineDesc {
    Graphics(Box<GraphicsPipelineDesc>),
    Compute(ComputePipelineDesc),
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ShaderPipelineCacheKey(pub u64);

impl ShaderPipelineCacheKey {
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

struct DeterministicHasher(u64);

impl DeterministicHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    const fn finish(&self) -> u64 {
        self.0
    }
}

impl core::hash::Hasher for DeterministicHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn finish(&self) -> u64 {
        Self::finish(self)
    }
}

impl ShaderPipelineDesc {
    #[must_use]
    pub fn graphics(desc: GraphicsPipelineDesc) -> Self {
        Self::Graphics(Box::new(desc))
    }

    #[must_use]
    pub fn compute(desc: ComputePipelineDesc) -> Self {
        Self::Compute(desc)
    }

    pub fn validate(&self) -> RenderResult<()> {
        match self {
            Self::Graphics(desc) => {
                if desc.vertex_shader.stage != ShaderStage::Vertex {
                    return Err(RenderError::InvalidInput(
                        "graphics pipeline vertex_shader must have Vertex stage".to_owned(),
                    ));
                }
                if let Some(frag) = &desc.fragment_shader
                    && frag.stage != ShaderStage::Fragment
                {
                    return Err(RenderError::InvalidInput(
                        "graphics pipeline fragment_shader must have Fragment stage".to_owned(),
                    ));
                }
                if desc.blend_states.len() != desc.color_formats.len() {
                    return Err(RenderError::InvalidInput(format!(
                        "graphics pipeline blend_states length ({}) must match color_formats length ({})",
                        desc.blend_states.len(),
                        desc.color_formats.len()
                    )));
                }
                if !matches!(desc.msaa_samples, 1 | 2 | 4 | 8) {
                    return Err(RenderError::InvalidInput(format!(
                        "graphics pipeline has invalid msaa_samples {}",
                        desc.msaa_samples
                    )));
                }
                for format in &desc.color_formats {
                    if format.is_depth_stencil() {
                        return Err(RenderError::InvalidInput(
                            "graphics pipeline color_formats must not contain depth/stencil format"
                                .to_owned(),
                        ));
                    }
                }
                if let Some(ds_format) = desc.depth_stencil_format
                    && !ds_format.is_depth_stencil()
                {
                    return Err(RenderError::InvalidInput(
                        "graphics pipeline depth_stencil_format must be a depth/stencil format"
                            .to_owned(),
                    ));
                }
                Ok(())
            }
            Self::Compute(desc) => {
                if desc.compute_shader.stage != ShaderStage::Compute {
                    return Err(RenderError::InvalidInput(
                        "compute pipeline compute_shader must have Compute stage".to_owned(),
                    ));
                }
                if desc.workgroup_size.contains(&0) {
                    return Err(RenderError::InvalidInput(
                        "compute pipeline workgroup_size dimensions must all be >= 1".to_owned(),
                    ));
                }
                Ok(())
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn push_constant_size(&self) -> u32 {
        match self {
            Self::Graphics(desc) => desc.push_constant_size,
            Self::Compute(desc) => desc.push_constant_size,
        }
    }

    #[must_use]
    pub fn cache_key(&self) -> ShaderPipelineCacheKey {
        let mut hasher = DeterministicHasher::new();
        self.hash(&mut hasher);
        ShaderPipelineCacheKey(hasher.finish())
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{CullMode, FrontFace};

    use super::{
        BlendState, ColorWriteMask, CompareOp, ComputePipelineDesc, DepthState,
        GraphicsPipelineDesc, PolygonMode, PrimitiveTopology, ShaderBindingDesc, ShaderBindingKind,
        ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc,
        ShaderStage, StencilFaceState, StencilOp, StencilState, VertexInputLayout,
    };
    use crate::contract::pass_desc::CanvasFormat;

    fn sample_graphics_pipeline(stencil_ref: u8) -> ShaderPipelineDesc {
        ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "vs_main".to_owned(),
                spirv_words: vec![0x0723_0203, 0x0001_0500, 0x0000_0000],
                source_label: "stylized_outline.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: 16,
                    workgroup_size: [0, 0, 0],
                    bindings: vec![ShaderBindingDesc {
                        set: 0,
                        binding: 0,
                        kind: ShaderBindingKind::StorageBuffer,
                        count: 0,
                        stage_mask: 0b011,
                    }],
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "fs_main".to_owned(),
                spirv_words: vec![0x0723_0203, 0x0001_0500, 0x0000_0001],
                source_label: "stylized_outline.frag".to_owned(),
                reflection: ShaderReflectionDesc::default(),
            }),
            vertex_layout: VertexInputLayout::default(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: CullMode::Front,
            front_face: FrontFace::CounterClockwise,
            depth_state: DepthState::REVERSE_Z_READ_WRITE,
            stencil_state: StencilState {
                enabled: true,
                front: StencilFaceState {
                    fail_op: StencilOp::Keep,
                    pass_op: StencilOp::Replace,
                    depth_fail_op: StencilOp::Keep,
                    compare_op: CompareOp::NotEqual,
                    compare_mask: 0xff,
                    write_mask: 0xff,
                    reference: stencil_ref,
                },
                back: StencilFaceState::default(),
            },
            blend_states: vec![BlendState::ALPHA_BLEND],
            color_formats: vec![CanvasFormat::Rgba16Float],
            depth_stencil_format: Some(CanvasFormat::D32FloatS8Uint),
            msaa_samples: 1,
            push_constant_size: 16,
        })
    }

    #[test]
    fn pipeline_cache_key_is_deterministic_and_sensitive_to_state_changes() {
        let a = sample_graphics_pipeline(1);
        let b = sample_graphics_pipeline(1);
        let c = sample_graphics_pipeline(2);

        assert_eq!(a, b);
        assert_eq!(a.cache_key(), b.cache_key());
        assert_ne!(a.cache_key(), c.cache_key());

        let compute = ShaderPipelineDesc::Compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "cs_main".to_owned(),
                spirv_words: vec![0x0723_0203, 0x0001_0500, 0x0000_0002],
                source_label: "particles.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: 32,
                    workgroup_size: [64, 1, 1],
                    bindings: Vec::new(),
                },
            },
            workgroup_size: [64, 1, 1],
            push_constant_size: 32,
        });
        assert_ne!(a.cache_key(), compute.cache_key());
        assert_eq!(compute.cache_key(), compute.cache_key());

        let json = serde_json::to_string(&a).expect("serialize pipeline desc");
        let decoded: ShaderPipelineDesc =
            serde_json::from_str(&json).expect("deserialize pipeline desc");
        assert_eq!(decoded, a);
        assert_eq!(decoded.cache_key(), a.cache_key());
    }

    #[test]
    fn handle_and_color_write_mask_helpers_behave_as_documented() {
        assert_eq!(
            ShaderPipelineHandle::default(),
            ShaderPipelineHandle::INVALID
        );
        assert!(!ShaderPipelineHandle::INVALID.is_valid());
        assert!(ShaderPipelineHandle::new(0).is_valid());
        assert_eq!(
            ShaderPipelineHandle::new(5).to_string(),
            "ShaderPipelineHandle(5)"
        );
        assert_eq!(
            ShaderPipelineHandle::INVALID.to_string(),
            "ShaderPipelineHandle(INVALID)"
        );

        let rgb = ColorWriteMask::R | ColorWriteMask::G | ColorWriteMask::B;
        assert_eq!(rgb, ColorWriteMask::RGB);
        assert!(ColorWriteMask::ALL.contains(rgb));
        assert_eq!(rgb & ColorWriteMask::A, ColorWriteMask::NONE);
        assert_eq!(ColorWriteMask::ALL.bits(), 0b1111);
    }

    #[test]
    fn pipeline_validation_rejects_mismatched_blend_states_formats_and_stages() {
        let valid = sample_graphics_pipeline(1);
        assert!(valid.validate().is_ok());
        assert_eq!(valid.push_constant_size(), 16);

        let mut bad_blend = sample_graphics_pipeline(1);
        if let ShaderPipelineDesc::Graphics(ref mut g) = bad_blend {
            g.blend_states.clear();
        }
        assert!(bad_blend.validate().is_err());

        let mut bad_color_fmt = sample_graphics_pipeline(1);
        if let ShaderPipelineDesc::Graphics(ref mut g) = bad_color_fmt {
            g.color_formats = vec![CanvasFormat::D32Float];
        }
        assert!(bad_color_fmt.validate().is_err());

        let mut bad_ds_fmt = sample_graphics_pipeline(1);
        if let ShaderPipelineDesc::Graphics(ref mut g) = bad_ds_fmt {
            g.depth_stencil_format = Some(CanvasFormat::Rgba8Unorm);
        }
        assert!(bad_ds_fmt.validate().is_err());

        let bad_compute = ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "cs_main".to_owned(),
                spirv_words: vec![0x0723_0203],
                source_label: "bad.comp".to_owned(),
                reflection: ShaderReflectionDesc::default(),
            },
            workgroup_size: [8, 0, 1],
            push_constant_size: 0,
        });
        assert!(bad_compute.validate().is_err());
    }
}
