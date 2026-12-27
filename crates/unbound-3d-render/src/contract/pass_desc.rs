use core::fmt;
use core::ops::{BitAnd, BitOr, BitOrAssign};

use serde::{Deserialize, Serialize};
use unbound_3d_core::{AlphaMode, MaterialHandle, RenderLayerMask};

use crate::batching::RenderPassBucket;
use crate::contract::bindless::BindlessBufferHandle;
use crate::contract::shader_pipeline::ShaderPipelineHandle;
use crate::error::{RenderError, RenderResult};
use crate::instancing::MeshId;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanvasId(pub u32);

impl Default for CanvasId {
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl CanvasId {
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

impl fmt::Display for CanvasId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_valid() {
            write!(f, "CanvasId({})", self.0)
        } else {
            f.write_str("CanvasId(INVALID)")
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanvasFormat {
    Rgba8Unorm,
    Rgba8Srgb,
    Bgra8Unorm,
    Bgra8Srgb,
    Rgba16Float,
    Rgba32Float,
    R16Float,
    R32Float,
    Rg16Float,
    Rg32Float,
    R8Unorm,
    R32Uint,
    D32Float,
    D24UnormS8Uint,
    D32FloatS8Uint,
}

impl CanvasFormat {
    #[inline]
    #[must_use]
    pub const fn has_depth(self) -> bool {
        matches!(
            self,
            Self::D32Float | Self::D24UnormS8Uint | Self::D32FloatS8Uint
        )
    }

    #[inline]
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(self, Self::D24UnormS8Uint | Self::D32FloatS8Uint)
    }

    #[inline]
    #[must_use]
    pub const fn is_depth_stencil(self) -> bool {
        self.has_depth() || self.has_stencil()
    }

    #[inline]
    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8Srgb | Self::Bgra8Srgb)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CanvasDimension {
    #[default]
    D2,
    D2Array {
        layers: u32,
    },
    D3 {
        depth: u32,
    },
    Cube,
    CubeArray {
        layers: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanvasExtent {
    Absolute {
        width: u32,
        height: u32,
    },
    ViewportRelative {
        scale_x_milli: u32,
        scale_y_milli: u32,
    },
}

impl Default for CanvasExtent {
    fn default() -> Self {
        Self::FULL_VIEWPORT
    }
}

impl CanvasExtent {
    pub const FULL_VIEWPORT: Self = Self::ViewportRelative {
        scale_x_milli: 1000,
        scale_y_milli: 1000,
    };

    pub const HALF_VIEWPORT: Self = Self::ViewportRelative {
        scale_x_milli: 500,
        scale_y_milli: 500,
    };

    #[must_use]
    pub const fn resolve(self, viewport_width: u32, viewport_height: u32) -> (u32, u32) {
        match self {
            Self::Absolute { width, height } => {
                let w = if width == 0 { 1 } else { width };
                let h = if height == 0 { 1 } else { height };
                (w, h)
            }
            Self::ViewportRelative {
                scale_x_milli,
                scale_y_milli,
            } => {
                let vw = if viewport_width == 0 {
                    1
                } else {
                    viewport_width as u64
                };
                let vh = if viewport_height == 0 {
                    1
                } else {
                    viewport_height as u64
                };
                let sx = if scale_x_milli == 0 {
                    1
                } else {
                    scale_x_milli as u64
                };
                let sy = if scale_y_milli == 0 {
                    1
                } else {
                    scale_y_milli as u64
                };
                let w = (vw.saturating_mul(sx) + 500) / 1000;
                let h = (vh.saturating_mul(sy) + 500) / 1000;
                let clamped_w = if w == 0 {
                    1
                } else if w > u32::MAX as u64 {
                    u32::MAX
                } else {
                    w as u32
                };
                let clamped_h = if h == 0 {
                    1
                } else if h > u32::MAX as u64 {
                    u32::MAX
                } else {
                    h as u32
                };
                (clamped_w, clamped_h)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CanvasLifetime {
    #[default]
    Transient,
    History,
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanvasUsage(pub u32);

impl CanvasUsage {
    pub const EMPTY: Self = Self(0);
    pub const COLOR_ATTACHMENT: Self = Self(1 << 0);
    pub const DEPTH_STENCIL_ATTACHMENT: Self = Self(1 << 1);
    pub const SAMPLED: Self = Self(1 << 2);
    pub const STORAGE: Self = Self(1 << 3);
    pub const TRANSFER_SRC: Self = Self(1 << 4);
    pub const TRANSFER_DST: Self = Self(1 << 5);

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for CanvasUsage {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for CanvasUsage {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HistoryResetReason(pub u32);

impl HistoryResetReason {
    pub const NONE: Self = Self(0);
    pub const FIRST_FRAME: Self = Self(1 << 0);
    pub const RESIZE: Self = Self(1 << 1);
    pub const CAMERA_CUT: Self = Self(1 << 2);
    pub const ENV_CHANGE: Self = Self(1 << 3);
    pub const MANUAL_RESET: Self = Self(1 << 4);

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for HistoryResetReason {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for HistoryResetReason {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for HistoryResetReason {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

const fn default_canvas_mip_levels() -> u32 {
    1
}

#[inline]
#[must_use]
pub const fn full_mip_chain_levels(width: u32, height: u32) -> u32 {
    let max_dim = if width > height { width } else { height };
    let clamped = if max_dim == 0 { 1 } else { max_dim };
    32 - clamped.leading_zeros()
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanvasDesc {
    pub name: String,
    pub format: CanvasFormat,
    pub dimension: CanvasDimension,
    pub extent: CanvasExtent,
    #[serde(default = "default_canvas_mip_levels")]
    pub mip_levels: u32,
    pub msaa_samples: u8,
    pub lifetime: CanvasLifetime,
    pub usage: CanvasUsage,
}

impl CanvasDesc {
    #[inline]
    #[must_use]
    pub const fn resolve_mip_levels(&self, width: u32, height: u32) -> u32 {
        let full = full_mip_chain_levels(width, height);
        if self.mip_levels == 0 || self.mip_levels > full {
            full
        } else {
            self.mip_levels
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.name.is_empty() {
            return Err(RenderError::InvalidInput(
                "canvas name must not be empty".to_owned(),
            ));
        }
        if !matches!(self.msaa_samples, 1 | 2 | 4 | 8) {
            return Err(RenderError::InvalidInput(format!(
                "canvas '{}' has invalid msaa_samples {}",
                self.name, self.msaa_samples
            )));
        }
        if self.msaa_samples > 1 && self.mip_levels != 1 {
            return Err(RenderError::InvalidInput(format!(
                "multisampled canvas '{}' (msaa_samples={}) must use mip_levels=1, got {}",
                self.name, self.msaa_samples, self.mip_levels
            )));
        }
        if self.usage.is_empty() {
            return Err(RenderError::InvalidInput(format!(
                "canvas '{}' must declare at least one usage flag",
                self.name
            )));
        }
        match self.dimension {
            CanvasDimension::D2Array { layers: 0 } => {
                return Err(RenderError::InvalidInput(format!(
                    "canvas '{}' D2Array layers must be >= 1",
                    self.name
                )));
            }
            CanvasDimension::D3 { depth: 0 } => {
                return Err(RenderError::InvalidInput(format!(
                    "canvas '{}' D3 depth must be >= 1",
                    self.name
                )));
            }
            CanvasDimension::CubeArray { layers: 0 } => {
                return Err(RenderError::InvalidInput(format!(
                    "canvas '{}' CubeArray layers must be >= 1",
                    self.name
                )));
            }
            CanvasDimension::D2
            | CanvasDimension::D2Array { .. }
            | CanvasDimension::D3 { .. }
            | CanvasDimension::Cube
            | CanvasDimension::CubeArray { .. } => {}
        }
        if self.format.is_depth_stencil() && self.usage.contains(CanvasUsage::COLOR_ATTACHMENT) {
            return Err(RenderError::InvalidInput(format!(
                "depth/stencil canvas '{}' cannot declare COLOR_ATTACHMENT usage",
                self.name
            )));
        }
        if !self.format.is_depth_stencil()
            && self.usage.contains(CanvasUsage::DEPTH_STENCIL_ATTACHMENT)
        {
            return Err(RenderError::InvalidInput(format!(
                "color canvas '{}' cannot declare DEPTH_STENCIL_ATTACHMENT usage",
                self.name
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassKind {
    Graphics,
    Compute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PassQueueHint {
    #[default]
    Auto,
    Graphics,
    AsyncCompute,
}

impl PassQueueHint {
    #[inline]
    #[must_use]
    pub const fn resolve_for_kind(self, kind: PassKind) -> Self {
        match kind {
            PassKind::Graphics => Self::Graphics,
            PassKind::Compute => self,
        }
    }

    #[inline]
    #[must_use]
    pub const fn prefers_async_compute(self, kind: PassKind) -> bool {
        matches!((kind, self), (PassKind::Compute, Self::AsyncCompute))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct PassQueueHintOverride {
    pub pass_name: String,
    #[serde(default)]
    pub queue_hint: PassQueueHint,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LoadOp<T> {
    Load,
    Clear(T),
    DontCare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StoreOp {
    #[default]
    Store,
    DontCare,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassResourceAccess {
    SampledRead,
    ColorAttachmentWrite,
    DepthStencilRead,
    DepthStencilWrite,
    StorageRead,
    StorageWrite,
    StorageReadWrite,
    HistoryPreviousRead,
    TransferSrc,
    TransferDst,
}

impl PassResourceAccess {
    #[inline]
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(
            self,
            Self::ColorAttachmentWrite
                | Self::DepthStencilWrite
                | Self::StorageWrite
                | Self::StorageReadWrite
                | Self::TransferDst
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PassResourceBinding {
    pub canvas: CanvasId,
    pub access: PassResourceAccess,
}

impl PassResourceBinding {
    #[inline]
    #[must_use]
    pub const fn new(canvas: CanvasId, access: PassResourceAccess) -> Self {
        Self { canvas, access }
    }
}

#[inline]
#[must_use]
pub const fn mip_level_extent(base_width: u32, base_height: u32, mip_level: u32) -> (u32, u32) {
    let shift = if mip_level >= 31 { 31 } else { mip_level };
    let sw = base_width >> shift;
    let sh = base_height >> shift;
    let w = if sw > 1 { sw } else { 1 };
    let h = if sh > 1 { sh } else { 1 };
    (w, h)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassBufferAccess {
    ShaderRead,
    ShaderWrite,
    ShaderReadWrite,
    IndirectCommandRead,
    VertexOrIndexRead,
    TransferSrc,
    TransferDst,
}

impl PassBufferAccess {
    #[inline]
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(
            self,
            Self::ShaderWrite | Self::ShaderReadWrite | Self::TransferDst
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PassBufferBinding {
    pub buffer: BindlessBufferHandle,
    pub access: PassBufferAccess,
    #[serde(default)]
    pub offset_bytes: u64,
    #[serde(default)]
    pub size_bytes: u64,
}

impl PassBufferBinding {
    #[inline]
    #[must_use]
    pub const fn whole(buffer: BindlessBufferHandle, access: PassBufferAccess) -> Self {
        Self {
            buffer,
            access,
            offset_bytes: 0,
            size_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorAttachmentDesc {
    pub canvas: CanvasId,
    pub load_op: LoadOp<[f32; 4]>,
    pub store_op: StoreOp,
    pub resolve_target: Option<CanvasId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DepthStencilAttachmentDesc {
    pub canvas: CanvasId,
    pub depth_load_op: LoadOp<f32>,
    pub depth_store_op: StoreOp,
    pub stencil_load_op: LoadOp<u8>,
    pub stencil_store_op: StoreOp,
    pub read_only: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassCommand {
    Draw(DrawCommand),
    DispatchCompute(DispatchComputeCommand),
    DispatchComputeIndirect(DispatchComputeIndirectCommand),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DrawCommand {
    pub pipeline: ShaderPipelineHandle,
    pub push_constants: Vec<u8>,
    pub primitive: DrawPrimitive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DrawSortMode {
    #[default]
    BatchCoherent,
    FrontToBack,
    BackToFront,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AlphaModeFilter {
    Opaque,
    Mask,
    Blend,
    OpaqueOrMask,
}

impl AlphaModeFilter {
    #[inline]
    #[must_use]
    pub const fn from_alpha_mode(mode: AlphaMode) -> Self {
        match mode {
            AlphaMode::Opaque => Self::Opaque,
            AlphaMode::Mask { .. } => Self::Mask,
            AlphaMode::Blend => Self::Blend,
        }
    }

    #[inline]
    #[must_use]
    pub const fn from_pass_bucket(bucket: RenderPassBucket) -> Self {
        match bucket {
            RenderPassBucket::Opaque => Self::Opaque,
            RenderPassBucket::AlphaTest => Self::Mask,
            RenderPassBucket::Transparent => Self::Blend,
        }
    }

    #[inline]
    #[must_use]
    pub const fn matches_alpha_mode(self, mode: AlphaMode) -> bool {
        self.matches_category(Self::from_alpha_mode(mode))
    }

    #[inline]
    #[must_use]
    pub const fn matches_pass_bucket(self, bucket: RenderPassBucket) -> bool {
        self.matches_category(Self::from_pass_bucket(bucket))
    }

    #[inline]
    #[must_use]
    pub const fn matches_category(self, instance_category: Self) -> bool {
        match self {
            Self::Opaque => matches!(instance_category, Self::Opaque),
            Self::Mask => matches!(instance_category, Self::Mask),
            Self::Blend => matches!(instance_category, Self::Blend),
            Self::OpaqueOrMask => {
                matches!(
                    instance_category,
                    Self::Opaque | Self::Mask | Self::OpaqueOrMask
                )
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrawPrimitive {
    FilteredInstances {
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
    },
    FilteredSortedInstances {
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        #[serde(default)]
        pass_bucket: Option<RenderPassBucket>,
        #[serde(default)]
        sort_mode: DrawSortMode,
        #[serde(default)]
        cast_shadow_only: bool,
        #[serde(default)]
        alpha_filter: Option<AlphaModeFilter>,
    },
    FullscreenTriangle,
    VertexPulling {
        vertex_count: u32,
        instance_count: u32,
        buffer: BindlessBufferHandle,
    },
    Instanced {
        mesh_id: MeshId,
        instance_buffer: BindlessBufferHandle,
        instance_count: u32,
        first_instance: u32,
    },
    Indirect {
        mesh_id: MeshId,
        indirect_buffer: BindlessBufferHandle,
        offset_bytes: u64,
        draw_count: u32,
        stride_bytes: u32,
    },
    IndirectCount {
        mesh_id: MeshId,
        indirect_buffer: BindlessBufferHandle,
        indirect_offset_bytes: u64,
        count_buffer: BindlessBufferHandle,
        count_offset_bytes: u64,
        max_draw_count: u32,
        stride_bytes: u32,
    },
}

impl DrawPrimitive {
    #[inline]
    #[must_use]
    pub const fn filtered_sorted_instances(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        pass_bucket: Option<RenderPassBucket>,
        sort_mode: DrawSortMode,
    ) -> Self {
        Self::FilteredSortedInstances {
            layer_mask,
            material_override,
            pass_bucket,
            sort_mode,
            cast_shadow_only: false,
            alpha_filter: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn filtered_instances_with_filters(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        cast_shadow_only: bool,
        alpha_filter: Option<AlphaModeFilter>,
    ) -> Self {
        Self::FilteredSortedInstances {
            layer_mask,
            material_override,
            pass_bucket: None,
            sort_mode: DrawSortMode::BatchCoherent,
            cast_shadow_only,
            alpha_filter,
        }
    }

    #[inline]
    #[must_use]
    pub const fn filtered_sorted_instances_with_filters(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        pass_bucket: Option<RenderPassBucket>,
        sort_mode: DrawSortMode,
        cast_shadow_only: bool,
        alpha_filter: Option<AlphaModeFilter>,
    ) -> Self {
        Self::FilteredSortedInstances {
            layer_mask,
            material_override,
            pass_bucket,
            sort_mode,
            cast_shadow_only,
            alpha_filter,
        }
    }

    #[inline]
    #[must_use]
    pub const fn shadow_caster_instances(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        alpha_filter: Option<AlphaModeFilter>,
    ) -> Self {
        Self::filtered_instances_with_filters(layer_mask, material_override, true, alpha_filter)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DispatchComputeCommand {
    pub pipeline: ShaderPipelineHandle,
    pub push_constants: Vec<u8>,
    pub group_count: [u32; 3],
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DispatchComputeIndirectCommand {
    pub pipeline: ShaderPipelineHandle,
    pub push_constants: Vec<u8>,
    pub indirect_buffer: BindlessBufferHandle,
    pub offset_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassDesc {
    pub name: String,
    pub kind: PassKind,
    pub accesses: Vec<PassResourceBinding>,
    #[serde(default)]
    pub buffer_accesses: Vec<PassBufferBinding>,
    pub color_attachments: Vec<ColorAttachmentDesc>,
    pub depth_stencil_attachment: Option<DepthStencilAttachmentDesc>,
    pub side_effect: bool,
    pub capture_output: bool,
    pub commands: Vec<PassCommand>,
}

impl PassDesc {
    #[inline]
    #[must_use]
    pub const fn default_queue_hint(&self) -> PassQueueHint {
        PassQueueHint::Auto
    }

    #[inline]
    #[must_use]
    pub const fn resolve_queue_hint(&self, hint: PassQueueHint) -> PassQueueHint {
        hint.resolve_for_kind(self.kind)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
        CanvasUsage, PassResourceAccess,
    };

    #[test]
    fn canvas_extent_resolves_deterministically_and_clamps_to_at_least_one() {
        assert_eq!(CanvasExtent::FULL_VIEWPORT.resolve(1280, 720), (1280, 720));
        assert_eq!(CanvasExtent::HALF_VIEWPORT.resolve(1280, 720), (640, 360));
        assert_eq!(CanvasExtent::HALF_VIEWPORT.resolve(1, 1), (1, 1));
        assert_eq!(
            CanvasExtent::Absolute {
                width: 0,
                height: 512,
            }
            .resolve(1280, 720),
            (1, 512)
        );
    }

    #[test]
    fn canvas_desc_validation_catches_format_usage_and_dimension_mismatches() {
        let valid_depth = CanvasDesc {
            name: "gbuffer_depth_stencil".to_owned(),
            format: CanvasFormat::D32FloatS8Uint,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        };
        assert!(valid_depth.validate().is_ok());
        assert!(valid_depth.format.has_depth());
        assert!(valid_depth.format.has_stencil());
        assert!(!valid_depth.format.is_srgb());

        let mut bad_usage = valid_depth.clone();
        bad_usage.usage = CanvasUsage::COLOR_ATTACHMENT;
        assert!(bad_usage.validate().is_err());

        let mut bad_msaa = valid_depth.clone();
        bad_msaa.msaa_samples = 3;
        assert!(bad_msaa.validate().is_err());

        let mut bad_msaa_mip = valid_depth.clone();
        bad_msaa_mip.msaa_samples = 4;
        bad_msaa_mip.mip_levels = 0;
        assert!(bad_msaa_mip.validate().is_err());

        let mut bad_layers = valid_depth.clone();
        bad_layers.dimension = CanvasDimension::D2Array { layers: 0 };
        assert!(bad_layers.validate().is_err());

        let mut bad_cube_array = valid_depth.clone();
        bad_cube_array.dimension = CanvasDimension::CubeArray { layers: 0 };
        assert!(bad_cube_array.validate().is_err());

        let mut ok_cube_array = valid_depth;
        ok_cube_array.dimension = CanvasDimension::CubeArray { layers: 2 };
        assert!(ok_cube_array.validate().is_ok());

        assert_eq!(super::full_mip_chain_levels(256, 128), 9);
        assert_eq!(super::full_mip_chain_levels(1, 1), 1);
        assert_eq!(super::full_mip_chain_levels(64, 64), 7);
        let legacy_json = r#"{
            "name": "legacy_hdr",
            "format": "Rgba16Float",
            "dimension": "D2",
            "extent": {"Absolute": {"width": 64, "height": 64}},
            "msaa_samples": 1,
            "lifetime": "Transient",
            "usage": 5
        }"#;
        let decoded: CanvasDesc =
            serde_json::from_str(legacy_json).expect("legacy CanvasDesc JSON must deserialize");
        assert_eq!(decoded.mip_levels, 1);
        assert_eq!(decoded.resolve_mip_levels(64, 64), 1);
        let mut auto_mip = decoded;
        auto_mip.mip_levels = 0;
        assert_eq!(auto_mip.resolve_mip_levels(64, 32), 7);

        let reason = super::HistoryResetReason::FIRST_FRAME | super::HistoryResetReason::CAMERA_CUT;
        assert!(!reason.is_empty());
        assert!(reason.contains(super::HistoryResetReason::FIRST_FRAME));
        assert!(reason.contains(super::HistoryResetReason::CAMERA_CUT));
        assert!(!reason.contains(super::HistoryResetReason::RESIZE));
        assert!(super::HistoryResetReason::NONE.is_empty());

        assert!(PassResourceAccess::ColorAttachmentWrite.is_write());
        assert!(PassResourceAccess::StorageReadWrite.is_write());
        assert!(!PassResourceAccess::SampledRead.is_write());
        assert!(!PassResourceAccess::HistoryPreviousRead.is_write());

        assert_eq!(CanvasId::default(), CanvasId::INVALID);
        assert!(!CanvasId::INVALID.is_valid());
        assert!(CanvasId::new(0).is_valid());
        assert_eq!(CanvasId::new(2).to_string(), "CanvasId(2)");
        assert_eq!(CanvasId::INVALID.to_string(), "CanvasId(INVALID)");
    }
}
