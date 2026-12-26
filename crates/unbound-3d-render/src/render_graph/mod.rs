pub mod canvas_pool;
pub mod capture;
pub mod executor;
pub mod inspection;
pub mod offscreen_session;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

use ash::vk;

use crate::contract::pass_desc::{
    CanvasId, CanvasLifetime, CanvasUsage, PassKind, PassResourceAccess,
};
use crate::contract::strategy::StrategyFramePlan;
use crate::diagnostics::{
    CullingDiagnostics, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
    RenderResourceDiagnostics,
};
use crate::error::RenderResult;
use crate::vk_helpers::{ImageBarrierDesc, cmd_transition_images};

pub use canvas_pool::{
    CanvasPool, CanvasResourceSpec, ResolvedCanvas, TransientSlotKey, canvas_format_aspect,
    canvas_format_to_vk, canvas_msaa_to_vk, canvas_usage_to_vk,
};
pub use capture::{
    CapturedCanvas, CapturedCanvasSummary, CapturedFrameReport, CapturedFrameSummary,
    PassCaptureTarget, PendingCaptureReadback, canvas_capture_format_info,
};
pub use executor::{PassExecutionContext, RenderGraphExecutor};
pub use inspection::{
    InspectablePassEntry, PassChannelRemap, PassInspectionTarget, is_canvas_live_inspectable,
    recommend_remap_for_canvas, supported_remaps_for_canvas,
};
pub use offscreen_session::OffscreenGraphSession;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PassId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceState {
    Undefined,
    DepthAttachmentWrite,
    DepthStencilAttachmentWrite,
    DepthStencilRead,
    ColorAttachmentWrite,
    FragmentShaderRead,
    ComputeShaderRead,
    ShaderRead,
    ComputeStorageRead,
    ComputeStorageWrite,
    ComputeStorageReadWrite,
    GraphicsStorageRead,
    GraphicsStorageWrite,
    GraphicsStorageReadWrite,
    StorageRead,
    TransferSrc,
    TransferDst,
    Present,
}

impl ResourceState {
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(
            self,
            Self::DepthAttachmentWrite
                | Self::DepthStencilAttachmentWrite
                | Self::ColorAttachmentWrite
                | Self::ComputeStorageWrite
                | Self::ComputeStorageReadWrite
                | Self::GraphicsStorageWrite
                | Self::GraphicsStorageReadWrite
                | Self::TransferDst
        )
    }

    #[must_use]
    pub const fn to_vk_sync(self) -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        match self {
            Self::Undefined => (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
            ),
            Self::DepthAttachmentWrite => (
                vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
                ),
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            Self::DepthStencilAttachmentWrite => (
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
                ),
                vk::AccessFlags2::from_raw(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw(),
                ),
            ),
            Self::DepthStencilRead => (
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
                ),
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
            Self::ColorAttachmentWrite => (
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            Self::FragmentShaderRead => (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::FRAGMENT_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            ),
            Self::ComputeShaderRead => (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            ),
            Self::ShaderRead => (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
                ),
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            ),
            Self::ComputeStorageRead => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_READ,
            ),
            Self::ComputeStorageWrite => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
            Self::ComputeStorageReadWrite => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::from_raw(
                    vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw(),
                ),
            ),
            Self::GraphicsStorageRead => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
                ),
                vk::AccessFlags2::SHADER_STORAGE_READ,
            ),
            Self::GraphicsStorageWrite => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
                ),
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ),
            Self::GraphicsStorageReadWrite => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw(),
                ),
                vk::AccessFlags2::from_raw(
                    vk::AccessFlags2::SHADER_STORAGE_READ.as_raw()
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw(),
                ),
            ),
            Self::StorageRead => (
                vk::ImageLayout::GENERAL,
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw(),
                ),
                vk::AccessFlags2::SHADER_STORAGE_READ,
            ),
            Self::TransferSrc => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_READ,
            ),
            Self::TransferDst => (
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            Self::Present => (
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            ),
        }
    }

    #[must_use]
    pub const fn is_read_only(self) -> bool {
        !self.is_write() && !matches!(self, Self::Undefined | Self::Present)
    }

    #[must_use]
    pub const fn image_layout(self) -> vk::ImageLayout {
        self.to_vk_sync().0
    }

    #[must_use]
    pub const fn is_compatible_with_aspect(self, aspect: vk::ImageAspectFlags) -> bool {
        match self {
            Self::ColorAttachmentWrite | Self::Present => {
                aspect.contains(vk::ImageAspectFlags::COLOR)
            }
            Self::DepthAttachmentWrite
            | Self::DepthStencilAttachmentWrite
            | Self::DepthStencilRead => {
                aspect.contains(vk::ImageAspectFlags::DEPTH)
                    || aspect.contains(vk::ImageAspectFlags::STENCIL)
            }
            _ => true,
        }
    }

    #[must_use]
    pub const fn covers_readonly(self, needed: Self) -> bool {
        if !self.is_read_only() || !needed.is_read_only() {
            return false;
        }
        let (self_layout, self_stage, self_access) = self.to_vk_sync();
        let (needed_layout, needed_stage, needed_access) = needed.to_vk_sync();
        self_layout.as_raw() == needed_layout.as_raw()
            && (self_stage.as_raw() & needed_stage.as_raw()) == needed_stage.as_raw()
            && (self_access.as_raw() & needed_access.as_raw()) == needed_access.as_raw()
    }

    #[must_use]
    pub const fn merge_readonly(self, other: Self) -> Option<Self> {
        if !self.is_read_only() || !other.is_read_only() {
            return None;
        }
        if self.to_vk_sync().0.as_raw() != other.to_vk_sync().0.as_raw() {
            return None;
        }
        match (self, other) {
            (Self::FragmentShaderRead, Self::FragmentShaderRead) => Some(Self::FragmentShaderRead),
            (Self::ComputeShaderRead, Self::ComputeShaderRead) => Some(Self::ComputeShaderRead),
            (
                Self::FragmentShaderRead | Self::ComputeShaderRead | Self::ShaderRead,
                Self::FragmentShaderRead | Self::ComputeShaderRead | Self::ShaderRead,
            ) => Some(Self::ShaderRead),
            (Self::ComputeStorageRead, Self::ComputeStorageRead) => Some(Self::ComputeStorageRead),
            (Self::GraphicsStorageRead, Self::GraphicsStorageRead) => {
                Some(Self::GraphicsStorageRead)
            }
            (
                Self::ComputeStorageRead | Self::GraphicsStorageRead | Self::StorageRead,
                Self::ComputeStorageRead | Self::GraphicsStorageRead | Self::StorageRead,
            ) => Some(Self::StorageRead),
            (Self::DepthStencilRead, Self::DepthStencilRead) => Some(Self::DepthStencilRead),
            (Self::TransferSrc, Self::TransferSrc) => Some(Self::TransferSrc),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderGraphError {
    EmptyResourceName,
    DuplicateResourceName(String),
    EmptyPassName,
    DuplicatePassName(String),
    CycleDetected {
        passes: Vec<String>,
    },
    InvalidResourceId {
        pass: String,
        resource: ResourceId,
    },
    ConflictingResourceAccess {
        pass: String,
        resource: String,
        first: ResourceState,
        second: ResourceState,
    },
    InvalidStateTransition {
        pass: String,
        resource: String,
        from: ResourceState,
        to: ResourceState,
    },
    MissingImageBinding {
        pass: String,
        resource: String,
    },
    InvalidStrategyPlan(String),
    HistoryReadOnNonHistoryResource {
        pass: String,
        resource: String,
    },
    PassKindAccessMismatch {
        pass: String,
        kind: PassKind,
        resource: String,
        access: PassResourceAccess,
    },
    IncompatibleResourceAspectState {
        pass: String,
        resource: String,
        aspect: vk::ImageAspectFlags,
        state: ResourceState,
    },
    InvalidAccessMode {
        pass: String,
        resource: String,
        state: ResourceState,
        declared_write: bool,
    },
    InvalidExternalInitialState {
        canvas: CanvasId,
        resource: Option<String>,
        state: ResourceState,
        reason: String,
    },
}

impl fmt::Display for RenderGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyResourceName => write!(f, "render graph resource name must not be empty"),
            Self::DuplicateResourceName(name) => {
                write!(f, "duplicate render graph resource name: {name}")
            }
            Self::EmptyPassName => write!(f, "render graph pass name must not be empty"),
            Self::DuplicatePassName(name) => {
                write!(f, "duplicate render graph pass name: {name}")
            }
            Self::CycleDetected { passes } => {
                write!(
                    f,
                    "render graph dependency cycle detected involving passes: {}",
                    passes.join(", ")
                )
            }
            Self::InvalidResourceId { pass, resource } => {
                write!(
                    f,
                    "render graph pass '{pass}' references invalid resource id {}",
                    resource.0
                )
            }
            Self::ConflictingResourceAccess {
                pass,
                resource,
                first,
                second,
            } => {
                write!(
                    f,
                    "render graph pass '{pass}' has conflicting access on '{resource}': {first:?} vs {second:?}"
                )
            }
            Self::InvalidStateTransition {
                pass,
                resource,
                from,
                to,
            } => {
                write!(
                    f,
                    "invalid resource state transition in pass '{pass}' for '{resource}': {from:?} -> {to:?}"
                )
            }
            Self::MissingImageBinding { pass, resource } => {
                write!(
                    f,
                    "missing non-null Vulkan image binding in pass '{pass}' for graph-managed resource '{resource}'"
                )
            }
            Self::InvalidStrategyPlan(msg) => {
                write!(f, "invalid strategy frame plan: {msg}")
            }
            Self::HistoryReadOnNonHistoryResource { pass, resource } => {
                write!(
                    f,
                    "render graph pass '{pass}' requests HistoryPreviousRead on non-history resource '{resource}'"
                )
            }
            Self::PassKindAccessMismatch {
                pass,
                kind,
                resource,
                access,
            } => {
                write!(
                    f,
                    "render graph pass '{pass}' ({kind:?}) cannot use access {access:?} on '{resource}'"
                )
            }
            Self::IncompatibleResourceAspectState {
                pass,
                resource,
                aspect,
                state,
            } => {
                write!(
                    f,
                    "render graph pass '{pass}' uses incompatible state {state:?} on '{resource}' with aspect {aspect:?}"
                )
            }
            Self::InvalidAccessMode {
                pass,
                resource,
                state,
                declared_write,
            } => {
                let mode = if *declared_write { "write" } else { "read" };
                write!(
                    f,
                    "render graph pass '{pass}' declared {mode} access on '{resource}' with mismatched state {state:?}"
                )
            }
            Self::InvalidExternalInitialState {
                canvas,
                resource,
                state,
                reason,
            } => match resource {
                Some(name) => write!(
                    f,
                    "invalid external initial state {state:?} for canvas {canvas} ('{name}'): {reason}"
                ),
                None => write!(
                    f,
                    "invalid external initial state {state:?} for canvas {canvas}: {reason}"
                ),
            },
        }
    }
}

impl std::error::Error for RenderGraphError {}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassExecutionStats {
    pub draw_calls: u32,
    pub triangles: u64,
    pub cpu_record_time_us: u64,
}

#[derive(Debug, Clone)]
struct ResourceDecl {
    name: String,
    aspect: vk::ImageAspectFlags,
    initial_state: ResourceState,
    imported: bool,
    external_barriers: bool,
    canvas_spec: Option<CanvasResourceSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResourceAccess {
    resource: ResourceId,
    state: ResourceState,
    is_write: bool,
}

#[derive(Debug, Clone)]
struct PassDecl {
    name: String,
    kind: PassKind,
    accesses: Vec<ResourceAccess>,
    side_effect: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AliasCompatKey {
    Canvas(TransientSlotKey),
    LegacyAspect(vk::ImageAspectFlags),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedBarrier {
    pub resource: ResourceId,
    pub aspect: vk::ImageAspectFlags,
    pub old_state: ResourceState,
    pub new_state: ResourceState,
}

impl PlannedBarrier {
    #[must_use]
    pub const fn to_image_barrier_desc(self, image: vk::Image) -> ImageBarrierDesc {
        self.to_image_barrier_desc_with_subresource(image, 1, 1)
    }

    #[must_use]
    pub const fn to_image_barrier_desc_with_subresource(
        self,
        image: vk::Image,
        mip_levels: u32,
        array_layers: u32,
    ) -> ImageBarrierDesc {
        let (old_layout, base_src_stage, base_src_access) = self.old_state.to_vk_sync();
        let (new_layout, dst_stage, dst_access) = self.new_state.to_vk_sync();
        let src_access = if self.old_state.is_write() {
            base_src_access
        } else {
            vk::AccessFlags2::NONE
        };
        let src_stage = match (self.old_state, self.new_state) {
            (
                ResourceState::Undefined,
                ResourceState::DepthAttachmentWrite | ResourceState::DepthStencilAttachmentWrite,
            ) => vk::PipelineStageFlags2::from_raw(
                vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                    | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw()
                    | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
                    | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
            ),
            (ResourceState::Undefined, ResourceState::ColorAttachmentWrite) => {
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::VERTEX_SHADER.as_raw()
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw()
                        | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
                        | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
                )
            }
            (
                ResourceState::Undefined,
                ResourceState::ComputeStorageWrite
                | ResourceState::ComputeStorageReadWrite
                | ResourceState::GraphicsStorageWrite
                | ResourceState::GraphicsStorageReadWrite
                | ResourceState::TransferDst,
            ) => vk::PipelineStageFlags2::ALL_COMMANDS,
            _ => base_src_stage,
        };
        ImageBarrierDesc {
            image,
            aspect: self.aspect,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            old_layout,
            new_layout,
            mip_levels,
            array_layers,
        }
    }
}

#[derive(Debug, Default)]
pub struct RenderGraphBuilder {
    resources: Vec<ResourceDecl>,
    passes: Vec<PassDecl>,
    canvas_to_resource: BTreeMap<CanvasId, ResourceId>,
    history_prev_to_resource: BTreeMap<CanvasId, ResourceId>,
    pinned_to_end_resources: BTreeSet<ResourceId>,
}

impl RenderGraphBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn import_image(
        &mut self,
        name: impl Into<String>,
        aspect: vk::ImageAspectFlags,
        initial_state: ResourceState,
    ) -> ResourceId {
        let id = ResourceId(self.resources.len() as u32);
        self.resources.push(ResourceDecl {
            name: name.into(),
            aspect,
            initial_state,
            imported: true,
            external_barriers: false,
            canvas_spec: None,
        });
        id
    }

    pub fn import_externally_managed_image(
        &mut self,
        name: impl Into<String>,
        aspect: vk::ImageAspectFlags,
        initial_state: ResourceState,
    ) -> ResourceId {
        let id = ResourceId(self.resources.len() as u32);
        self.resources.push(ResourceDecl {
            name: name.into(),
            aspect,
            initial_state,
            imported: true,
            external_barriers: true,
            canvas_spec: None,
        });
        id
    }

    pub fn create_transient_image(
        &mut self,
        name: impl Into<String>,
        aspect: vk::ImageAspectFlags,
    ) -> ResourceId {
        let id = ResourceId(self.resources.len() as u32);
        self.resources.push(ResourceDecl {
            name: name.into(),
            aspect,
            initial_state: ResourceState::Undefined,
            imported: false,
            external_barriers: false,
            canvas_spec: None,
        });
        id
    }

    pub fn declare_canvas(
        &mut self,
        spec: CanvasResourceSpec,
        initial_state: ResourceState,
    ) -> ResourceId {
        self.declare_canvas_inner(spec, initial_state, false)
    }

    pub fn declare_external_canvas(
        &mut self,
        spec: CanvasResourceSpec,
        initial_state: ResourceState,
    ) -> ResourceId {
        self.declare_canvas_inner(spec, initial_state, true)
    }

    fn declare_canvas_inner(
        &mut self,
        spec: CanvasResourceSpec,
        initial_state: ResourceState,
        is_external: bool,
    ) -> ResourceId {
        let id = ResourceId(self.resources.len() as u32);
        let imported = is_external || spec.is_history || spec.is_history_prev;
        let name = if spec.is_history_prev {
            format!("{}@prev", spec.desc.name)
        } else {
            spec.desc.name.clone()
        };
        let aspect = spec.aspect;
        let canvas_id = spec.canvas_id;
        let is_prev = spec.is_history_prev;
        self.resources.push(ResourceDecl {
            name,
            aspect,
            initial_state,
            imported,
            external_barriers: false,
            canvas_spec: Some(spec),
        });
        if is_prev {
            self.history_prev_to_resource.insert(canvas_id, id);
        } else {
            self.canvas_to_resource.insert(canvas_id, id);
        }
        id
    }

    pub fn add_pass(&mut self, name: impl Into<String>) -> PassBuilder<'_> {
        self.add_pass_with_kind(name, PassKind::Graphics)
    }

    pub fn add_pass_with_kind(
        &mut self,
        name: impl Into<String>,
        kind: PassKind,
    ) -> PassBuilder<'_> {
        PassBuilder {
            graph: self,
            decl: PassDecl {
                name: name.into(),
                kind,
                accesses: Vec::new(),
                side_effect: false,
            },
        }
    }

    pub fn add_compute_pass(&mut self, name: impl Into<String>) -> PassBuilder<'_> {
        self.add_pass_with_kind(name, PassKind::Compute)
    }

    pub fn pin_resource_to_end(&mut self, resource: ResourceId) -> &mut Self {
        self.pinned_to_end_resources.insert(resource);
        self
    }

    pub fn compile(self) -> Result<CompiledRenderGraph, RenderGraphError> {
        let pass_count = self.passes.len();
        let res_count = self.resources.len();

        let mut seen_resource_names = BTreeSet::new();
        for res in &self.resources {
            if res.name.is_empty() {
                return Err(RenderGraphError::EmptyResourceName);
            }
            if !seen_resource_names.insert(res.name.as_str()) {
                return Err(RenderGraphError::DuplicateResourceName(res.name.clone()));
            }
            if !res.initial_state.is_compatible_with_aspect(res.aspect) {
                return Err(RenderGraphError::IncompatibleResourceAspectState {
                    pass: "<initial_state>".to_owned(),
                    resource: res.name.clone(),
                    aspect: res.aspect,
                    state: res.initial_state,
                });
            }
        }

        for &pinned_res in &self.pinned_to_end_resources {
            if (pinned_res.0 as usize) >= res_count {
                return Err(RenderGraphError::InvalidResourceId {
                    pass: "<pin_resource_to_end>".to_owned(),
                    resource: pinned_res,
                });
            }
        }

        let mut seen_names = BTreeSet::new();
        for pass in &self.passes {
            if pass.name.is_empty() {
                return Err(RenderGraphError::EmptyPassName);
            }
            if !seen_names.insert(pass.name.as_str()) {
                return Err(RenderGraphError::DuplicatePassName(pass.name.clone()));
            }
            for (idx, acc) in pass.accesses.iter().enumerate() {
                let res_idx = acc.resource.0 as usize;
                let Some(res_decl) = self.resources.get(res_idx) else {
                    return Err(RenderGraphError::InvalidResourceId {
                        pass: pass.name.clone(),
                        resource: acc.resource,
                    });
                };
                if acc.state == ResourceState::Undefined {
                    return Err(RenderGraphError::InvalidStateTransition {
                        pass: pass.name.clone(),
                        resource: res_decl.name.clone(),
                        from: res_decl.initial_state,
                        to: acc.state,
                    });
                }
                if !acc.state.is_compatible_with_aspect(res_decl.aspect) {
                    return Err(RenderGraphError::IncompatibleResourceAspectState {
                        pass: pass.name.clone(),
                        resource: res_decl.name.clone(),
                        aspect: res_decl.aspect,
                        state: acc.state,
                    });
                }
                if acc.state != ResourceState::Present && acc.is_write != acc.state.is_write() {
                    return Err(RenderGraphError::InvalidAccessMode {
                        pass: pass.name.clone(),
                        resource: res_decl.name.clone(),
                        state: acc.state,
                        declared_write: acc.is_write,
                    });
                }
                for prev in &pass.accesses[..idx] {
                    if prev.resource == acc.resource
                        && (prev.state != acc.state || prev.is_write != acc.is_write)
                    {
                        return Err(RenderGraphError::ConflictingResourceAccess {
                            pass: pass.name.clone(),
                            resource: res_decl.name.clone(),
                            first: prev.state,
                            second: acc.state,
                        });
                    }
                }
            }
        }

        let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); pass_count];
        let mut rev_adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); pass_count];

        for res_idx in 0..res_count {
            let res_id = ResourceId(res_idx as u32);
            let mut writers = Vec::new();
            let mut readers = Vec::new();
            for (pass_idx, pass) in self.passes.iter().enumerate() {
                let mut reads_res = false;
                let mut writes_res = false;
                for acc in &pass.accesses {
                    if acc.resource == res_id {
                        if acc.is_write {
                            writes_res = true;
                        } else {
                            reads_res = true;
                        }
                    }
                }
                if writes_res {
                    writers.push(pass_idx);
                }
                if reads_res {
                    readers.push(pass_idx);
                }
            }

            if writers.len() == 1 {
                let w = writers[0];
                let has_initial_data =
                    self.resources[res_idx].initial_state != ResourceState::Undefined;
                for &r in &readers {
                    if r != w {
                        if has_initial_data && r < w {
                            adj[r].insert(w);
                            rev_adj[w].insert(r);
                        } else {
                            adj[w].insert(r);
                            rev_adj[r].insert(w);
                        }
                    }
                }
            } else if writers.len() > 1 {
                for pair in writers.windows(2) {
                    adj[pair[0]].insert(pair[1]);
                    rev_adj[pair[1]].insert(pair[0]);
                }
                for &r in &readers {
                    if let Some(producer_pos) = writers.iter().rposition(|&w| w < r) {
                        let producer = writers[producer_pos];
                        if producer != r {
                            adj[producer].insert(r);
                            rev_adj[r].insert(producer);
                        }
                        if let Some(&next_writer) = writers.get(producer_pos + 1)
                            && next_writer != r
                        {
                            adj[r].insert(next_writer);
                            rev_adj[next_writer].insert(r);
                        }
                    } else if writers[0] != r {
                        adj[r].insert(writers[0]);
                        rev_adj[writers[0]].insert(r);
                    }
                }
            }
        }

        let mut in_degree = vec![0_usize; pass_count];
        for neighbors in &adj {
            for &v in neighbors {
                in_degree[v] += 1;
            }
        }
        let mut ready = BTreeSet::new();
        for (idx, &deg) in in_degree.iter().enumerate() {
            if deg == 0 {
                ready.insert(idx);
            }
        }

        let mut topo_order = Vec::with_capacity(pass_count);
        while let Some(u) = ready.pop_first() {
            topo_order.push(u);
            for &v in &adj[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    ready.insert(v);
                }
            }
        }

        if topo_order.len() != pass_count {
            let cycle_passes: Vec<String> = find_cycle_node_indices(&adj)
                .into_iter()
                .map(|idx| self.passes[idx].name.clone())
                .collect();
            return Err(RenderGraphError::CycleDetected {
                passes: cycle_passes,
            });
        }

        let mut active = vec![false; pass_count];
        let mut queue = VecDeque::new();
        for (idx, pass) in self.passes.iter().enumerate() {
            let writes_pinned = !self.pinned_to_end_resources.is_empty()
                && pass.accesses.iter().any(|acc| {
                    acc.is_write && self.pinned_to_end_resources.contains(&acc.resource)
                });
            if pass.side_effect || writes_pinned {
                active[idx] = true;
                queue.push_back(idx);
            }
        }
        while let Some(v) = queue.pop_front() {
            for &u in &rev_adj[v] {
                if !active[u] {
                    active[u] = true;
                    queue.push_back(u);
                }
            }
        }

        let mut execution_order = Vec::new();
        let mut exec_pos_of_pass: Vec<Option<u32>> = vec![None; pass_count];
        let mut pass_barriers: Vec<Vec<PlannedBarrier>> = vec![Vec::new(); pass_count];
        let mut current_states: Vec<ResourceState> =
            self.resources.iter().map(|r| r.initial_state).collect();
        let mut res_first_pass: Vec<Option<u32>> = vec![None; res_count];
        let mut res_last_pass: Vec<Option<u32>> = vec![None; res_count];
        let mut res_written: Vec<bool> = vec![false; res_count];

        let active_order: Vec<usize> = topo_order
            .into_iter()
            .filter(|&pass_idx| active[pass_idx])
            .collect();

        for (order_pos, &pass_idx) in active_order.iter().enumerate() {
            let exec_idx = execution_order.len() as u32;
            execution_order.push(PassId(pass_idx as u32));
            exec_pos_of_pass[pass_idx] = Some(exec_idx);

            let pass = &self.passes[pass_idx];
            let mut processed_in_pass = BTreeSet::new();
            for acc in &pass.accesses {
                let res_idx = acc.resource.0 as usize;
                if !processed_in_pass.insert(res_idx) {
                    continue;
                }
                let res_decl = &self.resources[res_idx];
                let prev_state = current_states[res_idx];

                if (!acc.is_write
                    || matches!(
                        acc.state,
                        ResourceState::ComputeStorageReadWrite
                            | ResourceState::GraphicsStorageReadWrite
                    ))
                    && prev_state == ResourceState::Undefined
                {
                    return Err(RenderGraphError::InvalidStateTransition {
                        pass: pass.name.clone(),
                        resource: res_decl.name.clone(),
                        from: prev_state,
                        to: acc.state,
                    });
                }

                if !acc.is_write && acc.state.is_read_only() {
                    let mut merged_state = acc.state;
                    for &future_pass_idx in &active_order[order_pos + 1..] {
                        let future_pass = &self.passes[future_pass_idx];
                        let Some(future_acc) = future_pass
                            .accesses
                            .iter()
                            .find(|candidate| candidate.resource == acc.resource)
                        else {
                            continue;
                        };
                        if future_acc.is_write || !future_acc.state.is_read_only() {
                            break;
                        }
                        match merged_state.merge_readonly(future_acc.state) {
                            Some(combined) => merged_state = combined,
                            None => break,
                        }
                    }

                    if !prev_state.covers_readonly(merged_state) {
                        if !res_decl.external_barriers {
                            pass_barriers[pass_idx].push(PlannedBarrier {
                                resource: acc.resource,
                                aspect: res_decl.aspect,
                                old_state: prev_state,
                                new_state: merged_state,
                            });
                        }
                        current_states[res_idx] = merged_state;
                    }
                } else {
                    if !res_decl.external_barriers
                        && (prev_state != acc.state || (prev_state.is_write() && acc.is_write))
                    {
                        pass_barriers[pass_idx].push(PlannedBarrier {
                            resource: acc.resource,
                            aspect: res_decl.aspect,
                            old_state: prev_state,
                            new_state: acc.state,
                        });
                    }
                    current_states[res_idx] = acc.state;
                    if acc.is_write {
                        res_written[res_idx] = true;
                    }
                }

                if res_first_pass[res_idx].is_none() {
                    res_first_pass[res_idx] = Some(exec_idx);
                }
                res_last_pass[res_idx] = Some(exec_idx);
            }
        }

        let frame_end_sentinel = execution_order.len() as u32;
        for &pinned_res in &self.pinned_to_end_resources {
            let res_idx = pinned_res.0 as usize;
            if res_idx < res_count && res_first_pass[res_idx].is_some() {
                res_last_pass[res_idx] = Some(frame_end_sentinel);
            }
        }

        let mut active_transients: Vec<(u32, usize)> = Vec::new();
        for i in 0..res_count {
            if self.resources[i].imported {
                continue;
            }
            if let Some(first) = res_first_pass[i] {
                active_transients.push((first, i));
            }
        }
        active_transients.sort_unstable();

        let mut alias_slots: Vec<(AliasCompatKey, Vec<(u32, u32)>)> = Vec::new();
        let mut slot_member_counts: Vec<usize> = Vec::new();
        let mut res_alias_slot: Vec<Option<u32>> = vec![None; res_count];

        for (first, res_idx) in active_transients {
            let Some(last) = res_last_pass[res_idx] else {
                continue;
            };
            let compat = match &self.resources[res_idx].canvas_spec {
                Some(spec) => AliasCompatKey::Canvas(spec.alias_compatibility_key()),
                None => AliasCompatKey::LegacyAspect(self.resources[res_idx].aspect),
            };

            let mut assigned = None;
            for (slot_idx, (slot_compat, intervals)) in alias_slots.iter_mut().enumerate() {
                if *slot_compat != compat {
                    continue;
                }
                let disjoint = intervals.iter().all(|&(fa, la)| la < first || last < fa);
                if disjoint {
                    intervals.push((first, last));
                    slot_member_counts[slot_idx] += 1;
                    assigned = Some(slot_idx as u32);
                    break;
                }
            }

            let slot_id = match assigned {
                Some(id) => id,
                None => {
                    let id = alias_slots.len() as u32;
                    alias_slots.push((compat, vec![(first, last)]));
                    slot_member_counts.push(1);
                    id
                }
            };
            res_alias_slot[res_idx] = Some(slot_id);
        }

        let mut res_aliased = vec![false; res_count];
        for i in 0..res_count {
            if let Some(slot_id) = res_alias_slot[i]
                && slot_member_counts[slot_id as usize] >= 2
            {
                res_aliased[i] = true;
            }
        }

        Ok(CompiledRenderGraph {
            resources: self.resources,
            passes: self.passes,
            execution_order,
            exec_pos_of_pass,
            pass_barriers,
            res_first_pass,
            res_last_pass,
            res_aliased,
            res_alias_slot,
            res_final_state: current_states,
            res_written,
            canvas_to_resource: self.canvas_to_resource,
            history_prev_to_resource: self.history_prev_to_resource,
        })
    }
}

pub struct PassBuilder<'a> {
    graph: &'a mut RenderGraphBuilder,
    decl: PassDecl,
}

impl PassBuilder<'_> {
    pub fn read(mut self, resource: ResourceId, state: ResourceState) -> Self {
        self.decl.accesses.push(ResourceAccess {
            resource,
            state,
            is_write: false,
        });
        self
    }

    pub fn write(mut self, resource: ResourceId, state: ResourceState) -> Self {
        self.decl.accesses.push(ResourceAccess {
            resource,
            state,
            is_write: true,
        });
        self
    }

    pub fn read_write(mut self, resource: ResourceId, state: ResourceState) -> Self {
        self.decl.accesses.push(ResourceAccess {
            resource,
            state,
            is_write: true,
        });
        self
    }

    pub fn side_effect(mut self) -> Self {
        self.decl.side_effect = true;
        self
    }

    pub fn build(self) -> PassId {
        let id = PassId(self.graph.passes.len() as u32);
        self.graph.passes.push(self.decl);
        id
    }
}

#[derive(Debug, Clone)]
pub struct CompiledRenderGraph {
    resources: Vec<ResourceDecl>,
    passes: Vec<PassDecl>,
    execution_order: Vec<PassId>,
    exec_pos_of_pass: Vec<Option<u32>>,
    pass_barriers: Vec<Vec<PlannedBarrier>>,
    res_first_pass: Vec<Option<u32>>,
    res_last_pass: Vec<Option<u32>>,
    res_aliased: Vec<bool>,
    res_alias_slot: Vec<Option<u32>>,
    res_final_state: Vec<ResourceState>,
    res_written: Vec<bool>,
    canvas_to_resource: BTreeMap<CanvasId, ResourceId>,
    history_prev_to_resource: BTreeMap<CanvasId, ResourceId>,
}

impl CompiledRenderGraph {
    pub fn from_strategy_plan(
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        history_prev_states: &BTreeMap<String, ResourceState>,
    ) -> Result<Self, RenderGraphError> {
        Self::from_strategy_plan_with_inspection(
            plan,
            viewport_width,
            viewport_height,
            history_prev_states,
            &BTreeMap::new(),
            None,
        )
    }

    pub fn from_strategy_plan_with_inspection(
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        history_prev_states: &BTreeMap<String, ResourceState>,
        external_initial_states: &BTreeMap<CanvasId, ResourceState>,
        inspected_canvas: Option<CanvasId>,
    ) -> Result<Self, RenderGraphError> {
        Self::from_strategy_plan_with_external_canvases(
            plan,
            viewport_width,
            viewport_height,
            history_prev_states,
            external_initial_states,
            &BTreeSet::new(),
            inspected_canvas,
        )
    }

    pub(crate) fn from_strategy_plan_with_external_canvases(
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        history_prev_states: &BTreeMap<String, ResourceState>,
        external_initial_states: &BTreeMap<CanvasId, ResourceState>,
        external_canvases: &BTreeSet<CanvasId>,
        inspected_canvas: Option<CanvasId>,
    ) -> Result<Self, RenderGraphError> {
        plan.validate()
            .map_err(|err| RenderGraphError::InvalidStrategyPlan(err.to_string()))?;

        for (&canvas_id, &state) in external_initial_states {
            let Some(desc) = plan.canvases.get(canvas_id.raw() as usize) else {
                return Err(RenderGraphError::InvalidExternalInitialState {
                    canvas: canvas_id,
                    resource: None,
                    state,
                    reason: format!(
                        "canvas id {} is out of bounds (plan has {} canvases)",
                        canvas_id.raw(),
                        plan.canvases.len()
                    ),
                });
            };
            let aspect = canvas_format_aspect(desc.format);
            if !state.is_compatible_with_aspect(aspect) {
                return Err(RenderGraphError::InvalidExternalInitialState {
                    canvas: canvas_id,
                    resource: Some(desc.name.clone()),
                    state,
                    reason: format!("state {state:?} is incompatible with aspect {aspect:?}"),
                });
            }
        }

        if let Some(canvas_id) = inspected_canvas
            && (canvas_id.raw() as usize) >= plan.canvases.len()
        {
            return Err(RenderGraphError::InvalidStrategyPlan(format!(
                "inspected canvas {} is out of bounds (plan has {} canvases)",
                canvas_id.raw(),
                plan.canvases.len()
            )));
        }

        let mut builder = RenderGraphBuilder::new();
        let mut canvas_res_ids = Vec::with_capacity(plan.canvases.len());

        for (idx, desc) in plan.canvases.iter().enumerate() {
            let canvas_id = CanvasId::new(idx as u32);
            let spec = CanvasResourceSpec::from_desc(
                canvas_id,
                desc.clone(),
                viewport_width,
                viewport_height,
                false,
            );
            let initial_state = external_initial_states
                .get(&canvas_id)
                .copied()
                .unwrap_or(ResourceState::Undefined);
            let is_external = external_initial_states.contains_key(&canvas_id)
                || external_canvases.contains(&canvas_id);
            let res_id = if is_external {
                builder.declare_external_canvas(spec, initial_state)
            } else {
                builder.declare_canvas(spec, initial_state)
            };
            canvas_res_ids.push(res_id);
        }

        let mut history_prev_res_ids: BTreeMap<CanvasId, ResourceId> = BTreeMap::new();
        for pass in &plan.passes {
            for binding in &pass.accesses {
                if binding.access != PassResourceAccess::HistoryPreviousRead {
                    continue;
                }
                let canvas_idx = binding.canvas.raw() as usize;
                let Some(desc) = plan.canvases.get(canvas_idx) else {
                    return Err(RenderGraphError::InvalidStrategyPlan(format!(
                        "pass '{}' references out-of-bounds canvas {}",
                        pass.name, binding.canvas
                    )));
                };
                if desc.lifetime != CanvasLifetime::History {
                    return Err(RenderGraphError::HistoryReadOnNonHistoryResource {
                        pass: pass.name.clone(),
                        resource: desc.name.clone(),
                    });
                }
                history_prev_res_ids
                    .entry(binding.canvas)
                    .or_insert_with(|| {
                        let prev_spec = CanvasResourceSpec::from_desc(
                            binding.canvas,
                            desc.clone(),
                            viewport_width,
                            viewport_height,
                            true,
                        );
                        let initial_state = external_initial_states
                            .get(&binding.canvas)
                            .copied()
                            .or_else(|| history_prev_states.get(&desc.name).copied())
                            .unwrap_or(ResourceState::TransferDst);
                        builder.declare_canvas(prev_spec, initial_state)
                    });
            }
        }

        for pass in &plan.passes {
            let mut pb = builder.add_pass_with_kind(pass.name.clone(), pass.kind);
            let mut recorded_pairs: Vec<(ResourceId, ResourceState)> = Vec::new();
            let mut writes_output = false;

            for binding in &pass.accesses {
                let canvas_idx = binding.canvas.raw() as usize;
                let desc = &plan.canvases[canvas_idx];
                let (res_id, state, is_write) = map_pass_access_to_state(
                    &pass.name,
                    pass.kind,
                    desc,
                    binding.access,
                    canvas_res_ids[canvas_idx],
                    history_prev_res_ids.get(&binding.canvas).copied(),
                )?;
                if binding.canvas == plan.output_canvas && is_write {
                    writes_output = true;
                }
                if !recorded_pairs.contains(&(res_id, state)) {
                    recorded_pairs.push((res_id, state));
                    pb = if is_write {
                        pb.write(res_id, state)
                    } else {
                        pb.read(res_id, state)
                    };
                }
            }

            if pass.kind == PassKind::Graphics {
                for att in &pass.color_attachments {
                    let res_id = canvas_res_ids[att.canvas.raw() as usize];
                    let state = ResourceState::ColorAttachmentWrite;
                    if att.canvas == plan.output_canvas {
                        writes_output = true;
                    }
                    if !recorded_pairs.contains(&(res_id, state)) {
                        recorded_pairs.push((res_id, state));
                        pb = pb.write(res_id, state);
                    }
                    if let Some(resolve_id) = att.resolve_target {
                        let resolve_res = canvas_res_ids[resolve_id.raw() as usize];
                        if resolve_id == plan.output_canvas {
                            writes_output = true;
                        }
                        if !recorded_pairs.contains(&(resolve_res, state)) {
                            recorded_pairs.push((resolve_res, state));
                            pb = pb.write(resolve_res, state);
                        }
                    }
                }
                if let Some(ds) = &pass.depth_stencil_attachment {
                    let canvas_idx = ds.canvas.raw() as usize;
                    let desc = &plan.canvases[canvas_idx];
                    let res_id = canvas_res_ids[canvas_idx];
                    let (state, is_write) = if ds.read_only {
                        (ResourceState::DepthStencilRead, false)
                    } else if desc.format.has_stencil() {
                        (ResourceState::DepthStencilAttachmentWrite, true)
                    } else {
                        (ResourceState::DepthAttachmentWrite, true)
                    };
                    if !recorded_pairs.contains(&(res_id, state)) {
                        recorded_pairs.push((res_id, state));
                        pb = if is_write {
                            pb.write(res_id, state)
                        } else {
                            pb.read(res_id, state)
                        };
                    }
                }
            }

            if pass.side_effect || writes_output {
                pb = pb.side_effect();
            }
            pb.build();
        }

        if let Some(canvas_id) = inspected_canvas
            && let Some(&res_id) = canvas_res_ids.get(canvas_id.raw() as usize)
        {
            builder.pin_resource_to_end(res_id);
        }

        builder.compile()
    }

    pub fn compile_strategy_plan(
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Self, RenderGraphError> {
        Self::from_strategy_plan(plan, viewport_width, viewport_height, &BTreeMap::new())
    }

    pub fn compile_strategy_plan_with_inspection(
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        inspected_canvas: Option<CanvasId>,
    ) -> Result<Self, RenderGraphError> {
        Self::from_strategy_plan_with_inspection(
            plan,
            viewport_width,
            viewport_height,
            &BTreeMap::new(),
            &BTreeMap::new(),
            inspected_canvas,
        )
    }

    #[must_use]
    pub const fn resource_count(&self) -> usize {
        self.resources.len()
    }

    #[must_use]
    pub fn resource_name(&self, resource: ResourceId) -> Option<&str> {
        self.resources
            .get(resource.0 as usize)
            .map(|r| r.name.as_str())
    }

    #[must_use]
    pub fn pass_name(&self, pass: PassId) -> Option<&str> {
        self.passes.get(pass.0 as usize).map(|p| p.name.as_str())
    }

    #[must_use]
    pub fn pass_kind(&self, pass: PassId) -> PassKind {
        self.passes
            .get(pass.0 as usize)
            .map_or(PassKind::Graphics, |p| p.kind)
    }

    #[must_use]
    pub fn canvas_spec(&self, resource: ResourceId) -> Option<&CanvasResourceSpec> {
        self.resources
            .get(resource.0 as usize)
            .and_then(|r| r.canvas_spec.as_ref())
    }

    #[must_use]
    pub fn canvas_resource_id(&self, canvas: CanvasId) -> Option<ResourceId> {
        self.canvas_to_resource.get(&canvas).copied()
    }

    #[must_use]
    pub fn history_prev_resource_id(&self, canvas: CanvasId) -> Option<ResourceId> {
        self.history_prev_to_resource.get(&canvas).copied()
    }

    #[must_use]
    pub fn alias_slot_of(&self, resource: ResourceId) -> Option<u32> {
        self.res_alias_slot
            .get(resource.0 as usize)
            .copied()
            .flatten()
    }

    #[must_use]
    pub fn resource_lifetime(&self, resource: ResourceId) -> Option<(u32, u32)> {
        let idx = resource.0 as usize;
        let first = self.res_first_pass.get(idx).copied().flatten()?;
        let last = self.res_last_pass.get(idx).copied().flatten()?;
        Some((first, last))
    }

    #[must_use]
    pub fn is_resource_aliased(&self, resource: ResourceId) -> bool {
        self.res_aliased
            .get(resource.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    #[must_use]
    pub fn enumerate_inspectable_passes(
        &self,
        plan: &StrategyFramePlan,
    ) -> Vec<InspectablePassEntry> {
        let mut entries = Vec::new();
        for (exec_idx, &pass_id) in self.execution_order.iter().enumerate() {
            let Some(pass_desc) = plan.passes.get(pass_id.0 as usize) else {
                continue;
            };
            let mut written_canvases: Vec<CanvasId> = Vec::new();
            let mut push_unique = |id: CanvasId| {
                if !written_canvases.contains(&id) {
                    written_canvases.push(id);
                }
            };
            for att in &pass_desc.color_attachments {
                push_unique(att.canvas);
                if let Some(resolve_id) = att.resolve_target {
                    push_unique(resolve_id);
                }
            }
            if let Some(ds) = &pass_desc.depth_stencil_attachment
                && !ds.read_only
            {
                push_unique(ds.canvas);
            }
            for binding in &pass_desc.accesses {
                if binding.access.is_write() {
                    push_unique(binding.canvas);
                }
            }

            for canvas_id in written_canvases {
                let Some(desc) = plan.canvases.get(canvas_id.raw() as usize) else {
                    continue;
                };
                let array_layers = match desc.dimension {
                    crate::contract::pass_desc::CanvasDimension::D2Array { layers } => {
                        layers.max(1)
                    }
                    crate::contract::pass_desc::CanvasDimension::Cube => 6,
                    crate::contract::pass_desc::CanvasDimension::CubeArray { layers } => {
                        layers.max(1).saturating_mul(6)
                    }
                    _ => 1,
                };
                entries.push(InspectablePassEntry {
                    pass_name: pass_desc.name.clone(),
                    pass_kind: pass_desc.kind,
                    execution_order: exec_idx as u32,
                    canvas_id,
                    canvas_name: desc.name.clone(),
                    format: desc.format,
                    dimension: desc.dimension,
                    array_layers,
                    lifetime: desc.lifetime,
                    msaa_samples: desc.msaa_samples,
                    inspectable: is_canvas_live_inspectable(
                        desc.format,
                        desc.dimension,
                        desc.msaa_samples,
                    ),
                    default_remap: recommend_remap_for_canvas(
                        desc.format,
                        desc.dimension,
                        &desc.name,
                    ),
                    supported_remaps: supported_remaps_for_canvas(desc.format, desc.dimension),
                });
            }
        }
        entries
    }

    #[must_use]
    pub fn initial_state_of(&self, resource: ResourceId) -> ResourceState {
        self.resources
            .get(resource.0 as usize)
            .map_or(ResourceState::Undefined, |r| r.initial_state)
    }

    #[must_use]
    pub fn final_state_of(&self, resource: ResourceId) -> ResourceState {
        self.res_final_state
            .get(resource.0 as usize)
            .copied()
            .unwrap_or(ResourceState::Undefined)
    }

    #[must_use]
    pub fn final_state_of_canvas(&self, canvas: CanvasId) -> Option<ResourceState> {
        let res_id = self.canvas_resource_id(canvas)?;
        Some(self.final_state_of(res_id))
    }

    #[must_use]
    pub fn external_final_states(&self) -> BTreeMap<CanvasId, ResourceState> {
        let mut states = BTreeMap::new();
        for (&canvas_id, &res_id) in &self.canvas_to_resource {
            if self.is_resource_imported(res_id) {
                states.insert(canvas_id, self.final_state_of(res_id));
            }
        }
        states
    }

    #[must_use]
    pub fn is_resource_imported(&self, resource: ResourceId) -> bool {
        self.resources
            .get(resource.0 as usize)
            .is_some_and(|r| r.imported)
    }

    #[must_use]
    pub fn is_resource_used_in_execution(&self, resource: ResourceId) -> bool {
        self.res_first_pass
            .get(resource.0 as usize)
            .copied()
            .flatten()
            .is_some()
    }

    #[must_use]
    pub fn is_resource_written_in_execution(&self, resource: ResourceId) -> bool {
        self.res_written
            .get(resource.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    #[must_use]
    pub fn execution_order(&self) -> &[PassId] {
        &self.execution_order
    }

    #[must_use]
    pub fn executed_pass_names(&self) -> Vec<&str> {
        self.execution_order
            .iter()
            .map(|id| self.passes[id.0 as usize].name.as_str())
            .collect()
    }

    #[must_use]
    pub fn is_pass_executed(&self, pass: PassId) -> bool {
        self.exec_pos_of_pass
            .get(pass.0 as usize)
            .copied()
            .flatten()
            .is_some()
    }

    #[must_use]
    pub fn is_resource_externally_managed(&self, resource: ResourceId) -> bool {
        self.resources
            .get(resource.0 as usize)
            .is_some_and(|r| r.external_barriers)
    }

    #[must_use]
    pub fn barriers_for_pass(&self, pass: PassId) -> &[PlannedBarrier] {
        self.pass_barriers
            .get(pass.0 as usize)
            .map_or(&[], Vec::as_slice)
    }

    pub fn resolve_barriers_for_pass(
        &self,
        pass: PassId,
        bindings: &[(ResourceId, vk::Image)],
    ) -> Result<Vec<ImageBarrierDesc>, RenderGraphError> {
        let planned = self.barriers_for_pass(pass);
        if planned.is_empty() {
            return Ok(Vec::new());
        }
        let pass_name = self
            .passes
            .get(pass.0 as usize)
            .map_or("<unknown>", |p| p.name.as_str());
        let mut descs = Vec::with_capacity(planned.len());
        for barrier in planned {
            if let Some(&(_, image)) = bindings.iter().find(|(id, _)| *id == barrier.resource)
                && image != vk::Image::null()
            {
                let (mip_levels, array_layers) = self
                    .resources
                    .get(barrier.resource.0 as usize)
                    .and_then(|r| r.canvas_spec.as_ref())
                    .map_or((1, 1), |s| (s.mip_levels, s.array_layers));
                descs.push(barrier.to_image_barrier_desc_with_subresource(
                    image,
                    mip_levels,
                    array_layers,
                ));
            } else {
                let resource_name = self
                    .resources
                    .get(barrier.resource.0 as usize)
                    .map_or("<unknown>", |r| r.name.as_str());
                return Err(RenderGraphError::MissingImageBinding {
                    pass: pass_name.to_owned(),
                    resource: resource_name.to_owned(),
                });
            }
        }
        Ok(descs)
    }

    pub fn emit_barriers_for_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        pass: PassId,
        bindings: &[(ResourceId, vk::Image)],
    ) -> Result<(), RenderGraphError> {
        let descs = self.resolve_barriers_for_pass(pass, bindings)?;
        if !descs.is_empty() {
            cmd_transition_images(device, cmd, &descs);
        }
        Ok(())
    }

    pub fn execute<F>(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        bindings: &[(ResourceId, vk::Image)],
        mut record_pass: F,
    ) -> RenderResult<Vec<(PassId, PassExecutionStats)>>
    where
        F: FnMut(PassId, &str) -> RenderResult<PassExecutionStats>,
    {
        let mut results = Vec::with_capacity(self.execution_order.len());
        for &pass_id in &self.execution_order {
            self.emit_barriers_for_pass(device, cmd, pass_id, bindings)?;
            let name = self.passes[pass_id.0 as usize].name.as_str();
            let stats = record_pass(pass_id, name)?;
            results.push((pass_id, stats));
        }
        Ok(results)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "keep backward-compatible diagnostics snapshot builder signature"
    )]
    #[must_use]
    pub fn build_diagnostics_snapshot(
        &self,
        stats: &[(PassId, PassExecutionStats)],
        vram_bytes: u64,
        shadow_resolution: u32,
        hdr_extent: Option<(u32, u32)>,
        target_extent: Option<(u32, u32)>,
        msaa_samples: u32,
        culling: CullingDiagnostics,
        cpu_record_time_us: u64,
    ) -> RenderDiagnosticsSnapshot {
        let mut pass_entries = Vec::with_capacity(self.passes.len());
        let mut total_draw_calls = 0_u32;
        let mut total_triangles = 0_u64;
        let mut executed_count = 0_u32;
        let mut culled_count = 0_u32;

        for (idx, pass) in self.passes.iter().enumerate() {
            let pass_id = PassId(idx as u32);
            let exec_order = self.exec_pos_of_pass[idx];
            let status = if exec_order.is_some() {
                executed_count = executed_count.saturating_add(1);
                RenderPassStatus::Executed
            } else {
                culled_count = culled_count.saturating_add(1);
                RenderPassStatus::Culled
            };
            let pass_stats = stats
                .iter()
                .find_map(|&(id, s)| (id == pass_id).then_some(s))
                .unwrap_or_default();
            total_draw_calls = total_draw_calls.saturating_add(pass_stats.draw_calls);
            total_triangles = total_triangles.saturating_add(pass_stats.triangles);

            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for acc in &pass.accesses {
                let res_name = self.resources[acc.resource.0 as usize].name.clone();
                if acc.is_write {
                    writes.push(res_name);
                } else {
                    reads.push(res_name);
                }
            }

            pass_entries.push(RenderPassDiagnostics {
                name: pass.name.clone(),
                execution_order: exec_order,
                status,
                reads,
                writes,
                draw_calls: pass_stats.draw_calls,
                triangles: pass_stats.triangles,
                cpu_record_time_us: pass_stats.cpu_record_time_us,
            });
        }

        let mut resource_entries = Vec::with_capacity(self.resources.len());
        for (idx, res) in self.resources.iter().enumerate() {
            let first = self.res_first_pass[idx];
            let last = self.res_last_pass[idx];
            resource_entries.push(RenderResourceDiagnostics {
                name: res.name.clone(),
                imported: res.imported,
                first_pass: first,
                last_pass: last,
                aliased: self.res_aliased[idx],
                culled: first.is_none(),
            });
        }

        RenderDiagnosticsSnapshot {
            passes: pass_entries,
            resources: resource_entries,
            executed_pass_count: executed_count,
            culled_pass_count: culled_count,
            draw_calls: total_draw_calls,
            triangles: total_triangles,
            culling,
            vram_bytes,
            shadow_resolution,
            hdr_extent,
            target_extent,
            msaa_samples,
            cpu_record_time_us,
        }
    }
}

fn map_pass_access_to_state(
    pass_name: &str,
    pass_kind: PassKind,
    desc: &crate::contract::pass_desc::CanvasDesc,
    access: PassResourceAccess,
    current_res_id: ResourceId,
    history_prev_res_id: Option<ResourceId>,
) -> Result<(ResourceId, ResourceState, bool), RenderGraphError> {
    match access {
        PassResourceAccess::SampledRead => {
            let state = match pass_kind {
                PassKind::Graphics => ResourceState::FragmentShaderRead,
                PassKind::Compute => ResourceState::ComputeShaderRead,
            };
            Ok((current_res_id, state, false))
        }
        PassResourceAccess::ColorAttachmentWrite => {
            if pass_kind != PassKind::Graphics {
                return Err(RenderGraphError::PassKindAccessMismatch {
                    pass: pass_name.to_owned(),
                    kind: pass_kind,
                    resource: desc.name.clone(),
                    access,
                });
            }
            Ok((current_res_id, ResourceState::ColorAttachmentWrite, true))
        }
        PassResourceAccess::DepthStencilRead => {
            if pass_kind != PassKind::Graphics {
                return Err(RenderGraphError::PassKindAccessMismatch {
                    pass: pass_name.to_owned(),
                    kind: pass_kind,
                    resource: desc.name.clone(),
                    access,
                });
            }
            Ok((current_res_id, ResourceState::DepthStencilRead, false))
        }
        PassResourceAccess::DepthStencilWrite => {
            if pass_kind != PassKind::Graphics {
                return Err(RenderGraphError::PassKindAccessMismatch {
                    pass: pass_name.to_owned(),
                    kind: pass_kind,
                    resource: desc.name.clone(),
                    access,
                });
            }
            let state = if desc.format.has_stencil() {
                ResourceState::DepthStencilAttachmentWrite
            } else {
                ResourceState::DepthAttachmentWrite
            };
            Ok((current_res_id, state, true))
        }
        PassResourceAccess::StorageRead => {
            let state = match pass_kind {
                PassKind::Graphics => ResourceState::GraphicsStorageRead,
                PassKind::Compute => ResourceState::ComputeStorageRead,
            };
            Ok((current_res_id, state, false))
        }
        PassResourceAccess::StorageWrite => {
            let state = match pass_kind {
                PassKind::Graphics => ResourceState::GraphicsStorageWrite,
                PassKind::Compute => ResourceState::ComputeStorageWrite,
            };
            Ok((current_res_id, state, true))
        }
        PassResourceAccess::StorageReadWrite => {
            let state = match pass_kind {
                PassKind::Graphics => ResourceState::GraphicsStorageReadWrite,
                PassKind::Compute => ResourceState::ComputeStorageReadWrite,
            };
            Ok((current_res_id, state, true))
        }
        PassResourceAccess::HistoryPreviousRead => {
            let Some(prev_id) = history_prev_res_id else {
                return Err(RenderGraphError::HistoryReadOnNonHistoryResource {
                    pass: pass_name.to_owned(),
                    resource: desc.name.clone(),
                });
            };
            let state = match pass_kind {
                PassKind::Graphics => ResourceState::FragmentShaderRead,
                PassKind::Compute => {
                    if desc.usage.contains(CanvasUsage::STORAGE) {
                        ResourceState::ComputeStorageRead
                    } else {
                        ResourceState::ComputeShaderRead
                    }
                }
            };
            Ok((prev_id, state, false))
        }
        PassResourceAccess::TransferSrc => Ok((current_res_id, ResourceState::TransferSrc, false)),
        PassResourceAccess::TransferDst => Ok((current_res_id, ResourceState::TransferDst, true)),
    }
}

fn find_cycle_node_indices(adj: &[BTreeSet<usize>]) -> Vec<usize> {
    struct TarjanState<'a> {
        adj: &'a [BTreeSet<usize>],
        next_index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        stack: Vec<usize>,
        on_stack: Vec<bool>,
        in_cycle: Vec<bool>,
    }

    fn strongconnect(v: usize, state: &mut TarjanState<'_>) {
        let v_idx = state.next_index;
        state.next_index += 1;
        state.indices[v] = Some(v_idx);
        state.lowlink[v] = v_idx;
        state.stack.push(v);
        state.on_stack[v] = true;

        for &w in &state.adj[v] {
            if state.indices[w].is_none() {
                strongconnect(w, state);
                state.lowlink[v] = state.lowlink[v].min(state.lowlink[w]);
            } else if state.on_stack[w]
                && let Some(w_idx) = state.indices[w]
            {
                state.lowlink[v] = state.lowlink[v].min(w_idx);
            }
        }

        if state.lowlink[v] == v_idx {
            let mut scc = Vec::new();
            while let Some(w) = state.stack.pop() {
                state.on_stack[w] = false;
                scc.push(w);
                if w == v {
                    break;
                }
            }
            if scc.len() > 1 {
                for node in scc {
                    state.in_cycle[node] = true;
                }
            } else if let Some(&single) = scc.first()
                && state.adj[single].contains(&single)
            {
                state.in_cycle[single] = true;
            }
        }
    }

    let n = adj.len();
    let mut state = TarjanState {
        adj,
        next_index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        stack: Vec::with_capacity(n),
        on_stack: vec![false; n],
        in_cycle: vec![false; n],
    };

    for v in 0..n {
        if state.indices[v].is_none() {
            strongconnect(v, &mut state);
        }
    }

    state
        .in_cycle
        .into_iter()
        .enumerate()
        .filter_map(|(idx, is_cycle)| is_cycle.then_some(idx))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ash::vk::{self, Handle};

    use crate::contract::pass_desc::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        ColorAttachmentDesc, DepthStencilAttachmentDesc, LoadOp, PassDesc, PassKind,
        PassResourceAccess, PassResourceBinding, StoreOp,
    };
    use crate::contract::strategy::StrategyFramePlan;
    use crate::diagnostics::{CullingDiagnostics, RenderPassStatus};
    use crate::render_graph::{
        CompiledRenderGraph, PassExecutionStats, PassId, PlannedBarrier, RenderGraphBuilder,
        RenderGraphError, ResourceId, ResourceState,
    };

    #[test]
    fn topological_sort_orders_shadow_pbr_tonemap_regardless_of_declaration_order() {
        let mut builder = RenderGraphBuilder::new();
        let shadow = builder.import_image(
            "shadow_depth",
            vk::ImageAspectFlags::DEPTH,
            ResourceState::Undefined,
        );
        let hdr_color = builder.import_image(
            "hdr_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );
        let hdr_depth = builder.import_image(
            "hdr_depth",
            vk::ImageAspectFlags::DEPTH,
            ResourceState::Undefined,
        );
        let output = builder.import_image(
            "output_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );

        let tonemap = builder
            .add_pass("tonemap")
            .read(hdr_color, ResourceState::FragmentShaderRead)
            .write(output, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();
        let pbr = builder
            .add_pass("main_hdr_pbr")
            .read(shadow, ResourceState::FragmentShaderRead)
            .write(hdr_color, ResourceState::ColorAttachmentWrite)
            .write(hdr_depth, ResourceState::DepthAttachmentWrite)
            .build();
        let shadow_pass = builder
            .add_pass("shadow_depth")
            .write(shadow, ResourceState::DepthAttachmentWrite)
            .build();

        let compiled = builder.compile().expect("acyclic graph must compile");
        assert_eq!(
            compiled.executed_pass_names(),
            vec!["shadow_depth", "main_hdr_pbr", "tonemap"]
        );
        assert_eq!(compiled.execution_order(), &[shadow_pass, pbr, tonemap]);

        assert_eq!(
            compiled.barriers_for_pass(shadow_pass),
            &[PlannedBarrier {
                resource: shadow,
                aspect: vk::ImageAspectFlags::DEPTH,
                old_state: ResourceState::Undefined,
                new_state: ResourceState::DepthAttachmentWrite,
            }]
        );
        assert_eq!(
            compiled.barriers_for_pass(pbr),
            &[
                PlannedBarrier {
                    resource: shadow,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    old_state: ResourceState::DepthAttachmentWrite,
                    new_state: ResourceState::FragmentShaderRead,
                },
                PlannedBarrier {
                    resource: hdr_color,
                    aspect: vk::ImageAspectFlags::COLOR,
                    old_state: ResourceState::Undefined,
                    new_state: ResourceState::ColorAttachmentWrite,
                },
                PlannedBarrier {
                    resource: hdr_depth,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    old_state: ResourceState::Undefined,
                    new_state: ResourceState::DepthAttachmentWrite,
                },
            ]
        );
        assert_eq!(
            compiled.barriers_for_pass(tonemap),
            &[
                PlannedBarrier {
                    resource: hdr_color,
                    aspect: vk::ImageAspectFlags::COLOR,
                    old_state: ResourceState::ColorAttachmentWrite,
                    new_state: ResourceState::FragmentShaderRead,
                },
                PlannedBarrier {
                    resource: output,
                    aspect: vk::ImageAspectFlags::COLOR,
                    old_state: ResourceState::Undefined,
                    new_state: ResourceState::ColorAttachmentWrite,
                },
            ]
        );
    }

    #[test]
    fn cycle_detection_rejects_mutual_dependency_with_deterministic_error() {
        let mut builder = RenderGraphBuilder::new();
        let tex_a = builder.create_transient_image("tex_a", vk::ImageAspectFlags::COLOR);
        let tex_b = builder.create_transient_image("tex_b", vk::ImageAspectFlags::COLOR);

        builder
            .add_pass("pass_a")
            .read(tex_b, ResourceState::FragmentShaderRead)
            .write(tex_a, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();
        builder
            .add_pass("pass_b")
            .read(tex_a, ResourceState::FragmentShaderRead)
            .write(tex_b, ResourceState::ColorAttachmentWrite)
            .build();

        let err = builder.compile().expect_err("cyclic graph must fail");
        assert_eq!(
            err,
            RenderGraphError::CycleDetected {
                passes: vec!["pass_a".to_owned(), "pass_b".to_owned()],
            }
        );
    }

    #[test]
    fn reading_uninitialized_undefined_resource_fails_state_transition_validation() {
        let mut builder = RenderGraphBuilder::new();
        let uninit = builder.create_transient_image("uninit_color", vk::ImageAspectFlags::COLOR);
        let out =
            builder.import_image("out", vk::ImageAspectFlags::COLOR, ResourceState::Undefined);

        builder
            .add_pass("consumer")
            .read(uninit, ResourceState::FragmentShaderRead)
            .write(out, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();

        let err = builder
            .compile()
            .expect_err("reading undefined resource must fail");
        assert_eq!(
            err,
            RenderGraphError::InvalidStateTransition {
                pass: "consumer".to_owned(),
                resource: "uninit_color".to_owned(),
                from: ResourceState::Undefined,
                to: ResourceState::FragmentShaderRead,
            }
        );
    }

    #[test]
    fn conflicting_access_within_same_pass_and_invalid_resource_id_are_rejected() {
        let mut builder = RenderGraphBuilder::new();
        let res = builder.import_image(
            "hdr",
            vk::ImageAspectFlags::COLOR,
            ResourceState::FragmentShaderRead,
        );
        builder
            .add_pass("conflict")
            .read(res, ResourceState::FragmentShaderRead)
            .write(res, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();

        let err = builder
            .compile()
            .expect_err("conflicting read/write state in same pass must fail");
        assert_eq!(
            err,
            RenderGraphError::ConflictingResourceAccess {
                pass: "conflict".to_owned(),
                resource: "hdr".to_owned(),
                first: ResourceState::FragmentShaderRead,
                second: ResourceState::ColorAttachmentWrite,
            }
        );

        let mut bad_builder = RenderGraphBuilder::new();
        bad_builder
            .add_pass("orphan_ref")
            .read(ResourceId(99), ResourceState::FragmentShaderRead)
            .side_effect()
            .build();
        assert_eq!(
            bad_builder.compile().expect_err("invalid id must fail"),
            RenderGraphError::InvalidResourceId {
                pass: "orphan_ref".to_owned(),
                resource: ResourceId(99),
            }
        );
    }

    #[test]
    fn dead_pass_culling_and_transient_aliasing_populate_diagnostics_snapshot() {
        let mut builder = RenderGraphBuilder::new();
        let tmp_a = builder.create_transient_image("tmp_a", vk::ImageAspectFlags::COLOR);
        let tmp_b = builder.create_transient_image("tmp_b", vk::ImageAspectFlags::COLOR);
        let dead_rt = builder.create_transient_image("dead_rt", vk::ImageAspectFlags::COLOR);
        let out =
            builder.import_image("out", vk::ImageAspectFlags::COLOR, ResourceState::Undefined);

        let p1 = builder
            .add_pass("stage_1")
            .write(tmp_a, ResourceState::ColorAttachmentWrite)
            .build();
        let p2 = builder
            .add_pass("stage_2")
            .read(tmp_a, ResourceState::FragmentShaderRead)
            .write(out, ResourceState::ColorAttachmentWrite)
            .build();
        let p3 = builder
            .add_pass("stage_3")
            .read(out, ResourceState::FragmentShaderRead)
            .write(tmp_b, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();
        let dead = builder
            .add_pass("unused_debug_pass")
            .write(dead_rt, ResourceState::ColorAttachmentWrite)
            .build();

        let compiled = builder.compile().expect("graph must compile");
        assert!(compiled.is_pass_executed(p1));
        assert!(compiled.is_pass_executed(p2));
        assert!(compiled.is_pass_executed(p3));
        assert!(!compiled.is_pass_executed(dead));

        let snap = compiled.build_diagnostics_snapshot(
            &[
                (
                    p1,
                    PassExecutionStats {
                        draw_calls: 2,
                        triangles: 40,
                        cpu_record_time_us: 10,
                    },
                ),
                (
                    p2,
                    PassExecutionStats {
                        draw_calls: 1,
                        triangles: 1,
                        cpu_record_time_us: 5,
                    },
                ),
                (
                    p3,
                    PassExecutionStats {
                        draw_calls: 1,
                        triangles: 1,
                        cpu_record_time_us: 5,
                    },
                ),
            ],
            4096,
            1024,
            Some((64, 64)),
            Some((64, 64)),
            4,
            CullingDiagnostics::default(),
            20,
        );

        assert_eq!(snap.executed_pass_count, 3);
        assert_eq!(snap.culled_pass_count, 1);
        assert_eq!(snap.draw_calls, 4);
        assert_eq!(snap.triangles, 42);
        assert_eq!(
            snap.find_pass("unused_debug_pass").map(|p| p.status),
            Some(RenderPassStatus::Culled)
        );
        assert_eq!(snap.find_resource("tmp_a").map(|r| r.aliased), Some(true));
        assert_eq!(snap.find_resource("tmp_b").map(|r| r.aliased), Some(true));
        assert_eq!(snap.find_resource("dead_rt").map(|r| r.culled), Some(true));
    }

    #[test]
    fn empty_and_duplicate_resource_names_are_rejected() {
        let mut empty_builder = RenderGraphBuilder::new();
        let res = empty_builder.create_transient_image("", vk::ImageAspectFlags::COLOR);
        empty_builder
            .add_pass("p")
            .write(res, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();
        assert_eq!(
            empty_builder
                .compile()
                .expect_err("empty resource name must fail"),
            RenderGraphError::EmptyResourceName
        );

        let mut dup_builder = RenderGraphBuilder::new();
        let a = dup_builder.import_image(
            "hdr_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );
        let b = dup_builder.create_transient_image("hdr_color", vk::ImageAspectFlags::COLOR);
        dup_builder
            .add_pass("p")
            .write(a, ResourceState::ColorAttachmentWrite)
            .write(b, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();
        assert_eq!(
            dup_builder
                .compile()
                .expect_err("duplicate resource name must fail"),
            RenderGraphError::DuplicateResourceName("hdr_color".to_owned())
        );
    }

    #[test]
    fn cycle_detection_excludes_downstream_and_bridge_non_cycle_nodes() {
        let mut tail_builder = RenderGraphBuilder::new();
        let tex_a = tail_builder.create_transient_image("tex_a", vk::ImageAspectFlags::COLOR);
        let tex_b = tail_builder.create_transient_image("tex_b", vk::ImageAspectFlags::COLOR);
        let tex_out = tail_builder.import_externally_managed_image(
            "out",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );
        tail_builder
            .add_pass("pass_a")
            .read(tex_b, ResourceState::FragmentShaderRead)
            .write(tex_a, ResourceState::ColorAttachmentWrite)
            .build();
        tail_builder
            .add_pass("pass_b")
            .read(tex_a, ResourceState::FragmentShaderRead)
            .write(tex_b, ResourceState::ColorAttachmentWrite)
            .build();
        tail_builder
            .add_pass("downstream_out")
            .read(tex_b, ResourceState::FragmentShaderRead)
            .write(tex_out, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();

        assert_eq!(
            tail_builder
                .compile()
                .expect_err("cycle with tail must fail"),
            RenderGraphError::CycleDetected {
                passes: vec!["pass_a".to_owned(), "pass_b".to_owned()],
            }
        );

        let mut bridge_builder = RenderGraphBuilder::new();
        let r1 = bridge_builder.create_transient_image("r1", vk::ImageAspectFlags::COLOR);
        let r2 = bridge_builder.create_transient_image("r2", vk::ImageAspectFlags::COLOR);
        let r_mid = bridge_builder.create_transient_image("r_mid", vk::ImageAspectFlags::COLOR);
        let r3 = bridge_builder.create_transient_image("r3", vk::ImageAspectFlags::COLOR);
        let r4 = bridge_builder.create_transient_image("r4", vk::ImageAspectFlags::COLOR);
        bridge_builder
            .add_pass("c1_a")
            .read(r2, ResourceState::FragmentShaderRead)
            .write(r1, ResourceState::ColorAttachmentWrite)
            .build();
        bridge_builder
            .add_pass("c1_b")
            .read(r1, ResourceState::FragmentShaderRead)
            .write(r2, ResourceState::ColorAttachmentWrite)
            .build();
        bridge_builder
            .add_pass("bridge")
            .read(r2, ResourceState::FragmentShaderRead)
            .write(r_mid, ResourceState::ColorAttachmentWrite)
            .build();
        bridge_builder
            .add_pass("c2_a")
            .read(r_mid, ResourceState::FragmentShaderRead)
            .read(r4, ResourceState::FragmentShaderRead)
            .write(r3, ResourceState::ColorAttachmentWrite)
            .build();
        bridge_builder
            .add_pass("c2_b")
            .read(r3, ResourceState::FragmentShaderRead)
            .write(r4, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();

        assert_eq!(
            bridge_builder
                .compile()
                .expect_err("two cycles with bridge must fail"),
            RenderGraphError::CycleDetected {
                passes: vec![
                    "c1_a".to_owned(),
                    "c1_b".to_owned(),
                    "c2_a".to_owned(),
                    "c2_b".to_owned(),
                ],
            }
        );
    }

    #[test]
    fn externally_managed_resource_skips_barriers_while_missing_binding_errors() {
        let mut builder = RenderGraphBuilder::new();
        let hdr = builder.import_image(
            "hdr_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );
        let output = builder.import_externally_managed_image(
            "output_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );

        let pbr = builder
            .add_pass("main_hdr_pbr")
            .write(hdr, ResourceState::ColorAttachmentWrite)
            .build();
        let tonemap = builder
            .add_pass("tonemap")
            .read(hdr, ResourceState::FragmentShaderRead)
            .write(output, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();

        let compiled = builder.compile().expect("graph must compile");
        assert!(!compiled.is_resource_externally_managed(hdr));
        assert!(compiled.is_resource_externally_managed(output));

        assert_eq!(
            compiled.barriers_for_pass(tonemap),
            &[PlannedBarrier {
                resource: hdr,
                aspect: vk::ImageAspectFlags::COLOR,
                old_state: ResourceState::ColorAttachmentWrite,
                new_state: ResourceState::FragmentShaderRead,
            }]
        );

        assert_eq!(
            compiled
                .resolve_barriers_for_pass(pbr, &[])
                .expect_err("missing binding must error"),
            RenderGraphError::MissingImageBinding {
                pass: "main_hdr_pbr".to_owned(),
                resource: "hdr_color".to_owned(),
            }
        );
        assert_eq!(
            compiled
                .resolve_barriers_for_pass(pbr, &[(hdr, vk::Image::null())])
                .expect_err("null image binding must error"),
            RenderGraphError::MissingImageBinding {
                pass: "main_hdr_pbr".to_owned(),
                resource: "hdr_color".to_owned(),
            }
        );

        let fake_hdr = vk::Image::from_raw(1);
        let tonemap_descs = compiled
            .resolve_barriers_for_pass(tonemap, &[(hdr, fake_hdr)])
            .expect("externally managed output_color needs no binding");
        assert_eq!(tonemap_descs.len(), 1);
        assert_eq!(tonemap_descs[0].image, fake_hdr);
        assert_eq!(
            tonemap_descs[0].new_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        );

        let _root_barrier: crate::ImageBarrierDesc = tonemap_descs[0];
        let _root_arr: crate::Mat4Array = [[0.0; 4]; 4];
        let _ = crate::look_at_rh_glam(glam::Vec3::Z, glam::Vec3::ZERO, glam::Vec3::Y);
        let _ = crate::perspective_rh_zo_glam(1.0, 1.0, 0.1, 100.0);
        let _ = crate::perspective_rh_zo_reverse_z_glam(1.0, 1.0, 0.1, 100.0);
        let _ = crate::orthographic_rh_zo_glam(1.0, 1.0, 0.1, 100.0);
        let _ = crate::orthographic_rh_zo_reverse_z_glam(1.0, 1.0, 0.1, 100.0);
        let cam = unbound_3d_core::CameraState::default();
        let _ = crate::camera_view_and_proj_glam(&cam, 1.0);
        let _ = crate::camera_view_proj_glam(&cam, 1.0);
    }

    #[test]
    fn strategy_plan_compiles_mixed_graphics_compute_mrt_depth_stencil_and_history() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let output_id = plan.output_canvas;

        let gbuffer_albedo = plan.add_canvas(CanvasDesc {
            name: "gbuffer_albedo".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::STORAGE,
        });
        let gbuffer_normal = plan.add_canvas(CanvasDesc {
            name: "gbuffer_normal".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let gbuffer_depth = plan.add_canvas(CanvasDesc {
            name: "gbuffer_depth_stencil".to_owned(),
            format: CanvasFormat::D32FloatS8Uint,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let history_id = plan.add_canvas(CanvasDesc {
            name: "temporal_history".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let post_scratch = plan.add_canvas(CanvasDesc {
            name: "post_scratch".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
        });

        plan.add_pass(PassDesc {
            name: "composite_output".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: post_scratch,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: output_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: true,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "temporal_accumulate_compute".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: gbuffer_albedo,
                    access: PassResourceAccess::StorageRead,
                },
                PassResourceBinding {
                    canvas: gbuffer_normal,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: history_id,
                    access: PassResourceAccess::HistoryPreviousRead,
                },
                PassResourceBinding {
                    canvas: history_id,
                    access: PassResourceAccess::StorageWrite,
                },
                PassResourceBinding {
                    canvas: post_scratch,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "gbuffer_mrt".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: gbuffer_albedo,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: gbuffer_normal,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: gbuffer_depth,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![
                ColorAttachmentDesc {
                    canvas: gbuffer_albedo,
                    load_op: LoadOp::Clear([0.2, 0.4, 0.6, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                },
                ColorAttachmentDesc {
                    canvas: gbuffer_normal,
                    load_op: LoadOp::Clear([0.0, 0.0, 1.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                },
            ],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: gbuffer_depth,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::Clear(7),
                stencil_store_op: StoreOp::Store,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let mut prev_states = BTreeMap::new();
        prev_states.insert(
            "temporal_history".to_owned(),
            ResourceState::ComputeStorageWrite,
        );
        let compiled = CompiledRenderGraph::from_strategy_plan(&plan, 128, 64, &prev_states)
            .expect("hybrid Graphics+Compute+History plan must compile");

        assert_eq!(
            compiled.executed_pass_names(),
            vec![
                "gbuffer_mrt",
                "temporal_accumulate_compute",
                "composite_output"
            ]
        );
        assert_eq!(compiled.pass_kind(PassId(2)), PassKind::Graphics);
        assert_eq!(compiled.pass_kind(PassId(1)), PassKind::Compute);
        assert_eq!(compiled.pass_kind(PassId(0)), PassKind::Graphics);

        let compute_barriers = compiled.barriers_for_pass(PassId(1));
        let albedo_res = compiled
            .canvas_resource_id(gbuffer_albedo)
            .expect("albedo res");
        let hist_prev_res = compiled
            .history_prev_resource_id(history_id)
            .expect("history prev res");
        assert!(compute_barriers.iter().any(|b| {
            b.resource == albedo_res
                && b.old_state == ResourceState::ColorAttachmentWrite
                && b.new_state == ResourceState::ComputeStorageRead
        }));
        assert!(compute_barriers.iter().any(|b| {
            b.resource == hist_prev_res
                && b.old_state == ResourceState::ComputeStorageWrite
                && b.new_state == ResourceState::ComputeStorageRead
        }));

        let output_res = compiled.canvas_resource_id(output_id).expect("output res");
        assert_eq!(
            compiled.alias_slot_of(albedo_res),
            compiled.alias_slot_of(output_res)
        );
    }

    #[test]
    fn strategy_plan_rejects_compute_cycle_conflict_and_uninitialized_reads() {
        let make_base_plan = || {
            let mut plan = StrategyFramePlan::new(CanvasDesc {
                name: "out".to_owned(),
                format: CanvasFormat::Rgba8Unorm,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
            });
            let a = plan.add_canvas(CanvasDesc {
                name: "buf_a".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
            });
            let b = plan.add_canvas(CanvasDesc {
                name: "buf_b".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
            });
            (plan, a, b)
        };

        let (mut cyclic, a, b) = make_base_plan();
        cyclic.add_pass(PassDesc {
            name: "gfx_pass".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: b,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: a,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });
        cyclic.add_pass(PassDesc {
            name: "cmp_pass".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: a,
                    access: PassResourceAccess::StorageRead,
                },
                PassResourceBinding {
                    canvas: b,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });
        assert_eq!(
            CompiledRenderGraph::compile_strategy_plan(&cyclic, 64, 64)
                .expect_err("mixed graphics/compute cycle must fail"),
            RenderGraphError::CycleDetected {
                passes: vec!["gfx_pass".to_owned(), "cmp_pass".to_owned()],
            }
        );

        let (mut conflict, a, _) = make_base_plan();
        conflict.add_pass(PassDesc {
            name: "bad_conflict".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: a,
                    access: PassResourceAccess::StorageRead,
                },
                PassResourceBinding {
                    canvas: a,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });
        assert_eq!(
            CompiledRenderGraph::compile_strategy_plan(&conflict, 64, 64)
                .expect_err("conflicting storage read+write must fail"),
            RenderGraphError::ConflictingResourceAccess {
                pass: "bad_conflict".to_owned(),
                resource: "buf_a".to_owned(),
                first: ResourceState::ComputeStorageRead,
                second: ResourceState::ComputeStorageWrite,
            }
        );

        let (mut uninit, a, _) = make_base_plan();
        uninit.add_pass(PassDesc {
            name: "read_uninit".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![PassResourceBinding {
                canvas: a,
                access: PassResourceAccess::StorageReadWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });
        assert_eq!(
            CompiledRenderGraph::compile_strategy_plan(&uninit, 64, 64)
                .expect_err("uninitialized StorageReadWrite must fail"),
            RenderGraphError::InvalidStateTransition {
                pass: "read_uninit".to_owned(),
                resource: "buf_a".to_owned(),
                from: ResourceState::Undefined,
                to: ResourceState::ComputeStorageReadWrite,
            }
        );

        let (mut mismatch, a, _) = make_base_plan();
        mismatch.add_pass(PassDesc {
            name: "compute_with_color_att".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![PassResourceBinding {
                canvas: a,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });
        assert_eq!(
            CompiledRenderGraph::compile_strategy_plan(&mismatch, 64, 64)
                .expect_err("compute pass color attachment access must fail"),
            RenderGraphError::PassKindAccessMismatch {
                pass: "compute_with_color_att".to_owned(),
                kind: PassKind::Compute,
                resource: "buf_a".to_owned(),
                access: PassResourceAccess::ColorAttachmentWrite,
            }
        );
    }

    #[test]
    fn graphics_storage_write_and_aliased_transfer_barriers_cover_required_stages() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "out".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE | CanvasUsage::TRANSFER_SRC,
        });
        let out_id = plan.output_canvas;
        let tmp_a = plan.add_canvas(CanvasDesc {
            name: "tmp_a".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::TRANSFER_SRC,
        });
        let tmp_b = plan.add_canvas(CanvasDesc {
            name: "tmp_b".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        plan.add_pass(PassDesc {
            name: "gfx_storage_writer".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: tmp_a,
                access: PassResourceAccess::StorageWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });
        plan.add_pass(PassDesc {
            name: "transfer_reader".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: tmp_a,
                    access: PassResourceAccess::TransferSrc,
                },
                PassResourceBinding {
                    canvas: out_id,
                    access: PassResourceAccess::TransferDst,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });
        plan.add_pass(PassDesc {
            name: "aliased_color_writer".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: out_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: tmp_b,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: tmp_b,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        let compiled = CompiledRenderGraph::compile_strategy_plan(&plan, 64, 64)
            .expect("graphics storage and aliased transfer plan must compile");

        let p0_barriers = compiled.barriers_for_pass(PassId(0));
        let p0_desc = p0_barriers[0].to_image_barrier_desc(vk::Image::from_raw(1));
        assert!(
            p0_desc
                .dst_stage
                .contains(vk::PipelineStageFlags2::FRAGMENT_SHADER),
            "Graphics StorageWrite barrier must include FRAGMENT_SHADER stage"
        );

        let a_res = compiled.canvas_resource_id(tmp_a).expect("tmp_a res");
        let b_res = compiled.canvas_resource_id(tmp_b).expect("tmp_b res");
        assert_eq!(
            compiled.alias_slot_of(a_res),
            compiled.alias_slot_of(b_res),
            "disjoint tmp_a and tmp_b must share alias slot"
        );

        let p2_barriers = compiled.barriers_for_pass(PassId(2));
        let b_barrier = p2_barriers
            .iter()
            .find(|b| b.resource == b_res)
            .expect("tmp_b must have initial barrier");
        let b_desc = b_barrier.to_image_barrier_desc(vk::Image::from_raw(1));
        assert!(
            b_desc
                .src_stage
                .contains(vk::PipelineStageFlags2::ALL_TRANSFER),
            "aliased Undefined -> ColorAttachmentWrite barrier must cover prior ALL_TRANSFER stage"
        );
    }

    #[test]
    fn history_readonly_frame_tracks_prev_final_state_for_next_frame_barrier() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "out".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let out_id = plan.output_canvas;
        let hist_id = plan.add_canvas(CanvasDesc {
            name: "temporal_hist".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
        });
        plan.add_pass(PassDesc {
            name: "readonly_present".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: hist_id,
                    access: PassResourceAccess::HistoryPreviousRead,
                },
                PassResourceBinding {
                    canvas: out_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: out_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: true,
            commands: Vec::new(),
        });

        let mut prev_states = BTreeMap::new();
        prev_states.insert(
            "temporal_hist".to_owned(),
            ResourceState::ComputeStorageWrite,
        );
        let frame1 = CompiledRenderGraph::from_strategy_plan(&plan, 64, 64, &prev_states)
            .expect("readonly history frame 1 must compile");
        let prev_res = frame1
            .history_prev_resource_id(hist_id)
            .expect("history prev res");
        assert_eq!(
            frame1.final_state_of(prev_res),
            ResourceState::FragmentShaderRead
        );

        prev_states.insert("temporal_hist".to_owned(), frame1.final_state_of(prev_res));
        let frame2 = CompiledRenderGraph::from_strategy_plan(&plan, 64, 64, &prev_states)
            .expect("readonly history frame 2 must compile");
        let prev_res2 = frame2
            .history_prev_resource_id(hist_id)
            .expect("history prev res");
        assert!(
            !frame2
                .barriers_for_pass(PassId(0))
                .iter()
                .any(|b| b.resource == prev_res2),
            "second readonly frame should see updated FragmentShaderRead layout without stale barrier"
        );
    }

    #[test]
    fn external_canvas_initial_state_avoids_redundant_undefined_barrier() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "secondary_out".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let out_id = plan.output_canvas;
        let shared_ddgi_id = plan.add_canvas(CanvasDesc {
            name: "ddgi_irradiance".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::Absolute {
                width: 64,
                height: 32,
            },
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::SAMPLED,
        });
        plan.add_pass(PassDesc {
            name: "secondary_main_hdr".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: shared_ddgi_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: out_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: out_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: true,
            commands: Vec::new(),
        });

        let mut external_initial_states = BTreeMap::new();
        external_initial_states.insert(shared_ddgi_id, ResourceState::FragmentShaderRead);

        let graph = CompiledRenderGraph::from_strategy_plan_with_inspection(
            &plan,
            64,
            64,
            &BTreeMap::new(),
            &external_initial_states,
            None,
        )
        .expect("secondary viewport plan with external DDGI initial state must compile");

        let ddgi_res = graph
            .canvas_resource_id(shared_ddgi_id)
            .expect("shared ddgi resource");
        assert!(
            !graph
                .barriers_for_pass(PassId(0))
                .iter()
                .any(|b| b.resource == ddgi_res),
            "external read-only canvas already in FragmentShaderRead must not emit redundant Undefined transition"
        );
    }
}
