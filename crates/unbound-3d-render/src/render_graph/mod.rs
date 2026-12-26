//! 通用单线程声明式 Render Graph（`Declare -> Compile -> Execute`）。
//!
//! 负责将多 Pass 图形与计算渲染流程统一为显式资源读写依赖图与可执行运行时：
//! - 声明阶段（[`RenderGraphBuilder`] / [`StrategyFramePlan`]）：注册任意格式与维度的瞬态画布、
//!   跨帧 `History` 画布、外部导入图像以及 Graphics / Compute Pass 读写关系；
//! - 编译阶段（[`CompiledRenderGraph`]）：执行依赖图构建、确定性 Kahn 拓扑排序、
//!   Tarjan 环检测报错、死 Pass 剔除、资源状态转换合法性校验、`Synchronization2` 屏障规划
//!   与瞬态画布生命周期/别名槽位分配；
//! - 执行阶段（[`RenderGraphExecutor`]）：自动管理瞬态显存别名池与跨帧 `History` 双缓冲、
//!   窗口缩放重建、自动合批插入 Vulkan 1.3 `Synchronization2` 屏障、驱动 Dynamic Rendering（MRT + Depth/Stencil）
//!   与 Compute 混排，并汇总生成确定性 [`RenderDiagnosticsSnapshot`]。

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

/// Render Graph 逻辑图像资源句柄。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceId(pub u32);

/// Render Graph Pass 节点句柄。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PassId(pub u32);

/// 语义化的 Vulkan 1.3 图像资源访问状态（映射至 Layout / PipelineStage2 / AccessFlags2）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceState {
    /// 未定义初始布局（首次写入前使用；不可直接作为读取前置状态）。
    Undefined,
    /// 纯深度附件写入状态（`DEPTH_ATTACHMENT_OPTIMAL`）。
    DepthAttachmentWrite,
    /// 深度+模板附件写入状态（`DEPTH_STENCIL_ATTACHMENT_OPTIMAL`）。
    DepthStencilAttachmentWrite,
    /// 深度/模板附件只读状态（`DEPTH_STENCIL_READ_ONLY_OPTIMAL`）。
    DepthStencilRead,
    /// 颜色附件写入状态（`COLOR_ATTACHMENT_OPTIMAL`）。
    ColorAttachmentWrite,
    /// 片元着色器只读采样状态（`SHADER_READ_ONLY_OPTIMAL`）。
    FragmentShaderRead,
    /// 计算着色器只读采样状态（`SHADER_READ_ONLY_OPTIMAL`）。
    ComputeShaderRead,
    /// 通用图形+计算着色器只读采样状态（`SHADER_READ_ONLY_OPTIMAL`）。
    ShaderRead,
    /// 计算着色器 Storage Image 只读状态（`GENERAL`）。
    ComputeStorageRead,
    /// 计算着色器 Storage Image 只写状态（`GENERAL`）。
    ComputeStorageWrite,
    /// 计算着色器 Storage Image 读写状态（`GENERAL`）。
    ComputeStorageReadWrite,
    /// 图形着色器 Storage Image 只读状态（`GENERAL`）。
    GraphicsStorageRead,
    /// 图形着色器 Storage Image 只写状态（`GENERAL`）。
    GraphicsStorageWrite,
    /// 图形着色器 Storage Image 读写状态（`GENERAL`）。
    GraphicsStorageReadWrite,
    /// 传输拷贝源只读状态（`TRANSFER_SRC_OPTIMAL`）。
    TransferSrc,
    /// 传输拷贝/清屏目标写入状态（`TRANSFER_DST_OPTIMAL`）。
    TransferDst,
    /// 呈现只读状态（`PRESENT_SRC_KHR`）。
    Present,
}

impl ResourceState {
    /// 判断该状态是否属于写入访问。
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

    /// 转换为 Vulkan 1.3 `Synchronization2` 对应的 `(layout, stage_mask, access_mask)`。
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
            Self::TransferSrc => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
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
}

/// Render Graph 编译期校验与运行期屏障绑定错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderGraphError {
    /// 逻辑资源名称为空。
    EmptyResourceName,
    /// 存在重名逻辑资源。
    DuplicateResourceName(String),
    /// Pass 名称为空。
    EmptyPassName,
    /// 存在重名 Pass。
    DuplicatePassName(String),
    /// 检测到依赖环（附带涉环 Pass 名称列表，按确定性声明序排列）。
    CycleDetected {
        /// 参与环路的 Pass 名称列表。
        passes: Vec<String>,
    },
    /// Pass 引用了不存在的资源句柄。
    InvalidResourceId {
        /// 引用方 Pass 名称。
        pass: String,
        /// 非法资源句柄。
        resource: ResourceId,
    },
    /// 同一 Pass 内对同一资源声明了相互冲突的访问状态。
    ConflictingResourceAccess {
        /// 冲突 Pass 名称。
        pass: String,
        /// 冲突资源名称。
        resource: String,
        /// 首次声明状态。
        first: ResourceState,
        /// 冲突声明状态。
        second: ResourceState,
    },
    /// 非法的资源状态转换（例如读取未初始化的 `Undefined` 资源，或写入目标状态为 `Undefined`）。
    InvalidStateTransition {
        /// 触发错误的 Pass 名称。
        pass: String,
        /// 关联资源名称。
        resource: String,
        /// 转换前状态。
        from: ResourceState,
        /// 期望目标状态。
        to: ResourceState,
    },
    /// 图内托管资源在发射 Barrier 时缺失有效物理 `vk::Image` 绑定（未传入或为 `vk::Image::null()`）。
    MissingImageBinding {
        /// 触发错误的 Pass 名称。
        pass: String,
        /// 缺失绑定的资源名称。
        resource: String,
    },
    /// `StrategyFramePlan` 声明式契约校验失败。
    InvalidStrategyPlan(String),
    /// 非 `History` 生命周期画布禁止以 `HistoryPreviousRead` 方式读取。
    HistoryReadOnNonHistoryResource {
        /// 触发错误的 Pass 名称。
        pass: String,
        /// 目标画布名称。
        resource: String,
    },
    /// Pass 类型与声明的资源访问模式不兼容（如 Compute Pass 声明颜色/深度附件写入）。
    PassKindAccessMismatch {
        /// 触发错误的 Pass 名称。
        pass: String,
        /// Pass 类型。
        kind: PassKind,
        /// 目标画布名称。
        resource: String,
        /// 不兼容的访问语义。
        access: PassResourceAccess,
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
        }
    }
}

impl std::error::Error for RenderGraphError {}

/// 单个 Pass 实际录制后的统计回报。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PassExecutionStats {
    /// 本 Pass 产生的 DrawCall 次数。
    pub draw_calls: u32,
    /// 本 Pass 提交的三角形总数。
    pub triangles: u64,
    /// 本 Pass CPU 命令录制耗时（微秒）。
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

/// 瞬态资源别名槽位兼容分类键（区分声明式画布与旧版裸图像资源）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AliasCompatKey {
    Canvas(TransientSlotKey),
    LegacyAspect(vk::ImageAspectFlags),
}

/// 编译期规划出的单条图像状态转换屏障。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedBarrier {
    /// 目标逻辑资源句柄。
    pub resource: ResourceId,
    /// 图像子资源方面（颜色、深度或深度+模板）。
    pub aspect: vk::ImageAspectFlags,
    /// 转换前语义状态。
    pub old_state: ResourceState,
    /// 转换后语义状态。
    pub new_state: ResourceState,
}

impl PlannedBarrier {
    /// 结合具体 `vk::Image` 生成可直接提交至 `cmd_transition_images` 的 Vulkan 1.3 Barrier 描述（单 Mip、单层）。
    #[must_use]
    pub const fn to_image_barrier_desc(self, image: vk::Image) -> ImageBarrierDesc {
        self.to_image_barrier_desc_with_subresource(image, 1, 1)
    }

    /// 结合具体 `vk::Image` 与子资源层数生成 Vulkan 1.3 Barrier 描述（支持 `D2Array` / `Cube`）。
    #[must_use]
    pub const fn to_image_barrier_desc_with_subresource(
        self,
        image: vk::Image,
        mip_levels: u32,
        array_layers: u32,
    ) -> ImageBarrierDesc {
        let (old_layout, base_src_stage, src_access) = self.old_state.to_vk_sync();
        let (new_layout, dst_stage, dst_access) = self.new_state.to_vk_sync();
        let src_stage = match (self.old_state, self.new_state) {
            (
                ResourceState::Undefined,
                ResourceState::DepthAttachmentWrite | ResourceState::DepthStencilAttachmentWrite,
            ) => vk::PipelineStageFlags2::from_raw(
                vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                    | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw()
                    | vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw()
                    | vk::PipelineStageFlags2::ALL_TRANSFER.as_raw(),
            ),
            (ResourceState::Undefined, ResourceState::ColorAttachmentWrite) => {
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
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

/// 声明式单线程 Render Graph 构建器。
#[derive(Debug, Default)]
pub struct RenderGraphBuilder {
    resources: Vec<ResourceDecl>,
    passes: Vec<PassDecl>,
    canvas_to_resource: BTreeMap<CanvasId, ResourceId>,
    history_prev_to_resource: BTreeMap<CanvasId, ResourceId>,
    pinned_to_end_resources: BTreeSet<ResourceId>,
}

impl RenderGraphBuilder {
    /// 创建空的 Render Graph 构建器。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 导入由 Render Graph 托管同步屏障的外部或持久图像资源，并指定帧初语义状态。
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

    /// 导入由外部宿主独立托管 Vulkan 布局转换的图像资源（如最终输出目标 `output_color`）。
    ///
    /// 该资源仍完整参与依赖排序、死 Pass 剔除、状态合法性校验与诊断生命周期统计，
    /// 但编译期不会为其生成 [`PlannedBarrier`]，执行期也不要求在 `bindings` 中提供物理句柄。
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

    /// 声明图内临时图像资源（帧初状态固定为 [`ResourceState::Undefined`]，支持生命周期与别名分析）。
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

    /// 声明带完整画布规格的瞬态或跨帧 `History` 画布资源。
    pub fn declare_canvas(
        &mut self,
        spec: CanvasResourceSpec,
        initial_state: ResourceState,
    ) -> ResourceId {
        let id = ResourceId(self.resources.len() as u32);
        let imported = spec.is_history || spec.is_history_prev;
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

    /// 开始声明一个新的渲染 Pass 节点（默认类型为 [`PassKind::Graphics`]）。
    pub fn add_pass(&mut self, name: impl Into<String>) -> PassBuilder<'_> {
        self.add_pass_with_kind(name, PassKind::Graphics)
    }

    /// 开始声明一个显式指定类型（Graphics / Compute）的 Pass 节点。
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

    /// 开始声明一个 Compute Pass 节点。
    pub fn add_compute_pass(&mut self, name: impl Into<String>) -> PassBuilder<'_> {
        self.add_pass_with_kind(name, PassKind::Compute)
    }

    /// 将指定逻辑资源的生命周期强制延长至帧尾，防止在实时检视期间被后续不相交画布别名覆写。
    pub fn pin_resource_to_end(&mut self, resource: ResourceId) -> &mut Self {
        self.pinned_to_end_resources.insert(resource);
        self
    }

    /// 执行编译：依赖建图、确定性拓扑排序、环检测、死 Pass 剔除、状态转换校验、Barrier 规划与瞬态别名槽位分配。
    pub fn compile(self) -> Result<CompiledRenderGraph, RenderGraphError> {
        let pass_count = self.passes.len();
        let res_count = self.resources.len();

        // 1. 基础声明合法性校验（资源与 Pass 的空名/重名、越界 ResourceId、单 Pass 内状态冲突）。
        let mut seen_resource_names = BTreeSet::new();
        for res in &self.resources {
            if res.name.is_empty() {
                return Err(RenderGraphError::EmptyResourceName);
            }
            if !seen_resource_names.insert(res.name.as_str()) {
                return Err(RenderGraphError::DuplicateResourceName(res.name.clone()));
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
                for prev in &pass.accesses[..idx] {
                    if prev.resource == acc.resource && prev.state != acc.state {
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

        // 2. 基于资源读写依赖构建确定性有向边（RAW / WAW / WAR）。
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
                for &r in &readers {
                    if r != w {
                        adj[w].insert(r);
                        rev_adj[r].insert(w);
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

        // 3. 确定性 Kahn 拓扑排序与环检测（BTreeSet 保证入度为 0 时按声明序稳定输出）。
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

        // 4. 死 Pass 剔除：从所有标记 side_effect 的根输出 Pass 或写入被钉选资源的 Pass 沿反向依赖边 BFS 标记活跃节点。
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

        // 5. 按拓扑序遍历活跃 Pass，校验资源状态转换并规划 Synchronization2 Barriers。
        let mut execution_order = Vec::new();
        let mut exec_pos_of_pass: Vec<Option<u32>> = vec![None; pass_count];
        let mut pass_barriers: Vec<Vec<PlannedBarrier>> = vec![Vec::new(); pass_count];
        let mut current_states: Vec<ResourceState> =
            self.resources.iter().map(|r| r.initial_state).collect();
        let mut res_first_pass: Vec<Option<u32>> = vec![None; res_count];
        let mut res_last_pass: Vec<Option<u32>> = vec![None; res_count];
        let mut res_written: Vec<bool> = vec![false; res_count];

        for pass_idx in topo_order {
            if !active[pass_idx] {
                continue;
            }
            let exec_idx = execution_order.len() as u32;
            execution_order.push(PassId(pass_idx as u32));
            exec_pos_of_pass[pass_idx] = Some(exec_idx);

            let pass = &self.passes[pass_idx];
            for acc in &pass.accesses {
                let res_idx = acc.resource.0 as usize;
                let res_decl = &self.resources[res_idx];
                let prev_state = current_states[res_idx];

                // 严禁读取从未初始化且初始状态为 Undefined 的资源（含 StorageReadWrite 首访）。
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

                // 仅对图内托管资源生成 Synchronization2 屏障；外部托管资源由宿主自行转换布局。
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

                if res_first_pass[res_idx].is_none() {
                    res_first_pass[res_idx] = Some(exec_idx);
                }
                res_last_pass[res_idx] = Some(exec_idx);
            }
        }

        // 5.5 实时检视生命周期保护：将被钉选至帧尾的瞬态资源最后使用点延长至帧末哨兵，
        // 阻止贪心区间着色将其与后续不相交画布分配到同一物理别名槽位。
        let frame_end_sentinel = execution_order.len() as u32;
        for &pinned_res in &self.pinned_to_end_resources {
            let res_idx = pinned_res.0 as usize;
            if res_idx < res_count && res_first_pass[res_idx].is_some() {
                res_last_pass[res_idx] = Some(frame_end_sentinel);
            }
        }

        // 6. 临时资源确定性贪心区间着色别名槽位分配（同兼容键且生命周期严格不相交时共享物理槽位）。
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

/// 单个 Pass 的链式声明构建器。
pub struct PassBuilder<'a> {
    graph: &'a mut RenderGraphBuilder,
    decl: PassDecl,
}

impl PassBuilder<'_> {
    /// 声明该 Pass 在指定状态下读取逻辑资源。
    pub fn read(mut self, resource: ResourceId, state: ResourceState) -> Self {
        self.decl.accesses.push(ResourceAccess {
            resource,
            state,
            is_write: false,
        });
        self
    }

    /// 声明该 Pass 在指定状态下写入逻辑资源。
    pub fn write(mut self, resource: ResourceId, state: ResourceState) -> Self {
        self.decl.accesses.push(ResourceAccess {
            resource,
            state,
            is_write: true,
        });
        self
    }

    /// 声明该 Pass 对逻辑资源执行读写访问（如 Compute `ComputeStorageReadWrite`）。
    pub fn read_write(mut self, resource: ResourceId, state: ResourceState) -> Self {
        self.decl.accesses.push(ResourceAccess {
            resource,
            state,
            is_write: true,
        });
        self
    }

    /// 将该 Pass 标记为具有外部副作用的根输出节点（不会被死 Pass 剔除）。
    pub fn side_effect(mut self) -> Self {
        self.decl.side_effect = true;
        self
    }

    /// 完成该 Pass 声明并返回其 [`PassId`]。
    pub fn build(self) -> PassId {
        let id = PassId(self.graph.passes.len() as u32);
        self.graph.passes.push(self.decl);
        id
    }
}

/// 编译完成的单线程 Render Graph 执行计划。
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
    /// 纯 CPU 将声明式 [`StrategyFramePlan`] 编译为可执行 [`CompiledRenderGraph`]。
    ///
    /// - 自动解析任意格式/尺寸画布（含 MRT、`Depth+Stencil`、`D2Array`、`D3`、`Cube`）；
    /// - 为引用 `HistoryPreviousRead` 的 `CanvasLifetime::History` 画布自动注册上一帧逻辑资源 `<name>@prev`；
    /// - 自动推导 Graphics / Compute 混排同步屏障并在构图期拦截环依赖、冲突读写与未初始化读取。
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
            None,
        )
    }

    /// 纯 CPU 将声明式 [`StrategyFramePlan`] 编译为可执行 [`CompiledRenderGraph`]，
    /// 并在启用实时检视目标画布时将其生命周期强制延长至帧尾，避免被后续瞬态别名槽位覆写。
    pub fn from_strategy_plan_with_inspection(
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        history_prev_states: &BTreeMap<String, ResourceState>,
        inspected_canvas: Option<CanvasId>,
    ) -> Result<Self, RenderGraphError> {
        plan.validate()
            .map_err(|err| RenderGraphError::InvalidStrategyPlan(err.to_string()))?;

        let mut builder = RenderGraphBuilder::new();
        let mut canvas_res_ids = Vec::with_capacity(plan.canvases.len());

        // 1. 注册全部当前帧画布资源。
        for (idx, desc) in plan.canvases.iter().enumerate() {
            let canvas_id = CanvasId::new(idx as u32);
            let spec = CanvasResourceSpec::from_desc(
                canvas_id,
                desc.clone(),
                viewport_width,
                viewport_height,
                false,
            );
            let res_id = builder.declare_canvas(spec, ResourceState::Undefined);
            canvas_res_ids.push(res_id);
        }

        // 2. 扫描所有 Pass，为使用了 HistoryPreviousRead 的 History 画布注册伴生上一帧资源。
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
                        let initial_state = history_prev_states
                            .get(&desc.name)
                            .copied()
                            .unwrap_or(ResourceState::TransferDst);
                        builder.declare_canvas(prev_spec, initial_state)
                    });
            }
        }

        // 3. 将全部 PassDesc 转换为 RenderGraph PassDecl（显式校验 PassKind 与访问语义兼容）。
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

            // 自动补齐 Graphics Pass 声明的 MRT / Resolve / Depth+Stencil 附件访问，
            // 确保即使调用方未在 accesses 中重复列出，也能生成完整同步屏障；
            // 若 accesses 中对同一资源声明了冲突状态，则保留两者交由 compile() 确定性拦截。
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

    /// 便捷纯 CPU 编译入口（假设所有 `History` 上一帧槽位处于首帧默认 `TransferDst` 清零态）。
    pub fn compile_strategy_plan(
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Self, RenderGraphError> {
        Self::from_strategy_plan(plan, viewport_width, viewport_height, &BTreeMap::new())
    }

    /// 便捷纯 CPU 编译入口（支持显式指定实时检视保护的目标画布）。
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
            inspected_canvas,
        )
    }

    /// 返回图内声明的逻辑资源总数。
    #[must_use]
    pub const fn resource_count(&self) -> usize {
        self.resources.len()
    }

    /// 按 [`ResourceId`] 查询逻辑资源名称。
    #[must_use]
    pub fn resource_name(&self, resource: ResourceId) -> Option<&str> {
        self.resources
            .get(resource.0 as usize)
            .map(|r| r.name.as_str())
    }

    /// 按 [`PassId`] 查询 Pass 名称。
    #[must_use]
    pub fn pass_name(&self, pass: PassId) -> Option<&str> {
        self.passes.get(pass.0 as usize).map(|p| p.name.as_str())
    }

    /// 按 [`PassId`] 查询 Pass 执行类型（Graphics / Compute）。
    #[must_use]
    pub fn pass_kind(&self, pass: PassId) -> PassKind {
        self.passes
            .get(pass.0 as usize)
            .map_or(PassKind::Graphics, |p| p.kind)
    }

    /// 按 [`ResourceId`] 查询画布解析规格（旧版裸图像资源返回 `None`）。
    #[must_use]
    pub fn canvas_spec(&self, resource: ResourceId) -> Option<&CanvasResourceSpec> {
        self.resources
            .get(resource.0 as usize)
            .and_then(|r| r.canvas_spec.as_ref())
    }

    /// 按 [`CanvasId`] 查询当前帧对应的逻辑 [`ResourceId`]。
    #[must_use]
    pub fn canvas_resource_id(&self, canvas: CanvasId) -> Option<ResourceId> {
        self.canvas_to_resource.get(&canvas).copied()
    }

    /// 按 [`CanvasId`] 查询跨帧 `History` 画布上一帧对应的伴生逻辑 [`ResourceId`]。
    #[must_use]
    pub fn history_prev_resource_id(&self, canvas: CanvasId) -> Option<ResourceId> {
        self.history_prev_to_resource.get(&canvas).copied()
    }

    /// 查询活跃瞬态资源分配到的物理别名槽位编号（导入/历史/被剔除资源返回 `None`）。
    #[must_use]
    pub fn alias_slot_of(&self, resource: ResourceId) -> Option<u32> {
        self.res_alias_slot
            .get(resource.0 as usize)
            .copied()
            .flatten()
    }

    /// 查询资源在活跃执行序列中的生命周期闭区间 `(first_pass, last_pass)`（未参与执行返回 `None`）。
    #[must_use]
    pub fn resource_lifetime(&self, resource: ResourceId) -> Option<(u32, u32)> {
        let idx = resource.0 as usize;
        let first = self.res_first_pass.get(idx).copied().flatten()?;
        let last = self.res_last_pass.get(idx).copied().flatten()?;
        Some((first, last))
    }

    /// 判断指定资源是否与其它瞬态资源共享了同一物理别名槽位。
    #[must_use]
    pub fn is_resource_aliased(&self, resource: ResourceId) -> bool {
        self.res_aliased
            .get(resource.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    /// 画风中立地自动枚举当前已编译 [`StrategyFramePlan`] 中所有活跃 Pass 产出的可检视中间画布列表，
    /// 按拓扑执行顺序输出，严禁硬编码任何 PBR Pass 名称。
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

    /// 查询资源在所有活跃 Pass 执行完毕后的最终语义状态。
    #[must_use]
    pub fn final_state_of(&self, resource: ResourceId) -> ResourceState {
        self.res_final_state
            .get(resource.0 as usize)
            .copied()
            .unwrap_or(ResourceState::Undefined)
    }

    /// 判断指定资源在活跃执行路径中是否被至少一个 Pass 引用。
    #[must_use]
    pub fn is_resource_used_in_execution(&self, resource: ResourceId) -> bool {
        self.res_first_pass
            .get(resource.0 as usize)
            .copied()
            .flatten()
            .is_some()
    }

    /// 判断指定资源在活跃执行路径中是否被至少一个 Pass 写入。
    #[must_use]
    pub fn is_resource_written_in_execution(&self, resource: ResourceId) -> bool {
        self.res_written
            .get(resource.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    /// 返回按拓扑序排列的活跃 Pass 句柄切片。
    #[must_use]
    pub fn execution_order(&self) -> &[PassId] {
        &self.execution_order
    }

    /// 返回按拓扑序排列的活跃 Pass 名称列表。
    #[must_use]
    pub fn executed_pass_names(&self) -> Vec<&str> {
        self.execution_order
            .iter()
            .map(|id| self.passes[id.0 as usize].name.as_str())
            .collect()
    }

    /// 判断指定 Pass 在编译后是否处于活跃执行状态（未被死 Pass 剔除）。
    #[must_use]
    pub fn is_pass_executed(&self, pass: PassId) -> bool {
        self.exec_pos_of_pass
            .get(pass.0 as usize)
            .copied()
            .flatten()
            .is_some()
    }

    /// 判断指定逻辑资源是否声明为外部宿主托管布局转换。
    #[must_use]
    pub fn is_resource_externally_managed(&self, resource: ResourceId) -> bool {
        self.resources
            .get(resource.0 as usize)
            .is_some_and(|r| r.external_barriers)
    }

    /// 查询指定 Pass 执行前需要插入的编译期 Barrier 列表。
    #[must_use]
    pub fn barriers_for_pass(&self, pass: PassId) -> &[PlannedBarrier] {
        self.pass_barriers
            .get(pass.0 as usize)
            .map_or(&[], Vec::as_slice)
    }

    /// 将指定 Pass 的编译期 Barrier 解析为物理 [`ImageBarrierDesc`] 列表。
    ///
    /// 若任一图内托管资源的计划屏障缺失绑定或绑定了 `vk::Image::null()`，
    /// 返回 [`RenderGraphError::MissingImageBinding`] 而非静默跳过。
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

    /// 将指定 Pass 的所有图内托管编译期 Barrier 合批提交至命令缓冲；
    /// 若缺失有效物理 `vk::Image` 绑定则返回 [`RenderGraphError::MissingImageBinding`]。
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

    /// 按拓扑执行顺序一次性驱动全部活跃 Pass：自动提交 Barrier 并记录各 Pass 统计。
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

    /// 汇总编译期图拓扑与运行期各 Pass 录制统计，生成纯数据可序列化的 [`RenderDiagnosticsSnapshot`]。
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

/// 将 `PassDesc` 中的 [`PassResourceAccess`] 结合 Pass 类型与画布规格映射为 `(ResourceId, ResourceState, is_write)`。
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

/// 使用 Tarjan 强连通分量算法提取真正位于有向环路中的节点索引（按声明序升序返回），
/// 避免把仅位于环路下游或双环桥接路径上的非环节点混入报错列表。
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

        // 故意逆序声明 Tonemap -> PBR -> Shadow，验证自动拓扑排序仍输出 Shadow -> PBR -> Tonemap。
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

        // 故意逆序声明 Composite -> Compute History -> GBuffer Graphics，验证拓扑排序与混排屏障。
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

        // 验证 Compute Pass 对 Graphics MRT 产出的自动 Synchronization2 屏障与 History 上一帧屏障。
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

        // 验证不相交瞬态画布 gbuffer_albedo [0,1] 与 output_color [2,2]（同为 Rgba8Unorm 128x64）共享物理别名槽位。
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

        // 1. Graphics <-> Compute 环路必须报确定性 CycleDetected。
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

        // 2. 同 Pass 内对同一画布冲突读写必须报 ConflictingResourceAccess。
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

        // 3. 未初始化读取（Undefined -> StorageRead / StorageReadWrite）必须报 InvalidStateTransition。
        let (mut uninit, a, _) = make_base_plan();
        uninit.add_pass(PassDesc {
            name: "read_uninit".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![PassResourceBinding {
                canvas: a,
                access: PassResourceAccess::StorageReadWrite,
            }],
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

        // 4. Compute Pass 尝试声明 ColorAttachmentWrite 必须报 PassKindAccessMismatch。
        let (mut mismatch, a, _) = make_base_plan();
        mismatch.add_pass(PassDesc {
            name: "compute_with_color_att".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![PassResourceBinding {
                canvas: a,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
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

        // 模拟帧 1 未写 curr，但回写了 prev 终态 FragmentShaderRead 后，帧 2 再次只读不应产生过期的 GENERAL -> SHADER_READ 屏障。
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
}
