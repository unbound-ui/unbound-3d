//! 轻量单线程声明式 Render Graph（`Declare -> Compile -> Execute`）。
//!
//! 负责将固定顺序的硬编码渲染录制拆解为显式 Pass 与资源读写依赖图：
//! - 声明阶段（[`RenderGraphBuilder`]）：注册导入/临时图像资源与各 Pass 读写关系；
//! - 编译阶段（[`CompiledRenderGraph`]）：执行依赖图构建、确定性 Kahn 拓扑排序、
//!   环检测报错、死 Pass 剔除、资源状态转换合法性校验、`Synchronization2` Barrier 规划
//!   与临时资源生命周期/别名分析；
//! - 执行阶段：按拓扑序自动合批插入 Vulkan 1.3 Barrier、执行 Pass 回调并汇总生成
//!   [`RenderDiagnosticsSnapshot`]。

use std::collections::{BTreeSet, VecDeque};
use std::fmt;

use ash::vk;

use crate::diagnostics::{
    CullingDiagnostics, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
    RenderResourceDiagnostics,
};
use crate::error::RenderResult;
use crate::vk_helpers::{ImageBarrierDesc, cmd_transition_images};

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
    /// 深度附件写入状态（`DEPTH_ATTACHMENT_OPTIMAL`）。
    DepthAttachmentWrite,
    /// 颜色附件写入状态（`COLOR_ATTACHMENT_OPTIMAL`）。
    ColorAttachmentWrite,
    /// 片元着色器只读采样状态（`SHADER_READ_ONLY_OPTIMAL`）。
    FragmentShaderRead,
    /// 传输拷贝源只读状态（`TRANSFER_SRC_OPTIMAL`）。
    TransferSrc,
    /// 呈现只读状态（`PRESENT_SRC_KHR`）。
    Present,
}

impl ResourceState {
    /// 判断该状态是否属于写入访问。
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(
            self,
            Self::DepthAttachmentWrite | Self::ColorAttachmentWrite
        )
    }

    /// 转换为 Vulkan 1.3 `Synchronization2` 对应的 `(layout, stage_mask, access_mask)`。
    #[must_use]
    pub const fn to_vk_sync(
        self,
    ) -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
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
            Self::TransferSrc => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::PipelineStageFlags2::COPY,
                vk::AccessFlags2::TRANSFER_READ,
            ),
            Self::Present => (
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                vk::AccessFlags2::NONE,
            ),
        }
    }
}

/// Render Graph 编译期校验错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderGraphError {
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
}

impl fmt::Display for RenderGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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
    accesses: Vec<ResourceAccess>,
    side_effect: bool,
}

/// 编译期规划出的单条图像状态转换屏障。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedBarrier {
    /// 目标逻辑资源句柄。
    pub resource: ResourceId,
    /// 图像子资源方面（颜色或深度）。
    pub aspect: vk::ImageAspectFlags,
    /// 转换前语义状态。
    pub old_state: ResourceState,
    /// 转换后语义状态。
    pub new_state: ResourceState,
}

impl PlannedBarrier {
    /// 结合具体 `vk::Image` 生成可直接提交至 `cmd_transition_images` 的 Vulkan 1.3 Barrier 描述。
    #[must_use]
    pub const fn to_image_barrier_desc(self, image: vk::Image) -> ImageBarrierDesc {
        let (old_layout, base_src_stage, src_access) = self.old_state.to_vk_sync();
        let (new_layout, dst_stage, dst_access) = self.new_state.to_vk_sync();
        let src_stage = match (self.old_state, self.new_state) {
            (ResourceState::Undefined, ResourceState::DepthAttachmentWrite) => {
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                        | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw()
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw(),
                )
            }
            (ResourceState::Undefined, ResourceState::ColorAttachmentWrite) => {
                vk::PipelineStageFlags2::from_raw(
                    vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw()
                        | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw(),
                )
            }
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
            mip_levels: 1,
            array_layers: 1,
        }
    }
}

/// 声明式单线程 Render Graph 构建器。
#[derive(Debug, Default)]
pub struct RenderGraphBuilder {
    resources: Vec<ResourceDecl>,
    passes: Vec<PassDecl>,
}

impl RenderGraphBuilder {
    /// 创建空的 Render Graph 构建器。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 导入外部或持久图像资源，并指定帧初语义状态。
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
        });
        id
    }

    /// 开始声明一个新的渲染 Pass 节点。
    pub fn add_pass(&mut self, name: impl Into<String>) -> PassBuilder<'_> {
        PassBuilder {
            graph: self,
            decl: PassDecl {
                name: name.into(),
                accesses: Vec::new(),
                side_effect: false,
            },
        }
    }

    /// 执行编译：依赖建图、确定性拓扑排序、环检测、死 Pass 剔除、状态转换校验与 Barrier 规划。
    pub fn compile(self) -> Result<CompiledRenderGraph, RenderGraphError> {
        let pass_count = self.passes.len();
        let res_count = self.resources.len();

        // 1. 基础声明合法性校验（空名、重名、越界 ResourceId、单 Pass 内状态冲突）。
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
            let cycle_passes: Vec<String> = in_degree
                .iter()
                .enumerate()
                .filter_map(|(idx, &deg)| (deg > 0).then(|| self.passes[idx].name.clone()))
                .collect();
            return Err(RenderGraphError::CycleDetected {
                passes: cycle_passes,
            });
        }

        // 4. 死 Pass 剔除：从所有标记 side_effect 的根输出 Pass 沿反向依赖边 BFS 标记活跃节点。
        let mut active = vec![false; pass_count];
        let mut queue = VecDeque::new();
        for (idx, pass) in self.passes.iter().enumerate() {
            if pass.side_effect {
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

                // 严禁读取从未初始化且初始状态为 Undefined 的资源。
                if !acc.is_write && prev_state == ResourceState::Undefined {
                    return Err(RenderGraphError::InvalidStateTransition {
                        pass: pass.name.clone(),
                        resource: res_decl.name.clone(),
                        from: prev_state,
                        to: acc.state,
                    });
                }

                // 当布局或写后读/写后写同步需求发生变化时生成屏障。
                if prev_state != acc.state || (prev_state.is_write() && acc.is_write) {
                    pass_barriers[pass_idx].push(PlannedBarrier {
                        resource: acc.resource,
                        aspect: res_decl.aspect,
                        old_state: prev_state,
                        new_state: acc.state,
                    });
                }
                current_states[res_idx] = acc.state;

                if res_first_pass[res_idx].is_none() {
                    res_first_pass[res_idx] = Some(exec_idx);
                }
                res_last_pass[res_idx] = Some(exec_idx);
            }
        }

        // 6. 临时资源生命周期不相交别名（aliasing）分析。
        let mut res_aliased = vec![false; res_count];
        for i in 0..res_count {
            if self.resources[i].imported {
                continue;
            }
            let (Some(first_a), Some(last_a)) = (res_first_pass[i], res_last_pass[i]) else {
                continue;
            };
            for j in (i + 1)..res_count {
                if self.resources[j].imported
                    || self.resources[i].aspect != self.resources[j].aspect
                {
                    continue;
                }
                let (Some(first_b), Some(last_b)) = (res_first_pass[j], res_last_pass[j]) else {
                    continue;
                };
                if last_a < first_b || last_b < first_a {
                    res_aliased[i] = true;
                    res_aliased[j] = true;
                }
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
}

impl CompiledRenderGraph {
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

    /// 查询指定 Pass 执行前需要插入的编译期 Barrier 列表。
    #[must_use]
    pub fn barriers_for_pass(&self, pass: PassId) -> &[PlannedBarrier] {
        self.pass_barriers
            .get(pass.0 as usize)
            .map_or(&[], Vec::as_slice)
    }

    /// 将指定 Pass 关联且已绑定物理 `vk::Image` 的所有编译期 Barrier 合批提交至命令缓冲。
    pub fn emit_barriers_for_pass(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        pass: PassId,
        bindings: &[(ResourceId, vk::Image)],
    ) {
        let planned = self.barriers_for_pass(pass);
        if planned.is_empty() {
            return;
        }
        let mut descs = Vec::with_capacity(planned.len());
        for barrier in planned {
            if let Some(&(_, image)) = bindings.iter().find(|(id, _)| *id == barrier.resource)
                && image != vk::Image::null()
            {
                descs.push(barrier.to_image_barrier_desc(image));
            }
        }
        if !descs.is_empty() {
            cmd_transition_images(device, cmd, &descs);
        }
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
            self.emit_barriers_for_pass(device, cmd, pass_id, bindings);
            let name = self.passes[pass_id.0 as usize].name.as_str();
            let stats = record_pass(pass_id, name)?;
            results.push((pass_id, stats));
        }
        Ok(results)
    }

    /// 汇总编译期图拓扑与运行期各 Pass 录制统计，生成纯数据可序列化的 [`RenderDiagnosticsSnapshot`]。
    #[allow(clippy::too_many_arguments)]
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

#[cfg(test)]
mod tests {
    use ash::vk;

    use crate::diagnostics::{CullingDiagnostics, RenderPassStatus};
    use crate::render_graph::{
        PassExecutionStats, PlannedBarrier, RenderGraphBuilder, RenderGraphError, ResourceId,
        ResourceState,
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

        // 验证编译期自动生成的 Barrier 状态转换链。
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
        let out = builder.import_image(
            "out",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );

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
        let out = builder.import_image(
            "out",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );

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
        // tmp_a 生命周期 [0, 1]，tmp_b 生命周期 [2, 2]，严格不相交应标记为可别名复用。
        assert_eq!(snap.find_resource("tmp_a").map(|r| r.aliased), Some(true));
        assert_eq!(snap.find_resource("tmp_b").map(|r| r.aliased), Some(true));
        assert_eq!(snap.find_resource("dead_rt").map(|r| r.culled), Some(true));
    }
}
