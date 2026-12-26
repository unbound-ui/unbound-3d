//! `RenderGraph` GPU 执行器：自动驱动瞬态画布分配与别名复用、跨帧 `History` Ping-Pong、
//! `Synchronization2` 同步屏障以及 Graphics（Dynamic Rendering MRT + Depth/Stencil）与 Compute 混排。

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use ash::vk;

use crate::contract::pass_desc::{
    CanvasDimension, CanvasFormat, CanvasId, CanvasLifetime, HistoryResetReason, LoadOp, PassDesc,
    PassKind, PassResourceAccess, StoreOp,
};
use crate::contract::strategy::StrategyFramePlan;
use crate::diagnostics::{CullingDiagnostics, RenderDiagnosticsSnapshot};
use crate::error::{RenderError, RenderResult};
use crate::render_graph::canvas_pool::{
    CanvasPool, CanvasResourceSpec, ResolvedCanvas, TransientSlotKey, canvas_usage_to_vk,
};
use crate::render_graph::capture::{
    CapturedFrameReport, PassCaptureTarget, PendingCaptureReadback, canvas_capture_format_info,
};
use crate::render_graph::inspection::{
    DebugInspectBlitRenderer, InspectablePassEntry, PassInspectionTarget,
    is_canvas_live_inspectable,
};
use crate::render_graph::{
    CompiledRenderGraph, PassExecutionStats, PassId, RenderGraphError, ResourceId, ResourceState,
};
use crate::vk_helpers::{
    DeviceContext, GpuBuffer, ImageBarrierDesc, cmd_transition_image, cmd_transition_images,
    submit_one_time,
};

/// 传递给单个 Pass 录制回调的只读执行上下文。
pub struct PassExecutionContext<'a> {
    /// Vulkan 1.3 逻辑设备引用。
    pub device: &'a ash::Device,
    /// 当前正在录制的命令缓冲。
    pub cmd: vk::CommandBuffer,
    /// 当前 Pass 句柄。
    pub pass_id: PassId,
    /// 当前 Pass 唯一名称。
    pub pass_name: &'a str,
    /// 当前 Pass 类型（Graphics 或 Compute）。
    pub pass_kind: PassKind,
    /// 对应的声明式 [`PassDesc`]（若通过 `StrategyFramePlan` 编译则始终为 `Some`）。
    pub pass_desc: Option<&'a PassDesc>,
    /// 本帧视口像素尺寸 `(width, height)`。
    pub viewport_extent: (u32, u32),
    canvas_map: &'a BTreeMap<CanvasId, ResolvedCanvas>,
    history_prev_map: &'a BTreeMap<CanvasId, ResolvedCanvas>,
    resource_map: &'a BTreeMap<ResourceId, ResolvedCanvas>,
    /// Single-mip image views keyed by `(CanvasId, mip_level)` for multi-mip StorageImage bindings.
    canvas_mip_views: &'a BTreeMap<(CanvasId, u32), vk::ImageView>,
}

impl PassExecutionContext<'_> {
    /// 按 [`CanvasId`] 查询当前帧解析后的物理画布句柄（含瞬态别名画布与 `History` 当前写入槽位）。
    #[must_use]
    pub fn canvas(&self, id: CanvasId) -> Option<ResolvedCanvas> {
        self.canvas_map.get(&id).copied()
    }

    /// Look up a single-mip `vk::ImageView` (`level_count == 1`) for the given canvas and mip level.
    #[must_use]
    pub fn canvas_mip_view(&self, id: CanvasId, mip_level: u32) -> Option<vk::ImageView> {
        if let Some(&view) = self.canvas_mip_views.get(&(id, mip_level)) {
            return Some(view);
        }
        if mip_level == 0 {
            return self
                .canvas_map
                .get(&id)
                .filter(|resolved| resolved.mip_levels <= 1)
                .map(|resolved| resolved.view);
        }
        None
    }

    /// 按 [`CanvasId`] 查询跨帧 `History` 画布上一帧的物理只读槽位句柄。
    #[must_use]
    pub fn history_previous(&self, id: CanvasId) -> Option<ResolvedCanvas> {
        self.history_prev_map.get(&id).copied()
    }

    /// 按 [`ResourceId`] 查询任意图内逻辑资源对应的物理画布句柄。
    #[must_use]
    pub fn resource_canvas(&self, id: ResourceId) -> Option<ResolvedCanvas> {
        self.resource_map.get(&id).copied()
    }
}

/// 通用 `RenderGraph` GPU 执行器。
///
/// 持有 [`CanvasPool`] 并在多帧之间维护跨帧 `History` 双缓冲状态机与视口缩放重建逻辑。
pub struct RenderGraphExecutor {
    ctx: DeviceContext,
    canvas_pool: CanvasPool,
    last_diagnostics: RenderDiagnosticsSnapshot,
    frame_count: u64,
    active_inspection: Option<PassInspectionTarget>,
    inspect_blit: Option<DebugInspectBlitRenderer>,
}

impl RenderGraphExecutor {
    /// 基于已有 Vulkan 1.3 [`DeviceContext`] 创建 `RenderGraph` 执行器。
    #[must_use]
    pub fn new(ctx: DeviceContext) -> Self {
        Self {
            ctx,
            canvas_pool: CanvasPool::new(),
            last_diagnostics: RenderDiagnosticsSnapshot::default(),
            frame_count: 0,
            active_inspection: None,
            inspect_blit: None,
        }
    }

    /// 配置或关闭中间 Pass 零回读实时检视目标（`None` 恢复正常主输出且零像素漂移）。
    pub fn set_active_inspection(
        &mut self,
        target: Option<PassInspectionTarget>,
    ) -> RenderResult<()> {
        if let Some(ref spec) = target {
            spec.validate()?;
        }
        self.active_inspection = target;
        Ok(())
    }

    /// 返回当前激活的实时检视目标配置。
    #[must_use]
    pub const fn active_inspection(&self) -> Option<&PassInspectionTarget> {
        self.active_inspection.as_ref()
    }

    /// 清除当前实时检视目标，恢复正常主输出路径。
    pub fn clear_active_inspection(&mut self) {
        self.active_inspection = None;
    }

    /// 画风中立地枚举指定 [`StrategyFramePlan`] 中所有活跃 Pass 的可检视中间画布列表。
    pub fn list_inspectable_passes(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Vec<InspectablePassEntry>, RenderGraphError> {
        let compiled = self.compile_plan(plan, viewport_width, viewport_height)?;
        Ok(compiled.enumerate_inspectable_passes(plan))
    }

    /// 返回最近一帧执行产出的确定性 [`RenderDiagnosticsSnapshot`]。
    #[must_use]
    pub const fn diagnostics_snapshot(&self) -> &RenderDiagnosticsSnapshot {
        &self.last_diagnostics
    }

    /// 返回当前由执行器画布池持有的总 GPU 显存字节数（别名复用槽位仅计一次）。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.canvas_pool.vram_bytes()
    }

    /// 返回当前池中实际分配的瞬态物理槽位数量。
    #[must_use]
    pub fn transient_slot_count(&self) -> usize {
        self.canvas_pool.transient_slot_count()
    }

    /// 返回当前池中维护的跨帧 `History` 画布对数量。
    #[must_use]
    pub fn history_pair_count(&self) -> usize {
        self.canvas_pool.history_pair_count()
    }

    /// 返回累计成功执行的帧数。
    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// 显式使跨帧历史画布失效（拉低 `is_history_valid()` 并记录失效原因）。
    pub fn invalidate_history(&mut self, reason: HistoryResetReason) {
        self.canvas_pool.invalidate_history(reason);
    }

    /// 返回当前帧跨帧历史画布是否有效。
    #[must_use]
    pub const fn is_history_valid(&self) -> bool {
        self.canvas_pool.is_history_valid()
    }

    /// 返回当前待清除的历史失效原因位标志。
    #[must_use]
    pub const fn pending_history_reset_reason(&self) -> HistoryResetReason {
        self.canvas_pool.pending_history_reset_reason()
    }

    /// 返回底层 [`CanvasPool`] 只读引用（供外部查询逐 Mip 视图或历史状态）。
    #[must_use]
    pub const fn canvas_pool(&self) -> &CanvasPool {
        &self.canvas_pool
    }

    /// 返回底层 [`CanvasPool`] 可变引用。
    #[must_use]
    pub fn canvas_pool_mut(&mut self) -> &mut CanvasPool {
        &mut self.canvas_pool
    }

    /// 纯 CPU 编译指定 [`StrategyFramePlan`]（自动注入当前池中已有 `History` 画布的上一帧语义状态）。
    pub fn compile_plan(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<CompiledRenderGraph, RenderGraphError> {
        self.compile_plan_with_inspection(plan, viewport_width, viewport_height, None)
    }

    /// 纯 CPU 编译指定 [`StrategyFramePlan`]，并在指定了实时检视画布时强制延长其瞬态生命周期至帧尾。
    pub fn compile_plan_with_inspection(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        inspected_canvas: Option<CanvasId>,
    ) -> Result<CompiledRenderGraph, RenderGraphError> {
        let history_states = self.canvas_pool.history_prev_states();
        CompiledRenderGraph::from_strategy_plan_with_inspection(
            plan,
            viewport_width,
            viewport_height,
            &history_states,
            inspected_canvas,
        )
    }

    /// 编译并执行一整帧 [`StrategyFramePlan`]：
    /// 1. 自动按视口尺寸分配/重建瞬态画布（含别名复用）与跨帧 `History` 双缓冲；
    /// 2. 对首帧或重建后的 `History` 上一帧槽位自动清零；
    /// 3. 按拓扑顺序发射 `Synchronization2` 图像屏障；
    /// 4. 对含附件的 Graphics Pass 自动开启/结束 Vulkan 1.3 Dynamic Rendering（支持 MRT 与 Depth+Stencil），
    ///    对 Compute Pass 直接录制调度命令；
    /// 5. 回写本帧只读 `History` 上一帧槽位终态、翻转本帧写入过的 `History` Ping-Pong 槽位，
    ///    并返回确定性 [`RenderDiagnosticsSnapshot`]。
    ///
    /// # 同步前提
    /// 当触发视口缩放重建或策略切换时，内部会立即释放不再兼容或不再活跃的旧画布显存；
    /// 调用方须保证引用本执行器画布池的上一帧 GPU 命令缓冲已完成执行（如已等待 Fence 或 `device_wait_idle`）。
    pub fn execute_plan<F>(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        record_pass: F,
    ) -> RenderResult<RenderDiagnosticsSnapshot>
    where
        F: FnMut(&mut PassExecutionContext<'_>) -> RenderResult<PassExecutionStats>,
    {
        let (snapshot, _pending) = self.execute_plan_with_captures(
            cmd,
            plan,
            viewport_width,
            viewport_height,
            external_bindings,
            &[],
            record_pass,
        )?;
        Ok(snapshot)
    }

    /// 编译、执行一整帧 [`StrategyFramePlan`] 并在命令缓冲提交完成后同步回读所有请求的中间 Pass 输出画布，
    /// 返回包含确定性 [`RenderDiagnosticsSnapshot`] 与抓图列表的 [`CapturedFrameReport`]。
    #[expect(
        clippy::too_many_arguments,
        reason = "execute_plan_and_capture mirrors execute_plan parameters with explicit capture targets"
    )]
    pub fn execute_plan_and_capture<F>(
        &mut self,
        command_pool: vk::CommandPool,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        captures: &[PassCaptureTarget],
        record_pass: F,
    ) -> RenderResult<CapturedFrameReport>
    where
        F: FnMut(&mut PassExecutionContext<'_>) -> RenderResult<PassExecutionStats>,
    {
        let ctx = self.ctx.clone();
        let mut recorded_snapshot = None;
        let mut pending_readbacks = Vec::new();
        let mut record_pass = Some(record_pass);

        let submit_res = submit_one_time(&ctx, command_pool, |cmd| {
            let cb = record_pass.take().ok_or_else(|| {
                RenderError::InvalidInput(
                    "render graph capture callback already consumed".to_owned(),
                )
            })?;
            let (snapshot, pending) = self.execute_plan_with_captures(
                cmd,
                plan,
                viewport_width,
                viewport_height,
                external_bindings,
                captures,
                cb,
            )?;
            recorded_snapshot = Some(snapshot);
            pending_readbacks = pending;
            Ok(())
        });

        if let Err(err) = submit_res {
            for pending in pending_readbacks {
                pending.destroy(&ctx.device);
            }
            return Err(err);
        }

        let mut captured_canvases = Vec::with_capacity(pending_readbacks.len());
        let mut iter = pending_readbacks.into_iter();
        while let Some(pending) = iter.next() {
            match pending.read_and_destroy(&ctx.device) {
                Ok(canvas) => captured_canvases.push(canvas),
                Err(err) => {
                    for rest in iter {
                        rest.destroy(&ctx.device);
                    }
                    return Err(err);
                }
            }
        }

        Ok(CapturedFrameReport {
            diagnostics: recorded_snapshot.unwrap_or_default(),
            captures: captured_canvases,
        })
    }

    /// 编译并执行一整帧 [`StrategyFramePlan`]，并在命令缓冲中为请求的任意命名中间 Pass
    /// 录制离屏抓图拷贝（`Synchronization2` 屏障 -> `vkCmdCopyImageToBuffer` -> 恢复原写入终态）。
    ///
    /// 调用方须在提交命令缓冲并等待 GPU 完成后，逐个调用 [`PendingCaptureReadback::read_and_destroy`]
    /// 取回像素字节并释放 staging 缓冲；或直接使用 [`Self::execute_plan_and_capture`]。
    #[expect(clippy::too_many_arguments)]
    pub fn execute_plan_with_captures<F>(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        captures: &[PassCaptureTarget],
        mut record_pass: F,
    ) -> RenderResult<(RenderDiagnosticsSnapshot, Vec<PendingCaptureReadback>)>
    where
        F: FnMut(&mut PassExecutionContext<'_>) -> RenderResult<PassExecutionStats>,
    {
        if viewport_width == 0 || viewport_height == 0 {
            return Err(RenderError::InvalidInput(format!(
                "render graph viewport dimensions must be non-zero, got {viewport_width}x{viewport_height}"
            )));
        }

        let frame_start = Instant::now();
        plan.validate()?;
        let planned_captures = resolve_capture_targets(plan, captures)?;
        let captured_canvas_ids: BTreeSet<CanvasId> =
            planned_captures.iter().map(|c| c.canvas_id).collect();
        let planned_inspection = self
            .active_inspection
            .as_ref()
            .map(|target| resolve_inspection_target(plan, target))
            .transpose()?;
        let inspected_canvas_id = planned_inspection.as_ref().map(|p| p.canvas_id);

        self.canvas_pool
            .sync_viewport(viewport_width, viewport_height);

        let external_map: BTreeMap<CanvasId, ResolvedCanvas> =
            external_bindings.iter().copied().collect();

        // 1. 先同步所有跨帧 History 画布（若视口缩放导致尺寸变化则重建并重置为未初始化态），
        //    并回收策略中已移除的旧 History 显存，确保后续 compile_plan 读取到的 history_prev_states 严格一致。
        let mut history_resolved: BTreeMap<CanvasId, (ResolvedCanvas, ResolvedCanvas)> =
            BTreeMap::new();
        let mut active_history_names: Vec<&str> = Vec::new();
        for (idx, desc) in plan.canvases.iter().enumerate() {
            let canvas_id = CanvasId::new(idx as u32);
            if desc.lifetime != CanvasLifetime::History || external_map.contains_key(&canvas_id) {
                continue;
            }
            active_history_names.push(desc.name.as_str());
            let spec = CanvasResourceSpec::from_desc(
                canvas_id,
                desc.clone(),
                viewport_width,
                viewport_height,
                false,
            );
            let key = spec.alias_compatibility_key();
            let mut usage = canvas_usage_to_vk(desc.usage);
            if captured_canvas_ids.contains(&canvas_id) {
                usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            if inspected_canvas_id == Some(canvas_id) {
                usage |= vk::ImageUsageFlags::SAMPLED;
                if canvas_id == plan.output_canvas {
                    usage |= vk::ImageUsageFlags::TRANSFER_SRC;
                }
            }
            if planned_inspection.is_some() && canvas_id == plan.output_canvas {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
            let pair = self
                .canvas_pool
                .ensure_history_canvas(&self.ctx, &desc.name, key, usage)?;
            history_resolved.insert(canvas_id, pair);
        }
        self.canvas_pool
            .retain_history_pairs(&self.ctx.device, &active_history_names);

        // 2. 基于最新 History 状态编译 RenderGraph（拓扑排序、环检测、冲突校验、死 Pass 剔除、别名规划与实时检视生命周期保护）。
        let compiled = self.compile_plan_with_inspection(
            plan,
            viewport_width,
            viewport_height,
            inspected_canvas_id,
        )?;
        if let Some(ref insp) = planned_inspection
            && !compiled.is_pass_executed(insp.pass_id)
        {
            return Err(RenderError::InvalidInput(format!(
                "cannot inspect pass '{}' because it was culled by dead-pass elimination",
                insp.pass_name
            )));
        }

        // 2.5 校验所有被请求抓图的 Pass 均实际进入执行队列（严禁对已死 Pass 剔除的节点静默返回空图）。
        let mut captures_by_pass: BTreeMap<PassId, Vec<ResolvedCapturePlan>> = BTreeMap::new();
        for cap in planned_captures {
            if !compiled.is_pass_executed(cap.pass_id) {
                return Err(RenderError::InvalidInput(format!(
                    "cannot capture pass '{}' because it was culled by dead-pass elimination",
                    cap.pass_name
                )));
            }
            captures_by_pass.entry(cap.pass_id).or_default().push(cap);
        }

        // 3. 聚合每个活跃瞬态别名槽位的物理键与合并用途掩码，并按槽位分配/复用物理图像。
        let mut slot_specs: BTreeMap<u32, (TransientSlotKey, vk::ImageUsageFlags)> =
            BTreeMap::new();
        for res_idx in 0..compiled.resource_count() {
            let res_id = ResourceId(res_idx as u32);
            let Some(spec) = compiled.canvas_spec(res_id) else {
                continue;
            };
            if spec.is_history || spec.is_history_prev || external_map.contains_key(&spec.canvas_id)
            {
                continue;
            }
            let Some(slot_id) = compiled.alias_slot_of(res_id) else {
                continue;
            };
            let key = spec.alias_compatibility_key();
            let mut usage = canvas_usage_to_vk(spec.desc.usage);
            if captured_canvas_ids.contains(&spec.canvas_id) {
                usage |= vk::ImageUsageFlags::TRANSFER_SRC;
            }
            if inspected_canvas_id == Some(spec.canvas_id) {
                usage |= vk::ImageUsageFlags::SAMPLED;
                if spec.canvas_id == plan.output_canvas {
                    usage |= vk::ImageUsageFlags::TRANSFER_SRC;
                }
            }
            if planned_inspection.is_some() && spec.canvas_id == plan.output_canvas {
                usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
            }
            slot_specs
                .entry(slot_id)
                .and_modify(|(_, acc_usage)| *acc_usage |= usage)
                .or_insert((key, usage));
        }

        let mut active_slot_ids = Vec::with_capacity(slot_specs.len());
        let mut slot_resolved: BTreeMap<u32, ResolvedCanvas> = BTreeMap::new();
        for (slot_id, (key, usage)) in slot_specs {
            let resolved = self
                .canvas_pool
                .ensure_transient_slot(&self.ctx, slot_id, key, usage)?;
            active_slot_ids.push(slot_id);
            slot_resolved.insert(slot_id, resolved);
        }
        self.canvas_pool
            .retain_transient_slots(&self.ctx.device, &active_slot_ids);

        // 4. 构建逻辑 ResourceId / CanvasId 到物理 ResolvedCanvas 的映射，并对未初始化的 History prev 槽位清零。
        let mut resource_map: BTreeMap<ResourceId, ResolvedCanvas> = BTreeMap::new();
        let mut canvas_map: BTreeMap<CanvasId, ResolvedCanvas> = BTreeMap::new();
        let mut history_prev_map: BTreeMap<CanvasId, ResolvedCanvas> = BTreeMap::new();
        let mut canvas_mip_views: BTreeMap<(CanvasId, u32), vk::ImageView> = BTreeMap::new();

        for res_idx in 0..compiled.resource_count() {
            let res_id = ResourceId(res_idx as u32);
            let Some(spec) = compiled.canvas_spec(res_id) else {
                continue;
            };
            if let Some(&ext) = external_map.get(&spec.canvas_id) {
                resource_map.insert(res_id, ext);
                if spec.is_history_prev {
                    history_prev_map.insert(spec.canvas_id, ext);
                } else {
                    canvas_map.insert(spec.canvas_id, ext);
                }
                continue;
            }
            if spec.is_history {
                if let Some(&(curr, prev)) = history_resolved.get(&spec.canvas_id) {
                    if spec.is_history_prev {
                        if compiled.is_resource_used_in_execution(res_id) {
                            self.canvas_pool.ensure_history_previous_initialized(
                                &self.ctx.device,
                                cmd,
                                &spec.desc.name,
                            )?;
                        }
                        resource_map.insert(res_id, prev);
                        history_prev_map.insert(spec.canvas_id, prev);
                    } else {
                        resource_map.insert(res_id, curr);
                        canvas_map.insert(spec.canvas_id, curr);
                        if curr.mip_levels > 1 {
                            for mip in 0..curr.mip_levels {
                                if let Some(view) = self
                                    .canvas_pool
                                    .history_current_mip_view(&spec.desc.name, mip)
                                {
                                    canvas_mip_views.insert((spec.canvas_id, mip), view);
                                }
                            }
                        }
                    }
                }
            } else if let Some(slot_id) = compiled.alias_slot_of(res_id)
                && let Some(&resolved) = slot_resolved.get(&slot_id)
            {
                resource_map.insert(res_id, resolved);
                canvas_map.insert(spec.canvas_id, resolved);
                if resolved.mip_levels > 1 {
                    for mip in 0..resolved.mip_levels {
                        if let Some(view) = self.canvas_pool.transient_mip_view(slot_id, mip) {
                            canvas_mip_views.insert((spec.canvas_id, mip), view);
                        }
                    }
                }
            }
        }

        // 5. 按拓扑顺序逐 Pass 发射 Synchronization2 屏障、执行录制回调，并在命中抓图时立即录制回读拷贝。
        let mut pass_stats = Vec::with_capacity(compiled.execution_order().len());
        let mut indexed_pending: Vec<(usize, PendingCaptureReadback)> =
            Vec::with_capacity(captures.len());

        for &pass_id in compiled.execution_order() {
            let planned = compiled.barriers_for_pass(pass_id);
            if !planned.is_empty() {
                let mut barrier_descs: Vec<ImageBarrierDesc> = Vec::with_capacity(planned.len());
                for barrier in planned {
                    let Some(resolved) = resource_map.get(&barrier.resource) else {
                        destroy_indexed_pending(&self.ctx.device, indexed_pending);
                        let pass_name = compiled.pass_name(pass_id).unwrap_or("<unknown>");
                        let res_name = compiled
                            .resource_name(barrier.resource)
                            .unwrap_or("<unknown>");
                        return Err(RenderGraphError::MissingImageBinding {
                            pass: pass_name.to_owned(),
                            resource: res_name.to_owned(),
                        }
                        .into());
                    };
                    if resolved.image == vk::Image::null() {
                        destroy_indexed_pending(&self.ctx.device, indexed_pending);
                        let pass_name = compiled.pass_name(pass_id).unwrap_or("<unknown>");
                        let res_name = compiled
                            .resource_name(barrier.resource)
                            .unwrap_or("<unknown>");
                        return Err(RenderGraphError::MissingImageBinding {
                            pass: pass_name.to_owned(),
                            resource: res_name.to_owned(),
                        }
                        .into());
                    }
                    barrier_descs.push(barrier.to_image_barrier_desc_with_subresource(
                        resolved.image,
                        resolved.mip_levels.max(1),
                        resolved.array_layers,
                    ));
                }
                cmd_transition_images(&self.ctx.device, cmd, &barrier_descs);
            }

            let pass_desc = plan.passes.get(pass_id.0 as usize);
            let pass_kind = compiled.pass_kind(pass_id);
            let pass_name = compiled.pass_name(pass_id).unwrap_or("<unknown>");
            let pass_start = Instant::now();

            let pass_result = if pass_kind == PassKind::Graphics
                && let Some(desc) = pass_desc
                && (!desc.color_attachments.is_empty() || desc.depth_stencil_attachment.is_some())
            {
                match begin_dynamic_rendering_for_pass(
                    &self.ctx.device,
                    cmd,
                    desc,
                    &canvas_map,
                    (viewport_width, viewport_height),
                    inspected_canvas_id,
                ) {
                    Ok(render_extent) => {
                        let mut ctx = PassExecutionContext {
                            device: &self.ctx.device,
                            cmd,
                            pass_id,
                            pass_name,
                            pass_kind,
                            pass_desc: Some(desc),
                            viewport_extent: render_extent,
                            canvas_map: &canvas_map,
                            history_prev_map: &history_prev_map,
                            resource_map: &resource_map,
                            canvas_mip_views: &canvas_mip_views,
                        };
                        let res = record_pass(&mut ctx);
                        unsafe {
                            self.ctx.device.cmd_end_rendering(cmd);
                        }
                        res
                    }
                    Err(err) => Err(err),
                }
            } else {
                let mut ctx = PassExecutionContext {
                    device: &self.ctx.device,
                    cmd,
                    pass_id,
                    pass_name,
                    pass_kind,
                    pass_desc,
                    viewport_extent: (viewport_width, viewport_height),
                    canvas_map: &canvas_map,
                    history_prev_map: &history_prev_map,
                    resource_map: &resource_map,
                    canvas_mip_views: &canvas_mip_views,
                };
                record_pass(&mut ctx)
            };

            let mut stats = match pass_result {
                Ok(stats) => stats,
                Err(err) => {
                    destroy_indexed_pending(&self.ctx.device, indexed_pending);
                    return Err(err);
                }
            };

            if stats.cpu_record_time_us == 0 {
                stats.cpu_record_time_us = pass_start.elapsed().as_micros() as u64;
            }
            pass_stats.push((pass_id, stats));

            // 若当前 Pass 命中中间抓图请求，在 Dynamic Rendering 结束后立即录制离屏拷贝并恢复原写入终态。
            if let Some(pass_caps) = captures_by_pass.get(&pass_id) {
                for cap in pass_caps {
                    match record_intermediate_capture(&self.ctx, cmd, &canvas_map, cap) {
                        Ok(pending) => indexed_pending.push((cap.request_index, pending)),
                        Err(err) => {
                            destroy_indexed_pending(&self.ctx.device, indexed_pending);
                            return Err(err);
                        }
                    }
                }
            }
        }

        // 5.5 若启用了实时中间 Pass 检视，在全部 Pass 执行完毕后执行纯 GPU `debug_inspect_blit`（零 CPU 回读），
        //     将目标中间画布直接可视化输出至 `plan.output_canvas`。
        let mut inspected_final_state_override: Option<(CanvasId, ResourceState)> = None;
        if let Some(ref insp) = planned_inspection {
            let source = match canvas_map.get(&insp.canvas_id).copied() {
                Some(c) => c,
                None => {
                    destroy_indexed_pending(&self.ctx.device, indexed_pending);
                    return Err(RenderError::InvalidInput(format!(
                        "inspection pass '{}' missing resolved canvas '{}'",
                        insp.pass_name, insp.canvas_name
                    )));
                }
            };
            let destination = match canvas_map.get(&plan.output_canvas).copied() {
                Some(c) => c,
                None => {
                    destroy_indexed_pending(&self.ctx.device, indexed_pending);
                    return Err(RenderError::InvalidInput(format!(
                        "inspection output canvas {} not resolved",
                        plan.output_canvas
                    )));
                }
            };
            let source_state = compiled
                .canvas_resource_id(insp.canvas_id)
                .map_or(ResourceState::Undefined, |res_id| {
                    compiled.final_state_of(res_id)
                });
            let dest_state = compiled
                .canvas_resource_id(plan.output_canvas)
                .map_or(ResourceState::Undefined, |res_id| {
                    compiled.final_state_of(res_id)
                });

            if self.inspect_blit.is_none() {
                match DebugInspectBlitRenderer::new(&self.ctx.device) {
                    Ok(renderer) => self.inspect_blit = Some(renderer),
                    Err(err) => {
                        destroy_indexed_pending(&self.ctx.device, indexed_pending);
                        return Err(err);
                    }
                }
            }
            if let Some(ref mut blit) = self.inspect_blit {
                match blit.record_blit(
                    &self.ctx,
                    cmd,
                    source,
                    insp.format,
                    insp.dimension,
                    source_state,
                    destination,
                    dest_state,
                    &insp.target,
                ) {
                    Ok(new_source_state) => {
                        inspected_final_state_override = Some((insp.canvas_id, new_source_state));
                    }
                    Err(err) => {
                        destroy_indexed_pending(&self.ctx.device, indexed_pending);
                        return Err(err);
                    }
                }
            }
        }

        // 6. 先回写本帧只读过的 History 上一帧槽位终态，再翻转本帧写入过的 History Ping-Pong 槽位。
        for res_idx in 0..compiled.resource_count() {
            let res_id = ResourceId(res_idx as u32);
            let Some(spec) = compiled.canvas_spec(res_id) else {
                continue;
            };
            if spec.is_history
                && spec.is_history_prev
                && !external_map.contains_key(&spec.canvas_id)
                && compiled.is_resource_used_in_execution(res_id)
            {
                self.canvas_pool.update_history_previous_state(
                    &spec.desc.name,
                    compiled.final_state_of(res_id),
                );
            }
        }
        for res_idx in 0..compiled.resource_count() {
            let res_id = ResourceId(res_idx as u32);
            let Some(spec) = compiled.canvas_spec(res_id) else {
                continue;
            };
            if spec.is_history
                && !spec.is_history_prev
                && !external_map.contains_key(&spec.canvas_id)
                && compiled.is_resource_written_in_execution(res_id)
            {
                let final_state = match inspected_final_state_override {
                    Some((id, state)) if id == spec.canvas_id => state,
                    _ => compiled.final_state_of(res_id),
                };
                self.canvas_pool
                    .commit_history_frame(&spec.desc.name, final_state);
            }
        }

        // 7. 构建并缓存确定性 RenderDiagnosticsSnapshot，并按原始请求顺序排序待回读抓图列表。
        let max_msaa = plan
            .canvases
            .iter()
            .map(|c| u32::from(c.msaa_samples))
            .max()
            .unwrap_or(1);
        let total_us = frame_start.elapsed().as_micros() as u64;
        let snapshot = compiled.build_diagnostics_snapshot(
            &pass_stats,
            self.canvas_pool.vram_bytes(),
            0,
            Some((viewport_width, viewport_height)),
            Some((viewport_width, viewport_height)),
            max_msaa,
            CullingDiagnostics::default(),
            total_us,
        );
        self.last_diagnostics = snapshot.clone();
        self.frame_count = self.frame_count.saturating_add(1);

        indexed_pending.sort_by_key(|(idx, _)| *idx);
        let ordered_pending = indexed_pending.into_iter().map(|(_, p)| p).collect();
        Ok((snapshot, ordered_pending))
    }

    /// 显式释放执行器画布池与实时检视管线的全部 Vulkan 资源（可幂等重复调用）。
    pub fn destroy(&mut self) {
        if let Some(mut blit) = self.inspect_blit.take() {
            blit.destroy(&self.ctx.device);
        }
        self.canvas_pool.destroy(&self.ctx.device);
    }
}

impl Drop for RenderGraphExecutor {
    fn drop(&mut self) {
        self.destroy();
    }
}

/// 将 [`LoadOp`] 映射为 Vulkan `AttachmentLoadOp`。
fn map_load_op<T>(op: LoadOp<T>) -> vk::AttachmentLoadOp {
    match op {
        LoadOp::Load => vk::AttachmentLoadOp::LOAD,
        LoadOp::Clear(_) => vk::AttachmentLoadOp::CLEAR,
        LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    }
}

/// 将 [`StoreOp`] 映射为 Vulkan `AttachmentStoreOp`。
fn map_store_op(op: StoreOp) -> vk::AttachmentStoreOp {
    match op {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
    }
}

/// 根据 [`PassDesc`] 声明的 MRT 颜色附件与 Depth+Stencil 附件自动开启 Vulkan 1.3 Dynamic Rendering，
/// 并同步设置匹配的 Viewport 与 Scissor。
fn begin_dynamic_rendering_for_pass(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    desc: &PassDesc,
    canvas_map: &BTreeMap<CanvasId, ResolvedCanvas>,
    fallback_extent: (u32, u32),
    force_store_canvas: Option<CanvasId>,
) -> RenderResult<(u32, u32)> {
    let mut render_extent: Option<(u32, u32)> = None;
    let mut color_infos = Vec::with_capacity(desc.color_attachments.len());

    for att in &desc.color_attachments {
        let resolved = canvas_map.get(&att.canvas).copied().ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "graphics pass '{}' missing resolved color attachment {}",
                desc.name, att.canvas
            ))
        })?;
        if render_extent.is_none() {
            render_extent = Some((resolved.extent.0, resolved.extent.1));
        }

        let clear_color = match att.load_op {
            LoadOp::Clear(rgba) => vk::ClearValue {
                color: vk::ClearColorValue { float32: rgba },
            },
            LoadOp::Load | LoadOp::DontCare => vk::ClearValue::default(),
        };

        let effective_store_op = if force_store_canvas == Some(att.canvas) {
            StoreOp::Store
        } else {
            att.store_op
        };
        let mut info = vk::RenderingAttachmentInfo::default()
            .image_view(resolved.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(map_load_op(att.load_op))
            .store_op(map_store_op(effective_store_op))
            .clear_value(clear_color);

        if let Some(resolve_id) = att.resolve_target {
            let resolve_canvas = canvas_map.get(&resolve_id).copied().ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "graphics pass '{}' missing resolved MSAA resolve target {}",
                    desc.name, resolve_id
                ))
            })?;
            info = info
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(resolve_canvas.view)
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        }

        color_infos.push(info);
    }

    let mut depth_info: Option<vk::RenderingAttachmentInfo<'_>> = None;
    let mut stencil_info: Option<vk::RenderingAttachmentInfo<'_>> = None;

    if let Some(ds) = &desc.depth_stencil_attachment {
        let resolved = canvas_map.get(&ds.canvas).copied().ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "graphics pass '{}' missing resolved depth/stencil attachment {}",
                desc.name, ds.canvas
            ))
        })?;
        if render_extent.is_none() {
            render_extent = Some((resolved.extent.0, resolved.extent.1));
        }

        let has_stencil = resolved.aspect.contains(vk::ImageAspectFlags::STENCIL);
        let ds_layout = if ds.read_only {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else if has_stencil {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL
        };

        let clear_depth = match ds.depth_load_op {
            LoadOp::Clear(d) => d,
            LoadOp::Load | LoadOp::DontCare => 0.0,
        };
        let clear_stencil = match ds.stencil_load_op {
            LoadOp::Clear(s) => u32::from(s),
            LoadOp::Load | LoadOp::DontCare => 0,
        };
        let clear_val = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: clear_depth,
                stencil: clear_stencil,
            },
        };

        let effective_depth_store_op = if force_store_canvas == Some(ds.canvas) {
            StoreOp::Store
        } else {
            ds.depth_store_op
        };
        depth_info = Some(
            vk::RenderingAttachmentInfo::default()
                .image_view(resolved.view)
                .image_layout(ds_layout)
                .load_op(map_load_op(ds.depth_load_op))
                .store_op(map_store_op(effective_depth_store_op))
                .clear_value(clear_val),
        );

        if has_stencil {
            stencil_info = Some(
                vk::RenderingAttachmentInfo::default()
                    .image_view(resolved.view)
                    .image_layout(ds_layout)
                    .load_op(map_load_op(ds.stencil_load_op))
                    .store_op(map_store_op(ds.stencil_store_op))
                    .clear_value(clear_val),
            );
        }
    }

    let (w, h) = render_extent.unwrap_or(fallback_extent);
    let render_area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: w.max(1),
            height: h.max(1),
        },
    };

    let mut rendering_info = vk::RenderingInfo::default()
        .render_area(render_area)
        .layer_count(1)
        .color_attachments(&color_infos);
    if let Some(ref d) = depth_info {
        rendering_info = rendering_info.depth_attachment(d);
    }
    if let Some(ref s) = stencil_info {
        rendering_info = rendering_info.stencil_attachment(s);
    }

    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: w.max(1) as f32,
        height: h.max(1) as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    unsafe {
        device.cmd_begin_rendering(cmd, &rendering_info);
        device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
        device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&render_area));
    }
    Ok((w.max(1), h.max(1)))
}

/// 经构图期校验解析后的单条实时中间 Pass 检视计划。
struct ResolvedInspectionPlan {
    pass_id: PassId,
    pass_name: String,
    canvas_id: CanvasId,
    canvas_name: String,
    format: CanvasFormat,
    dimension: CanvasDimension,
    target: PassInspectionTarget,
}

/// 校验并解析实时检视目标在 [`StrategyFramePlan`] 中对应的 Pass 与逻辑画布。
fn resolve_inspection_target(
    plan: &StrategyFramePlan,
    target: &PassInspectionTarget,
) -> RenderResult<ResolvedInspectionPlan> {
    target.validate()?;
    let Some((pass_idx, pass_desc)) = plan
        .passes
        .iter()
        .enumerate()
        .find(|(_, p)| p.name == target.capture.pass_name)
    else {
        return Err(RenderError::InvalidInput(format!(
            "inspection target references unknown pass '{}'",
            target.capture.pass_name
        )));
    };

    let (canvas_id, _) =
        resolve_pass_written_canvas(plan, pass_desc, target.capture.canvas_name.as_deref())?;
    let canvas_desc = plan.canvases.get(canvas_id.raw() as usize).ok_or_else(|| {
        RenderError::InvalidInput(format!(
            "inspection target canvas {} out of bounds",
            canvas_id.raw()
        ))
    })?;
    if !is_canvas_live_inspectable(
        canvas_desc.format,
        canvas_desc.dimension,
        canvas_desc.msaa_samples,
    ) {
        return Err(RenderError::InvalidInput(format!(
            "inspection target canvas '{}' (format={:?}, dimension={:?}, msaa={}) is not live-inspectable",
            canvas_desc.name, canvas_desc.format, canvas_desc.dimension, canvas_desc.msaa_samples
        )));
    }
    let layer_count = match canvas_desc.dimension {
        CanvasDimension::D2Array { layers } => layers.max(1),
        _ => 1,
    };
    let effective_layer = target.effective_array_layer();
    if effective_layer >= layer_count {
        return Err(RenderError::InvalidInput(format!(
            "inspection target canvas '{}' array_layer {} out of bounds (layers = {})",
            canvas_desc.name, effective_layer, layer_count
        )));
    }

    Ok(ResolvedInspectionPlan {
        pass_id: PassId(pass_idx as u32),
        pass_name: pass_desc.name.clone(),
        canvas_id,
        canvas_name: canvas_desc.name.clone(),
        format: canvas_desc.format,
        dimension: canvas_desc.dimension,
        target: target.clone(),
    })
}

/// 经构图期校验解析后的单条中间 Pass 抓图计划。
struct ResolvedCapturePlan {
    request_index: usize,
    pass_id: PassId,
    pass_name: String,
    canvas_id: CanvasId,
    canvas_name: String,
    format: CanvasFormat,
    array_layer: u32,
    write_state: ResourceState,
    copy_aspect: vk::ImageAspectFlags,
    bytes_per_pixel: u32,
}

/// 批量释放中途失败时已分配的待回读 staging 缓冲，杜绝显存泄漏。
fn destroy_indexed_pending(device: &ash::Device, pending: Vec<(usize, PendingCaptureReadback)>) {
    for (_, item) in pending {
        item.destroy(device);
    }
}

/// 校验并解析 [`StrategyFramePlan`] 中每条 [`PassCaptureTarget`] 的目标画布、写入终态与拷贝参数。
fn resolve_capture_targets(
    plan: &StrategyFramePlan,
    captures: &[PassCaptureTarget],
) -> RenderResult<Vec<ResolvedCapturePlan>> {
    let mut resolved = Vec::with_capacity(captures.len());
    for (request_index, target) in captures.iter().enumerate() {
        let Some((pass_idx, pass_desc)) = plan
            .passes
            .iter()
            .enumerate()
            .find(|(_, p)| p.name == target.pass_name)
        else {
            return Err(RenderError::InvalidInput(format!(
                "capture target references unknown pass '{}'",
                target.pass_name
            )));
        };

        let (canvas_id, write_state) =
            resolve_pass_written_canvas(plan, pass_desc, target.canvas_name.as_deref())?;

        let canvas_desc = plan.canvases.get(canvas_id.raw() as usize).ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "capture target canvas {} out of bounds",
                canvas_id.raw()
            ))
        })?;
        if canvas_desc.msaa_samples > 1 {
            return Err(RenderError::InvalidInput(format!(
                "capture target canvas '{}' has msaa_samples = {}; capture its resolve target instead",
                canvas_desc.name, canvas_desc.msaa_samples
            )));
        }
        let (copy_aspect, bytes_per_pixel) = canvas_capture_format_info(canvas_desc.format)?;

        resolved.push(ResolvedCapturePlan {
            request_index,
            pass_id: PassId(pass_idx as u32),
            pass_name: pass_desc.name.clone(),
            canvas_id,
            canvas_name: canvas_desc.name.clone(),
            format: canvas_desc.format,
            array_layer: target.array_layer,
            write_state,
            copy_aspect,
            bytes_per_pixel,
        });
    }
    Ok(resolved)
}

/// 解析单个 Pass 写入的目标画布及其写入完成后的语义 [`ResourceState`]。
fn resolve_pass_written_canvas(
    plan: &StrategyFramePlan,
    pass: &PassDesc,
    requested_canvas: Option<&str>,
) -> RenderResult<(CanvasId, ResourceState)> {
    // 按显式优先级收集该 Pass 实际写入的全部 (CanvasId, ResourceState)。
    let mut written: Vec<(CanvasId, ResourceState)> = Vec::new();
    for att in &pass.color_attachments {
        written.push((att.canvas, ResourceState::ColorAttachmentWrite));
        if let Some(resolve_id) = att.resolve_target {
            written.push((resolve_id, ResourceState::ColorAttachmentWrite));
        }
    }
    if let Some(ds) = &pass.depth_stencil_attachment
        && !ds.read_only
    {
        let ds_state = plan.canvases.get(ds.canvas.raw() as usize).map_or(
            ResourceState::DepthAttachmentWrite,
            |c| {
                if c.format.has_stencil() {
                    ResourceState::DepthStencilAttachmentWrite
                } else {
                    ResourceState::DepthAttachmentWrite
                }
            },
        );
        written.push((ds.canvas, ds_state));
    }
    for binding in &pass.accesses {
        if !binding.access.is_write() || written.iter().any(|(id, _)| *id == binding.canvas) {
            continue;
        }
        let state = match (pass.kind, binding.access) {
            (_, PassResourceAccess::ColorAttachmentWrite) => ResourceState::ColorAttachmentWrite,
            (_, PassResourceAccess::DepthStencilWrite) => plan
                .canvases
                .get(binding.canvas.raw() as usize)
                .map_or(ResourceState::DepthAttachmentWrite, |c| {
                    if c.format.has_stencil() {
                        ResourceState::DepthStencilAttachmentWrite
                    } else {
                        ResourceState::DepthAttachmentWrite
                    }
                }),
            (PassKind::Compute, PassResourceAccess::StorageWrite) => {
                ResourceState::ComputeStorageWrite
            }
            (PassKind::Compute, PassResourceAccess::StorageReadWrite) => {
                ResourceState::ComputeStorageReadWrite
            }
            (PassKind::Graphics, PassResourceAccess::StorageWrite) => {
                ResourceState::GraphicsStorageWrite
            }
            (PassKind::Graphics, PassResourceAccess::StorageReadWrite) => {
                ResourceState::GraphicsStorageReadWrite
            }
            (_, PassResourceAccess::TransferDst) => ResourceState::TransferDst,
            _ => continue,
        };
        written.push((binding.canvas, state));
    }

    if let Some(expected_name) = requested_canvas {
        for (canvas_id, state) in written {
            if let Some(desc) = plan.canvases.get(canvas_id.raw() as usize)
                && desc.name == expected_name
            {
                return Ok((canvas_id, state));
            }
        }
        return Err(RenderError::InvalidInput(format!(
            "pass '{}' does not write canvas '{}'",
            pass.name, expected_name
        )));
    }

    written.into_iter().next().ok_or_else(|| {
        RenderError::InvalidInput(format!(
            "pass '{}' has no writable output canvas to capture",
            pass.name
        ))
    })
}

/// 在中间 Pass 结束后录制 `Synchronization2` 屏障、离屏 `vkCmdCopyImageToBuffer` 与终态恢复屏障。
fn record_intermediate_capture(
    ctx: &DeviceContext,
    cmd: vk::CommandBuffer,
    canvas_map: &BTreeMap<CanvasId, ResolvedCanvas>,
    cap: &ResolvedCapturePlan,
) -> RenderResult<PendingCaptureReadback> {
    let resolved = canvas_map.get(&cap.canvas_id).copied().ok_or_else(|| {
        RenderError::InvalidInput(format!(
            "capture pass '{}' missing resolved canvas '{}'",
            cap.pass_name, cap.canvas_name
        ))
    })?;
    if cap.array_layer >= resolved.array_layers {
        return Err(RenderError::InvalidInput(format!(
            "capture pass '{}' canvas '{}' array_layer {} out of bounds (layers = {})",
            cap.pass_name, cap.canvas_name, cap.array_layer, resolved.array_layers
        )));
    }

    let width = resolved.extent.0.max(1);
    let height = resolved.extent.1.max(1);
    let byte_len = (width as vk::DeviceSize)
        .checked_mul(height as vk::DeviceSize)
        .and_then(|px| px.checked_mul(u64::from(cap.bytes_per_pixel)))
        .ok_or_else(|| {
            RenderError::InvalidInput("intermediate capture readback size overflow".to_owned())
        })?;

    let staging = GpuBuffer::new(
        ctx,
        byte_len,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;

    let (write_layout, write_stage, write_access) = cap.write_state.to_vk_sync();
    let (src_layout, src_stage, src_access) = ResourceState::TransferSrc.to_vk_sync();

    cmd_transition_image(
        &ctx.device,
        cmd,
        ImageBarrierDesc {
            image: resolved.image,
            aspect: resolved.aspect,
            old_layout: write_layout,
            new_layout: src_layout,
            src_stage: write_stage,
            src_access: write_access,
            dst_stage: src_stage,
            dst_access: src_access,
            mip_levels: 1,
            array_layers: resolved.array_layers,
        },
    );

    let copy_region = vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: cap.copy_aspect,
            mip_level: 0,
            base_array_layer: cap.array_layer,
            layer_count: 1,
        })
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        });

    unsafe {
        ctx.device.cmd_copy_image_to_buffer(
            cmd,
            resolved.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            staging.buffer,
            std::slice::from_ref(&copy_region),
        );
    }

    // 恢复原写入终态，确保 RenderGraph 后续 Pass 规划的同步屏障状态机保持 100% 合法。
    cmd_transition_image(
        &ctx.device,
        cmd,
        ImageBarrierDesc {
            image: resolved.image,
            aspect: resolved.aspect,
            old_layout: src_layout,
            new_layout: write_layout,
            src_stage,
            src_access,
            dst_stage: write_stage,
            dst_access: write_access,
            mip_levels: 1,
            array_layers: resolved.array_layers,
        },
    );

    Ok(PendingCaptureReadback {
        pass_name: cap.pass_name.clone(),
        canvas_name: cap.canvas_name.clone(),
        format: cap.format,
        width,
        height,
        array_layer: cap.array_layer,
        bytes_per_pixel: cap.bytes_per_pixel,
        staging,
    })
}
