use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use ash::vk;

use crate::contract::bindless::BindlessBufferHandle;
use crate::contract::pass_desc::{
    CanvasDimension, CanvasFormat, CanvasId, CanvasLifetime, HistoryResetReason, LoadOp, PassDesc,
    PassKind, PassQueueHint, PassResourceAccess, StoreOp,
};
use crate::contract::strategy::StrategyFramePlan;
use crate::diagnostics::{CullingDiagnostics, RenderDiagnosticsSnapshot};
use crate::error::{RenderError, RenderResult};
use crate::frame_ring::{
    FrameInFlightConfig, FrameInFlightRing, FrameSlotTicket, StagingAllocation,
    StagingRingAllocator,
};
use crate::render_graph::aliasing::MemoryAliasingPlan;
use crate::render_graph::canvas_pool::{
    CanvasPool, CanvasResourceSpec, ResolvedCanvas, TransientSlotAllocationRequest,
    TransientSlotKey, canvas_usage_to_vk,
};
use crate::render_graph::capture::{
    CapturedFrameReport, PassCaptureTarget, PendingCaptureReadback, canvas_capture_format_info,
};
use crate::render_graph::inspection::{
    DebugInspectBlitRenderer, InspectablePassEntry, PassInspectionTarget,
    is_canvas_live_inspectable,
};
use crate::render_graph::{
    CompiledRenderGraph, CompiledSubmissionSegment, PassExecutionStats, PassId, PlannedQfotBarrier,
    QueueDomain, RenderGraphError, ResourceId, ResourceState,
};
use crate::vk_helpers::{
    AsyncComputeDiagnostics, DeviceContext, GpuBuffer, ImageBarrierDesc, cmd_transition_image,
    submit_one_time,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentedSubmitConfig {
    pub enable_async_compute: bool,
    pub force_same_queue_timeline_segments: bool,
}

impl Default for SegmentedSubmitConfig {
    fn default() -> Self {
        Self {
            enable_async_compute: true,
            force_same_queue_timeline_segments: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SegmentedSubmitReport {
    pub diagnostics: RenderDiagnosticsSnapshot,
    pub async_compute_diagnostics: AsyncComputeDiagnostics,
    pub submitted_segment_count: usize,
    pub cross_queue_sync_count: usize,
    pub qfot_barrier_pair_count: usize,
    pub folded_same_queue_barriers: usize,
    pub used_timeline_semaphore: bool,
    pub final_graphics_timeline_value: u64,
    pub final_compute_timeline_value: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistoryInitPlacement {
    None,
    BeforeGraphicsSegment(usize),
    DedicatedGraphicsPreSubmit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingHistoryInitSpec {
    pub name: String,
    pub resource: ResourceId,
    pub first_consumer_segment: usize,
    pub first_consumer_pass: PassId,
    pub first_consumer_domain: QueueDomain,
    pub target_state: ResourceState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HistoryInitQfotTransfer {
    pub resource: ResourceId,
    pub first_consumer_pass: PassId,
    pub target_state: ResourceState,
    pub src_qf: u32,
    pub dst_qf: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HistoryInitSegmentPlan {
    pub placement: HistoryInitPlacement,
    pub graphics_timeline_offset: u64,
    pub extra_waits: BTreeMap<usize, (u64, vk::PipelineStageFlags2)>,
    pub qfot_transfers: Vec<HistoryInitQfotTransfer>,
}

#[must_use]
pub fn plan_history_init_submission(
    segments: &[CompiledSubmissionSegment],
    pending_inits: &[PendingHistoryInitSpec],
    use_dedicated_async: bool,
    graphics_qf: u32,
    compute_qf: u32,
) -> HistoryInitSegmentPlan {
    if pending_inits.is_empty() || segments.is_empty() {
        return HistoryInitSegmentPlan {
            placement: HistoryInitPlacement::None,
            graphics_timeline_offset: 0,
            extra_waits: BTreeMap::new(),
            qfot_transfers: Vec::new(),
        };
    }

    let first_graphics_seg = segments
        .iter()
        .position(|seg| seg.domain == QueueDomain::Graphics);

    let needs_pre_init_submit = match first_graphics_seg {
        None => true,
        Some(first_gfx) => pending_inits
            .iter()
            .any(|init| init.first_consumer_segment < first_gfx),
    };

    let (placement, graphics_timeline_offset, init_graphics_signal_value) = if needs_pre_init_submit
    {
        (
            HistoryInitPlacement::DedicatedGraphicsPreSubmit,
            1_u64,
            1_u64,
        )
    } else {
        let first_gfx = first_graphics_seg.unwrap_or(0);
        (
            HistoryInitPlacement::BeforeGraphicsSegment(first_gfx),
            0_u64,
            segments[first_gfx].signal_value,
        )
    };

    let mut extra_waits: BTreeMap<usize, (u64, vk::PipelineStageFlags2)> = BTreeMap::new();
    let mut qfot_transfers: Vec<HistoryInitQfotTransfer> = Vec::new();
    let emit_qfot = use_dedicated_async && graphics_qf != compute_qf;

    for init in pending_inits {
        if init.first_consumer_domain == QueueDomain::AsyncCompute {
            let (_, raw_stage, _) = init.target_state.to_vk_sync();
            let wait_stage = if raw_stage.is_empty() {
                vk::PipelineStageFlags2::ALL_COMMANDS
            } else {
                raw_stage
            };
            extra_waits
                .entry(init.first_consumer_segment)
                .and_modify(|(val, stage)| {
                    *val = (*val).max(init_graphics_signal_value);
                    *stage |= wait_stage;
                })
                .or_insert((init_graphics_signal_value, wait_stage));
            if emit_qfot {
                qfot_transfers.push(HistoryInitQfotTransfer {
                    resource: init.resource,
                    first_consumer_pass: init.first_consumer_pass,
                    target_state: init.target_state,
                    src_qf: graphics_qf,
                    dst_qf: compute_qf,
                });
            }
        }
    }

    HistoryInitSegmentPlan {
        placement,
        graphics_timeline_offset,
        extra_waits,
        qfot_transfers,
    }
}

pub struct PassExecutionContext<'a> {
    pub device: &'a ash::Device,
    pub cmd: vk::CommandBuffer,
    pub pass_id: PassId,
    pub pass_name: &'a str,
    pub pass_kind: PassKind,
    pub pass_desc: Option<&'a PassDesc>,
    pub viewport_extent: (u32, u32),
    canvas_map: &'a BTreeMap<CanvasId, ResolvedCanvas>,
    history_prev_map: &'a BTreeMap<CanvasId, ResolvedCanvas>,
    resource_map: &'a BTreeMap<ResourceId, ResolvedCanvas>,
    canvas_mip_views: &'a BTreeMap<(CanvasId, u32), vk::ImageView>,
}

impl PassExecutionContext<'_> {
    #[must_use]
    pub fn canvas(&self, id: CanvasId) -> Option<ResolvedCanvas> {
        self.canvas_map.get(&id).copied()
    }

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

    #[must_use]
    pub fn history_previous(&self, id: CanvasId) -> Option<ResolvedCanvas> {
        self.history_prev_map.get(&id).copied()
    }

    #[must_use]
    pub fn resource_canvas(&self, id: ResourceId) -> Option<ResolvedCanvas> {
        self.resource_map.get(&id).copied()
    }
}

pub struct RenderGraphExecutor {
    ctx: DeviceContext,
    canvas_pool: CanvasPool,
    last_diagnostics: RenderDiagnosticsSnapshot,
    last_canvas_final_states: BTreeMap<CanvasId, ResourceState>,
    last_compiled_aliasing_plan: MemoryAliasingPlan,
    last_unaliased_transient_vram_bytes: u64,
    frame_count: u64,
    active_inspection: Option<PassInspectionTarget>,
    inspect_blit: Option<DebugInspectBlitRenderer>,
    pipeline_cache: Option<vk::PipelineCache>,
    pass_queue_hints: BTreeMap<String, PassQueueHint>,
    frame_ring: Option<FrameInFlightRing>,
    staging_ring: Option<StagingRingAllocator>,
    last_frame_ticket: Option<FrameSlotTicket>,
}

impl RenderGraphExecutor {
    #[must_use]
    pub fn new(ctx: DeviceContext) -> Self {
        Self {
            ctx,
            canvas_pool: CanvasPool::new(),
            last_diagnostics: RenderDiagnosticsSnapshot::default(),
            last_canvas_final_states: BTreeMap::new(),
            last_compiled_aliasing_plan: MemoryAliasingPlan::default(),
            last_unaliased_transient_vram_bytes: 0,
            frame_count: 0,
            active_inspection: None,
            inspect_blit: None,
            pipeline_cache: None,
            pass_queue_hints: BTreeMap::new(),
            frame_ring: None,
            staging_ring: None,
            last_frame_ticket: None,
        }
    }

    pub fn set_pipeline_cache(&mut self, cache: vk::PipelineCache) {
        self.pipeline_cache = if cache == vk::PipelineCache::null() {
            None
        } else {
            Some(cache)
        };
    }

    pub fn clear_pipeline_cache(&mut self) {
        self.pipeline_cache = None;
    }

    pub fn set_pass_queue_hint(&mut self, pass_name: impl Into<String>, hint: PassQueueHint) {
        self.pass_queue_hints.insert(pass_name.into(), hint);
    }

    pub fn set_pass_queue_hints(&mut self, hints: BTreeMap<String, PassQueueHint>) {
        self.pass_queue_hints = hints;
    }

    pub fn clear_pass_queue_hints(&mut self) {
        self.pass_queue_hints.clear();
    }

    pub fn init_frame_ring(&mut self, config: FrameInFlightConfig) -> RenderResult<()> {
        let ring = FrameInFlightRing::new(&self.ctx, config)?;
        if let Some(mut old) = self.frame_ring.replace(ring) {
            old.destroy(&self.ctx.device);
        }
        self.last_frame_ticket = None;
        Ok(())
    }

    pub fn init_staging_ring(&mut self, capacity: vk::DeviceSize) -> RenderResult<()> {
        let ring = StagingRingAllocator::new(&self.ctx, capacity)?;
        if let Some(mut old) = self.staging_ring.replace(ring) {
            old.destroy(&self.ctx.device);
        }
        Ok(())
    }

    #[must_use]
    pub fn frame_ring(&self) -> Option<&FrameInFlightRing> {
        self.frame_ring.as_ref()
    }

    pub fn frame_ring_mut(&mut self) -> Option<&mut FrameInFlightRing> {
        self.frame_ring.as_mut()
    }

    #[must_use]
    pub fn staging_ring(&self) -> Option<&StagingRingAllocator> {
        self.staging_ring.as_ref()
    }

    pub fn staging_ring_mut(&mut self) -> Option<&mut StagingRingAllocator> {
        self.staging_ring.as_mut()
    }

    #[must_use]
    pub const fn last_frame_ticket(&self) -> Option<FrameSlotTicket> {
        self.last_frame_ticket
    }

    pub fn begin_frame_in_flight(&mut self, timeout_ns: u64) -> RenderResult<FrameSlotTicket> {
        let ring = self.frame_ring.as_mut().ok_or_else(|| {
            RenderError::InvalidInput("FrameInFlightRing has not been initialized".to_owned())
        })?;
        let ticket = ring.begin_frame(&self.ctx.device, timeout_ns)?;
        if let Some(staging) = self.staging_ring.as_mut() {
            let _ = staging.reclaim_up_to(ticket.completed_value);
        }
        self.last_frame_ticket = Some(ticket);
        Ok(ticket)
    }

    pub fn allocate_frame_staging(
        &mut self,
        data: &[u8],
        align: vk::DeviceSize,
    ) -> RenderResult<StagingAllocation> {
        let timeline_value = self
            .last_frame_ticket
            .map_or(1, |ticket| ticket.signal_value.max(1));
        let staging = self.staging_ring.as_mut().ok_or_else(|| {
            RenderError::InvalidInput("StagingRingAllocator has not been initialized".to_owned())
        })?;
        staging.allocate_and_write(&self.ctx.device, data, align, timeline_value)
    }

    pub fn reclaim_staging_up_to(&mut self, completed_timeline: u64) -> vk::DeviceSize {
        self.staging_ring
            .as_mut()
            .map_or(0, |ring| ring.reclaim_up_to(completed_timeline))
    }

    pub fn wait_frame_ring_idle(&self, timeout_ns: u64) -> RenderResult<u64> {
        let ring = self.frame_ring.as_ref().ok_or_else(|| {
            RenderError::InvalidInput("FrameInFlightRing has not been initialized".to_owned())
        })?;
        ring.wait_idle(&self.ctx.device, timeout_ns)
    }

    #[must_use]
    pub const fn async_compute_diagnostics(
        &self,
        requested_enabled: bool,
    ) -> AsyncComputeDiagnostics {
        self.ctx.resolve_async_compute_mode(requested_enabled)
    }

    #[must_use]
    pub const fn last_canvas_final_states(&self) -> &BTreeMap<CanvasId, ResourceState> {
        &self.last_canvas_final_states
    }

    #[must_use]
    pub fn last_canvas_final_state(&self, canvas: CanvasId) -> Option<ResourceState> {
        self.last_canvas_final_states.get(&canvas).copied()
    }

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

    #[must_use]
    pub const fn active_inspection(&self) -> Option<&PassInspectionTarget> {
        self.active_inspection.as_ref()
    }

    pub fn clear_active_inspection(&mut self) {
        self.active_inspection = None;
    }

    pub fn list_inspectable_passes(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<Vec<InspectablePassEntry>, RenderGraphError> {
        let compiled = self.compile_plan(plan, viewport_width, viewport_height)?;
        Ok(compiled.enumerate_inspectable_passes(plan))
    }

    #[must_use]
    pub const fn diagnostics_snapshot(&self) -> &RenderDiagnosticsSnapshot {
        &self.last_diagnostics
    }

    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.canvas_pool.vram_bytes()
    }

    #[must_use]
    pub const fn unaliased_transient_vram_bytes(&self) -> u64 {
        self.last_unaliased_transient_vram_bytes
    }

    #[must_use]
    pub fn transient_heap_count(&self) -> usize {
        self.canvas_pool.transient_heap_count()
    }

    #[must_use]
    pub const fn last_compiled_aliasing_plan(&self) -> &MemoryAliasingPlan {
        &self.last_compiled_aliasing_plan
    }

    #[must_use]
    pub const fn last_memory_aliasing_plan(&self) -> &MemoryAliasingPlan {
        self.canvas_pool.transient_aliasing_plan()
    }

    #[must_use]
    pub fn transient_slot_count(&self) -> usize {
        self.canvas_pool.transient_slot_count()
    }

    #[must_use]
    pub fn history_pair_count(&self) -> usize {
        self.canvas_pool.history_pair_count()
    }

    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    pub fn invalidate_history(&mut self, reason: HistoryResetReason) {
        self.canvas_pool.invalidate_history(reason);
    }

    #[must_use]
    pub const fn is_history_valid(&self) -> bool {
        self.canvas_pool.is_history_valid()
    }

    #[must_use]
    pub const fn pending_history_reset_reason(&self) -> HistoryResetReason {
        self.canvas_pool.pending_history_reset_reason()
    }

    #[must_use]
    pub const fn canvas_pool(&self) -> &CanvasPool {
        &self.canvas_pool
    }

    #[must_use]
    pub fn canvas_pool_mut(&mut self) -> &mut CanvasPool {
        &mut self.canvas_pool
    }

    pub fn compile_plan(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<CompiledRenderGraph, RenderGraphError> {
        self.compile_plan_with_inspection(plan, viewport_width, viewport_height, None)
    }

    pub fn compile_plan_with_inspection(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        inspected_canvas: Option<CanvasId>,
    ) -> Result<CompiledRenderGraph, RenderGraphError> {
        self.compile_plan_with_external_states(
            plan,
            viewport_width,
            viewport_height,
            &BTreeMap::new(),
            inspected_canvas,
        )
    }

    pub fn compile_plan_with_external_states(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_initial_states: &BTreeMap<CanvasId, ResourceState>,
        inspected_canvas: Option<CanvasId>,
    ) -> Result<CompiledRenderGraph, RenderGraphError> {
        let history_states = self.canvas_pool.history_prev_states();
        CompiledRenderGraph::from_strategy_plan_with_external_canvases_and_queue_hints(
            plan,
            viewport_width,
            viewport_height,
            &history_states,
            external_initial_states,
            &BTreeSet::new(),
            inspected_canvas,
            &self.pass_queue_hints,
        )
    }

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
        let (snapshot, _pending) = self.execute_plan_with_captures_and_buffers(
            cmd,
            plan,
            viewport_width,
            viewport_height,
            external_bindings,
            &[],
            &[],
            record_pass,
        )?;
        Ok(snapshot)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors execute_plan with explicit Bindless buffer bindings for automatic Synchronization2 buffer barriers"
    )]
    pub fn execute_plan_with_buffers<F>(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        buffer_bindings: &[(BindlessBufferHandle, vk::Buffer)],
        record_pass: F,
    ) -> RenderResult<RenderDiagnosticsSnapshot>
    where
        F: FnMut(&mut PassExecutionContext<'_>) -> RenderResult<PassExecutionStats>,
    {
        let (snapshot, _pending) = self.execute_plan_with_captures_and_buffers(
            cmd,
            plan,
            viewport_width,
            viewport_height,
            external_bindings,
            buffer_bindings,
            &[],
            record_pass,
        )?;
        Ok(snapshot)
    }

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

    #[expect(clippy::too_many_arguments)]
    pub fn execute_plan_with_captures<F>(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        captures: &[PassCaptureTarget],
        record_pass: F,
    ) -> RenderResult<(RenderDiagnosticsSnapshot, Vec<PendingCaptureReadback>)>
    where
        F: FnMut(&mut PassExecutionContext<'_>) -> RenderResult<PassExecutionStats>,
    {
        self.execute_plan_with_captures_and_buffers(
            cmd,
            plan,
            viewport_width,
            viewport_height,
            external_bindings,
            &[],
            captures,
            record_pass,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn execute_plan_with_captures_and_buffers<F>(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        buffer_bindings: &[(BindlessBufferHandle, vk::Buffer)],
        captures: &[PassCaptureTarget],
        record_pass: F,
    ) -> RenderResult<(RenderDiagnosticsSnapshot, Vec<PendingCaptureReadback>)>
    where
        F: FnMut(&mut PassExecutionContext<'_>) -> RenderResult<PassExecutionStats>,
    {
        self.execute_plan_with_external_states(
            cmd,
            plan,
            viewport_width,
            viewport_height,
            external_bindings,
            &BTreeMap::new(),
            buffer_bindings,
            captures,
            record_pass,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn execute_plan_with_external_states<F>(
        &mut self,
        cmd: vk::CommandBuffer,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        external_initial_states: &BTreeMap<CanvasId, ResourceState>,
        buffer_bindings: &[(BindlessBufferHandle, vk::Buffer)],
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

        let mut external_map: BTreeMap<CanvasId, ResolvedCanvas> = BTreeMap::new();
        for &(canvas_id, resolved) in external_bindings {
            if (canvas_id.raw() as usize) >= plan.canvases.len() {
                return Err(RenderError::InvalidInput(format!(
                    "external binding references out-of-bounds canvas {} (plan has {} canvases)",
                    canvas_id.raw(),
                    plan.canvases.len()
                )));
            }
            if resolved.image == vk::Image::null() {
                let name = &plan.canvases[canvas_id.raw() as usize].name;
                return Err(RenderError::InvalidInput(format!(
                    "external binding for canvas {} ('{name}') has null vk::Image",
                    canvas_id.raw()
                )));
            }
            if external_map.insert(canvas_id, resolved).is_some() {
                let name = &plan.canvases[canvas_id.raw() as usize].name;
                return Err(RenderError::InvalidInput(format!(
                    "duplicate external binding for canvas {} ('{name}')",
                    canvas_id.raw()
                )));
            }
        }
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
                }
                .into());
            };
            if !external_map.contains_key(&canvas_id) {
                return Err(RenderGraphError::InvalidExternalInitialState {
                    canvas: canvas_id,
                    resource: Some(desc.name.clone()),
                    state,
                    reason: "external_initial_states entry has no matching external_bindings image"
                        .to_owned(),
                }
                .into());
            }
        }
        let external_canvas_ids: BTreeSet<CanvasId> = external_map.keys().copied().collect();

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

        let history_states = self.canvas_pool.history_prev_states();
        let compiled =
            CompiledRenderGraph::from_strategy_plan_with_external_canvases_and_queue_hints(
                plan,
                viewport_width,
                viewport_height,
                &history_states,
                external_initial_states,
                &external_canvas_ids,
                inspected_canvas_id,
                &self.pass_queue_hints,
            )?;
        if let Some(ref insp) = planned_inspection
            && !compiled.is_pass_executed(insp.pass_id)
        {
            return Err(RenderError::InvalidInput(format!(
                "cannot inspect pass '{}' because it was culled by dead-pass elimination",
                insp.pass_name
            )));
        }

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

        let mut slot_specs: BTreeMap<u32, (TransientSlotKey, vk::ImageUsageFlags, u32, u32)> =
            BTreeMap::new();
        let mut slot_members: BTreeMap<u32, Vec<ResourceId>> = BTreeMap::new();
        let mut res_to_slot: BTreeMap<ResourceId, u32> = BTreeMap::new();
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
            let (first_pass, last_pass) = compiled.resource_lifetime(res_id).unwrap_or((0, 0));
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
                .and_modify(|(_, acc_usage, acc_first, acc_last)| {
                    *acc_usage |= usage;
                    *acc_first = (*acc_first).min(first_pass);
                    *acc_last = (*acc_last).max(last_pass);
                })
                .or_insert((key, usage, first_pass, last_pass));
            slot_members.entry(slot_id).or_default().push(res_id);
            res_to_slot.insert(res_id, slot_id);
        }

        let slot_requests: Vec<TransientSlotAllocationRequest> = slot_specs
            .into_iter()
            .map(
                |(slot_id, (key, usage, first_pass, last_pass))| TransientSlotAllocationRequest {
                    slot_id,
                    key,
                    usage,
                    first_pass,
                    last_pass,
                },
            )
            .collect();
        let slot_resolved = self
            .canvas_pool
            .sync_aliased_transient_slots(&self.ctx, &slot_requests)?;
        let unaliased_transient_vram_bytes: u64 = slot_members
            .iter()
            .map(|(&slot_id, members)| {
                let slot_bytes = self
                    .canvas_pool
                    .transient_slot_vram_bytes(slot_id)
                    .unwrap_or(0);
                slot_bytes.saturating_mul(members.len() as u64)
            })
            .sum();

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

        let buffer_map: BTreeMap<BindlessBufferHandle, vk::Buffer> =
            buffer_bindings.iter().copied().collect();
        let mut resource_to_vk_buffer: BTreeMap<ResourceId, vk::Buffer> = BTreeMap::new();
        for (&handle, &vk_buf) in &buffer_map {
            if let Some(res_id) = compiled.bindless_buffer_resource_id(handle) {
                resource_to_vk_buffer.insert(res_id, vk_buf);
            }
        }
        let mut pass_stats = Vec::with_capacity(compiled.execution_order().len());
        let mut indexed_pending: Vec<(usize, PendingCaptureReadback)> =
            Vec::with_capacity(captures.len());

        for (exec_idx, &pass_id) in compiled.execution_order().iter().enumerate() {
            let pass_desc = plan.passes.get(pass_id.0 as usize);
            let pass_kind = compiled.pass_kind(pass_id);
            let pass_name = compiled.pass_name(pass_id).unwrap_or("<unknown>");

            if let Some(desc) = pass_desc {
                for binding in &desc.buffer_accesses {
                    let Some(&vk_buf) = buffer_map.get(&binding.buffer) else {
                        destroy_indexed_pending(&self.ctx.device, indexed_pending);
                        return Err(RenderError::InvalidInput(format!(
                            "pass '{pass_name}' buffer_accesses references unbound buffer {}",
                            binding.buffer
                        )));
                    };
                    if vk_buf == vk::Buffer::null() {
                        destroy_indexed_pending(&self.ctx.device, indexed_pending);
                        return Err(RenderError::InvalidInput(format!(
                            "pass '{pass_name}' buffer_accesses buffer {} resolved to null vk::Buffer",
                            binding.buffer
                        )));
                    }
                }
            }

            let planned = compiled.barriers_for_pass(pass_id);
            let planned_alias = compiled.alias_barriers_for_pass(pass_id);
            let planned_buffers = compiled.buffer_barriers_for_pass(pass_id);

            let mut memory_barriers: Vec<vk::MemoryBarrier2<'_>> =
                Vec::with_capacity(planned_alias.len());
            let mut alias_sync_by_res: BTreeMap<
                ResourceId,
                (vk::PipelineStageFlags2, vk::AccessFlags2),
            > = BTreeMap::new();
            for alias_b in planned_alias {
                memory_barriers.push(alias_b.to_vk_memory_barrier2());
                alias_sync_by_res
                    .entry(alias_b.acquired_resource)
                    .and_modify(|(s, a)| {
                        *s |= alias_b.src_stage;
                        *a |= alias_b.src_access;
                    })
                    .or_insert((alias_b.src_stage, alias_b.src_access));
            }

            for alloc in &self.canvas_pool.transient_aliasing_plan().allocations {
                if alloc.first_pass != exec_idx as u32 || alloc.aliased_predecessors.is_empty() {
                    continue;
                }
                let acquired_slot_id = alloc.resource.0;
                let mut src_stage = vk::PipelineStageFlags2::empty();
                let mut src_access = vk::AccessFlags2::empty();
                for prev_slot_res in &alloc.aliased_predecessors {
                    if let Some(prev_members) = slot_members.get(&prev_slot_res.0) {
                        for &prev_res in prev_members {
                            let prev_final = compiled.final_state_of(prev_res);
                            if prev_final != ResourceState::Undefined {
                                let (_, st, ac) = prev_final.to_vk_sync();
                                src_stage |= st;
                                if prev_final.is_write() {
                                    src_access |= ac;
                                }
                            }
                        }
                    }
                }
                if src_stage.is_empty() {
                    continue;
                }
                let mut dst_stage = vk::PipelineStageFlags2::empty();
                let mut dst_access = vk::AccessFlags2::empty();
                for barrier in planned {
                    if res_to_slot.get(&barrier.resource) == Some(&acquired_slot_id) {
                        let (_, st, ac) = barrier.new_state.to_vk_sync();
                        dst_stage |= st;
                        dst_access |= ac;
                        alias_sync_by_res
                            .entry(barrier.resource)
                            .and_modify(|(s, a)| {
                                *s |= src_stage;
                                *a |= src_access;
                            })
                            .or_insert((src_stage, src_access));
                    }
                }
                if !dst_stage.is_empty() {
                    memory_barriers.push(
                        vk::MemoryBarrier2::default()
                            .src_stage_mask(src_stage)
                            .src_access_mask(src_access)
                            .dst_stage_mask(dst_stage)
                            .dst_access_mask(dst_access),
                    );
                }
            }

            let mut image_barriers: Vec<vk::ImageMemoryBarrier2<'_>> =
                Vec::with_capacity(planned.len());
            for barrier in planned {
                let Some(resolved) = resource_map.get(&barrier.resource) else {
                    destroy_indexed_pending(&self.ctx.device, indexed_pending);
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
                    let res_name = compiled
                        .resource_name(barrier.resource)
                        .unwrap_or("<unknown>");
                    return Err(RenderGraphError::MissingImageBinding {
                        pass: pass_name.to_owned(),
                        resource: res_name.to_owned(),
                    }
                    .into());
                }
                let desc = barrier.to_image_barrier_desc_with_subresource(
                    resolved.image,
                    resolved.mip_levels.max(1),
                    resolved.array_layers,
                );
                let mut src_stage = desc.src_stage;
                let mut src_access = desc.src_access;
                if desc.old_layout == vk::ImageLayout::UNDEFINED
                    && let Some(&(merged_stage, merged_access)) =
                        alias_sync_by_res.get(&barrier.resource)
                {
                    src_stage = if src_stage == vk::PipelineStageFlags2::TOP_OF_PIPE {
                        merged_stage
                    } else {
                        src_stage | merged_stage
                    };
                    src_access |= merged_access;
                }
                image_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(src_stage)
                        .src_access_mask(src_access)
                        .dst_stage_mask(desc.dst_stage)
                        .dst_access_mask(desc.dst_access)
                        .old_layout(desc.old_layout)
                        .new_layout(desc.new_layout)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(desc.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: desc.aspect,
                            base_mip_level: 0,
                            level_count: desc.mip_levels.max(1),
                            base_array_layer: 0,
                            layer_count: desc.array_layers.max(1),
                        }),
                );
            }

            let mut buffer_barriers: Vec<vk::BufferMemoryBarrier2<'_>> =
                Vec::with_capacity(planned_buffers.len());
            for barrier in planned_buffers {
                let Some(&vk_buf) = resource_to_vk_buffer.get(&barrier.resource) else {
                    destroy_indexed_pending(&self.ctx.device, indexed_pending);
                    let res_name = compiled
                        .resource_name(barrier.resource)
                        .unwrap_or("<unknown>");
                    return Err(RenderGraphError::MissingBufferBinding {
                        pass: pass_name.to_owned(),
                        resource: res_name.to_owned(),
                    }
                    .into());
                };
                if vk_buf == vk::Buffer::null() {
                    destroy_indexed_pending(&self.ctx.device, indexed_pending);
                    let res_name = compiled
                        .resource_name(barrier.resource)
                        .unwrap_or("<unknown>");
                    return Err(RenderGraphError::MissingBufferBinding {
                        pass: pass_name.to_owned(),
                        resource: res_name.to_owned(),
                    }
                    .into());
                }
                let desc = barrier.to_buffer_barrier_desc(vk_buf);
                buffer_barriers.push(
                    vk::BufferMemoryBarrier2::default()
                        .src_stage_mask(desc.src_stage)
                        .src_access_mask(desc.src_access)
                        .dst_stage_mask(desc.dst_stage)
                        .dst_access_mask(desc.dst_access)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .buffer(desc.buffer)
                        .offset(desc.offset)
                        .size(desc.size),
                );
            }

            for acquire in compiled.qfot_acquire_barriers_for_pass(pass_id) {
                let release = compiled
                    .qfot_release_by_pair_id(acquire.pair_id)
                    .unwrap_or(*acquire);
                if let Some(resolved) = resource_map.get(&acquire.resource)
                    && let Some(img_barrier) = PlannedQfotBarrier::fold_same_queue_image_barrier2(
                        release,
                        *acquire,
                        resolved.image,
                        resolved.mip_levels.max(1),
                        resolved.array_layers,
                        false,
                    )
                {
                    image_barriers.push(img_barrier);
                } else if let Some(&vk_buf) = resource_to_vk_buffer.get(&acquire.resource)
                    && let Some(buf_barrier) = PlannedQfotBarrier::fold_same_queue_buffer_barrier2(
                        release, *acquire, vk_buf, false,
                    )
                {
                    buffer_barriers.push(buf_barrier);
                }
            }

            if !memory_barriers.is_empty()
                || !buffer_barriers.is_empty()
                || !image_barriers.is_empty()
            {
                let dep_info = vk::DependencyInfo::default()
                    .memory_barriers(&memory_barriers)
                    .buffer_memory_barriers(&buffer_barriers)
                    .image_memory_barriers(&image_barriers);
                unsafe {
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &dep_info);
                }
            }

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
                match DebugInspectBlitRenderer::new(&self.ctx.device, self.pipeline_cache) {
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

        let max_msaa = plan
            .canvases
            .iter()
            .map(|c| u32::from(c.msaa_samples))
            .max()
            .unwrap_or(1);
        let total_us = frame_start.elapsed().as_micros() as u64;
        let shadow_resolution = plan.infer_shadow_resolution(viewport_width, viewport_height);
        let snapshot = compiled.build_diagnostics_snapshot(
            &pass_stats,
            self.canvas_pool.vram_bytes(),
            shadow_resolution,
            Some((viewport_width, viewport_height)),
            Some((viewport_width, viewport_height)),
            max_msaa,
            CullingDiagnostics::default(),
            total_us,
        );
        let mut final_states = BTreeMap::new();
        for idx in 0..plan.canvases.len() {
            let canvas_id = CanvasId::new(idx as u32);
            if let Some(state) = compiled.final_state_of_canvas(canvas_id) {
                final_states.insert(canvas_id, state);
            }
        }
        if let Some((inspected_id, state)) = inspected_final_state_override {
            final_states.insert(inspected_id, state);
        }
        self.last_canvas_final_states = final_states;
        self.last_compiled_aliasing_plan = compiled.memory_aliasing_plan().clone();
        self.last_unaliased_transient_vram_bytes = unaliased_transient_vram_bytes;
        self.last_diagnostics = snapshot.clone();
        self.frame_count = self.frame_count.saturating_add(1);

        indexed_pending.sort_by_key(|(idx, _)| *idx);
        let ordered_pending = indexed_pending.into_iter().map(|(_, p)| p).collect();
        Ok((snapshot, ordered_pending))
    }

    #[expect(clippy::too_many_arguments)]
    pub fn execute_plan_segmented<F>(
        &mut self,
        graphics_command_pool: vk::CommandPool,
        compute_command_pool: Option<vk::CommandPool>,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        external_bindings: &[(CanvasId, ResolvedCanvas)],
        external_initial_states: &BTreeMap<CanvasId, ResourceState>,
        buffer_bindings: &[(BindlessBufferHandle, vk::Buffer)],
        config: SegmentedSubmitConfig,
        mut record_pass: F,
    ) -> RenderResult<SegmentedSubmitReport>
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
        let async_diag = self
            .ctx
            .resolve_async_compute_mode(config.enable_async_compute);

        self.canvas_pool
            .sync_viewport(viewport_width, viewport_height);

        let mut external_map: BTreeMap<CanvasId, ResolvedCanvas> = BTreeMap::new();
        for &(canvas_id, resolved) in external_bindings {
            if (canvas_id.raw() as usize) >= plan.canvases.len() {
                return Err(RenderError::InvalidInput(format!(
                    "external binding references out-of-bounds canvas {} (plan has {} canvases)",
                    canvas_id.raw(),
                    plan.canvases.len()
                )));
            }
            if resolved.image == vk::Image::null() {
                let name = &plan.canvases[canvas_id.raw() as usize].name;
                return Err(RenderError::InvalidInput(format!(
                    "external binding for canvas {} ('{name}') has null vk::Image",
                    canvas_id.raw()
                )));
            }
            if external_map.insert(canvas_id, resolved).is_some() {
                let name = &plan.canvases[canvas_id.raw() as usize].name;
                return Err(RenderError::InvalidInput(format!(
                    "duplicate external binding for canvas {} ('{name}')",
                    canvas_id.raw()
                )));
            }
        }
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
                }
                .into());
            };
            if !external_map.contains_key(&canvas_id) {
                return Err(RenderGraphError::InvalidExternalInitialState {
                    canvas: canvas_id,
                    resource: Some(desc.name.clone()),
                    state,
                    reason: "external_initial_states entry has no matching external_bindings image"
                        .to_owned(),
                }
                .into());
            }
        }
        let external_canvas_ids: BTreeSet<CanvasId> = external_map.keys().copied().collect();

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
            let usage = canvas_usage_to_vk(desc.usage);
            let pair = self
                .canvas_pool
                .ensure_history_canvas(&self.ctx, &desc.name, key, usage)?;
            history_resolved.insert(canvas_id, pair);
        }
        self.canvas_pool
            .retain_history_pairs(&self.ctx.device, &active_history_names);

        let history_states = self.canvas_pool.history_prev_states();
        let compiled =
            CompiledRenderGraph::from_strategy_plan_with_external_canvases_and_queue_hints(
                plan,
                viewport_width,
                viewport_height,
                &history_states,
                external_initial_states,
                &external_canvas_ids,
                None,
                &self.pass_queue_hints,
            )?;

        let mut slot_specs: BTreeMap<u32, (TransientSlotKey, vk::ImageUsageFlags, u32, u32)> =
            BTreeMap::new();
        let mut slot_members: BTreeMap<u32, Vec<ResourceId>> = BTreeMap::new();
        let mut res_to_slot: BTreeMap<ResourceId, u32> = BTreeMap::new();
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
            let (first_pass, last_pass) = compiled.resource_lifetime(res_id).unwrap_or((0, 0));
            let key = spec.alias_compatibility_key();
            let usage = canvas_usage_to_vk(spec.desc.usage);
            slot_specs
                .entry(slot_id)
                .and_modify(|(_, acc_usage, acc_first, acc_last)| {
                    *acc_usage |= usage;
                    *acc_first = (*acc_first).min(first_pass);
                    *acc_last = (*acc_last).max(last_pass);
                })
                .or_insert((key, usage, first_pass, last_pass));
            slot_members.entry(slot_id).or_default().push(res_id);
            res_to_slot.insert(res_id, slot_id);
        }

        let slot_requests: Vec<TransientSlotAllocationRequest> = slot_specs
            .into_iter()
            .map(
                |(slot_id, (key, usage, first_pass, last_pass))| TransientSlotAllocationRequest {
                    slot_id,
                    key,
                    usage,
                    first_pass,
                    last_pass,
                },
            )
            .collect();
        let slot_resolved = self
            .canvas_pool
            .sync_aliased_transient_slots(&self.ctx, &slot_requests)?;
        let unaliased_transient_vram_bytes: u64 = slot_members
            .iter()
            .map(|(&slot_id, members)| {
                let slot_bytes = self
                    .canvas_pool
                    .transient_slot_vram_bytes(slot_id)
                    .unwrap_or(0);
                slot_bytes.saturating_mul(members.len() as u64)
            })
            .sum();

        let mut resource_map: BTreeMap<ResourceId, ResolvedCanvas> = BTreeMap::new();
        let mut canvas_map: BTreeMap<CanvasId, ResolvedCanvas> = BTreeMap::new();
        let mut history_prev_map: BTreeMap<CanvasId, ResolvedCanvas> = BTreeMap::new();
        let mut canvas_mip_views: BTreeMap<(CanvasId, u32), vk::ImageView> = BTreeMap::new();
        let mut pending_history_inits: Vec<PendingHistoryInitSpec> = Vec::new();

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
                        if compiled.is_resource_used_in_execution(res_id)
                            && self
                                .canvas_pool
                                .needs_history_previous_init(&spec.desc.name)
                            && let Some(init_spec) = build_pending_history_init_spec(
                                &compiled,
                                spec.desc.name.clone(),
                                res_id,
                            )
                        {
                            pending_history_inits.push(init_spec);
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

        let buffer_map: BTreeMap<BindlessBufferHandle, vk::Buffer> =
            buffer_bindings.iter().copied().collect();
        let mut resource_to_vk_buffer: BTreeMap<ResourceId, vk::Buffer> = BTreeMap::new();
        for (&handle, &vk_buf) in &buffer_map {
            if let Some(res_id) = compiled.bindless_buffer_resource_id(handle) {
                resource_to_vk_buffer.insert(res_id, vk_buf);
            }
        }

        let use_dedicated_async = async_diag.async_compute_active && compute_command_pool.is_some();
        let segments = compiled.submission_segments();
        let use_timeline_segments = self.ctx.timeline_semaphore_enabled
            && (use_dedicated_async
                || (config.force_same_queue_timeline_segments && !segments.is_empty()));

        let mut pass_stats = Vec::with_capacity(compiled.execution_order().len());
        let mut folded_same_queue_barriers = 0_usize;
        let mut submitted_segment_count = 0_usize;
        let mut final_graphics_timeline_value = 0_u64;
        let mut final_compute_timeline_value = 0_u64;

        let mut qfot_pair_count = compiled.qfot_barriers().len() / 2;
        let mut cross_queue_sync_count = compiled.cross_queue_sync_points().len();
        let empty_history_qfot: BTreeMap<(PassId, ResourceId), HistoryInitQfotTransfer> =
            BTreeMap::new();

        if !use_timeline_segments {
            let ctx = self.ctx.clone();
            let exec_res = submit_one_time(&ctx, graphics_command_pool, |cmd| {
                for init in &pending_history_inits {
                    self.canvas_pool.ensure_history_previous_initialized(
                        &self.ctx.device,
                        cmd,
                        &init.name,
                    )?;
                }
                for (exec_idx, &pass_id) in compiled.execution_order().iter().enumerate() {
                    let folded = record_single_pass_with_barriers(
                        &self.ctx.device,
                        cmd,
                        plan,
                        &compiled,
                        pass_id,
                        exec_idx as u32,
                        viewport_width,
                        viewport_height,
                        &resource_map,
                        &canvas_map,
                        &history_prev_map,
                        &canvas_mip_views,
                        &buffer_map,
                        &resource_to_vk_buffer,
                        &slot_members,
                        &res_to_slot,
                        self.canvas_pool.transient_aliasing_plan(),
                        false,
                        false,
                        self.ctx.graphics_queue_family,
                        self.ctx.graphics_queue_family,
                        &empty_history_qfot,
                        &mut record_pass,
                        &mut pass_stats,
                    )?;
                    folded_same_queue_barriers += folded;
                }
                Ok(())
            });
            exec_res?;
            submitted_segment_count = 1;
        } else {
            let mut timeline_type = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline_type);
            // SAFETY: Creating Vulkan 1.2 timeline semaphores on logical device with timelineSemaphore enabled.
            let graphics_timeline = unsafe { self.ctx.device.create_semaphore(&sem_info, None)? };
            // SAFETY: Creating second Vulkan 1.2 timeline semaphore for compute queue domain.
            let compute_timeline =
                match unsafe { self.ctx.device.create_semaphore(&sem_info, None) } {
                    Ok(sem) => sem,
                    Err(err) => {
                        // SAFETY: Destroying already-created graphics timeline semaphore on error.
                        unsafe { self.ctx.device.destroy_semaphore(graphics_timeline, None) };
                        return Err(err.into());
                    }
                };

            let (compute_queue, compute_qf) = self.ctx.effective_compute_queue();
            let graphics_qf = self.ctx.graphics_queue_family;
            let history_init_plan = plan_history_init_submission(
                segments,
                &pending_history_inits,
                use_dedicated_async,
                graphics_qf,
                compute_qf,
            );
            let history_qfot_acquires: BTreeMap<(PassId, ResourceId), HistoryInitQfotTransfer> =
                history_init_plan
                    .qfot_transfers
                    .iter()
                    .copied()
                    .map(|transfer| ((transfer.first_consumer_pass, transfer.resource), transfer))
                    .collect();
            let graphics_timeline_offset = history_init_plan.graphics_timeline_offset;
            cross_queue_sync_count += history_init_plan.extra_waits.len();
            qfot_pair_count += history_init_plan.qfot_transfers.len();

            let mut allocated_cmds: Vec<(vk::CommandPool, vk::CommandBuffer)> = Vec::with_capacity(
                segments.len()
                    + usize::from(
                        history_init_plan.placement
                            == HistoryInitPlacement::DedicatedGraphicsPreSubmit,
                    ),
            );
            let mut exec_idx_cursor = 0_u32;

            let mut run_segments = || -> RenderResult<()> {
                if history_init_plan.placement == HistoryInitPlacement::DedicatedGraphicsPreSubmit {
                    let alloc_info = vk::CommandBufferAllocateInfo::default()
                        .command_pool(graphics_command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    // SAFETY: Allocating primary command buffer from valid graphics command pool for history pre-initialization.
                    let pre_cmd =
                        unsafe { self.ctx.device.allocate_command_buffers(&alloc_info)?[0] };
                    allocated_cmds.push((graphics_command_pool, pre_cmd));

                    let begin_info = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    // SAFETY: Beginning freshly allocated graphics pre-init command buffer.
                    unsafe { self.ctx.device.begin_command_buffer(pre_cmd, &begin_info)? };

                    let init_res = record_history_inits_and_qfot_releases(
                        &self.ctx.device,
                        &mut self.canvas_pool,
                        pre_cmd,
                        &pending_history_inits,
                        &history_init_plan.qfot_transfers,
                        &resource_map,
                    );
                    // SAFETY: Ending graphics pre-init command buffer before error check or submit.
                    let end_res = unsafe { self.ctx.device.end_command_buffer(pre_cmd) };
                    init_res?;
                    end_res?;

                    let pre_signal_val = 1_u64;
                    final_graphics_timeline_value =
                        final_graphics_timeline_value.max(pre_signal_val);
                    let signal_sem_info = vk::SemaphoreSubmitInfo::default()
                        .semaphore(graphics_timeline)
                        .value(pre_signal_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
                    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(pre_cmd);
                    let submit_info = vk::SubmitInfo2::default()
                        .command_buffer_infos(std::slice::from_ref(&cmd_info))
                        .signal_semaphore_infos(std::slice::from_ref(&signal_sem_info));
                    // SAFETY: Submitting graphics history pre-init command buffer with timeline signal.
                    unsafe {
                        self.ctx.device.queue_submit2(
                            self.ctx.graphics_queue,
                            std::slice::from_ref(&submit_info),
                            vk::Fence::null(),
                        )?;
                    }
                    submitted_segment_count += 1;
                }

                for (seg_idx, segment) in segments.iter().enumerate() {
                    let (target_queue, target_pool) =
                        if use_dedicated_async && segment.domain == QueueDomain::AsyncCompute {
                            (
                                compute_queue,
                                compute_command_pool.unwrap_or(graphics_command_pool),
                            )
                        } else {
                            (self.ctx.graphics_queue, graphics_command_pool)
                        };

                    let alloc_info = vk::CommandBufferAllocateInfo::default()
                        .command_pool(target_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1);
                    // SAFETY: Allocating primary command buffer from valid command pool.
                    let cmd = unsafe { self.ctx.device.allocate_command_buffers(&alloc_info)?[0] };
                    allocated_cmds.push((target_pool, cmd));

                    let begin_info = vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                    // SAFETY: Beginning freshly allocated primary command buffer.
                    unsafe { self.ctx.device.begin_command_buffer(cmd, &begin_info)? };

                    let mut record_err: Option<RenderError> = None;
                    if history_init_plan.placement
                        == HistoryInitPlacement::BeforeGraphicsSegment(seg_idx)
                        && let Err(err) = record_history_inits_and_qfot_releases(
                            &self.ctx.device,
                            &mut self.canvas_pool,
                            cmd,
                            &pending_history_inits,
                            &history_init_plan.qfot_transfers,
                            &resource_map,
                        )
                    {
                        record_err = Some(err);
                    }

                    if record_err.is_none() {
                        for &pass_id in &segment.passes {
                            match record_single_pass_with_barriers(
                                &self.ctx.device,
                                cmd,
                                plan,
                                &compiled,
                                pass_id,
                                exec_idx_cursor,
                                viewport_width,
                                viewport_height,
                                &resource_map,
                                &canvas_map,
                                &history_prev_map,
                                &canvas_mip_views,
                                &buffer_map,
                                &resource_to_vk_buffer,
                                &slot_members,
                                &res_to_slot,
                                self.canvas_pool.transient_aliasing_plan(),
                                use_dedicated_async,
                                true,
                                graphics_qf,
                                compute_qf,
                                &history_qfot_acquires,
                                &mut record_pass,
                                &mut pass_stats,
                            ) {
                                Ok(folded) => {
                                    folded_same_queue_barriers += folded;
                                    exec_idx_cursor += 1;
                                }
                                Err(err) => {
                                    record_err = Some(err);
                                    break;
                                }
                            }
                        }
                    }

                    // SAFETY: Ending command buffer recording before checking errors or submitting.
                    let end_res = unsafe { self.ctx.device.end_command_buffer(cmd) };
                    if let Some(err) = record_err {
                        return Err(err);
                    }
                    end_res?;

                    let mut wait_map: BTreeMap<(QueueDomain, u64), vk::PipelineStageFlags2> =
                        BTreeMap::new();
                    for &sync_id in &segment.wait_sync_ids {
                        if let Some(sync_pt) =
                            compiled.cross_queue_sync_points().get(sync_id as usize)
                        {
                            let stage = if sync_pt.wait_stage.is_empty() {
                                vk::PipelineStageFlags2::ALL_COMMANDS
                            } else {
                                sync_pt.wait_stage
                            };
                            let adjusted_val = match sync_pt.signal_domain {
                                QueueDomain::Graphics => {
                                    sync_pt.signal_value + graphics_timeline_offset
                                }
                                QueueDomain::AsyncCompute => sync_pt.signal_value,
                            };
                            wait_map
                                .entry((sync_pt.signal_domain, adjusted_val))
                                .and_modify(|s| *s |= stage)
                                .or_insert(stage);
                        }
                    }
                    if let Some(&(wait_val, extra_stage)) =
                        history_init_plan.extra_waits.get(&seg_idx)
                    {
                        let stage = if extra_stage.is_empty() {
                            vk::PipelineStageFlags2::ALL_COMMANDS
                        } else {
                            extra_stage
                        };
                        wait_map
                            .entry((QueueDomain::Graphics, wait_val))
                            .and_modify(|s| *s |= stage)
                            .or_insert(stage);
                    }

                    let wait_sem_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = wait_map
                        .into_iter()
                        .map(|((domain, val), stage)| {
                            let sem = match domain {
                                QueueDomain::Graphics => graphics_timeline,
                                QueueDomain::AsyncCompute => compute_timeline,
                            };
                            vk::SemaphoreSubmitInfo::default()
                                .semaphore(sem)
                                .value(val)
                                .stage_mask(stage)
                        })
                        .collect();

                    let (signal_sem, signal_val) = match segment.domain {
                        QueueDomain::Graphics => {
                            let val = segment.signal_value + graphics_timeline_offset;
                            final_graphics_timeline_value = final_graphics_timeline_value.max(val);
                            (graphics_timeline, val)
                        }
                        QueueDomain::AsyncCompute => {
                            let val = segment.signal_value;
                            final_compute_timeline_value = final_compute_timeline_value.max(val);
                            (compute_timeline, val)
                        }
                    };
                    let signal_sem_info = vk::SemaphoreSubmitInfo::default()
                        .semaphore(signal_sem)
                        .value(signal_val)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);

                    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
                    let submit_info = vk::SubmitInfo2::default()
                        .wait_semaphore_infos(&wait_sem_infos)
                        .command_buffer_infos(std::slice::from_ref(&cmd_info))
                        .signal_semaphore_infos(std::slice::from_ref(&signal_sem_info));

                    // SAFETY: Submitting recorded command buffer with valid timeline semaphores on target queue.
                    unsafe {
                        self.ctx.device.queue_submit2(
                            target_queue,
                            std::slice::from_ref(&submit_info),
                            vk::Fence::null(),
                        )?;
                    }
                    submitted_segment_count += 1;
                }

                let mut wait_sems = Vec::with_capacity(2);
                let mut wait_vals = Vec::with_capacity(2);
                if final_graphics_timeline_value > 0 {
                    wait_sems.push(graphics_timeline);
                    wait_vals.push(final_graphics_timeline_value);
                }
                if final_compute_timeline_value > 0 {
                    wait_sems.push(compute_timeline);
                    wait_vals.push(final_compute_timeline_value);
                }
                if !wait_sems.is_empty() {
                    let wait_info = vk::SemaphoreWaitInfo::default()
                        .semaphores(&wait_sems)
                        .values(&wait_vals);
                    // SAFETY: Waiting for all submitted timeline semaphore values to complete on GPU.
                    unsafe { self.ctx.device.wait_semaphores(&wait_info, u64::MAX)? };
                }
                Ok(())
            };

            let run_res = run_segments();
            if run_res.is_err() {
                // SAFETY: Ensuring GPU work is idle before freeing command buffers and semaphores on error.
                let _ = unsafe { self.ctx.device.device_wait_idle() };
            }
            for (pool, cmd) in allocated_cmds {
                // SAFETY: Command buffers have completed execution or device is idle.
                unsafe { self.ctx.device.free_command_buffers(pool, &[cmd]) };
            }
            // SAFETY: Timeline semaphores are no longer in use after wait_semaphores / device_wait_idle.
            unsafe {
                self.ctx.device.destroy_semaphore(compute_timeline, None);
                self.ctx.device.destroy_semaphore(graphics_timeline, None);
            }
            run_res?;
        }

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
                self.canvas_pool
                    .commit_history_frame(&spec.desc.name, compiled.final_state_of(res_id));
            }
        }

        let max_msaa = plan
            .canvases
            .iter()
            .map(|c| u32::from(c.msaa_samples))
            .max()
            .unwrap_or(1);
        let total_us = frame_start.elapsed().as_micros() as u64;
        let shadow_resolution = plan.infer_shadow_resolution(viewport_width, viewport_height);
        let snapshot = compiled.build_diagnostics_snapshot(
            &pass_stats,
            self.canvas_pool.vram_bytes(),
            shadow_resolution,
            Some((viewport_width, viewport_height)),
            Some((viewport_width, viewport_height)),
            max_msaa,
            CullingDiagnostics::default(),
            total_us,
        );
        let mut final_states = BTreeMap::new();
        for idx in 0..plan.canvases.len() {
            let canvas_id = CanvasId::new(idx as u32);
            if let Some(state) = compiled.final_state_of_canvas(canvas_id) {
                final_states.insert(canvas_id, state);
            }
        }
        self.last_canvas_final_states = final_states;
        self.last_compiled_aliasing_plan = compiled.memory_aliasing_plan().clone();
        self.last_unaliased_transient_vram_bytes = unaliased_transient_vram_bytes;
        self.last_diagnostics = snapshot.clone();
        self.frame_count = self.frame_count.saturating_add(1);

        Ok(SegmentedSubmitReport {
            diagnostics: snapshot,
            async_compute_diagnostics: async_diag,
            submitted_segment_count,
            cross_queue_sync_count,
            qfot_barrier_pair_count: qfot_pair_count,
            folded_same_queue_barriers,
            used_timeline_semaphore: use_timeline_segments,
            final_graphics_timeline_value,
            final_compute_timeline_value,
        })
    }

    pub fn destroy(&mut self) {
        if let Some(mut staging) = self.staging_ring.take() {
            staging.destroy(&self.ctx.device);
        }
        if let Some(mut ring) = self.frame_ring.take() {
            ring.destroy(&self.ctx.device);
        }
        self.last_frame_ticket = None;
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

fn build_pending_history_init_spec(
    compiled: &CompiledRenderGraph,
    name: String,
    res_id: ResourceId,
) -> Option<PendingHistoryInitSpec> {
    let (first_exec_idx, _) = compiled.resource_lifetime(res_id)?;
    let first_pass = *compiled.execution_order().get(first_exec_idx as usize)?;
    let first_consumer_domain = compiled.pass_queue_domain(first_pass);
    let first_consumer_segment = compiled
        .submission_segments()
        .iter()
        .position(|seg| seg.passes.contains(&first_pass))?;
    let target_state = compiled
        .barriers_for_pass(first_pass)
        .iter()
        .find(|barrier| barrier.resource == res_id)
        .map_or(ResourceState::TransferDst, |barrier| barrier.new_state);
    Some(PendingHistoryInitSpec {
        name,
        resource: res_id,
        first_consumer_segment,
        first_consumer_pass: first_pass,
        first_consumer_domain,
        target_state,
    })
}

fn record_history_inits_and_qfot_releases(
    device: &ash::Device,
    canvas_pool: &mut CanvasPool,
    cmd: vk::CommandBuffer,
    pending_history_inits: &[PendingHistoryInitSpec],
    qfot_transfers: &[HistoryInitQfotTransfer],
    resource_map: &BTreeMap<ResourceId, ResolvedCanvas>,
) -> RenderResult<()> {
    for init in pending_history_inits {
        canvas_pool.ensure_history_previous_initialized(device, cmd, &init.name)?;
    }
    if !qfot_transfers.is_empty() {
        let mut release_barriers: Vec<vk::ImageMemoryBarrier2<'_>> =
            Vec::with_capacity(qfot_transfers.len());
        for transfer in qfot_transfers {
            if let Some(resolved) = resource_map.get(&transfer.resource) {
                let (new_layout, _, _) = transfer.target_state.to_vk_sync();
                release_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                        .dst_access_mask(vk::AccessFlags2::NONE)
                        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                        .new_layout(new_layout)
                        .src_queue_family_index(transfer.src_qf)
                        .dst_queue_family_index(transfer.dst_qf)
                        .image(resolved.image)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: resolved.aspect,
                            base_mip_level: 0,
                            level_count: resolved.mip_levels.max(1),
                            base_array_layer: 0,
                            layer_count: resolved.array_layers.max(1),
                        }),
                );
            }
        }
        if !release_barriers.is_empty() {
            let dep_info = vk::DependencyInfo::default().image_memory_barriers(&release_barriers);
            // SAFETY: Recording QFOT release barriers after history clear on graphics queue family.
            unsafe {
                device.cmd_pipeline_barrier2(cmd, &dep_info);
            }
        }
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn record_single_pass_with_barriers<F>(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    plan: &StrategyFramePlan,
    compiled: &CompiledRenderGraph,
    pass_id: PassId,
    exec_idx: u32,
    viewport_width: u32,
    viewport_height: u32,
    resource_map: &BTreeMap<ResourceId, ResolvedCanvas>,
    canvas_map: &BTreeMap<CanvasId, ResolvedCanvas>,
    history_prev_map: &BTreeMap<CanvasId, ResolvedCanvas>,
    canvas_mip_views: &BTreeMap<(CanvasId, u32), vk::ImageView>,
    buffer_map: &BTreeMap<BindlessBufferHandle, vk::Buffer>,
    resource_to_vk_buffer: &BTreeMap<ResourceId, vk::Buffer>,
    slot_members: &BTreeMap<u32, Vec<ResourceId>>,
    res_to_slot: &BTreeMap<ResourceId, u32>,
    transient_aliasing_plan: &MemoryAliasingPlan,
    use_dedicated_async_qfot: bool,
    after_timeline_wait: bool,
    graphics_queue_family: u32,
    compute_queue_family: u32,
    history_qfot_acquires: &BTreeMap<(PassId, ResourceId), HistoryInitQfotTransfer>,
    record_pass: &mut F,
    pass_stats: &mut Vec<(PassId, PassExecutionStats)>,
) -> RenderResult<usize>
where
    F: FnMut(&mut PassExecutionContext<'_>) -> RenderResult<PassExecutionStats>,
{
    let pass_desc = plan.passes.get(pass_id.0 as usize);
    let pass_kind = compiled.pass_kind(pass_id);
    let pass_name = compiled.pass_name(pass_id).unwrap_or("<unknown>");

    if let Some(desc) = pass_desc {
        for binding in &desc.buffer_accesses {
            let Some(&vk_buf) = buffer_map.get(&binding.buffer) else {
                return Err(RenderError::InvalidInput(format!(
                    "pass '{pass_name}' buffer_accesses references unbound buffer {}",
                    binding.buffer
                )));
            };
            if vk_buf == vk::Buffer::null() {
                return Err(RenderError::InvalidInput(format!(
                    "pass '{pass_name}' buffer_accesses buffer {} resolved to null vk::Buffer",
                    binding.buffer
                )));
            }
        }
    }

    let planned = compiled.barriers_for_pass(pass_id);
    let planned_alias = compiled.alias_barriers_for_pass(pass_id);
    let planned_buffers = compiled.buffer_barriers_for_pass(pass_id);
    let planned_qfot_acquire = compiled.qfot_acquire_barriers_for_pass(pass_id);
    let planned_qfot_release = compiled.qfot_release_barriers_for_pass(pass_id);

    let mut memory_barriers: Vec<vk::MemoryBarrier2<'_>> = Vec::with_capacity(planned_alias.len());
    let mut alias_sync_by_res: BTreeMap<ResourceId, (vk::PipelineStageFlags2, vk::AccessFlags2)> =
        BTreeMap::new();
    for alias_b in planned_alias {
        memory_barriers.push(alias_b.to_vk_memory_barrier2());
        alias_sync_by_res
            .entry(alias_b.acquired_resource)
            .and_modify(|(s, a)| {
                *s |= alias_b.src_stage;
                *a |= alias_b.src_access;
            })
            .or_insert((alias_b.src_stage, alias_b.src_access));
    }

    for alloc in &transient_aliasing_plan.allocations {
        if alloc.first_pass != exec_idx || alloc.aliased_predecessors.is_empty() {
            continue;
        }
        let acquired_slot_id = alloc.resource.0;
        let mut src_stage = vk::PipelineStageFlags2::empty();
        let mut src_access = vk::AccessFlags2::empty();
        for prev_slot_res in &alloc.aliased_predecessors {
            if let Some(prev_members) = slot_members.get(&prev_slot_res.0) {
                for &prev_res in prev_members {
                    let prev_final = compiled.final_state_of(prev_res);
                    if prev_final != ResourceState::Undefined {
                        let (_, st, ac) = prev_final.to_vk_sync();
                        src_stage |= st;
                        if prev_final.is_write() {
                            src_access |= ac;
                        }
                    }
                }
            }
        }
        if src_stage.is_empty() {
            continue;
        }
        let mut dst_stage = vk::PipelineStageFlags2::empty();
        let mut dst_access = vk::AccessFlags2::empty();
        for barrier in planned {
            if res_to_slot.get(&barrier.resource) == Some(&acquired_slot_id) {
                let (_, st, ac) = barrier.new_state.to_vk_sync();
                dst_stage |= st;
                dst_access |= ac;
                alias_sync_by_res
                    .entry(barrier.resource)
                    .and_modify(|(s, a)| {
                        *s |= src_stage;
                        *a |= src_access;
                    })
                    .or_insert((src_stage, src_access));
            }
        }
        if !dst_stage.is_empty() {
            memory_barriers.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(src_stage)
                    .src_access_mask(src_access)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access),
            );
        }
    }

    let mut image_barriers: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::with_capacity(
        planned.len() + planned_qfot_acquire.len() + history_qfot_acquires.len(),
    );
    let mut consumed_history_qfot: BTreeSet<ResourceId> = BTreeSet::new();
    for barrier in planned {
        let Some(resolved) = resource_map.get(&barrier.resource) else {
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
            let res_name = compiled
                .resource_name(barrier.resource)
                .unwrap_or("<unknown>");
            return Err(RenderGraphError::MissingImageBinding {
                pass: pass_name.to_owned(),
                resource: res_name.to_owned(),
            }
            .into());
        }
        if let Some(transfer) = history_qfot_acquires.get(&(pass_id, barrier.resource)) {
            let (new_layout, dst_stage, dst_access) = transfer.target_state.to_vk_sync();
            image_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(new_layout)
                    .src_queue_family_index(transfer.src_qf)
                    .dst_queue_family_index(transfer.dst_qf)
                    .image(resolved.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: resolved.aspect,
                        base_mip_level: 0,
                        level_count: resolved.mip_levels.max(1),
                        base_array_layer: 0,
                        layer_count: resolved.array_layers.max(1),
                    }),
            );
            consumed_history_qfot.insert(barrier.resource);
            continue;
        }
        let desc = barrier.to_image_barrier_desc_with_subresource(
            resolved.image,
            resolved.mip_levels.max(1),
            resolved.array_layers,
        );
        let mut src_stage = desc.src_stage;
        let mut src_access = desc.src_access;
        if desc.old_layout == vk::ImageLayout::UNDEFINED
            && let Some(&(merged_stage, merged_access)) = alias_sync_by_res.get(&barrier.resource)
        {
            src_stage = if src_stage == vk::PipelineStageFlags2::TOP_OF_PIPE {
                merged_stage
            } else {
                src_stage | merged_stage
            };
            src_access |= merged_access;
        }
        image_barriers.push(
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(desc.dst_stage)
                .dst_access_mask(desc.dst_access)
                .old_layout(desc.old_layout)
                .new_layout(desc.new_layout)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(desc.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: desc.aspect,
                    base_mip_level: 0,
                    level_count: desc.mip_levels.max(1),
                    base_array_layer: 0,
                    layer_count: desc.array_layers.max(1),
                }),
        );
    }
    for (&(target_pass, res_id), transfer) in history_qfot_acquires {
        if target_pass != pass_id || consumed_history_qfot.contains(&res_id) {
            continue;
        }
        if let Some(resolved) = resource_map.get(&res_id) {
            let (new_layout, dst_stage, dst_access) = transfer.target_state.to_vk_sync();
            image_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::NONE)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(dst_stage)
                    .dst_access_mask(dst_access)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(new_layout)
                    .src_queue_family_index(transfer.src_qf)
                    .dst_queue_family_index(transfer.dst_qf)
                    .image(resolved.image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: resolved.aspect,
                        base_mip_level: 0,
                        level_count: resolved.mip_levels.max(1),
                        base_array_layer: 0,
                        layer_count: resolved.array_layers.max(1),
                    }),
            );
        }
    }

    let mut buffer_barriers: Vec<vk::BufferMemoryBarrier2<'_>> =
        Vec::with_capacity(planned_buffers.len() + planned_qfot_acquire.len());
    for barrier in planned_buffers {
        let Some(&vk_buf) = resource_to_vk_buffer.get(&barrier.resource) else {
            let res_name = compiled
                .resource_name(barrier.resource)
                .unwrap_or("<unknown>");
            return Err(RenderGraphError::MissingBufferBinding {
                pass: pass_name.to_owned(),
                resource: res_name.to_owned(),
            }
            .into());
        };
        if vk_buf == vk::Buffer::null() {
            let res_name = compiled
                .resource_name(barrier.resource)
                .unwrap_or("<unknown>");
            return Err(RenderGraphError::MissingBufferBinding {
                pass: pass_name.to_owned(),
                resource: res_name.to_owned(),
            }
            .into());
        }
        let desc = barrier.to_buffer_barrier_desc(vk_buf);
        buffer_barriers.push(
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(desc.src_stage)
                .src_access_mask(desc.src_access)
                .dst_stage_mask(desc.dst_stage)
                .dst_access_mask(desc.dst_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(desc.buffer)
                .offset(desc.offset)
                .size(desc.size),
        );
    }

    let domain_qf = |domain: QueueDomain| match domain {
        QueueDomain::Graphics => graphics_queue_family,
        QueueDomain::AsyncCompute => compute_queue_family,
    };
    let mut folded_count = 0_usize;

    for acquire in planned_qfot_acquire {
        let src_qf = domain_qf(acquire.src_domain);
        let dst_qf = domain_qf(acquire.dst_domain);
        if use_dedicated_async_qfot && src_qf != dst_qf {
            if let Some(resolved) = resource_map.get(&acquire.resource)
                && let Some(img_b) = acquire.to_vk_image_barrier2(
                    resolved.image,
                    resolved.mip_levels.max(1),
                    resolved.array_layers,
                    src_qf,
                    dst_qf,
                )
            {
                image_barriers.push(img_b);
            } else if let Some(&vk_buf) = resource_to_vk_buffer.get(&acquire.resource)
                && let Some(buf_b) = acquire.to_vk_buffer_barrier2(vk_buf, src_qf, dst_qf)
            {
                buffer_barriers.push(buf_b);
            }
        } else {
            let release = compiled
                .qfot_release_by_pair_id(acquire.pair_id)
                .unwrap_or(*acquire);
            if let Some(resolved) = resource_map.get(&acquire.resource)
                && let Some(img_b) = PlannedQfotBarrier::fold_same_queue_image_barrier2(
                    release,
                    *acquire,
                    resolved.image,
                    resolved.mip_levels.max(1),
                    resolved.array_layers,
                    after_timeline_wait,
                )
            {
                image_barriers.push(img_b);
                folded_count += 1;
            } else if let Some(&vk_buf) = resource_to_vk_buffer.get(&acquire.resource)
                && let Some(buf_b) = PlannedQfotBarrier::fold_same_queue_buffer_barrier2(
                    release,
                    *acquire,
                    vk_buf,
                    after_timeline_wait,
                )
            {
                buffer_barriers.push(buf_b);
                folded_count += 1;
            }
        }
    }

    if !memory_barriers.is_empty() || !buffer_barriers.is_empty() || !image_barriers.is_empty() {
        let dep_info = vk::DependencyInfo::default()
            .memory_barriers(&memory_barriers)
            .buffer_memory_barriers(&buffer_barriers)
            .image_memory_barriers(&image_barriers);
        // SAFETY: Recording validated Synchronization2 barriers into active command buffer.
        unsafe {
            device.cmd_pipeline_barrier2(cmd, &dep_info);
        }
    }

    let pass_start = Instant::now();
    let pass_result = if pass_kind == PassKind::Graphics
        && let Some(desc) = pass_desc
        && (!desc.color_attachments.is_empty() || desc.depth_stencil_attachment.is_some())
    {
        match begin_dynamic_rendering_for_pass(
            device,
            cmd,
            desc,
            canvas_map,
            (viewport_width, viewport_height),
            None,
        ) {
            Ok(render_extent) => {
                let mut ctx = PassExecutionContext {
                    device,
                    cmd,
                    pass_id,
                    pass_name,
                    pass_kind,
                    pass_desc: Some(desc),
                    viewport_extent: render_extent,
                    canvas_map,
                    history_prev_map,
                    resource_map,
                    canvas_mip_views,
                };
                let res = record_pass(&mut ctx);
                // SAFETY: Matching cmd_begin_rendering on the same command buffer.
                unsafe {
                    device.cmd_end_rendering(cmd);
                }
                res
            }
            Err(err) => Err(err),
        }
    } else {
        let mut ctx = PassExecutionContext {
            device,
            cmd,
            pass_id,
            pass_name,
            pass_kind,
            pass_desc,
            viewport_extent: (viewport_width, viewport_height),
            canvas_map,
            history_prev_map,
            resource_map,
            canvas_mip_views,
        };
        record_pass(&mut ctx)
    };

    let mut stats = pass_result?;
    if stats.cpu_record_time_us == 0 {
        stats.cpu_record_time_us = pass_start.elapsed().as_micros() as u64;
    }
    pass_stats.push((pass_id, stats));

    if use_dedicated_async_qfot && !planned_qfot_release.is_empty() {
        let mut release_images: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::new();
        let mut release_buffers: Vec<vk::BufferMemoryBarrier2<'_>> = Vec::new();
        for release in planned_qfot_release {
            let src_qf = domain_qf(release.src_domain);
            let dst_qf = domain_qf(release.dst_domain);
            if src_qf == dst_qf {
                continue;
            }
            if let Some(resolved) = resource_map.get(&release.resource)
                && let Some(img_b) = release.to_vk_image_barrier2(
                    resolved.image,
                    resolved.mip_levels.max(1),
                    resolved.array_layers,
                    src_qf,
                    dst_qf,
                )
            {
                release_images.push(img_b);
            } else if let Some(&vk_buf) = resource_to_vk_buffer.get(&release.resource)
                && let Some(buf_b) = release.to_vk_buffer_barrier2(vk_buf, src_qf, dst_qf)
            {
                release_buffers.push(buf_b);
            }
        }
        if !release_images.is_empty() || !release_buffers.is_empty() {
            let dep_info = vk::DependencyInfo::default()
                .buffer_memory_barriers(&release_buffers)
                .image_memory_barriers(&release_images);
            // SAFETY: Recording QFOT release barriers after producer pass on source queue family.
            unsafe {
                device.cmd_pipeline_barrier2(cmd, &dep_info);
            }
        }
    }

    Ok(folded_count)
}

fn map_load_op<T>(op: LoadOp<T>) -> vk::AttachmentLoadOp {
    match op {
        LoadOp::Load => vk::AttachmentLoadOp::LOAD,
        LoadOp::Clear(_) => vk::AttachmentLoadOp::CLEAR,
        LoadOp::DontCare => vk::AttachmentLoadOp::DONT_CARE,
    }
}

fn map_store_op(op: StoreOp) -> vk::AttachmentStoreOp {
    match op {
        StoreOp::Store => vk::AttachmentStoreOp::STORE,
        StoreOp::DontCare => vk::AttachmentStoreOp::DONT_CARE,
    }
}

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

struct ResolvedInspectionPlan {
    pass_id: PassId,
    pass_name: String,
    canvas_id: CanvasId,
    canvas_name: String,
    format: CanvasFormat,
    dimension: CanvasDimension,
    target: PassInspectionTarget,
}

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

fn destroy_indexed_pending(device: &ash::Device, pending: Vec<(usize, PendingCaptureReadback)>) {
    for (_, item) in pending {
        item.destroy(device);
    }
}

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

fn resolve_pass_written_canvas(
    plan: &StrategyFramePlan,
    pass: &PassDesc,
    requested_canvas: Option<&str>,
) -> RenderResult<(CanvasId, ResourceState)> {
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

    cmd_transition_image(
        &ctx.device,
        cmd,
        ImageBarrierDesc {
            image: resolved.image,
            aspect: resolved.aspect,
            old_layout: src_layout,
            new_layout: write_layout,
            src_stage,
            src_access: vk::AccessFlags2::NONE,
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
