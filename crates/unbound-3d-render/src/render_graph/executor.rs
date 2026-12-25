//! `RenderGraph` GPU 执行器：自动驱动瞬态画布分配与别名复用、跨帧 `History` Ping-Pong、
//! `Synchronization2` 同步屏障以及 Graphics（Dynamic Rendering MRT + Depth/Stencil）与 Compute 混排。

use std::collections::BTreeMap;
use std::time::Instant;

use ash::vk;

use crate::contract::pass_desc::{CanvasId, CanvasLifetime, LoadOp, PassDesc, PassKind, StoreOp};
use crate::contract::strategy::StrategyFramePlan;
use crate::diagnostics::{CullingDiagnostics, RenderDiagnosticsSnapshot};
use crate::error::{RenderError, RenderResult};
use crate::render_graph::canvas_pool::{
    CanvasPool, CanvasResourceSpec, ResolvedCanvas, TransientSlotKey, canvas_usage_to_vk,
};
use crate::render_graph::{
    CompiledRenderGraph, PassExecutionStats, PassId, RenderGraphError, ResourceId,
};
use crate::vk_helpers::{DeviceContext, ImageBarrierDesc, cmd_transition_images};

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
}

impl PassExecutionContext<'_> {
    /// 按 [`CanvasId`] 查询当前帧解析后的物理画布句柄（含瞬态别名画布与 `History` 当前写入槽位）。
    #[must_use]
    pub fn canvas(&self, id: CanvasId) -> Option<ResolvedCanvas> {
        self.canvas_map.get(&id).copied()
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
        }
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

    /// 纯 CPU 编译指定 [`StrategyFramePlan`]（自动注入当前池中已有 `History` 画布的上一帧语义状态）。
    pub fn compile_plan(
        &self,
        plan: &StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
    ) -> Result<CompiledRenderGraph, RenderGraphError> {
        let history_states = self.canvas_pool.history_prev_states();
        CompiledRenderGraph::from_strategy_plan(
            plan,
            viewport_width,
            viewport_height,
            &history_states,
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
        mut record_pass: F,
    ) -> RenderResult<RenderDiagnosticsSnapshot>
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
            let usage = canvas_usage_to_vk(desc.usage);
            let pair = self
                .canvas_pool
                .ensure_history_canvas(&self.ctx, &desc.name, key, usage)?;
            history_resolved.insert(canvas_id, pair);
        }
        self.canvas_pool
            .retain_history_pairs(&self.ctx.device, &active_history_names);

        // 2. 基于最新 History 状态编译 RenderGraph（拓扑排序、环检测、冲突校验、死 Pass 剔除、别名规划）。
        let compiled = self.compile_plan(plan, viewport_width, viewport_height)?;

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
            let usage = canvas_usage_to_vk(spec.desc.usage);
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
                    }
                }
            } else if let Some(slot_id) = compiled.alias_slot_of(res_id)
                && let Some(&resolved) = slot_resolved.get(&slot_id)
            {
                resource_map.insert(res_id, resolved);
                canvas_map.insert(spec.canvas_id, resolved);
            }
        }

        // 5. 按拓扑顺序逐 Pass 发射 Synchronization2 屏障并执行录制回调。
        let mut pass_stats = Vec::with_capacity(compiled.execution_order().len());
        for &pass_id in compiled.execution_order() {
            let planned = compiled.barriers_for_pass(pass_id);
            if !planned.is_empty() {
                let mut barrier_descs: Vec<ImageBarrierDesc> = Vec::with_capacity(planned.len());
                for barrier in planned {
                    let Some(resolved) = resource_map.get(&barrier.resource) else {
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
                        1,
                        resolved.array_layers,
                    ));
                }
                cmd_transition_images(&self.ctx.device, cmd, &barrier_descs);
            }

            let pass_desc = plan.passes.get(pass_id.0 as usize);
            let pass_kind = compiled.pass_kind(pass_id);
            let pass_name = compiled.pass_name(pass_id).unwrap_or("<unknown>");
            let pass_start = Instant::now();

            let mut stats = if pass_kind == PassKind::Graphics
                && let Some(desc) = pass_desc
                && (!desc.color_attachments.is_empty() || desc.depth_stencil_attachment.is_some())
            {
                let render_extent = begin_dynamic_rendering_for_pass(
                    &self.ctx.device,
                    cmd,
                    desc,
                    &canvas_map,
                    (viewport_width, viewport_height),
                )?;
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
                };
                let res = record_pass(&mut ctx);
                unsafe {
                    self.ctx.device.cmd_end_rendering(cmd);
                }
                res?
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
                };
                record_pass(&mut ctx)?
            };

            if stats.cpu_record_time_us == 0 {
                stats.cpu_record_time_us = pass_start.elapsed().as_micros() as u64;
            }
            pass_stats.push((pass_id, stats));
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
                self.canvas_pool
                    .commit_history_frame(&spec.desc.name, compiled.final_state_of(res_id));
            }
        }

        // 7. 构建并缓存确定性 RenderDiagnosticsSnapshot。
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
        Ok(snapshot)
    }

    /// 显式释放执行器画布池内全部 Vulkan 图像与设备内存（可幂等重复调用）。
    pub fn destroy(&mut self) {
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

        let mut info = vk::RenderingAttachmentInfo::default()
            .image_view(resolved.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(map_load_op(att.load_op))
            .store_op(map_store_op(att.store_op))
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

        depth_info = Some(
            vk::RenderingAttachmentInfo::default()
                .image_view(resolved.view)
                .image_layout(ds_layout)
                .load_op(map_load_op(ds.depth_load_op))
                .store_op(map_store_op(ds.depth_store_op))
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
