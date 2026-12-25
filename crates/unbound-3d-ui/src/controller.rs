//! 通用 `AppEvent` 驱动的 3D 视口交互控制器（[`Viewport3DController`]）与布局挂载助手。
//!
//! 本模块不依赖任何已废弃的 `AppEvent::Viewport3D` 硬编码分支，而是直接消费 `unbound-app`
//! 通用 [`AppEvent`] 并读取 `ctx.modifiers()` 完成：
//! - 轨道旋转 / 视图平面平移 / 滚轮缩放（支持 Standard / Blender / Maya 三套 DCC 导航预设）；
//! - 跨边界指针捕获（`ctx.request_capture` / `ctx.release_capture`）与中键/滚轮冒泡抑制；
//! - `OrientationGizmo3D` 六向轴端点击、`Viewport3DToolbar` 按钮点击与统计叠层折叠切换；
//! - 聚焦视口时的键盘快捷键（`F` 聚焦、`R` 重置、`5` 投影切换、`1`/`3`/`7` 及 `Ctrl+1/3/7` 六向视图）；
//! - 通过 [`ViewBuilder::custom_viewport_with_overlay`] 与 [`ViewBuilder::custom_layout_widget`] 完成声明式挂载。

use unbound_3d_core::ViewPreset;
use unbound_app::prelude::{CustomLayoutEmitContext, NodeId, RawNodeDesc};
use unbound_app::{AppContext, AppEvent, AppKey, KeyDiscriminator, Modifiers, ViewBuilder};
use unbound_math::Vec2;
use unbound_widgets::{PerformanceSnapshot, TextCtx, ViewportId, WidgetOutput};

use crate::orientation_gizmo_3d::GizmoAxis;
use crate::state::{Viewport3DDirtyMask, Viewport3DState};
use crate::viewport_3d::{
    Viewport3DDesc, Viewport3DEvent, Viewport3DPointerTracker, normalize_dpi_scale,
};
use crate::viewport_3d_stats_overlay::VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET;
use crate::viewport_3d_toolbar::{
    Viewport3DToolbarAction, cycle_shading_mode, cycle_shading_mode_prev, toolbar_action_to_event,
};

/// 单个 3D 视口及其内置 HUD 子控件在场景树中的节点键绑定表。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DNodeBindings {
    /// 主视口表面节点键。
    pub viewport_node: u64,
    /// 可选 `OrientationGizmo3D` 基节点键（默认与 `viewport_node` 共用或独立节点）。
    pub gizmo_node: Option<u64>,
    /// 可选 `Viewport3DToolbar` 基节点键（默认与 `viewport_node` 共用或独立节点）。
    pub toolbar_node: Option<u64>,
    /// 可选 `Viewport3DStatsOverlay` 基节点键（默认与 `viewport_node` 共用或独立节点）。
    pub stats_node: Option<u64>,
}

impl Viewport3DNodeBindings {
    /// 创建单节点统一绑定（主视口与内嵌 HUD 共用同一个基节点键）。
    #[must_use]
    pub const fn single_node(viewport_node: u64) -> Self {
        Self {
            viewport_node,
            gizmo_node: Some(viewport_node),
            toolbar_node: Some(viewport_node),
            stats_node: Some(viewport_node),
        }
    }

    /// 分别指定独立覆盖层子控件的节点键。
    #[must_use]
    pub const fn with_overlay_nodes(
        viewport_node: u64,
        gizmo_node: Option<u64>,
        toolbar_node: Option<u64>,
        stats_node: Option<u64>,
    ) -> Self {
        Self {
            viewport_node,
            gizmo_node,
            toolbar_node,
            stats_node,
        }
    }
}

/// 裸 `PointerMove` 路径触发有效拖拽的逻辑像素阈值（与宿主默认 `drag_slop` 对齐）。
const DRAG_SLOP_LOGICAL_PX: f32 = 4.0;

/// 用于对同一渲染帧内多次高频事件去重的性能快照指纹。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PerfSnapshotFingerprint {
    frame_ms_bits: u32,
    frame_ms_avg_bits: u32,
    frame_ms_p95_bits: u32,
    fps_bits: u32,
    budget_ms_bits: u32,
    is_idle: bool,
    history_len: usize,
    last_work_ms_bits: u32,
    last_interval_ms_bits: u32,
    submitted_primitives: u32,
    draw_calls: u32,
    upload_bytes: u32,
}

impl PerfSnapshotFingerprint {
    fn from_snapshot(snapshot: &PerformanceSnapshot) -> Self {
        let (last_work_ms_bits, last_interval_ms_bits) = snapshot
            .history
            .last()
            .map_or((0, 0), |s| (s.work_ms.to_bits(), s.interval_ms.to_bits()));
        Self {
            frame_ms_bits: snapshot.frame_ms.to_bits(),
            frame_ms_avg_bits: snapshot.frame_ms_avg.to_bits(),
            frame_ms_p95_bits: snapshot.frame_ms_p95.to_bits(),
            fps_bits: snapshot.fps.to_bits(),
            budget_ms_bits: snapshot.budget_ms.to_bits(),
            is_idle: snapshot.is_idle,
            history_len: snapshot.history.len(),
            last_work_ms_bits,
            last_interval_ms_bits,
            submitted_primitives: snapshot.submitted_primitives,
            draw_calls: snapshot.draw_calls,
            upload_bytes: snapshot.upload_bytes,
        }
    }
}

/// 消费通用 [`AppEvent`] 与 `ctx.modifiers()` 的 3D 视口事件控制器。
#[derive(Debug, Clone)]
pub struct Viewport3DController {
    viewport_id: ViewportId,
    bindings: Viewport3DNodeBindings,
    tracker: Viewport3DPointerTracker,
    dpi_scale: f32,
    drag_started: bool,
    press_pos: Option<Vec2>,
    last_perf_fingerprint: Option<PerfSnapshotFingerprint>,
}

impl Viewport3DController {
    /// 为指定 [`ViewportId`] 与主视口节点键创建事件控制器。
    #[must_use]
    pub fn new(viewport_id: ViewportId, viewport_node: u64) -> Self {
        Self {
            viewport_id,
            bindings: Viewport3DNodeBindings::single_node(viewport_node),
            tracker: Viewport3DPointerTracker::default(),
            dpi_scale: 1.0,
            drag_started: false,
            press_pos: None,
            last_perf_fingerprint: None,
        }
    }

    /// 使用显式子控件节点绑定创建控制器（适用于 `custom_viewport_with_overlay` 多子控件布局）。
    #[must_use]
    pub fn with_bindings(viewport_id: ViewportId, bindings: Viewport3DNodeBindings) -> Self {
        Self {
            viewport_id,
            bindings,
            tracker: Viewport3DPointerTracker::default(),
            dpi_scale: 1.0,
            drag_started: false,
            press_pos: None,
            last_perf_fingerprint: None,
        }
    }

    /// 返回关联视口标识。
    #[must_use]
    pub const fn viewport_id(&self) -> ViewportId {
        self.viewport_id
    }

    /// 返回当前节点键绑定表。
    #[must_use]
    pub const fn bindings(&self) -> Viewport3DNodeBindings {
        self.bindings
    }

    /// 更新当前节点键绑定表。
    pub fn set_bindings(&mut self, bindings: Viewport3DNodeBindings) {
        self.bindings = bindings;
    }

    /// 更新当前有效 DPI 缩放系数（非有限或非正值忽略，极端正值钳制至安全区间）。
    pub fn set_dpi_scale(&mut self, dpi_scale: f32) {
        if dpi_scale.is_finite() && dpi_scale > 0.0 {
            self.dpi_scale = normalize_dpi_scale(dpi_scale);
        }
    }

    /// 返回当前生效的 DPI 缩放系数。
    #[must_use]
    pub const fn dpi_scale(&self) -> f32 {
        self.dpi_scale
    }

    /// 重置控制器内部瞬态交互状态（拖拽捕获、按下锚点与性能快照去重指纹），确保手势序列可确定性重放。
    pub fn reset_interaction(&mut self) {
        self.tracker.on_capture_lost();
        self.drag_started = false;
        self.press_pos = None;
        self.last_perf_fingerprint = None;
    }

    /// 返回底层独立指针追踪器的只读引用。
    #[must_use]
    pub const fn tracker(&self) -> &Viewport3DPointerTracker {
        &self.tracker
    }

    /// 返回底层独立指针追踪器的可变引用。
    pub fn tracker_mut(&mut self) -> &mut Viewport3DPointerTracker {
        &mut self.tracker
    }

    /// 将通用 [`AppEvent`] 结合当前 [`Viewport3DState`] 与 [`AppContext`]（含 `ctx.modifiers()`）
    /// 转换为零或多条 [`Viewport3DEvent`]，同时处理跨边界指针捕获与冒泡抑制。
    pub fn translate_app_event(
        &mut self,
        event: &AppEvent,
        state: &Viewport3DState,
        ctx: &mut AppContext,
    ) -> Vec<Viewport3DEvent> {
        let mut out = Vec::new();
        self.dispatch_app_event(event, state, ctx, |ev| out.push(ev));
        out
    }

    /// 零堆分配事件分发核心：将通用 [`AppEvent`] 翻译后逐条回调至 `emit`。
    pub fn dispatch_app_event<F>(
        &mut self,
        event: &AppEvent,
        state: &Viewport3DState,
        ctx: &mut AppContext,
        mut emit: F,
    ) where
        F: FnMut(Viewport3DEvent),
    {
        let modifiers = ctx.modifiers();

        match event {
            AppEvent::PointerDown {
                pos,
                target,
                button,
                ..
            } => {
                if *target == Some(self.bindings.viewport_node) {
                    self.tracker.set_config(state.navigation);
                    if self
                        .tracker
                        .on_pointer_down_with_modifiers(
                            self.viewport_id,
                            *button,
                            modifiers.shift,
                            modifiers.ctrl,
                            modifiers.alt,
                            *pos,
                        )
                        .is_some()
                    {
                        self.drag_started = false;
                        self.press_pos = Some(*pos);
                        ctx.request_capture(self.bindings.viewport_node);
                        ctx.stop_pointer_propagation();
                        // 按下仅建立捕获并按需停止自动转台，待越过 drag_slop 产生实际位移后再发射 DragStart。
                        if state.turntable_enabled {
                            emit(Viewport3DEvent::SetTurntable(false));
                        }
                    }
                }
            }
            AppEvent::PointerMove { pos, .. } => {
                if !pos.x.is_finite() || !pos.y.is_finite() {
                    return;
                }
                if self.tracker.active_viewport() == Some(self.viewport_id) {
                    self.tracker.set_config(state.navigation);
                    if self.drag_started {
                        if let Some(gesture_ev) = self.tracker.on_pointer_move(*pos, self.dpi_scale)
                        {
                            emit(Viewport3DEvent::Gesture(gesture_ev.gesture));
                        }
                    } else {
                        let scale = f64::from(normalize_dpi_scale(self.dpi_scale));
                        let passed_slop = self.press_pos.is_none_or(|origin| {
                            let dx = (f64::from(pos.x) - f64::from(origin.x)) / scale;
                            let dy = (f64::from(pos.y) - f64::from(origin.y)) / scale;
                            let dist = dx.hypot(dy);
                            dist.is_finite() && dist >= f64::from(DRAG_SLOP_LOGICAL_PX)
                        });
                        if passed_slop
                            && let Some(gesture_ev) =
                                self.tracker.on_pointer_move(*pos, self.dpi_scale)
                        {
                            self.drag_started = true;
                            if let Some(mode) = self.tracker.active_mode() {
                                emit(Viewport3DEvent::DragStart { mode });
                            }
                            emit(Viewport3DEvent::Gesture(gesture_ev.gesture));
                        }
                    }
                }
            }
            AppEvent::DragStart { node, pos, button } => {
                if self.tracker.active_viewport() == Some(self.viewport_id) {
                    // 此前已通过 PointerDown 建立捕获：越过 drag_slop 产生有效位移时首次发射 DragStart 与手势增量。
                    if self.tracker.active_button() == Some(*button) {
                        self.tracker.set_config(state.navigation);
                        ctx.stop_pointer_propagation();
                        if let Some(gesture_ev) = self.tracker.on_pointer_move(*pos, self.dpi_scale)
                        {
                            if !self.drag_started {
                                self.drag_started = true;
                                if let Some(mode) = self.tracker.active_mode() {
                                    emit(Viewport3DEvent::DragStart { mode });
                                }
                            }
                            emit(Viewport3DEvent::Gesture(gesture_ev.gesture));
                        }
                    }
                } else if *node == self.bindings.viewport_node {
                    // 未经前置 PointerDown 直接进入拖拽时，按当前导航预设与修饰符启动拖拽追踪。
                    self.tracker.set_config(state.navigation);
                    if let Some(mode) = self.tracker.on_pointer_down_with_modifiers(
                        self.viewport_id,
                        *button,
                        modifiers.shift,
                        modifiers.ctrl,
                        modifiers.alt,
                        *pos,
                    ) {
                        self.drag_started = true;
                        self.press_pos = Some(*pos);
                        ctx.request_capture(self.bindings.viewport_node);
                        ctx.stop_pointer_propagation();
                        emit(Viewport3DEvent::DragStart { mode });
                    }
                }
            }
            AppEvent::Drag { pos, .. } => {
                if self.tracker.active_viewport() == Some(self.viewport_id) {
                    self.tracker.set_config(state.navigation);
                    ctx.stop_pointer_propagation();
                    if let Some(gesture_ev) = self.tracker.on_pointer_move(*pos, self.dpi_scale) {
                        if !self.drag_started {
                            self.drag_started = true;
                            if let Some(mode) = self.tracker.active_mode() {
                                emit(Viewport3DEvent::DragStart { mode });
                            }
                        }
                        emit(Viewport3DEvent::Gesture(gesture_ev.gesture));
                    }
                }
            }
            AppEvent::PointerUp { button, .. } | AppEvent::DragEnd { button, .. } => {
                if self.tracker.active_viewport() == Some(self.viewport_id)
                    && self.tracker.on_pointer_up(*button)
                {
                    ctx.release_capture();
                    self.press_pos = None;
                    if self.drag_started {
                        self.drag_started = false;
                        emit(Viewport3DEvent::DragEnd);
                    }
                }
            }
            AppEvent::PointerCancel { .. } => {
                if self.tracker.active_viewport() == Some(self.viewport_id) {
                    self.tracker.on_capture_lost();
                    ctx.release_capture();
                    self.press_pos = None;
                    if self.drag_started {
                        self.drag_started = false;
                        emit(Viewport3DEvent::DragEnd);
                    }
                }
            }
            AppEvent::Wheel { delta, target, .. } => {
                if *target == Some(self.bindings.viewport_node) {
                    ctx.stop_pointer_propagation();
                    if let Some(gesture_ev) = Viewport3DPointerTracker::on_wheel_with_config(
                        self.viewport_id,
                        delta.y,
                        self.dpi_scale,
                        state.navigation,
                    ) {
                        emit(Viewport3DEvent::Gesture(gesture_ev.gesture));
                    }
                }
            }
            AppEvent::DoubleClick { node, .. } => {
                if *node == self.bindings.viewport_node {
                    emit(Viewport3DEvent::FocusBounds);
                }
            }
            AppEvent::Click { node, .. } => {
                if let Some(gizmo_base) = self.bindings.gizmo_node
                    && let Some(axis) = GizmoAxis::from_hit_node(gizmo_base, *node)
                {
                    emit(Viewport3DEvent::SnapPreset(
                        axis.view_preset_for_axis(state.up_axis()),
                    ));
                }
                if let Some(tb_base) = self.bindings.toolbar_node
                    && let Some(action) = Viewport3DToolbarAction::from_hit_node(tb_base, *node)
                {
                    emit(toolbar_action_to_event(action, state.shading_mode));
                }
            }
            AppEvent::Key {
                key,
                pressed: true,
                modifiers: key_mods,
            } => {
                // Esc 第 1 优先级：拖曳/连续编辑中途按下时立即释放捕获并无损回滚。
                if *key == AppKey::Escape && (self.drag_started || state.is_editing()) {
                    if self.tracker.active_viewport() == Some(self.viewport_id) {
                        self.tracker.on_capture_lost();
                        ctx.release_capture();
                    }
                    self.drag_started = false;
                    self.press_pos = None;
                    emit(Viewport3DEvent::CancelActiveEdit);
                } else if !ctx.is_text_input_active()
                    && let Some(ev) = translate_viewport_shortcut_with_state(
                        *key,
                        *key_mods,
                        false,
                        state.shading_mode,
                    )
                {
                    emit(ev);
                }
            }
            _ => {}
        }
    }

    /// 从 [`PerformanceSnapshot`] 提取帧耗时并进行同帧去重，驱动 [`Viewport3DState`] 的 DRS 状态机。
    ///
    /// 同一渲染帧内多次高频指针移动事件会命中相同快照指纹并被去重跳过；
    /// 空闲休眠唤醒帧（`is_idle == true`）及非正/非有限耗时样本将被直接忽略。
    pub fn sample_performance_snapshot(
        &mut self,
        snapshot: &PerformanceSnapshot,
        state: &mut Viewport3DState,
    ) -> bool {
        if snapshot.is_idle
            || !snapshot.frame_ms.is_finite()
            || snapshot.frame_ms <= 0.0
            || !snapshot.budget_ms.is_finite()
            || snapshot.budget_ms <= 0.0
        {
            return false;
        }
        let fingerprint = PerfSnapshotFingerprint::from_snapshot(snapshot);
        if self.last_perf_fingerprint == Some(fingerprint) {
            return false;
        }
        self.last_perf_fingerprint = Some(fingerprint);
        state.record_frame_timing(snapshot.frame_ms, snapshot.budget_ms, snapshot.is_idle)
    }

    /// 托管式事件处理入口：路由通用 [`AppEvent`]、驱动 [`Viewport3DState`]（含 `AppEvent::Tick`
    /// 与统计叠层折叠按钮），并在持续渲染事件上采样 `AppContext::performance_snapshot()` 驱动 DRS。
    ///
    /// 返回 `true` 表示视口状态发生变更，需要触发重绘。
    pub fn handle_app_event(
        &mut self,
        event: &AppEvent,
        state: &mut Viewport3DState,
        ctx: &mut AppContext,
    ) -> bool {
        let mut changed = false;

        // 处理统计叠层折叠切换点击。
        if let AppEvent::Click { node, .. } = event
            && let Some(stats_base) = self.bindings.stats_node
            && *node == stats_base.wrapping_add(VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET)
        {
            state.stats_collapsed = !state.stats_collapsed;
            state.mark_dirty(Viewport3DDirtyMask::HUD);
            changed = true;
        }

        let motion_policy = ctx.motion_policy();

        if let AppEvent::Tick { dt } = event {
            if state.tick(*dt, motion_policy) {
                changed = true;
            }
        } else {
            state.set_motion_policy(motion_policy);
            // 单次 AppEvent 最多翻译为 2 条 Viewport3DEvent（如 DragStart + Gesture 或 Gizmo + Toolbar），
            // 使用定长栈缓冲避免高频 PointerMove/Drag 路径每次触发堆分配。
            let mut inline_events: [Option<Viewport3DEvent>; 2] = [None, None];
            let mut inline_len = 0usize;
            let mut overflow_events: Vec<Viewport3DEvent> = Vec::new();
            self.dispatch_app_event(event, state, ctx, |ev| {
                if let Some(slot) = inline_events.get_mut(inline_len) {
                    *slot = Some(ev);
                    inline_len += 1;
                } else {
                    overflow_events.push(ev);
                }
            });
            for ev in inline_events[..inline_len].iter().flatten() {
                if state.apply_event(ev) {
                    changed = true;
                }
            }
            for ev in &overflow_events {
                if state.apply_event(ev) {
                    changed = true;
                }
            }
        }

        if matches!(
            event,
            AppEvent::Tick { .. }
                | AppEvent::PointerMove { .. }
                | AppEvent::DragStart { .. }
                | AppEvent::Drag { .. }
        ) && self.sample_performance_snapshot(ctx.performance_snapshot(), state)
        {
            changed = true;
        }

        changed
    }
}

/// 当前视口快捷键作用域状态（BG-09）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortcutScope {
    /// 非输入聚焦态：视口与全局单键快捷键正常生效。
    Active,
    /// 输入框或 IME 激活态：单键视口快捷键与全局撤销/重做自动暂停。
    SuspendedInputFocused,
}

/// 根据 [`AppContext`] 焦点文本输入状态推导当前快捷键作用域。
#[must_use]
pub fn shortcut_scope(ctx: &AppContext) -> ShortcutScope {
    if ctx.is_text_input_active() {
        ShortcutScope::SuspendedInputFocused
    } else {
        ShortcutScope::Active
    }
}

/// 将聚焦视口时的标准 3D 快捷键（`F`/`R`/`5`/`1`/`3`/`7` 与 `Ctrl+1/3/7`）映射为 [`Viewport3DEvent`]。
#[must_use]
pub fn translate_viewport_shortcut(key: AppKey, modifiers: Modifiers) -> Option<Viewport3DEvent> {
    if modifiers.alt || modifiers.meta {
        return None;
    }
    match key {
        AppKey::Character(ch) => match ch.to_ascii_lowercase() {
            'f' if !modifiers.ctrl => Some(Viewport3DEvent::FocusBounds),
            'r' if !modifiers.ctrl => Some(Viewport3DEvent::ResetCamera),
            '5' if !modifiers.ctrl => Some(Viewport3DEvent::ToggleProjection),
            '1' => Some(Viewport3DEvent::SnapPreset(if modifiers.ctrl {
                ViewPreset::Back
            } else {
                ViewPreset::Front
            })),
            '3' => Some(Viewport3DEvent::SnapPreset(if modifiers.ctrl {
                ViewPreset::Left
            } else {
                ViewPreset::Right
            })),
            '7' => Some(Viewport3DEvent::SnapPreset(if modifiers.ctrl {
                ViewPreset::Bottom
            } else {
                ViewPreset::Top
            })),
            _ => None,
        },
        _ => None,
    }
}

/// 带输入聚焦守卫的统一视口快捷键翻译（不依赖当前着色模式）。
#[must_use]
pub fn translate_viewport_shortcut_with_scope(
    key: AppKey,
    modifiers: Modifiers,
    text_input_focused: bool,
) -> Option<Viewport3DEvent> {
    translate_viewport_shortcut_with_state(
        key,
        modifiers,
        text_input_focused,
        unbound_3d_core::DebugShadingMode::SolidLit,
    )
}

/// 带输入聚焦守卫的完整分层快捷键翻译（支持 `Ctrl+Z`/`Ctrl+Y`/`[`/`]`/`G`/`B`/`T`/`P` 与正交预设）。
#[must_use]
pub fn translate_viewport_shortcut_with_state(
    key: AppKey,
    modifiers: Modifiers,
    text_input_focused: bool,
    current_shading: unbound_3d_core::DebugShadingMode,
) -> Option<Viewport3DEvent> {
    if text_input_focused || modifiers.alt || modifiers.meta {
        return None;
    }
    match key {
        AppKey::Undo => Some(Viewport3DEvent::Undo),
        AppKey::Redo => Some(Viewport3DEvent::Redo),
        AppKey::Character(ch) => {
            let lower = ch.to_ascii_lowercase();
            if modifiers.ctrl {
                return match lower {
                    'z' if modifiers.shift => Some(Viewport3DEvent::Redo),
                    'z' => Some(Viewport3DEvent::Undo),
                    'y' => Some(Viewport3DEvent::Redo),
                    '1' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Back)),
                    '3' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Left)),
                    '7' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Bottom)),
                    _ => None,
                };
            }
            match lower {
                'f' => Some(Viewport3DEvent::FocusBounds),
                'r' => Some(Viewport3DEvent::ResetCamera),
                '5' | 'p' => Some(Viewport3DEvent::ToggleProjection),
                'g' => Some(Viewport3DEvent::ToggleGrid),
                'b' => Some(Viewport3DEvent::ToggleAabb),
                't' => Some(Viewport3DEvent::ToggleTurntable),
                '[' => Some(Viewport3DEvent::SetShadingMode(cycle_shading_mode_prev(
                    current_shading,
                ))),
                ']' => Some(Viewport3DEvent::SetShadingMode(cycle_shading_mode(
                    current_shading,
                ))),
                '1' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Front)),
                '2' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Back)),
                '3' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Right)),
                '4' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Left)),
                '6' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Bottom)),
                '7' => Some(Viewport3DEvent::SnapPreset(ViewPreset::Top)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// 通过 `unbound-app` 的 [`ViewBuilder::custom_viewport_with_overlay`] 挂载 3D 视口及其自定义覆盖层。
#[track_caller]
pub fn mount_viewport_3d_with_overlay(
    ui: &mut ViewBuilder<'_>,
    key: impl KeyDiscriminator,
    node_desc: RawNodeDesc,
    desc: &Viewport3DDesc<'_>,
    overlay: impl FnOnce(&mut ViewBuilder<'_>),
) -> NodeId {
    ui.custom_viewport_with_overlay(key, node_desc, desc.to_custom_viewport_desc(), overlay)
}

/// 通过 `unbound-app` 的 [`ViewBuilder::custom_layout_widget`] 挂载任意自绘 3D 控件
/// （如 `OrientationGizmo3D`、`Viewport3DToolbar`、`Viewport3DCameraInspector`、`LightDirectionPad3D`）。
#[track_caller]
pub fn mount_custom_3d_widget(
    ui: &mut ViewBuilder<'_>,
    key: impl KeyDiscriminator,
    node_desc: RawNodeDesc,
    emit: impl FnMut(&CustomLayoutEmitContext, &mut TextCtx<'_>) -> WidgetOutput + 'static,
) -> NodeId {
    ui.custom_layout_widget(key, node_desc, emit)
}
