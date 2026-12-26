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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Viewport3DNodeBindings {
    pub viewport_node: u64,
    pub gizmo_node: Option<u64>,
    pub toolbar_node: Option<u64>,
    pub stats_node: Option<u64>,
}

impl Viewport3DNodeBindings {
    #[must_use]
    pub const fn single_node(viewport_node: u64) -> Self {
        Self {
            viewport_node,
            gizmo_node: Some(viewport_node),
            toolbar_node: Some(viewport_node),
            stats_node: Some(viewport_node),
        }
    }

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

const DRAG_SLOP_LOGICAL_PX: f32 = 4.0;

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

    #[must_use]
    pub const fn viewport_id(&self) -> ViewportId {
        self.viewport_id
    }

    #[must_use]
    pub const fn bindings(&self) -> Viewport3DNodeBindings {
        self.bindings
    }

    pub fn set_bindings(&mut self, bindings: Viewport3DNodeBindings) {
        self.bindings = bindings;
    }

    pub fn set_dpi_scale(&mut self, dpi_scale: f32) {
        if dpi_scale.is_finite() && dpi_scale > 0.0 {
            self.dpi_scale = normalize_dpi_scale(dpi_scale);
        }
    }

    #[must_use]
    pub const fn dpi_scale(&self) -> f32 {
        self.dpi_scale
    }

    pub fn reset_interaction(&mut self) {
        self.tracker.on_capture_lost();
        self.drag_started = false;
        self.press_pos = None;
        self.last_perf_fingerprint = None;
    }

    #[must_use]
    pub const fn tracker(&self) -> &Viewport3DPointerTracker {
        &self.tracker
    }

    pub fn tracker_mut(&mut self) -> &mut Viewport3DPointerTracker {
        &mut self.tracker
    }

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

    pub fn handle_app_event(
        &mut self,
        event: &AppEvent,
        state: &mut Viewport3DState,
        ctx: &mut AppContext,
    ) -> bool {
        let mut changed = false;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortcutScope {
    Active,
    SuspendedInputFocused,
}

#[must_use]
pub fn shortcut_scope(ctx: &AppContext) -> ShortcutScope {
    if ctx.is_text_input_active() {
        ShortcutScope::SuspendedInputFocused
    } else {
        ShortcutScope::Active
    }
}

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

#[track_caller]
pub fn mount_custom_3d_widget(
    ui: &mut ViewBuilder<'_>,
    key: impl KeyDiscriminator,
    node_desc: RawNodeDesc,
    emit: impl FnMut(&CustomLayoutEmitContext, &mut TextCtx<'_>) -> WidgetOutput + 'static,
) -> NodeId {
    ui.custom_layout_widget(key, node_desc, emit)
}
