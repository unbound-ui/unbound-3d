use unbound_3d_core::{
    CameraPresetTransition, DebugShadingMode, EnvironmentSource, LightingConfig, OrbitCamera,
    UpAxis, ViewPreset,
};
use unbound_app::{MotionCategory, MotionPolicy};
use unbound_widgets::{ViewportId, clamp_render_scale};

use crate::light_direction_pad_3d::{
    LIGHT_PAD_MAX_ENV_INTENSITY, LIGHT_PAD_MAX_EXPOSURE, LIGHT_PAD_MAX_ROUGHNESS,
    LIGHT_PAD_MIN_EXPOSURE, LIGHT_PAD_MIN_ROUGHNESS,
};
use crate::viewport_3d::{
    ADAPTIVE_DEGRADE_BUDGET_RATIO, ADAPTIVE_RECOVER_BUDGET_RATIO, ADAPTIVE_RESOLUTION_STEPS,
    Viewport3DEvent, Viewport3DGesture, Viewport3DNavigationConfig, normalize_zero,
};

const ORBIT_RAD_PER_PX: f32 = 0.008;

const PAN_UNITS_PER_PX: f32 = 0.0018;

pub const DEFAULT_TURNTABLE_SPEED_RAD_PER_SEC: f32 = 0.45;

const INERTIA_VELOCITY_FPS: f32 = 60.0;

const MAX_INERTIA_SPEED_RAD_PER_SEC: f32 = 8.0;

const INERTIA_STOP_EPSILON_SQ: f32 = 1e-6;

const MIN_BOUNDS_RADIUS_FLOOR: f32 = 1e-6;

pub const DEFAULT_UNDO_HISTORY_LIMIT: usize = 64;

const PROPERTY_CHANGE_EPSILON: f32 = 1e-6;

const MAX_GESTURE_DELTA_PX: f32 = 100_000.0;

#[inline]
fn approx_eq_f32(a: f32, b: f32, eps: f32) -> bool {
    (a - b).abs() <= eps
}

#[inline]
fn approx_eq_vec3(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
    approx_eq_f32(a[0], b[0], eps)
        && approx_eq_f32(a[1], b[1], eps)
        && approx_eq_f32(a[2], b[2], eps)
}

#[inline]
fn approx_eq_vec4(a: [f32; 4], b: [f32; 4], eps: f32) -> bool {
    approx_eq_f32(a[0], b[0], eps)
        && approx_eq_f32(a[1], b[1], eps)
        && approx_eq_f32(a[2], b[2], eps)
        && approx_eq_f32(a[3], b[3], eps)
}

#[inline]
fn camera_pose_approx_eq(a: &OrbitCamera, b: &OrbitCamera) -> bool {
    approx_eq_f32(a.orbit_yaw, b.orbit_yaw, f32::EPSILON)
        && approx_eq_f32(a.orbit_pitch, b.orbit_pitch, f32::EPSILON)
        && approx_eq_f32(a.distance, b.distance, f32::EPSILON)
        && approx_eq_vec3(a.target, b.target, f32::EPSILON)
        && approx_eq_f32(a.fov_y_rad, b.fov_y_rad, f32::EPSILON)
}

#[inline]
fn normalize_camera_zeros(cam: &mut OrbitCamera) {
    cam.orbit_yaw = normalize_zero(cam.orbit_yaw);
    cam.orbit_pitch = normalize_zero(cam.orbit_pitch);
    cam.distance = normalize_zero(cam.distance);
    cam.fov_y_rad = normalize_zero(cam.fov_y_rad);
    for c in &mut cam.target {
        *c = normalize_zero(*c);
    }
}

#[inline]
fn camera_at_preset(cam: &OrbitCamera, preset: ViewPreset) -> bool {
    if !cam.orbit_yaw.is_finite() || !cam.orbit_pitch.is_finite() {
        return false;
    }
    let (target_yaw, raw_target_pitch) = preset.yaw_pitch_for_axis(cam.up_axis);
    let target_pitch = cam.constraints.clamp_pitch(raw_target_pitch);
    let two_pi = core::f32::consts::TAU;
    let mut dyaw = (target_yaw - cam.orbit_yaw) % two_pi;
    if dyaw > core::f32::consts::PI {
        dyaw -= two_pi;
    } else if dyaw < -core::f32::consts::PI {
        dyaw += two_pi;
    }
    let dpitch = target_pitch - cam.orbit_pitch;
    dyaw.abs() < 1e-4 && dpitch.abs() < 1e-4
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Viewport3DDirtyMask(u8);

impl Viewport3DDirtyMask {
    pub const NONE: Self = Self(0);
    pub const CAMERA: Self = Self(1 << 0);
    pub const LIGHTING: Self = Self(1 << 1);
    pub const DISPLAY: Self = Self(1 << 2);
    pub const NAVIGATION: Self = Self(1 << 3);
    pub const HUD: Self = Self(1 << 4);
    pub const RENDER_SCALE: Self = Self(1 << 5);
    pub const ALL: Self = Self(0b0011_1111);

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    pub fn clear(&mut self) {
        self.0 = 0;
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DSnapshot {
    pub camera: OrbitCamera,
    pub shading_mode: DebugShadingMode,
    pub lighting: LightingConfig,
    pub display: Viewport3DDisplaySettings,
    pub navigation: Viewport3DNavigationConfig,
    pub turntable_enabled: bool,
    pub base_render_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscapeOutcome {
    RolledBackEdit,
    DismissOverlay,
    NoOp,
}

#[inline]
fn bounds_radius(min: [f32; 3], max: [f32; 3]) -> Option<f32> {
    if !min.iter().all(|v| v.is_finite()) || !max.iter().all(|v| v.is_finite()) {
        return None;
    }
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    let radius = 0.5 * (dx * dx + dy * dy + dz * dz).sqrt();
    (radius.is_finite() && radius >= MIN_BOUNDS_RADIUS_FLOOR).then_some(radius)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DDisplaySettings {
    pub clear_color: [f32; 4],
    pub show_grid: bool,
    pub ground_elevation: f32,
    pub show_aabb: bool,
    pub wireframe_color: [f32; 4],
    pub wireframe_opacity: f32,
    pub matcap_texture_id: Option<u32>,
    pub roughness_override: Option<f32>,
    pub metallic_override: Option<f32>,
}

impl Default for Viewport3DDisplaySettings {
    fn default() -> Self {
        Self {
            clear_color: [0.02, 0.02, 0.03, 1.0],
            show_grid: true,
            ground_elevation: 0.0,
            show_aabb: false,
            wireframe_color: [0.10, 0.85, 0.95, 1.0],
            wireframe_opacity: 0.75,
            matcap_texture_id: None,
            roughness_override: None,
            metallic_override: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DState {
    pub viewport_id: ViewportId,
    pub camera: OrbitCamera,
    pub default_camera: OrbitCamera,
    pub bounds: Option<([f32; 3], [f32; 3])>,
    pub shading_mode: DebugShadingMode,
    pub lighting: LightingConfig,
    pub display: Viewport3DDisplaySettings,
    pub navigation: Viewport3DNavigationConfig,
    pub turntable_enabled: bool,
    pub turntable_speed_rad_per_sec: f32,
    pub transition: Option<CameraPresetTransition>,
    pub is_interacting: bool,
    pub base_render_scale: f32,
    pub active_render_scale: f32,
    pub angular_velocity: [f32; 2],
    pub motion_policy: MotionPolicy,
    pub stats_collapsed: bool,
    pub camera_inspector_open: bool,
    drs_degrade_streak: u32,
    drs_recover_streak: u32,
    drs_cooldown_elapsed_secs: f64,
    undo_stack: Vec<Viewport3DSnapshot>,
    redo_stack: Vec<Viewport3DSnapshot>,
    undo_limit: usize,
    active_edit_snapshot: Option<Viewport3DSnapshot>,
    dirty_mask: Viewport3DDirtyMask,
    state_revision: u64,
}

impl Viewport3DState {
    #[must_use]
    pub fn new(viewport_id: ViewportId) -> Self {
        let camera = OrbitCamera::default();
        Self {
            viewport_id,
            camera,
            default_camera: camera,
            bounds: None,
            shading_mode: DebugShadingMode::SolidLit,
            lighting: LightingConfig::default(),
            display: Viewport3DDisplaySettings::default(),
            navigation: Viewport3DNavigationConfig::default(),
            turntable_enabled: false,
            turntable_speed_rad_per_sec: DEFAULT_TURNTABLE_SPEED_RAD_PER_SEC,
            transition: None,
            is_interacting: false,
            base_render_scale: 1.0,
            active_render_scale: 1.0,
            angular_velocity: [0.0, 0.0],
            motion_policy: MotionPolicy::normal(),
            stats_collapsed: false,
            camera_inspector_open: false,
            drs_degrade_streak: 0,
            drs_recover_streak: 0,
            drs_cooldown_elapsed_secs: 0.0,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            undo_limit: DEFAULT_UNDO_HISTORY_LIMIT,
            active_edit_snapshot: None,
            dirty_mask: Viewport3DDirtyMask::NONE,
            state_revision: 0,
        }
    }

    #[must_use]
    pub fn with_camera(mut self, camera: OrbitCamera) -> Self {
        self.camera = camera;
        self.default_camera = camera;
        self
    }

    #[must_use]
    pub fn with_bounds(mut self, min: [f32; 3], max: [f32; 3]) -> Self {
        self.set_bounds(Some((min, max)));
        self
    }

    #[must_use]
    pub const fn with_shading_mode(mut self, mode: DebugShadingMode) -> Self {
        self.shading_mode = mode;
        self
    }

    #[must_use]
    pub const fn with_lighting(mut self, lighting: LightingConfig) -> Self {
        self.lighting = lighting;
        self
    }

    #[must_use]
    pub const fn with_display(mut self, display: Viewport3DDisplaySettings) -> Self {
        self.display = display;
        self
    }

    #[must_use]
    pub const fn with_navigation(mut self, navigation: Viewport3DNavigationConfig) -> Self {
        self.navigation = navigation;
        self
    }

    #[must_use]
    pub fn with_turntable_speed(mut self, speed_rad_per_sec: f32) -> Self {
        if speed_rad_per_sec.is_finite() {
            self.turntable_speed_rad_per_sec = speed_rad_per_sec;
        }
        self
    }

    #[must_use]
    pub fn with_base_render_scale(mut self, scale: f32) -> Self {
        let _ = self.set_base_render_scale(scale);
        self
    }

    #[must_use]
    pub const fn up_axis(&self) -> UpAxis {
        self.camera.up_axis
    }

    #[must_use]
    pub const fn state_revision(&self) -> u64 {
        self.state_revision
    }

    #[must_use]
    pub const fn dirty_mask(&self) -> Viewport3DDirtyMask {
        self.dirty_mask
    }

    pub fn take_dirty_mask(&mut self) -> Viewport3DDirtyMask {
        let mask = self.dirty_mask;
        self.dirty_mask.clear();
        mask
    }

    pub fn mark_dirty(&mut self, mask: Viewport3DDirtyMask) {
        self.record_change(mask);
    }

    #[inline]
    fn record_change(&mut self, mask: Viewport3DDirtyMask) {
        if !mask.is_empty() {
            self.dirty_mask.insert(mask);
            self.state_revision = self.state_revision.wrapping_add(1);
        }
    }

    pub fn set_bounds(&mut self, bounds: Option<([f32; 3], [f32; 3])>) {
        self.bounds = bounds;
        if let Some((min, max)) = bounds
            && self.camera.scene_radius.is_none()
            && let Some(radius) = bounds_radius(min, max)
        {
            self.camera.scene_radius = Some(radius);
            if self.default_camera.scene_radius.is_none() {
                self.default_camera.scene_radius = Some(radius);
            }
        }
    }

    pub fn set_base_render_scale(&mut self, scale: f32) -> bool {
        if !scale.is_finite() {
            return false;
        }
        let clamped = clamp_render_scale(scale);
        let prev_base = self.base_render_scale;
        let prev_active = self.active_render_scale;
        self.base_render_scale = clamped;
        if !self.is_continuous_rendering() || !self.navigation.adaptive_resolution.enabled {
            self.active_render_scale = clamped;
            self.reset_drs_counters();
        } else if (prev_active - prev_base).abs() <= f32::EPSILON
            || self.active_render_scale > clamped
        {
            self.active_render_scale = clamped;
        }
        let changed = (prev_base - self.base_render_scale).abs() > f32::EPSILON
            || (prev_active - self.active_render_scale).abs() > f32::EPSILON;
        if changed {
            self.record_change(Viewport3DDirtyMask::RENDER_SCALE);
        }
        changed
    }

    pub fn record_frame_timing(&mut self, frame_ms: f32, budget_ms: f32, is_idle: bool) -> bool {
        let cfg = self.navigation.adaptive_resolution;
        if !cfg.enabled || !self.is_continuous_rendering() {
            let restored = self.restore_scale_if_idle();
            if restored {
                self.record_change(Viewport3DDirtyMask::RENDER_SCALE);
            }
            return restored;
        }
        if is_idle
            || !frame_ms.is_finite()
            || frame_ms <= 0.0
            || !budget_ms.is_finite()
            || budget_ms <= 0.0
        {
            return false;
        }

        self.drs_cooldown_elapsed_secs += f64::from(frame_ms) * 1e-3;

        let degrade_threshold_ms = budget_ms * ADAPTIVE_DEGRADE_BUDGET_RATIO;
        let recover_threshold_ms = budget_ms * ADAPTIVE_RECOVER_BUDGET_RATIO;

        if frame_ms > degrade_threshold_ms {
            self.drs_degrade_streak = self.drs_degrade_streak.saturating_add(1);
            self.drs_recover_streak = 0;
            if self.drs_degrade_streak >= cfg.degrade_frame_threshold.max(1)
                && let Some(lower) = self.next_lower_scale()
            {
                self.active_render_scale = lower;
                self.reset_drs_counters();
                self.record_change(Viewport3DDirtyMask::RENDER_SCALE);
                return true;
            }
            return false;
        }

        if frame_ms < recover_threshold_ms {
            self.drs_degrade_streak = 0;
            let base = clamp_render_scale(self.base_render_scale);
            if self.active_render_scale < base - 1e-4 {
                self.drs_recover_streak = self.drs_recover_streak.saturating_add(1);
                let cooldown_secs = if cfg.cooldown_secs.is_finite() && cfg.cooldown_secs >= 0.0 {
                    f64::from(cfg.cooldown_secs)
                } else {
                    0.6
                };
                if self.drs_recover_streak >= cfg.recover_frame_threshold.max(1)
                    && self.drs_cooldown_elapsed_secs + 1e-6 >= cooldown_secs
                    && let Some(higher) = self.next_higher_scale()
                {
                    self.active_render_scale = higher;
                    self.reset_drs_counters();
                    self.record_change(Viewport3DDirtyMask::RENDER_SCALE);
                    return true;
                }
            } else {
                self.drs_recover_streak = 0;
            }
            return false;
        }

        self.drs_degrade_streak = 0;
        self.drs_recover_streak = 0;
        false
    }

    #[inline]
    fn is_continuous_rendering(&self) -> bool {
        if self.is_interacting {
            return true;
        }
        if self.turntable_enabled
            && self
                .motion_policy
                .effective_enabled(MotionCategory::Decorative)
        {
            return true;
        }
        if self
            .motion_policy
            .effective_enabled(MotionCategory::Scrolling)
            && self.navigation.inertia_enabled
            && (self.angular_velocity[0] * self.angular_velocity[0]
                + self.angular_velocity[1] * self.angular_velocity[1])
                > INERTIA_STOP_EPSILON_SQ
        {
            return true;
        }
        false
    }

    #[inline]
    fn reset_drs_counters(&mut self) {
        self.drs_degrade_streak = 0;
        self.drs_recover_streak = 0;
        self.drs_cooldown_elapsed_secs = 0.0;
    }

    fn restore_scale_if_idle(&mut self) -> bool {
        if !self.is_continuous_rendering() || !self.navigation.adaptive_resolution.enabled {
            self.reset_drs_counters();
            let target = clamp_render_scale(self.base_render_scale);
            if (self.active_render_scale - target).abs() > f32::EPSILON {
                self.active_render_scale = target;
                return true;
            }
        }
        false
    }

    fn next_lower_scale(&self) -> Option<f32> {
        let base = clamp_render_scale(self.base_render_scale);
        let min_scale = clamp_render_scale(self.navigation.adaptive_resolution.min_scale).min(base);
        for step in ADAPTIVE_RESOLUTION_STEPS {
            let clamped = step.clamp(min_scale, base);
            if clamped < self.active_render_scale - 1e-4 {
                return Some(clamped);
            }
        }
        None
    }

    fn next_higher_scale(&self) -> Option<f32> {
        let base = clamp_render_scale(self.base_render_scale);
        let min_scale = clamp_render_scale(self.navigation.adaptive_resolution.min_scale).min(base);
        for step in ADAPTIVE_RESOLUTION_STEPS.into_iter().rev() {
            let clamped = step.clamp(min_scale, base);
            if clamped > self.active_render_scale + 1e-4 {
                return Some(clamped);
            }
        }
        None
    }

    pub fn set_motion_policy(&mut self, policy: MotionPolicy) {
        self.motion_policy = policy;
        if !policy.effective_enabled(MotionCategory::Scrolling) {
            self.angular_velocity = [0.0, 0.0];
        }
        if policy.should_snap_for(MotionCategory::Movement, false)
            && let Some(transition) = self.transition.take()
        {
            self.camera.snap_to_preset(transition.target);
            normalize_camera_zeros(&mut self.camera);
        }
        let _ = self.restore_scale_if_idle();
    }

    #[must_use]
    pub fn is_animating(&self) -> bool {
        if self.transition.is_some() {
            return true;
        }
        if self.turntable_enabled
            && !self.is_interacting
            && self
                .motion_policy
                .effective_enabled(MotionCategory::Decorative)
        {
            return true;
        }
        if !self.is_interacting
            && self
                .motion_policy
                .effective_enabled(MotionCategory::Scrolling)
            && self.navigation.inertia_enabled
            && (self.angular_velocity[0] * self.angular_velocity[0]
                + self.angular_velocity[1] * self.angular_velocity[1])
                > INERTIA_STOP_EPSILON_SQ
        {
            return true;
        }
        false
    }

    #[must_use]
    pub fn snapshot(&self) -> Viewport3DSnapshot {
        Viewport3DSnapshot {
            camera: self.camera,
            shading_mode: self.shading_mode,
            lighting: self.lighting,
            display: self.display,
            navigation: self.navigation,
            turntable_enabled: self.turntable_enabled,
            base_render_scale: self.base_render_scale,
        }
    }

    pub fn restore_snapshot(&mut self, snapshot: &Viewport3DSnapshot) {
        self.camera = snapshot.camera;
        self.shading_mode = snapshot.shading_mode;
        self.lighting = snapshot.lighting;
        self.display = snapshot.display;
        self.navigation = snapshot.navigation;
        self.turntable_enabled = snapshot.turntable_enabled;
        self.transition = None;
        self.angular_velocity = [0.0, 0.0];
        let _ = self.set_base_render_scale(snapshot.base_render_scale);
        let _ = self.restore_scale_if_idle();
        self.record_change(Viewport3DDirtyMask::ALL);
    }

    pub fn set_undo_limit(&mut self, limit: usize) {
        let clamped = limit.max(1);
        self.undo_limit = clamped;
        if self.undo_stack.len() > clamped {
            let drain = self.undo_stack.len() - clamped;
            self.undo_stack.drain(0..drain);
        }
        if self.redo_stack.len() > clamped {
            let drain = self.redo_stack.len() - clamped;
            self.redo_stack.drain(0..drain);
        }
    }

    pub fn begin_edit_gesture(&mut self) {
        if self.active_edit_snapshot.is_none() {
            self.active_edit_snapshot = Some(self.snapshot());
        }
    }

    pub fn commit_edit_gesture(&mut self) -> bool {
        let Some(before) = self.active_edit_snapshot.take() else {
            return false;
        };
        if before != self.snapshot() {
            self.push_undo_snapshot(before);
            true
        } else {
            false
        }
    }

    pub fn cancel_edit_gesture(&mut self) -> bool {
        let Some(before) = self.active_edit_snapshot.take() else {
            if self.is_interacting {
                self.is_interacting = false;
                self.angular_velocity = [0.0, 0.0];
                let _ = self.restore_scale_if_idle();
                return true;
            }
            return false;
        };
        self.is_interacting = false;
        self.restore_snapshot(&before);
        true
    }

    #[must_use]
    pub const fn is_editing(&self) -> bool {
        self.is_interacting || self.active_edit_snapshot.is_some()
    }

    pub fn push_undo_snapshot(&mut self, snapshot: Viewport3DSnapshot) {
        if self.undo_limit == 0 {
            return;
        }
        if self.undo_stack.len() >= self.undo_limit {
            let drain = self.undo_stack.len() - self.undo_limit + 1;
            self.undo_stack.drain(0..drain);
        }
        self.undo_stack.push(snapshot);
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop() else {
            return false;
        };
        self.active_edit_snapshot = None;
        self.is_interacting = false;
        let current = self.snapshot();
        if self.redo_stack.len() >= self.undo_limit {
            let drain = self.redo_stack.len() - self.undo_limit + 1;
            self.redo_stack.drain(0..drain);
        }
        self.redo_stack.push(current);
        self.restore_snapshot(&prev);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        self.active_edit_snapshot = None;
        self.is_interacting = false;
        let current = self.snapshot();
        if self.undo_stack.len() >= self.undo_limit {
            let drain = self.undo_stack.len() - self.undo_limit + 1;
            self.undo_stack.drain(0..drain);
        }
        self.undo_stack.push(current);
        self.restore_snapshot(&next);
        true
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    #[must_use]
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    #[must_use]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    pub fn clear_history(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.active_edit_snapshot = None;
    }

    pub fn handle_escape(&mut self, has_open_overlay: bool) -> EscapeOutcome {
        if self.is_editing() {
            let _ = self.cancel_edit_gesture();
            EscapeOutcome::RolledBackEdit
        } else if has_open_overlay {
            EscapeOutcome::DismissOverlay
        } else {
            EscapeOutcome::NoOp
        }
    }

    const fn is_undoable_event(event: &Viewport3DEvent) -> bool {
        matches!(
            event,
            Viewport3DEvent::FocusBounds
                | Viewport3DEvent::ResetCamera
                | Viewport3DEvent::ToggleProjection
                | Viewport3DEvent::SetProjection(_)
                | Viewport3DEvent::SnapPreset(_)
                | Viewport3DEvent::SetShadingMode(_)
                | Viewport3DEvent::ToggleGrid
                | Viewport3DEvent::SetShowGrid(_)
                | Viewport3DEvent::ToggleAabb
                | Viewport3DEvent::SetShowAabb(_)
                | Viewport3DEvent::SetUpAxis(_)
                | Viewport3DEvent::SetCameraPose { .. }
                | Viewport3DEvent::SetKeyLightDir(_)
                | Viewport3DEvent::SetKeyLightIntensity(_)
                | Viewport3DEvent::SetKeyLightColor(_)
                | Viewport3DEvent::SetExposure(_)
                | Viewport3DEvent::SetEnvironmentIntensity(_)
                | Viewport3DEvent::SetEnvironmentRotation(_)
                | Viewport3DEvent::SetRoughness(_)
                | Viewport3DEvent::SetMetallic(_)
                | Viewport3DEvent::SetWireframeColor(_)
                | Viewport3DEvent::SetWireframeOpacity(_)
                | Viewport3DEvent::SetClipMode(_)
                | Viewport3DEvent::SetBaseRenderScale(_)
                | Viewport3DEvent::SetNavigationConfig(_)
                | Viewport3DEvent::ClearRoughnessOverride
                | Viewport3DEvent::ClearMetallicOverride
                | Viewport3DEvent::ResetLighting
                | Viewport3DEvent::ResetMaterialOverrides
        )
    }

    pub fn apply_event(&mut self, event: &Viewport3DEvent) -> bool {
        let pending_undo = if self.active_edit_snapshot.is_none() && Self::is_undoable_event(event)
        {
            Some(self.snapshot())
        } else {
            None
        };
        let changed = self.apply_event_inner(event);
        if changed
            && let Some(before) = pending_undo
            && before != self.snapshot()
        {
            self.push_undo_snapshot(before);
        }
        changed
    }

    fn apply_event_inner(&mut self, event: &Viewport3DEvent) -> bool {
        match event {
            Viewport3DEvent::Undo => self.undo(),
            Viewport3DEvent::Redo => self.redo(),
            Viewport3DEvent::CancelActiveEdit => self.cancel_edit_gesture(),
            Viewport3DEvent::Gesture(gesture) => {
                if self.apply_gesture(*gesture) {
                    self.record_change(Viewport3DDirtyMask::CAMERA);
                    true
                } else {
                    false
                }
            }
            Viewport3DEvent::DragStart { .. } => {
                self.begin_edit_gesture();
                let mut mask = Viewport3DDirtyMask::NONE;
                if !self.is_interacting
                    || self.transition.is_some()
                    || self.turntable_enabled
                    || self.angular_velocity != [0.0, 0.0]
                {
                    mask.insert(Viewport3DDirtyMask::CAMERA);
                }
                self.is_interacting = true;
                self.transition = None;
                self.turntable_enabled = false;
                self.angular_velocity = [0.0, 0.0];
                self.record_change(mask);
                true
            }
            Viewport3DEvent::DragEnd => {
                let was_interacting = self.is_interacting;
                self.is_interacting = false;
                let _ = self.commit_edit_gesture();
                if !self.navigation.inertia_enabled
                    || !self
                        .motion_policy
                        .effective_enabled(MotionCategory::Scrolling)
                {
                    self.angular_velocity = [0.0, 0.0];
                }
                let scale_restored = self.restore_scale_if_idle();
                let mut mask = Viewport3DDirtyMask::NONE;
                if was_interacting {
                    mask.insert(Viewport3DDirtyMask::CAMERA);
                }
                if scale_restored {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                if !mask.is_empty() {
                    self.record_change(mask);
                    true
                } else {
                    false
                }
            }
            Viewport3DEvent::FocusBounds => {
                let prev_camera = self.camera;
                let had_motion = self.transition.is_some()
                    || self.turntable_enabled
                    || self.angular_velocity != [0.0, 0.0];
                self.transition = None;
                self.turntable_enabled = false;
                self.angular_velocity = [0.0, 0.0];
                if let Some((min, max)) = self.bounds {
                    self.camera.focus_bounds(min, max);
                } else {
                    self.camera.target = self.default_camera.target;
                    self.camera.distance = self.default_camera.distance;
                }
                normalize_camera_zeros(&mut self.camera);
                let scale_restored = self.restore_scale_if_idle();
                let mut mask = Viewport3DDirtyMask::NONE;
                if had_motion || self.camera != prev_camera {
                    mask.insert(Viewport3DDirtyMask::CAMERA);
                }
                if scale_restored {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                if !mask.is_empty() {
                    self.record_change(mask);
                    true
                } else {
                    false
                }
            }
            Viewport3DEvent::ResetCamera => {
                let prev_camera = self.camera;
                let had_motion = self.is_interacting
                    || self.transition.is_some()
                    || self.turntable_enabled
                    || self.angular_velocity != [0.0, 0.0];
                let up_axis = self.camera.up_axis;
                self.camera = self.default_camera;
                self.camera.set_up_axis(up_axis);
                normalize_camera_zeros(&mut self.camera);
                self.is_interacting = false;
                self.active_edit_snapshot = None;
                self.transition = None;
                self.turntable_enabled = false;
                self.angular_velocity = [0.0, 0.0];
                let scale_restored = self.restore_scale_if_idle();
                let mut mask = Viewport3DDirtyMask::NONE;
                if had_motion || self.camera != prev_camera {
                    mask.insert(Viewport3DDirtyMask::CAMERA);
                }
                if scale_restored {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                if !mask.is_empty() {
                    self.record_change(mask);
                    true
                } else {
                    false
                }
            }
            Viewport3DEvent::ToggleProjection => {
                let _ = self.camera.toggle_projection();
                self.record_change(Viewport3DDirtyMask::CAMERA);
                true
            }
            Viewport3DEvent::SetProjection(mode) => {
                if self.camera.projection == *mode {
                    return false;
                }
                self.camera.set_projection(*mode);
                self.record_change(Viewport3DDirtyMask::CAMERA);
                true
            }
            Viewport3DEvent::SnapPreset(preset) => {
                let had_motion = self.turntable_enabled || self.angular_velocity != [0.0, 0.0];
                let should_snap = self
                    .motion_policy
                    .should_snap_for(MotionCategory::Movement, false);

                if !should_snap
                    && !had_motion
                    && self
                        .transition
                        .is_some_and(|t| t.active && t.target == *preset)
                    && self.camera.orbit_yaw.is_finite()
                    && self.camera.orbit_pitch.is_finite()
                {
                    return true;
                }

                let prev_camera = self.camera;
                let prev_transition = self.transition;
                self.turntable_enabled = false;
                self.angular_velocity = [0.0, 0.0];

                if should_snap || camera_at_preset(&self.camera, *preset) {
                    self.camera.snap_to_preset(*preset);
                    normalize_camera_zeros(&mut self.camera);
                    self.transition = None;
                } else {
                    let mut transition = self.transition.unwrap_or_default();
                    if !transition.speed.is_finite() || transition.speed <= 0.0 {
                        transition.speed = CameraPresetTransition::default().speed;
                    }
                    transition.start(*preset);
                    self.transition = Some(transition);
                }

                let scale_restored = self.restore_scale_if_idle();
                let mut mask = Viewport3DDirtyMask::NONE;
                if had_motion || self.transition != prev_transition || self.camera != prev_camera {
                    mask.insert(Viewport3DDirtyMask::CAMERA);
                }
                if scale_restored {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                if !mask.is_empty() {
                    self.record_change(mask);
                }
                true
            }
            Viewport3DEvent::SetShadingMode(mode) => {
                if self.shading_mode == *mode {
                    return false;
                }
                self.shading_mode = *mode;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::ToggleGrid => {
                self.display.show_grid = !self.display.show_grid;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::SetShowGrid(show) => {
                if self.display.show_grid == *show {
                    return false;
                }
                self.display.show_grid = *show;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::ToggleAabb => {
                self.display.show_aabb = !self.display.show_aabb;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::SetShowAabb(show) => {
                if self.display.show_aabb == *show {
                    return false;
                }
                self.display.show_aabb = *show;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::ToggleTurntable => {
                self.turntable_enabled = !self.turntable_enabled;
                let scale_restored = self.restore_scale_if_idle();
                let mut mask = Viewport3DDirtyMask::CAMERA;
                if scale_restored {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                self.record_change(mask);
                true
            }
            Viewport3DEvent::SetTurntable(enabled) => {
                if self.turntable_enabled == *enabled {
                    return false;
                }
                self.turntable_enabled = *enabled;
                let scale_restored = self.restore_scale_if_idle();
                let mut mask = Viewport3DDirtyMask::CAMERA;
                if scale_restored {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                self.record_change(mask);
                true
            }
            Viewport3DEvent::SetUpAxis(axis) => {
                if self.camera.up_axis == *axis {
                    return false;
                }
                self.camera.set_up_axis(*axis);
                self.default_camera.set_up_axis(*axis);
                self.record_change(Viewport3DDirtyMask::CAMERA);
                true
            }
            Viewport3DEvent::SetCameraPose {
                yaw,
                pitch,
                distance,
                target,
                fov_y_rad,
            } => {
                if !yaw.is_finite()
                    || !pitch.is_finite()
                    || !distance.is_finite()
                    || !fov_y_rad.is_finite()
                    || !target.iter().all(|v| v.is_finite())
                {
                    return false;
                }
                let mut next_camera = self.camera;
                next_camera.orbit_yaw = *yaw;
                next_camera.orbit_pitch = *pitch;
                next_camera.distance = *distance;
                next_camera.target = *target;
                next_camera.fov_y_rad = fov_y_rad.clamp(0.05, core::f32::consts::PI - 0.05);
                next_camera.set_constraints(next_camera.constraints);
                normalize_camera_zeros(&mut next_camera);
                let had_motion = self.transition.is_some()
                    || self.turntable_enabled
                    || self.angular_velocity != [0.0, 0.0];
                if !had_motion && camera_pose_approx_eq(&self.camera, &next_camera) {
                    return false;
                }
                self.transition = None;
                self.turntable_enabled = false;
                self.angular_velocity = [0.0, 0.0];
                self.camera = next_camera;
                let scale_restored = self.restore_scale_if_idle();
                let mut mask = Viewport3DDirtyMask::CAMERA;
                if scale_restored {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                self.record_change(mask);
                true
            }
            Viewport3DEvent::SetKeyLightDir(dir) => {
                if !dir.iter().all(|v| v.is_finite()) {
                    return false;
                }
                let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
                if len_sq <= 1e-8 {
                    return false;
                }
                let inv_len = len_sq.sqrt().recip();
                let normalized = [dir[0] * inv_len, dir[1] * inv_len, dir[2] * inv_len];
                if approx_eq_vec3(
                    self.lighting.key_light_direction,
                    normalized,
                    PROPERTY_CHANGE_EPSILON,
                ) {
                    return false;
                }
                self.lighting.key_light_direction = normalized;
                self.record_change(Viewport3DDirtyMask::LIGHTING);
                true
            }
            Viewport3DEvent::SetKeyLightIntensity(intensity) => {
                if !intensity.is_finite() {
                    return false;
                }
                let clamped = intensity.clamp(0.0, 20.0);
                if approx_eq_f32(
                    self.lighting.key_light_intensity,
                    clamped,
                    PROPERTY_CHANGE_EPSILON,
                ) {
                    return false;
                }
                self.lighting.key_light_intensity = clamped;
                self.record_change(Viewport3DDirtyMask::LIGHTING);
                true
            }
            Viewport3DEvent::SetKeyLightColor(color) => {
                if !color.iter().all(|v| v.is_finite()) {
                    return false;
                }
                let clamped = [
                    color[0].clamp(0.0, 1.0),
                    color[1].clamp(0.0, 1.0),
                    color[2].clamp(0.0, 1.0),
                ];
                if approx_eq_vec3(
                    self.lighting.key_light_color,
                    clamped,
                    PROPERTY_CHANGE_EPSILON,
                ) {
                    return false;
                }
                self.lighting.key_light_color = clamped;
                self.record_change(Viewport3DDirtyMask::LIGHTING);
                true
            }
            Viewport3DEvent::SetExposure(exposure) => {
                if !exposure.is_finite() {
                    return false;
                }
                let clamped = exposure.clamp(LIGHT_PAD_MIN_EXPOSURE, LIGHT_PAD_MAX_EXPOSURE);
                if approx_eq_f32(self.lighting.exposure, clamped, PROPERTY_CHANGE_EPSILON) {
                    return false;
                }
                self.lighting.exposure = clamped;
                self.record_change(Viewport3DDirtyMask::LIGHTING);
                true
            }
            Viewport3DEvent::SetEnvironmentIntensity(intensity) => {
                if !intensity.is_finite() {
                    return false;
                }
                let clamped = intensity.clamp(0.0, LIGHT_PAD_MAX_ENV_INTENSITY);
                match &mut self.lighting.environment {
                    EnvironmentSource::ProceduralStudio { intensity: dst, .. }
                    | EnvironmentSource::ExternalCubemap { intensity: dst, .. } => {
                        if approx_eq_f32(*dst, clamped, PROPERTY_CHANGE_EPSILON) {
                            return false;
                        }
                        *dst = clamped;
                    }
                }
                self.record_change(Viewport3DDirtyMask::LIGHTING);
                true
            }
            Viewport3DEvent::SetEnvironmentRotation(rotation_rad) => {
                if !rotation_rad.is_finite() {
                    return false;
                }
                let normalized = rotation_rad.rem_euclid(core::f32::consts::TAU);
                match &mut self.lighting.environment {
                    EnvironmentSource::ProceduralStudio {
                        rotation_rad: dst, ..
                    }
                    | EnvironmentSource::ExternalCubemap {
                        rotation_rad: dst, ..
                    } => {
                        if approx_eq_f32(*dst, normalized, PROPERTY_CHANGE_EPSILON) {
                            return false;
                        }
                        *dst = normalized;
                    }
                }
                self.record_change(Viewport3DDirtyMask::LIGHTING);
                true
            }
            Viewport3DEvent::SetMatCapTextureId(tex_id) => {
                if self.display.matcap_texture_id == *tex_id {
                    return false;
                }
                self.display.matcap_texture_id = *tex_id;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::SetRoughness(roughness) => {
                if !roughness.is_finite() {
                    return false;
                }
                let clamped = roughness.clamp(LIGHT_PAD_MIN_ROUGHNESS, LIGHT_PAD_MAX_ROUGHNESS);
                if self
                    .display
                    .roughness_override
                    .is_some_and(|cur| approx_eq_f32(cur, clamped, PROPERTY_CHANGE_EPSILON))
                {
                    return false;
                }
                self.display.roughness_override = Some(clamped);
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::SetMetallic(metallic) => {
                if !metallic.is_finite() {
                    return false;
                }
                let clamped = metallic.clamp(0.0, 1.0);
                if self
                    .display
                    .metallic_override
                    .is_some_and(|cur| approx_eq_f32(cur, clamped, PROPERTY_CHANGE_EPSILON))
                {
                    return false;
                }
                self.display.metallic_override = Some(clamped);
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::SetWireframeColor(color) => {
                if !color.iter().all(|v| v.is_finite()) {
                    return false;
                }
                if approx_eq_vec4(
                    self.display.wireframe_color,
                    *color,
                    PROPERTY_CHANGE_EPSILON,
                ) {
                    return false;
                }
                self.display.wireframe_color = *color;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::SetWireframeOpacity(opacity) => {
                if !opacity.is_finite() {
                    return false;
                }
                let clamped = opacity.clamp(0.0, 1.0);
                if approx_eq_f32(
                    self.display.wireframe_opacity,
                    clamped,
                    PROPERTY_CHANGE_EPSILON,
                ) {
                    return false;
                }
                self.display.wireframe_opacity = clamped;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::SetClipMode(mode) => {
                if self.camera.clip_mode == *mode {
                    return false;
                }
                self.camera.set_clip_mode(*mode);
                self.record_change(Viewport3DDirtyMask::CAMERA);
                true
            }
            Viewport3DEvent::ToggleCameraInspector => {
                self.camera_inspector_open = !self.camera_inspector_open;
                self.record_change(Viewport3DDirtyMask::HUD);
                true
            }
            Viewport3DEvent::SetBaseRenderScale(scale) => self.set_base_render_scale(*scale),
            Viewport3DEvent::SetNavigationConfig(config) => {
                let nav_changed = self.navigation != *config;
                let prev_vel = self.angular_velocity;
                let prev_active = self.active_render_scale;
                self.navigation = *config;
                if !self.navigation.inertia_enabled {
                    self.angular_velocity = [0.0, 0.0];
                }
                let scale_restored = self.restore_scale_if_idle();
                if self.navigation.adaptive_resolution.enabled {
                    let base = clamp_render_scale(self.base_render_scale);
                    let min_scale =
                        clamp_render_scale(self.navigation.adaptive_resolution.min_scale).min(base);
                    self.active_render_scale = self.active_render_scale.clamp(min_scale, base);
                }
                let vel_changed = self.angular_velocity != prev_vel;
                let scale_changed =
                    scale_restored || (self.active_render_scale - prev_active).abs() > f32::EPSILON;
                let mut mask = Viewport3DDirtyMask::NONE;
                if nav_changed {
                    mask.insert(Viewport3DDirtyMask::NAVIGATION);
                }
                if vel_changed {
                    mask.insert(Viewport3DDirtyMask::CAMERA);
                }
                if scale_changed {
                    mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
                }
                if !mask.is_empty() {
                    self.record_change(mask);
                    true
                } else {
                    false
                }
            }
            Viewport3DEvent::ClearRoughnessOverride => {
                if self.display.roughness_override.is_none() {
                    return false;
                }
                self.display.roughness_override = None;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::ClearMetallicOverride => {
                if self.display.metallic_override.is_none() {
                    return false;
                }
                self.display.metallic_override = None;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
            Viewport3DEvent::ResetLighting => {
                let default_lighting = LightingConfig::default();
                if self.lighting == default_lighting {
                    return false;
                }
                self.lighting = default_lighting;
                self.record_change(Viewport3DDirtyMask::LIGHTING);
                true
            }
            Viewport3DEvent::ResetMaterialOverrides => {
                let default_display = Viewport3DDisplaySettings::default();
                let changed = self.display.roughness_override.is_some()
                    || self.display.metallic_override.is_some()
                    || self.display.wireframe_color != default_display.wireframe_color
                    || (self.display.wireframe_opacity - default_display.wireframe_opacity).abs()
                        > f32::EPSILON;
                if !changed {
                    return false;
                }
                self.display.roughness_override = None;
                self.display.metallic_override = None;
                self.display.wireframe_color = default_display.wireframe_color;
                self.display.wireframe_opacity = default_display.wireframe_opacity;
                self.record_change(Viewport3DDirtyMask::DISPLAY);
                true
            }
        }
    }

    fn apply_gesture(&mut self, gesture: Viewport3DGesture) -> bool {
        match gesture {
            Viewport3DGesture::OrbitDelta { dx, dy } => {
                if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) {
                    return false;
                }
                let safe_dx = dx.clamp(-MAX_GESTURE_DELTA_PX, MAX_GESTURE_DELTA_PX);
                let safe_dy = dy.clamp(-MAX_GESTURE_DELTA_PX, MAX_GESTURE_DELTA_PX);
                self.transition = None;
                self.turntable_enabled = false;
                self.camera.orbit([-safe_dx, safe_dy], ORBIT_RAD_PER_PX);
                normalize_camera_zeros(&mut self.camera);
                if self.navigation.inertia_enabled
                    && self
                        .motion_policy
                        .effective_enabled(MotionCategory::Scrolling)
                {
                    let vx = (-safe_dx * ORBIT_RAD_PER_PX * INERTIA_VELOCITY_FPS).clamp(
                        -MAX_INERTIA_SPEED_RAD_PER_SEC,
                        MAX_INERTIA_SPEED_RAD_PER_SEC,
                    );
                    let vy = (safe_dy * ORBIT_RAD_PER_PX * INERTIA_VELOCITY_FPS).clamp(
                        -MAX_INERTIA_SPEED_RAD_PER_SEC,
                        MAX_INERTIA_SPEED_RAD_PER_SEC,
                    );
                    self.angular_velocity = [
                        if vx.is_finite() {
                            normalize_zero(vx)
                        } else {
                            0.0
                        },
                        if vy.is_finite() {
                            normalize_zero(vy)
                        } else {
                            0.0
                        },
                    ];
                } else {
                    self.angular_velocity = [0.0, 0.0];
                }
                true
            }
            Viewport3DGesture::PanDelta { dx, dy } => {
                if !dx.is_finite() || !dy.is_finite() || (dx == 0.0 && dy == 0.0) {
                    return false;
                }
                let safe_dx = dx.clamp(-MAX_GESTURE_DELTA_PX, MAX_GESTURE_DELTA_PX);
                let safe_dy = dy.clamp(-MAX_GESTURE_DELTA_PX, MAX_GESTURE_DELTA_PX);
                self.transition = None;
                self.turntable_enabled = false;
                self.angular_velocity = [0.0, 0.0];
                self.camera
                    .pan(-safe_dx * PAN_UNITS_PER_PX, safe_dy * PAN_UNITS_PER_PX);
                normalize_camera_zeros(&mut self.camera);
                true
            }
            Viewport3DGesture::ZoomDelta { delta } => {
                if !delta.is_finite() || delta == 0.0 {
                    return false;
                }
                self.transition = None;
                self.turntable_enabled = false;
                let factor = 0.9_f32.powf(delta.clamp(-6.0, 6.0));
                self.camera.dolly(factor);
                normalize_camera_zeros(&mut self.camera);
                true
            }
        }
    }

    pub fn tick(&mut self, dt_secs: f32, policy: MotionPolicy) -> bool {
        self.motion_policy = policy;
        let dt = if dt_secs.is_finite() && dt_secs > 0.0 {
            dt_secs
        } else {
            0.0
        };
        let mut changed = false;

        if let Some(mut transition) = self.transition {
            if policy.should_snap_for(MotionCategory::Movement, false) {
                self.camera.snap_to_preset(transition.target);
                normalize_camera_zeros(&mut self.camera);
                self.transition = None;
                changed = true;
            } else {
                let movement_dt = policy.effective_dt_for(MotionCategory::Movement, dt);
                if movement_dt > 0.0 {
                    let still_active = transition.step(&mut self.camera, movement_dt);
                    normalize_camera_zeros(&mut self.camera);
                    self.transition = if still_active { Some(transition) } else { None };
                    changed = true;
                }
            }
        }

        let decorative_dt = policy.effective_dt_for(MotionCategory::Decorative, dt);
        if self.turntable_enabled
            && !self.is_interacting
            && decorative_dt > 0.0
            && self.turntable_speed_rad_per_sec.is_finite()
            && self.turntable_speed_rad_per_sec.abs() > 1e-6
        {
            let delta_yaw = self.turntable_speed_rad_per_sec * decorative_dt;
            if delta_yaw.is_finite() {
                let base_yaw = if self.camera.orbit_yaw.is_finite() {
                    self.camera.orbit_yaw
                } else {
                    0.0
                };
                let next_yaw = base_yaw + delta_yaw;
                if next_yaw.is_finite() {
                    self.camera.orbit_yaw = normalize_zero(next_yaw);
                    changed = true;
                }
            }
        }

        if !policy.effective_enabled(MotionCategory::Scrolling) || !self.navigation.inertia_enabled
        {
            self.angular_velocity = [0.0, 0.0];
        } else if !self.is_interacting {
            if !self.angular_velocity[0].is_finite() || !self.angular_velocity[1].is_finite() {
                self.angular_velocity = [0.0, 0.0];
            }
            let scrolling_dt = policy.effective_dt_for(MotionCategory::Scrolling, dt);
            if scrolling_dt > 0.0 {
                let speed_sq = self.angular_velocity[0] * self.angular_velocity[0]
                    + self.angular_velocity[1] * self.angular_velocity[1];
                if speed_sq.is_finite() && speed_sq > INERTIA_STOP_EPSILON_SQ {
                    self.camera.orbit(
                        [
                            self.angular_velocity[0] * scrolling_dt,
                            self.angular_velocity[1] * scrolling_dt,
                        ],
                        1.0,
                    );
                    let damping = if self.navigation.inertia_damping.is_finite()
                        && self.navigation.inertia_damping > 0.0
                    {
                        self.navigation.inertia_damping
                    } else {
                        8.0
                    };
                    let decay = (-damping * scrolling_dt).exp();
                    normalize_camera_zeros(&mut self.camera);
                    if decay.is_finite() {
                        self.angular_velocity[0] = normalize_zero(self.angular_velocity[0] * decay);
                        self.angular_velocity[1] = normalize_zero(self.angular_velocity[1] * decay);
                        let next_sq = self.angular_velocity[0] * self.angular_velocity[0]
                            + self.angular_velocity[1] * self.angular_velocity[1];
                        if !next_sq.is_finite() || next_sq <= INERTIA_STOP_EPSILON_SQ {
                            self.angular_velocity = [0.0, 0.0];
                        }
                    } else {
                        self.angular_velocity = [0.0, 0.0];
                    }
                    changed = true;
                } else if self.angular_velocity != [0.0, 0.0] {
                    self.angular_velocity = [0.0, 0.0];
                }
            }
        }

        let mut mask = if changed {
            Viewport3DDirtyMask::CAMERA
        } else {
            Viewport3DDirtyMask::NONE
        };
        if self.restore_scale_if_idle() {
            mask.insert(Viewport3DDirtyMask::RENDER_SCALE);
            changed = true;
        }
        self.record_change(mask);

        changed
    }
}
