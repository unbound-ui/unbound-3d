//! 权威 3D 视口状态机（[`Viewport3DState`]）与显示/辅助线框设置（[`Viewport3DDisplaySettings`]）。
//!
//! 直接绑定 `unbound-3d-core` 单一事实源类型（[`OrbitCamera`]、[`UpAxis`]、[`DebugShadingMode`]、
//! [`LightingConfig`]），不持有任何旧版内置网格渲染器参数，也不直接依赖 Vulkan 或宿主渲染层。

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

/// 指针拖拽每逻辑像素对应的轨道旋转弧度。
const ORBIT_RAD_PER_PX: f32 = 0.008;

/// 指针拖拽每逻辑像素对应的视图平面平移系数（按相机距离缩放）。
const PAN_UNITS_PER_PX: f32 = 0.0018;

/// 默认自动旋转（Turntable）角速度（弧度/秒）。
pub const DEFAULT_TURNTABLE_SPEED_RAD_PER_SEC: f32 = 0.45;

/// 用于从单次指针位移估算惯性角速度的名义帧率。
const INERTIA_VELOCITY_FPS: f32 = 60.0;

/// 惯性阻尼允许的最大角速度上限（弧度/秒）。
const MAX_INERTIA_SPEED_RAD_PER_SEC: f32 = 8.0;

/// 惯性角速度平方低于该阈值后自动静止归零。
const INERTIA_STOP_EPSILON_SQ: f32 = 1e-6;

/// 包围球半径最小安全尺度地板。
const MIN_BOUNDS_RADIUS_FLOOR: f32 = 1e-6;

/// 默认撤销/重做历史栈上限条目数。
pub const DEFAULT_UNDO_HISTORY_LIMIT: usize = 64;

/// 高频属性更新无变化去重容差（用于抑制滑块夹紧重复与浮点舍入抖动导致的冗余重建）。
const PROPERTY_CHANGE_EPSILON: f32 = 1e-6;

/// 单次轨道/平移手势增量安全上限（逻辑像素），防止极端有限增量导致相机参数溢出。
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

/// 3D 视口状态增量脏域位掩码，供宿主按变更域跳过无关的视图重建或 GPU 同步。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Viewport3DDirtyMask(u8);

impl Viewport3DDirtyMask {
    /// 无任何状态变更。
    pub const NONE: Self = Self(0);
    /// 相机姿态、投影、裁剪面或预设过渡发生变更。
    pub const CAMERA: Self = Self(1 << 0);
    /// 主光方向/颜色/强度、曝光或 IBL 环境配置发生变更。
    pub const LIGHTING: Self = Self(1 << 1);
    /// 着色模式、网格、包围盒、线框或材质覆盖设置发生变更。
    pub const DISPLAY: Self = Self(1 << 2);
    /// 导航预设、惯性或自适应分辨率配置发生变更。
    pub const NAVIGATION: Self = Self(1 << 3);
    /// 视口内嵌 HUD 折叠/展开状态（统计叠层、相机检视器）发生变更。
    pub const HUD: Self = Self(1 << 4);
    /// 基准或实时渲染缩放系数发生变更。
    pub const RENDER_SCALE: Self = Self(1 << 5);
    /// 全部状态域均发生变更。
    pub const ALL: Self = Self(0b0011_1111);

    /// 返回掩码是否为空。
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// 判断当前掩码是否包含 `other` 中的任意脏域位。
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// 判断当前掩码是否完整包含 `other` 的全部脏域位。
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// 返回合并两个脏域位掩码后的新掩码。
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// 将 `other` 中的脏域位合入当前掩码。
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// 清空全部脏域位。
    pub fn clear(&mut self) {
        self.0 = 0;
    }

    /// 返回底层位表示。
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

/// 可逆视口状态快照，供有界 Undo/Redo 历史栈与连续编辑 `Esc` 回滚复用。
#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DSnapshot {
    /// 快照时刻的轨道相机状态。
    pub camera: OrbitCamera,
    /// 快照时刻的调试着色模式。
    pub shading_mode: DebugShadingMode,
    /// 快照时刻的光照与环境配置。
    pub lighting: LightingConfig,
    /// 快照时刻的显示与材质/线框覆盖设置。
    pub display: Viewport3DDisplaySettings,
    /// 快照时刻的导航配置。
    pub navigation: Viewport3DNavigationConfig,
    /// 快照时刻的自动转台开关。
    pub turntable_enabled: bool,
    /// 快照时刻的基准渲染缩放倍率。
    pub base_render_scale: f32,
}

/// 按严格三级优先级处理 `Esc` 键的结果（BG-03）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscapeOutcome {
    /// 第 1 优先级：取消当前连续拖曳/编辑并无损回滚至操作前快照（不污染撤销栈）。
    RolledBackEdit,
    /// 第 2 优先级：无活动编辑态，但存在栈顶弹窗/抽屉/瞬态浮层，交由上层关闭并归还焦点。
    DismissOverlay,
    /// 第 3 优先级：无活动编辑态且无已打开浮层，保持无害空操作。
    NoOp,
}

/// 计算有限包围盒 `(min, max)` 的包围球半径；非有限或退化时返回 `None`。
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

/// 3D 视口辅助显示、清屏背景与可选材质调试覆盖设置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Viewport3DDisplaySettings {
    /// HDR 离屏背景清屏颜色（线性 RGBA）。
    pub clear_color: [f32; 4],
    /// 是否显示世界地面参考网格。
    pub show_grid: bool,
    /// 地面参考网格沿世界上轴的高程偏移。
    pub ground_elevation: f32,
    /// 是否显示模型 AABB 包围盒框线。
    pub show_aabb: bool,
    /// 线框高亮颜色（线性 RGBA）。
    pub wireframe_color: [f32; 4],
    /// 线框叠加不透明度（`0.0..=1.0`）。
    pub wireframe_opacity: f32,
    /// 可选单槽 `MatCap` 纹理逻辑 ID（`None` 时使用渲染器内置程序化陶瓷 MatCap）。
    pub matcap_texture_id: Option<u32>,
    /// 可选 PBR 粗糙度调试覆盖（`0.04..=1.0`）。
    pub roughness_override: Option<f32>,
    /// 可选 PBR 金属度调试覆盖（`0.0..=1.0`）。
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

/// 单个 3D 视口的权威交互与视觉状态机（纯 CPU、零 Vulkan 依赖）。
#[derive(Debug, Clone, PartialEq)]
pub struct Viewport3DState {
    /// 目标 3D 视口唯一标识。
    pub viewport_id: ViewportId,
    /// 当前活跃轨道相机。
    pub camera: OrbitCamera,
    /// `ResetCamera` 恢复使用的基线相机。
    pub default_camera: OrbitCamera,
    /// 可选场景包围盒 `(min, max)`，供 `FocusBounds` 自动居中与适配距离。
    pub bounds: Option<([f32; 3], [f32; 3])>,
    /// 当前调试与预览着色模式（完整支持全部 12 种 [`DebugShadingMode`]）。
    pub shading_mode: DebugShadingMode,
    /// 场景主光、IBL 环境光与 HDR 曝光配置。
    pub lighting: LightingConfig,
    /// 辅助显示、清屏背景、线框、MatCap 与可选材质调试覆盖设置。
    pub display: Viewport3DDisplaySettings,
    /// 指针导航预设、灵敏度、自适应分辨率缩放（DRS）与惯性设置。
    pub navigation: Viewport3DNavigationConfig,
    /// 是否开启自动旋转（Turntable）。
    pub turntable_enabled: bool,
    /// 自动旋转角速度（弧度/秒）。
    pub turntable_speed_rad_per_sec: f32,
    /// 当前正在执行的六向预设视角平滑过渡。
    pub transition: Option<CameraPresetTransition>,
    /// 用户是否正在拖拽当前视口。
    pub is_interacting: bool,
    /// 画质档位对应的基准渲染缩放倍率（DRS 阶梯上限与静止恢复目标，默认 `1.0`）。
    pub base_render_scale: f32,
    /// 当前生效的内部 HDR 渲染缩放系数（稳帧态恒定等于 `base_render_scale`）。
    pub active_render_scale: f32,
    /// 拖拽释放后的残留轨道角速度 `[yaw_rad_s, pitch_rad_s]`。
    pub angular_velocity: [f32; 2],
    /// 缓存的五分类全局动效策略（视角过渡归属 `Movement`、轨道惯性归属 `Scrolling`、自动转台归属 `Decorative`）。
    pub motion_policy: MotionPolicy,
    /// 统计叠层是否处于折叠状态。
    pub stats_collapsed: bool,
    /// 相机检视器面板是否处于展开状态（默认折叠）。
    pub camera_inspector_open: bool,
    /// 连续超预算帧计数（供 DRS 降档判定）。
    drs_degrade_streak: u32,
    /// 连续低负载帧计数（供 DRS 升档判定）。
    drs_recover_streak: u32,
    /// 自上次 DRS 变档以来的确定性冷却累计时长（秒，基于 `frame_ms` 累加，零 `Instant` 依赖）。
    drs_cooldown_elapsed_secs: f64,
    /// 有界撤销历史栈（仅记录已提交的可逆变更快照）。
    undo_stack: Vec<Viewport3DSnapshot>,
    /// 重做历史栈（新变更提交时清空）。
    redo_stack: Vec<Viewport3DSnapshot>,
    /// 历史栈最大容量上限。
    undo_limit: usize,
    /// 连续拖曳/编辑手势开始前捕获的基线快照（供 `Esc` 回滚与手势合并入栈）。
    active_edit_snapshot: Option<Viewport3DSnapshot>,
    /// 自上次消费以来累计的状态增量脏域位掩码。
    dirty_mask: Viewport3DDirtyMask,
    /// 单调递增的状态变更修订号（无实际变更时不递增）。
    state_revision: u64,
}

impl Viewport3DState {
    /// 为指定 [`ViewportId`] 创建默认 3D 视口状态机。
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

    /// 设置初始活跃相机与重置基线相机。
    #[must_use]
    pub fn with_camera(mut self, camera: OrbitCamera) -> Self {
        self.camera = camera;
        self.default_camera = camera;
        self
    }

    /// 设置场景包围盒 `(min, max)`，并在未显式设置 `scene_radius` 时同步推导包围球半径。
    #[must_use]
    pub fn with_bounds(mut self, min: [f32; 3], max: [f32; 3]) -> Self {
        self.set_bounds(Some((min, max)));
        self
    }

    /// 设置初始着色模式。
    #[must_use]
    pub const fn with_shading_mode(mut self, mode: DebugShadingMode) -> Self {
        self.shading_mode = mode;
        self
    }

    /// 设置初始光照配置。
    #[must_use]
    pub const fn with_lighting(mut self, lighting: LightingConfig) -> Self {
        self.lighting = lighting;
        self
    }

    /// 设置初始显示与辅助线框配置。
    #[must_use]
    pub const fn with_display(mut self, display: Viewport3DDisplaySettings) -> Self {
        self.display = display;
        self
    }

    /// 设置导航配置。
    #[must_use]
    pub const fn with_navigation(mut self, navigation: Viewport3DNavigationConfig) -> Self {
        self.navigation = navigation;
        self
    }

    /// 设置自动旋转角速度（弧度/秒）。
    #[must_use]
    pub fn with_turntable_speed(mut self, speed_rad_per_sec: f32) -> Self {
        if speed_rad_per_sec.is_finite() {
            self.turntable_speed_rad_per_sec = speed_rad_per_sec;
        }
        self
    }

    /// 设置初始基准渲染缩放倍率（DRS 阶梯上限与静止恢复目标）。
    #[must_use]
    pub fn with_base_render_scale(mut self, scale: f32) -> Self {
        let _ = self.set_base_render_scale(scale);
        self
    }

    /// 返回当前世界坐标系上轴约定。
    #[must_use]
    pub const fn up_axis(&self) -> UpAxis {
        self.camera.up_axis
    }

    /// 返回单调递增的状态变更修订号（仅在状态实际发生变更时递增）。
    #[must_use]
    pub const fn state_revision(&self) -> u64 {
        self.state_revision
    }

    /// 返回当前尚未消费的状态增量脏域位掩码。
    #[must_use]
    pub const fn dirty_mask(&self) -> Viewport3DDirtyMask {
        self.dirty_mask
    }

    /// 消费并清空当前累计的状态增量脏域位掩码。
    pub fn take_dirty_mask(&mut self) -> Viewport3DDirtyMask {
        let mask = self.dirty_mask;
        self.dirty_mask.clear();
        mask
    }

    /// 手动标记指定状态域为脏并递增状态修订号（空掩码不触发变更）。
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

    /// 更新场景包围盒，并在相机尚未手动指定 `scene_radius` 时同步记录包围球半径。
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

    /// 设置画质档位对应的基准渲染缩放倍率（DRS 阶梯上限与静止恢复目标）。
    ///
    /// 非有限值将被忽略并返回 `false`；静止态或关闭 DRS 时立即同步更新 `active_render_scale`。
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

    /// 记录单帧渲染耗时并驱动稳帧自适应分辨率缩放（DRS）状态机。
    ///
    /// - 仅在持续渲染态（活跃拖拽、惯性滑行或自动转台）下生效；
    /// - 忽略 `is_idle == true`、`frame_ms <= 0.0`、`budget_ms <= 0.0` 或非有限值样本；
    /// - 稳帧态（`frame_ms <= budget_ms * 1.25`）恒定保持当前缩放绝不降采；
    /// - 连续超预算达 `degrade_frame_threshold` 帧时沿 `[1.0, 0.75, 0.50]` 降一档；
    /// - 连续低负载达 `recover_frame_threshold` 帧且确定性冷却累计 `>= cooldown_secs` 时升一档。
    ///
    /// 若 `active_render_scale` 发生实际切换返回 `true`。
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

        // 稳帧带内重置连击计数，维持当前清晰度不变。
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

    /// 更新五分类动效策略；当对应分类关闭或处于减弱动效态时立即清理惯性、吸附进行中的预设视角过渡并尝试恢复渲染缩放。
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

    /// 返回当前是否仍有连续动画（视角过渡、自动旋转或惯性阻尼）需要 `AppEvent::Tick` 驱动。
    ///
    /// 返回 `false` 时宿主可安全进入 0-FPS 休眠态。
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

    /// 生成当前可逆视口状态的轻量快照。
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

    /// 将状态无损恢复至指定快照，并清理过渡动画与惯性角速度。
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

    /// 配置有界 Undo/Redo 历史栈最大容量（至少保留 `1` 条）。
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

    /// 开始一次连续拖曳/编辑手势，捕获回滚基线快照（重复调用保持首个基线）。
    pub fn begin_edit_gesture(&mut self) {
        if self.active_edit_snapshot.is_none() {
            self.active_edit_snapshot = Some(self.snapshot());
        }
    }

    /// 提交当前连续编辑手势；若状态与基线快照不同则合并为单条 Undo 记录并清空 Redo 栈。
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

    /// 取消当前连续编辑手势并回滚至操作前快照，且不污染 Undo/Redo 历史栈。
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

    /// 返回当前是否处于连续拖曳或未提交的编辑手势中。
    #[must_use]
    pub const fn is_editing(&self) -> bool {
        self.is_interacting || self.active_edit_snapshot.is_some()
    }

    /// 将指定快照压入有界 Undo 栈并清空 Redo 栈。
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

    /// 执行一次撤销，将当前状态压入 Redo 栈；若无可撤销记录返回 `false`。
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

    /// 执行一次重做，将当前状态压回 Undo 栈；若无可重做记录返回 `false`。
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

    /// 返回当前是否存在可撤销记录。
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    /// 返回当前是否存在可重做记录。
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// 返回当前 Undo 栈条目数。
    #[must_use]
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    /// 返回当前 Redo 栈条目数。
    #[must_use]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    /// 清空 Undo/Redo 历史栈与暂存编辑快照。
    pub fn clear_history(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.active_edit_snapshot = None;
    }

    /// 严格按三级优先级处理 `Esc` 键（1: 取消活动编辑并回滚；2: 关闭栈顶浮层；3: 无害空操作）。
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

    /// 判断事件是否属于非手势期间应自动入栈的可逆状态变更。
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

    /// 将单条 [`Viewport3DEvent`] 应用到状态机；若状态发生实际变化返回 `true`。
    pub fn apply_event(&mut self, event: &Viewport3DEvent) -> bool {
        // 离散可逆变更在无活动编辑手势时自动记录 Undo 快照。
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

                // 同预设重复触发且当前正在平滑过渡至同一目标：保持当前进度不抖动、不产生冗余脏标记。
                if !should_snap
                    && !had_motion
                    && self
                        .transition
                        .is_some_and(|t| t.active && t.target == *preset)
                    && self.camera.orbit_yaw.is_finite()
                    && self.camera.orbit_pitch.is_finite()
                {
                    return false;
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
                if had_motion
                    || self.transition != prev_transition
                    || self.camera != prev_camera
                {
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

    /// 按五分类 [`MotionPolicy`] 推进一帧连续动画（预设视角过渡归属 `Movement`、自动旋转归属 `Decorative`、轨道惯性归属 `Scrolling`），若相机或渲染缩放发生变更返回 `true`。
    pub fn tick(&mut self, dt_secs: f32, policy: MotionPolicy) -> bool {
        self.motion_policy = policy;
        let dt = if dt_secs.is_finite() && dt_secs > 0.0 {
            dt_secs
        } else {
            0.0
        };
        let mut changed = false;

        // 1. 预设视角平滑过渡（MotionCategory::Movement）。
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

        // 2. 自动转台循环旋转（MotionCategory::Decorative，关闭时停止步进与保活）。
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

        // 3. 轨道拖拽惯性阻尼（MotionCategory::Scrolling）。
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
