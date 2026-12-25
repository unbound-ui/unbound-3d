//! 轨道相机交互模型、世界坐标系上轴约定、裁剪面模式、预设视角与平滑过渡（纯 CPU 单一事实源）。
//!
//! 本模块统一提供 3D 渲染与 3D UI 控件共享的交互相机契约：
//! - [`UpAxis`]：世界坐标系上轴约定（`YUp` / `ZUp`）；
//! - [`ProjectionMode`]：透视与正交投影切换枚举；
//! - [`ClipPlaneMode`]：近/远裁剪面计算模式（`Auto` 自动推导 / `Manual` 手动覆写）；
//! - [`ViewPreset`]：六向标准预设视角；
//! - [`CameraConstraints`]：带非有限值与倒置区间消毒的俯仰角/距离约束；
//! - [`OrbitCamera`]：轨道旋转、视图平面平移、缩放、包围盒聚焦与 [`OrbitCamera::to_camera_state`] 快照转换；
//! - [`Ray3`]：带零宽/零高视口与平行奇异点防护的拾取射线与射线-平面求交工具（基于 `glam 0.33`）；
//! - [`CameraPresetTransition`]：基于指数衰减的帧率无关预设视角平滑过渡控制器。

use glam::{Vec2, Vec3};

use crate::config::{CameraProjection, CameraState};

/// 轨道相机全链路尺度下限（覆盖微米级至公里级资产的统一安全地板）。
const MIN_SCALE_FLOOR: f32 = 1e-6;

/// 轨道相机近裁剪面安全上限（避免远裁剪面推导时发生 `f32` 溢出）。
const MAX_CLIP_NEAR: f32 = 1.0e35;

/// 轨道相机远裁剪面安全上限（避免极端尺度场景下溢出为 `+Inf`）。
const MAX_CLIP_FAR: f32 = 1.0e37;

/// 轨道相机非有限或非正距离时的默认回退视距。
const FALLBACK_DISTANCE: f32 = 3.5;

/// 射线与平面求交的平行奇异点判定阈值（`|dot(dir, normal)| <= eps` 视为平行无交点）。
pub const RAY_PLANE_PARALLEL_EPSILON: f32 = 1e-6;

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline]
fn sanitize_vec3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        sanitize_finite(v[0], fallback[0]),
        sanitize_finite(v[1], fallback[1]),
        sanitize_finite(v[2], fallback[2]),
    ]
}

#[inline]
fn sanitize_positive_distance(distance: f32) -> f32 {
    if distance.is_finite() && distance > 0.0 {
        distance.max(MIN_SCALE_FLOOR)
    } else {
        FALLBACK_DISTANCE
    }
}

#[inline]
fn safe_dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let sum = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if sum.is_finite() {
        sum
    } else {
        let sum64 = f64::from(a[0]) * f64::from(b[0])
            + f64::from(a[1]) * f64::from(b[1])
            + f64::from(a[2]) * f64::from(b[2]);
        sum64.clamp(f64::from(-f32::MAX), f64::from(f32::MAX)) as f32
    }
}

#[inline]
fn safe_eye_from_basis(target: [f32; 3], forward: [f32; 3], distance: f32) -> [f32; 3] {
    let eye = [
        target[0] - forward[0] * distance,
        target[1] - forward[1] * distance,
        target[2] - forward[2] * distance,
    ];
    if eye.iter().all(|v| v.is_finite()) {
        eye
    } else {
        target
    }
}

#[inline]
fn safe_normalize_glam_vec3(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let max_c = v.abs().max_element();
    if !max_c.is_finite() || max_c <= 1e-12 {
        return None;
    }
    let len_sq = v.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        let inv = len_sq.sqrt().recip();
        let out = v * inv;
        if out.is_finite() {
            return Some(out);
        }
    }
    let scaled = v / max_c;
    let len = scaled.length();
    if !len.is_finite() || len <= 0.0 {
        return None;
    }
    let out = scaled / len;
    out.is_finite().then_some(out)
}

/// 三维空间拾取射线（基于 `glam::Vec3`，保证原点有限且方向为单位向量）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray3 {
    /// 射线世界空间原点。
    pub origin: Vec3,
    /// 射线世界空间单位方向向量。
    pub direction: Vec3,
}

impl Ray3 {
    /// 构造并归一化三维射线；原点非有限或方向退化/非有限时返回 `None`。
    #[must_use]
    pub fn new(origin: Vec3, direction: Vec3) -> Option<Self> {
        if !origin.is_finite() {
            return None;
        }
        let dir = safe_normalize_glam_vec3(direction)?;
        Some(Self {
            origin,
            direction: dir,
        })
    }

    /// 计算射线上参数 `t` 处的世界空间坐标；`t` 或结果非有限时返回 `None`。
    #[must_use]
    pub fn point_at(&self, t: f32) -> Option<Vec3> {
        if !t.is_finite() || !self.origin.is_finite() || !self.direction.is_finite() {
            return None;
        }
        let point = self.origin + self.direction * t;
        point.is_finite().then_some(point)
    }

    /// 计算射线与平面的有符号交点参数 `t`（`point = origin + direction * t`）。
    ///
    /// 当射线与平面近似平行（`|dot(dir, normal)| <= RAY_PLANE_PARALLEL_EPSILON`）、
    /// 法线退化或任意输入包含 `NaN`/`±Inf` 时，零 panic 返回 `None`。
    #[must_use]
    pub fn intersect_plane(&self, plane_point: Vec3, plane_normal: Vec3) -> Option<f32> {
        if !self.origin.is_finite() || !plane_point.is_finite() {
            return None;
        }
        let dir = safe_normalize_glam_vec3(self.direction)?;
        let normal = safe_normalize_glam_vec3(plane_normal)?;
        let denom = dir.dot(normal);
        if !denom.is_finite() || denom.abs() <= RAY_PLANE_PARALLEL_EPSILON {
            return None;
        }
        let diff = plane_point - self.origin;
        if !diff.is_finite() {
            return None;
        }
        let t = diff.dot(normal) / denom;
        t.is_finite().then_some(t)
    }

    /// 计算射线正向（`t >= 0.0`）与平面的交点世界坐标；平行、反向、退化或溢出时返回 `None`。
    #[must_use]
    pub fn intersect_plane_point(&self, plane_point: Vec3, plane_normal: Vec3) -> Option<Vec3> {
        let t = self.intersect_plane(plane_point, plane_normal)?;
        if t < 0.0 {
            return None;
        }
        self.point_at(t)
    }
}

/// 世界坐标系上轴约定（用于轨道相机、预设视角、方向球与地面网格平面）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum UpAxis {
    /// 标准右手 Y-Up 坐标系（`+Y` 朝上，地面网格位于 `XZ` 平面）。
    #[default]
    YUp,
    /// 工程 / CAD 右手 Z-Up 坐标系（`+Z` 朝上，地面网格位于 `XY` 平面）。
    ZUp,
}

impl UpAxis {
    /// 返回世界上轴单位向量。
    #[must_use]
    pub const fn world_up_vec(self) -> [f32; 3] {
        match self {
            Self::YUp => [0.0, 1.0, 0.0],
            Self::ZUp => [0.0, 0.0, 1.0],
        }
    }

    /// 返回适合 UI 展示的简短英文标签。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::YUp => "Y-Up",
            Self::ZUp => "Z-Up",
        }
    }
}

/// 3D 视口轨道相机投影模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ProjectionMode {
    /// 透视投影（默认）。
    #[default]
    Perspective,
    /// 正交投影。
    Orthographic,
}

/// 3D 轨道相机近/远裁剪面计算模式。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ClipPlaneMode {
    /// 自动模式（默认）：结合当前观察距离与场景包围球半径实时推导安全裁剪面。
    #[default]
    Auto,
    /// 手动模式：使用显式指定的近/远裁剪面（求值时执行非有限值与防倒置消毒）。
    Manual {
        /// 手动指定的近裁剪面距离。
        near: f32,
        /// 手动指定的远裁剪面距离。
        far: f32,
    },
}

/// 3D 视口六向标准预设视角。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ViewPreset {
    /// 正视图（`YUp` 下沿 `+Z` 看向原点；`ZUp` 下沿 `-Y` 看向原点）。
    Front,
    /// 背视图。
    Back,
    /// 左视图（沿 `-X` 看向原点）。
    Left,
    /// 右视图（沿 `+X` 看向原点）。
    Right,
    /// 俯视图（沿世界上轴正向看向原点）。
    Top,
    /// 仰视图（沿世界上轴负向看向原点）。
    Bottom,
}

impl ViewPreset {
    /// 返回默认 `YUp` 坐标系下的 `(orbit_yaw, orbit_pitch)`（弧度）。
    #[must_use]
    pub const fn yaw_pitch(self) -> (f32, f32) {
        self.yaw_pitch_for_axis(UpAxis::YUp)
    }

    /// 返回指定 [`UpAxis`] 下的标准 `(orbit_yaw, orbit_pitch)`（弧度）。
    ///
    /// `YUp` 与 `ZUp` 共享同一套规范偏航/俯仰参数化，因为 [`OrbitCamera::basis_vectors`]
    /// 会根据 `up_axis` 自动映射至对应的右手正交基。
    #[must_use]
    pub const fn yaw_pitch_for_axis(self, axis: UpAxis) -> (f32, f32) {
        let _ = axis;
        let top_pitch = 89.0_f32 * core::f32::consts::PI / 180.0;
        match self {
            Self::Front => (0.0, 0.0),
            Self::Back => (core::f32::consts::PI, 0.0),
            Self::Left => (-core::f32::consts::FRAC_PI_2, 0.0),
            Self::Right => (core::f32::consts::FRAC_PI_2, 0.0),
            Self::Top => (0.0, top_pitch),
            Self::Bottom => (0.0, -top_pitch),
        }
    }
}

/// 3D 轨道相机的俯仰角与观察距离约束。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraConstraints {
    /// 允许的最小俯仰角（弧度）。
    pub min_pitch_rad: f32,
    /// 允许的最大俯仰角（弧度）。
    pub max_pitch_rad: f32,
    /// 允许的最小相机距离。
    pub min_distance: f32,
    /// 允许的最大相机距离。
    pub max_distance: f32,
}

impl Default for CameraConstraints {
    fn default() -> Self {
        let limit = 89.0_f32.to_radians();
        Self {
            min_pitch_rad: -limit,
            max_pitch_rad: limit,
            min_distance: 0.01,
            max_distance: 100_000.0,
        }
    }
}

impl CameraConstraints {
    /// 按场景包围球半径与最小/最大距离倍率推导轨道相机约束。
    ///
    /// 当 `radius`、`min_factor` 或 `max_factor` 非正或非有限值时自动回退至安全正值。
    #[must_use]
    pub fn for_bounding_radius(radius: f32, min_factor: f32, max_factor: f32) -> Self {
        let safe_radius = if radius.is_finite() && radius > 0.0 {
            radius
        } else {
            1.0
        };
        let safe_min_factor = if min_factor.is_finite() && min_factor > 0.0 {
            min_factor
        } else {
            0.01
        };
        let safe_max_factor = if max_factor.is_finite() && max_factor > 0.0 {
            max_factor
        } else {
            100.0
        };
        let min_distance = (safe_radius * safe_min_factor).max(MIN_SCALE_FLOOR);
        let max_distance = (safe_radius * safe_max_factor).max(min_distance);
        Self {
            min_distance,
            max_distance,
            ..Self::default()
        }
    }

    /// 消毒俯仰角与距离上下界：过滤 `NaN`/非有限值/非正距离并修正倒置区间，防止 `f32::clamp` 触发 panic。
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let defaults = Self::default();
        let raw_min_pitch = if self.min_pitch_rad.is_finite() {
            self.min_pitch_rad
        } else {
            defaults.min_pitch_rad
        };
        let raw_max_pitch = if self.max_pitch_rad.is_finite() {
            self.max_pitch_rad
        } else {
            defaults.max_pitch_rad
        };
        let min_pitch_rad = raw_min_pitch.min(raw_max_pitch);
        let max_pitch_rad = raw_min_pitch.max(raw_max_pitch);

        let raw_min_dist = if self.min_distance.is_finite() && self.min_distance > 0.0 {
            self.min_distance
        } else {
            defaults.min_distance
        };
        let raw_max_dist = if self.max_distance.is_finite() && self.max_distance > 0.0 {
            self.max_distance
        } else {
            defaults.max_distance
        };
        let min_distance = raw_min_dist.min(raw_max_dist).max(MIN_SCALE_FLOOR);
        let max_distance = raw_min_dist.max(raw_max_dist).max(min_distance);

        Self {
            min_pitch_rad,
            max_pitch_rad,
            min_distance,
            max_distance,
        }
    }

    /// 按消毒后的俯仰约束安全钳制角度（自动处理 `NaN` 与上下界倒置）。
    #[must_use]
    pub fn clamp_pitch(self, pitch: f32) -> f32 {
        let safe = self.sanitized();
        if !pitch.is_finite() {
            return 0.0_f32.clamp(safe.min_pitch_rad, safe.max_pitch_rad);
        }
        pitch.clamp(safe.min_pitch_rad, safe.max_pitch_rad)
    }

    /// 按消毒后的距离约束安全钳制观察距离（自动处理 `NaN` 与上下界倒置）。
    #[must_use]
    pub fn clamp_distance(self, distance: f32) -> f32 {
        let safe = self.sanitized();
        if !distance.is_finite() {
            return safe.min_distance;
        }
        distance.clamp(safe.min_distance, safe.max_distance)
    }
}

/// 3D 视口轨道相机交互模型（单一事实源，纯 CPU、零 Vulkan 依赖）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitCamera {
    /// 水平旋转角（弧度）。
    pub orbit_yaw: f32,
    /// 俯仰角（弧度，受 [`Self::constraints`] 钳制）。
    pub orbit_pitch: f32,
    /// 相机到目标点的距离（受 [`Self::constraints`] 钳制）。
    pub distance: f32,
    /// 观察目标中心点。
    pub target: [f32; 3],
    /// 垂直视场角（弧度）。
    pub fov_y_rad: f32,
    /// 近/远裁剪面计算模式（默认 [`ClipPlaneMode::Auto`]）。
    pub clip_mode: ClipPlaneMode,
    /// 场景包围球半径（默认 `None`，由 [`Self::focus_bounds`] 自动刷新）。
    pub scene_radius: Option<f32>,
    /// 投影模式（透视或正交）。
    pub projection: ProjectionMode,
    /// 世界坐标系上轴约定（默认 `YUp`）。
    pub up_axis: UpAxis,
    /// 俯仰角与距离约束。
    pub constraints: CameraConstraints,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            orbit_yaw: 0.6,
            orbit_pitch: 0.35,
            distance: FALLBACK_DISTANCE,
            target: [0.0, 0.0, 0.0],
            fov_y_rad: core::f32::consts::FRAC_PI_4,
            clip_mode: ClipPlaneMode::default(),
            scene_radius: None,
            projection: ProjectionMode::default(),
            up_axis: UpAxis::default(),
            constraints: CameraConstraints::default(),
        }
    }
}

impl OrbitCamera {
    /// 以链式风格绑定自定义约束并立即重钳制俯仰角与距离。
    #[must_use]
    pub fn with_constraints(mut self, constraints: CameraConstraints) -> Self {
        self.set_constraints(constraints);
        self
    }

    /// 更新轨道相机约束（先执行非有限值与倒置区间消毒），并立即重新钳制 `orbit_pitch` 与 `distance`。
    pub fn set_constraints(&mut self, constraints: CameraConstraints) {
        self.constraints = constraints.sanitized();
        self.orbit_pitch = self.constraints.clamp_pitch(self.orbit_pitch);
        self.distance = self.constraints.clamp_distance(self.distance);
    }

    /// 以链式风格设置世界坐标系上轴约定。
    #[must_use]
    pub const fn with_up_axis(mut self, up_axis: UpAxis) -> Self {
        self.up_axis = up_axis;
        self
    }

    /// 原地更新世界坐标系上轴约定。
    pub fn set_up_axis(&mut self, up_axis: UpAxis) {
        self.up_axis = up_axis;
    }

    /// 以链式风格设置裁剪面计算模式。
    #[must_use]
    pub const fn with_clip_mode(mut self, clip_mode: ClipPlaneMode) -> Self {
        self.clip_mode = clip_mode;
        self
    }

    /// 原地更新裁剪面计算模式。
    pub fn set_clip_mode(&mut self, clip_mode: ClipPlaneMode) {
        self.clip_mode = clip_mode;
    }

    /// 实时计算当前生效的 `(near, far)` 裁剪面距离。
    ///
    /// - [`ClipPlaneMode::Auto`]：按当前视距与 `scene_radius` 自动推导，保证 `near >= 1e-6` 且 `far > near`；
    /// - [`ClipPlaneMode::Manual`]：消毒非有限值、非正值与倒置区间，不再在 `<= 1e-4` 时静默回弹。
    #[must_use]
    pub fn effective_clip_planes(&self) -> (f32, f32) {
        match self.clip_mode {
            ClipPlaneMode::Auto => {
                let safe_distance = if self.distance.is_finite() && self.distance > 0.0 {
                    self.distance.max(MIN_SCALE_FLOOR)
                } else {
                    FALLBACK_DISTANCE
                };
                let radius = self
                    .scene_radius
                    .filter(|r| r.is_finite() && *r > 0.0)
                    .unwrap_or(safe_distance * 0.5)
                    .max(MIN_SCALE_FLOOR);
                let near = (safe_distance * 0.002).clamp(MIN_SCALE_FLOOR, MAX_CLIP_NEAR);
                let min_far = near * 1.01 + MIN_SCALE_FLOOR;
                let raw_far = (safe_distance + radius * 4.0)
                    .max(safe_distance * 20.0)
                    .max(near * 100.0);
                let far = if raw_far.is_finite() {
                    raw_far.min(MAX_CLIP_FAR).max(min_far)
                } else {
                    MAX_CLIP_FAR.max(min_far)
                };
                (near, far)
            }
            ClipPlaneMode::Manual { near, far } => {
                let safe_near = if near.is_finite() {
                    near.clamp(MIN_SCALE_FLOOR, MAX_CLIP_NEAR)
                } else {
                    MIN_SCALE_FLOOR
                };
                let min_far = safe_near * 1.01 + MIN_SCALE_FLOOR;
                let safe_far = if far.is_finite() {
                    far.clamp(min_far, MAX_CLIP_FAR)
                } else {
                    (safe_near * 1000.0).clamp(min_far, MAX_CLIP_FAR)
                };
                (safe_near, safe_far)
            }
        }
    }

    /// 根据二维指针位移增量 `[dx, dy]` 与灵敏度旋转轨道相机（俯仰角按约束钳制）。
    pub fn orbit(&mut self, delta: [f32; 2], sensitivity: f32) {
        if !delta[0].is_finite() || !delta[1].is_finite() || !sensitivity.is_finite() {
            return;
        }
        let base_yaw = sanitize_finite(self.orbit_yaw, 0.0);
        let next_yaw = base_yaw + delta[0] * sensitivity;
        if next_yaw.is_finite() {
            self.orbit_yaw = next_yaw;
        }
        let base_pitch = sanitize_finite(self.orbit_pitch, 0.0);
        self.orbit_pitch = self
            .constraints
            .clamp_pitch(base_pitch + delta[1] * sensitivity);
    }

    /// 沿当前相机视图平面的右向量与上向量平移观察目标点。
    pub fn pan(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        let (right, up, _) = self.basis_vectors();
        let scale = sanitize_positive_distance(self.distance);
        let rx = dx * scale;
        let ry = dy * scale;
        if !rx.is_finite() || !ry.is_finite() {
            return;
        }
        let base = sanitize_vec3(self.target, [0.0, 0.0, 0.0]);
        let next = [
            base[0] + right[0] * rx + up[0] * ry,
            base[1] + right[1] * rx + up[1] * ry,
            base[2] + right[2] * rx + up[2] * ry,
        ];
        if next.iter().all(|v| v.is_finite()) {
            self.target = next;
        }
    }

    /// 按倍率 `zoom_factor` 缩放相机距离（自动按约束钳制）。
    pub fn dolly(&mut self, zoom_factor: f32) {
        if !zoom_factor.is_finite() || zoom_factor <= 0.0 {
            return;
        }
        let base_dist = sanitize_positive_distance(self.distance);
        self.distance = self.constraints.clamp_distance(base_dist * zoom_factor);
    }

    /// 计算相机在世界空间中的眼点位置（自动遵循 `self.up_axis`）。
    #[must_use]
    pub fn eye_position(&self) -> [f32; 3] {
        let (_, _, forward) = self.basis_vectors();
        let target = sanitize_vec3(self.target, [0.0, 0.0, 0.0]);
        let distance = sanitize_positive_distance(self.distance);
        safe_eye_from_basis(target, forward, distance)
    }

    /// 切换透视/正交投影模式并返回切换后的模式。
    pub fn toggle_projection(&mut self) -> ProjectionMode {
        self.projection = match self.projection {
            ProjectionMode::Perspective => ProjectionMode::Orthographic,
            ProjectionMode::Orthographic => ProjectionMode::Perspective,
        };
        self.projection
    }

    /// 显式设置投影模式。
    pub fn set_projection(&mut self, mode: ProjectionMode) {
        self.projection = mode;
    }

    /// 按包围盒最小/最大角点计算包围球，自动居中目标点、记录 `scene_radius` 并同步刷新距离约束与观察距离。
    pub fn focus_bounds(&mut self, min: [f32; 3], max: [f32; 3]) {
        let valid = min.iter().all(|v| v.is_finite()) && max.iter().all(|v| v.is_finite());
        if !valid {
            return;
        }
        let lo = [min[0].min(max[0]), min[1].min(max[1]), min[2].min(max[2])];
        let hi = [min[0].max(max[0]), min[1].max(max[1]), min[2].max(max[2])];
        let center = [
            lo[0] * 0.5 + hi[0] * 0.5,
            lo[1] * 0.5 + hi[1] * 0.5,
            lo[2] * 0.5 + hi[2] * 0.5,
        ];
        // 使用缩放欧氏范数计算半对角线长度，避免极大有限包围盒平方溢出为 Inf。
        let hx = (hi[0] * 0.5 - lo[0] * 0.5).max(0.0);
        let hy = (hi[1] * 0.5 - lo[1] * 0.5).max(0.0);
        let hz = (hi[2] * 0.5 - lo[2] * 0.5).max(0.0);
        let max_c = hx.max(hy).max(hz);
        let radius = if max_c > 0.0 && max_c.is_finite() {
            let sx = hx / max_c;
            let sy = hy / max_c;
            let sz = hz / max_c;
            max_c * (sx * sx + sy * sy + sz * sz).sqrt()
        } else {
            0.0
        };
        let safe_radius = if radius.is_finite() && radius >= MIN_SCALE_FLOOR {
            radius
        } else {
            1.0
        };
        let min_distance = (safe_radius * 0.02).max(MIN_SCALE_FLOOR);
        let raw_max = safe_radius * 100.0;
        let max_distance = if raw_max.is_finite() {
            raw_max.max(min_distance * 1000.0)
        } else {
            f32::MAX * 0.25
        };
        self.scene_radius = Some(safe_radius);
        self.constraints.min_distance = min_distance;
        self.constraints.max_distance = max_distance;
        let half_fov = if self.fov_y_rad.is_finite() {
            (self.fov_y_rad * 0.5).clamp(0.05, 1.5)
        } else {
            core::f32::consts::FRAC_PI_4 * 0.5
        };
        let fit_distance = (safe_radius / half_fov.sin()) * 1.15;
        self.target = center;
        self.distance = if fit_distance.is_finite() {
            self.constraints.clamp_distance(fit_distance)
        } else {
            self.constraints.sanitized().max_distance
        };
    }

    /// 立即对齐至指定的六向预设视角。
    pub fn snap_to_preset(&mut self, preset: ViewPreset) {
        let (yaw, pitch) = preset.yaw_pitch_for_axis(self.up_axis);
        self.orbit_yaw = yaw;
        self.orbit_pitch = self.constraints.clamp_pitch(pitch);
    }

    /// 按插值系数 `t`（`[0.0, 1.0]`）沿最短角路径平滑逼近目标预设视角；
    /// 若尚未收敛返回 `true`，收敛并精准对齐后返回 `false`。
    pub fn interpolate_preset(&mut self, preset: ViewPreset, t: f32) -> bool {
        let (target_yaw, raw_target_pitch) = preset.yaw_pitch_for_axis(self.up_axis);
        let target_pitch = self.constraints.clamp_pitch(raw_target_pitch);
        // 若当前角度已被非有限值污染，直接对齐目标预设避免插值永不收敛。
        if !self.orbit_yaw.is_finite() || !self.orbit_pitch.is_finite() {
            self.orbit_yaw = target_yaw;
            self.orbit_pitch = target_pitch;
            return false;
        }
        let alpha = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            1.0
        };

        let two_pi = core::f32::consts::TAU;
        let mut dyaw = (target_yaw - self.orbit_yaw) % two_pi;
        if dyaw > core::f32::consts::PI {
            dyaw -= two_pi;
        } else if dyaw < -core::f32::consts::PI {
            dyaw += two_pi;
        }
        let dpitch = target_pitch - self.orbit_pitch;

        if dyaw.abs() < 1e-4 && dpitch.abs() < 1e-4 {
            self.orbit_yaw = target_yaw;
            self.orbit_pitch = target_pitch;
            return false;
        }

        self.orbit_yaw += dyaw * alpha;
        self.orbit_pitch = self
            .constraints
            .clamp_pitch(self.orbit_pitch + dpitch * alpha);
        true
    }

    /// 返回相机在世界空间中的右手正交基 `(right, up, forward)`。
    #[must_use]
    pub fn basis_vectors(&self) -> ([f32; 3], [f32; 3], [f32; 3]) {
        let pitch = sanitize_finite(self.orbit_pitch, 0.0);
        let yaw = sanitize_finite(self.orbit_yaw, 0.0);
        let (sp, cp) = pitch.sin_cos();
        let (sy, cy) = yaw.sin_cos();
        match self.up_axis {
            UpAxis::YUp => {
                let right = [cy, 0.0, -sy];
                let up = [-sp * sy, cp, -sp * cy];
                let forward = [-cp * sy, -sp, -cp * cy];
                (right, up, forward)
            }
            UpAxis::ZUp => {
                let right = [cy, sy, 0.0];
                let up = [-sp * sy, sp * cy, cp];
                let forward = [-cp * sy, cp * cy, -sp];
                (right, up, forward)
            }
        }
    }

    /// 计算列主序右手系视图矩阵（`mat4`）。
    #[must_use]
    pub fn view_matrix(&self) -> [[f32; 4]; 4] {
        // 单次计算正交基并直接推导眼点，消除重复三角函数求值。
        let (s, u, f) = self.basis_vectors();
        let target = sanitize_vec3(self.target, [0.0, 0.0, 0.0]);
        let distance = sanitize_positive_distance(self.distance);
        let eye = safe_eye_from_basis(target, f, distance);
        [
            [s[0], u[0], -f[0], 0.0],
            [s[1], u[1], -f[1], 0.0],
            [s[2], u[2], -f[2], 0.0],
            [
                -safe_dot3(s, eye),
                -safe_dot3(u, eye),
                safe_dot3(f, eye),
                1.0,
            ],
        ]
    }

    /// 将屏幕像素坐标转换为世界空间拾取射线（同时支持透视与正交投影）。
    ///
    /// 屏幕原点位于视口左上角 `(0, 0)`、`+X` 向右、`+Y` 向下；
    /// 当视口为零宽/零高/负尺寸，或输入坐标包含 `NaN`/`±Inf` 时，零 panic 返回 `None`。
    #[must_use]
    pub fn screen_point_to_ray(&self, screen_pos: Vec2, viewport_size: Vec2) -> Option<Ray3> {
        if !screen_pos.is_finite()
            || !viewport_size.is_finite()
            || viewport_size.x <= 0.0
            || viewport_size.y <= 0.0
        {
            return None;
        }
        let ndc_x = (screen_pos.x / viewport_size.x) * 2.0 - 1.0;
        let ndc_y = 1.0 - (screen_pos.y / viewport_size.y) * 2.0;
        let aspect = viewport_size.x / viewport_size.y;
        if !ndc_x.is_finite() || !ndc_y.is_finite() || !aspect.is_finite() || aspect <= 0.0 {
            return None;
        }

        let (right_arr, up_arr, forward_arr) = self.basis_vectors();
        let right = Vec3::from_array(right_arr);
        let up = Vec3::from_array(up_arr);
        let forward = Vec3::from_array(forward_arr);
        let target = sanitize_vec3(self.target, [0.0, 0.0, 0.0]);
        let safe_dist = sanitize_positive_distance(self.distance);
        let eye = Vec3::from_array(safe_eye_from_basis(target, forward_arr, safe_dist));

        let fov_y = if self.fov_y_rad.is_finite() {
            self.fov_y_rad.clamp(0.05, core::f32::consts::PI - 0.05)
        } else {
            core::f32::consts::FRAC_PI_4
        };
        let tan_half_fov = (fov_y * 0.5).tan();

        match self.projection {
            ProjectionMode::Perspective => {
                let raw_dir =
                    forward + right * (ndc_x * aspect * tan_half_fov) + up * (ndc_y * tan_half_fov);
                Ray3::new(eye, raw_dir)
            }
            ProjectionMode::Orthographic => {
                let raw_half_h = safe_dist * tan_half_fov;
                let half_h = if raw_half_h.is_finite() {
                    raw_half_h.clamp(MIN_SCALE_FLOOR, MAX_CLIP_FAR)
                } else {
                    return None;
                };
                let half_w = half_h * aspect;
                if !half_w.is_finite() {
                    return None;
                }
                let origin = eye + right * (ndc_x * half_w) + up * (ndc_y * half_h);
                Ray3::new(origin, forward)
            }
        }
    }

    /// 转换为供 `unbound-3d-render` 消费的渲染相机快照 [`CameraState`]（唯一权威转换入口）。
    #[must_use]
    pub fn to_camera_state(&self) -> CameraState {
        // 单次计算正交基并复用于 `position` 与 `up`，避免重复调用 `basis_vectors`。
        let (_, up, forward) = self.basis_vectors();
        let target = sanitize_vec3(self.target, [0.0, 0.0, 0.0]);
        let safe_dist = sanitize_positive_distance(self.distance);
        let position = safe_eye_from_basis(target, forward, safe_dist);
        let fov_y = if self.fov_y_rad.is_finite() {
            self.fov_y_rad.clamp(0.05, core::f32::consts::PI - 0.05)
        } else {
            core::f32::consts::FRAC_PI_4
        };
        let (near, far) = self.effective_clip_planes();
        let projection = match self.projection {
            ProjectionMode::Perspective => CameraProjection::Perspective { fov_y_rad: fov_y },
            ProjectionMode::Orthographic => {
                let raw_half_h = safe_dist * (fov_y * 0.5).tan();
                let half_height = if raw_half_h.is_finite() {
                    raw_half_h.clamp(MIN_SCALE_FLOOR, MAX_CLIP_FAR)
                } else {
                    MAX_CLIP_FAR
                };
                CameraProjection::Orthographic { half_height }
            }
        };
        CameraState {
            position,
            target,
            up,
            near,
            far,
            projection,
        }
    }
}

/// 预设视角平滑插值控制器（按帧步进 `dt_seconds` 驱动 [`OrbitCamera`]）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraPresetTransition {
    /// 目标预设视角。
    pub target: ViewPreset,
    /// 指数衰减速率（1/秒，默认 `12.0`）。
    pub speed: f32,
    /// 是否正在过渡中。
    pub active: bool,
}

impl Default for CameraPresetTransition {
    fn default() -> Self {
        Self {
            target: ViewPreset::Front,
            speed: 12.0,
            active: false,
        }
    }
}

impl CameraPresetTransition {
    /// 返回当前是否处于预设视角过渡动画中。
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// 启动向指定预设视角的平滑过渡。
    pub fn start(&mut self, preset: ViewPreset) {
        self.target = preset;
        self.active = true;
    }

    /// 推进一帧过渡动画；若仍在过渡中返回 `true`，收敛后自动停止并返回 `false`。
    pub fn step(&mut self, camera: &mut OrbitCamera, dt_seconds: f32) -> bool {
        if !self.active {
            return false;
        }
        let dt = if dt_seconds.is_finite() && dt_seconds > 0.0 {
            dt_seconds
        } else {
            0.0
        };
        let rate = if self.speed.is_finite() && self.speed > 0.0 {
            self.speed
        } else {
            12.0
        };
        let t = 1.0 - (-rate * dt).exp();
        let still_active = camera.interpolate_preset(self.target, t);
        self.active = still_active;
        still_active
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CameraConstraints, CameraPresetTransition, ClipPlaneMode, OrbitCamera, ProjectionMode,
        UpAxis, ViewPreset,
    };
    use crate::config::CameraProjection;

    fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn len3(v: [f32; 3]) -> f32 {
        dot3(v, v).sqrt()
    }

    #[test]
    fn up_axis_world_vectors_and_labels_are_canonical() {
        assert_eq!(UpAxis::default(), UpAxis::YUp);
        assert_eq!(UpAxis::YUp.world_up_vec(), [0.0, 1.0, 0.0]);
        assert_eq!(UpAxis::ZUp.world_up_vec(), [0.0, 0.0, 1.0]);
        assert_eq!(UpAxis::YUp.label(), "Y-Up");
        assert_eq!(UpAxis::ZUp.label(), "Z-Up");
    }

    #[test]
    fn constraints_sanitize_nan_negative_and_inverted_ranges() {
        let dirty = CameraConstraints {
            min_pitch_rad: 1.0,
            max_pitch_rad: -0.5,
            min_distance: -2.0,
            max_distance: f32::NAN,
        };
        let clean = dirty.sanitized();
        assert!(clean.min_pitch_rad <= clean.max_pitch_rad);
        assert!((clean.min_pitch_rad - (-0.5)).abs() < 1e-6);
        assert!((clean.max_pitch_rad - 1.0).abs() < 1e-6);
        assert!(clean.min_distance > 0.0);
        assert!(clean.max_distance >= clean.min_distance);

        let clamped_pitch = dirty.clamp_pitch(f32::NAN);
        assert!(clamped_pitch.is_finite());
        let clamped_dist = dirty.clamp_distance(f32::INFINITY);
        assert!(clamped_dist.is_finite() && clamped_dist >= clean.min_distance);

        let by_radius = CameraConstraints::for_bounding_radius(2.0, 0.25, 25.0);
        assert!((by_radius.min_distance - 0.5).abs() < 1e-5);
        assert!((by_radius.max_distance - 50.0).abs() < 1e-5);

        let micro = CameraConstraints::for_bounding_radius(1e-4, 0.02, 100.0);
        assert!((micro.min_distance - 2e-6).abs() < 1e-8);
        assert!((micro.max_distance - 0.01).abs() < 1e-6);

        let floor_clamped = CameraConstraints::for_bounding_radius(1e-6, 0.01, 100.0);
        assert!((floor_clamped.min_distance - 1e-6).abs() < 1e-9);
    }

    #[test]
    fn orbit_camera_basis_vectors_are_right_handed_orthonormal_for_yup_and_zup() {
        for axis in [UpAxis::YUp, UpAxis::ZUp] {
            let cam = OrbitCamera {
                orbit_yaw: 0.75,
                orbit_pitch: -0.4,
                distance: 5.0,
                up_axis: axis,
                ..OrbitCamera::default()
            };
            let (right, up, forward) = cam.basis_vectors();
            assert!((len3(right) - 1.0).abs() < 1e-5);
            assert!((len3(up) - 1.0).abs() < 1e-5);
            assert!((len3(forward) - 1.0).abs() < 1e-5);
            assert!(dot3(right, up).abs() < 1e-5);
            assert!(dot3(right, forward).abs() < 1e-5);
            assert!(dot3(up, forward).abs() < 1e-5);
            // 右手系检验：right × up = -forward（因 forward 指向屏幕内）。
            let r_cross_u = cross3(right, up);
            assert!((r_cross_u[0] + forward[0]).abs() < 1e-5);
            assert!((r_cross_u[1] + forward[1]).abs() < 1e-5);
            assert!((r_cross_u[2] + forward[2]).abs() < 1e-5);
        }
    }

    #[test]
    fn orbit_pan_dolly_and_focus_bounds_respect_constraints() {
        let mut cam = OrbitCamera::default().with_constraints(CameraConstraints {
            min_pitch_rad: -0.5,
            max_pitch_rad: 0.5,
            min_distance: 1.0,
            max_distance: 20.0,
        });
        cam.orbit([10.0, 100.0], 0.1);
        assert!((cam.orbit_pitch - 0.5).abs() < 1e-6);

        cam.dolly(0.01);
        assert!((cam.distance - 1.0).abs() < 1e-6);
        cam.dolly(1000.0);
        assert!((cam.distance - 20.0).abs() < 1e-6);

        let before_target = cam.target;
        cam.pan(0.25, -0.1);
        assert_ne!(cam.target, before_target);

        cam.focus_bounds([-1.0, 2.0, -3.0], [3.0, 6.0, 1.0]);
        assert_eq!(cam.target, [1.0, 4.0, -1.0]);
        assert!(cam.scene_radius.is_some());
        assert!(cam.distance >= cam.constraints.min_distance);
        assert!(cam.distance <= cam.constraints.max_distance);
        assert!((cam.constraints.min_pitch_rad - (-0.5)).abs() < 1e-6);
        assert!((cam.constraints.max_pitch_rad - 0.5).abs() < 1e-6);
    }

    #[test]
    fn preset_transition_converges_and_takes_shortest_angular_path() {
        let mut cam = OrbitCamera {
            orbit_yaw: 3.05,
            orbit_pitch: 0.2,
            ..OrbitCamera::default()
        };
        let mut tr = CameraPresetTransition::default();
        tr.start(ViewPreset::Back);
        assert!(tr.is_active());

        let mut steps = 0;
        while tr.step(&mut cam, 1.0 / 60.0) && steps < 300 {
            steps += 1;
        }
        assert!(!tr.is_active());
        assert!(steps < 300);
        let (target_yaw, target_pitch) = ViewPreset::Back.yaw_pitch_for_axis(cam.up_axis);
        assert!((cam.orbit_yaw - target_yaw).abs() < 1e-3);
        assert!((cam.orbit_pitch - target_pitch).abs() < 1e-3);
    }

    #[test]
    fn to_camera_state_converts_perspective_and_orthographic_losslessly() {
        let mut cam = OrbitCamera {
            distance: 4.0,
            projection: ProjectionMode::Perspective,
            ..OrbitCamera::default()
        };
        let (eff_near, eff_far) = cam.effective_clip_planes();
        let persp = cam.to_camera_state();
        assert_eq!(persp.position, cam.eye_position());
        assert_eq!(persp.target, cam.target);
        assert_eq!(persp.near, eff_near);
        assert_eq!(persp.far, eff_far);
        assert!(matches!(
            persp.projection,
            CameraProjection::Perspective { fov_y_rad } if (fov_y_rad - cam.fov_y_rad).abs() < 1e-5
        ));

        assert_eq!(cam.toggle_projection(), ProjectionMode::Orthographic);
        let ortho = cam.to_camera_state();
        assert_eq!(ortho.near, eff_near);
        assert_eq!(ortho.far, eff_far);
        let expected_half_h = cam.distance * (cam.fov_y_rad * 0.5).tan();
        assert!(matches!(
            ortho.projection,
            CameraProjection::Orthographic { half_height } if (half_height - expected_half_h).abs() < 1e-4
        ));
    }

    #[test]
    fn extreme_scales_focus_bounds_dolly_and_projection_preserve_visibility_invariants() {
        // 覆盖微模型（1e-4）、原致盲复现点（0.01）、标准尺度（1.0）与超大场景（1e5）四档极端尺度。
        const SCALES: [f32; 4] = [1e-4, 0.01, 1.0, 1e5];

        for radius in SCALES {
            let mut cam = OrbitCamera::default();
            assert_eq!(cam.clip_mode, ClipPlaneMode::Auto);
            assert_eq!(cam.scene_radius, None);

            let half = radius / 3.0_f32.sqrt();
            cam.focus_bounds([-half, -half, -half], [half, half, half]);

            let Some(recorded_r) = cam.scene_radius else {
                panic!("focus_bounds must record scene_radius");
            };
            assert!(
                (recorded_r - radius).abs() <= radius * 1e-4,
                "recorded radius must match bounding sphere radius"
            );

            let expected_min_d = (recorded_r * 0.02).max(1e-6);
            let expected_max_d = (recorded_r * 100.0).max(expected_min_d * 1000.0);
            assert!((cam.constraints.min_distance - expected_min_d).abs() <= expected_min_d * 1e-5);
            assert!((cam.constraints.max_distance - expected_max_d).abs() <= expected_max_d * 1e-5);

            // 首帧对焦透视模式：整个包围球必须完整落在 [near, far] 区间内。
            let (eff_near, eff_far) = cam.effective_clip_planes();
            let persp = cam.to_camera_state();
            assert_eq!(persp.near, eff_near);
            assert_eq!(persp.far, eff_far);
            assert!(persp.near.is_finite() && persp.far.is_finite());
            assert!(persp.near >= 1e-6 && persp.far > persp.near);
            assert!(
                persp.near < cam.distance - recorded_r,
                "near plane must stay in front of model front surface"
            );
            assert!(
                persp.far > cam.distance + recorded_r,
                "far plane must enclose model back surface"
            );

            // 切换正交投影：裁剪面一致，且 half_height 遵循 1e-6 地板而非旧 1e-3 / 3.5 回退。
            cam.set_projection(ProjectionMode::Orthographic);
            let ortho = cam.to_camera_state();
            assert_eq!(ortho.near, eff_near);
            assert_eq!(ortho.far, eff_far);
            let expected_half_h = (cam.distance * (cam.fov_y_rad * 0.5).tan()).max(1e-6);
            assert!(matches!(
                ortho.projection,
                CameraProjection::Orthographic { half_height }
                    if half_height.is_finite()
                        && half_height >= 1e-6
                        && (half_height - expected_half_h).abs() <= expected_half_h * 1e-4
            ));
            cam.set_projection(ProjectionMode::Perspective);

            // 极限拉近 dolly：钳制至 min_distance，且裁剪面实时跟随视距收缩。
            cam.dolly(1e-6);
            assert!(
                (cam.distance - cam.constraints.min_distance).abs()
                    <= cam.constraints.min_distance * 1e-5
            );
            let close_state = cam.to_camera_state();
            assert!(close_state.near.is_finite() && close_state.far.is_finite());
            assert!(close_state.near >= 1e-6 && close_state.far > close_state.near);
            assert!(close_state.near < cam.distance);
            assert!(close_state.far > cam.distance + recorded_r);

            // 极限拉远 dolly：钳制至 max_distance，且远裁剪面持续覆盖完整模型。
            cam.dolly(1e9);
            assert!(
                (cam.distance - cam.constraints.max_distance).abs()
                    <= cam.constraints.max_distance * 1e-5
            );
            let far_state = cam.to_camera_state();
            assert!(far_state.near.is_finite() && far_state.far.is_finite());
            assert!(far_state.near >= 1e-6 && far_state.far > far_state.near);
            assert!(far_state.near < cam.distance - recorded_r);
            assert!(far_state.far > cam.distance + recorded_r);
        }
    }

    #[test]
    fn micro_scale_pan_and_orthographic_distance_honor_1e_6_floor() {
        let mut cam = OrbitCamera {
            orbit_yaw: 0.0,
            orbit_pitch: 0.0,
            distance: 2e-6,
            projection: ProjectionMode::Orthographic,
            ..OrbitCamera::default()
        };
        cam.pan(1.0, 0.0);
        // 平移缩放步长应为 2e-6 而非旧 1e-3 硬地板。
        assert!((cam.target[0] - 2e-6).abs() < 1e-9);

        let ortho = cam.to_camera_state();
        assert!(matches!(
            ortho.projection,
            CameraProjection::Orthographic { half_height }
                if (half_height - 1e-6).abs() < 1e-9
        ));
    }

    #[test]
    fn manual_clip_mode_sanitizes_invalid_values_without_legacy_bounce() {
        // 原致盲陷阱：<= 1e-4 时绝不能回弹到 0.05。
        let micro_manual = OrbitCamera::default().with_clip_mode(ClipPlaneMode::Manual {
            near: 5e-5,
            far: 1.0,
        });
        let micro_state = micro_manual.to_camera_state();
        assert!((micro_state.near - 5e-5).abs() < 1e-9);
        assert!((micro_state.far - 1.0).abs() < 1e-6);

        // 非有限值、负值与倒置区间消毒不变量。
        let cases = [
            (f32::NAN, f32::NAN),
            (f32::INFINITY, 10.0),
            (0.01, f32::NEG_INFINITY),
            (-5.0, -1.0),
            (0.0, 0.0),
            (10.0, 5.0),
            (1e-9, 1e-8),
        ];

        for (raw_near, raw_far) in cases {
            let mut cam = OrbitCamera::default();
            cam.set_clip_mode(ClipPlaneMode::Manual {
                near: raw_near,
                far: raw_far,
            });
            let (near, far) = cam.effective_clip_planes();
            let state = cam.to_camera_state();
            assert_eq!(state.near, near);
            assert_eq!(state.far, far);
            assert!(near.is_finite() && far.is_finite());
            assert!(near >= 1e-6);
            assert!(far >= near * 1.01 + 1e-6 - 1e-9);
            assert!(far > near);
        }

        // 校验 NaN 双端时的确定性回退：safe_near = 1e-6，safe_far = 1e-3。
        let nan_cam = OrbitCamera::default().with_clip_mode(ClipPlaneMode::Manual {
            near: f32::NAN,
            far: f32::NAN,
        });
        let (nan_near, nan_far) = nan_cam.effective_clip_planes();
        assert!((nan_near - 1e-6).abs() < 1e-12);
        assert!((nan_far - 1e-3).abs() < 1e-9);

        // 校验倒置区间（near = 10.0, far = 5.0）：safe_far 钳制至 near * 1.01 + 1e-6。
        let inv_cam = OrbitCamera::default().with_clip_mode(ClipPlaneMode::Manual {
            near: 10.0,
            far: 5.0,
        });
        let (inv_near, inv_far) = inv_cam.effective_clip_planes();
        assert!((inv_near - 10.0).abs() < 1e-6);
        assert!((inv_far - (10.0 * 1.01 + 1e-6)).abs() < 1e-5);
    }

    #[test]
    fn non_finite_camera_fields_never_poison_basis_view_or_camera_state() {
        let cam = OrbitCamera {
            orbit_yaw: f32::NAN,
            orbit_pitch: f32::INFINITY,
            distance: f32::NAN,
            target: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            fov_y_rad: f32::NAN,
            ..OrbitCamera::default()
        };

        let (r, u, f) = cam.basis_vectors();
        assert!(r.iter().all(|v| v.is_finite()));
        assert!(u.iter().all(|v| v.is_finite()));
        assert!(f.iter().all(|v| v.is_finite()));

        let eye = cam.eye_position();
        assert!(eye.iter().all(|v| v.is_finite()));

        let view = cam.view_matrix();
        assert!(view.iter().flatten().all(|v| v.is_finite()));

        let state = cam.to_camera_state();
        assert!(state.position.iter().all(|v| v.is_finite()));
        assert!(state.target.iter().all(|v| v.is_finite()));
        assert!(state.up.iter().all(|v| v.is_finite()));
        assert!(state.near.is_finite() && state.far.is_finite() && state.far > state.near);
    }

    #[test]
    fn focus_bounds_handles_nan_fov_and_extreme_large_bounds_without_overflow() {
        let mut cam = OrbitCamera {
            fov_y_rad: f32::NAN,
            ..OrbitCamera::default()
        };
        let huge = 1.0e20_f32;
        cam.focus_bounds([-huge, -huge, -huge], [huge, huge, huge]);

        assert!(cam.target.iter().all(|v| v.is_finite()));
        assert!(cam.distance.is_finite() && cam.distance > 0.0);
        assert!(cam.scene_radius.is_some_and(|r| r.is_finite() && r > huge));
    }

    #[test]
    fn interpolate_preset_recovers_from_non_finite_yaw_pitch() {
        let mut cam = OrbitCamera {
            orbit_yaw: f32::NAN,
            orbit_pitch: f32::NEG_INFINITY,
            ..OrbitCamera::default()
        };
        let still_active = cam.interpolate_preset(ViewPreset::Top, 0.25);
        assert!(!still_active);
        assert!(cam.orbit_yaw.is_finite());
        assert!(cam.orbit_pitch.is_finite());
    }

    #[test]
    fn screen_point_to_ray_handles_degenerate_viewports_and_both_projections() {
        use glam::{Vec2, Vec3};

        let mut cam = OrbitCamera::default();
        cam.snap_to_preset(ViewPreset::Front);
        cam.target = [0.0, 0.0, 0.0];
        cam.distance = 5.0;

        // 零宽、零高、负尺寸及 NaN/±Inf 视口或屏幕坐标均必须零 panic 返回 None。
        let degenerate_cases = [
            (Vec2::new(100.0, 100.0), Vec2::new(0.0, 0.0)),
            (Vec2::new(100.0, 100.0), Vec2::new(0.0, 600.0)),
            (Vec2::new(100.0, 100.0), Vec2::new(800.0, 0.0)),
            (Vec2::new(100.0, 100.0), Vec2::new(-800.0, 600.0)),
            (Vec2::new(f32::NAN, 100.0), Vec2::new(800.0, 600.0)),
            (Vec2::new(100.0, f32::INFINITY), Vec2::new(800.0, 600.0)),
            (Vec2::new(100.0, 100.0), Vec2::new(f32::NAN, 600.0)),
            (Vec2::new(100.0, 100.0), Vec2::new(800.0, f32::NEG_INFINITY)),
        ];
        for (pos, vp) in degenerate_cases {
            cam.projection = ProjectionMode::Perspective;
            assert!(cam.screen_point_to_ray(pos, vp).is_none());
            cam.projection = ProjectionMode::Orthographic;
            assert!(cam.screen_point_to_ray(pos, vp).is_none());
        }

        // 透视中心点拾取射线应从眼点出发并沿相机前向直达目标点。
        cam.projection = ProjectionMode::Perspective;
        let persp_ray = cam
            .screen_point_to_ray(Vec2::new(400.0, 300.0), Vec2::new(800.0, 600.0))
            .expect("valid perspective center ray");
        assert!((persp_ray.origin - Vec3::new(0.0, 0.0, 5.0)).length() < 1e-5);
        assert!((persp_ray.direction - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5);

        // 正交模式右上角拾取射线应保持平行前向且原点向 +X/+Y 偏移。
        cam.projection = ProjectionMode::Orthographic;
        let ortho_ray = cam
            .screen_point_to_ray(Vec2::new(800.0, 0.0), Vec2::new(800.0, 600.0))
            .expect("valid orthographic corner ray");
        assert!((ortho_ray.direction - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5);
        assert!(ortho_ray.origin.x > 0.0 && ortho_ray.origin.y > 0.0);

        // 含 NaN/±Inf 相机字段在有效视口下仍产出有限单位射线。
        let dirty_cam = OrbitCamera {
            orbit_yaw: f32::NAN,
            orbit_pitch: f32::INFINITY,
            distance: f32::NEG_INFINITY,
            target: [f32::NAN, f32::INFINITY, 0.0],
            fov_y_rad: f32::NAN,
            ..OrbitCamera::default()
        };
        let dirty_ray = dirty_cam
            .screen_point_to_ray(Vec2::new(320.0, 240.0), Vec2::new(640.0, 480.0))
            .expect("sanitized camera must yield finite ray");
        assert!(dirty_ray.origin.is_finite());
        assert!(dirty_ray.direction.is_finite());
        assert!((dirty_ray.direction.length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn ray_plane_intersection_guards_parallel_singularities_and_non_finite_inputs() {
        use super::{RAY_PLANE_PARALLEL_EPSILON, Ray3};
        use glam::Vec3;

        // 退化/非有限射线构造均返回 None。
        assert!(Ray3::new(Vec3::ZERO, Vec3::ZERO).is_none());
        assert!(Ray3::new(Vec3::new(f32::NAN, 0.0, 0.0), Vec3::NEG_Z).is_none());
        assert!(Ray3::new(Vec3::ZERO, Vec3::new(f32::INFINITY, 0.0, 0.0)).is_none());

        // 标准垂直相交。
        let ray = Ray3::new(Vec3::new(1.0, 2.0, 5.0), Vec3::NEG_Z).expect("valid ray");
        let hit_t = ray
            .intersect_plane(Vec3::ZERO, Vec3::Z)
            .expect("perpendicular ray hits plane");
        assert!((hit_t - 5.0).abs() < 1e-5);
        let hit_pt = ray
            .intersect_plane_point(Vec3::ZERO, Vec3::Z)
            .expect("forward hit point");
        assert!((hit_pt - Vec3::new(1.0, 2.0, 0.0)).length() < 1e-5);

        // 反向相交：`intersect_plane` 返回负 t，`intersect_plane_point` 返回 None。
        let back_ray = Ray3::new(Vec3::new(0.0, 0.0, 5.0), Vec3::Z).expect("valid ray");
        assert!(
            back_ray
                .intersect_plane(Vec3::ZERO, Vec3::Z)
                .is_some_and(|t| t < 0.0)
        );
        assert!(
            back_ray
                .intersect_plane_point(Vec3::ZERO, Vec3::Z)
                .is_none()
        );

        // 精确平行与阈值内近平行奇异点均必须返回 None。
        let parallel = Ray3::new(Vec3::new(0.0, 1.0, 0.0), Vec3::X).expect("parallel ray");
        assert!(parallel.intersect_plane(Vec3::ZERO, Vec3::Y).is_none());
        let near_parallel = Ray3::new(
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(1.0, RAY_PLANE_PARALLEL_EPSILON * 0.5, 0.0),
        )
        .expect("near parallel ray");
        assert!(near_parallel.intersect_plane(Vec3::ZERO, Vec3::Y).is_none());

        // 退化法线与 NaN/±Inf 平面参数均返回 None。
        assert!(ray.intersect_plane(Vec3::ZERO, Vec3::ZERO).is_none());
        assert!(
            ray.intersect_plane(Vec3::splat(f32::NAN), Vec3::Z)
                .is_none()
        );
        assert!(
            ray.intersect_plane(Vec3::ZERO, Vec3::splat(f32::INFINITY))
                .is_none()
        );
        assert!(ray.point_at(f32::NAN).is_none());
        assert!(ray.point_at(f32::INFINITY).is_none());
    }

    #[test]
    fn extreme_finite_camera_values_never_overflow_clip_planes_or_view_matrix() {
        let extreme = OrbitCamera {
            distance: f32::MAX,
            target: [f32::MAX, -f32::MAX, 0.0],
            scene_radius: Some(f32::MAX),
            clip_mode: ClipPlaneMode::Manual {
                near: f32::MAX,
                far: f32::MAX,
            },
            projection: ProjectionMode::Orthographic,
            ..OrbitCamera::default()
        };
        let (near, far) = extreme.effective_clip_planes();
        assert!(near.is_finite() && far.is_finite() && far > near);

        let eye = extreme.eye_position();
        assert!(eye.iter().all(|v| v.is_finite()));

        let view = extreme.view_matrix();
        assert!(view.iter().flatten().all(|v| v.is_finite()));

        let state = extreme.to_camera_state();
        assert!(state.position.iter().all(|v| v.is_finite()));
        assert!(state.near.is_finite() && state.far.is_finite() && state.far > state.near);
        assert!(matches!(
            state.projection,
            CameraProjection::Orthographic { half_height } if half_height.is_finite() && half_height > 0.0
        ));
    }

    #[test]
    fn orbit_camera_and_picking_ray_are_bit_deterministic_across_double_runs() {
        use glam::{Vec2, Vec3};

        let run = || {
            let mut cam = OrbitCamera::default();
            cam.orbit([18.5, -7.25], 0.012);
            cam.pan(0.15, -0.08);
            cam.dolly(0.85);
            let view = cam.view_matrix();
            let state = cam.to_camera_state();
            let ray = cam
                .screen_point_to_ray(Vec2::new(612.5, 294.25), Vec2::new(1280.0, 720.0))
                .expect("deterministic ray");
            let hit = ray
                .intersect_plane_point(Vec3::ZERO, Vec3::Y)
                .expect("deterministic plane hit");
            (view, state, ray, hit)
        };

        let (v1, s1, r1, h1) = run();
        let (v2, s2, r2, h2) = run();
        assert_eq!(bytemuck::bytes_of(&v1), bytemuck::bytes_of(&v2));
        assert_eq!(s1.position.map(f32::to_bits), s2.position.map(f32::to_bits));
        assert_eq!(s1.target.map(f32::to_bits), s2.target.map(f32::to_bits));
        assert_eq!(s1.up.map(f32::to_bits), s2.up.map(f32::to_bits));
        assert_eq!(s1.near.to_bits(), s2.near.to_bits());
        assert_eq!(s1.far.to_bits(), s2.far.to_bits());
        assert_eq!(
            bytemuck::bytes_of(&r1.origin),
            bytemuck::bytes_of(&r2.origin)
        );
        assert_eq!(
            bytemuck::bytes_of(&r1.direction),
            bytemuck::bytes_of(&r2.direction)
        );
        assert_eq!(bytemuck::bytes_of(&h1), bytemuck::bytes_of(&h2));
    }
}
