//! 视锥体 6 平面提取与 AABB 相交剔除算法（纯 CPU、零 Vulkan 依赖）。
//!
//! 同时支持 Vulkan 标准深度 `[0, 1]`（定向光正交阴影通道）与 Reverse-Z `[1, 0]`（主渲染通道），
//! 所有平面法线均朝向视锥内部，满足 `normal.dot(p) + d >= 0.0` 时点位于平面内侧。

use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::mesh::Aabb;

/// 视锥体 6 平面索引常量：左裁剪面。
pub const FRUSTUM_PLANE_LEFT: usize = 0;
/// 视锥体 6 平面索引常量：右裁剪面。
pub const FRUSTUM_PLANE_RIGHT: usize = 1;
/// 视锥体 6 平面索引常量：下裁剪面。
pub const FRUSTUM_PLANE_BOTTOM: usize = 2;
/// 视锥体 6 平面索引常量：上裁剪面。
pub const FRUSTUM_PLANE_TOP: usize = 3;
/// 视锥体 6 平面索引常量：近裁剪面。
pub const FRUSTUM_PLANE_NEAR: usize = 4;
/// 视锥体 6 平面索引常量：远裁剪面。
pub const FRUSTUM_PLANE_FAR: usize = 5;

/// 三维归一化裁剪平面（方程：`normal.dot(p) + d = 0`，内侧为正）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    /// 指向视锥内部的单位法线向量。
    pub normal: Vec3,
    /// 平面常量偏移项 `d`。
    pub d: f32,
}

impl Plane {
    /// 直接从法线与常量偏移构造并归一化平面；退化或非有限输入回退为恒为内侧的安全平面。
    #[must_use]
    pub fn from_vec4(raw: Vec4) -> Self {
        let n = raw.truncate();
        let len_sq = n.length_squared();
        if !len_sq.is_finite() || len_sq <= 1e-12 || !raw.w.is_finite() {
            return Self {
                normal: Vec3::ZERO,
                d: 1.0,
            };
        }
        let inv_len = len_sq.sqrt().recip();
        Self {
            normal: n * inv_len,
            d: raw.w * inv_len,
        }
    }

    /// 通过法线与平面上一点构造归一化平面。
    #[must_use]
    pub fn from_normal_and_point(normal: Vec3, point: Vec3) -> Self {
        let len_sq = normal.length_squared();
        if !len_sq.is_finite() || len_sq <= 1e-12 || !point.is_finite() {
            return Self {
                normal: Vec3::ZERO,
                d: 1.0,
            };
        }
        let unit = normal * len_sq.sqrt().recip();
        Self {
            normal: unit,
            d: -unit.dot(point),
        }
    }

    /// 计算点到平面的有符号距离（`>= 0.0` 表示位于平面内侧或平面上）。
    #[inline]
    #[must_use]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        self.normal.dot(point) + self.d
    }
}

/// 三维包围球（用于视锥快速剔除与边界相切/退化零体积判定）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingSphere {
    /// 球心世界坐标。
    pub center: Vec3,
    /// 球体半径（`0.0` 表示合法的退化零体积点球，负值或非有限值视为无效）。
    pub radius: f32,
}

impl BoundingSphere {
    /// 以显式球心与半径构造包围球。
    #[inline]
    #[must_use]
    pub const fn new(center: Vec3, radius: f32) -> Self {
        Self { center, radius }
    }

    /// 从有效 [`Aabb`] 构造紧密外接包围球；无效包围盒返回 `None`。
    #[inline]
    #[must_use]
    pub fn from_aabb(aabb: Aabb) -> Option<Self> {
        if !aabb.is_valid() {
            return None;
        }
        let sphere = Self {
            center: aabb.center_vec3(),
            radius: aabb.radius(),
        };
        sphere.is_valid().then_some(sphere)
    }

    /// 校验球心有限且半径非负有限（允许 `radius == 0.0` 的退化零体积球）。
    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.center.is_finite() && self.radius.is_finite() && self.radius >= 0.0
    }

    /// 若包围球有效且半径严格为零（退化零体积点球）则返回 `true`。
    #[inline]
    #[must_use]
    pub fn is_degenerate(&self) -> bool {
        self.is_valid() && self.radius == 0.0
    }

    /// 按给定仿射矩阵将包围球保守变换至世界空间（半径按三轴最大列模长缩放）。
    #[must_use]
    pub fn transformed(&self, model: Mat4) -> Option<Self> {
        if !self.is_valid() || !model.is_finite() {
            return None;
        }
        let center = model.transform_point3(self.center);
        let sx = model.x_axis.truncate().length();
        let sy = model.y_axis.truncate().length();
        let sz = model.z_axis.truncate().length();
        let max_scale = sx.max(sy).max(sz);
        let radius = self.radius * max_scale;
        let out = Self { center, radius };
        out.is_valid().then_some(out)
    }
}

/// 轴对齐包围盒与视锥体的三态空间关系分类。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrustumIntersection {
    /// 完全位于视锥外部（可立即剔除整棵子树）。
    Outside,
    /// 与至少一个视锥平面相交（需继续细分检测）。
    Intersecting,
    /// 完全位于视锥内部（可免检收录整棵子树）。
    Inside,
}

/// 6 平面凸视锥体（左、右、下、上、近、远）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Frustum {
    planes: [Plane; 6],
}

impl Frustum {
    /// 从 Vulkan 标准深度 `[0, 1]`（`near -> 0.0, far -> 1.0`）的列主序 `proj * view` 提取 6 平面。
    ///
    /// 适用于定向光正交阴影投影（`orthographic_rh_zo`）与标准透视投影（`perspective_rh_zo`）。
    #[must_use]
    pub fn from_view_proj(view_proj: Mat4) -> Self {
        let r0 = view_proj.row(0);
        let r1 = view_proj.row(1);
        let r2 = view_proj.row(2);
        let r3 = view_proj.row(3);

        Self {
            planes: [
                Plane::from_vec4(r3 + r0),
                Plane::from_vec4(r3 - r0),
                Plane::from_vec4(r3 + r1),
                Plane::from_vec4(r3 - r1),
                Plane::from_vec4(r2),
                Plane::from_vec4(r3 - r2),
            ],
        }
    }

    /// 从 Vulkan Reverse-Z 深度 `[1, 0]`（`near -> 1.0, far -> 0.0`）的列主序 `proj * view` 提取 6 平面。
    ///
    /// 适用于主渲染通道（`perspective_rh_zo_reverse_z` / `orthographic_rh_zo_reverse_z`），
    /// 保证 `near_plane()` 与 `far_plane()` 分别对应物理近平面与物理远平面。
    #[must_use]
    pub fn from_view_proj_reverse_z(view_proj: Mat4) -> Self {
        let r0 = view_proj.row(0);
        let r1 = view_proj.row(1);
        let r2 = view_proj.row(2);
        let r3 = view_proj.row(3);

        Self {
            planes: [
                Plane::from_vec4(r3 + r0),
                Plane::from_vec4(r3 - r0),
                Plane::from_vec4(r3 + r1),
                Plane::from_vec4(r3 - r1),
                Plane::from_vec4(r3 - r2),
                Plane::from_vec4(r2),
            ],
        }
    }

    /// 从列主序二维数组构造标准 `[0, 1]` 视锥体。
    #[must_use]
    pub fn from_cols_array_2d(view_proj: &[[f32; 4]; 4]) -> Self {
        Self::from_view_proj(Mat4::from_cols_array_2d(view_proj))
    }

    /// 从列主序二维数组构造 Reverse-Z `[1, 0]` 视锥体。
    #[must_use]
    pub fn from_cols_array_2d_reverse_z(view_proj: &[[f32; 4]; 4]) -> Self {
        Self::from_view_proj_reverse_z(Mat4::from_cols_array_2d(view_proj))
    }

    /// 返回全部 6 个归一化视锥平面（顺序：左、右、下、上、近、远）。
    #[inline]
    #[must_use]
    pub const fn planes(&self) -> &[Plane; 6] {
        &self.planes
    }

    /// 返回近裁剪面。
    #[inline]
    #[must_use]
    pub const fn near_plane(&self) -> Plane {
        self.planes[FRUSTUM_PLANE_NEAR]
    }

    /// 返回远裁剪面。
    #[inline]
    #[must_use]
    pub const fn far_plane(&self) -> Plane {
        self.planes[FRUSTUM_PLANE_FAR]
    }

    /// 测试单个三维点是否位于视锥内部或边界上。
    #[inline]
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> bool {
        if !point.is_finite() {
            return false;
        }
        self.planes.iter().all(|plane| {
            let d = plane.signed_distance(point);
            d.is_finite() && d >= 0.0
        })
    }

    /// 测试轴对齐包围盒是否与视锥相交或被包含（保守快速剔除测试，外侧相切与退化零体积点/面均按闭合边界处理）。
    #[inline]
    #[must_use]
    pub fn intersects_aabb(&self, aabb: Aabb) -> bool {
        if !aabb.is_valid() {
            return false;
        }
        for plane in &self.planes {
            let p_vertex = Vec3::new(
                if plane.normal.x >= 0.0 {
                    aabb.max[0]
                } else {
                    aabb.min[0]
                },
                if plane.normal.y >= 0.0 {
                    aabb.max[1]
                } else {
                    aabb.min[1]
                },
                if plane.normal.z >= 0.0 {
                    aabb.max[2]
                } else {
                    aabb.min[2]
                },
            );
            let p_dist = plane.signed_distance(p_vertex);
            if !p_dist.is_finite() || p_dist < 0.0 {
                return false;
            }
        }
        true
    }

    /// 对轴对齐包围盒执行三态视锥分类（`Outside` / `Intersecting` / `Inside`），
    /// 供 BVH 遍历在 `Inside` 时整棵子树免检快路径收录。
    #[inline]
    #[must_use]
    pub fn classify_aabb(&self, aabb: Aabb) -> FrustumIntersection {
        if !aabb.is_valid() {
            return FrustumIntersection::Outside;
        }
        let mut all_inside = true;
        for plane in &self.planes {
            let (px, nx) = if plane.normal.x >= 0.0 {
                (aabb.max[0], aabb.min[0])
            } else {
                (aabb.min[0], aabb.max[0])
            };
            let (py, ny) = if plane.normal.y >= 0.0 {
                (aabb.max[1], aabb.min[1])
            } else {
                (aabb.min[1], aabb.max[1])
            };
            let (pz, nz) = if plane.normal.z >= 0.0 {
                (aabb.max[2], aabb.min[2])
            } else {
                (aabb.min[2], aabb.max[2])
            };

            let p_dist = plane.signed_distance(Vec3::new(px, py, pz));
            if !p_dist.is_finite() || p_dist < 0.0 {
                return FrustumIntersection::Outside;
            }
            if all_inside {
                let n_dist = plane.signed_distance(Vec3::new(nx, ny, nz));
                if !n_dist.is_finite() || n_dist < 0.0 {
                    all_inside = false;
                }
            }
        }
        if all_inside {
            FrustumIntersection::Inside
        } else {
            FrustumIntersection::Intersecting
        }
    }

    /// 测试包围球是否与视锥相交或被包含（外侧相切 `dist == -radius` 与退化零体积点球均保守视为相交）。
    #[inline]
    #[must_use]
    pub fn intersects_sphere(&self, sphere: BoundingSphere) -> bool {
        if !sphere.is_valid() {
            return false;
        }
        for plane in &self.planes {
            let dist = plane.signed_distance(sphere.center);
            if !dist.is_finite() || dist < -sphere.radius {
                return false;
            }
        }
        true
    }

    /// 对包围球执行三态视锥分类（`Outside` / `Intersecting` / `Inside`）：
    /// - 任一平面满足 `dist < -radius`（或非有限）判为 `Outside`；
    /// - 全部平面满足 `dist >= radius` 判为 `Inside`（含内侧相切与位于边界/内部的零体积点球）；
    /// - 其余情况判为 `Intersecting`（含外侧相切 `dist == -radius`）。
    #[inline]
    #[must_use]
    pub fn classify_sphere(&self, sphere: BoundingSphere) -> FrustumIntersection {
        if !sphere.is_valid() {
            return FrustumIntersection::Outside;
        }
        let mut all_inside = true;
        for plane in &self.planes {
            let dist = plane.signed_distance(sphere.center);
            if !dist.is_finite() || dist < -sphere.radius {
                return FrustumIntersection::Outside;
            }
            if all_inside && dist < sphere.radius {
                all_inside = false;
            }
        }
        if all_inside {
            FrustumIntersection::Inside
        } else {
            FrustumIntersection::Intersecting
        }
    }
}

/// 从右手 `[0, 1]` 深度视图投影矩阵提取的 6 平面归一化视锥体（带显式有效标志）。
///
/// 每个平面以 `(nx, ny, nz, d)` 存储且法线指向视锥内部，满足 `n.dot(p) + d >= 0.0` 时点位于内侧。
/// 与 [`Frustum`] 共享同一 Gribb-Hartmann 提取契约，区别在于本类型在遇到非有限或退化输入时
/// 将自身标记为无效并安全拒绝全部相交查询，适合合批与光源裁剪前置过滤。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewFrustumPlanes {
    planes: [Vec4; 6],
    valid: bool,
}

/// [`ViewFrustumPlanes`] 的公开别名，提供基于 Gribb-Hartmann 方法的视锥剔除能力。
pub type FrustumPlanes = ViewFrustumPlanes;

impl Default for ViewFrustumPlanes {
    fn default() -> Self {
        Self::invalid()
    }
}

impl ViewFrustumPlanes {
    /// 左裁剪面索引（`x >= -w`）。
    pub const PLANE_LEFT: usize = FRUSTUM_PLANE_LEFT;
    /// 右裁剪面索引（`x <= w`）。
    pub const PLANE_RIGHT: usize = FRUSTUM_PLANE_RIGHT;
    /// 下裁剪面索引（`y >= -w`）。
    pub const PLANE_BOTTOM: usize = FRUSTUM_PLANE_BOTTOM;
    /// 上裁剪面索引（`y <= w`）。
    pub const PLANE_TOP: usize = FRUSTUM_PLANE_TOP;
    /// 近裁剪面索引（`z >= 0`，右手 `[0, 1]` 深度）。
    pub const PLANE_NEAR: usize = FRUSTUM_PLANE_NEAR;
    /// 远裁剪面索引（`z <= w`，右手 `[0, 1]` 深度）。
    pub const PLANE_FAR: usize = FRUSTUM_PLANE_FAR;

    /// 构造无效视锥体，安全拒绝后续所有剔除查询。
    #[inline]
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            planes: [Vec4::ZERO; 6],
            valid: false,
        }
    }

    /// 使用 Gribb-Hartmann 方法从右手 `[0, 1]` 深度 `view_proj` 提取 6 个归一化内向平面。
    ///
    /// 若 `view_proj` 含非有限元素或出现近零法线退化平面，则返回无效视锥体且全部相交查询返回 `false`。
    #[must_use]
    pub fn from_view_proj(view_proj: Mat4) -> Self {
        if !view_proj.is_finite() {
            return Self::invalid();
        }

        let row0 = view_proj.row(0);
        let row1 = view_proj.row(1);
        let row2 = view_proj.row(2);
        let row3 = view_proj.row(3);

        let raw_planes = [
            row3 + row0,
            row3 - row0,
            row3 + row1,
            row3 - row1,
            row2,
            row3 - row2,
        ];

        let mut normalized = [Vec4::ZERO; 6];
        for (dst, raw) in normalized.iter_mut().zip(raw_planes.iter()) {
            let Some(plane) = normalize_plane_vec4(*raw) else {
                return Self::invalid();
            };
            *dst = plane;
        }

        Self {
            planes: normalized,
            valid: true,
        }
    }

    /// 当 6 个视锥平面均有限且为单位法线时返回 `true`。
    #[inline]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// 返回按 `[Left, Right, Bottom, Top, Near, Far]` 排列的 6 个归一化平面。
    #[inline]
    #[must_use]
    pub const fn planes(&self) -> &[Vec4; 6] {
        &self.planes
    }

    /// 若本视锥体有效则转换为通用 [`Frustum`]，无效时返回 `None`。
    #[must_use]
    pub fn to_frustum(&self) -> Option<Frustum> {
        if !self.valid {
            return None;
        }
        Some(Frustum {
            planes: self.planes.map(Plane::from_vec4),
        })
    }

    /// 判断点 `point` 是否位于视锥内部或边界上；无效视锥或非有限点返回 `false`。
    #[inline]
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> bool {
        self.intersects_sphere(point, 0.0)
    }

    /// 判断包围球 `(center, radius)` 是否与视锥相交或位于其内部。
    #[must_use]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        if !self.valid || !center.is_finite() || !radius.is_finite() || radius < 0.0 {
            return false;
        }

        for plane in &self.planes {
            let signed_dist =
                plane.x * center.x + plane.y * center.y + plane.z * center.z + plane.w;
            if signed_dist < -radius {
                return false;
            }
        }
        true
    }

    /// 判断轴对齐包围盒 [`Aabb`] 是否与视锥相交或位于其内部（采用正顶点半空间测试）。
    #[must_use]
    pub fn intersects_aabb(&self, aabb: Aabb) -> bool {
        if !self.valid {
            return false;
        }
        if !aabb.min.iter().all(|v| v.is_finite()) || !aabb.max.iter().all(|v| v.is_finite()) {
            return false;
        }

        let min_x = aabb.min[0].min(aabb.max[0]);
        let min_y = aabb.min[1].min(aabb.max[1]);
        let min_z = aabb.min[2].min(aabb.max[2]);
        let max_x = aabb.min[0].max(aabb.max[0]);
        let max_y = aabb.min[1].max(aabb.max[1]);
        let max_z = aabb.min[2].max(aabb.max[2]);

        for plane in &self.planes {
            let px = if plane.x >= 0.0 { max_x } else { min_x };
            let py = if plane.y >= 0.0 { max_y } else { min_y };
            let pz = if plane.z >= 0.0 { max_z } else { min_z };
            if plane.x * px + plane.y * py + plane.z * pz + plane.w < 0.0 {
                return false;
            }
        }
        true
    }
}

fn normalize_plane_vec4(raw: Vec4) -> Option<Vec4> {
    if !raw.is_finite() {
        return None;
    }
    let normal_len_sq = raw.x * raw.x + raw.y * raw.y + raw.z * raw.z;
    if !normal_len_sq.is_finite() || normal_len_sq <= 1e-12 {
        return None;
    }
    let inv_len = normal_len_sq.sqrt().recip();
    let normalized = raw * inv_len;
    if normalized.is_finite() {
        Some(normalized)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use glam::camera::rh::view::look_at_mat4;
    use glam::{Mat4, Vec3, Vec4};

    use super::{BoundingSphere, Frustum, FrustumIntersection, Plane};
    use crate::mesh::Aabb;

    /// 构建标准右手坐标系 Reverse-Z 透视投影矩阵（与 `unbound-3d-render` 完全同构）。
    fn test_perspective_reverse_z(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let f = (fov_y_rad * 0.5).tan().recip();
        let c22 = near / (far - near);
        let c32 = far * c22;
        Mat4::from_cols_array_2d(&[
            [f / aspect, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, c22, -1.0],
            [0.0, 0.0, c32, 0.0],
        ])
    }

    /// 构建标准右手坐标系 `[0, 1]` 正交投影矩阵（与定向光阴影通道完全同构）。
    fn test_orthographic_zo(half_h: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
        let half_w = half_h * aspect;
        let inv_z = 1.0 / (near - far);
        Mat4::from_cols_array_2d(&[
            [1.0 / half_w, 0.0, 0.0, 0.0],
            [0.0, 1.0 / half_h, 0.0, 0.0],
            [0.0, 0.0, inv_z, 0.0],
            [0.0, 0.0, near * inv_z, 1.0],
        ])
    }

    #[test]
    fn reverse_z_perspective_frustum_extracts_six_planes_and_classifies_points() {
        let view = look_at_mat4(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = test_perspective_reverse_z(core::f32::consts::FRAC_PI_2, 1.0, 1.0, 20.0);
        let frustum = Frustum::from_view_proj_reverse_z(proj * view);

        // 视锥中心点（z = 0，距相机 5.0，在 [1, 20] 内）。
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, 0.0)));
        // 相机前方近平面内侧与外侧（相机在 z=5，近平面在 z=4，远平面在 z=-15）。
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, 3.9)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, 4.1)));
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, -14.9)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, -15.1)));
        // 在 z = 0（距相机 5），90° FOV 半宽/半高均为 5.0。
        assert!(frustum.contains_point(Vec3::new(4.9, 0.0, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(5.1, 0.0, 0.0)));
        assert!(frustum.contains_point(Vec3::new(-4.9, 0.0, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(-5.1, 0.0, 0.0)));
        assert!(frustum.contains_point(Vec3::new(0.0, 4.9, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 5.1, 0.0)));
        assert!(frustum.contains_point(Vec3::new(0.0, -4.9, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(0.0, -5.1, 0.0)));

        // 验证近平面法线指向 -Z（相机前向），远平面法线指向 +Z。
        assert!(frustum.near_plane().normal.z < -0.99);
        assert!(frustum.far_plane().normal.z > 0.99);
    }

    #[test]
    fn orthographic_shadow_frustum_classifies_inside_intersecting_and_outside_aabbs() {
        let view = look_at_mat4(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let proj = test_orthographic_zo(4.0, 1.0, 2.0, 18.0);
        // 视锥覆盖 x ∈ [-4, 4], y ∈ [-4, 4], z ∈ [-8, 8]。
        let frustum = Frustum::from_view_proj(proj * view);

        let inside = Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let crossing_right = Aabb::new([3.5, -0.5, -0.5], [5.5, 0.5, 0.5]);
        let crossing_far = Aabb::new([-0.5, -0.5, -9.0], [0.5, 0.5, -7.5]);
        let outside_left = Aabb::new([-8.0, -1.0, -1.0], [-4.5, 1.0, 1.0]);
        let outside_behind = Aabb::new([-1.0, -1.0, 8.5], [1.0, 1.0, 10.0]);
        let invalid = Aabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]);

        assert_eq!(frustum.classify_aabb(inside), FrustumIntersection::Inside);
        assert!(frustum.intersects_aabb(inside));

        assert_eq!(
            frustum.classify_aabb(crossing_right),
            FrustumIntersection::Intersecting
        );
        assert!(frustum.intersects_aabb(crossing_right));

        assert_eq!(
            frustum.classify_aabb(crossing_far),
            FrustumIntersection::Intersecting
        );
        assert!(frustum.intersects_aabb(crossing_far));

        assert_eq!(
            frustum.classify_aabb(outside_left),
            FrustumIntersection::Outside
        );
        assert!(!frustum.intersects_aabb(outside_left));

        assert_eq!(
            frustum.classify_aabb(outside_behind),
            FrustumIntersection::Outside
        );
        assert!(!frustum.intersects_aabb(outside_behind));

        assert_eq!(frustum.classify_aabb(invalid), FrustumIntersection::Outside);
        assert!(!frustum.intersects_aabb(invalid));
    }

    #[test]
    fn degenerate_plane_falls_back_safely_without_nan() {
        let p = Plane::from_vec4(Vec4::new(0.0, 0.0, 0.0, f32::NAN));
        assert!(p.signed_distance(Vec3::ZERO) > 0.0);
        let p2 = Plane::from_normal_and_point(Vec3::ZERO, Vec3::ONE);
        assert!(p2.signed_distance(Vec3::new(100.0, -50.0, 20.0)) > 0.0);
    }

    #[test]
    fn aabb_and_sphere_frustum_handle_tangent_contained_and_degenerate_zero_volume_cases() {
        let view = look_at_mat4(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let proj = test_orthographic_zo(4.0, 1.0, 2.0, 18.0);
        // 正交视锥精确覆盖 x ∈ [-4, 4], y ∈ [-4, 4], z ∈ [-8, 8]。
        let frustum = Frustum::from_view_proj(proj * view);

        // 1) AABB 边界相切与完全包含：
        // 外侧相切于右平面 x = 4.0（p_vertex.x = 4.0 => dist == 0, n_vertex.x = 6.0 => dist < 0）。
        let aabb_tangent_out = Aabb::new([4.0, -1.0, -1.0], [6.0, 1.0, 1.0]);
        assert_eq!(
            frustum.classify_aabb(aabb_tangent_out),
            FrustumIntersection::Intersecting
        );
        assert!(frustum.intersects_aabb(aabb_tangent_out));

        // 内侧相切于右平面 x = 4.0（全部顶点位于视锥内或平面上）。
        let aabb_tangent_in = Aabb::new([2.0, -1.0, -1.0], [4.0, 1.0, 1.0]);
        assert_eq!(
            frustum.classify_aabb(aabb_tangent_in),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_aabb(aabb_tangent_in));

        // 2) 退化零体积 AABB（点、线段、平面片）：
        let point_inside = Aabb::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let point_on_plane = Aabb::new([4.0, 0.0, 0.0], [4.0, 0.0, 0.0]);
        let point_outside = Aabb::new([4.01, 0.0, 0.0], [4.01, 0.0, 0.0]);
        let flat_sheet_crossing = Aabb::new([3.0, 0.0, 0.0], [5.0, 0.0, 0.0]);

        assert_eq!(
            frustum.classify_aabb(point_inside),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_aabb(point_inside));
        assert_eq!(
            frustum.classify_aabb(point_on_plane),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_aabb(point_on_plane));
        assert_eq!(
            frustum.classify_aabb(point_outside),
            FrustumIntersection::Outside
        );
        assert!(!frustum.intersects_aabb(point_outside));
        assert_eq!(
            frustum.classify_aabb(flat_sheet_crossing),
            FrustumIntersection::Intersecting
        );
        assert!(frustum.intersects_aabb(flat_sheet_crossing));

        // 3) 包围球：完全包含、内侧相切、外侧相切、相交、外部、退化零体积与非法半径。
        let sphere_inside = BoundingSphere::new(Vec3::ZERO, 1.0);
        let sphere_tangent_in = BoundingSphere::new(Vec3::new(3.0, 0.0, 0.0), 1.0);
        let sphere_tangent_out = BoundingSphere::new(Vec3::new(5.0, 0.0, 0.0), 1.0);
        let sphere_crossing = BoundingSphere::new(Vec3::new(4.0, 0.0, 0.0), 1.0);
        let sphere_outside = BoundingSphere::new(Vec3::new(5.5, 0.0, 0.0), 1.0);
        let sphere_zero_in = BoundingSphere::new(Vec3::ZERO, 0.0);
        let sphere_zero_on_plane = BoundingSphere::new(Vec3::new(4.0, 0.0, 0.0), 0.0);
        let sphere_zero_out = BoundingSphere::new(Vec3::new(4.1, 0.0, 0.0), 0.0);
        let sphere_neg = BoundingSphere::new(Vec3::ZERO, -0.5);
        let sphere_nan = BoundingSphere::new(Vec3::new(f32::NAN, 0.0, 0.0), 1.0);

        assert_eq!(
            frustum.classify_sphere(sphere_inside),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_sphere(sphere_inside));

        assert_eq!(
            frustum.classify_sphere(sphere_tangent_in),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_sphere(sphere_tangent_in));

        assert_eq!(
            frustum.classify_sphere(sphere_tangent_out),
            FrustumIntersection::Intersecting
        );
        assert!(frustum.intersects_sphere(sphere_tangent_out));

        assert_eq!(
            frustum.classify_sphere(sphere_crossing),
            FrustumIntersection::Intersecting
        );
        assert!(frustum.intersects_sphere(sphere_crossing));

        assert_eq!(
            frustum.classify_sphere(sphere_outside),
            FrustumIntersection::Outside
        );
        assert!(!frustum.intersects_sphere(sphere_outside));

        assert!(sphere_zero_in.is_degenerate());
        assert_eq!(
            frustum.classify_sphere(sphere_zero_in),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_sphere(sphere_zero_in));

        assert_eq!(
            frustum.classify_sphere(sphere_zero_on_plane),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_sphere(sphere_zero_on_plane));

        assert_eq!(
            frustum.classify_sphere(sphere_zero_out),
            FrustumIntersection::Outside
        );
        assert!(!frustum.intersects_sphere(sphere_zero_out));

        assert!(!sphere_neg.is_valid());
        assert_eq!(
            frustum.classify_sphere(sphere_neg),
            FrustumIntersection::Outside
        );
        assert!(!frustum.intersects_sphere(sphere_neg));

        assert!(!sphere_nan.is_valid());
        assert_eq!(
            frustum.classify_sphere(sphere_nan),
            FrustumIntersection::Outside
        );
        assert!(!frustum.intersects_sphere(sphere_nan));

        // 4) BoundingSphere::from_aabb 与 transformed 校验：
        let from_box = BoundingSphere::from_aabb(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]))
            .expect("valid aabb sphere");
        assert!((from_box.radius - 3.0_f32.sqrt()).abs() < 1e-5);
        let scaled = from_box
            .transformed(Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 3.0, 1.0),
                glam::Quat::IDENTITY,
                Vec3::new(1.0, 0.0, 0.0),
            ))
            .expect("transformed sphere");
        assert!((scaled.center - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
        assert!((scaled.radius - 3.0 * 3.0_f32.sqrt()).abs() < 1e-4);
        assert!(
            from_box
                .transformed(Mat4::from_translation(Vec3::new(f32::NAN, 0.0, 0.0)))
                .is_none()
        );
    }
}
