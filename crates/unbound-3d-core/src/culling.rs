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
        self.planes
            .iter()
            .all(|plane| plane.signed_distance(point) >= 0.0)
    }

    /// 测试轴对齐包围盒是否与视锥相交或被包含（保守快速剔除测试）。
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
            if plane.signed_distance(p_vertex) < 0.0 {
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

            if plane.signed_distance(Vec3::new(px, py, pz)) < 0.0 {
                return FrustumIntersection::Outside;
            }
            if all_inside && plane.signed_distance(Vec3::new(nx, ny, nz)) < 0.0 {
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

#[cfg(test)]
mod tests {
    use glam::camera::rh::view::look_at_mat4;
    use glam::{Mat4, Vec3, Vec4};

    use super::{Frustum, FrustumIntersection, Plane};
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
}
