use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::mesh::Aabb;

pub const FRUSTUM_PLANE_LEFT: usize = 0;
pub const FRUSTUM_PLANE_RIGHT: usize = 1;
pub const FRUSTUM_PLANE_BOTTOM: usize = 2;
pub const FRUSTUM_PLANE_TOP: usize = 3;
pub const FRUSTUM_PLANE_NEAR: usize = 4;
pub const FRUSTUM_PLANE_FAR: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Plane {
    pub normal: Vec3,
    pub d: f32,
}

impl Plane {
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

    #[inline]
    #[must_use]
    pub fn signed_distance(&self, point: Vec3) -> f32 {
        self.normal.dot(point) + self.d
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingSphere {
    pub center: Vec3,
    pub radius: f32,
}

impl BoundingSphere {
    #[inline]
    #[must_use]
    pub const fn new(center: Vec3, radius: f32) -> Self {
        Self { center, radius }
    }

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

    #[inline]
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.center.is_finite() && self.radius.is_finite() && self.radius >= 0.0
    }

    #[inline]
    #[must_use]
    pub fn is_degenerate(&self) -> bool {
        self.is_valid() && self.radius == 0.0
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrustumIntersection {
    Outside,
    Intersecting,
    Inside,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Frustum {
    planes: [Plane; 6],
}

impl Frustum {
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

    #[must_use]
    pub fn from_cols_array_2d(view_proj: &[[f32; 4]; 4]) -> Self {
        Self::from_view_proj(Mat4::from_cols_array_2d(view_proj))
    }

    #[must_use]
    pub fn from_cols_array_2d_reverse_z(view_proj: &[[f32; 4]; 4]) -> Self {
        Self::from_view_proj_reverse_z(Mat4::from_cols_array_2d(view_proj))
    }

    #[inline]
    #[must_use]
    pub const fn planes(&self) -> &[Plane; 6] {
        &self.planes
    }

    #[inline]
    #[must_use]
    pub const fn near_plane(&self) -> Plane {
        self.planes[FRUSTUM_PLANE_NEAR]
    }

    #[inline]
    #[must_use]
    pub const fn far_plane(&self) -> Plane {
        self.planes[FRUSTUM_PLANE_FAR]
    }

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewFrustumPlanes {
    planes: [Vec4; 6],
    valid: bool,
}

pub type FrustumPlanes = ViewFrustumPlanes;

impl Default for ViewFrustumPlanes {
    fn default() -> Self {
        Self::invalid()
    }
}

impl ViewFrustumPlanes {
    pub const PLANE_LEFT: usize = FRUSTUM_PLANE_LEFT;
    pub const PLANE_RIGHT: usize = FRUSTUM_PLANE_RIGHT;
    pub const PLANE_BOTTOM: usize = FRUSTUM_PLANE_BOTTOM;
    pub const PLANE_TOP: usize = FRUSTUM_PLANE_TOP;
    pub const PLANE_NEAR: usize = FRUSTUM_PLANE_NEAR;
    pub const PLANE_FAR: usize = FRUSTUM_PLANE_FAR;

    #[inline]
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            planes: [Vec4::ZERO; 6],
            valid: false,
        }
    }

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

    #[inline]
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    #[inline]
    #[must_use]
    pub const fn planes(&self) -> &[Vec4; 6] {
        &self.planes
    }

    #[must_use]
    pub fn to_frustum(&self) -> Option<Frustum> {
        if !self.valid {
            return None;
        }
        Some(Frustum {
            planes: self.planes.map(Plane::from_vec4),
        })
    }

    #[inline]
    #[must_use]
    pub fn contains_point(&self, point: Vec3) -> bool {
        self.intersects_sphere(point, 0.0)
    }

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

        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, 0.0)));
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, 3.9)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, 4.1)));
        assert!(frustum.contains_point(Vec3::new(0.0, 0.0, -14.9)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 0.0, -15.1)));
        assert!(frustum.contains_point(Vec3::new(4.9, 0.0, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(5.1, 0.0, 0.0)));
        assert!(frustum.contains_point(Vec3::new(-4.9, 0.0, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(-5.1, 0.0, 0.0)));
        assert!(frustum.contains_point(Vec3::new(0.0, 4.9, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(0.0, 5.1, 0.0)));
        assert!(frustum.contains_point(Vec3::new(0.0, -4.9, 0.0)));
        assert!(!frustum.contains_point(Vec3::new(0.0, -5.1, 0.0)));

        assert!(frustum.near_plane().normal.z < -0.99);
        assert!(frustum.far_plane().normal.z > 0.99);
    }

    #[test]
    fn orthographic_shadow_frustum_classifies_inside_intersecting_and_outside_aabbs() {
        let view = look_at_mat4(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
        let proj = test_orthographic_zo(4.0, 1.0, 2.0, 18.0);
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
        let frustum = Frustum::from_view_proj(proj * view);

        let aabb_tangent_out = Aabb::new([4.0, -1.0, -1.0], [6.0, 1.0, 1.0]);
        assert_eq!(
            frustum.classify_aabb(aabb_tangent_out),
            FrustumIntersection::Intersecting
        );
        assert!(frustum.intersects_aabb(aabb_tangent_out));

        let aabb_tangent_in = Aabb::new([2.0, -1.0, -1.0], [4.0, 1.0, 1.0]);
        assert_eq!(
            frustum.classify_aabb(aabb_tangent_in),
            FrustumIntersection::Inside
        );
        assert!(frustum.intersects_aabb(aabb_tangent_in));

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
