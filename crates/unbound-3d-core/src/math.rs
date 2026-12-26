//! `glam` 数学类型零拷贝桥接与核心几何/相机/顶点构造接口。
//!
//! 统一重导出工作区锁定的 `glam`（开启 `bytemuck` + `serde` 特性），
//! 并为既有 `[f32; 3]` / `[f32; 4]` / `[[f32; 4]; 4]` 纯数组接口提供零拷贝互转与便捷构造方法，
//! 保持 `unbound-3d-ui` 与 `apps/sandbox` 100% 向后兼容。

pub use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};

use crate::camera::OrbitCamera;
use crate::config::{CameraProjection, CameraState, LightingConfig};
use crate::mesh::Aabb;
use crate::vertex::PbrVertex;

/// 将 `[f32; 3]` 零开销转换为 [`Vec3`]。
#[inline]
#[must_use]
pub const fn vec3_from_array(v: [f32; 3]) -> Vec3 {
    Vec3::from_array(v)
}

/// 将 [`Vec3`] 零开销转换为 `[f32; 3]`。
#[inline]
#[must_use]
pub const fn vec3_to_array(v: Vec3) -> [f32; 3] {
    v.to_array()
}

/// 将 `[f32; 4]` 零开销转换为 [`Vec4`]。
#[inline]
#[must_use]
pub const fn vec4_from_array(v: [f32; 4]) -> Vec4 {
    Vec4::from_array(v)
}

/// 将 [`Vec4`] 零开销转换为 `[f32; 4]`。
#[inline]
#[must_use]
pub const fn vec4_to_array(v: Vec4) -> [f32; 4] {
    v.to_array()
}

/// 将列主序 `[[f32; 4]; 4]` 零开销转换为 [`Mat4`]。
#[inline]
#[must_use]
pub const fn mat4_from_cols_array_2d(m: [[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols_array_2d(&m)
}

/// 将 [`Mat4`] 零开销转换为列主序 `[[f32; 4]; 4]`。
#[inline]
#[must_use]
pub const fn mat4_to_cols_array_2d(m: Mat4) -> [[f32; 4]; 4] {
    m.to_cols_array_2d()
}

#[inline]
fn sanitize_vec3_components(v: Vec3, fallback: Vec3) -> Vec3 {
    Vec3::new(
        if v.x.is_finite() { v.x } else { fallback.x },
        if v.y.is_finite() { v.y } else { fallback.y },
        if v.z.is_finite() { v.z } else { fallback.z },
    )
}

#[inline]
fn sanitize_quat(rotation: Quat) -> Quat {
    if !rotation.is_finite() {
        return Quat::IDENTITY;
    }
    let len_sq = rotation.length_squared();
    if len_sq.is_finite() && len_sq > 1e-12 {
        let out = rotation.normalize();
        if out.is_finite() {
            return out;
        }
    }
    let arr = rotation.to_array();
    let max_c = arr[0]
        .abs()
        .max(arr[1].abs())
        .max(arr[2].abs())
        .max(arr[3].abs());
    if !max_c.is_finite() || max_c <= 1e-12 {
        return Quat::IDENTITY;
    }
    let scaled = Quat::from_array([
        arr[0] / max_c,
        arr[1] / max_c,
        arr[2] / max_c,
        arr[3] / max_c,
    ]);
    let out = scaled.normalize();
    if out.is_finite() { out } else { Quat::IDENTITY }
}

/// 通过平移、旋转四元数与缩放组合模型变换矩阵（自动消毒非有限平移/缩放与退化/非有限四元数）。
#[inline]
#[must_use]
pub fn compose_trs(translation: Vec3, rotation: Quat, scale: Vec3) -> Mat4 {
    let safe_translation = sanitize_vec3_components(translation, Vec3::ZERO);
    let safe_scale = sanitize_vec3_components(scale, Vec3::ONE);
    let safe_rot = sanitize_quat(rotation);
    let mat = Mat4::from_scale_rotation_translation(safe_scale, safe_rot, safe_translation);
    if mat.is_finite() { mat } else { Mat4::IDENTITY }
}

/// 将局部空间 [`Aabb`] 按给定的 [`Mat4`] 变换为世界空间紧密包围盒（Arvo 轴投影算法）。
///
/// 当输入包围盒无效、变换矩阵包含 `NaN`/`±Inf` 或变换结果溢出为非有限值时，安全返回原包围盒。
#[must_use]
pub fn transform_aabb(aabb: Aabb, model: Mat4) -> Aabb {
    if !aabb.is_valid() || !model.is_finite() {
        return aabb;
    }
    let center = aabb.center_vec3();
    let half_extents = aabb.extents_vec3() * 0.5;
    let world_center = model.transform_point3(center);
    let abs_x = model.x_axis.truncate().abs();
    let abs_y = model.y_axis.truncate().abs();
    let abs_z = model.z_axis.truncate().abs();
    let world_half = abs_x * half_extents.x + abs_y * half_extents.y + abs_z * half_extents.z;
    let world_min = world_center - world_half;
    let world_max = world_center + world_half;
    if !world_min.is_finite() || !world_max.is_finite() {
        return aabb;
    }
    Aabb::from_vec3(world_min, world_max)
}

impl Aabb {
    /// 使用 [`Vec3`] 最小/最大角点构造包围盒。
    #[inline]
    #[must_use]
    pub const fn from_vec3(min: Vec3, max: Vec3) -> Self {
        Self::new(min.to_array(), max.to_array())
    }

    /// 返回最小角点的 [`Vec3`] 视图。
    #[inline]
    #[must_use]
    pub const fn min_vec3(&self) -> Vec3 {
        Vec3::from_array(self.min)
    }

    /// 返回最大角点的 [`Vec3`] 视图。
    #[inline]
    #[must_use]
    pub const fn max_vec3(&self) -> Vec3 {
        Vec3::from_array(self.max)
    }

    /// 返回包围盒中心点的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub fn center_vec3(&self) -> Vec3 {
        Vec3::from_array(self.center())
    }

    /// 返回包围盒各轴全长的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub fn extents_vec3(&self) -> Vec3 {
        Vec3::from_array(self.extents())
    }

    /// 使用 [`Mat4`] 变换包围盒并返回世界空间轴对齐包围盒。
    #[inline]
    #[must_use]
    pub fn transformed(&self, model: Mat4) -> Self {
        transform_aabb(*self, model)
    }
}

impl CameraState {
    /// 使用 [`Vec3`] 位置、目标点与上轴方向构造相机状态快照。
    #[inline]
    #[must_use]
    pub const fn from_glam(
        position: Vec3,
        target: Vec3,
        up: Vec3,
        near: f32,
        far: f32,
        projection: CameraProjection,
    ) -> Self {
        Self {
            position: position.to_array(),
            target: target.to_array(),
            up: up.to_array(),
            near,
            far,
            projection,
        }
    }

    /// 返回相机世界空间位置的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub const fn position_vec3(&self) -> Vec3 {
        Vec3::from_array(self.position)
    }

    /// 返回相机注视目标点的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub const fn target_vec3(&self) -> Vec3 {
        Vec3::from_array(self.target)
    }

    /// 返回世界上轴方向的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub const fn up_vec3(&self) -> Vec3 {
        Vec3::from_array(self.up)
    }

    /// 返回从相机位置指向目标点的单位前向 [`Vec3`]。
    #[inline]
    #[must_use]
    pub fn forward_vec3(&self) -> Vec3 {
        Vec3::from_array(self.forward())
    }
}

impl OrbitCamera {
    /// 返回轨道观察目标点的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub const fn target_vec3(&self) -> Vec3 {
        Vec3::from_array(self.target)
    }

    /// 返回当前相机世界空间眼点位置的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub fn eye_position_vec3(&self) -> Vec3 {
        Vec3::from_array(self.eye_position())
    }

    /// 返回当前轨道相机的右手坐标系视图矩阵（[`Mat4`]）。
    #[inline]
    #[must_use]
    pub fn view_mat4(&self) -> Mat4 {
        Mat4::from_cols_array_2d(&self.view_matrix())
    }
}

impl LightingConfig {
    /// 返回主方向光指向光源的世界空间方向 [`Vec3`]。
    #[inline]
    #[must_use]
    pub const fn key_light_direction_vec3(&self) -> Vec3 {
        Vec3::from_array(self.key_light_direction)
    }

    /// 使用 [`Vec3`] 设置主方向光方向。
    #[inline]
    #[must_use]
    pub const fn with_key_light_direction_vec3(mut self, dir: Vec3) -> Self {
        self.key_light_direction = dir.to_array();
        self
    }
}

impl PbrVertex {
    /// 使用 [`Vec3`] 位置与法线构造默认 PBR 顶点。
    #[inline]
    #[must_use]
    pub const fn from_glam(position: Vec3, normal: Vec3) -> Self {
        Self::new(position.to_array(), normal.to_array())
    }

    /// 返回顶点位置的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub const fn position_vec3(&self) -> Vec3 {
        Vec3::from_array(self.position)
    }

    /// 返回顶点法线的 [`Vec3`]。
    #[inline]
    #[must_use]
    pub const fn normal_vec3(&self) -> Vec3 {
        Vec3::from_array(self.normal)
    }

    /// 返回顶点切线与手性的 [`Vec4`]。
    #[inline]
    #[must_use]
    pub const fn tangent_vec4(&self) -> Vec4 {
        Vec4::from_array(self.tangent)
    }
}

/// 将 `f32` 规范化为确定性比特表示：`-0.0` 归约为 `+0.0`，所有 `NaN` 归约为固定静默 NaN（`0x7fc0_0000`）。
#[inline]
#[must_use]
pub fn canonical_f32_bits(value: f32) -> u32 {
    if value.is_nan() {
        0x7fc0_0000
    } else if value == 0.0 {
        0.0_f32.to_bits()
    } else {
        value.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use core::f32::consts::FRAC_PI_2;

    use crate::{
        Aabb, CameraProjection, CameraState, LightingConfig, Mat4, OrbitCamera, PbrVertex, Quat,
        Vec3, Vec4, compose_trs, mat4_from_cols_array_2d, mat4_to_cols_array_2d, vec3_from_array,
        vec3_to_array, vec4_from_array, vec4_to_array,
    };

    #[test]
    fn glam_array_conversions_are_bit_identical_and_bytemuck_compatible() {
        let v3 = Vec3::new(1.5, -2.25, 3.75);
        assert_eq!(vec3_to_array(v3), [1.5, -2.25, 3.75]);
        assert_eq!(vec3_from_array([1.5, -2.25, 3.75]), v3);
        assert_eq!(bytemuck::bytes_of(&v3), bytemuck::bytes_of(&v3.to_array()));

        let v4 = Vec4::new(0.25, 0.5, 0.75, 1.0);
        assert_eq!(vec4_to_array(v4), [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(vec4_from_array([0.25, 0.5, 0.75, 1.0]), v4);

        let rot = Quat::from_rotation_y(FRAC_PI_2);
        let trs = compose_trs(Vec3::new(3.0, 4.0, 5.0), rot, Vec3::new(2.0, 2.0, 2.0));
        let raw = mat4_to_cols_array_2d(trs);
        assert_eq!(mat4_from_cols_array_2d(raw), trs);
        assert_eq!(bytemuck::bytes_of(&trs), bytemuck::bytes_of(&raw));
    }

    #[test]
    fn compose_trs_recovers_from_degenerate_quaternion() {
        let m = compose_trs(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
            Vec3::ONE,
        );
        assert_eq!(m, Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)));
    }

    #[test]
    fn core_types_expose_glam_constructors_and_aabb_transform() {
        let aabb = Aabb::from_vec3(Vec3::new(-1.0, -2.0, -0.5), Vec3::new(1.0, 2.0, 0.5));
        assert_eq!(aabb.min_vec3(), Vec3::new(-1.0, -2.0, -0.5));
        assert_eq!(aabb.max_vec3(), Vec3::new(1.0, 2.0, 0.5));
        assert_eq!(aabb.center_vec3(), Vec3::ZERO);
        assert_eq!(aabb.extents_vec3(), Vec3::new(2.0, 4.0, 1.0));

        // 绕 Y 轴旋转 90 度并平移 (10, 0, -5) 后，X 与 Z 半长互换。
        let model = compose_trs(
            Vec3::new(10.0, 0.0, -5.0),
            Quat::from_rotation_y(FRAC_PI_2),
            Vec3::ONE,
        );
        let world = aabb.transformed(model);
        assert!((world.min_vec3() - Vec3::new(9.5, -2.0, -6.0)).length() < 1e-5);
        assert!((world.max_vec3() - Vec3::new(10.5, 2.0, -4.0)).length() < 1e-5);

        let cam = CameraState::from_glam(
            Vec3::new(0.0, 2.0, 5.0),
            Vec3::ZERO,
            Vec3::Y,
            0.1,
            500.0,
            CameraProjection::default(),
        );
        assert_eq!(cam.position_vec3(), Vec3::new(0.0, 2.0, 5.0));
        assert_eq!(cam.target_vec3(), Vec3::ZERO);
        assert_eq!(cam.up_vec3(), Vec3::Y);
        assert!((cam.forward_vec3().length() - 1.0).abs() < 1e-5);

        let orbit = OrbitCamera::default();
        assert_eq!(orbit.eye_position_vec3().to_array(), orbit.eye_position());
        assert_eq!(orbit.view_mat4().to_cols_array_2d(), orbit.view_matrix());

        let light =
            LightingConfig::default().with_key_light_direction_vec3(Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(light.key_light_direction_vec3(), Vec3::Y);

        let vert = PbrVertex::from_glam(Vec3::new(1.0, 2.0, 3.0), Vec3::Y);
        assert_eq!(vert.position_vec3(), Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(vert.normal_vec3(), Vec3::Y);
        assert_eq!(vert.tangent_vec4(), Vec4::new(1.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn compose_trs_and_transform_aabb_sanitize_non_finite_and_extreme_inputs() {
        let dirty_trs = compose_trs(
            Vec3::new(f32::NAN, f32::INFINITY, -2.0),
            Quat::from_xyzw(f32::NAN, f32::NEG_INFINITY, 0.0, 0.0),
            Vec3::new(f32::INFINITY, 2.0, f32::NAN),
        );
        assert!(dirty_trs.is_finite());
        assert_eq!(dirty_trs.w_axis, Vec4::new(0.0, 0.0, -2.0, 1.0));

        // 极大有限四元数分量平方会溢出为 Inf，缩放归一化后仍应恢复单位旋转。
        let huge_quat = compose_trs(
            Vec3::ZERO,
            Quat::from_xyzw(0.0, 1.0e20, 0.0, 1.0e20),
            Vec3::ONE,
        );
        assert!(huge_quat.is_finite());
        let expected_rot = Mat4::from_quat(Quat::from_xyzw(0.0, 1.0, 0.0, 1.0).normalize());
        assert!(
            (huge_quat.x_axis - expected_rot.x_axis).length() < 1e-5,
            "huge finite quaternion must normalize accurately"
        );

        let aabb = Aabb::from_vec3(Vec3::new(-1.0, -1.0, -1.0), Vec3::new(1.0, 1.0, 1.0));
        let nan_mat = Mat4::from_cols_array(&[f32::NAN; 16]);
        assert_eq!(aabb.transformed(nan_mat), aabb);

        let inf_mat = Mat4::from_scale(Vec3::splat(f32::INFINITY));
        assert_eq!(aabb.transformed(inf_mat), aabb);

        let overflow_mat = Mat4::from_scale(Vec3::splat(f32::MAX));
        let safe_aabb = aabb.transformed(overflow_mat);
        assert!(safe_aabb.min.iter().all(|v| v.is_finite()));
        assert!(safe_aabb.max.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn trs_and_aabb_transform_are_bit_deterministic_across_double_runs() {
        let run = || {
            let m1 = compose_trs(
                Vec3::new(3.5, -1.25, 7.75),
                Quat::from_xyzw(0.1, 0.2, 0.3, 0.9),
                Vec3::new(1.5, 0.5, 2.0),
            );
            let m2 = compose_trs(
                Vec3::new(f32::NAN, 1.0, f32::INFINITY),
                Quat::from_xyzw(0.0, 1.0e20, 0.0, 1.0e20),
                Vec3::new(2.0, f32::NAN, 3.0),
            );
            let aabb = Aabb::from_vec3(Vec3::new(-2.0, -1.0, -0.5), Vec3::new(3.0, 4.0, 1.5));
            let b1 = aabb.transformed(m1);
            let b2 = aabb.transformed(m2);
            (m1, m2, b1, b2)
        };

        let (m1_a, m2_a, b1_a, b2_a) = run();
        let (m1_b, m2_b, b1_b, b2_b) = run();
        assert_eq!(bytemuck::bytes_of(&m1_a), bytemuck::bytes_of(&m1_b));
        assert_eq!(bytemuck::bytes_of(&m2_a), bytemuck::bytes_of(&m2_b));
        assert_eq!(b1_a.min.map(f32::to_bits), b1_b.min.map(f32::to_bits));
        assert_eq!(b1_a.max.map(f32::to_bits), b1_b.max.map(f32::to_bits));
        assert_eq!(b2_a.min.map(f32::to_bits), b2_b.min.map(f32::to_bits));
        assert_eq!(b2_a.max.map(f32::to_bits), b2_b.max.map(f32::to_bits));
    }
}
