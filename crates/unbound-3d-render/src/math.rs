//! 轻量级列主序 4x4 矩阵与右手坐标系相机投影数学工具（兼容原始数组与 `glam` 接口）。
//!
//! 主渲染通道采用 Vulkan Reverse-Z（`D32_SFLOAT`：近平面映射至 `1.0`，远平面映射至 `0.0`），
//! 定向光阴影贴图维持标准正交 `[0, 1]`（近平面 `0.0`，远平面 `1.0`）。

use glam::{Mat4 as GlamMat4, Vec3 as GlamVec3};
use unbound_3d_core::{CameraProjection, CameraState};

/// 4x4 列主序原始浮点数组矩阵（与 GLSL `mat4` 内存布局一致，避免与 `unbound_3d_core::Mat4` 即 `glam::Mat4` 同名冲突）。
pub type Mat4Array = [[f32; 4]; 4];

/// 旧版 4x4 列主序数组矩阵别名；请迁移至 [`Mat4Array`] 或 `unbound_3d_core::Mat4`（`glam::Mat4`）。
#[deprecated(
    note = "use `Mat4Array` for raw `[[f32; 4]; 4]` arrays or `unbound_3d_core::Mat4` (`glam::Mat4`) instead"
)]
pub type Mat4 = Mat4Array;

/// 投影与裁剪面尺度安全下限，覆盖微米级到公里级全尺度资产。
pub const MIN_CLIP_SCALE: f32 = 1e-6;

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
fn sanitize_aspect(aspect: f32) -> f32 {
    if aspect.is_finite() {
        aspect.max(MIN_CLIP_SCALE)
    } else {
        1.0
    }
}

#[inline]
fn sanitize_fov_y(fov_y_rad: f32) -> f32 {
    if fov_y_rad.is_finite() {
        fov_y_rad.clamp(0.05, core::f32::consts::PI - 0.05)
    } else {
        core::f32::consts::FRAC_PI_4
    }
}

#[inline]
fn sanitize_half_height(half_height: f32) -> f32 {
    if half_height.is_finite() {
        half_height.max(MIN_CLIP_SCALE)
    } else {
        1.0
    }
}

/// 三维向量点积。
#[must_use]
pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 三维向量叉积。
#[must_use]
pub fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// 三维向量减法。
#[must_use]
pub fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 三维向量安全归一化（零长度时回落 `fallback`）。
#[must_use]
pub fn normalize3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = dot3(v, v);
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return fallback;
    }
    let inv = len_sq.sqrt().recip();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// 列主序 4x4 矩阵乘法（`a * b`）。
#[must_use]
pub fn mul_mat4(a: Mat4Array, b: Mat4Array) -> Mat4Array {
    let mut out = [[0.0_f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

/// 消毒近/远裁剪面范围，确保满足 `safe_near >= 1e-6` 且 `safe_far > safe_near`。
#[must_use]
pub fn sanitize_clip_range(near: f32, far: f32) -> (f32, f32) {
    let safe_near = if near.is_finite() {
        near.max(MIN_CLIP_SCALE)
    } else {
        MIN_CLIP_SCALE
    };
    let min_far = safe_near * 1.001 + MIN_CLIP_SCALE;
    let safe_far = if far.is_finite() {
        far.max(min_far)
    } else {
        min_far
    };
    (safe_near, safe_far)
}

/// 构建右手坐标系 LookAt 视图矩阵（自动消毒非有限输入，避免 `NaN`/`Inf` 污染矩阵）。
#[must_use]
pub fn look_at_rh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4Array {
    let safe_eye = sanitize_vec3(eye, [0.0, 0.0, 3.0]);
    let safe_target = sanitize_vec3(target, [0.0, 0.0, 0.0]);
    let f = normalize3(sub3(safe_target, safe_eye), [0.0, 0.0, -1.0]);
    let up_n = normalize3(up, [0.0, 1.0, 0.0]);
    let s = normalize3(cross3(f, up_n), [1.0, 0.0, 0.0]);
    let u = cross3(s, f);

    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [
            -dot3(s, safe_eye),
            -dot3(u, safe_eye),
            dot3(f, safe_eye),
            1.0,
        ],
    ]
}

/// 构建右手坐标系、标准深度范围 `[0, 1]`（`near -> 0.0, far -> 1.0`）的透视投影矩阵。
///
/// 配合 Vulkan 负视口高度（`height = -h`）使用，使世界 `+Y` 映射至图像顶部且保持逆时针正面绕序。
#[must_use]
pub fn perspective_rh_zo(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4Array {
    let safe_aspect = sanitize_aspect(aspect);
    let (safe_near, safe_far) = sanitize_clip_range(near, far);
    let f = (sanitize_fov_y(fov_y_rad) * 0.5).tan().recip();
    let k = safe_far / (safe_near - safe_far);

    [
        [f / safe_aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, k, -1.0],
        [0.0, 0.0, k * safe_near, 0.0],
    ]
}

/// 构建右手坐标系、Reverse-Z 深度范围 `[1, 0]`（`near -> 1.0, far -> 0.0`）的透视投影矩阵。
///
/// 主渲染通道使用此矩阵配合 `D32_SFLOAT`、`GREATER_OR_EQUAL` 与清屏深度 `0.0`，
/// 消除微尺度近裁剪面与高纵深比下的远处深度精度坍塌。
#[must_use]
pub fn perspective_rh_zo_reverse_z(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4Array {
    let safe_aspect = sanitize_aspect(aspect);
    let (safe_near, safe_far) = sanitize_clip_range(near, far);
    let f = (sanitize_fov_y(fov_y_rad) * 0.5).tan().recip();
    let c22 = safe_near / (safe_far - safe_near);
    let c32 = safe_far * c22;

    [
        [f / safe_aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, c22, -1.0],
        [0.0, 0.0, c32, 0.0],
    ]
}

/// 构建右手坐标系、标准深度范围 `[0, 1]`（`near -> 0.0, far -> 1.0`）的正交投影矩阵。
///
/// 定向光阴影贴图因正交深度天然线性，维持标准 `[0, 1]` 约定使用此函数。
#[must_use]
pub fn orthographic_rh_zo(half_height: f32, aspect: f32, near: f32, far: f32) -> Mat4Array {
    let h = sanitize_half_height(half_height);
    let w = (h * sanitize_aspect(aspect)).max(MIN_CLIP_SCALE);
    let (safe_near, safe_far) = sanitize_clip_range(near, far);
    let inv_z = 1.0 / (safe_near - safe_far);

    [
        [1.0 / w, 0.0, 0.0, 0.0],
        [0.0, 1.0 / h, 0.0, 0.0],
        [0.0, 0.0, inv_z, 0.0],
        [0.0, 0.0, safe_near * inv_z, 1.0],
    ]
}

/// 构建右手坐标系、Reverse-Z 深度范围 `[1, 0]`（`near -> 1.0, far -> 0.0`）的正交投影矩阵。
#[must_use]
pub fn orthographic_rh_zo_reverse_z(
    half_height: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> Mat4Array {
    let h = sanitize_half_height(half_height);
    let w = (h * sanitize_aspect(aspect)).max(MIN_CLIP_SCALE);
    let (safe_near, safe_far) = sanitize_clip_range(near, far);
    let inv_z = 1.0 / (safe_far - safe_near);

    [
        [1.0 / w, 0.0, 0.0, 0.0],
        [0.0, 1.0 / h, 0.0, 0.0],
        [0.0, 0.0, inv_z, 0.0],
        [0.0, 0.0, safe_far * inv_z, 1.0],
    ]
}

/// 将透视 Reverse-Z NDC 深度（`d ∈ [0, 1]`）线性反演为视空间正距离（`[near, far]`）。
///
/// 与 `shaders/pbr.frag.slang` 中 `DebugShadingMode::Depth` 的反演公式严格同构。
#[must_use]
pub fn linearize_reverse_z_depth(ndc_z: f32, near: f32, far: f32) -> f32 {
    let d = if ndc_z.is_finite() {
        ndc_z.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (near_p, far_p) = sanitize_clip_range(near, far);
    let denom = (near_p + d * (far_p - near_p)).max(1e-12);
    (near_p * far_p) / denom
}

/// 单次构建主渲染通道的 `(view, proj * view)`，避免热路径重复调用 [`look_at_rh`]。
#[must_use]
pub(crate) fn camera_view_and_proj(camera: &CameraState, aspect: f32) -> (Mat4Array, Mat4Array) {
    let view = look_at_rh(camera.position, camera.target, camera.up);
    let proj = match camera.projection {
        CameraProjection::Perspective { fov_y_rad } => {
            perspective_rh_zo_reverse_z(fov_y_rad, aspect, camera.near, camera.far)
        }
        CameraProjection::Orthographic { half_height } => {
            orthographic_rh_zo_reverse_z(half_height, aspect, camera.near, camera.far)
        }
    };
    (view, mul_mat4(proj, view))
}

/// 根据相机状态与视口宽高比计算主渲染通道的 Reverse-Z `proj * view` 矩阵。
#[must_use]
pub fn camera_view_proj(camera: &CameraState, aspect: f32) -> Mat4Array {
    camera_view_and_proj(camera, aspect).1
}

/// 使用 `glam::Vec3` 构建右手坐标系 LookAt 视图矩阵（[`glam::Mat4`]，零拷贝布局等价于 [`look_at_rh`]）。
#[must_use]
pub fn look_at_rh_glam(eye: GlamVec3, target: GlamVec3, up: GlamVec3) -> GlamMat4 {
    GlamMat4::from_cols_array_2d(&look_at_rh(
        eye.to_array(),
        target.to_array(),
        up.to_array(),
    ))
}

/// 构建右手坐标系、标准深度范围 `[0, 1]` 的透视投影 [`glam::Mat4`]。
#[must_use]
pub fn perspective_rh_zo_glam(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> GlamMat4 {
    GlamMat4::from_cols_array_2d(&perspective_rh_zo(fov_y_rad, aspect, near, far))
}

/// 构建右手坐标系、Reverse-Z 深度范围 `[1, 0]` 的透视投影 [`glam::Mat4`]。
#[must_use]
pub fn perspective_rh_zo_reverse_z_glam(
    fov_y_rad: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> GlamMat4 {
    GlamMat4::from_cols_array_2d(&perspective_rh_zo_reverse_z(fov_y_rad, aspect, near, far))
}

/// 构建右手坐标系、标准深度范围 `[0, 1]` 的正交投影 [`glam::Mat4`]。
#[must_use]
pub fn orthographic_rh_zo_glam(half_height: f32, aspect: f32, near: f32, far: f32) -> GlamMat4 {
    GlamMat4::from_cols_array_2d(&orthographic_rh_zo(half_height, aspect, near, far))
}

/// 构建右手坐标系、Reverse-Z 深度范围 `[1, 0]` 的正交投影 [`glam::Mat4`]。
#[must_use]
pub fn orthographic_rh_zo_reverse_z_glam(
    half_height: f32,
    aspect: f32,
    near: f32,
    far: f32,
) -> GlamMat4 {
    GlamMat4::from_cols_array_2d(&orthographic_rh_zo_reverse_z(
        half_height,
        aspect,
        near,
        far,
    ))
}

/// 单次构建主渲染通道的 `glam` `(view, proj * view)` 矩阵对。
#[must_use]
pub fn camera_view_and_proj_glam(camera: &CameraState, aspect: f32) -> (GlamMat4, GlamMat4) {
    let (view, view_proj) = camera_view_and_proj(camera, aspect);
    (
        GlamMat4::from_cols_array_2d(&view),
        GlamMat4::from_cols_array_2d(&view_proj),
    )
}

/// 根据相机状态与视口宽高比计算主渲染通道的 Reverse-Z `proj * view` [`glam::Mat4`]。
#[must_use]
pub fn camera_view_proj_glam(camera: &CameraState, aspect: f32) -> GlamMat4 {
    camera_view_and_proj_glam(camera, aspect).1
}

#[cfg(test)]
mod tests {
    use super::{
        Mat4Array, linearize_reverse_z_depth, orthographic_rh_zo, orthographic_rh_zo_reverse_z,
        perspective_rh_zo_reverse_z,
    };

    /// 将视空间坐标 `(0, 0, z_view, 1)` 经投影矩阵变换并执行齐次除法返回 `ndc_z`。
    fn project_z_ndc(proj: Mat4Array, z_view: f32) -> f32 {
        let clip_z = proj[2][2] * z_view + proj[3][2];
        let clip_w = proj[2][3] * z_view + proj[3][3];
        clip_z / clip_w
    }

    #[test]
    fn perspective_reverse_z_maps_near_to_one_and_far_to_zero() {
        let cases = [
            (0.1_f32, 100.0_f32),
            (1e-6_f32, 1.0_f32),
            (1e-6_f32, 1e-2_f32),
            (1.0_f32, 1e6_f32),
        ];

        for (near, far) in cases {
            let proj =
                perspective_rh_zo_reverse_z(core::f32::consts::FRAC_PI_3, 16.0 / 9.0, near, far);
            let z_near = project_z_ndc(proj, -near);
            let z_far = project_z_ndc(proj, -far);
            let z_mid = project_z_ndc(proj, -(near * far).sqrt());

            assert!(
                (z_near - 1.0).abs() < 1e-6,
                "near={near} far={far} expected ndc_z=1.0 got {z_near}"
            );
            assert!(
                z_far.abs() < 1e-6,
                "near={near} far={far} expected ndc_z=0.0 got {z_far}"
            );
            assert!(
                z_mid > 0.0 && z_mid < 1.0,
                "near={near} far={far} expected mid ndc_z in (0, 1) got {z_mid}"
            );
        }
    }

    #[test]
    fn orthographic_reverse_z_maps_near_to_one_and_far_to_zero() {
        let cases = [
            (1e-6_f32, 1e-6_f32, 1.0_f32),
            (0.01_f32, 1e-5_f32, 10.0_f32),
            (100.0_f32, 0.1_f32, 1e5_f32),
        ];

        for (half_h, near, far) in cases {
            let proj = orthographic_rh_zo_reverse_z(half_h, 1.5, near, far);
            let z_near = project_z_ndc(proj, -near);
            let z_far = project_z_ndc(proj, -far);
            let z_mid = project_z_ndc(proj, -0.5 * (near + far));

            assert!(
                (z_near - 1.0).abs() < 1e-6,
                "ortho reverse-z near={near} far={far} expected 1.0 got {z_near}"
            );
            assert!(
                z_far.abs() < 1e-6,
                "ortho reverse-z near={near} far={far} expected 0.0 got {z_far}"
            );
            assert!(
                (z_mid - 0.5).abs() < 1e-5,
                "ortho reverse-z mid expected 0.5 got {z_mid}"
            );
        }
    }

    #[test]
    fn standard_orthographic_remains_zero_to_one_for_shadows() {
        let near = 5e-6_f32;
        let far = 6e-4_f32;
        let proj = orthographic_rh_zo(1.35e-4, 1.0, near, far);
        let z_near = project_z_ndc(proj, -near);
        let z_far = project_z_ndc(proj, -far);

        assert!(
            z_near.abs() < 1e-6,
            "shadow ortho near expected 0.0 got {z_near}"
        );
        assert!(
            (z_far - 1.0).abs() < 1e-6,
            "shadow ortho far expected 1.0 got {z_far}"
        );
    }

    #[test]
    fn reverse_z_depth_linearization_roundtrips_within_1e_5() {
        let ranges = [
            (0.1_f32, 100.0_f32),
            (1e-6_f32, 1.0_f32),
            (1e-4_f32, 100.0_f32),
            (1.0_f32, 1e6_f32),
        ];
        let fractions = [0.0_f32, 1e-4, 1e-2, 0.1, 0.25, 0.5, 0.75, 0.99, 1.0];

        for (near, far) in ranges {
            let proj = perspective_rh_zo_reverse_z(core::f32::consts::FRAC_PI_3, 1.0, near, far);
            let span = far - near;
            for t in fractions {
                let depth = near + t * span;
                let ndc_z = project_z_ndc(proj, -depth);
                let recovered = linearize_reverse_z_depth(ndc_z, near, far);
                let rel_err = (recovered - depth).abs() / depth.max(near);
                let norm_err = (recovered - depth).abs() / span;
                assert!(
                    rel_err < 1e-5 || norm_err < 1e-5,
                    "linearize error too large for near={near} far={far} depth={depth}: ndc_z={ndc_z} recovered={recovered} rel_err={rel_err}"
                );
            }
        }
    }

    #[test]
    fn projection_and_view_matrices_sanitize_nan_and_inf_inputs() {
        let matrices = [
            super::look_at_rh(
                [f32::NAN, f32::INFINITY, 1.0],
                [0.0, f32::NEG_INFINITY, 0.0],
                [f32::NAN, 1.0, 0.0],
            ),
            super::perspective_rh_zo(f32::NAN, f32::NAN, f32::NAN, f32::INFINITY),
            perspective_rh_zo_reverse_z(f32::INFINITY, f32::INFINITY, -1.0, f32::NAN),
            orthographic_rh_zo(f32::NAN, f32::INFINITY, f32::NAN, f32::NAN),
            orthographic_rh_zo_reverse_z(f32::INFINITY, f32::NAN, 0.0, -5.0),
        ];

        for (idx, m) in matrices.iter().enumerate() {
            assert!(
                m.iter().flatten().all(|v| v.is_finite()),
                "matrix {idx} contains non-finite element: {m:?}"
            );
        }

        let depth = linearize_reverse_z_depth(f32::NAN, f32::NAN, f32::INFINITY);
        assert!(depth.is_finite() && depth > 0.0);
    }

    #[test]
    fn glam_matrix_wrappers_match_array_implementations_byte_for_byte() {
        let eye = glam::Vec3::new(1.0, 2.0, 5.0);
        let target = glam::Vec3::new(0.0, 0.5, 0.0);
        let up = glam::Vec3::Y;
        let view_arr = super::look_at_rh(eye.to_array(), target.to_array(), up.to_array());
        let view_glam = super::look_at_rh_glam(eye, target, up);
        assert_eq!(
            bytemuck::bytes_of(&view_glam),
            bytemuck::bytes_of(&view_arr)
        );

        let proj_arr =
            perspective_rh_zo_reverse_z(core::f32::consts::FRAC_PI_4, 16.0 / 9.0, 0.05, 500.0);
        let proj_glam = super::perspective_rh_zo_reverse_z_glam(
            core::f32::consts::FRAC_PI_4,
            16.0 / 9.0,
            0.05,
            500.0,
        );
        assert_eq!(proj_glam.to_cols_array_2d(), proj_arr);

        let ortho_arr = orthographic_rh_zo(2.0, 1.5, 0.1, 100.0);
        let ortho_glam = super::orthographic_rh_zo_glam(2.0, 1.5, 0.1, 100.0);
        assert_eq!(ortho_glam.to_cols_array_2d(), ortho_arr);

        let cam = unbound_3d_core::CameraState::default();
        let vp_arr = super::camera_view_proj(&cam, 1.5);
        let vp_glam = super::camera_view_proj_glam(&cam, 1.5);
        assert_eq!(vp_glam.to_cols_array_2d(), vp_arr);
    }
}
