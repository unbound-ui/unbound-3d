//! 轻量级列主序 4x4 矩阵与右手坐标系相机投影数学工具（零额外数学 crate 依赖）。

use unbound_3d_core::{CameraProjection, CameraState};

/// 4x4 列主序浮点矩阵（与 GLSL `mat4` 内存布局一致）。
pub type Mat4 = [[f32; 4]; 4];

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
pub fn mul_mat4(a: Mat4, b: Mat4) -> Mat4 {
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

/// 构建右手坐标系 LookAt 视图矩阵。
#[must_use]
pub fn look_at_rh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = normalize3(sub3(target, eye), [0.0, 0.0, -1.0]);
    let up_n = normalize3(up, [0.0, 1.0, 0.0]);
    let s = normalize3(cross3(f, up_n), [1.0, 0.0, 0.0]);
    let u = cross3(s, f);

    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ]
}

/// 构建右手坐标系、深度范围 `[0, 1]`（Vulkan 标准）的透视投影矩阵。
///
/// 配合 Vulkan 负视口高度（`height = -h`）使用，使世界 `+Y` 映射至图像顶部且保持逆时针正面绕序。
#[must_use]
pub fn perspective_rh_zo(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let safe_aspect = aspect.max(1e-4);
    let safe_near = near.max(1e-4);
    let safe_far = far.max(safe_near + 1e-3);
    let f = (fov_y_rad.clamp(0.05, core::f32::consts::PI - 0.05) * 0.5)
        .tan()
        .recip();
    let k = safe_far / (safe_near - safe_far);

    [
        [f / safe_aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, k, -1.0],
        [0.0, 0.0, k * safe_near, 0.0],
    ]
}

/// 构建右手坐标系、深度范围 `[0, 1]`（Vulkan 标准）的正交投影矩阵。
#[must_use]
pub fn orthographic_rh_zo(half_height: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let h = half_height.max(1e-4);
    let w = h * aspect.max(1e-4);
    let safe_near = near.max(1e-4);
    let safe_far = far.max(safe_near + 1e-3);
    let inv_z = 1.0 / (safe_near - safe_far);

    [
        [1.0 / w, 0.0, 0.0, 0.0],
        [0.0, 1.0 / h, 0.0, 0.0],
        [0.0, 0.0, inv_z, 0.0],
        [0.0, 0.0, safe_near * inv_z, 1.0],
    ]
}

/// 根据相机状态与视口宽高比计算 `proj * view` 矩阵。
#[must_use]
pub fn camera_view_proj(camera: &CameraState, aspect: f32) -> Mat4 {
    let view = look_at_rh(camera.position, camera.target, camera.up);
    let proj = match camera.projection {
        CameraProjection::Perspective { fov_y_rad } => {
            perspective_rh_zo(fov_y_rad, aspect, camera.near, camera.far)
        }
        CameraProjection::Orthographic { half_height } => {
            orthographic_rh_zo(half_height, aspect, camera.near, camera.far)
        }
    };
    mul_mat4(proj, view)
}
