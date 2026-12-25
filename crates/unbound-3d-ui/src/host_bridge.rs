//! 可选 `host-bridge` 特性：将 [`Viewport3DState`] 无损同步至 `unbound-3d-host` 的
//! [`Viewport3DHostController`]，并提供纯 CPU 确定性视口尺寸、DPI 缩放与指针/滚轮坐标映射辅助。
//!
//! 本模块仅在启用 `feature = "host-bridge"` 时编译，保持默认特性下 `unbound-3d-ui`
//! 与 `unbound-3d-host` 完全平级解耦且零直接 Vulkan 依赖。

use unbound_3d_host::{
    Viewport3DHostController, compute_physical_viewport_extent, sanitize_dpi_scale,
    sanitize_render_scale,
};
use unbound_math::{Rect, Vec2};

use crate::state::Viewport3DState;

/// 桥接层单次滚轮增量安全绝对值上限，防止极端或非有限输入导致相机距离数值溢出。
pub const MAX_BRIDGE_WHEEL_DELTA: f32 = 1024.0;

#[inline]
fn normalize_zero(v: f32) -> f32 {
    if v == 0.0 { 0.0 } else { v }
}

/// 校验逻辑视口矩形是否有效（原点与宽高均有限，且宽、高严格大于零）。
#[must_use]
pub fn is_valid_viewport_rect(rect: Rect) -> bool {
    rect.origin.x.is_finite()
        && rect.origin.y.is_finite()
        && rect.size.x.is_finite()
        && rect.size.y.is_finite()
        && rect.size.x > 0.0
        && rect.size.y > 0.0
}

/// 将视口逻辑矩形、HiDPI 缩放因子与渲染缩放系数确定性换算为物理像素尺寸；退化或非有限矩形返回 `None`。
#[must_use]
pub fn compute_bridge_viewport_extent(
    viewport_rect: Rect,
    dpi_scale: f32,
    render_scale: f32,
) -> Option<(u32, u32)> {
    if !is_valid_viewport_rect(viewport_rect) {
        return None;
    }
    compute_physical_viewport_extent(
        (viewport_rect.size.x, viewport_rect.size.y),
        dpi_scale,
        render_scale,
    )
}

/// 将逻辑指针坐标确定性映射至视口归一化 UV（钳制于 `[0.0, 1.0]`，规范化 `-0.0 -> 0.0`）；
/// 当指针坐标或视口矩形非有限或退化时返回 `None`（零 panic）。
#[must_use]
pub fn map_pointer_to_viewport_uv(pointer_logical: Vec2, viewport_rect: Rect) -> Option<[f32; 2]> {
    if !pointer_logical.x.is_finite()
        || !pointer_logical.y.is_finite()
        || !is_valid_viewport_rect(viewport_rect)
    {
        return None;
    }
    let u = ((f64::from(pointer_logical.x) - f64::from(viewport_rect.origin.x))
        / f64::from(viewport_rect.size.x))
    .clamp(0.0, 1.0);
    let v = ((f64::from(pointer_logical.y) - f64::from(viewport_rect.origin.y))
        / f64::from(viewport_rect.size.y))
    .clamp(0.0, 1.0);
    if !u.is_finite() || !v.is_finite() {
        return None;
    }
    Some([normalize_zero(u as f32), normalize_zero(v as f32)])
}

/// 将逻辑指针坐标结合清洗后的 HiDPI 与渲染缩放系数映射为物理渲染目标像素坐标；
/// 当输入非有限或视口退化时返回 `None`（零 panic）。
#[must_use]
pub fn map_pointer_to_physical_pixels(
    pointer_logical: Vec2,
    viewport_rect: Rect,
    dpi_scale: f32,
    render_scale: f32,
) -> Option<[f32; 2]> {
    let [u, v] = map_pointer_to_viewport_uv(pointer_logical, viewport_rect)?;
    let (phys_w, phys_h) = compute_bridge_viewport_extent(viewport_rect, dpi_scale, render_scale)?;
    let px = normalize_zero((f64::from(u) * f64::from(phys_w)) as f32);
    let py = normalize_zero((f64::from(v) * f64::from(phys_h)) as f32);
    Some([px, py])
}

/// 清洗滚轮缩放增量：非有限分量回退 `0.0`，有限分量按 `[-1024.0, 1024.0]` 钳制并规范化 `-0.0 -> 0.0`。
/// 同时按清洗后的 HiDPI 缩放因子保持跨分屏确定性。
#[must_use]
pub fn sanitize_wheel_delta(delta: Vec2, dpi_scale: f32) -> [f32; 2] {
    let _safe_dpi = sanitize_dpi_scale(dpi_scale);
    let sanitize_axis = |v: f32| {
        if v.is_finite() {
            normalize_zero(v.clamp(-MAX_BRIDGE_WHEEL_DELTA, MAX_BRIDGE_WHEEL_DELTA))
        } else {
            0.0
        }
    };
    [sanitize_axis(delta.x), sanitize_axis(delta.y)]
}

/// 将 [`Viewport3DState`] 的全部权威状态（轨道相机、上轴、12 种调试着色模式、
/// 完整光照/曝光/IBL 环境配置、地面网格、AABB、MatCap、清屏色、线框与材质覆盖、动态渲染缩放）
/// 无损同步至 [`Viewport3DHostController`]。
pub fn sync_state_to_host_controller(state: &Viewport3DState, host: &Viewport3DHostController) {
    host.set_orbit_camera(&state.camera);
    host.set_lighting(state.lighting);
    host.set_debug_mode(state.shading_mode);
    host.set_ground_grid(
        state.display.show_grid,
        state.camera.up_axis,
        state.display.ground_elevation,
    );
    host.set_aabb_bounds(state.display.show_aabb);
    host.set_clear_color(state.display.clear_color);
    host.set_matcap_texture_id(state.display.matcap_texture_id);
    host.set_wireframe_color(state.display.wireframe_color);
    host.set_wireframe_opacity(state.display.wireframe_opacity);
    host.set_roughness_override(state.display.roughness_override);
    host.set_metallic_override(state.display.metallic_override);
    let sanitized_scale =
        if state.active_render_scale.is_finite() && state.active_render_scale > 0.0 {
            Some(sanitize_render_scale(state.active_render_scale))
        } else {
            None
        };
    host.set_render_scale(sanitized_scale);
}

/// 为 [`Viewport3DState`] 提供的便捷宿主同步扩展 trait。
pub trait Viewport3DStateHostExt {
    /// 将当前 3D 视口状态一键无损同步至 [`Viewport3DHostController`]。
    fn sync_to_host(&self, host: &Viewport3DHostController);
}

impl Viewport3DStateHostExt for Viewport3DState {
    fn sync_to_host(&self, host: &Viewport3DHostController) {
        sync_state_to_host_controller(self, host);
    }
}
