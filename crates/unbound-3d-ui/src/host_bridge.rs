//! 可选 `host-bridge` 特性：将 [`Viewport3DState`] 无损同步至 `unbound-3d-host` 的
//! [`Viewport3DHostController`]。
//!
//! 本模块仅在启用 `feature = "host-bridge"` 时编译，保持默认特性下 `unbound-3d-ui`
//! 与 `unbound-3d-host` 完全平级解耦且零直接 Vulkan 依赖。

use unbound_3d_host::Viewport3DHostController;

use crate::state::Viewport3DState;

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
    host.set_render_scale(Some(state.active_render_scale));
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
