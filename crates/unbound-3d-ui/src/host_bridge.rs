//! 可选 `host-bridge` 特性：将 [`Viewport3DState`] 无损同步至 `unbound-3d-host` 的
//! [`Viewport3DHostController`]。
//!
//! 本模块仅在启用 `feature = "host-bridge"` 时编译，保持默认特性下 `unbound-3d-ui`
//! 与 `unbound-3d-host` 完全平级解耦且零直接 Vulkan 依赖。

use unbound_3d_host::Viewport3DHostController;

use crate::state::{Viewport3DState, Viewport3DSyncDiff, Viewport3DSyncState};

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

/// 增量宿主同步器：仅针对自上次同步以来实际变化的字段调用 [`Viewport3DHostController`] setter，
/// 消除高频交互帧中无关字段的重复加锁开销。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Viewport3DHostSyncTracker {
    sync_state: Viewport3DSyncState,
}

impl Viewport3DHostSyncTracker {
    /// 创建初始增量宿主同步器（首次 [`Self::sync_dirty`] 全量下发全部字段）。
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sync_state: Viewport3DSyncState::new(),
        }
    }

    /// 重置增量基线，强制下次 [`Self::sync_dirty`] 执行全量下发。
    pub fn reset(&mut self) {
        self.sync_state.reset();
    }

    /// 仅将相对上次同步发生变化的字段下发至 `host`，返回本次实际下发的脏项集合。
    pub fn sync_dirty(
        &mut self,
        state: &Viewport3DState,
        host: &Viewport3DHostController,
    ) -> Viewport3DSyncDiff {
        let diff = self.sync_state.diff_and_mark(state);
        if diff.camera {
            host.set_orbit_camera(&state.camera);
        }
        if diff.lighting {
            host.set_lighting(state.lighting);
        }
        if diff.shading_mode {
            host.set_debug_mode(state.shading_mode);
        }
        if diff.ground_grid {
            host.set_ground_grid(
                state.display.show_grid,
                state.camera.up_axis,
                state.display.ground_elevation,
            );
        }
        if diff.aabb {
            host.set_aabb_bounds(state.display.show_aabb);
        }
        if diff.clear_color {
            host.set_clear_color(state.display.clear_color);
        }
        if diff.matcap_texture_id {
            host.set_matcap_texture_id(state.display.matcap_texture_id);
        }
        if diff.wireframe_color {
            host.set_wireframe_color(state.display.wireframe_color);
        }
        if diff.wireframe_opacity {
            host.set_wireframe_opacity(state.display.wireframe_opacity);
        }
        if diff.roughness_override {
            host.set_roughness_override(state.display.roughness_override);
        }
        if diff.metallic_override {
            host.set_metallic_override(state.display.metallic_override);
        }
        if diff.render_scale {
            host.set_render_scale(Some(state.active_render_scale));
        }
        diff
    }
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
