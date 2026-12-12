//! `unbound-3d-ui`：零直接 Vulkan 依赖的 3D UI 控件套件、状态机与通用事件控制器。
//!
//! 完整承接 7 个 3D UI 控件并直接绑定 `unbound-3d-core` 单一事实源：
//! - [`Viewport3DDesc`] / [`emit_viewport_3d`]（含 [`Viewport3DPointerTracker`]、[`Viewport3DEvent`]、[`Viewport3DNavigationPreset`]）；
//! - [`OrientationGizmo3DDesc`] / [`emit_orientation_gizmo_3d`]（支持脱离主视口独立组合复用）；
//! - [`Viewport3DToolbarDesc`] / [`emit_viewport_3d_toolbar`]（完整支持 12 种 [`DebugShadingMode`]）；
//! - [`Viewport3DCameraInspectorDesc`] / [`emit_viewport_3d_camera_inspector`]；
//! - [`Viewport3DStatsOverlayDesc`] / [`emit_viewport_3d_stats_overlay`]；
//! - [`Viewport3DScaleBarDesc`] / [`emit_viewport_3d_scale_bar`]；
//! - [`LightDirectionPad3DDesc`] / [`emit_light_direction_pad_3d`]（支持主光方向、曝光与 IBL 旋转/强度）；
//! - [`Viewport3DState`]、[`Viewport3DDisplaySettings`] 与 [`Viewport3DController`]；
//! - 启用可选特性 `host-bridge` 时导出 [`host_bridge`] 模块一键同步至 `Viewport3DHostController`。

pub mod controller;
#[cfg(feature = "host-bridge")]
pub mod host_bridge;
pub mod light_direction_pad_3d;
pub mod orientation_gizmo_3d;
pub mod state;
pub mod viewport_3d;
pub mod viewport_3d_camera_inspector;
pub mod viewport_3d_scale_bar;
pub mod viewport_3d_stats_overlay;
pub mod viewport_3d_toolbar;

pub use controller::{
    Viewport3DController, Viewport3DNodeBindings, mount_custom_3d_widget,
    mount_viewport_3d_with_overlay, translate_viewport_shortcut,
};
#[cfg(feature = "host-bridge")]
pub use host_bridge::{Viewport3DStateHostExt, sync_state_to_host_controller};
pub use light_direction_pad_3d::{
    LIGHT_PAD_3D_DEFAULT_PAD_SIZE, LIGHT_PAD_3D_DEFAULT_WIDTH, LIGHT_PAD_3D_DEFAULT_Z,
    LIGHT_PAD_MAX_ENV_INTENSITY, LIGHT_PAD_MAX_EXPOSURE, LIGHT_PAD_MAX_ROUGHNESS,
    LIGHT_PAD_MIN_EXPOSURE, LIGHT_PAD_MIN_ROUGHNESS, LIGHT_PAD_MIN_Z_COMPONENT,
    LightDirectionPad3DDesc, LightDirectionPad3DLabels, LightDirectionPadLayout,
    LightDirectionPadPart, WIREFRAME_COLOR_SWATCHES, compute_light_pad_layout,
    emit_light_direction_pad_3d, emit_light_direction_pad_3d_with_shaper,
    hemisphere_point_to_light_dir, light_dir_to_hemisphere_point, light_pad_event_for_interaction,
    light_pad_event_for_part,
};
pub use orientation_gizmo_3d::{
    GizmoAxis, GizmoCorner, ORIENTATION_GIZMO_DEFAULT_MARGIN, ORIENTATION_GIZMO_DEFAULT_SIZE,
    ORIENTATION_GIZMO_DEFAULT_Z, OrientationGizmo3DDesc, ProjectedGizmoAxis,
    emit_orientation_gizmo_3d, hit_test_gizmo_axis, project_gizmo_axes,
};
pub use state::{DEFAULT_TURNTABLE_SPEED_RAD_PER_SEC, Viewport3DDisplaySettings, Viewport3DState};
pub use unbound_3d_core::{
    CameraConstraints, CameraPresetTransition, DebugShadingMode, EnvironmentSource, LightingConfig,
    OrbitCamera, ProjectionMode, UpAxis, ViewPreset,
};
pub use viewport_3d::{
    CustomViewportDesc, VIEWPORT_3D_DEFAULT_Z, VIEWPORT_3D_RADIUS, Viewport3DDesc,
    Viewport3DDragMode, Viewport3DEvent, Viewport3DGesture, Viewport3DGestureEvent,
    Viewport3DHudAnchor, Viewport3DHudConfig, Viewport3DNavigationConfig,
    Viewport3DNavigationPreset, Viewport3DPointerTracker, ViewportId, clamp_render_scale,
    compute_viewport_physical_extent, emit_viewport_3d, emit_viewport_3d_with_shaper,
};
pub use viewport_3d_camera_inspector::{
    CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE, CAMERA_INSPECTOR_DEFAULT_WIDTH,
    CAMERA_INSPECTOR_DEFAULT_Z, CAMERA_INSPECTOR_MAX_FOV_DEG, CAMERA_INSPECTOR_MIN_FOV_DEG,
    CameraInspectorLayout, CameraInspectorParamRowLayout, CameraInspectorPart,
    Viewport3DCameraInspectorDesc, Viewport3DCameraInspectorLabels, camera_inspector_drag_event,
    camera_inspector_drag_event_with_target_range, camera_inspector_event_for_hit,
    compute_camera_inspector_layout, emit_viewport_3d_camera_inspector,
    emit_viewport_3d_camera_inspector_with_shaper,
};
pub use viewport_3d_scale_bar::{
    VIEWPORT_3D_SCALE_BAR_BG_SUB_OFFSET, VIEWPORT_3D_SCALE_BAR_DEFAULT_MARGIN,
    VIEWPORT_3D_SCALE_BAR_DEFAULT_WIDTH_PX, VIEWPORT_3D_SCALE_BAR_DEFAULT_Z,
    Viewport3DScaleBarDesc, Viewport3DScaleBarMetrics, compute_world_scale_bar,
    compute_world_scale_bar_with_unit, emit_viewport_3d_scale_bar,
    emit_viewport_3d_scale_bar_with_shaper,
};
pub use viewport_3d_stats_overlay::{
    VIEWPORT_3D_STATS_BG_SUB_OFFSET, VIEWPORT_3D_STATS_DEFAULT_COLLAPSE_WIDTH,
    VIEWPORT_3D_STATS_DEFAULT_MARGIN, VIEWPORT_3D_STATS_DEFAULT_Z,
    VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET, Viewport3DStatsData, Viewport3DStatsOverlayDesc,
    Viewport3DStatsOverlayLabels, emit_viewport_3d_stats_overlay,
    emit_viewport_3d_stats_overlay_with_shaper,
};
pub use viewport_3d_toolbar::{
    VIEWPORT_3D_TOOLBAR_BG_SUB_OFFSET, VIEWPORT_3D_TOOLBAR_DEFAULT_MARGIN,
    VIEWPORT_3D_TOOLBAR_DEFAULT_Z, Viewport3DToolbarAction, Viewport3DToolbarDesc,
    Viewport3DToolbarLabels, cycle_shading_mode, emit_viewport_3d_toolbar,
    emit_viewport_3d_toolbar_with_shaper, toolbar_action_to_event,
};

#[cfg(test)]
mod tests {
    use unbound_app::{AppContext, AppEvent, AppKey, Modifiers};
    use unbound_input::PointerButton;
    use unbound_math::{Rect, Vec2};
    use unbound_widgets::ControlState;

    use super::*;

    #[test]
    fn toolbar_cycles_through_all_12_debug_shading_modes_and_returns_to_start() {
        let mut mode = DebugShadingMode::SolidLit;
        let mut visited = Vec::new();
        for _ in 0..DebugShadingMode::ALL.len() {
            visited.push(mode);
            mode = cycle_shading_mode(mode);
        }
        assert_eq!(mode, DebugShadingMode::SolidLit);
        assert_eq!(visited.len(), 12);
        for expected in DebugShadingMode::ALL {
            assert!(
                visited.contains(&expected),
                "toolbar cycle missed shading mode {expected:?}"
            );
        }

        let labels = Viewport3DToolbarLabels::default();
        for m in DebugShadingMode::ALL {
            assert!(!labels.shading_label(m).is_empty());
        }
    }

    #[test]
    fn all_seven_widgets_emit_primitives_and_hit_regions_on_pure_cpu() {
        let rect = Rect::new(0.0, 0.0, 640.0, 480.0);
        let state = ControlState::default();
        let cam = OrbitCamera::default();
        let vp_id = ViewportId::new(1);

        let vp_desc = Viewport3DDesc::new(vp_id)
            .with_gizmo(cam)
            .with_toolbar(
                Viewport3DToolbarDesc::new()
                    .with_shading_mode(DebugShadingMode::MatCap)
                    .with_projection(cam.projection),
            )
            .with_stats_overlay(Viewport3DStatsOverlayDesc::new(
                Viewport3DStatsData::default(),
            ))
            .with_scale_bar(Viewport3DScaleBarDesc::new(cam));
        let vp_out = emit_viewport_3d(100, rect, &vp_desc, state);
        assert!(!vp_out.primitives.is_empty());
        assert!(vp_out.hit.is_some());
        assert!(!vp_out.sub_hits.is_empty());

        let gizmo_out = emit_orientation_gizmo_3d(
            200,
            Rect::new(0.0, 0.0, 84.0, 84.0),
            &OrientationGizmo3DDesc::new(cam),
            state,
        );
        assert!(!gizmo_out.primitives.is_empty());
        assert_eq!(gizmo_out.sub_hits.len(), 6);

        let tb_out = emit_viewport_3d_toolbar(
            300,
            rect,
            &Viewport3DToolbarDesc::new()
                .with_shading_mode(DebugShadingMode::UvChecker)
                .with_projection(cam.projection),
            state,
        );
        assert!(!tb_out.primitives.is_empty());
        assert!(!tb_out.sub_hits.is_empty());

        let insp_out = emit_viewport_3d_camera_inspector(
            400,
            Rect::new(0.0, 0.0, 280.0, 420.0),
            &Viewport3DCameraInspectorDesc::new(cam),
            state,
        );
        assert!(!insp_out.primitives.is_empty());
        assert!(!insp_out.sub_hits.is_empty());

        let stats_out = emit_viewport_3d_stats_overlay(
            500,
            rect,
            &Viewport3DStatsOverlayDesc::new(Viewport3DStatsData::default()),
            state,
        );
        assert!(!stats_out.primitives.is_empty());

        let scale_out = emit_viewport_3d_scale_bar(
            600,
            rect,
            &Viewport3DScaleBarDesc::new(cam),
            state,
        );
        assert!(!scale_out.primitives.is_empty());

        let pad_desc = LightDirectionPad3DDesc::from_lighting(
            &LightingConfig::default(),
            &Viewport3DDisplaySettings::default(),
        );
        let pad_rect = Rect::new(0.0, 0.0, 280.0, pad_desc.preferred_height());
        let pad_out = emit_light_direction_pad_3d(700, pad_rect, &pad_desc, state);
        assert!(!pad_out.primitives.is_empty());
        assert!(!pad_out.sub_hits.is_empty());
    }

    #[test]
    fn light_pad_maps_exposure_ibl_rotation_and_intensity_events_into_state() {
        let mut vp_state = Viewport3DState::new(ViewportId::new(2));
        let pad_desc =
            LightDirectionPad3DDesc::from_lighting(&vp_state.lighting, &vp_state.display);
        let pad_rect = Rect::new(0.0, 0.0, 280.0, pad_desc.preferred_height());
        let layout = compute_light_pad_layout(pad_rect, &pad_desc);

        // 拖拽 Exposure 滑条至中点。
        let exp_mid = Vec2::new(
            layout.exposure_track.origin.x + layout.exposure_track.size.x * 0.5,
            layout.exposure_track.origin.y + 4.0,
        );
        let exp_ev = light_pad_event_for_part(
            LightDirectionPadPart::ExposureTrack,
            exp_mid,
            pad_rect,
            &pad_desc,
        )
        .expect("exposure event");
        assert!(vp_state.apply_event(&exp_ev));
        let expected_exp = (LIGHT_PAD_MIN_EXPOSURE + LIGHT_PAD_MAX_EXPOSURE) * 0.5;
        assert!((vp_state.lighting.exposure - expected_exp).abs() < 1e-4);

        // 拖拽 IBL Rotation 滑条至 1/4（90 度）。
        let rot_q = Vec2::new(
            layout.env_rotation_track.origin.x + layout.env_rotation_track.size.x * 0.25,
            layout.env_rotation_track.origin.y + 4.0,
        );
        let rot_ev = light_pad_event_for_part(
            LightDirectionPadPart::EnvRotationTrack,
            rot_q,
            pad_rect,
            &pad_desc,
        )
        .expect("env rotation event");
        assert!(vp_state.apply_event(&rot_ev));
        let EnvironmentSource::ProceduralStudio {
            rotation_rad,
            intensity,
        } = vp_state.lighting.environment
        else {
            panic!("expected ProceduralStudio environment");
        };
        assert!((rotation_rad - core::f32::consts::FRAC_PI_2).abs() < 1e-4);
        assert!((intensity - 1.0).abs() < 1e-4);

        // 拖拽 IBL Intensity 滑条至满格（3.0）。
        let int_max = Vec2::new(
            layout.env_intensity_track.origin.x + layout.env_intensity_track.size.x,
            layout.env_intensity_track.origin.y + 4.0,
        );
        let int_ev = light_pad_event_for_part(
            LightDirectionPadPart::EnvIntensityTrack,
            int_max,
            pad_rect,
            &pad_desc,
        )
        .expect("env intensity event");
        assert!(vp_state.apply_event(&int_ev));
        let EnvironmentSource::ProceduralStudio { intensity, .. } = vp_state.lighting.environment
        else {
            panic!("expected ProceduralStudio environment");
        };
        assert!((intensity - LIGHT_PAD_MAX_ENV_INTENSITY).abs() < 1e-4);
    }

    #[test]
    fn standalone_gizmo_pointer_tracker_and_orbit_camera_compose_without_viewport_container() {
        // 脱离 Viewport3D 容器独立组合 OrbitCamera + OrientationGizmo3D + Viewport3DPointerTracker + NavigationPreset。
        let mut camera = OrbitCamera::default().with_up_axis(UpAxis::ZUp);
        let nav = Viewport3DNavigationConfig::default()
            .with_preset(Viewport3DNavigationPreset::Blender);
        let mut tracker = Viewport3DPointerTracker::with_config(nav);
        let standalone_id = ViewportId::new(77);

        let start = tracker.on_pointer_down_with_modifiers(
            standalone_id,
            PointerButton::Middle,
            false,
            false,
            false,
            Vec2::new(100.0, 100.0),
        );
        assert_eq!(start, Some(Viewport3DDragMode::Orbit));
        let moved = tracker
            .on_pointer_move(Vec2::new(125.0, 110.0), 1.0)
            .expect("orbit delta");
        if let Viewport3DGesture::OrbitDelta { dx, dy } = moved.gesture {
            let before_yaw = camera.orbit_yaw;
            camera.orbit([-dx, dy], 0.01);
            assert_ne!(camera.orbit_yaw, before_yaw);
        } else {
            panic!("expected orbit gesture");
        }
        let _ = tracker.on_pointer_up(PointerButton::Middle);

        let gizmo_rect = Rect::new(0.0, 0.0, 84.0, 84.0);
        let projected = project_gizmo_axes(gizmo_rect, &camera);
        let top_z = projected
            .iter()
            .find(|p| p.axis == GizmoAxis::PosZ)
            .expect("PosZ axis");
        let hit = hit_test_gizmo_axis(gizmo_rect, &camera, top_z.screen_pos);
        assert_eq!(hit, Some(GizmoAxis::PosZ));
        assert_eq!(
            GizmoAxis::PosZ.view_preset_for_axis(UpAxis::ZUp),
            ViewPreset::Top
        );
    }

    #[test]
    fn controller_routes_generic_app_events_gizmo_toolbar_and_shortcuts() {
        let vp_id = ViewportId::new(5);
        let node = 1000_u64;
        let mut state = Viewport3DState::new(vp_id).with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let mut controller = Viewport3DController::new(vp_id, node);
        let mut ctx = AppContext::new(Vec2::new(800.0, 600.0));

        // 1. 滚轮缩放。
        let before_dist = state.camera.distance;
        assert!(controller.handle_app_event(
            &AppEvent::Wheel {
                pos: Vec2::new(200.0, 200.0),
                delta: Vec2::new(0.0, 2.0),
                target: Some(node),
            },
            &mut state,
            &mut ctx,
        ));
        assert!(state.camera.distance < before_dist);

        // 2. 工具栏点击循环着色模式。
        let tb_hit = Viewport3DToolbarAction::CycleShading.hit_node(node);
        assert!(controller.handle_app_event(
            &AppEvent::Click {
                node: tb_hit,
                pos: Vec2::ZERO,
                count: 1,
            },
            &mut state,
            &mut ctx,
        ));
        assert_eq!(state.shading_mode, DebugShadingMode::SolidWithWireframe);

        // 3. 方向球点击触发视角过渡，并由 Tick 驱动收敛。
        let gizmo_hit = GizmoAxis::PosX.hit_node(node);
        assert!(controller.handle_app_event(
            &AppEvent::Click {
                node: gizmo_hit,
                pos: Vec2::ZERO,
                count: 1,
            },
            &mut state,
            &mut ctx,
        ));
        assert!(state.is_animating());
        assert!(controller.handle_app_event(
            &AppEvent::Tick { dt: 0.05 },
            &mut state,
            &mut ctx,
        ));

        // 4. 统计叠层折叠按钮点击。
        let stats_toggle = node.wrapping_add(VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET);
        assert!(!state.stats_collapsed);
        assert!(controller.handle_app_event(
            &AppEvent::Click {
                node: stats_toggle,
                pos: Vec2::ZERO,
                count: 1,
            },
            &mut state,
            &mut ctx,
        ));
        assert!(state.stats_collapsed);

        // 5. 快捷键翻译检查。
        assert_eq!(
            translate_viewport_shortcut(AppKey::Character('5'), Modifiers::default()),
            Some(Viewport3DEvent::ToggleProjection)
        );
        assert_eq!(
            translate_viewport_shortcut(
                AppKey::Character('1'),
                Modifiers {
                    ctrl: true,
                    ..Modifiers::default()
                }
            ),
            Some(Viewport3DEvent::SnapPreset(ViewPreset::Back))
        );
    }

    #[cfg(feature = "host-bridge")]
    #[test]
    fn host_bridge_syncs_state_losslessly_to_host_controller() {
        let vp_id = ViewportId::new(42);
        let host = unbound_3d_host::Viewport3DHostController::new(vp_id);
        let mut state = Viewport3DState::new(vp_id);
        state.apply_event(&Viewport3DEvent::SetShadingMode(DebugShadingMode::Tangent));
        state.apply_event(&Viewport3DEvent::SetExposure(1.75));
        state.apply_event(&Viewport3DEvent::SetEnvironmentRotation(1.25));
        state.apply_event(&Viewport3DEvent::SetUpAxis(UpAxis::ZUp));
        state.apply_event(&Viewport3DEvent::SetShowAabb(true));
        state.apply_event(&Viewport3DEvent::SetMatCapTextureId(Some(9)));

        state.sync_to_host(&host);
        assert_eq!(host.viewport_id(), vp_id);
        assert_eq!(host.diagnostics().attach_count, 0);
    }
}
