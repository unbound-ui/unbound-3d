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
pub mod viewport_3d_debug_panel;
pub mod viewport_3d_scale_bar;
pub mod viewport_3d_stats_overlay;
pub mod viewport_3d_toolbar;

pub use controller::{
    ShortcutScope, Viewport3DController, Viewport3DNodeBindings, mount_custom_3d_widget,
    mount_viewport_3d_with_overlay, shortcut_scope, translate_viewport_shortcut,
    translate_viewport_shortcut_with_scope, translate_viewport_shortcut_with_state,
};
#[cfg(feature = "host-bridge")]
pub use host_bridge::{
    Viewport3DStateHostExt, apply_debug_panel_action_to_host, badge_from_reload_status,
    build_buffer_options_from_entries, capture_badge_from_host, inspection_target_for_option,
    remap_display_label, sync_debug_panel_from_host, sync_state_to_host_controller,
};
pub use light_direction_pad_3d::{
    KEY_LIGHT_COLOR_SWATCHES, LIGHT_PAD_3D_DEFAULT_PAD_SIZE, LIGHT_PAD_3D_DEFAULT_WIDTH,
    LIGHT_PAD_3D_DEFAULT_Z, LIGHT_PAD_MAX_ENV_INTENSITY, LIGHT_PAD_MAX_EXPOSURE,
    LIGHT_PAD_MAX_KEY_LIGHT_INTENSITY, LIGHT_PAD_MAX_ROUGHNESS, LIGHT_PAD_MIN_EXPOSURE,
    LIGHT_PAD_MIN_KEY_LIGHT_INTENSITY, LIGHT_PAD_MIN_ROUGHNESS, LIGHT_PAD_MIN_Z_COMPONENT,
    LightDirectionPad3DDesc, LightDirectionPad3DLabels, LightDirectionPadLayout,
    LightDirectionPadPart, WIREFRAME_COLOR_SWATCHES, azimuth_elevation_deg_to_light_dir,
    compute_light_pad_layout, emit_light_direction_pad_3d, emit_light_direction_pad_3d_with_shaper,
    hemisphere_point_to_light_dir, light_dir_to_azimuth_elevation_deg,
    light_dir_to_hemisphere_point, light_pad_event_for_interaction, light_pad_event_for_part,
    light_pad_event_for_part_with_layout,
};
pub use orientation_gizmo_3d::{
    GizmoAxis, GizmoCorner, ORIENTATION_GIZMO_DEFAULT_MARGIN, ORIENTATION_GIZMO_DEFAULT_SIZE,
    ORIENTATION_GIZMO_DEFAULT_Z, OrientationGizmo3DDesc, ProjectedGizmoAxis,
    emit_orientation_gizmo_3d, hit_test_gizmo_axis, project_gizmo_axes,
};
pub use state::{
    DEFAULT_TURNTABLE_SPEED_RAD_PER_SEC, DEFAULT_UNDO_HISTORY_LIMIT, EscapeOutcome,
    Viewport3DDirtyMask, Viewport3DDisplaySettings, Viewport3DSnapshot, Viewport3DState,
};
pub use unbound_3d_core::{
    CameraConstraints, CameraPresetTransition, ClipPlaneMode, DebugShadingMode, EnvironmentSource,
    LightingConfig, OrbitCamera, ProjectionMode, UpAxis, ViewPreset,
};
pub use unbound_app::{CategoryMotionPolicy, MotionCategory, MotionPolicy};
pub use viewport_3d::{
    ADAPTIVE_DEGRADE_BUDGET_RATIO, ADAPTIVE_RECOVER_BUDGET_RATIO, ADAPTIVE_RESOLUTION_STEPS,
    AdaptiveResolutionConfig, CustomViewportDesc, ShadowToggleAvailability, VIEWPORT_3D_DEFAULT_Z,
    VIEWPORT_3D_RADIUS, Viewport3DDesc, Viewport3DDragMode, Viewport3DEvent, Viewport3DGesture,
    Viewport3DGestureEvent, Viewport3DHudAnchor, Viewport3DHudConfig, Viewport3DNavigationConfig,
    Viewport3DNavigationLabels, Viewport3DNavigationPreset, Viewport3DPointerTracker, ViewportId,
    clamp_render_scale, compute_viewport_physical_extent, emit_viewport_3d,
    emit_viewport_3d_with_shaper, shading_mode_uses_shadows, shadow_toggle_availability,
    shadow_toggle_availability_with_reason,
};
pub use viewport_3d_camera_inspector::{
    CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE, CAMERA_INSPECTOR_DEFAULT_WIDTH,
    CAMERA_INSPECTOR_DEFAULT_Z, CAMERA_INSPECTOR_MAX_FOV_DEG, CAMERA_INSPECTOR_MIN_FOV_DEG,
    CameraInspectorLayout, CameraInspectorParamRowLayout, CameraInspectorPart, ClipPlaneClampInfo,
    ClipPlaneClampReason, Viewport3DCameraInspectorDesc, Viewport3DCameraInspectorLabels,
    camera_inspector_drag_event, camera_inspector_drag_event_with_layout,
    camera_inspector_drag_event_with_target_range, camera_inspector_event_for_hit,
    clip_plane_slider_bounds, compute_camera_inspector_layout, emit_viewport_3d_camera_inspector,
    emit_viewport_3d_camera_inspector_with_shaper, evaluate_clip_plane_manual,
    format_camera_metric, make_manual_far_checked, make_manual_near_checked,
};
pub use viewport_3d_debug_panel::{
    CaptureSnapshotBadge, DEBUG_INSPECTOR_BG_SUB_OFFSET, DEBUG_INSPECTOR_CAPTURE_SUB_OFFSET,
    DEBUG_INSPECTOR_DEFAULT_WIDTH, DEBUG_INSPECTOR_DEFAULT_Z, DEBUG_INSPECTOR_DROPDOWN_SUB_OFFSET,
    DEBUG_INSPECTOR_LAYER_BASE_OFFSET, DEBUG_INSPECTOR_LAYERS_ALL_SUB_OFFSET,
    DEBUG_INSPECTOR_MAX_OPTIONS, DEBUG_INSPECTOR_OPTION_BASE_OFFSET,
    DEBUG_INSPECTOR_RELOAD_SUB_OFFSET, DebugBufferOption, DebugInspectorAction,
    DebugInspectorLayout, DebugInspectorPart, DebugLayerToggle, ShaderReloadBadgeState,
    Viewport3DDebugInspectorLabels, Viewport3DDebugInspectorPanel, emit_viewport_3d_debug_panel,
    emit_viewport_3d_debug_panel_with_shaper,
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
    Viewport3DToolbarLabels, cycle_shading_mode, cycle_shading_mode_prev, emit_viewport_3d_toolbar,
    emit_viewport_3d_toolbar_with_shaper, shading_select_event, toolbar_action_to_event,
};

#[cfg(test)]
mod tests {
    use unbound_app::{AppContext, AppEvent, AppKey, Modifiers};
    use unbound_input::PointerButton;
    use unbound_math::{Rect, Vec2};
    use unbound_widgets::ControlState;

    #[cfg(feature = "host-bridge")]
    use crate::Viewport3DStateHostExt;
    use crate::{
        CAMERA_INSPECTOR_DEFAULT_WIDTH, CameraInspectorPart, ClipPlaneMode, DebugShadingMode,
        EnvironmentSource, GizmoAxis, LIGHT_PAD_MAX_ENV_INTENSITY, LIGHT_PAD_MAX_EXPOSURE,
        LIGHT_PAD_MIN_EXPOSURE, LightDirectionPad3DDesc, LightDirectionPadPart, LightingConfig,
        OrbitCamera, OrientationGizmo3DDesc, UpAxis, VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET,
        ViewPreset, Viewport3DCameraInspectorDesc, Viewport3DCameraInspectorLabels,
        Viewport3DController, Viewport3DDesc, Viewport3DDisplaySettings, Viewport3DDragMode,
        Viewport3DEvent, Viewport3DGesture, Viewport3DNavigationConfig, Viewport3DNavigationPreset,
        Viewport3DPointerTracker, Viewport3DScaleBarDesc, Viewport3DState, Viewport3DStatsData,
        Viewport3DStatsOverlayDesc, Viewport3DToolbarAction, Viewport3DToolbarDesc,
        Viewport3DToolbarLabels, ViewportId, camera_inspector_drag_event,
        camera_inspector_event_for_hit, clip_plane_slider_bounds, compute_camera_inspector_layout,
        compute_light_pad_layout, compute_world_scale_bar, cycle_shading_mode,
        emit_light_direction_pad_3d, emit_orientation_gizmo_3d, emit_viewport_3d,
        emit_viewport_3d_camera_inspector, emit_viewport_3d_scale_bar,
        emit_viewport_3d_stats_overlay, emit_viewport_3d_toolbar, format_camera_metric,
        hit_test_gizmo_axis, light_pad_event_for_part, project_gizmo_axes, toolbar_action_to_event,
        translate_viewport_shortcut,
    };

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
        assert_eq!(vp_out.surfaces.len(), 4);
        for chrome in &vp_out.surfaces {
            assert_eq!(chrome.role, unbound_theme::SurfaceRole::Overlay);
            assert!(
                (chrome.elevation_shadow
                    - unbound_widgets::OverlayElevationTier::Island.shadow_radius())
                .abs()
                    < 1e-4
            );
        }

        let gizmo_out = emit_orientation_gizmo_3d(
            200,
            Rect::new(0.0, 0.0, 84.0, 84.0),
            &OrientationGizmo3DDesc::new(cam),
            state,
        );
        assert!(!gizmo_out.primitives.is_empty());
        assert_eq!(gizmo_out.surfaces.len(), 1);
        assert_eq!(
            gizmo_out.surfaces[0].role,
            unbound_theme::SurfaceRole::Overlay
        );
        assert_eq!(gizmo_out.sub_hits.len(), 6);

        let tb_desc = Viewport3DToolbarDesc::new()
            .with_shading_mode(DebugShadingMode::UvChecker)
            .with_projection(cam.projection);
        assert!((tb_desc.toolbar_rect(rect).height() - 36.0).abs() < 1e-4);
        let tb_out = emit_viewport_3d_toolbar(300, rect, &tb_desc, state);
        assert!(!tb_out.primitives.is_empty());
        assert_eq!(tb_out.surfaces.len(), 1);
        assert_eq!(tb_out.surfaces[0].role, unbound_theme::SurfaceRole::Overlay);
        assert_eq!(tb_out.surfaces[0].corner_radii, [8.0; 4]);
        assert!(
            (tb_out.surfaces[0].elevation_shadow
                - unbound_widgets::OverlayElevationTier::Island.shadow_radius())
            .abs()
                < 1e-4
        );
        assert!(!tb_out.sub_hits.is_empty());

        let insp_out = emit_viewport_3d_camera_inspector(
            400,
            Rect::new(0.0, 0.0, 280.0, 420.0),
            &Viewport3DCameraInspectorDesc::new(cam),
            state,
        );
        assert!(!insp_out.primitives.is_empty());
        assert_eq!(insp_out.surfaces.len(), 1);
        assert_eq!(insp_out.surfaces[0].role, unbound_theme::SurfaceRole::Card);
        assert!(!insp_out.sub_hits.is_empty());

        let stats_out = emit_viewport_3d_stats_overlay(
            500,
            rect,
            &Viewport3DStatsOverlayDesc::new(Viewport3DStatsData::default()),
            state,
        );
        assert_eq!(stats_out.surfaces.len(), 1);
        assert_eq!(
            stats_out.surfaces[0].role,
            unbound_theme::SurfaceRole::Overlay
        );
        assert_eq!(stats_out.surfaces[0].corner_radii, [8.0; 4]);

        let stats_collapsed_out = emit_viewport_3d_stats_overlay(
            501,
            rect,
            &Viewport3DStatsOverlayDesc::new(Viewport3DStatsData::default())
                .with_expanded_override(Some(false)),
            state,
        );
        assert_eq!(stats_collapsed_out.surfaces.len(), 1);
        assert_eq!(
            stats_collapsed_out.surfaces[0].role,
            unbound_theme::SurfaceRole::Overlay
        );
        assert_eq!(stats_collapsed_out.surfaces[0].corner_radii, [8.0; 4]);

        let scale_out =
            emit_viewport_3d_scale_bar(600, rect, &Viewport3DScaleBarDesc::new(cam), state);
        assert!(!scale_out.primitives.is_empty());
        assert_eq!(scale_out.surfaces.len(), 1);
        assert_eq!(
            scale_out.surfaces[0].role,
            unbound_theme::SurfaceRole::Overlay
        );
        assert_eq!(scale_out.surfaces[0].corner_radii, [8.0; 4]);

        let pad_desc = LightDirectionPad3DDesc::from_lighting(
            &LightingConfig::default(),
            &Viewport3DDisplaySettings::default(),
        );
        let pad_rect = Rect::new(0.0, 0.0, 280.0, pad_desc.preferred_height());
        let pad_out = emit_light_direction_pad_3d(700, pad_rect, &pad_desc, state);
        assert!(!pad_out.primitives.is_empty());
        assert_eq!(pad_out.surfaces.len(), 1);
        assert_eq!(pad_out.surfaces[0].role, unbound_theme::SurfaceRole::Card);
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
        let nav =
            Viewport3DNavigationConfig::default().with_preset(Viewport3DNavigationPreset::Blender);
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
        let mut state =
            Viewport3DState::new(vp_id).with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        let mut controller = Viewport3DController::new(vp_id, node);
        let mut ctx = AppContext::new(Vec2::new(800.0, 600.0));
        // 显式关闭减弱动效，避免 Windows Server CI 默认系统动效开关影响动画过渡确定性断言。
        ctx.set_reduced_motion(false);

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
        assert!(controller.handle_app_event(&AppEvent::Tick { dt: 0.05 }, &mut state, &mut ctx,));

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

    #[test]
    fn clip_mode_and_camera_inspector_toggle_events_update_state_and_toolbar() {
        let vp_id = ViewportId::new(11);
        let node = 2000_u64;
        let mut state = Viewport3DState::new(vp_id);
        let mut controller = Viewport3DController::new(vp_id, node);
        let mut ctx = AppContext::new(Vec2::new(800.0, 600.0));

        // 默认折叠相机检视器且裁剪模式为 Auto。
        assert!(!state.camera_inspector_open);
        assert_eq!(state.camera.clip_mode, ClipPlaneMode::Auto);

        // set_bounds 在未手动设置 scene_radius 时自动记录包围球半径。
        state.set_bounds(Some(([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01])));
        let auto_radius = state
            .camera
            .scene_radius
            .expect("set_bounds must record scene_radius when unset");
        assert!((auto_radius - (0.0003_f32).sqrt()).abs() < 1e-6);

        // 若已手动设置 scene_radius，则 set_bounds 不覆写。
        state.camera.scene_radius = Some(42.0);
        state.set_bounds(Some(([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])));
        assert_eq!(state.camera.scene_radius, Some(42.0));

        // FocusBounds 调用 OrbitCamera::focus_bounds 刷新 scene_radius 与 constraints。
        assert!(state.apply_event(&Viewport3DEvent::FocusBounds));
        assert!((state.camera.scene_radius.expect("focused radius") - 3.0_f32.sqrt()).abs() < 1e-4);

        // 工具栏第 8 项映射与点击切换。
        assert_eq!(Viewport3DToolbarAction::ALL.len(), 8);
        assert_eq!(
            Viewport3DToolbarAction::ToggleCameraInspector.sub_id_offset(),
            108
        );
        let toggle_hit = Viewport3DToolbarAction::ToggleCameraInspector.hit_node(node);
        assert_eq!(
            Viewport3DToolbarAction::from_hit_node(node, toggle_hit),
            Some(Viewport3DToolbarAction::ToggleCameraInspector)
        );
        assert_eq!(
            toolbar_action_to_event(
                Viewport3DToolbarAction::ToggleCameraInspector,
                DebugShadingMode::SolidLit
            ),
            Viewport3DEvent::ToggleCameraInspector
        );

        assert!(controller.handle_app_event(
            &AppEvent::Click {
                node: toggle_hit,
                pos: Vec2::ZERO,
                count: 1,
            },
            &mut state,
            &mut ctx,
        ));
        assert!(state.camera_inspector_open);

        assert!(state.apply_event(&Viewport3DEvent::ToggleCameraInspector));
        assert!(!state.camera_inspector_open);

        // SetClipMode 变更检测与去重。
        let manual = ClipPlaneMode::Manual {
            near: 5e-5,
            far: 2.5,
        };
        assert!(state.apply_event(&Viewport3DEvent::SetClipMode(manual)));
        assert_eq!(state.camera.clip_mode, manual);
        assert!(!state.apply_event(&Viewport3DEvent::SetClipMode(manual)));
        assert!(state.apply_event(&Viewport3DEvent::SetClipMode(ClipPlaneMode::Auto)));
        assert_eq!(state.camera.clip_mode, ClipPlaneMode::Auto);
    }

    #[test]
    fn camera_inspector_clip_sliders_transition_auto_to_manual_and_prevent_inversion() {
        let mut cam = OrbitCamera::default();
        cam.focus_bounds([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01]);
        assert_eq!(cam.clip_mode, ClipPlaneMode::Auto);

        let rect = Rect::new(
            0.0,
            0.0,
            CAMERA_INSPECTOR_DEFAULT_WIDTH,
            Viewport3DCameraInspectorDesc::preferred_height(),
        );
        let layout = compute_camera_inspector_layout(rect);
        let base = 4000_u64;

        // 校验默认文案与 40 个交互子命中区（含 ResetCamera 偏移 40）。
        let labels = Viewport3DCameraInspectorLabels::default();
        assert_eq!(labels.clip_mode, "Clip");
        assert_eq!(labels.clip_auto, "Auto");
        assert_eq!(labels.clip_manual, "Manual");
        assert_eq!(labels.near, "Near");
        assert_eq!(labels.far, "Far");
        assert_eq!(labels.reset_camera, "Reset");
        let out = emit_viewport_3d_camera_inspector(
            base,
            rect,
            &Viewport3DCameraInspectorDesc::new(cam),
            ControlState::default(),
        );
        assert_eq!(out.sub_hits.len(), 40);

        let (eff_near, eff_far) = cam.effective_clip_planes();

        // 点击 Manual 按钮以当前生效值切入 Manual。
        let manual_click = camera_inspector_event_for_hit(
            base,
            CameraInspectorPart::ClipModeManual.hit_node(base),
            Vec2::ZERO,
            rect,
            &cam,
        );
        assert_eq!(
            manual_click,
            Some(Viewport3DEvent::SetClipMode(ClipPlaneMode::Manual {
                near: eff_near,
                far: eff_far,
            }))
        );

        // Auto 模式下将 Near 滑条拖至最右端：平滑切入 Manual 且防 near >= far 倒置。
        let near_track = layout.rect_for_part(CameraInspectorPart::ClipNearTrack);
        let near_max_pos = Vec2::new(
            near_track.origin.x + near_track.size.x,
            near_track.origin.y + 4.0,
        );
        let near_ev = camera_inspector_drag_event(
            CameraInspectorPart::ClipNearTrack,
            near_max_pos,
            rect,
            &cam,
        )
        .expect("near drag event");
        let Viewport3DEvent::SetClipMode(ClipPlaneMode::Manual { near, far }) = near_ev else {
            panic!("dragging near track must emit SetClipMode(Manual)");
        };
        assert!(near >= 1e-6 && near < far);
        assert!(near <= far / 1.01 + 1e-6);
        assert!((far - eff_far).abs() < 1e-5);

        // Auto 模式下将 Far 滑条拖至最左端：平滑切入 Manual 且防 far <= near 倒置。
        let far_track = layout.rect_for_part(CameraInspectorPart::ClipFarTrack);
        let far_min_pos = Vec2::new(far_track.origin.x, far_track.origin.y + 4.0);
        let far_ev =
            camera_inspector_drag_event(CameraInspectorPart::ClipFarTrack, far_min_pos, rect, &cam)
                .expect("far drag event");
        let Viewport3DEvent::SetClipMode(ClipPlaneMode::Manual {
            near: far_drag_near,
            far: far_drag_far,
        }) = far_ev
        else {
            panic!("dragging far track must emit SetClipMode(Manual)");
        };
        assert!((far_drag_near - eff_near).abs() < 1e-6);
        assert!(far_drag_far >= far_drag_near * 1.01 + 1e-6 - 1e-7);

        // 点击 Auto 按钮切回 Auto。
        let auto_click = camera_inspector_event_for_hit(
            base,
            CameraInspectorPart::ClipModeAuto.hit_node(base),
            Vec2::ZERO,
            rect,
            &cam,
        );
        assert_eq!(
            auto_click,
            Some(Viewport3DEvent::SetClipMode(ClipPlaneMode::Auto))
        );
    }

    #[test]
    fn camera_metric_formatting_and_dynamic_log_clip_bounds_cover_extreme_scales() {
        assert_eq!(format_camera_metric(1e-6), "1e-6");
        assert_eq!(format_camera_metric(1.2e-4), "1.2e-4");
        assert_eq!(format_camera_metric(5e-5), "5e-5");
        assert_eq!(format_camera_metric(0.005), "5e-3");
        assert_eq!(format_camera_metric(0.01), "0.01");
        assert_eq!(format_camera_metric(0.25), "0.25");
        assert_eq!(format_camera_metric(3.5), "3.5");
        assert_eq!(format_camera_metric(120.0), "120");
        assert_eq!(format_camera_metric(1e5), "1e5");
        assert_eq!(format_camera_metric(2.5e6), "2.5e6");
        assert_eq!(format_camera_metric(f32::NAN), "--");

        // 微米级模型动态范围下限 1e-6、上限至少 1e6。
        let mut micro_cam = OrbitCamera::default();
        micro_cam.focus_bounds([-1e-4, -1e-4, -1e-4], [1e-4, 1e-4, 1e-4]);
        let (micro_min, micro_max) = clip_plane_slider_bounds(&micro_cam);
        assert!((micro_min - 1e-6).abs() < 1e-9);
        assert!((micro_max - 1e6).abs() < 1.0);

        // 验证 distance_bounds 地板已降至 1e-6（拖动 Distance 滑条至最左端可小于 1e-3）。
        let rect = Rect::new(
            0.0,
            0.0,
            CAMERA_INSPECTOR_DEFAULT_WIDTH,
            Viewport3DCameraInspectorDesc::preferred_height(),
        );
        let layout = compute_camera_inspector_layout(rect);
        let dist_track = layout.rect_for_part(CameraInspectorPart::DistanceTrack);
        let dist_min_ev = camera_inspector_drag_event(
            CameraInspectorPart::DistanceTrack,
            Vec2::new(dist_track.origin.x, dist_track.origin.y + 4.0),
            rect,
            &micro_cam,
        )
        .expect("distance drag event");
        let Viewport3DEvent::SetCameraPose { distance, .. } = dist_min_ev else {
            panic!("expected SetCameraPose");
        };
        assert!((1e-6..1e-4).contains(&distance));

        // 超大场景动态上限扩展至 auto_far * 20.0。
        let mut huge_cam = OrbitCamera::default();
        huge_cam.focus_bounds([-1e5, -1e5, -1e5], [1e5, 1e5, 1e5]);
        let (_, auto_far) = huge_cam.effective_clip_planes();
        let (huge_min, huge_max) = clip_plane_slider_bounds(&huge_cam);
        assert!((huge_min - 1e-6).abs() < 1e-9);
        assert!(huge_max > 1e6);
        assert!((huge_max - auto_far * 20.0).abs() <= auto_far * 1e-4);
    }

    #[test]
    fn scale_bar_supports_micro_scale_down_to_1e_minus_6() {
        let micro_cam = OrbitCamera {
            distance: 2e-6,
            ..OrbitCamera::default()
        };
        let metrics = compute_world_scale_bar(&micro_cam, 800.0, 96.0);
        assert!(metrics.world_length > 0.0 && metrics.world_length < 1e-5);
        assert!(metrics.pixel_width >= 8.0);
        assert!(!metrics.label.is_empty());
    }

    #[test]
    fn viewport_state_respects_four_category_motion_policy() {
        use crate::{CategoryMotionPolicy, MotionCategory, MotionPolicy};

        // 1. Movement 分类控制预设视角过渡：关闭时立即瞬切，2.0x 速率加速收敛。
        let mut state = Viewport3DState::new(ViewportId::new(801));
        let no_movement = MotionPolicy::normal().with_category(
            MotionCategory::Movement,
            CategoryMotionPolicy::new(false, 1.0),
        );
        state.set_motion_policy(no_movement);
        assert!(state.apply_event(&Viewport3DEvent::SnapPreset(ViewPreset::Top)));
        assert!(state.transition.is_none());
        assert!(!state.is_animating());

        let mut fast_state = Viewport3DState::new(ViewportId::new(802));
        let mut norm_state = Viewport3DState::new(ViewportId::new(803));
        assert!(fast_state.apply_event(&Viewport3DEvent::SnapPreset(ViewPreset::Right)));
        assert!(norm_state.apply_event(&Viewport3DEvent::SnapPreset(ViewPreset::Right)));
        let fast_movement = MotionPolicy::normal().with_category(
            MotionCategory::Movement,
            CategoryMotionPolicy::new(true, 2.0),
        );
        assert!(fast_state.tick(0.05, fast_movement));
        assert!(norm_state.tick(0.05, MotionPolicy::normal()));
        assert!(
            fast_state.camera.orbit_yaw.abs() > norm_state.camera.orbit_yaw.abs() + 1e-4,
            "2.0x Movement speed must advance preset transition faster"
        );

        // 2. Scrolling 分类控制轨道拖拽惯性阻尼：关闭时清零角速度并停止保活。
        let mut scroll_state = Viewport3DState::new(ViewportId::new(804));
        assert!(scroll_state.apply_event(&Viewport3DEvent::DragStart {
            mode: Viewport3DDragMode::Orbit,
        }));
        assert!(scroll_state.apply_event(&Viewport3DEvent::Gesture(
            Viewport3DGesture::OrbitDelta { dx: 24.0, dy: 0.0 },
        )));
        assert!(scroll_state.apply_event(&Viewport3DEvent::DragEnd));
        assert!(scroll_state.is_animating());
        let no_scrolling = MotionPolicy::normal().with_category(
            MotionCategory::Scrolling,
            CategoryMotionPolicy::new(false, 1.0),
        );
        assert!(!scroll_state.tick(0.05, no_scrolling));
        assert_eq!(scroll_state.angular_velocity, [0.0, 0.0]);
        assert!(!scroll_state.is_animating());

        // 3. Decorative 分类控制自动转台：关闭时停止旋转与连续保活，2.0x 速率倍增角位移。
        let mut spin_state = Viewport3DState::new(ViewportId::new(805));
        assert!(spin_state.apply_event(&Viewport3DEvent::SetTurntable(true)));
        let no_decorative = MotionPolicy::normal().with_category(
            MotionCategory::Decorative,
            CategoryMotionPolicy::new(false, 1.0),
        );
        spin_state.set_motion_policy(no_decorative);
        assert!(
            !spin_state.is_animating(),
            "disabling Decorative must stop turntable keep-alive"
        );
        let yaw_before = spin_state.camera.orbit_yaw;
        assert!(!spin_state.tick(0.1, no_decorative));
        assert!((spin_state.camera.orbit_yaw - yaw_before).abs() < 1e-6);

        let fast_decorative = MotionPolicy::normal().with_category(
            MotionCategory::Decorative,
            CategoryMotionPolicy::new(true, 2.0),
        );
        assert!(spin_state.tick(0.1, fast_decorative));
        let delta_fast = spin_state.camera.orbit_yaw - yaw_before;
        let expected_fast = crate::DEFAULT_TURNTABLE_SPEED_RAD_PER_SEC * 0.2;
        assert!((delta_fast - expected_fast).abs() < 1e-4);
    }

    #[test]
    fn bg02_clear_material_overrides_and_reset_actions() {
        let mut state = Viewport3DState::new(ViewportId::new(901));
        assert!(state.apply_event(&Viewport3DEvent::SetRoughness(0.2)));
        assert!(state.apply_event(&Viewport3DEvent::SetMetallic(0.9)));
        assert_eq!(state.display.roughness_override, Some(0.2));
        assert_eq!(state.display.metallic_override, Some(0.9));

        assert!(state.apply_event(&Viewport3DEvent::ClearRoughnessOverride));
        assert_eq!(state.display.roughness_override, None);
        assert_eq!(state.display.metallic_override, Some(0.9));

        assert!(state.apply_event(&Viewport3DEvent::ClearMetallicOverride));
        assert_eq!(state.display.metallic_override, None);

        // 重置全部材质覆盖与光照默认。
        assert!(state.apply_event(&Viewport3DEvent::SetRoughness(0.5)));
        assert!(state.apply_event(&Viewport3DEvent::SetMetallic(0.6)));
        assert!(state.apply_event(&Viewport3DEvent::SetExposure(2.5)));
        assert!(state.apply_event(&Viewport3DEvent::ResetMaterialOverrides));
        assert_eq!(state.display.roughness_override, None);
        assert_eq!(state.display.metallic_override, None);

        let default_exposure = LightingConfig::default().exposure;
        assert!(state.apply_event(&Viewport3DEvent::ResetLighting));
        assert!((state.lighting.exposure - default_exposure).abs() < 1e-6);

        // 相机检视器 ResetCamera 命中路由。
        let cam = OrbitCamera::default();
        let rect = Rect::new(
            0.0,
            0.0,
            CAMERA_INSPECTOR_DEFAULT_WIDTH,
            Viewport3DCameraInspectorDesc::preferred_height(),
        );
        let base = 5000_u64;
        let ev = camera_inspector_event_for_hit(
            base,
            CameraInspectorPart::ResetCamera.hit_node(base),
            Vec2::ZERO,
            rect,
            &cam,
        );
        assert_eq!(ev, Some(Viewport3DEvent::ResetCamera));
    }

    #[test]
    fn bg03_bounded_undo_redo_and_three_level_escape_rollback() {
        let mut state = Viewport3DState::new(ViewportId::new(902));
        state.set_undo_limit(2);
        assert!(!state.can_undo());
        assert!(!state.can_redo());

        // 连续 3 次离散修改应受 limit=2 约束。
        assert!(state.apply_event(&Viewport3DEvent::SetExposure(1.5)));
        assert!(state.apply_event(&Viewport3DEvent::SetExposure(2.0)));
        assert!(state.apply_event(&Viewport3DEvent::SetExposure(2.5)));
        assert_eq!(state.undo_len(), 2);
        assert!(state.can_undo());

        assert!(state.apply_event(&Viewport3DEvent::Undo));
        assert!((state.lighting.exposure - 2.0).abs() < 1e-6);
        assert!(state.can_redo());

        assert!(state.apply_event(&Viewport3DEvent::Redo));
        assert!((state.lighting.exposure - 2.5).abs() < 1e-6);

        // 连续编辑中途按 Esc：回滚到编辑前且不污染 Undo 栈。
        let undo_before = state.undo_len();
        state.begin_edit_gesture();
        assert!(state.is_editing());
        assert!(state.apply_event(&Viewport3DEvent::SetExposure(3.5)));
        assert_eq!(
            state.handle_escape(true),
            crate::EscapeOutcome::RolledBackEdit
        );
        assert!(!state.is_editing());
        assert!((state.lighting.exposure - 2.5).abs() < 1e-6);
        assert_eq!(state.undo_len(), undo_before);

        // 无活动编辑时按 Esc：优先关闭顶层浮层，其次 NoOp。
        assert_eq!(
            state.handle_escape(true),
            crate::EscapeOutcome::DismissOverlay
        );
        assert_eq!(state.handle_escape(false), crate::EscapeOutcome::NoOp);
    }

    #[test]
    fn bg05_toolbar_shading_direct_select_and_honest_selected_state() {
        let mut mode = DebugShadingMode::SolidLit;
        for _ in 0..DebugShadingMode::ALL.len() {
            mode = crate::cycle_shading_mode_prev(mode);
        }
        assert_eq!(mode, DebugShadingMode::SolidLit);

        let desc = Viewport3DToolbarDesc::new().with_shading_mode(DebugShadingMode::Normals);
        let options = desc.shading_options();
        assert_eq!(options.len(), DebugShadingMode::ALL.len());
        let selected_count = options.iter().filter(|(_, _, sel)| *sel).count();
        assert_eq!(selected_count, 1);

        // 非 SolidLit 模式下未展开选择器时，主按钮不应误显示为高亮选中态。
        assert!(!desc.action_selected(Viewport3DToolbarAction::CycleShading));
        let open_desc = desc.with_shading_picker_open(true);
        assert!(open_desc.action_selected(Viewport3DToolbarAction::CycleShading));
        assert_eq!(
            crate::shading_select_event(DebugShadingMode::UvChecker),
            Viewport3DEvent::SetShadingMode(DebugShadingMode::UvChecker)
        );
    }

    #[test]
    fn bg09_shortcut_scope_suppresses_keys_when_text_input_focused() {
        let ctrl = Modifiers {
            ctrl: true,
            ..Modifiers::default()
        };
        assert_eq!(
            crate::translate_viewport_shortcut_with_state(
                AppKey::Character('r'),
                Modifiers::default(),
                false,
                DebugShadingMode::SolidLit,
            ),
            Some(Viewport3DEvent::ResetCamera)
        );
        assert_eq!(
            crate::translate_viewport_shortcut_with_state(
                AppKey::Character('r'),
                Modifiers::default(),
                true,
                DebugShadingMode::SolidLit,
            ),
            None
        );
        assert_eq!(
            crate::translate_viewport_shortcut_with_state(
                AppKey::Character('z'),
                ctrl,
                true,
                DebugShadingMode::SolidLit,
            ),
            None
        );
        assert_eq!(
            crate::translate_viewport_shortcut_with_state(
                AppKey::Character('z'),
                ctrl,
                false,
                DebugShadingMode::SolidLit,
            ),
            Some(Viewport3DEvent::Undo)
        );
        assert_eq!(
            crate::translate_viewport_shortcut_with_state(
                AppKey::Character('y'),
                ctrl,
                false,
                DebugShadingMode::SolidLit,
            ),
            Some(Viewport3DEvent::Redo)
        );
    }

    #[test]
    fn bg10_clip_clamp_inline_warning_and_shadow_availability() {
        let cam = OrbitCamera::default();
        let (_, eff_far) = cam.effective_clip_planes();
        let (_, near_info) = crate::make_manual_near_checked(&cam, eff_far * 2.0);
        assert!(near_info.was_clamped());
        assert_eq!(
            near_info.reason,
            crate::ClipPlaneClampReason::NearClampedBelowFar
        );
        let desc = Viewport3DCameraInspectorDesc::new(cam).with_clip_clamp_info(Some(near_info));
        assert_eq!(
            desc.clip_warning_text(),
            Some(Viewport3DCameraInspectorLabels::default().clip_clamp_near_warning)
        );

        let inv_eval = crate::evaluate_clip_plane_manual(&cam, 10.0, 5.0);
        assert!(inv_eval.was_clamped());
        assert!(inv_eval.far > inv_eval.near);

        assert!(crate::shading_mode_uses_shadows(DebugShadingMode::SolidLit));
        assert!(!crate::shading_mode_uses_shadows(DebugShadingMode::Normals));
        let avail_lit = crate::shadow_toggle_availability(DebugShadingMode::SolidLit);
        assert!(avail_lit.enabled);
        assert!(avail_lit.disabled_reason.is_none());
        let avail_unlit = crate::shadow_toggle_availability(DebugShadingMode::Normals);
        assert!(!avail_unlit.enabled);
        assert!(avail_unlit.disabled_reason.is_some());
    }

    #[test]
    fn bg07_bg04_and_r2_light_pad_sub_a11y_and_fallback_sliders() {
        let lighting = LightingConfig {
            key_light_intensity: 4.2,
            key_light_color: crate::KEY_LIGHT_COLOR_SWATCHES[4],
            ..LightingConfig::default()
        };
        let display = Viewport3DDisplaySettings {
            roughness_override: Some(0.3),
            ..Viewport3DDisplaySettings::default()
        };

        let desc = LightDirectionPad3DDesc::from_lighting(&lighting, &display);
        assert!((desc.key_light_intensity - 4.2).abs() < 1e-5);
        assert!(desc.roughness_overridden);
        assert!(!desc.metallic_overridden);

        // 保留 1..=13 偏移并校验新增 14..=25 偏移双向映射。
        let base = 6000_u64;
        assert_eq!(LightDirectionPadPart::HemispherePad.sub_id_offset(), 1);
        assert_eq!(
            LightDirectionPadPart::WireframeSwatch(5).sub_id_offset(),
            13
        );
        for part in [
            LightDirectionPadPart::ClearRoughness,
            LightDirectionPadPart::ClearMetallic,
            LightDirectionPadPart::ResetLighting,
            LightDirectionPadPart::ResetMaterial,
            LightDirectionPadPart::AzimuthTrack,
            LightDirectionPadPart::ElevationTrack,
            LightDirectionPadPart::KeyLightIntensityTrack,
            LightDirectionPadPart::KeyLightColorSwatch(0),
            LightDirectionPadPart::KeyLightColorSwatch(4),
        ] {
            assert_eq!(
                LightDirectionPadPart::from_hit_node(base, part.hit_node(base)),
                Some(part)
            );
        }

        // Azimuth/Elevation 双滑块降级往返。
        let dir = crate::azimuth_elevation_deg_to_light_dir(45.0, 60.0);
        let (az, el) = crate::light_dir_to_azimuth_elevation_deg(dir);
        assert!((az - 45.0).abs() < 1e-3);
        assert!((el - 60.0).abs() < 1e-3);

        let rect = Rect::new(0.0, 0.0, 280.0, desc.preferred_height());
        let layout = compute_light_pad_layout(rect, &desc);
        assert!(
            desc.slider_desc_for_part(LightDirectionPadPart::AzimuthTrack, layout.azimuth_track)
                .is_some()
        );
        assert!(
            desc.color_swatch_desc_for_part(
                LightDirectionPadPart::KeyLightColorSwatch(4),
                layout.key_light_color_swatches[4],
            )
            .is_some()
        );

        // sub_a11y 必须覆盖半球板、滑条、色板与按钮。
        let out = emit_light_direction_pad_3d(base, rect, &desc, ControlState::default());
        assert!(out.sub_a11y.len() >= 20);
        assert!(
            out.sub_a11y
                .iter()
                .any(|(id, _)| *id == LightDirectionPadPart::HemispherePad.hit_node(base))
        );

        // 本地化标签结构体与导航偏好保留。
        let nav_default = Viewport3DNavigationConfig::default();
        let nav_custom = Viewport3DNavigationConfig {
            invert_y: true,
            orbit_sensitivity: 0.015,
            ..nav_default
        };
        let preserved =
            nav_custom.with_preset_preserving_preferences(Viewport3DNavigationPreset::Blender);
        assert!(preserved.invert_y);
        assert!((preserved.orbit_sensitivity - 0.015).abs() < 1e-6);
        assert!(
            !crate::Viewport3DNavigationLabels::default()
                .invert_y
                .is_empty()
        );
    }

    #[test]
    fn high_frequency_noop_property_updates_suppress_redundant_rebuilds_and_undo_churn() {
        let mut state = Viewport3DState::new(ViewportId::new(901));
        assert_eq!(state.state_revision(), 0);
        assert!(state.dirty_mask().is_empty());

        // 1. 首次有效设置应返回 true、累加对应脏域并入 Undo 栈。
        assert!(state.apply_event(&Viewport3DEvent::SetKeyLightIntensity(4.5)));
        let rev_after_intensity = state.state_revision();
        assert_eq!(rev_after_intensity, 1);
        assert_eq!(
            state.take_dirty_mask(),
            crate::Viewport3DDirtyMask::LIGHTING
        );
        assert_eq!(state.undo_len(), 1);

        // 相同值或容差内微抖动必须被去重抑制，不触发重绘也不污染 Undo 栈。
        assert!(!state.apply_event(&Viewport3DEvent::SetKeyLightIntensity(4.5)));
        assert!(!state.apply_event(&Viewport3DEvent::SetKeyLightIntensity(4.5 + 1e-7)));
        assert_eq!(state.state_revision(), rev_after_intensity);
        assert!(state.dirty_mask().is_empty());
        assert_eq!(state.undo_len(), 1);

        // 夹紧边界重复拖曳：首次越界生效，后续继续越界拖曳必须返回 false。
        assert!(state.apply_event(&Viewport3DEvent::SetExposure(99.0)));
        assert_eq!(
            state.take_dirty_mask(),
            crate::Viewport3DDirtyMask::LIGHTING
        );
        let rev_clamped = state.state_revision();
        assert!(!state.apply_event(&Viewport3DEvent::SetExposure(120.0)));
        assert!(!state.apply_event(&Viewport3DEvent::SetExposure(LIGHT_PAD_MAX_EXPOSURE)));
        assert_eq!(state.state_revision(), rev_clamped);
        assert!(state.dirty_mask().is_empty());

        // 光照方向归一化后相同应去重。
        assert!(state.apply_event(&Viewport3DEvent::SetKeyLightDir([0.0, 3.0, 4.0])));
        let rev_dir = state.state_revision();
        assert!(!state.apply_event(&Viewport3DEvent::SetKeyLightDir([0.0, 6.0, 8.0])));
        assert_eq!(state.state_revision(), rev_dir);

        // 环境光强度/旋转、颜色、材质覆盖与线框不透明度均满足无变化去重。
        assert!(state.apply_event(&Viewport3DEvent::SetKeyLightColor([1.0, 0.8, 0.6])));
        assert!(!state.apply_event(&Viewport3DEvent::SetKeyLightColor([1.5, 0.8, 0.6])));

        assert!(state.apply_event(&Viewport3DEvent::SetEnvironmentIntensity(1.25)));
        assert!(!state.apply_event(&Viewport3DEvent::SetEnvironmentIntensity(1.25)));

        assert!(state.apply_event(&Viewport3DEvent::SetEnvironmentRotation(1.0)));
        assert!(!state.apply_event(&Viewport3DEvent::SetEnvironmentRotation(
            1.0 + core::f32::consts::TAU
        )));

        assert!(state.apply_event(&Viewport3DEvent::SetRoughness(0.35)));
        assert_eq!(
            state.take_dirty_mask(),
            crate::Viewport3DDirtyMask::LIGHTING.union(crate::Viewport3DDirtyMask::DISPLAY)
        );
        assert!(!state.apply_event(&Viewport3DEvent::SetRoughness(0.35)));

        assert!(state.apply_event(&Viewport3DEvent::SetMetallic(0.8)));
        assert!(!state.apply_event(&Viewport3DEvent::SetMetallic(0.8)));

        assert!(state.apply_event(&Viewport3DEvent::SetWireframeColor([0.2, 0.4, 0.6, 1.0])));
        assert!(!state.apply_event(&Viewport3DEvent::SetWireframeColor([0.2, 0.4, 0.6, 1.0])));

        assert!(state.apply_event(&Viewport3DEvent::SetWireframeOpacity(0.5)));
        assert!(!state.apply_event(&Viewport3DEvent::SetWireframeOpacity(0.5)));
        assert_eq!(state.take_dirty_mask(), crate::Viewport3DDirtyMask::DISPLAY);

        // 相机姿态与导航配置重复应用去重。
        let pose = Viewport3DEvent::SetCameraPose {
            yaw: 0.75,
            pitch: 0.25,
            distance: 6.0,
            target: [1.0, 2.0, 3.0],
            fov_y_rad: 0.9,
        };
        assert!(state.apply_event(&pose));
        assert_eq!(state.take_dirty_mask(), crate::Viewport3DDirtyMask::CAMERA);
        let rev_pose = state.state_revision();
        assert!(!state.apply_event(&pose));
        assert_eq!(state.state_revision(), rev_pose);
        assert!(state.dirty_mask().is_empty());

        let nav = state.navigation;
        assert!(!state.apply_event(&Viewport3DEvent::SetNavigationConfig(nav)));
        let nav_changed = Viewport3DNavigationConfig {
            invert_y: !nav.invert_y,
            ..nav
        };
        assert!(state.apply_event(&Viewport3DEvent::SetNavigationConfig(nav_changed)));
        assert_eq!(
            state.take_dirty_mask(),
            crate::Viewport3DDirtyMask::NAVIGATION
        );

        // ResetCamera 重复调用在已处于默认姿态时应返回 false。
        assert!(state.apply_event(&Viewport3DEvent::ResetCamera));
        assert_eq!(state.take_dirty_mask(), crate::Viewport3DDirtyMask::CAMERA);
        assert!(!state.apply_event(&Viewport3DEvent::ResetCamera));

        // 相机检视器开关标记 HUD 域脏。
        assert!(state.apply_event(&Viewport3DEvent::ToggleCameraInspector));
        assert_eq!(state.take_dirty_mask(), crate::Viewport3DDirtyMask::HUD);

        // Undo 正确恢复并标记全量脏域。
        assert!(state.undo());
        assert_eq!(state.take_dirty_mask(), crate::Viewport3DDirtyMask::ALL);
    }

    #[test]
    fn controller_zero_alloc_dispatch_matches_translate_and_marks_hud_dirty() {
        let vp_id = ViewportId::new(902);
        let base_node = 42_000_u64;
        let mut ctrl_a = Viewport3DController::new(vp_id, base_node);
        let mut ctrl_b = Viewport3DController::new(vp_id, base_node);
        let mut state = Viewport3DState::new(vp_id);
        let mut ctx_a = AppContext::new(Vec2::new(1280.0, 720.0));
        let mut ctx_b = AppContext::new(Vec2::new(1280.0, 720.0));

        // 验证 dispatch_app_event 与 translate_app_event 在拖拽序列上逐事件完全一致。
        let sequence = [
            AppEvent::PointerDown {
                pos: Vec2::new(100.0, 100.0),
                target: Some(base_node),
                button: PointerButton::Left,
                click_count: 1,
            },
            AppEvent::PointerMove {
                pos: Vec2::new(124.0, 112.0),
                hovered: Some(base_node),
            },
            AppEvent::PointerMove {
                pos: Vec2::new(140.0, 118.0),
                hovered: Some(base_node),
            },
            AppEvent::PointerUp {
                pos: Vec2::new(140.0, 118.0),
                target: Some(base_node),
                button: PointerButton::Left,
            },
        ];

        for ev in &sequence {
            let via_vec = ctrl_a.translate_app_event(ev, &state, &mut ctx_a);
            let mut via_dispatch = Vec::new();
            ctrl_b.dispatch_app_event(ev, &state, &mut ctx_b, |out_ev| {
                via_dispatch.push(out_ev);
            });
            assert_eq!(via_vec, via_dispatch);
        }

        // 验证 handle_app_event 在点击统计叠层折叠按钮时正确标记 HUD 脏域。
        let _ = state.take_dirty_mask();
        let mut ctrl = Viewport3DController::new(vp_id, base_node);
        let mut ctx = AppContext::new(Vec2::new(1280.0, 720.0));
        let stats_toggle = AppEvent::Click {
            node: base_node.wrapping_add(VIEWPORT_3D_STATS_TOGGLE_SUB_OFFSET),
            pos: Vec2::new(10.0, 10.0),
            count: 1,
        };
        assert!(ctrl.handle_app_event(&stats_toggle, &mut state, &mut ctx));
        assert!(state.stats_collapsed);
        assert!(
            state
                .take_dirty_mask()
                .contains(crate::Viewport3DDirtyMask::HUD)
        );
    }

    #[test]
    fn cached_layout_hud_and_inspector_helpers_match_full_recompute_identically() {
        let host_rect = Rect::new(0.0, 0.0, 1280.0, 720.0);
        let camera = OrbitCamera::default();

        // 1. Scale bar: 复用 metrics 推导外框矩形与直接调用 scale_bar_rect 完全一致。
        let scale_desc = Viewport3DScaleBarDesc::new(camera);
        let metrics = scale_desc.metrics(host_rect);
        assert_eq!(
            scale_desc.scale_bar_rect_for_metrics(host_rect, &metrics),
            scale_desc.scale_bar_rect(host_rect)
        );

        // 2. Toolbar: 复用 pill_rect 推导按钮矩形与 button_rects 完全一致。
        let tb_desc = Viewport3DToolbarDesc::new();
        let pill = tb_desc.toolbar_rect(host_rect);
        assert_eq!(
            Viewport3DToolbarDesc::button_rects_in_pill(pill),
            tb_desc.button_rects(host_rect)
        );

        // 3. Stats overlay: 复用展开态与外框矩形与原接口完全一致，且单缓冲格式化文本完整无缺。
        let mut stats = Viewport3DStatsData::new();
        stats.vertex_count = 12_345;
        stats.triangle_count = 4_567;
        stats.bounds_size = [2.0, 3.5, 4.25];
        let extra = [("Mode", "PBR")];
        let stats_desc = Viewport3DStatsOverlayDesc::new(stats).with_extra_rows(&extra);
        let expanded = stats_desc.is_expanded(host_rect);
        let outer = stats_desc.overlay_rect_for_expanded(host_rect, expanded);
        assert_eq!(outer, stats_desc.overlay_rect(host_rect));
        assert_eq!(
            Viewport3DStatsOverlayDesc::toggle_rect_for_layout(outer, expanded),
            stats_desc.toggle_rect(host_rect)
        );
        let mut shaped_texts = Vec::new();
        let _ = crate::emit_viewport_3d_stats_overlay_with_shaper(
            777,
            host_rect,
            &stats_desc,
            ControlState::default(),
            |text, _, _| {
                shaped_texts.push(text.to_owned());
                Vec::new()
            },
        );
        let expected_lines = stats_desc.all_formatted_lines();
        assert_eq!(shaped_texts.len(), 1 + expected_lines.len());
        assert_eq!(shaped_texts[0], format!("{} -", stats_desc.labels.badge));
        assert_eq!(&shaped_texts[1..], expected_lines.as_slice());

        // 4. Camera inspector: 复用预计算布局映射拖曳事件与完整重算完全一致。
        let insp_rect = Rect::new(20.0, 20.0, CAMERA_INSPECTOR_DEFAULT_WIDTH, 420.0);
        let insp_layout = compute_camera_inspector_layout(insp_rect);
        let yaw_rect = insp_layout.rect_for_part(CameraInspectorPart::YawTrack);
        let sample_pos = Vec2::new(
            yaw_rect.origin.x + yaw_rect.width() * 0.72,
            yaw_rect.center().y,
        );
        assert_eq!(
            crate::camera_inspector_drag_event_with_layout(
                CameraInspectorPart::YawTrack,
                sample_pos,
                &insp_layout,
                &camera,
                crate::CAMERA_INSPECTOR_DEFAULT_TARGET_RANGE,
            ),
            camera_inspector_drag_event(
                CameraInspectorPart::YawTrack,
                sample_pos,
                insp_rect,
                &camera
            )
        );

        // 5. Light direction pad: 复用预计算布局映射拖曳事件与完整重算完全一致。
        let lighting = LightingConfig::default();
        let display = Viewport3DDisplaySettings::default();
        let light_desc = LightDirectionPad3DDesc::from_lighting(&lighting, &display);
        let light_rect = Rect::new(10.0, 10.0, 280.0, light_desc.preferred_height());
        let light_layout = compute_light_pad_layout(light_rect, &light_desc);
        let exp_rect = light_layout.exposure_track;
        let exp_pos = Vec2::new(
            exp_rect.origin.x + exp_rect.width() * 0.65,
            exp_rect.center().y,
        );
        assert_eq!(
            crate::light_pad_event_for_part_with_layout(
                LightDirectionPadPart::ExposureTrack,
                exp_pos,
                &light_layout,
                &light_desc,
            ),
            crate::light_pad_event_for_part(
                LightDirectionPadPart::ExposureTrack,
                exp_pos,
                light_rect,
                &light_desc,
            )
        );
    }

    #[test]
    fn debug_inspector_panel_emits_primitives_and_handles_dropdown_layers_and_reload_hits() {
        let mut panel = crate::Viewport3DDebugInspectorPanel::new()
            .with_buffer_options(vec![
                crate::DebugBufferOption::beauty(),
                crate::DebugBufferOption {
                    id: "prepass::depth::0".to_owned(),
                    label: "Depth (depth_buf)".to_owned(),
                    pass_name: Some("prepass".to_owned()),
                    canvas_name: Some("depth_buf".to_owned()),
                    remap_label: "Linear Depth".to_owned(),
                    array_layer: 0,
                    array_layers: 1,
                    inspectable: true,
                },
            ])
            .with_reload_badge(crate::ShaderReloadBadgeState::Error {
                shader_id: "toon_fs".to_owned(),
                summary: "unexpected token".to_owned(),
                location: Some("toon.frag.slang:18".to_owned()),
                retained_version: 2,
                total_failed: 1,
            });

        let rect = Rect::new(0.0, 0.0, crate::DEBUG_INSPECTOR_DEFAULT_WIDTH, 320.0);
        let base_id = 9000_u64;
        let out = panel.emit(base_id, rect, ControlState::default());
        assert!(!out.primitives.is_empty());
        assert!(out.hit.is_some());
        assert!(!out.sub_hits.is_empty());
        assert_eq!(out.surfaces.len(), 1);
        assert!(panel.reload_badge.diagnostic_line().is_some());

        // 展开下拉菜单并选中 Depth 缓冲。
        let open_act = panel.handle_hit(
            base_id,
            crate::DebugInspectorPart::DropdownTrigger.hit_node(base_id),
        );
        assert_eq!(
            open_act,
            Some(crate::DebugInspectorAction::ToggleDropdown { open: true })
        );
        assert!(panel.dropdown_open);

        let select_act = panel.handle_hit(
            base_id,
            crate::DebugInspectorPart::DropdownOption(1).hit_node(base_id),
        );
        assert_eq!(
            select_act,
            Some(crate::DebugInspectorAction::SelectBuffer { index: 1 })
        );
        assert!(!panel.dropdown_open);
        assert_eq!(panel.selected_buffer_index, 1);

        // 切换 Layer 0 开关后再点击 All 恢复全显。
        let toggle_act = panel.handle_hit(
            base_id,
            crate::DebugInspectorPart::LayerToggle(0).hit_node(base_id),
        );
        assert!(matches!(
            toggle_act,
            Some(crate::DebugInspectorAction::ToggleLayerBit { bit_index: 0, .. })
        ));
        assert_ne!(
            panel.layer_visibility_mask,
            unbound_3d_core::RenderLayerMask::ALL
        );

        let all_act = panel.handle_hit(
            base_id,
            crate::DebugInspectorPart::LayerAllButton.hit_node(base_id),
        );
        assert_eq!(all_act, Some(crate::DebugInspectorAction::ShowAllLayers));
        assert_eq!(
            panel.layer_visibility_mask,
            unbound_3d_core::RenderLayerMask::ALL
        );

        // 触发抓图与热重载按钮。
        assert_eq!(
            panel.handle_hit(
                base_id,
                crate::DebugInspectorPart::CaptureButton.hit_node(base_id)
            ),
            Some(crate::DebugInspectorAction::CaptureSnapshot)
        );
        assert_eq!(
            panel.handle_hit(
                base_id,
                crate::DebugInspectorPart::ReloadButton.hit_node(base_id)
            ),
            Some(crate::DebugInspectorAction::TriggerShaderReload)
        );
    }

    #[cfg(feature = "host-bridge")]
    #[test]
    fn debug_inspector_panel_syncs_and_drives_host_controller() {
        let host = unbound_3d_host::Viewport3DHostController::new(ViewportId::new(21499));
        let mut panel = crate::Viewport3DDebugInspectorPanel::new();
        panel.sync_from_host(&host);
        // 默认策略下至少包含 Beauty 与自动枚举的缓冲条目。
        assert!(!panel.buffer_options.is_empty());
        assert!(panel.buffer_options[0].is_beauty());

        let base_id = 12_000_u64;
        // 切换第 0 层可见性并验证同步写回宿主控制器。
        let _ = panel.handle_hit_with_host(
            base_id,
            crate::DebugInspectorPart::LayerToggle(0).hit_node(base_id),
            &host,
        );
        assert_eq!(
            host.debug_layer_visibility_mask(),
            panel.layer_visibility_mask
        );
        assert_ne!(
            host.debug_layer_visibility_mask(),
            unbound_3d_core::RenderLayerMask::ALL
        );

        // 点击 All 恢复全显。
        let _ = panel.handle_hit_with_host(
            base_id,
            crate::DebugInspectorPart::LayerAllButton.hit_node(base_id),
            &host,
        );
        assert_eq!(
            host.debug_layer_visibility_mask(),
            unbound_3d_core::RenderLayerMask::ALL
        );

        // 验证热重载错误诊断状态映射。
        let fake_err_status = unbound_3d_host::ShaderHotReloadStatus {
            watched_count: 2,
            pending_compilations: 0,
            total_reloads_succeeded: 1,
            total_reloads_failed: 1,
            last_compile_duration_ms: Some(15),
            last_error: Some((
                "toon_fs".to_owned(),
                unbound_3d_host::ShaderReloadErrorSummary {
                    summary: "syntax error near '}'".to_owned(),
                    source_path: None,
                    diagnostics: Vec::new(),
                },
            )),
            entries: vec![unbound_3d_host::ShaderEntryReloadStatus {
                id: "toon_fs".to_owned(),
                source_path: std::path::PathBuf::from("toon.frag.slang"),
                version: 3,
                compiling: false,
                last_compile_duration_ms: Some(15),
                last_error: None,
                tracked_dependency_count: 2,
            }],
        };
        let badge = crate::badge_from_reload_status(&fake_err_status);
        assert!(matches!(
            badge,
            crate::ShaderReloadBadgeState::Error {
                retained_version: 3,
                ..
            }
        ));
        assert!(
            badge
                .diagnostic_line()
                .is_some_and(|line| line.contains("syntax error"))
        );
    }
}
