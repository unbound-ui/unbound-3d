//! `unbound-3d-ui` 可选 `host-bridge` 特性纯 CPU 无头确定性与极端边界集成测试。
#![cfg(feature = "host-bridge")]

use unbound_3d_core::{
    CameraProjection, DebugShadingMode, EnvironmentSource, LightingConfig, UpAxis,
};
use unbound_3d_host::{
    HostSceneSnapshot, MAX_HOST_RENDER_SCALE, MAX_HOST_VIEWPORT_DIMENSION, MIN_HOST_RENDER_SCALE,
    Viewport3DHostController,
};
use unbound_3d_ui::host_bridge::{
    MAX_BRIDGE_WHEEL_DELTA, Viewport3DStateHostExt, compute_bridge_viewport_extent,
    is_valid_viewport_rect, map_pointer_to_physical_pixels, map_pointer_to_viewport_uv,
    sanitize_wheel_delta, sync_state_to_host_controller,
};
use unbound_3d_ui::{
    GizmoAxis, Viewport3DController, Viewport3DEvent, Viewport3DState, Viewport3DToolbarAction,
    ViewportId,
};
use unbound_app::{AppContext, AppEvent, AppKey, Modifiers};
use unbound_input::PointerButton;
use unbound_math::{Rect, Vec2};

fn assert_vec3_bits_eq(a: [f32; 3], b: [f32; 3], label: &str) {
    for i in 0..3 {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "{label}[{i}] bit mismatch");
    }
}

fn assert_vec4_bits_eq(a: [f32; 4], b: [f32; 4], label: &str) {
    for i in 0..4 {
        assert_eq!(a[i].to_bits(), b[i].to_bits(), "{label}[{i}] bit mismatch");
    }
}

fn assert_host_snapshots_bit_eq(a: &HostSceneSnapshot, b: &HostSceneSnapshot) {
    assert_eq!(a.debug_mode, b.debug_mode);
    assert_eq!(a.up_axis, b.up_axis);
    assert_eq!(a.show_ground_grid, b.show_ground_grid);
    assert_eq!(a.show_aabb_bounds, b.show_aabb_bounds);
    assert_eq!(a.matcap_texture_id, b.matcap_texture_id);
    assert_eq!(a.ground_elevation.to_bits(), b.ground_elevation.to_bits());
    assert_vec4_bits_eq(a.clear_color, b.clear_color, "clear_color");
    assert_vec4_bits_eq(a.wireframe_color, b.wireframe_color, "wireframe_color");
    assert_eq!(a.wireframe_opacity.to_bits(), b.wireframe_opacity.to_bits());
    assert_eq!(
        a.roughness_override.map(f32::to_bits),
        b.roughness_override.map(f32::to_bits)
    );
    assert_eq!(
        a.metallic_override.map(f32::to_bits),
        b.metallic_override.map(f32::to_bits)
    );
    assert_eq!(
        a.render_scale_override.map(f32::to_bits),
        b.render_scale_override.map(f32::to_bits)
    );
    assert_vec3_bits_eq(
        a.lighting.key_light_direction,
        b.lighting.key_light_direction,
        "key_light_direction",
    );
    assert_vec3_bits_eq(
        a.lighting.key_light_color,
        b.lighting.key_light_color,
        "key_light_color",
    );
    assert_eq!(
        a.lighting.key_light_intensity.to_bits(),
        b.lighting.key_light_intensity.to_bits()
    );
    assert_eq!(a.lighting.exposure.to_bits(), b.lighting.exposure.to_bits());
    let ca = a.camera_override.expect("camera_override a");
    let cb = b.camera_override.expect("camera_override b");
    assert_vec3_bits_eq(ca.position, cb.position, "camera.position");
    assert_vec3_bits_eq(ca.target, cb.target, "camera.target");
    assert_vec3_bits_eq(ca.up, cb.up, "camera.up");
    assert_eq!(ca.near.to_bits(), cb.near.to_bits());
    assert_eq!(ca.far.to_bits(), cb.far.to_bits());
    match (ca.projection, cb.projection) {
        (
            CameraProjection::Perspective { fov_y_rad: fa },
            CameraProjection::Perspective { fov_y_rad: fb },
        ) => assert_eq!(fa.to_bits(), fb.to_bits()),
        (
            CameraProjection::Orthographic { half_height: ha },
            CameraProjection::Orthographic { half_height: hb },
        ) => assert_eq!(ha.to_bits(), hb.to_bits()),
        _ => panic!("camera projection variant mismatch"),
    }
}

#[test]
fn bridge_viewport_dpi_and_pointer_wheel_mapping_handle_extreme_boundaries() {
    let degenerate_rects = [
        Rect::new(0.0, 0.0, 0.0, 0.0),
        Rect::new(0.0, 0.0, 0.0, 400.0),
        Rect::new(0.0, 0.0, 400.0, 0.0),
        Rect::new(0.0, 0.0, -320.0, 240.0),
        Rect::new(f32::NAN, 0.0, 320.0, 240.0),
        Rect::new(0.0, f32::INFINITY, 320.0, 240.0),
        Rect::new(0.0, 0.0, f32::NAN, 240.0),
        Rect::new(0.0, 0.0, 320.0, f32::NEG_INFINITY),
    ];

    for rect in degenerate_rects {
        assert!(!is_valid_viewport_rect(rect));
        assert_eq!(compute_bridge_viewport_extent(rect, 2.0, 1.0), None);
        assert_eq!(
            map_pointer_to_viewport_uv(Vec2::new(10.0, 10.0), rect),
            None
        );
        assert_eq!(
            map_pointer_to_physical_pixels(Vec2::new(10.0, 10.0), rect, 2.0, 1.0),
            None
        );
    }

    let valid_rect = Rect::new(20.0, 40.0, 800.0, 600.0);
    assert!(is_valid_viewport_rect(valid_rect));
    assert_eq!(
        compute_bridge_viewport_extent(valid_rect, 0.0, 1.0),
        Some((800, 600))
    );
    assert_eq!(
        compute_bridge_viewport_extent(valid_rect, -3.0, f32::NAN),
        Some((800, 600))
    );
    assert_eq!(
        compute_bridge_viewport_extent(valid_rect, f32::INFINITY, 0.5),
        Some((400, 300))
    );
    assert_eq!(
        compute_bridge_viewport_extent(Rect::new(0.0, 0.0, 1e20, 1e20), 1e9, 1e9),
        Some((MAX_HOST_VIEWPORT_DIMENSION, MAX_HOST_VIEWPORT_DIMENSION))
    );

    for bad_ptr in [
        Vec2::new(f32::NAN, 100.0),
        Vec2::new(100.0, f32::NAN),
        Vec2::new(f32::INFINITY, 100.0),
        Vec2::new(100.0, f32::NEG_INFINITY),
    ] {
        assert_eq!(map_pointer_to_viewport_uv(bad_ptr, valid_rect), None);
        assert_eq!(
            map_pointer_to_physical_pixels(bad_ptr, valid_rect, 2.0, 1.0),
            None
        );
    }

    // Center & clamped boundary checks with -0.0 normalization.
    let center_uv = map_pointer_to_viewport_uv(Vec2::new(420.0, 340.0), valid_rect).expect("uv");
    assert!((center_uv[0] - 0.5).abs() < 1e-6);
    assert!((center_uv[1] - 0.5).abs() < 1e-6);

    let clamped_min =
        map_pointer_to_viewport_uv(Vec2::new(-500.0, -500.0), valid_rect).expect("clamped min");
    assert_eq!(clamped_min[0].to_bits(), 0);
    assert_eq!(clamped_min[1].to_bits(), 0);

    let clamped_max =
        map_pointer_to_viewport_uv(Vec2::new(5000.0, 5000.0), valid_rect).expect("clamped max");
    assert_eq!(clamped_max, [1.0, 1.0]);

    let phys = map_pointer_to_physical_pixels(Vec2::new(420.0, 340.0), valid_rect, 2.0, 0.5)
        .expect("physical pixels");
    assert_eq!(phys, [400.0, 300.0]);

    // Wheel delta sanitization.
    assert_eq!(
        sanitize_wheel_delta(Vec2::new(f32::NAN, f32::INFINITY), f32::NAN),
        [0.0, 0.0]
    );
    let zero_wheel = sanitize_wheel_delta(Vec2::new(-0.0, -0.0), 0.0);
    assert_eq!(zero_wheel[0].to_bits(), 0);
    assert_eq!(zero_wheel[1].to_bits(), 0);
    assert_eq!(
        sanitize_wheel_delta(Vec2::new(1e9, -1e9), 4.0),
        [MAX_BRIDGE_WHEEL_DELTA, -MAX_BRIDGE_WHEEL_DELTA]
    );
}

#[test]
fn sync_state_to_host_controller_sanitizes_corrupted_state_without_panicking() {
    let vp_id = ViewportId::new(701);
    let host = Viewport3DHostController::new(vp_id);
    let mut state = Viewport3DState::new(vp_id);

    state.active_render_scale = f32::NAN;
    state.display.ground_elevation = f32::INFINITY;
    state.display.clear_color = [f32::NAN, -2.0, 5.0, f32::NEG_INFINITY];
    state.display.wireframe_color = [f32::INFINITY, -0.0, 0.5, f32::NAN];
    state.display.wireframe_opacity = f32::NAN;
    state.display.roughness_override = Some(f32::INFINITY);
    state.display.metallic_override = Some(f32::NAN);
    state.lighting = LightingConfig {
        key_light_direction: [f32::NAN, 0.0, 0.0],
        key_light_color: [f32::INFINITY, -1.0, 0.5],
        key_light_intensity: f32::NAN,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: f32::INFINITY,
            rotation_rad: f32::NAN,
        },
        exposure: 0.0,
    };

    sync_state_to_host_controller(&state, &host);
    let snap = host.scene_snapshot();
    assert_eq!(snap.render_scale_override, None);
    assert_eq!(snap.ground_elevation.to_bits(), 0);
    assert_vec4_bits_eq(snap.clear_color, [0.0, 0.0, 1.0, 1.0], "clear_color");
    assert!(snap.lighting.exposure.is_finite() && snap.lighting.exposure > 0.0);
    assert!(
        snap.lighting
            .key_light_direction
            .iter()
            .all(|v| v.is_finite())
    );
    assert_eq!(snap.roughness_override, None);
    assert_eq!(snap.metallic_override, None);

    state.active_render_scale = 0.01;
    state.sync_to_host(&host);
    assert_eq!(
        host.scene_snapshot().render_scale_override,
        Some(MIN_HOST_RENDER_SCALE)
    );

    state.active_render_scale = 16.0;
    state.sync_to_host(&host);
    assert_eq!(
        host.scene_snapshot().render_scale_override,
        Some(MAX_HOST_RENDER_SCALE)
    );
}

fn run_bridge_input_sequence(
    vp_id: ViewportId,
    state: &mut Viewport3DState,
    controller: &mut Viewport3DController,
    host: &Viewport3DHostController,
) -> HostSceneSnapshot {
    let node = 9000_u64;
    let viewport_rect = Rect::new(16.0, 24.0, 960.0, 640.0);
    let mut ctx = AppContext::new(Vec2::new(1280.0, 800.0));
    ctx.set_reduced_motion(false);

    for step in 0..240_u32 {
        let dpi = match step % 5 {
            0 => 0.0,
            1 => 1.0,
            2 => 2.0,
            3 => f32::NAN,
            _ => 4.0,
        };
        let _ = compute_bridge_viewport_extent(viewport_rect, dpi, state.active_render_scale);

        let ptr = if step % 17 == 0 {
            Vec2::new(f32::NAN, f32::INFINITY)
        } else {
            Vec2::new(
                100.0 + ((step * 13) % 700) as f32,
                80.0 + ((step * 19) % 480) as f32,
            )
        };
        let _ = map_pointer_to_viewport_uv(ptr, viewport_rect);
        let _ = map_pointer_to_physical_pixels(ptr, viewport_rect, dpi, state.active_render_scale);

        match step % 6 {
            0 => {
                let _ = controller.handle_app_event(
                    &AppEvent::PointerDown {
                        pos: ptr,
                        target: Some(node),
                        button: PointerButton::Left,
                        click_count: 1,
                    },
                    state,
                    &mut ctx,
                );
            }
            1 => {
                let _ = controller.handle_app_event(
                    &AppEvent::PointerMove {
                        pos: Vec2::new(ptr.x + 12.0, ptr.y - 7.0),
                        hovered: Some(node),
                    },
                    state,
                    &mut ctx,
                );
            }
            2 => {
                let _ = controller.handle_app_event(
                    &AppEvent::PointerUp {
                        pos: Vec2::new(ptr.x + 12.0, ptr.y - 7.0),
                        target: Some(node),
                        button: PointerButton::Left,
                    },
                    state,
                    &mut ctx,
                );
            }
            3 => {
                let raw_delta = if step % 18 == 0 {
                    Vec2::new(f32::NAN, f32::INFINITY)
                } else {
                    Vec2::new(0.0, if step % 12 == 0 { -1.5 } else { 1.5 })
                };
                let safe_delta = sanitize_wheel_delta(raw_delta, dpi);
                let _ = controller.handle_app_event(
                    &AppEvent::Wheel {
                        pos: Vec2::new(400.0, 320.0),
                        delta: Vec2::new(safe_delta[0], safe_delta[1]),
                        target: Some(node),
                    },
                    state,
                    &mut ctx,
                );
            }
            4 => {
                let hit = if step % 12 == 4 {
                    Viewport3DToolbarAction::CycleShading.hit_node(node)
                } else {
                    GizmoAxis::PosX.hit_node(node)
                };
                let _ = controller.handle_app_event(
                    &AppEvent::Click {
                        node: hit,
                        pos: Vec2::ZERO,
                        count: 1,
                    },
                    state,
                    &mut ctx,
                );
            }
            _ => {
                let _ = controller.handle_app_event(
                    &AppEvent::Key {
                        key: AppKey::Character('5'),
                        pressed: true,
                        modifiers: Modifiers::default(),
                    },
                    state,
                    &mut ctx,
                );
                let _ = controller.handle_app_event(
                    &AppEvent::Tick { dt: 1.0 / 60.0 },
                    state,
                    &mut ctx,
                );
            }
        }
        state.sync_to_host(host);
    }
    assert_eq!(host.viewport_id(), vp_id);
    host.scene_snapshot()
}

#[test]
fn interleaved_input_routing_and_host_sync_is_bit_exact_across_double_runs_and_reset() {
    let vp_id = ViewportId::new(702);
    let node = 9000_u64;

    let mut state_a = Viewport3DState::new(vp_id).with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    let mut ctrl_a = Viewport3DController::new(vp_id, node);
    let host_a = Viewport3DHostController::new(vp_id);
    let snap_a = run_bridge_input_sequence(vp_id, &mut state_a, &mut ctrl_a, &host_a);

    let mut state_b = Viewport3DState::new(vp_id).with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    let mut ctrl_b = Viewport3DController::new(vp_id, node);
    let host_b = Viewport3DHostController::new(vp_id);
    let snap_b = run_bridge_input_sequence(vp_id, &mut state_b, &mut ctrl_b, &host_b);

    assert_host_snapshots_bit_eq(&snap_a, &snap_b);

    // State reset zero-residual check: reset UI & host, then replay sequence -> bit-identical.
    state_a.apply_event(&Viewport3DEvent::ResetCamera);
    state_a.apply_event(&Viewport3DEvent::SetShadingMode(DebugShadingMode::SolidLit));
    state_a.apply_event(&Viewport3DEvent::SetUpAxis(UpAxis::YUp));
    state_a = Viewport3DState::new(vp_id).with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    ctrl_a = Viewport3DController::new(vp_id, node);
    host_a.reset_scene_state();

    let snap_after_reset = run_bridge_input_sequence(vp_id, &mut state_a, &mut ctrl_a, &host_a);
    assert_host_snapshots_bit_eq(&snap_after_reset, &snap_b);
}
