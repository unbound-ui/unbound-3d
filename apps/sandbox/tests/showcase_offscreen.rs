use unbound_3d_core::{DebugShadingMode, UpAxis};
use unbound_3d_sandbox::scenes::GeometryPreset;
use unbound_3d_sandbox::{ActiveView, SHOWCASE_VIEWPORT_ID, ShowcaseApp};
use unbound_3d_ui::{GizmoAxis, OrientationGizmo3DDesc, project_gizmo_axes};
use unbound_app::prelude::{
    AppKey, DirtyFlags, Modifiers, OffscreenInitError, OffscreenTestHarness, PointerButton, Rect,
    RgbaImage,
};

fn gpu_test_is_explicitly_requested() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

fn init_showcase_harness() -> Option<OffscreenTestHarness<ShowcaseApp>> {
    match OffscreenTestHarness::try_new(ShowcaseApp::new(), 1120, 720) {
        Ok(harness) => Some(harness),
        Err(OffscreenInitError::NoVulkanDevice(reason)) => {
            if gpu_test_is_explicitly_requested() {
                panic!(
                    "UNBOUND_TEST_GPU is set but OffscreenTestHarness::try_new returned NoVulkanDevice: {reason}"
                );
            }
            eprintln!("[showcase_offscreen] skipping L3 test (no Vulkan device): {reason}");
            None
        }
        Err(err) => panic!("OffscreenTestHarness::try_new failed: {err}"),
    }
}

fn render_until_showcase_ready(
    harness: &mut OffscreenTestHarness<ShowcaseApp>,
) -> (RgbaImage, Rect) {
    let mut latest = None;
    for _ in 0..8 {
        let frame = harness
            .render_frame(1.0 / 60.0)
            .expect("showcase offscreen render_frame should succeed");
        latest = Some(frame);
        let has_slot = harness
            .runtime()
            .viewport_slot(SHOWCASE_VIEWPORT_ID)
            .is_some();
        let vp_rect = harness.runtime().state().last_viewport_rect.get();
        if has_slot && vp_rect.width() > 64.0 && vp_rect.height() > 64.0 {
            break;
        }
        harness.runtime_mut().invalidate();
    }
    let frame = latest.expect("at least one rendered showcase frame");
    let vp_rect = harness.runtime().state().last_viewport_rect.get();
    assert!(
        vp_rect.width() > 100.0 && vp_rect.height() > 100.0,
        "expected non-degenerate viewport rect, got {vp_rect:?}"
    );
    (frame, vp_rect)
}

fn center_sample_rect(vp_rect: Rect) -> Rect {
    let inset_x = (vp_rect.width() * 0.22).max(24.0);
    let inset_y = (vp_rect.height() * 0.20).max(24.0);
    Rect::new(
        vp_rect.origin.x + inset_x,
        vp_rect.origin.y + inset_y,
        (vp_rect.width() - inset_x * 2.0).max(64.0),
        (vp_rect.height() - inset_y * 2.0).max(64.0),
    )
}

#[test]
fn showcase_full_stack_ui_and_3d_composite_and_zero_fps_sleep() {
    let Some(mut harness) = init_showcase_harness() else {
        return;
    };

    let (frame, vp_rect) = render_until_showcase_ready(&mut harness);
    assert!(
        harness
            .runtime()
            .viewport_slot(SHOWCASE_VIEWPORT_ID)
            .is_some(),
        "showcase 3D viewport bindless slot must be committed"
    );

    let diag = harness.runtime().app().host().diagnostics();
    assert!(diag.attach_count >= 1, "expected at least one on_attach");
    assert!(
        diag.rendered_frames >= 1,
        "expected at least one rendered 3D frame"
    );
    assert!(
        diag.last_vram_bytes > 0,
        "expected positive reported GPU VRAM usage"
    );

    let sample = center_sample_rect(vp_rect);
    assert!(
        !frame.region_is_uniform(sample),
        "3D viewport interior must render non-uniform PBR pixels"
    );
    assert!(
        frame.region_variance(sample) > 10.0,
        "expected rich PBR pixel variance in showcase viewport"
    );

    assert!(harness.runtime().state().is_idle());
    let idle_dirty = harness.runtime_mut().tick(1.0 / 60.0);
    assert_eq!(
        idle_dirty,
        DirtyFlags::NONE,
        "idle showcase must obey 0-FPS sleep contract"
    );

    let phase_before = harness.runtime().state().anim_phase;
    harness.runtime_mut().state_mut().animate_vertices = true;
    let active_dirty = harness.runtime_mut().tick(0.1);
    assert_ne!(active_dirty, DirtyFlags::NONE);
    assert!(harness.runtime().state().anim_phase > phase_before);

    harness.runtime_mut().state_mut().animate_vertices = false;
    let sleep_again = harness.runtime_mut().tick(1.0 / 60.0);
    assert_eq!(sleep_again, DirtyFlags::NONE);
}

#[test]
fn showcase_shading_mode_switch_and_gizmo_click_produce_pixel_diffs() {
    let Some(mut harness) = init_showcase_harness() else {
        return;
    };

    let (solid_frame, vp_rect) = render_until_showcase_ready(&mut harness);
    let sample = center_sample_rect(vp_rect);

    {
        let host = harness.runtime().app().host().clone();
        let state = harness.runtime_mut().state_mut();
        state.viewport.shading_mode = DebugShadingMode::Normals;
        state.sync_all_to_host(&host);
        harness.runtime_mut().invalidate();
    }
    let _ = harness.render_frame(1.0 / 60.0).expect("sync normals");
    harness.runtime_mut().invalidate();
    let normals_frame = harness.render_frame(1.0 / 60.0).expect("render normals");

    let mode_diff = solid_frame.diff_region_ratio(&normals_frame, sample, 8);
    let mode_max_delta = solid_frame.diff_region_max_delta(&normals_frame, sample);
    assert!(
        mode_diff > 0.05 && mode_max_delta > 20,
        "Normals mode must differ visually from SolidLit (ratio={mode_diff:.4}, max_delta={mode_max_delta})"
    );

    {
        let host = harness.runtime().app().host().clone();
        let state = harness.runtime_mut().state_mut();
        state.viewport.shading_mode = DebugShadingMode::SolidLit;
        state.sync_all_to_host(&host);
        harness.runtime_mut().invalidate();
    }
    let _ = harness.render_frame(1.0 / 60.0).expect("restore solid");
    harness.runtime_mut().invalidate();
    let before_gizmo = harness
        .render_frame(1.0 / 60.0)
        .expect("render before gizmo");

    let camera_before = harness.runtime().state().viewport.camera;
    let gizmo_host = Rect::new(
        vp_rect.origin.x,
        vp_rect.origin.y + 32.0,
        vp_rect.width(),
        (vp_rect.height() - 32.0).max(1.0),
    );
    let gizmo_rect = OrientationGizmo3DDesc::new(camera_before).gizmo_rect(gizmo_host);
    assert!(
        gizmo_rect.origin.y >= 32.0,
        "OrientationGizmo3D must clear transparent title bar (origin.y={:.1})",
        gizmo_rect.origin.y
    );
    let projected = project_gizmo_axes(gizmo_rect, &camera_before);
    let pos_x = projected
        .iter()
        .find(|axis| axis.axis == GizmoAxis::PosX)
        .expect("PosX gizmo axis");

    let click_pos = pos_x.screen_pos;
    harness.runtime_mut().pointer_move(click_pos);
    harness
        .runtime_mut()
        .pointer_down(click_pos, PointerButton::Left);
    harness
        .runtime_mut()
        .pointer_up(click_pos, PointerButton::Left);

    assert!(
        harness.runtime().state().viewport.is_animating(),
        "clicking OrientationGizmo3D axis must start camera preset transition"
    );

    for _ in 0..30 {
        let _ = harness.render_frame(1.0 / 30.0).expect("step gizmo tick");
    }
    let camera_after = harness.runtime().state().viewport.camera;
    assert!(
        (camera_after.orbit_yaw - camera_before.orbit_yaw).abs() > 0.05
            || (camera_after.orbit_pitch - camera_before.orbit_pitch).abs() > 0.05,
        "Gizmo click + Tick transition must move orbit camera"
    );

    harness.runtime_mut().invalidate();
    let after_gizmo = harness
        .render_frame(1.0 / 60.0)
        .expect("render after gizmo");
    let gizmo_diff = before_gizmo.diff_region_ratio(&after_gizmo, sample, 8);
    assert!(
        gizmo_diff > 0.02,
        "camera transition after Gizmo click must change viewport pixels (ratio={gizmo_diff:.4})"
    );
}

#[test]
fn showcase_device_lost_recovery_preserves_scene_pixels_and_reattaches() {
    let Some(mut harness) = init_showcase_harness() else {
        return;
    };

    {
        let host = harness.runtime().app().host().clone();
        let state = harness.runtime_mut().state_mut();
        state.set_up_axis(UpAxis::ZUp, &host);
        state.load_preset(GeometryPreset::BeveledCube, &host);
        harness.runtime_mut().invalidate();
    }
    let (before_recovery, vp_rect) = render_until_showcase_ready(&mut harness);
    let sample = center_sample_rect(vp_rect);
    let attach_before = harness.runtime().app().host().diagnostics().attach_count;

    harness
        .simulate_device_lost_recovery()
        .expect("showcase DeviceLost recovery should succeed");

    let diag_after = harness.runtime().app().host().diagnostics();
    assert!(
        diag_after.attach_count > attach_before,
        "DeviceLost recovery must re-attach viewport pass via factory"
    );
    assert!(
        diag_after.last_vram_bytes > 0,
        "recovered viewport pass must report positive VRAM"
    );

    let (after_recovery, _) = render_until_showcase_ready(&mut harness);
    let diff_ratio = before_recovery.diff_region_ratio(&after_recovery, sample, 10);
    assert!(
        diff_ratio < 0.05,
        "post-DeviceLost showcase frame must match pre-recovery scene (diff_ratio={diff_ratio:.4})"
    );
}

#[test]
fn showcase_title_bar_and_settings_center_roundtrip() {
    let Some(mut harness) = init_showcase_harness() else {
        return;
    };

    let (viewport_frame, vp_rect) = render_until_showcase_ready(&mut harness);
    assert!(
        vp_rect.origin.y.abs() < 0.5,
        "3D viewport must extend full-bleed behind transparent title bar (origin.y={:.1})",
        vp_rect.origin.y
    );
    assert_eq!(harness.runtime().state().active_view, ActiveView::Viewport);

    let ctrl_comma = Modifiers {
        ctrl: true,
        ..Modifiers::default()
    };
    let _ = harness
        .runtime_mut()
        .key(AppKey::Character(','), true, ctrl_comma);
    harness.runtime_mut().invalidate();
    assert_eq!(harness.runtime().state().active_view, ActiveView::Settings);

    let settings_frame = harness
        .render_frame(1.0 / 60.0)
        .expect("render settings center frame");
    let full_diff = viewport_frame.diff_region_ratio(&settings_frame, vp_rect, 10);
    assert!(
        full_diff > 0.15,
        "settings center should replace viewport surface with declarative settings UI (diff={full_diff:.4})"
    );

    let _ = harness
        .runtime_mut()
        .key(AppKey::Escape, true, Modifiers::default());
    harness.runtime_mut().invalidate();
    assert_eq!(harness.runtime().state().active_view, ActiveView::Viewport);
    let _ = harness
        .render_frame(1.0 / 60.0)
        .expect("render viewport after returning from settings");
    assert_eq!(
        harness.runtime().dirty(),
        unbound_app::prelude::DirtyFlags::NONE,
        "returning from settings to idle 3D viewport must preserve 0-FPS sleep"
    );
}
