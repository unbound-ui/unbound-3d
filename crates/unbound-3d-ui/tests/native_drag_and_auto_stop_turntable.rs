//! `Viewport3DController` 原生拖拽闭环与 `Viewport3DState` 主动操控自动停转台回归护栏测试。

use unbound_3d_ui::{
    DebugShadingMode, GizmoAxis, ViewPreset, Viewport3DController, Viewport3DDragMode,
    Viewport3DEvent, Viewport3DGesture, Viewport3DNavigationConfig, Viewport3DNavigationPreset,
    Viewport3DState, ViewportId,
};
use unbound_app::{AppContext, AppEvent, Modifiers};
use unbound_input::PointerButton;
use unbound_math::Vec2;

const VIEWPORT_NODE: u64 = 4_096;
const OTHER_NODE: u64 = 8_192;

fn new_harness(vp_id: u64) -> (Viewport3DController, Viewport3DState, AppContext) {
    let id = ViewportId::new(vp_id);
    let controller = Viewport3DController::new(id, VIEWPORT_NODE);
    let state = Viewport3DState::new(id).with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    let ctx = AppContext::new(Vec2::new(800.0, 600.0));
    (controller, state, ctx)
}

fn target_distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[test]
fn native_drag_left_orbit_full_loop_updates_camera_preserves_inertia_and_restores_scale() {
    let (mut controller, mut state, mut ctx) = new_harness(101);
    let expected_drag_scale = state.navigation.dynamic_render_scale;
    let initial_yaw = state.camera.orbit_yaw;
    let initial_pitch = state.camera.orbit_pitch;

    // 1. PointerDown 建立捕获并进入拖拽态。
    let down = AppEvent::PointerDown {
        pos: Vec2::new(100.0, 100.0),
        target: Some(VIEWPORT_NODE),
        button: PointerButton::Left,
        click_count: 1,
    };
    assert!(controller.handle_app_event(&down, &mut state, &mut ctx));
    assert!(state.is_interacting);
    assert!((state.active_render_scale - expected_drag_scale).abs() < 1e-6);
    assert_eq!(
        controller.tracker().active_viewport(),
        Some(state.viewport_id)
    );
    assert_eq!(
        controller.tracker().active_button(),
        Some(PointerButton::Left)
    );
    assert_eq!(
        controller.tracker().active_mode(),
        Some(Viewport3DDragMode::Orbit)
    );

    // 2. DragStart 越过 drag_slop 时应产出手势增量而非重复 DragStart。
    let drag_start = AppEvent::DragStart {
        node: VIEWPORT_NODE,
        pos: Vec2::new(112.0, 106.0),
        button: PointerButton::Left,
    };
    let start_events = controller.translate_app_event(&drag_start, &state, &mut ctx);
    assert_eq!(
        start_events,
        vec![Viewport3DEvent::Gesture(Viewport3DGesture::OrbitDelta {
            dx: 12.0,
            dy: 6.0,
        })]
    );
    for ev in &start_events {
        assert!(state.apply_event(ev));
    }
    let yaw_after_start = state.camera.orbit_yaw;
    let pitch_after_start = state.camera.orbit_pitch;
    assert!((yaw_after_start - initial_yaw).abs() > 1e-4);
    assert!((pitch_after_start - initial_pitch).abs() > 1e-4);

    // 3. 持续 Drag 驱动相机旋转并累积轨道惯性角速度。
    let drag = AppEvent::Drag {
        node: VIEWPORT_NODE,
        pos: Vec2::new(140.0, 120.0),
        delta: Vec2::new(28.0, 14.0),
    };
    assert!(controller.handle_app_event(&drag, &mut state, &mut ctx));
    let yaw_after_drag = state.camera.orbit_yaw;
    let pitch_after_drag = state.camera.orbit_pitch;
    assert!((yaw_after_drag - yaw_after_start).abs() > 1e-4);
    assert!((pitch_after_drag - pitch_after_start).abs() > 1e-4);
    assert!(state.angular_velocity[0].abs() > 1e-3);

    // 4. DragEnd 走正常收尾：恢复交互态与 1.0 渲染倍率，保留惯性供后续 Tick 阻尼衰减。
    let drag_end = AppEvent::DragEnd {
        node: VIEWPORT_NODE,
        pos: Vec2::new(140.0, 120.0),
        button: PointerButton::Left,
    };
    assert!(controller.handle_app_event(&drag_end, &mut state, &mut ctx));
    assert!(!state.is_interacting);
    assert!((state.active_render_scale - 1.0).abs() < 1e-6);
    assert_eq!(controller.tracker().active_viewport(), None);
    assert_eq!(controller.tracker().active_button(), None);
    assert_eq!(controller.tracker().active_mode(), None);
    assert!(state.angular_velocity[0].abs() > 1e-3);
    assert!(state.is_animating());

    // 紧随 DragEnd 的重复 PointerUp 必须天然幂等，不得破坏惯性或产生副作用。
    let trailing_up = AppEvent::PointerUp {
        pos: Vec2::new(140.0, 120.0),
        target: Some(VIEWPORT_NODE),
        button: PointerButton::Left,
    };
    assert!(
        controller
            .translate_app_event(&trailing_up, &state, &mut ctx)
            .is_empty()
    );
    assert!(!controller.handle_app_event(&trailing_up, &mut state, &mut ctx));

    // Tick 推进惯性旋转。
    assert!(controller.handle_app_event(&AppEvent::Tick { dt: 0.016 }, &mut state, &mut ctx));
    assert!((state.camera.orbit_yaw - yaw_after_drag).abs() > 1e-4);
}

#[test]
fn native_drag_pan_modes_right_middle_and_shift_left_update_camera_target() {
    let cases = [
        (PointerButton::Right, Modifiers::default()),
        (PointerButton::Middle, Modifiers::default()),
        (
            PointerButton::Left,
            Modifiers {
                shift: true,
                ..Modifiers::default()
            },
        ),
    ];

    for (idx, (button, modifiers)) in cases.into_iter().enumerate() {
        let (mut controller, mut state, mut ctx) = new_harness(200 + idx as u64);
        ctx.modifiers = modifiers;

        let initial_target = state.camera.target;
        let initial_yaw = state.camera.orbit_yaw;
        let initial_pitch = state.camera.orbit_pitch;

        assert!(controller.handle_app_event(
            &AppEvent::PointerDown {
                pos: Vec2::new(200.0, 150.0),
                target: Some(VIEWPORT_NODE),
                button,
                click_count: 1,
            },
            &mut state,
            &mut ctx,
        ));
        assert_eq!(controller.tracker().active_button(), Some(button));
        assert_eq!(
            controller.tracker().active_mode(),
            Some(Viewport3DDragMode::Pan)
        );

        assert!(controller.handle_app_event(
            &AppEvent::DragStart {
                node: VIEWPORT_NODE,
                pos: Vec2::new(210.0, 155.0),
                button,
            },
            &mut state,
            &mut ctx,
        ));
        assert!(controller.handle_app_event(
            &AppEvent::Drag {
                node: VIEWPORT_NODE,
                pos: Vec2::new(240.0, 175.0),
                delta: Vec2::new(30.0, 20.0),
            },
            &mut state,
            &mut ctx,
        ));
        assert!(controller.handle_app_event(
            &AppEvent::DragEnd {
                node: VIEWPORT_NODE,
                pos: Vec2::new(240.0, 175.0),
                button,
            },
            &mut state,
            &mut ctx,
        ));

        assert!(target_distance(state.camera.target, initial_target) > 1e-4);
        assert!((state.camera.orbit_yaw - initial_yaw).abs() < 1e-6);
        assert!((state.camera.orbit_pitch - initial_pitch).abs() < 1e-6);
        assert!(!state.is_interacting);
        assert!((state.active_render_scale - 1.0).abs() < 1e-6);
        assert_eq!(controller.tracker().active_viewport(), None);
    }
}

#[test]
fn direct_drag_start_without_pointer_down_supports_standard_blender_and_maya_presets() {
    // 1. 非视口节点或未映射按键的直接 DragStart 应被安全忽略。
    let (mut controller, mut state, mut ctx) = new_harness(301);
    assert!(
        controller
            .translate_app_event(
                &AppEvent::DragStart {
                    node: OTHER_NODE,
                    pos: Vec2::new(50.0, 50.0),
                    button: PointerButton::Left,
                },
                &state,
                &mut ctx,
            )
            .is_empty()
    );
    assert_eq!(controller.tracker().active_viewport(), None);

    assert!(
        controller
            .translate_app_event(
                &AppEvent::DragStart {
                    node: VIEWPORT_NODE,
                    pos: Vec2::new(50.0, 50.0),
                    button: PointerButton::Back,
                },
                &state,
                &mut ctx,
            )
            .is_empty()
    );
    assert_eq!(controller.tracker().active_viewport(), None);

    // 2. Blender 预设下无前置 PointerDown 的 Ctrl+中键 Zoom/Dolly 完整闭环。
    state.navigation =
        Viewport3DNavigationConfig::default().with_preset(Viewport3DNavigationPreset::Blender);
    ctx.modifiers = Modifiers {
        ctrl: true,
        ..Modifiers::default()
    };
    let initial_dist = state.camera.distance;

    let start_ev = controller.translate_app_event(
        &AppEvent::DragStart {
            node: VIEWPORT_NODE,
            pos: Vec2::new(100.0, 100.0),
            button: PointerButton::Middle,
        },
        &state,
        &mut ctx,
    );
    assert_eq!(
        start_ev,
        vec![Viewport3DEvent::DragStart {
            mode: Viewport3DDragMode::Zoom,
        }]
    );
    assert!(state.apply_event(&start_ev[0]));
    assert!(state.is_interacting);
    assert_eq!(
        controller.tracker().active_button(),
        Some(PointerButton::Middle)
    );

    assert!(controller.handle_app_event(
        &AppEvent::Drag {
            node: VIEWPORT_NODE,
            pos: Vec2::new(100.0, 104.0),
            delta: Vec2::new(0.0, 4.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(state.camera.distance < initial_dist);

    assert!(controller.handle_app_event(
        &AppEvent::DragEnd {
            node: VIEWPORT_NODE,
            pos: Vec2::new(100.0, 104.0),
            button: PointerButton::Middle,
        },
        &mut state,
        &mut ctx,
    ));
    assert!(!state.is_interacting);
    assert!((state.active_render_scale - 1.0).abs() < 1e-6);

    // 3. Maya 预设下 Alt+左键直接 DragStart -> Drag -> DragEnd 驱动 Orbit。
    state.navigation =
        Viewport3DNavigationConfig::default().with_preset(Viewport3DNavigationPreset::Maya);
    ctx.modifiers = Modifiers {
        alt: true,
        ..Modifiers::default()
    };
    let yaw_before_maya = state.camera.orbit_yaw;

    assert!(controller.handle_app_event(
        &AppEvent::DragStart {
            node: VIEWPORT_NODE,
            pos: Vec2::new(50.0, 50.0),
            button: PointerButton::Left,
        },
        &mut state,
        &mut ctx,
    ));
    assert_eq!(
        controller.tracker().active_mode(),
        Some(Viewport3DDragMode::Orbit)
    );
    assert!(controller.handle_app_event(
        &AppEvent::Drag {
            node: VIEWPORT_NODE,
            pos: Vec2::new(80.0, 60.0),
            delta: Vec2::new(30.0, 10.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(controller.handle_app_event(
        &AppEvent::DragEnd {
            node: VIEWPORT_NODE,
            pos: Vec2::new(80.0, 60.0),
            button: PointerButton::Left,
        },
        &mut state,
        &mut ctx,
    ));
    assert!((state.camera.orbit_yaw - yaw_before_maya).abs() > 1e-4);
    assert!(!state.is_interacting);
    assert_eq!(controller.tracker().active_viewport(), None);
}

#[test]
fn unpaired_drag_and_drag_end_are_safely_ignored_without_polluting_subsequent_drag() {
    let (mut controller, mut state, mut ctx) = new_harness(401);
    state.turntable_enabled = true;
    let initial_camera = state.camera;

    // 孤立 Drag 与 DragEnd（无前置 PointerDown / DragStart）必须安全忽略且不误停转台。
    let orphan_drag = AppEvent::Drag {
        node: VIEWPORT_NODE,
        pos: Vec2::new(150.0, 120.0),
        delta: Vec2::new(50.0, 20.0),
    };
    assert!(
        controller
            .translate_app_event(&orphan_drag, &state, &mut ctx)
            .is_empty()
    );
    assert!(!controller.handle_app_event(&orphan_drag, &mut state, &mut ctx));

    let orphan_end = AppEvent::DragEnd {
        node: VIEWPORT_NODE,
        pos: Vec2::new(150.0, 120.0),
        button: PointerButton::Left,
    };
    assert!(
        controller
            .translate_app_event(&orphan_end, &state, &mut ctx)
            .is_empty()
    );
    assert!(!controller.handle_app_event(&orphan_end, &mut state, &mut ctx));

    assert_eq!(state.camera, initial_camera);
    assert!(state.turntable_enabled);
    assert!(!state.is_interacting);
    assert_eq!(controller.tracker().active_viewport(), None);

    // 后续正常拖拽闭环不受任何污染。
    assert!(controller.handle_app_event(
        &AppEvent::PointerDown {
            pos: Vec2::new(100.0, 100.0),
            target: Some(VIEWPORT_NODE),
            button: PointerButton::Left,
            click_count: 1,
        },
        &mut state,
        &mut ctx,
    ));
    assert!(controller.handle_app_event(
        &AppEvent::Drag {
            node: VIEWPORT_NODE,
            pos: Vec2::new(125.0, 110.0),
            delta: Vec2::new(25.0, 10.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(controller.handle_app_event(
        &AppEvent::DragEnd {
            node: VIEWPORT_NODE,
            pos: Vec2::new(125.0, 110.0),
            button: PointerButton::Left,
        },
        &mut state,
        &mut ctx,
    ));
    assert!((state.camera.orbit_yaw - initial_camera.orbit_yaw).abs() > 1e-4);
    assert!(!state.turntable_enabled);
    assert!(!state.is_interacting);
}

#[test]
fn mismatched_button_drag_start_and_drag_end_preserve_active_drag_session() {
    let (mut controller, mut state, mut ctx) = new_harness(402);
    let initial_yaw = state.camera.orbit_yaw;

    // 左键建立活跃拖拽。
    assert!(controller.handle_app_event(
        &AppEvent::PointerDown {
            pos: Vec2::new(100.0, 100.0),
            target: Some(VIEWPORT_NODE),
            button: PointerButton::Left,
            click_count: 1,
        },
        &mut state,
        &mut ctx,
    ));
    assert_eq!(
        controller.tracker().active_button(),
        Some(PointerButton::Left)
    );

    // 非匹配按键的 DragStart 不得产出位移或覆盖当前激活按键。
    let wrong_start = AppEvent::DragStart {
        node: VIEWPORT_NODE,
        pos: Vec2::new(180.0, 180.0),
        button: PointerButton::Right,
    };
    assert!(
        controller
            .translate_app_event(&wrong_start, &state, &mut ctx)
            .is_empty()
    );
    assert!((state.camera.orbit_yaw - initial_yaw).abs() < 1e-6);
    assert_eq!(
        controller.tracker().active_button(),
        Some(PointerButton::Left)
    );

    // 非匹配按键的 DragEnd / PointerUp 不得提前释放捕获。
    for wrong_btn in [PointerButton::Right, PointerButton::Middle] {
        let wrong_end = AppEvent::DragEnd {
            node: VIEWPORT_NODE,
            pos: Vec2::new(100.0, 100.0),
            button: wrong_btn,
        };
        assert!(
            controller
                .translate_app_event(&wrong_end, &state, &mut ctx)
                .is_empty()
        );
        assert!(!controller.handle_app_event(&wrong_end, &mut state, &mut ctx));
        assert!(state.is_interacting);
        assert_eq!(
            controller.tracker().active_button(),
            Some(PointerButton::Left)
        );
    }

    // 活跃左键拖拽继续正常工作，并在左键 DragEnd 后干净释放。
    assert!(controller.handle_app_event(
        &AppEvent::Drag {
            node: VIEWPORT_NODE,
            pos: Vec2::new(130.0, 110.0),
            delta: Vec2::new(30.0, 10.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!((state.camera.orbit_yaw - initial_yaw).abs() > 1e-4);

    assert!(controller.handle_app_event(
        &AppEvent::DragEnd {
            node: VIEWPORT_NODE,
            pos: Vec2::new(130.0, 110.0),
            button: PointerButton::Left,
        },
        &mut state,
        &mut ctx,
    ));
    assert!(!state.is_interacting);
    assert!((state.active_render_scale - 1.0).abs() < 1e-6);
    assert_eq!(controller.tracker().active_viewport(), None);
}

#[test]
fn pointer_cancel_aborts_drag_ignores_stale_events_and_allows_clean_recovery() {
    let (mut controller, mut state, mut ctx) = new_harness(403);

    assert!(controller.handle_app_event(
        &AppEvent::PointerDown {
            pos: Vec2::new(100.0, 100.0),
            target: Some(VIEWPORT_NODE),
            button: PointerButton::Left,
            click_count: 1,
        },
        &mut state,
        &mut ctx,
    ));
    assert!(controller.handle_app_event(
        &AppEvent::Drag {
            node: VIEWPORT_NODE,
            pos: Vec2::new(120.0, 105.0),
            delta: Vec2::new(20.0, 5.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(state.is_interacting);

    // 真正的 PointerCancel 必须清空捕获、恢复 1.0 渲染倍率并结束交互。
    let cancel = AppEvent::PointerCancel {
        target: Some(VIEWPORT_NODE),
    };
    assert!(controller.handle_app_event(&cancel, &mut state, &mut ctx));
    assert!(!state.is_interacting);
    assert!((state.active_render_scale - 1.0).abs() < 1e-6);
    assert_eq!(controller.tracker().active_viewport(), None);
    assert_eq!(controller.tracker().active_button(), None);

    // 取消后的重复 PointerCancel 与延迟到达的 Drag / DragEnd 均应安全忽略。
    let camera_after_cancel = state.camera;
    assert!(!controller.handle_app_event(&cancel, &mut state, &mut ctx));
    assert!(!controller.handle_app_event(
        &AppEvent::Drag {
            node: VIEWPORT_NODE,
            pos: Vec2::new(200.0, 200.0),
            delta: Vec2::new(80.0, 95.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(!controller.handle_app_event(
        &AppEvent::DragEnd {
            node: VIEWPORT_NODE,
            pos: Vec2::new(200.0, 200.0),
            button: PointerButton::Left,
        },
        &mut state,
        &mut ctx,
    ));
    assert_eq!(state.camera, camera_after_cancel);

    // 随后发起新一轮拖拽应完全正常。
    assert!(controller.handle_app_event(
        &AppEvent::PointerDown {
            pos: Vec2::new(50.0, 50.0),
            target: Some(VIEWPORT_NODE),
            button: PointerButton::Left,
            click_count: 1,
        },
        &mut state,
        &mut ctx,
    ));
    assert!(controller.handle_app_event(
        &AppEvent::Drag {
            node: VIEWPORT_NODE,
            pos: Vec2::new(85.0, 60.0),
            delta: Vec2::new(35.0, 10.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(controller.handle_app_event(
        &AppEvent::DragEnd {
            node: VIEWPORT_NODE,
            pos: Vec2::new(85.0, 60.0),
            button: PointerButton::Left,
        },
        &mut state,
        &mut ctx,
    ));
    assert!((state.camera.orbit_yaw - camera_after_cancel.orbit_yaw).abs() > 1e-4);
    assert!(!state.is_interacting);
    assert_eq!(controller.tracker().active_viewport(), None);
}

#[test]
fn state_machine_auto_stops_turntable_on_all_camera_actions_and_supports_re_enable() {
    let actions: [(&str, Viewport3DEvent); 8] = [
        (
            "DragStart",
            Viewport3DEvent::DragStart {
                mode: Viewport3DDragMode::Orbit,
            },
        ),
        (
            "ZoomDelta(Dolly)",
            Viewport3DEvent::Gesture(Viewport3DGesture::ZoomDelta { delta: 1.5 }),
        ),
        (
            "OrbitDelta",
            Viewport3DEvent::Gesture(Viewport3DGesture::OrbitDelta { dx: 12.0, dy: -4.0 }),
        ),
        (
            "PanDelta",
            Viewport3DEvent::Gesture(Viewport3DGesture::PanDelta { dx: 8.0, dy: 6.0 }),
        ),
        ("SnapPreset", Viewport3DEvent::SnapPreset(ViewPreset::Front)),
        ("FocusBounds", Viewport3DEvent::FocusBounds),
        ("ResetCamera", Viewport3DEvent::ResetCamera),
        (
            "SetCameraPose",
            Viewport3DEvent::SetCameraPose {
                yaw: 0.4,
                pitch: 0.2,
                distance: 3.5,
                target: [0.0, 0.0, 0.0],
                fov_y_rad: 0.8,
            },
        ),
    ];

    for (idx, (label, event)) in actions.into_iter().enumerate() {
        let mut state = Viewport3DState::new(ViewportId::new(500 + idx as u64))
            .with_bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        assert!(state.apply_event(&Viewport3DEvent::SetTurntable(true)));
        assert!(state.turntable_enabled, "{label}: setup failed");
        assert!(state.is_animating(), "{label}: turntable should animate");

        assert!(
            state.apply_event(&event),
            "{label}: event should mutate state"
        );
        assert!(
            !state.turntable_enabled,
            "{label}: must auto-stop turntable immediately"
        );

        // 停止后通过 ToggleTurntable 可正常重新开启并驱动旋转。
        assert!(state.apply_event(&Viewport3DEvent::ToggleTurntable));
        assert!(
            state.turntable_enabled,
            "{label}: ToggleTurntable must re-enable turntable"
        );
        let yaw_before_tick = state.camera.orbit_yaw;
        // 清理可能存在的交互态、惯性角速度与预设过渡态，纯验证转台本身恢复驱动。
        let _ = state.apply_event(&Viewport3DEvent::DragEnd);
        state.transition = None;
        state.angular_velocity = [0.0, 0.0];
        assert!(state.tick(0.1, false));
        assert!(
            state.camera.orbit_yaw > yaw_before_tick + 1e-4,
            "{label}: re-enabled turntable must rotate camera on tick"
        );
    }

    // 验证通过 SetTurntable(true) 重新开启及其幂等性。
    let mut state = Viewport3DState::new(ViewportId::new(599));
    state.turntable_enabled = true;
    assert!(state.apply_event(&Viewport3DEvent::ResetCamera));
    assert!(!state.turntable_enabled);
    assert!(state.apply_event(&Viewport3DEvent::SetTurntable(true)));
    assert!(state.turntable_enabled);
    assert!(!state.apply_event(&Viewport3DEvent::SetTurntable(true)));
    assert!(state.turntable_enabled);
}

#[test]
fn controller_auto_stops_turntable_on_wheel_gizmo_double_click_and_ignores_noop_events() {
    // 1. AppEvent::Wheel（滚轮缩放）自动停转台。
    let (mut controller, mut state, mut ctx) = new_harness(601);
    state.turntable_enabled = true;
    assert!(controller.handle_app_event(
        &AppEvent::Wheel {
            pos: Vec2::new(120.0, 120.0),
            delta: Vec2::new(0.0, 2.0),
            target: Some(VIEWPORT_NODE),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(!state.turntable_enabled);

    // 2. OrientationGizmo3D 点击（SnapPreset）自动停转台。
    assert!(state.apply_event(&Viewport3DEvent::SetTurntable(true)));
    assert!(controller.handle_app_event(
        &AppEvent::Click {
            node: GizmoAxis::PosY.hit_node(VIEWPORT_NODE),
            pos: Vec2::ZERO,
            count: 1,
        },
        &mut state,
        &mut ctx,
    ));
    assert!(!state.turntable_enabled);

    // 3. DoubleClick（FocusBounds）自动停转台。
    assert!(state.apply_event(&Viewport3DEvent::SetTurntable(true)));
    assert!(controller.handle_app_event(
        &AppEvent::DoubleClick {
            node: VIEWPORT_NODE,
            pos: Vec2::new(120.0, 120.0),
        },
        &mut state,
        &mut ctx,
    ));
    assert!(!state.turntable_enabled);

    // 4. 边界值：零增量/非有限手势、非有限姿态与非相机显示事件均不得误停转台。
    assert!(state.apply_event(&Viewport3DEvent::SetTurntable(true)));
    assert!(
        !state.apply_event(&Viewport3DEvent::Gesture(Viewport3DGesture::OrbitDelta {
            dx: 0.0,
            dy: 0.0,
        }))
    );
    assert!(
        !state.apply_event(&Viewport3DEvent::Gesture(Viewport3DGesture::PanDelta {
            dx: f32::NAN,
            dy: 0.0,
        }))
    );
    assert!(
        !state.apply_event(&Viewport3DEvent::Gesture(Viewport3DGesture::ZoomDelta {
            delta: 0.0,
        }))
    );
    assert!(
        !state.apply_event(&Viewport3DEvent::Gesture(Viewport3DGesture::ZoomDelta {
            delta: f32::INFINITY,
        }))
    );
    assert!(!state.apply_event(&Viewport3DEvent::SetCameraPose {
        yaw: f32::NAN,
        pitch: 0.0,
        distance: 3.0,
        target: [0.0, 0.0, 0.0],
        fov_y_rad: 0.8,
    }));
    assert!(state.apply_event(&Viewport3DEvent::ToggleGrid));
    assert!(state.apply_event(&Viewport3DEvent::SetShadingMode(DebugShadingMode::MatCap)));
    assert!(state.turntable_enabled);
}
