//! Wave-5 视口交互控制与方向球（OrientationGizmo）确定性与边界防护无头集成测试。
//!
//! 零 `HashMap` / `HashSet` / `Instant::now` / `SystemTime`，纯 CPU 无头可测：
//! - 1,000 步合成指针/滚轮/方向球点击序列双跑逐比特一致；
//! - 极端 HiDPI（0.0、NaN、0.25、4.0、1e6 等）、极大/极小/负/零/非有限增量与退化视口零 panic；
//! - 方向球多轴重叠命中时的确定性优先级与深度排序 tie-break 契约；
//! - 状态重置（`ResetCamera` + `reset_interaction`）后连续手势序列逐比特可重放。

use unbound_3d_ui::{
    GizmoAxis, GizmoCorner, MotionPolicy, OrbitCamera, OrientationGizmo3DDesc, ProjectionMode,
    UpAxis, ViewPreset, Viewport3DController, Viewport3DDesc, Viewport3DDragMode, Viewport3DEvent,
    Viewport3DGesture, Viewport3DNavigationConfig, Viewport3DNavigationPreset,
    Viewport3DPointerTracker, Viewport3DScaleBarDesc, Viewport3DState, Viewport3DStatsData,
    Viewport3DStatsOverlayDesc, Viewport3DToolbarDesc, ViewportId, compute_world_scale_bar,
    emit_orientation_gizmo_3d, emit_viewport_3d, emit_viewport_3d_scale_bar,
    emit_viewport_3d_stats_overlay, emit_viewport_3d_toolbar, hit_test_gizmo_axis,
    project_gizmo_axes,
};
use unbound_app::{AppContext, AppEvent, Modifiers};
use unbound_input::PointerButton;
use unbound_math::{Rect, Vec2};
use unbound_widgets::ControlState;

const VIEWPORT_NODE: u64 = 10_000;

/// 确定性 xorshift64 伪随机数生成器（零系统时钟与非确定性熵源）。
struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32_signed(&mut self, max_abs: f32) -> f32 {
        let unit = ((self.next_u64() >> 40) as f32) / ((1_u32 << 24) as f32);
        (unit * 2.0 - 1.0) * max_abs
    }
}

fn new_harness(vp_id: u64) -> (Viewport3DController, Viewport3DState, AppContext) {
    let id = ViewportId::new(vp_id);
    let controller = Viewport3DController::new(id, VIEWPORT_NODE);
    let state = Viewport3DState::new(id).with_bounds([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]);
    let mut ctx = AppContext::new(Vec2::new(1280.0, 720.0));
    ctx.set_reduced_motion(false);
    (controller, state, ctx)
}

fn assert_camera_all_finite(cam: &OrbitCamera, context: &str) {
    assert!(
        cam.orbit_yaw.is_finite(),
        "{context}: orbit_yaw must be finite, got {}",
        cam.orbit_yaw
    );
    assert!(
        cam.orbit_pitch.is_finite(),
        "{context}: orbit_pitch must be finite, got {}",
        cam.orbit_pitch
    );
    assert!(
        cam.distance.is_finite() && cam.distance > 0.0,
        "{context}: distance must be finite positive, got {}",
        cam.distance
    );
    assert!(
        cam.fov_y_rad.is_finite() && cam.fov_y_rad > 0.0,
        "{context}: fov_y_rad must be finite positive, got {}",
        cam.fov_y_rad
    );
    for (i, c) in cam.target.iter().enumerate() {
        assert!(c.is_finite(), "{context}: target[{i}] must be finite");
    }

    let eye = cam.eye_position();
    for (i, c) in eye.iter().enumerate() {
        assert!(c.is_finite(), "{context}: eye[{i}] must be finite");
    }

    let view = cam.view_matrix();
    for (col_idx, col) in view.iter().enumerate() {
        for (row_idx, v) in col.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{context}: view_matrix[{col_idx}][{row_idx}] must be finite"
            );
        }
    }

    let (near, far) = cam.effective_clip_planes();
    assert!(
        near.is_finite() && far.is_finite() && near > 0.0 && far > near,
        "{context}: invalid clip planes near={near}, far={far}"
    );

    let cam_state = cam.to_camera_state();
    assert!(cam_state.position.iter().all(|v| v.is_finite()));
    assert!(cam_state.target.iter().all(|v| v.is_finite()));
    assert!(cam_state.up.iter().all(|v| v.is_finite()));
    assert!(cam_state.near.is_finite() && cam_state.far.is_finite());
}

fn assert_camera_bit_exact(a: &OrbitCamera, b: &OrbitCamera, context: &str) {
    assert_eq!(
        a.orbit_yaw.to_bits(),
        b.orbit_yaw.to_bits(),
        "{context}: yaw"
    );
    assert_eq!(
        a.orbit_pitch.to_bits(),
        b.orbit_pitch.to_bits(),
        "{context}: pitch"
    );
    assert_eq!(
        a.distance.to_bits(),
        b.distance.to_bits(),
        "{context}: distance"
    );
    assert_eq!(
        a.fov_y_rad.to_bits(),
        b.fov_y_rad.to_bits(),
        "{context}: fov_y_rad"
    );
    for i in 0..3 {
        assert_eq!(
            a.target[i].to_bits(),
            b.target[i].to_bits(),
            "{context}: target[{i}]"
        );
    }
    assert_eq!(a.projection, b.projection, "{context}: projection");
    assert_eq!(a.up_axis, b.up_axis, "{context}: up_axis");

    let va = a.view_matrix();
    let vb = b.view_matrix();
    for col in 0..4 {
        for row in 0..4 {
            assert_eq!(
                va[col][row].to_bits(),
                vb[col][row].to_bits(),
                "{context}: view_matrix[{col}][{row}]"
            );
        }
    }
}

fn run_synthetic_1000_step_sequence(seed: u64) -> (OrbitCamera, [u32; 6]) {
    let mut rng = XorShift64::new(seed);
    let (mut controller, mut state, mut ctx) = new_harness(5001);
    let gizmo_rect = Rect::new(1184.0, 12.0, 84.0, 84.0);
    let dpi_cycle = [1.0_f32, 1.5, 2.0, 0.25, 4.0, 1.25];
    let presets = [
        Viewport3DNavigationPreset::Standard,
        Viewport3DNavigationPreset::Blender,
        Viewport3DNavigationPreset::Maya,
    ];

    let mut pos = Vec2::new(640.0, 360.0);
    let mut hit_counts = [0_u32; 6];

    for step in 0..1000_usize {
        controller.set_dpi_scale(dpi_cycle[step % dpi_cycle.len()]);
        if step % 250 == 0 {
            let preset = presets[(step / 250) % presets.len()];
            state.navigation = Viewport3DNavigationConfig::default().with_preset(preset);
        }
        if step % 333 == 0 && step > 0 {
            let next_up = if state.up_axis() == UpAxis::YUp {
                UpAxis::ZUp
            } else {
                UpAxis::YUp
            };
            let _ = state.apply_event(&Viewport3DEvent::SetUpAxis(next_up));
        }

        let op = rng.next_u64() % 10;
        match op {
            // 0..=3: 轨道或平移拖拽脉冲（PointerDown -> Move -> Move -> PointerUp）
            0..=3 => {
                let is_pan = op >= 2;
                let (button, modifiers) = match state.navigation.preset {
                    Viewport3DNavigationPreset::Standard => {
                        if is_pan {
                            (PointerButton::Right, Modifiers::default())
                        } else {
                            (PointerButton::Left, Modifiers::default())
                        }
                    }
                    Viewport3DNavigationPreset::Blender => (
                        PointerButton::Middle,
                        Modifiers {
                            shift: is_pan,
                            ..Modifiers::default()
                        },
                    ),
                    Viewport3DNavigationPreset::Maya => (
                        if is_pan {
                            PointerButton::Middle
                        } else {
                            PointerButton::Left
                        },
                        Modifiers {
                            alt: true,
                            ..Modifiers::default()
                        },
                    ),
                };
                ctx.modifiers = modifiers;
                let _ = controller.handle_app_event(
                    &AppEvent::PointerDown {
                        pos,
                        target: Some(VIEWPORT_NODE),
                        button,
                        click_count: 1,
                    },
                    &mut state,
                    &mut ctx,
                );
                for _ in 0..2 {
                    let dx = rng.next_f32_signed(36.0);
                    let dy = rng.next_f32_signed(24.0);
                    pos = Vec2::new(
                        (pos.x + dx).clamp(20.0, 1260.0),
                        (pos.y + dy).clamp(20.0, 700.0),
                    );
                    let _ = controller.handle_app_event(
                        &AppEvent::PointerMove {
                            pos,
                            hovered: Some(VIEWPORT_NODE),
                        },
                        &mut state,
                        &mut ctx,
                    );
                }
                let _ = controller.handle_app_event(
                    &AppEvent::PointerUp {
                        pos,
                        target: Some(VIEWPORT_NODE),
                        button,
                    },
                    &mut state,
                    &mut ctx,
                );
                ctx.modifiers = Modifiers::default();
            }
            // 4..=5: 滚轮缩放
            4..=5 => {
                let wheel_y = rng.next_f32_signed(6.0);
                let _ = controller.handle_app_event(
                    &AppEvent::Wheel {
                        pos,
                        delta: Vec2::new(0.0, wheel_y),
                        target: Some(VIEWPORT_NODE),
                    },
                    &mut state,
                    &mut ctx,
                );
            }
            // 6..=7: 方向球投影命中测试与点击吸附
            6..=7 => {
                let projected = project_gizmo_axes(gizmo_rect, &state.camera);
                let pick_idx = (rng.next_u64() % 6) as usize;
                let sample = projected[pick_idx].screen_pos;
                if let Some(axis) = hit_test_gizmo_axis(gizmo_rect, &state.camera, sample) {
                    hit_counts[(axis.sub_id_offset() - 1) as usize] += 1;
                    let _ = controller.handle_app_event(
                        &AppEvent::Click {
                            node: axis.hit_node(VIEWPORT_NODE),
                            pos: sample,
                            count: 1,
                        },
                        &mut state,
                        &mut ctx,
                    );
                }
            }
            // 8: 动画帧步进（收敛视角过渡与惯性阻尼）
            8 => {
                let _ = controller.handle_app_event(
                    &AppEvent::Tick { dt: 0.016 },
                    &mut state,
                    &mut ctx,
                );
            }
            // 9: 双击聚焦或取消残余捕获
            _ => {
                if step % 2 == 0 {
                    let _ = controller.handle_app_event(
                        &AppEvent::DoubleClick {
                            node: VIEWPORT_NODE,
                            pos,
                        },
                        &mut state,
                        &mut ctx,
                    );
                } else {
                    let _ = controller.handle_app_event(
                        &AppEvent::PointerCancel {
                            target: Some(VIEWPORT_NODE),
                        },
                        &mut state,
                        &mut ctx,
                    );
                }
            }
        }

        assert_camera_all_finite(&state.camera, "1000-step sequence");
    }

    (state.camera, hit_counts)
}

#[test]
fn synthetic_1000_step_pointer_wheel_gizmo_sequence_is_bit_deterministic_across_double_runs() {
    let (cam_a, hits_a) = run_synthetic_1000_step_sequence(0x5A17_2026_0005_u64);
    let (cam_b, hits_b) = run_synthetic_1000_step_sequence(0x5A17_2026_0005_u64);

    assert_camera_bit_exact(&cam_a, &cam_b, "1000-step double run");
    assert_eq!(hits_a, hits_b);
    assert!(
        hits_a.iter().copied().sum::<u32>() > 50,
        "synthetic sequence must exercise gizmo clicks repeatedly"
    );

    let gizmo_rect = Rect::new(1184.0, 12.0, 84.0, 84.0);
    let proj_a = project_gizmo_axes(gizmo_rect, &cam_a);
    let proj_b = project_gizmo_axes(gizmo_rect, &cam_b);
    for (a, b) in proj_a.iter().zip(proj_b.iter()) {
        assert_eq!(a.axis, b.axis);
        assert_eq!(a.screen_pos.x.to_bits(), b.screen_pos.x.to_bits());
        assert_eq!(a.screen_pos.y.to_bits(), b.screen_pos.y.to_bits());
        assert_eq!(a.depth.to_bits(), b.depth.to_bits());
        assert_eq!(a.radius.to_bits(), b.radius.to_bits());
    }
}

#[test]
fn extreme_hidpi_and_malformed_pointer_wheel_deltas_never_panic_or_poison_camera() {
    let extreme_dpis = [
        0.0_f32,
        -0.0,
        -2.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        1e-30,
        0.25,
        1.0,
        4.0,
        1.0e6,
    ];
    let extreme_scalars = [
        0.0_f32,
        -0.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-12,
        1e12,
        f32::MAX,
        -f32::MAX,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];

    let vp = ViewportId::new(5002);
    let (mut controller, mut state, mut ctx) = new_harness(5002);

    // 1. Viewport3DPointerTracker 直接承受极端 DPI 与极端增量。
    let mut tracker = Viewport3DPointerTracker::new();
    for &dpi in &extreme_dpis {
        // 非有限起始点必须被安全拒绝。
        assert!(
            tracker
                .on_pointer_down_with_modifiers(
                    vp,
                    PointerButton::Left,
                    false,
                    false,
                    false,
                    Vec2::new(f32::NAN, 10.0),
                )
                .is_none()
        );
        assert!(
            tracker
                .on_pointer_down_with_modifiers(
                    vp,
                    PointerButton::Left,
                    false,
                    false,
                    false,
                    Vec2::new(10.0, f32::INFINITY),
                )
                .is_none()
        );

        assert_eq!(
            tracker.on_pointer_down_with_modifiers(
                vp,
                PointerButton::Left,
                false,
                false,
                false,
                Vec2::new(100.0, 100.0),
            ),
            Some(Viewport3DDragMode::Orbit)
        );

        for &val in &extreme_scalars {
            if let Some(ev) = tracker.on_pointer_move(Vec2::new(val, val), dpi) {
                match ev.gesture {
                    Viewport3DGesture::OrbitDelta { dx, dy }
                    | Viewport3DGesture::PanDelta { dx, dy } => {
                        assert!(dx.is_finite() && dy.is_finite());
                    }
                    Viewport3DGesture::ZoomDelta { delta } => {
                        assert!(delta.is_finite());
                    }
                }
                let _ = state.apply_event(&Viewport3DEvent::Gesture(ev.gesture));
                assert_camera_all_finite(&state.camera, "extreme tracker move");
            }
            if let Some(wheel_ev) = Viewport3DPointerTracker::on_wheel(vp, val, dpi) {
                let Viewport3DGesture::ZoomDelta { delta } = wheel_ev.gesture else {
                    panic!("wheel must emit ZoomDelta");
                };
                assert!(delta.is_finite() && delta != 0.0);
                let _ = state.apply_event(&Viewport3DEvent::Gesture(wheel_ev.gesture));
                assert_camera_all_finite(&state.camera, "extreme wheel");
            }
        }
        assert!(tracker.on_pointer_up(PointerButton::Left));
    }

    // 2. 瞬态 NaN/Inf PointerMove 不得污染活跃拖拽会话，后续合法移动仍可产出有限手势。
    assert!(tracker.on_pointer_down(vp, PointerButton::Left, false, Vec2::new(50.0, 50.0)));
    assert!(
        tracker
            .on_pointer_move(Vec2::new(f32::NAN, 60.0), 2.0)
            .is_none()
    );
    assert!(
        tracker
            .on_pointer_move(Vec2::new(60.0, f32::INFINITY), 2.0)
            .is_none()
    );
    let recovered = tracker
        .on_pointer_move(Vec2::new(70.0, 60.0), 2.0)
        .expect("valid pointer move after NaN/Inf must recover cleanly");
    assert_eq!(
        recovered.gesture,
        Viewport3DGesture::OrbitDelta { dx: 10.0, dy: 5.0 }
    );
    assert!(tracker.on_pointer_up(PointerButton::Left));

    // 3. Viewport3DController 在极端 HiDPI 下驱动完整事件循环零 panic 且保持有限状态。
    for &dpi in &extreme_dpis {
        controller.set_dpi_scale(dpi);
        assert!(controller.dpi_scale().is_finite() && controller.dpi_scale() > 0.0);

        let _ = controller.handle_app_event(
            &AppEvent::PointerDown {
                pos: Vec2::new(200.0, 200.0),
                target: Some(VIEWPORT_NODE),
                button: PointerButton::Left,
                click_count: 1,
            },
            &mut state,
            &mut ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::PointerMove {
                pos: Vec2::new(f32::NAN, f32::INFINITY),
                hovered: Some(VIEWPORT_NODE),
            },
            &mut state,
            &mut ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::PointerMove {
                pos: Vec2::new(260.0, 230.0),
                hovered: Some(VIEWPORT_NODE),
            },
            &mut state,
            &mut ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::Wheel {
                pos: Vec2::new(260.0, 230.0),
                delta: Vec2::new(0.0, 1.0e12),
                target: Some(VIEWPORT_NODE),
            },
            &mut state,
            &mut ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::PointerUp {
                pos: Vec2::new(260.0, 230.0),
                target: Some(VIEWPORT_NODE),
                button: PointerButton::Left,
            },
            &mut state,
            &mut ctx,
        );
        for &dt in &[0.0_f32, -1.0, f32::NAN, f32::INFINITY, 1.0e38, 0.016] {
            let _ = controller.handle_app_event(&AppEvent::Tick { dt }, &mut state, &mut ctx);
            assert_camera_all_finite(&state.camera, "extreme controller tick");
        }
    }
}

#[test]
fn degenerate_viewports_and_rapid_gizmo_switching_never_panic_and_stay_finite() {
    let degenerate_rects = [
        Rect::new(0.0, 0.0, 0.0, 0.0),
        Rect::new(0.0, 0.0, 0.0, 720.0),
        Rect::new(0.0, 0.0, 1280.0, 0.0),
        Rect::new(-10.0, -20.0, -300.0, 200.0),
        Rect::new(f32::NAN, 0.0, 640.0, 480.0),
        Rect::new(0.0, f32::INFINITY, 640.0, 480.0),
        Rect::new(0.0, 0.0, f32::NAN, f32::NEG_INFINITY),
        Rect::new(0.0, 0.0, 2.0, 2.0),
        Rect::new(1.0e37, 1.0e37, 1.0e37, 1.0e37),
    ];

    let cam = OrbitCamera::default();
    let vp_desc = Viewport3DDesc::new(ViewportId::new(5003))
        .with_radius([f32::NAN, -5.0, f32::INFINITY, 8.0])
        .with_border(f32::INFINITY, unbound_theme::Token::OUTLINE)
        .with_gizmo(cam)
        .with_toolbar(Viewport3DToolbarDesc::new().with_margin(f32::NAN))
        .with_stats_overlay(
            Viewport3DStatsOverlayDesc::new(Viewport3DStatsData::default())
                .with_margin(f32::NEG_INFINITY),
        )
        .with_scale_bar(Viewport3DScaleBarDesc::new(cam).with_margin(f32::INFINITY));

    let gizmo_desc = OrientationGizmo3DDesc::new(cam)
        .with_corner(GizmoCorner::BottomLeft)
        .with_size(f32::NAN)
        .with_margin(f32::INFINITY);

    for rect in degenerate_rects {
        let _ = emit_viewport_3d(100, rect, &vp_desc, ControlState::default());
        let _ = emit_orientation_gizmo_3d(101, rect, &gizmo_desc, ControlState::default());
        let _ = emit_viewport_3d_toolbar(
            102,
            rect,
            &Viewport3DToolbarDesc::new(),
            ControlState::default(),
        );
        let _ = emit_viewport_3d_stats_overlay(
            103,
            rect,
            &Viewport3DStatsOverlayDesc::new(Viewport3DStatsData::default()),
            ControlState::default(),
        );
        let _ = emit_viewport_3d_scale_bar(
            104,
            rect,
            &Viewport3DScaleBarDesc::new(cam),
            ControlState::default(),
        );

        let g_rect = gizmo_desc.gizmo_rect(rect);
        assert!(g_rect.origin.x.is_finite() && g_rect.origin.y.is_finite());
        assert!(g_rect.size.x.is_finite() && g_rect.size.y.is_finite());

        let projected = project_gizmo_axes(rect, &cam);
        for item in projected {
            assert!(item.screen_pos.x.is_finite() && item.screen_pos.y.is_finite());
            assert!(item.depth.is_finite());
            assert!(item.radius.is_finite() && item.radius > 0.0);
        }

        let metrics = compute_world_scale_bar(&cam, rect.height(), rect.width());
        assert!(metrics.world_length.is_finite() && metrics.world_length > 0.0);
        assert!(metrics.pixel_width.is_finite() && metrics.pixel_width >= 8.0);
    }

    // 超大距离相机下比例尺仍保持有限。
    let huge_dist_cam = OrbitCamera {
        distance: f32::MAX,
        ..OrbitCamera::default()
    };
    let huge_metrics = compute_world_scale_bar(&huge_dist_cam, 720.0, 96.0);
    assert!(huge_metrics.world_length.is_finite() && huge_metrics.world_length > 0.0);
    assert!(huge_metrics.pixel_width.is_finite() && huge_metrics.pixel_width >= 8.0);

    // 快速连续切换方向球 6 轴 + 上轴 + 投影 + 极端 dt tick 零 panic。
    let (mut controller, mut state, mut ctx) = new_harness(5004);
    let axes = GizmoAxis::ALL;
    for step in 0..240_usize {
        if step % 40 == 0 {
            let next_up = if state.up_axis() == UpAxis::YUp {
                UpAxis::ZUp
            } else {
                UpAxis::YUp
            };
            let _ = state.apply_event(&Viewport3DEvent::SetUpAxis(next_up));
        }
        if step % 30 == 0 {
            let next_proj = if state.camera.projection == ProjectionMode::Perspective {
                ProjectionMode::Orthographic
            } else {
                ProjectionMode::Perspective
            };
            let _ = state.apply_event(&Viewport3DEvent::SetProjection(next_proj));
        }
        let axis = axes[step % axes.len()];
        assert!(controller.handle_app_event(
            &AppEvent::Click {
                node: axis.hit_node(VIEWPORT_NODE),
                pos: Vec2::ZERO,
                count: 1,
            },
            &mut state,
            &mut ctx,
        ));
        let dt = match step % 6 {
            0 => 0.0,
            1 => -0.016,
            2 => f32::NAN,
            3 => f32::INFINITY,
            4 => 1.0e-5,
            _ => 0.016,
        };
        let _ = controller.handle_app_event(&AppEvent::Tick { dt }, &mut state, &mut ctx);
        assert_camera_all_finite(&state.camera, "rapid gizmo switching");
    }
}

#[test]
fn gizmo_overlapping_axes_obey_strict_depth_and_tie_break_priority_contract() {
    // 1. 正视图下 +X/-X/+Y/-Y 四轴深度同为 0.0：不得出现 -0.0，且严格遵循 tie_break_priority 升序。
    let mut front_cam = OrbitCamera::default();
    front_cam.snap_to_preset(ViewPreset::Front);
    let normal_rect = Rect::new(544.0, 12.0, 84.0, 84.0);
    let projected = project_gizmo_axes(normal_rect, &front_cam);

    assert_eq!(projected[0].axis, GizmoAxis::NegZ);
    assert_eq!(projected[5].axis, GizmoAxis::PosZ);
    assert_eq!(
        [
            projected[1].axis,
            projected[2].axis,
            projected[3].axis,
            projected[4].axis,
        ],
        [
            GizmoAxis::NegY,
            GizmoAxis::NegX,
            GizmoAxis::PosY,
            GizmoAxis::PosX,
        ]
    );
    for item in &projected {
        assert_ne!(
            item.depth.to_bits(),
            (-0.0_f32).to_bits(),
            "depth must canonicalize -0.0 to +0.0"
        );
    }

    // 2. 极小重叠矩形下全部 6 个轴端在中心重叠：命中测试必须严格返回最前项 projected[5]，
    //    且与 emit_orientation_gizmo_3d 中 z 最大的 sub_hit 节点完全一致。
    let overlapping_rect = Rect::new(100.0, 100.0, 10.0, 10.0);
    let test_presets = [
        ViewPreset::Front,
        ViewPreset::Back,
        ViewPreset::Left,
        ViewPreset::Right,
        ViewPreset::Top,
        ViewPreset::Bottom,
    ];
    for up_axis in [UpAxis::YUp, UpAxis::ZUp] {
        for preset in test_presets {
            let mut cam = OrbitCamera::default().with_up_axis(up_axis);
            cam.snap_to_preset(preset);

            let proj = project_gizmo_axes(overlapping_rect, &cam);
            // 验证整体单调非降序（按 (depth, tie_break_priority) 严格有序）。
            for pair in proj.windows(2) {
                let ord = pair[0].depth.total_cmp(&pair[1].depth).then_with(|| {
                    pair[0]
                        .axis
                        .tie_break_priority()
                        .cmp(&pair[1].axis.tie_break_priority())
                });
                assert!(ord.is_lt(), "projected axes must follow strict total order");
            }

            let center_hit = hit_test_gizmo_axis(overlapping_rect, &cam, overlapping_rect.center());
            assert_eq!(
                center_hit,
                Some(proj[5].axis),
                "overlapping gizmo hit must pick highest-priority front axis"
            );

            // 验证发射出的 sub_hits 中最后一项（z 最大）与命中测试结果完全一致。
            let desc = OrientationGizmo3DDesc::new(cam)
                .with_corner(GizmoCorner::TopLeft)
                .with_size(10.0)
                .with_margin(0.0);
            let out = emit_orientation_gizmo_3d(
                9000,
                Rect::new(100.0, 100.0, 100.0, 100.0),
                &desc,
                ControlState::default(),
            );
            assert_eq!(out.sub_hits.len(), 6);
            let top_hit = out
                .sub_hits
                .iter()
                .max_by_key(|h| h.z)
                .expect("non-empty sub_hits");
            assert_eq!(
                GizmoAxis::from_hit_node(9000, top_hit.node),
                Some(proj[5].axis)
            );
        }
    }
}

#[test]
fn state_reset_and_controller_reset_guarantee_bit_exact_gesture_replay() {
    let replay_sequence = |controller: &mut Viewport3DController,
                           state: &mut Viewport3DState,
                           ctx: &mut AppContext| {
        controller.set_dpi_scale(2.0);
        // 1. 轨道拖拽
        let _ = controller.handle_app_event(
            &AppEvent::PointerDown {
                pos: Vec2::new(300.0, 200.0),
                target: Some(VIEWPORT_NODE),
                button: PointerButton::Left,
                click_count: 1,
            },
            state,
            ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::PointerMove {
                pos: Vec2::new(344.0, 226.0),
                hovered: Some(VIEWPORT_NODE),
            },
            state,
            ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::PointerUp {
                pos: Vec2::new(344.0, 226.0),
                target: Some(VIEWPORT_NODE),
                button: PointerButton::Left,
            },
            state,
            ctx,
        );
        // 2. 惯性滑行 3 帧
        for _ in 0..3 {
            let _ = controller.handle_app_event(&AppEvent::Tick { dt: 0.016 }, state, ctx);
        }
        // 3. 右键平移 + 滚轮缩放
        let _ = controller.handle_app_event(
            &AppEvent::PointerDown {
                pos: Vec2::new(344.0, 226.0),
                target: Some(VIEWPORT_NODE),
                button: PointerButton::Right,
                click_count: 1,
            },
            state,
            ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::PointerMove {
                pos: Vec2::new(310.0, 260.0),
                hovered: Some(VIEWPORT_NODE),
            },
            state,
            ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::PointerUp {
                pos: Vec2::new(310.0, 260.0),
                target: Some(VIEWPORT_NODE),
                button: PointerButton::Right,
            },
            state,
            ctx,
        );
        let _ = controller.handle_app_event(
            &AppEvent::Wheel {
                pos: Vec2::new(310.0, 260.0),
                delta: Vec2::new(0.0, -3.5),
                target: Some(VIEWPORT_NODE),
            },
            state,
            ctx,
        );
        // 4. 方向球吸附并收敛 2 帧
        let _ = controller.handle_app_event(
            &AppEvent::Click {
                node: GizmoAxis::PosX.hit_node(VIEWPORT_NODE),
                pos: Vec2::ZERO,
                count: 1,
            },
            state,
            ctx,
        );
        for _ in 0..2 {
            let _ = controller.handle_app_event(&AppEvent::Tick { dt: 0.02 }, state, ctx);
        }
    };

    // 基线：全新实例直接运行序列。
    let (mut fresh_ctrl, mut fresh_state, mut fresh_ctx) = new_harness(5005);
    replay_sequence(&mut fresh_ctrl, &mut fresh_state, &mut fresh_ctx);
    assert_camera_all_finite(&fresh_state.camera, "fresh replay baseline");

    // 污染态：先经历复杂拖拽、转台、未释放捕获与非法输入，再重置后重放同一序列。
    let (mut dirty_ctrl, mut dirty_state, mut dirty_ctx) = new_harness(5005);
    let _ = dirty_state.apply_event(&Viewport3DEvent::SetTurntable(true));
    let _ = dirty_state.tick(0.5, MotionPolicy::normal());
    let _ = dirty_ctrl.handle_app_event(
        &AppEvent::PointerDown {
            pos: Vec2::new(100.0, 100.0),
            target: Some(VIEWPORT_NODE),
            button: PointerButton::Left,
            click_count: 1,
        },
        &mut dirty_state,
        &mut dirty_ctx,
    );
    let _ = dirty_ctrl.handle_app_event(
        &AppEvent::PointerMove {
            pos: Vec2::new(220.0, 175.0),
            hovered: Some(VIEWPORT_NODE),
        },
        &mut dirty_state,
        &mut dirty_ctx,
    );
    // 故意不抬起鼠标直接执行 ResetCamera + reset_interaction。
    assert!(dirty_state.apply_event(&Viewport3DEvent::ResetCamera));
    dirty_ctrl.reset_interaction();
    assert!(!dirty_state.is_interacting);
    assert!(!dirty_state.is_animating());
    assert_eq!(dirty_ctrl.tracker().active_viewport(), None);

    replay_sequence(&mut dirty_ctrl, &mut dirty_state, &mut dirty_ctx);
    assert_camera_bit_exact(
        &fresh_state.camera,
        &dirty_state.camera,
        "reset and replay bit-exactness",
    );
}
