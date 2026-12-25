//! Wave-5 3D UI 视口 HUD 工具栏布局、比例尺格式化与相机预设插值确定性集成测试。
//!
//! 纯 CPU 无头确定性测试（零 `HashMap` / `HashSet` / `Instant::now` / `SystemTime`）：
//! - 比例尺在极小（`1e-6`）、极大（`1e9` / `f32::MAX`）、负值/`-0.0`/`NaN`/`±Inf` 距离及不同单位制下的确定性格式化与零 panic 防护；
//! - 相机预设快速连续打断、同预设重复触发、极端 `dt` 与 `YUp`/`ZUp` 切换下的确定性收敛；
//! - 极端纵横比（超宽/超窄/极小/零宽高/非有限）下 HUD 工具栏按钮与多叠加控件布局不重叠、不产生 `NaN` 坐标；
//! - 负零 `-0.0` 逐比特规范化校验；
//! - 500 步复合状态机重放双跑逐比特一致断言。

use unbound_3d_ui::{
    CameraPresetTransition, GizmoCorner, MotionPolicy, OrbitCamera, OrientationGizmo3DDesc,
    ProjectionMode, UpAxis, ViewPreset, Viewport3DDesc, Viewport3DEvent, Viewport3DGesture,
    Viewport3DHudAnchor, Viewport3DScaleBarDesc, Viewport3DScaleBarMetrics, Viewport3DState,
    Viewport3DStatsData, Viewport3DStatsOverlayDesc, Viewport3DToolbarAction,
    Viewport3DToolbarDesc, ViewportId, compute_world_scale_bar, compute_world_scale_bar_with_unit,
    emit_viewport_3d, emit_viewport_3d_scale_bar, emit_viewport_3d_stats_overlay,
    emit_viewport_3d_toolbar, toolbar_action_to_event,
};
use unbound_math::Rect;
use unbound_widgets::ControlState;

const VIEWPORT_NODE: u64 = 20_000;
const NEG_ZERO_BITS: u32 = (-0.0_f32).to_bits();

/// 确定性 xorshift64 伪随机数生成器（零系统时钟与非确定性熵源）。
struct XorShift64(u64);

impl XorShift64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0xD1B5_4A32_D192_ED03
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

fn assert_no_neg_zero(value: f32, context: &str) {
    assert!(
        value.is_finite(),
        "{context}: expected finite f32, got {value}"
    );
    assert_ne!(
        value.to_bits(),
        NEG_ZERO_BITS,
        "{context}: negative zero -0.0 must be normalized to +0.0"
    );
}

fn assert_rect_clean(rect: Rect, context: &str) {
    assert_no_neg_zero(rect.origin.x, context);
    assert_no_neg_zero(rect.origin.y, context);
    assert_no_neg_zero(rect.size.x, context);
    assert_no_neg_zero(rect.size.y, context);
    assert!(
        rect.size.x >= 0.0 && rect.size.y >= 0.0,
        "{context}: negative size {rect:?}"
    );
}

fn rects_strictly_overlap(a: Rect, b: Rect) -> bool {
    const EPS: f32 = 1e-3;
    a.origin.x + EPS < b.max().x
        && a.max().x > b.origin.x + EPS
        && a.origin.y + EPS < b.max().y
        && a.max().y > b.origin.y + EPS
}

fn assert_rect_inside(inner: Rect, host: Rect, context: &str) {
    const EPS: f32 = 1e-2;
    assert!(
        inner.origin.x >= host.origin.x - EPS
            && inner.origin.y >= host.origin.y - EPS
            && inner.max().x <= host.max().x + EPS
            && inner.max().y <= host.max().y + EPS,
        "{context}: inner {inner:?} escaped host {host:?}"
    );
}

fn assert_camera_clean(cam: &OrbitCamera, context: &str) {
    assert_no_neg_zero(cam.orbit_yaw, context);
    assert_no_neg_zero(cam.orbit_pitch, context);
    assert_no_neg_zero(cam.distance, context);
    assert_no_neg_zero(cam.fov_y_rad, context);
    assert!(cam.distance > 0.0, "{context}: distance must be > 0");
    assert!(cam.fov_y_rad > 0.0, "{context}: fov_y_rad must be > 0");
    for (i, &c) in cam.target.iter().enumerate() {
        assert_no_neg_zero(c, &format!("{context}: target[{i}]"));
    }
    let view = cam.view_matrix();
    for (col_idx, col) in view.iter().enumerate() {
        for (row_idx, &v) in col.iter().enumerate() {
            assert!(
                v.is_finite(),
                "{context}: view_matrix[{col_idx}][{row_idx}] not finite: {v}"
            );
        }
    }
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
}

#[test]
fn scale_bar_extreme_distances_units_and_zero_panic() {
    let distances = [
        1e-6_f32,
        1e-9,
        0.0,
        -0.0,
        -1e-6,
        -5.0,
        -1e9,
        1.0,
        1e9,
        1e30,
        f32::MAX,
        f32::MIN,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ];
    let units = ["m", "cm", "mm", "km", "ft", "in", "µm", "", "   ", " mm "];
    let fovs = [
        0.0_f32,
        -0.5,
        0.001,
        45.0_f32.to_radians(),
        core::f32::consts::PI,
        f32::NAN,
        f32::INFINITY,
    ];
    let projections = [ProjectionMode::Perspective, ProjectionMode::Orthographic];

    for &proj in &projections {
        for &dist in &distances {
            for &fov in &fovs {
                let cam = OrbitCamera {
                    distance: dist,
                    fov_y_rad: fov,
                    projection: proj,
                    ..OrbitCamera::default()
                };
                for &unit in &units {
                    let m1 = compute_world_scale_bar_with_unit(&cam, 720.0, 96.0, unit);
                    let m2 = compute_world_scale_bar_with_unit(&cam, 720.0, 96.0, unit);
                    assert_eq!(m1.world_length.to_bits(), m2.world_length.to_bits());
                    assert_eq!(m1.pixel_width.to_bits(), m2.pixel_width.to_bits());
                    assert_eq!(m1.label, m2.label);

                    assert_no_neg_zero(m1.world_length, "scale_bar world_length");
                    assert_no_neg_zero(m1.pixel_width, "scale_bar pixel_width");
                    assert!(
                        m1.world_length > 0.0,
                        "world_length must be > 0 for dist={dist}"
                    );
                    assert!(
                        m1.pixel_width >= 8.0,
                        "pixel_width must be >= 8 for dist={dist}"
                    );
                    assert!(!m1.label.is_empty(), "label must not be empty");
                    assert_eq!(
                        m1.label,
                        m1.label.trim(),
                        "label must not have stray spaces"
                    );
                    assert!(
                        !m1.label.contains("NaN") && !m1.label.contains("inf"),
                        "label must not contain NaN/inf: {}",
                        m1.label
                    );
                    assert!(
                        !m1.label.starts_with('-'),
                        "label must never be negative or -0: {}",
                        m1.label
                    );
                    let trimmed_unit = unit.trim();
                    if !trimmed_unit.is_empty() {
                        assert!(
                            m1.label.ends_with(trimmed_unit),
                            "label '{}' should end with unit '{}'",
                            m1.label,
                            trimmed_unit
                        );
                    }
                }
            }
        }
    }

    // 极端视口高度与目标像素宽度（含 f32::MAX / NaN / ±Inf / 负值）均不溢出、不 panic。
    let base_cam = OrbitCamera {
        distance: 1e9,
        ..OrbitCamera::default()
    };
    for &vp_h in &[
        0.0_f32,
        -0.0,
        -500.0,
        1.0,
        720.0,
        1e20,
        f32::MAX,
        f32::NAN,
        f32::INFINITY,
    ] {
        for &target_w in &[
            0.0_f32,
            -0.0,
            -32.0,
            8.0,
            96.0,
            1e20,
            f32::MAX,
            f32::NAN,
            f32::INFINITY,
        ] {
            let m = compute_world_scale_bar(&base_cam, vp_h, target_w);
            assert_no_neg_zero(m.world_length, "extreme vp_h/target_w world_length");
            assert_no_neg_zero(m.pixel_width, "extreme vp_h/target_w pixel_width");
            assert!(m.world_length > 0.0 && m.pixel_width >= 8.0);
        }
    }

    // 极小 1e-6 与极大 1e9 距离应稳定产出科学计数法且互不相等。
    let micro = compute_world_scale_bar(
        &OrbitCamera {
            distance: 1e-6,
            ..OrbitCamera::default()
        },
        720.0,
        96.0,
    );
    let macro_scale = compute_world_scale_bar(
        &OrbitCamera {
            distance: 1e9,
            ..OrbitCamera::default()
        },
        720.0,
        96.0,
    );
    assert!(micro.world_length < 1e-5 && micro.label.contains('e'));
    assert!(macro_scale.world_length > 1e6 && macro_scale.label.contains('e'));
}

#[test]
fn camera_preset_rapid_interruption_and_idempotent_retrigger() {
    let presets = [
        ViewPreset::Front,
        ViewPreset::Right,
        ViewPreset::Top,
        ViewPreset::Left,
        ViewPreset::Back,
        ViewPreset::Bottom,
    ];

    // 1. 平滑模式下快速连续打断：未收敛前连续切换 6 预设，不产生 NaN/-0.0 且最终精确收敛。
    let mut state = Viewport3DState::new(ViewportId::new(6001));
    let normal = MotionPolicy::normal();
    for (idx, &preset) in presets.iter().enumerate() {
        let changed = state.apply_event(&Viewport3DEvent::SnapPreset(preset));
        assert!(
            changed,
            "switching to new preset {preset:?} must mutate state"
        );
        assert!(
            state.is_animating(),
            "transition to {preset:?} must animate"
        );

        // 同预设在过渡中途重复触发必须幂等（不重置进度、不产生冗余脏标记）。
        let rev_before = state.state_revision();
        let undo_before = state.undo_len();
        let cam_before = state.camera;
        assert!(
            !state.apply_event(&Viewport3DEvent::SnapPreset(preset)),
            "re-triggering active preset {preset:?} mid-transition must be idempotent"
        );
        assert_eq!(state.state_revision(), rev_before);
        assert_eq!(state.undo_len(), undo_before);
        assert_camera_bit_exact(&state.camera, &cam_before, "mid-transition retrigger");

        // 仅推进 1~2 帧后立刻被下一个预设打断。
        let ticks = (idx % 2) + 1;
        for _ in 0..ticks {
            let _ = state.tick(1.0 / 60.0, normal);
            assert_camera_clean(&state.camera, "rapid preset interruption");
        }
    }

    // 持续推进直到收敛至最后一个预设（ViewPreset::Bottom）。
    for _ in 0..240 {
        if !state.tick(1.0 / 60.0, normal) {
            break;
        }
        assert_camera_clean(&state.camera, "preset convergence");
    }
    assert!(
        state.transition.is_none(),
        "transition must converge and clear"
    );
    assert!(
        !state.is_animating(),
        "converged preset must stop animating"
    );
    let mut expected_cam = state.camera;
    expected_cam.snap_to_preset(ViewPreset::Bottom);
    assert!(
        (state.camera.orbit_yaw - expected_cam.orbit_yaw).abs() < 1e-4
            && (state.camera.orbit_pitch - expected_cam.orbit_pitch).abs() < 1e-4,
        "camera must converge to Bottom preset"
    );

    // 2. 已收敛后同预设重复触发必须幂等，且不启动冗余过渡动画。
    let rev_settled = state.state_revision();
    let undo_settled = state.undo_len();
    assert!(
        !state.apply_event(&Viewport3DEvent::SnapPreset(ViewPreset::Bottom)),
        "re-triggering settled preset must return false"
    );
    assert!(state.transition.is_none());
    assert!(!state.is_animating());
    assert_eq!(state.state_revision(), rev_settled);
    assert_eq!(state.undo_len(), undo_settled);

    // 3. 瞬切（reduced_motion）模式下快速连切与同预设重复触发。
    let mut snap_state = Viewport3DState::new(ViewportId::new(6002));
    snap_state.set_motion_policy(MotionPolicy::reduced());
    for &preset in &presets {
        assert!(snap_state.apply_event(&Viewport3DEvent::SnapPreset(preset)));
        assert!(snap_state.transition.is_none());
        assert_camera_clean(&snap_state.camera, "reduced motion snap");

        let rev = snap_state.state_revision();
        assert!(
            !snap_state.apply_event(&Viewport3DEvent::SnapPreset(preset)),
            "reduced motion duplicate preset {preset:?} must be idempotent"
        );
        assert_eq!(snap_state.state_revision(), rev);
    }

    // 4. 外部注入非有限/非正 transition.speed + 极端 dt + ZUp 切换仍安全收敛且无 NaN。
    let mut dirty_state = Viewport3DState::new(ViewportId::new(6003));
    let _ = dirty_state.apply_event(&Viewport3DEvent::SetUpAxis(UpAxis::ZUp));
    dirty_state.transition = Some(CameraPresetTransition {
        target: ViewPreset::Front,
        speed: f32::NAN,
        active: true,
    });
    assert!(dirty_state.apply_event(&Viewport3DEvent::SnapPreset(ViewPreset::Right)));
    for &dt in &[
        0.0_f32,
        -0.0,
        -1.0,
        f32::NAN,
        f32::INFINITY,
        1e-7,
        0.016,
        2.0,
    ] {
        let _ = dirty_state.tick(dt, normal);
        assert_camera_clean(&dirty_state.camera, "extreme dt tick");
    }
    assert!(dirty_state.transition.is_none());
}

#[test]
fn hud_extreme_aspect_ratios_non_overlapping_and_no_nan() {
    let cam = OrbitCamera::default();
    let desc = Viewport3DDesc::new(ViewportId::new(7001))
        .with_gizmo(cam)
        .with_toolbar(Viewport3DToolbarDesc::new())
        .with_stats_overlay(Viewport3DStatsOverlayDesc::new(
            Viewport3DStatsData::new()
                .with_counts(1024, 512)
                .with_bounds_size([2.0, 3.0, 4.0]),
        ))
        .with_scale_bar(Viewport3DScaleBarDesc::new(cam));

    let valid_rects = [
        Rect::new(0.0, 0.0, 1280.0, 720.0),
        Rect::new(0.0, 0.0, 800.0, 600.0),
        // 超宽超矮
        Rect::new(0.0, 0.0, 2560.0, 64.0),
        Rect::new(0.0, 0.0, 1920.0, 48.0),
        Rect::new(0.0, 0.0, 1280.0, 80.0),
        Rect::new(0.0, 0.0, 1280.0, 36.0),
        Rect::new(0.0, 0.0, 1280.0, 20.0),
        // 超窄超高
        Rect::new(0.0, 0.0, 300.0, 720.0),
        Rect::new(0.0, 0.0, 200.0, 720.0),
        Rect::new(0.0, 0.0, 160.0, 900.0),
        Rect::new(0.0, 0.0, 80.0, 720.0),
        Rect::new(0.0, 0.0, 24.0, 600.0),
        Rect::new(0.0, 0.0, 12.0, 600.0),
        // 极小方框与带原点偏移
        Rect::new(16.0, 24.0, 12.0, 12.0),
        Rect::new(16.0, 24.0, 6.0, 6.0),
    ];

    for host in valid_rects {
        let out = emit_viewport_3d(VIEWPORT_NODE, host, &desc, ControlState::default());

        // 所有 HUD surface 外框必须有限、无 -0.0、严格落在 host 内且两两互不重叠。
        let hud_rects: Vec<Rect> = out.surfaces.iter().map(|s| s.rect).collect();
        for (i, &r) in hud_rects.iter().enumerate() {
            assert_rect_clean(r, &format!("host {host:?} hud surface[{i}]"));
            assert_rect_inside(r, host, &format!("host {host:?} hud surface[{i}]"));
        }
        for i in 0..hud_rects.len() {
            for j in (i + 1)..hud_rects.len() {
                assert!(
                    !rects_strictly_overlap(hud_rects[i], hud_rects[j]),
                    "host {host:?}: HUD surfaces[{i}] ({:?}) and [{j}] ({:?}) must not overlap",
                    hud_rects[i],
                    hud_rects[j]
                );
            }
        }

        // 所有 sub_hits 与 hit 矩形必须有限且无 NaN。
        if let Some(hit) = &out.hit {
            assert_rect_clean(hit.bounds, "viewport main hit");
        }
        for (idx, sh) in out.sub_hits.iter().enumerate() {
            assert_rect_clean(sh.bounds, &format!("host {host:?} sub_hit[{idx}]"));
        }

        // 工具栏自身 8 个按钮在所有纵横比下必须严格落在 pill 内且两两互不重叠。
        let tb_desc = Viewport3DToolbarDesc::new();
        let pill = tb_desc.toolbar_rect(host);
        assert_rect_clean(pill, &format!("toolbar_rect for {host:?}"));
        assert_rect_inside(pill, host, &format!("toolbar_rect for {host:?}"));
        let btns = Viewport3DToolbarDesc::button_rects_in_pill(pill);
        for (idx, &btn) in btns.iter().enumerate() {
            assert_rect_clean(btn, &format!("toolbar btn[{idx}] for {host:?}"));
            assert_rect_inside(btn, pill, &format!("toolbar btn[{idx}] for {host:?}"));
            if idx + 1 < btns.len() {
                assert!(
                    btn.max().x <= btns[idx + 1].origin.x + 1e-3,
                    "host {host:?}: toolbar btn[{idx}] ({btn:?}) overlaps btn[{}] ({:?})",
                    idx + 1,
                    btns[idx + 1]
                );
            }
        }
    }

    // 常规 1280x720 下 4 个内置 HUD 必须全部保留发射（零退化）。
    let standard_out = emit_viewport_3d(
        VIEWPORT_NODE,
        Rect::new(0.0, 0.0, 1280.0, 720.0),
        &desc,
        ControlState::default(),
    );
    assert_eq!(
        standard_out.surfaces.len(),
        4,
        "1280x720 viewport must emit all 4 HUD surfaces without dropping any"
    );

    // 零宽高、负宽高、NaN/Inf 视口必须零 panic 且无 NaN 坐标。
    let degenerate_rects = [
        Rect::new(0.0, 0.0, 0.0, 0.0),
        Rect::new(-0.0, -0.0, 0.0, 720.0),
        Rect::new(0.0, 0.0, 1280.0, 0.0),
        Rect::new(0.0, 0.0, -100.0, 200.0),
        Rect::new(f32::NAN, 0.0, 800.0, 600.0),
        Rect::new(0.0, f32::INFINITY, 800.0, 600.0),
        Rect::new(0.0, 0.0, f32::NAN, 600.0),
        Rect::new(0.0, 0.0, 800.0, f32::INFINITY),
    ];

    let tb = Viewport3DToolbarDesc::new();
    let sb = Viewport3DScaleBarDesc::new(cam);
    let st = Viewport3DStatsOverlayDesc::new(Viewport3DStatsData::default());

    for bad in degenerate_rects {
        let out = emit_viewport_3d(VIEWPORT_NODE, bad, &desc, ControlState::default());
        assert!(out.primitives.is_empty());
        assert!(out.hit.is_none());
        assert!(out.sub_hits.is_empty());

        assert!(
            emit_viewport_3d_toolbar(1, bad, &tb, ControlState::default())
                .primitives
                .is_empty()
        );
        assert!(
            emit_viewport_3d_scale_bar(2, bad, &sb, ControlState::default())
                .primitives
                .is_empty()
        );
        assert!(
            emit_viewport_3d_stats_overlay(3, bad, &st, ControlState::default())
                .primitives
                .is_empty()
        );

        let pill = tb.toolbar_rect(bad);
        assert_rect_clean(pill, "degenerate toolbar_rect");
        for btn in Viewport3DToolbarDesc::button_rects_in_pill(pill) {
            assert_rect_clean(btn, "degenerate button_rects_in_pill");
        }
        assert_rect_clean(sb.scale_bar_rect(bad), "degenerate scale_bar_rect");
        assert_rect_clean(st.overlay_rect(bad), "degenerate overlay_rect");
        assert_rect_clean(st.toggle_rect(bad), "degenerate toggle_rect");
    }

    // 手动传入非有限 metrics 给 scale_bar_rect_for_metrics 与非有限 outer 给 toggle_rect_for_layout。
    let poisoned_metrics = Viewport3DScaleBarMetrics {
        world_length: f32::NAN,
        pixel_width: f32::INFINITY,
        label: String::new(),
    };
    let safe_sb_rect =
        sb.scale_bar_rect_for_metrics(Rect::new(0.0, 0.0, 640.0, 480.0), &poisoned_metrics);
    assert_rect_clean(safe_sb_rect, "poisoned metrics scale_bar_rect_for_metrics");

    let safe_toggle =
        Viewport3DStatsOverlayDesc::toggle_rect_for_layout(Rect::new(-0.0, -0.0, 6.0, 8.0), true);
    assert_rect_clean(safe_toggle, "tiny expanded toggle_rect_for_layout");
}

#[test]
fn negative_zero_normalization_across_camera_and_hud() {
    let mut state = Viewport3DState::new(ViewportId::new(8001));
    assert!(state.apply_event(&Viewport3DEvent::SetCameraPose {
        yaw: -0.0,
        pitch: -0.0,
        distance: 3.0,
        target: [-0.0, -0.0, -0.0],
        fov_y_rad: 45.0_f32.to_radians(),
    }));
    assert_camera_clean(&state.camera, "SetCameraPose with -0.0");

    // 比例尺在 distance = -0.0、margin = -0.0 下无负零。
    let sb_desc = Viewport3DScaleBarDesc::new(OrbitCamera {
        distance: -0.0,
        ..OrbitCamera::default()
    })
    .with_margin(-0.0)
    .with_anchor(Viewport3DHudAnchor::BottomRight);
    let metrics = sb_desc.metrics(Rect::new(-0.0, -0.0, 640.0, 480.0));
    assert_no_neg_zero(
        metrics.world_length,
        "neg-zero distance scale bar world_length",
    );
    assert_no_neg_zero(
        metrics.pixel_width,
        "neg-zero distance scale bar pixel_width",
    );
    assert_rect_clean(
        sb_desc.scale_bar_rect_for_metrics(Rect::new(-0.0, -0.0, 640.0, 480.0), &metrics),
        "neg-zero scale bar rect",
    );

    // 统计叠层在 bounds_size = [-0.0; 3] 与 render_scale = -0.0 下绝不格式化为 "-0.0"。
    let stats_desc = Viewport3DStatsOverlayDesc::new(
        Viewport3DStatsData::new()
            .with_bounds_size([-0.0, -0.0, -0.0])
            .with_render_scale(-0.0),
    )
    .with_margin(-0.0);
    let lines = stats_desc.formatted_lines();
    for line in &lines {
        assert!(
            !line.contains("-0.0"),
            "stats line must not contain -0.0: {line}"
        );
    }
    assert_rect_clean(
        stats_desc.overlay_rect(Rect::new(-0.0, -0.0, 640.0, 480.0)),
        "neg-zero stats overlay rect",
    );

    // 工具栏在 -0.0 原点与 -0.0 边距下无负零。
    let tb_desc = Viewport3DToolbarDesc::new().with_margin(-0.0);
    let pill = tb_desc.toolbar_rect(Rect::new(-0.0, -0.0, 640.0, 480.0));
    assert_rect_clean(pill, "neg-zero toolbar pill");
    for btn in Viewport3DToolbarDesc::button_rects_in_pill(pill) {
        assert_rect_clean(btn, "neg-zero toolbar btn");
    }
}

#[derive(Debug, PartialEq)]
struct Replay500Digest {
    final_camera: OrbitCamera,
    final_angular_velocity_bits: [u32; 2],
    final_render_scale_bits: u32,
    final_revision: u64,
    step_scale_hashes: Vec<(u32, u32, String)>,
    step_hud_surface_bits: Vec<Vec<[u32; 4]>>,
}

fn run_500_step_replay(seed: u64) -> Replay500Digest {
    let mut rng = XorShift64::new(seed);
    let mut state = Viewport3DState::new(ViewportId::new(9001))
        .with_bounds([-2.5, -1.5, -2.5], [2.5, 3.5, 2.5]);
    let policy = MotionPolicy::normal();
    let presets = [
        ViewPreset::Front,
        ViewPreset::Back,
        ViewPreset::Left,
        ViewPreset::Right,
        ViewPreset::Top,
        ViewPreset::Bottom,
    ];
    let units = ["m", "cm", "mm", "km", "ft", ""];
    let host_cycle = [
        Rect::new(0.0, 0.0, 1280.0, 720.0),
        Rect::new(0.0, 0.0, 300.0, 720.0),
        Rect::new(0.0, 0.0, 1920.0, 72.0),
        Rect::new(0.0, 0.0, 180.0, 640.0),
        Rect::new(0.0, 0.0, 800.0, 600.0),
    ];

    let mut step_scale_hashes = Vec::with_capacity(500);
    let mut step_hud_surface_bits = Vec::with_capacity(500);

    for step in 0..500_usize {
        let op = rng.next_u64() % 12;
        match op {
            // 0..=2: 相机预设快速切换（含偶发同预设重复触发）
            0..=2 => {
                let preset = presets[(rng.next_u64() as usize) % presets.len()];
                let _ = state.apply_event(&Viewport3DEvent::SnapPreset(preset));
                if step % 5 == 0 {
                    let _ = state.apply_event(&Viewport3DEvent::SnapPreset(preset));
                }
            }
            // 3..=5: 工具栏 8 项动作循环触发
            3..=5 => {
                let action = Viewport3DToolbarAction::ALL
                    [(rng.next_u64() as usize) % Viewport3DToolbarAction::ALL.len()];
                let ev = toolbar_action_to_event(action, state.shading_mode);
                let _ = state.apply_event(&ev);
            }
            // 6..=8: 轨道/平移/缩放手势
            6 => {
                let _ =
                    state.apply_event(&Viewport3DEvent::Gesture(Viewport3DGesture::OrbitDelta {
                        dx: rng.next_f32_signed(32.0),
                        dy: rng.next_f32_signed(24.0),
                    }));
            }
            7 => {
                let _ = state.apply_event(&Viewport3DEvent::Gesture(Viewport3DGesture::PanDelta {
                    dx: rng.next_f32_signed(20.0),
                    dy: rng.next_f32_signed(20.0),
                }));
            }
            8 => {
                let _ =
                    state.apply_event(&Viewport3DEvent::Gesture(Viewport3DGesture::ZoomDelta {
                        delta: rng.next_f32_signed(3.0),
                    }));
            }
            // 9: 切换上轴
            9 => {
                let next_up = if state.up_axis() == UpAxis::YUp {
                    UpAxis::ZUp
                } else {
                    UpAxis::YUp
                };
                let _ = state.apply_event(&Viewport3DEvent::SetUpAxis(next_up));
            }
            // 10: Undo / Redo 交替
            10 => {
                if step % 2 == 0 {
                    let _ = state.apply_event(&Viewport3DEvent::Undo);
                } else {
                    let _ = state.apply_event(&Viewport3DEvent::Redo);
                }
            }
            // 11: 连续多帧推进过渡或惯性
            _ => {
                let _ = state.tick(1.0 / 60.0, policy);
            }
        }

        // 每步统一推进 1 帧并校验相机无 NaN / 无 -0.0。
        let _ = state.tick(1.0 / 60.0, policy);
        assert_camera_clean(&state.camera, &format!("replay step {step}"));

        let host = host_cycle[step % host_cycle.len()];
        let unit = units[step % units.len()];
        let metrics = compute_world_scale_bar_with_unit(&state.camera, host.height(), 96.0, unit);
        assert_no_neg_zero(metrics.world_length, "replay scale world_length");
        assert_no_neg_zero(metrics.pixel_width, "replay scale pixel_width");
        step_scale_hashes.push((
            metrics.world_length.to_bits(),
            metrics.pixel_width.to_bits(),
            metrics.label,
        ));

        let vp_desc = Viewport3DDesc::new(state.viewport_id)
            .with_gizmo_desc(
                OrientationGizmo3DDesc::new(state.camera).with_corner(GizmoCorner::TopRight),
            )
            .with_toolbar(
                Viewport3DToolbarDesc::new()
                    .with_shading_mode(state.shading_mode)
                    .with_projection(state.camera.projection)
                    .with_show_grid(state.display.show_grid)
                    .with_show_aabb(state.display.show_aabb)
                    .with_turntable_enabled(state.turntable_enabled)
                    .with_camera_inspector_open(state.camera_inspector_open),
            )
            .with_stats_overlay(
                Viewport3DStatsOverlayDesc::new(
                    Viewport3DStatsData::new()
                        .with_counts(4096, 2048)
                        .with_bounds_size([5.0, 5.0, 5.0])
                        .with_render_scale(state.active_render_scale)
                        .with_projection(state.camera.projection),
                )
                .with_expanded_override(if state.stats_collapsed {
                    Some(false)
                } else {
                    None
                }),
            )
            .with_scale_bar(Viewport3DScaleBarDesc::new(state.camera).with_unit_label(unit));

        let out = emit_viewport_3d(VIEWPORT_NODE, host, &vp_desc, ControlState::default());
        let mut rects = Vec::with_capacity(out.surfaces.len());
        let mut bits = Vec::with_capacity(out.surfaces.len());
        for s in &out.surfaces {
            assert_rect_clean(s.rect, &format!("replay step {step} hud surface"));
            assert_rect_inside(s.rect, host, &format!("replay step {step} hud surface"));
            for prev in &rects {
                assert!(
                    !rects_strictly_overlap(*prev, s.rect),
                    "replay step {step} host {host:?}: HUD overlap {:?} vs {:?}",
                    prev,
                    s.rect
                );
            }
            rects.push(s.rect);
            bits.push([
                s.rect.origin.x.to_bits(),
                s.rect.origin.y.to_bits(),
                s.rect.size.x.to_bits(),
                s.rect.size.y.to_bits(),
            ]);
        }
        step_hud_surface_bits.push(bits);
    }

    Replay500Digest {
        final_camera: state.camera,
        final_angular_velocity_bits: [
            state.angular_velocity[0].to_bits(),
            state.angular_velocity[1].to_bits(),
        ],
        final_render_scale_bits: state.active_render_scale.to_bits(),
        final_revision: state.state_revision(),
        step_scale_hashes,
        step_hud_surface_bits,
    }
}

#[test]
fn replay_500_step_state_machine_bit_exact() {
    let run_a = run_500_step_replay(0x5A17_2026_0005);
    let run_b = run_500_step_replay(0x5A17_2026_0005);

    assert_camera_bit_exact(&run_a.final_camera, &run_b.final_camera, "500-step replay");
    assert_eq!(
        run_a.final_angular_velocity_bits,
        run_b.final_angular_velocity_bits
    );
    assert_eq!(run_a.final_render_scale_bits, run_b.final_render_scale_bits);
    assert_eq!(run_a.final_revision, run_b.final_revision);
    assert_eq!(run_a.step_scale_hashes, run_b.step_scale_hashes);
    assert_eq!(run_a.step_hud_surface_bits, run_b.step_hud_surface_bits);
}
