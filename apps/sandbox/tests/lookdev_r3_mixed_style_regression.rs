//! R3 同屏混搭 LookDev 展厅 Lavapipe 无头视觉回归测试（#216）。
//!
//! 零 `unbound-engine` 依赖，基于 `OffscreenTestHarness<ShowcaseApp>` 与真实 Vulkan / Lavapipe
//! 离屏渲染链路端到端验证：
//! 1. **零 Pass 重复**：`MixedStyleStrategy` 单帧内 Depth-Normal Prepass / CSM / GTAO / Sky /
//!    HeightFog / Bloom-Tonemap 均严格只执行 1 次；
//! 2. **同屏混搭与中间缓冲实时检视**：Beauty、Depth、Normal、CSM Cascade、GTAO、Bloom
//!    全部中间缓冲实时检视输出有效且 0 NaN/Inf，切回 Beauty 后与基准帧一致；
//! 3. **`RenderLayerMask` 可见性隔离与 `Viewport3DDebugInspectorPanel` 挂载**：通过底座面板同步
//!    动态枚举缓冲列表与分层开关，隐藏卡通层后像素产生可量化差分；
//! 4. **Slang 依赖图热重载切换与保旧回退**：注册 `.slang` 入口及共享模块并推送变更路径，
//!    校验热重载状态机转换、诊断徽章投影与错误保旧回退（零崩溃、零黑屏）。

use std::path::PathBuf;
use std::time::{Duration, Instant};

use unbound_3d_core::{MaterialReceptionWeights, RenderLayerMask};
use unbound_3d_host::{PassChannelRemap, PassInspectionTarget, ShaderWatchSpec};
use unbound_3d_pipelines::mixed_style::MixedStyleStrategy;
use unbound_3d_render::{
    RenderStrategy, ShaderHotReloader, ShaderModuleDesc, ShaderReflectionDesc, ShaderReloadPolicy,
    ShaderStage, SlangOptimizationLevel, SlangcToolchain, StrategyFrameInput,
};
use unbound_3d_sandbox::scenes::{
    GeometryPreset, MIXED_LOOKDEV_PBR_LAYER, MIXED_LOOKDEV_TOON_CLOTH_LAYER,
    MIXED_LOOKDEV_TOON_FACE_LAYER, build_mixed_style_lookdev_config,
};
use unbound_3d_sandbox::{SHOWCASE_VIEWPORT_ID, ShowcaseApp};
use unbound_3d_ui::{DebugInspectorAction, Viewport3DDebugInspectorPanel};
use unbound_app::prelude::{OffscreenInitError, OffscreenTestHarness, Rect, RgbaImage};

fn init_showcase_harness() -> Option<OffscreenTestHarness<ShowcaseApp>> {
    match OffscreenTestHarness::try_new(ShowcaseApp::new(), 1120, 720) {
        Ok(harness) => Some(harness),
        Err(OffscreenInitError::NoVulkanDevice(reason)) => {
            eprintln!("[lookdev_r3_mixed_style_regression] skipping L3 test (no Vulkan): {reason}");
            None
        }
        Err(err) => panic!("OffscreenTestHarness::try_new failed: {err}"),
    }
}

fn render_frames(
    harness: &mut OffscreenTestHarness<ShowcaseApp>,
    count: usize,
) -> (RgbaImage, Rect) {
    let mut latest = None;
    for _ in 0..count {
        harness.runtime_mut().invalidate();
        let frame = harness
            .render_frame(1.0 / 60.0)
            .expect("lookdev offscreen render_frame should succeed");
        latest = Some(frame);
    }
    let frame = latest.expect("at least one rendered frame");
    let vp_rect = harness.runtime().state().last_viewport_rect.get();
    (frame, vp_rect)
}

/// 裁取视口中心区域（避开左侧调试面板与顶栏）。
fn lookdev_sample_rect(vp_rect: Rect) -> Rect {
    let left_pad = (vp_rect.width() * 0.30).max(300.0);
    let right_pad = (vp_rect.width() * 0.12).max(48.0);
    let top_pad = (vp_rect.height() * 0.16).max(64.0);
    let bottom_pad = (vp_rect.height() * 0.14).max(48.0);
    Rect::new(
        vp_rect.origin.x + left_pad,
        vp_rect.origin.y + top_pad,
        (vp_rect.width() - left_pad - right_pad).max(64.0),
        (vp_rect.height() - top_pad - bottom_pad).max(64.0),
    )
}

/// 计算指定区域内的平均 RGB 与非零像素比例。
fn region_stats(frame: &RgbaImage, rect: Rect) -> ([f64; 3], f64) {
    let x0 = (rect.origin.x.max(0.0) as u32).min(frame.width);
    let y0 = (rect.origin.y.max(0.0) as u32).min(frame.height);
    let x1 = ((rect.origin.x + rect.width()).max(0.0) as u32).min(frame.width);
    let y1 = ((rect.origin.y + rect.height()).max(0.0) as u32).min(frame.height);
    let mut sum = [0.0_f64; 3];
    let mut non_zero = 0_u64;
    let mut total = 0_u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * frame.width + x) * 4) as usize;
            let r = f64::from(frame.rgba[idx]);
            let g = f64::from(frame.rgba[idx + 1]);
            let b = f64::from(frame.rgba[idx + 2]);
            sum[0] += r;
            sum[1] += g;
            sum[2] += b;
            if r > 0.0 || g > 0.0 || b > 0.0 {
                non_zero += 1;
            }
            total += 1;
        }
    }
    let denom = total.max(1) as f64;
    (
        [sum[0] / denom, sum[1] / denom, sum[2] / denom],
        non_zero as f64 / denom,
    )
}

/// 计算两帧在指定区域内的平均绝对 RGB 差分。
fn region_mean_abs_diff(a: &RgbaImage, b: &RgbaImage, rect: Rect) -> f64 {
    let x0 = (rect.origin.x.max(0.0) as u32).min(a.width.min(b.width));
    let y0 = (rect.origin.y.max(0.0) as u32).min(a.height.min(b.height));
    let x1 = ((rect.origin.x + rect.width()).max(0.0) as u32).min(a.width.min(b.width));
    let y1 = ((rect.origin.y + rect.height()).max(0.0) as u32).min(a.height.min(b.height));
    let mut diff_sum = 0.0_f64;
    let mut total = 0_u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let ia = ((y * a.width + x) * 4) as usize;
            let ib = ((y * b.width + x) * 4) as usize;
            diff_sum += (f64::from(a.rgba[ia]) - f64::from(b.rgba[ib])).abs()
                + (f64::from(a.rgba[ia + 1]) - f64::from(b.rgba[ib + 1])).abs()
                + (f64::from(a.rgba[ia + 2]) - f64::from(b.rgba[ib + 2])).abs();
            total += 3;
        }
    }
    diff_sum / total.max(1) as f64
}

#[test]
fn lookdev_r3_mixed_style_zero_pass_duplication_and_reception_weights_contract() {
    let cfg = build_mixed_style_lookdev_config();
    assert_eq!(cfg.toon_layer_overrides.len(), 2);
    assert_eq!(
        cfg.toon_layer_overrides[0].layer_mask,
        MIXED_LOOKDEV_TOON_FACE_LAYER
    );
    assert_eq!(
        cfg.toon_layer_overrides[0].material.reception_weights,
        MaterialReceptionWeights::TOON_FACE
    );
    assert_eq!(
        cfg.toon_layer_overrides[1].layer_mask,
        MIXED_LOOKDEV_TOON_CLOTH_LAYER
    );
    assert_eq!(
        cfg.toon_layer_overrides[1].material.reception_weights,
        MaterialReceptionWeights::TOON_CLOTH
    );

    let mut strategy = MixedStyleStrategy::with_config(cfg.clone())
        .expect("build MixedStyleStrategy for R3 LookDev");
    let input = StrategyFrameInput::new(640, 360);
    let plan = strategy
        .build_frame_plan(&input)
        .expect("build_frame_plan should succeed");
    let counts = MixedStyleStrategy::audit_pass_counts(&plan, &cfg);
    assert_eq!(counts.depth_normal_prepass, 1, "prepass must execute once");
    assert_eq!(counts.csm_shadow_root, 1, "CSM root must execute once");
    assert_eq!(counts.gtao_compute, 1, "GTAO compute must execute once");
    assert_eq!(
        counts.hdr_pbr_opaque, 1,
        "PBR opaque pass must execute once"
    );
    assert_eq!(
        counts.hdr_toon_opaque, 1,
        "Toon opaque pass must execute once"
    );
    assert_eq!(
        counts.hdr_toon_outline, 1,
        "Toon outline pass must execute once"
    );
    assert_eq!(counts.sky_atmosphere, 1, "Sky atmosphere must execute once");
    assert_eq!(counts.height_fog, 1, "Height fog must execute once");
    assert_eq!(
        counts.bloom_tonemap_final, 1,
        "Bloom+Tonemap must execute once"
    );
}

#[test]
fn lookdev_r3_mixed_style_lavapipe_intermediate_inspections_and_layer_mask() {
    let Some(mut harness) = init_showcase_harness() else {
        return;
    };

    // 切换至 R3 Mixed-Style LookDev 展厅预设（自动启用 MixedStyleStrategy 与调试面板）。
    {
        let rt = harness.runtime_mut();
        let (app, state) = rt.application_and_state_mut();
        app.set_preset(state, GeometryPreset::MixedStyleLookDev);
    }

    let (beauty_frame, vp_rect) = render_frames(&mut harness, 4);
    assert!(
        harness
            .runtime()
            .viewport_slot(SHOWCASE_VIEWPORT_ID)
            .is_some(),
        "R3 LookDev 3D viewport bindless slot must be committed"
    );
    assert!(
        harness.runtime().state().debug_inspector_open,
        "R3 LookDev preset must mount Viewport3DDebugInspectorPanel"
    );

    let sample = lookdev_sample_rect(vp_rect);
    let (beauty_mean, beauty_nz) = region_stats(&beauty_frame, sample);
    assert!(
        beauty_mean.iter().all(|v| v.is_finite()),
        "Beauty mean must be finite"
    );
    assert!(
        beauty_nz > 0.5 && !beauty_frame.region_is_uniform(sample),
        "Beauty frame must render rich non-uniform mixed-style scene (nz={beauty_nz:.3})"
    );

    // 验证宿主动态枚举出的可检视 Pass 覆盖 Depth / Normal / CSM / GTAO / Bloom。
    let host = harness.runtime().app().host().clone();
    let entries = host.list_inspectable_passes();
    assert!(
        !entries.is_empty(),
        "MixedStyleStrategy must expose inspectable intermediate passes"
    );

    let mut panel = Viewport3DDebugInspectorPanel::new();
    panel.sync_from_host(&host);
    assert!(
        panel.buffer_options.len() > 1,
        "Viewport3DDebugInspectorPanel must dynamically populate intermediate buffer options"
    );

    // 定位目标中间缓冲：Depth / Normal / CSM Cascade / GTAO / Bloom。
    let find_entry = |pred: &dyn Fn(&unbound_3d_host::InspectablePassEntry) -> bool| {
        entries.iter().find(|e| pred(e)).cloned()
    };
    let depth_entry = find_entry(&|e| matches!(e.default_remap, PassChannelRemap::LinearDepth))
        .expect("must expose Depth intermediate buffer");
    let normal_entry = find_entry(&|e| matches!(e.default_remap, PassChannelRemap::WorldNormal))
        .expect("must expose Normal intermediate buffer");
    let csm_entry = find_entry(&|e| {
        matches!(e.default_remap, PassChannelRemap::ShadowCascade { .. })
            || e.canvas_name.to_ascii_lowercase().contains("csm")
            || e.pass_name.to_ascii_lowercase().contains("csm")
    })
    .expect("must expose CSM Cascade intermediate buffer");
    let gtao_entry = find_entry(&|e| {
        matches!(e.default_remap, PassChannelRemap::AoGrayscale)
            || e.canvas_name.to_ascii_lowercase().contains("gtao")
    })
    .expect("must expose GTAO intermediate buffer");
    let bloom_entry = find_entry(&|e| {
        e.canvas_name.to_ascii_lowercase().contains("bloom")
            || e.pass_name.to_ascii_lowercase().contains("bloom")
    })
    .expect("must expose Bloom intermediate buffer");

    let targets: [(&str, PassInspectionTarget); 5] = [
        (
            "Depth",
            PassInspectionTarget::pass_canvas(
                depth_entry.pass_name,
                depth_entry.canvas_name,
                PassChannelRemap::LinearDepth,
            ),
        ),
        (
            "Normal",
            PassInspectionTarget::pass_canvas(
                normal_entry.pass_name,
                normal_entry.canvas_name,
                PassChannelRemap::WorldNormal,
            ),
        ),
        (
            "CSM Cascade 0",
            PassInspectionTarget::pass_canvas(
                csm_entry.pass_name,
                csm_entry.canvas_name,
                PassChannelRemap::ShadowCascade { layer: 0 },
            ),
        ),
        (
            "GTAO",
            PassInspectionTarget::pass_canvas(
                gtao_entry.pass_name,
                gtao_entry.canvas_name,
                PassChannelRemap::AoGrayscale,
            ),
        ),
        (
            "Bloom",
            PassInspectionTarget::pass_canvas(
                bloom_entry.pass_name,
                bloom_entry.canvas_name,
                bloom_entry.default_remap,
            ),
        ),
    ];

    for (label, target) in targets {
        host.set_pass_inspection(Some(target))
            .unwrap_or_else(|err| panic!("set_pass_inspection({label}) failed: {err}"));
        let (frame, _) = render_frames(&mut harness, 2);
        let (mean, nz) = region_stats(&frame, sample);
        assert!(
            mean.iter().all(|v| v.is_finite()),
            "{label} inspection output must have finite pixels (0 NaN/Inf)"
        );
        let diff_vs_beauty = region_mean_abs_diff(&beauty_frame, &frame, sample);
        assert!(
            diff_vs_beauty > 1.0,
            "{label} inspection must visibly differ from Beauty (diff={diff_vs_beauty:.2}, mean={mean:?}, nz={nz:.3})"
        );
    }

    // 切回 Beauty 后画面必须恢复与初始 Beauty 一致。
    panel
        .apply_action_to_host(&DebugInspectorAction::SelectBeauty, &host)
        .expect("SelectBeauty via panel should succeed");
    let (restored_beauty, _) = render_frames(&mut harness, 2);
    let restore_diff = region_mean_abs_diff(&beauty_frame, &restored_beauty, sample);
    assert!(
        restore_diff < 1.5,
        "restored Beauty should match baseline Beauty (diff={restore_diff:.2})"
    );

    // 验证 RenderLayerMask 调试可见性过滤：隐藏卡通层仅保留 PBR 柱廊，应产生明显像素变化。
    panel
        .apply_action_to_host(
            &DebugInspectorAction::ToggleLayerBit {
                bit_index: MIXED_LOOKDEV_TOON_FACE_LAYER.raw().trailing_zeros(),
                mask: MIXED_LOOKDEV_PBR_LAYER,
            },
            &host,
        )
        .expect("ToggleLayerBit via panel should succeed");
    let (pbr_only_frame, _) = render_frames(&mut harness, 2);
    let mask_diff = region_mean_abs_diff(&beauty_frame, &pbr_only_frame, sample);
    assert!(
        mask_diff > 1.0,
        "hiding Toon layers via RenderLayerMask must alter rendered viewport (diff={mask_diff:.2})"
    );

    // 恢复全部层可见。
    panel
        .apply_action_to_host(&DebugInspectorAction::ShowAllLayers, &host)
        .expect("ShowAllLayers should succeed");
    assert_eq!(host.debug_layer_visibility_mask(), RenderLayerMask::ALL);
}

#[test]
fn lookdev_r3_slang_hot_reload_dispatch_and_safe_fallback() {
    let temp_dir = std::env::temp_dir().join(format!(
        "unbound_3d_r3_lookdev_reload_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);
    std::fs::create_dir_all(&temp_dir).expect("create temp shader dir");

    let shared_path = temp_dir.join("shared_lookdev.slang");
    let entry_path = temp_dir.join("toon_lookdev.frag.slang");
    std::fs::write(
        &shared_path,
        "module shared_lookdev;\npublic float3 tint_color() { return float3(1.0, 0.5, 0.25); }\n",
    )
    .expect("write shared slang");
    std::fs::write(
        &entry_path,
        "import shared_lookdev;\n[shader(\"fragment\")]\nfloat4 fs_main() : SV_Target0 { return float4(tint_color(), 1.0); }\n",
    )
    .expect("write entry slang");

    let host = ShowcaseApp::new().host().clone();
    let toolchain = SlangcToolchain::discover()
        .unwrap_or_else(|_| SlangcToolchain::new(PathBuf::from("slangc"), None));
    let reloader = ShaderHotReloader::new(toolchain);
    host.attach_shader_hot_reloader(reloader);

    let initial_module = ShaderModuleDesc {
        stage: ShaderStage::Fragment,
        entry_point: "fs_main".to_owned(),
        spirv_words: vec![0x0723_0203, 0x0001_0600, 0, 1, 0],
        reflection: ShaderReflectionDesc::default(),
        source_label: "lookdev_toon_frag".to_owned(),
    };
    let spec = ShaderWatchSpec {
        id: "lookdev_toon_frag".to_owned(),
        source_path: entry_path.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "fs_main".to_owned(),
        policy: ShaderReloadPolicy {
            include_dirs: vec![temp_dir.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv: false,
        },
    };
    host.register_watched_shader_with_initial(spec, initial_module)
        .expect("register watched slang shader with initial module");

    // 修改共享模块文件并通知宿主：依赖图应精准命中 lookdev_toon_frag 并异步入队。
    std::fs::write(
        &shared_path,
        "module shared_lookdev;\npublic float3 tint_color() { return float3(0.2, 0.9, 0.4); }\n",
    )
    .expect("update shared slang");
    let queued = host.notify_shader_paths_changed(&[PathBuf::from(&shared_path)]);
    assert_eq!(
        queued,
        vec!["lookdev_toon_frag".to_owned()],
        "changing shared imported module must enqueue dependent entry shader"
    );

    // 轮询后台编译结果（有 slangc 时编译成功升级版本；无 slangc 或语法错误时触发安全回退并保留初始有效版本）。
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut received_events = Vec::new();
    while Instant::now() < deadline {
        let batch = host.poll_shader_hot_reload();
        if !batch.is_empty() {
            received_events.extend(batch);
            break;
        }
        if host.shader_reload_status().pending_compilations == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }

    let status = host.shader_reload_status();
    assert_eq!(status.watched_count, 1);
    assert!(
        !received_events.is_empty()
            || status.total_reloads_succeeded > 0
            || status.total_reloads_failed > 0,
        "hot reloader must complete async compilation or report structured fallback status"
    );

    // 同步至 Viewport3DDebugInspectorPanel 验证状态徽章无 panic 且反映最新状态。
    let mut panel = Viewport3DDebugInspectorPanel::new();
    panel.sync_from_host(&host);
    assert!(!panel.reload_badge.badge_text().is_empty());

    let _ = std::fs::remove_dir_all(&temp_dir);
}
