use std::path::PathBuf;

use unbound_3d_core::{
    CameraProjection, CameraState, MaterialHandle, MaterialReceptionWeights, PbrVertex,
    RenderLayerMask, ToonMaterial,
};
use unbound_3d_pipelines::passes::{HiZPyramidConfig, SsrConfig};
use unbound_3d_pipelines::{
    GiProbeBindings, IntermediateCaptureInspector, MIXED_HDR_OUTLINE_PASS_NAME,
    MIXED_HDR_PBR_PASS_NAME, MIXED_HDR_TOON_PASS_NAME, MixedStyleConfig, MixedStyleStrategy,
    PassCaptureRequestSet, ToonLayerOverride, compute_rgba8_channel_stats,
};
use unbound_3d_render::{
    CanvasLifetime, HistoryResetReason, MeshId, OffscreenGraphSession, RenderPassStatus,
    RenderStrategy, RenderableInstanceEntry, ShaderStage, SlangOptimizationLevel,
    SlangcCompileRequest, SlangcToolchain, StrategyFrameInput, builtin_slang_module_root,
};

fn slangc_is_required() -> bool {
    std::env::var("UNBOUND_REQUIRE_SLANGC")
        .map(|value| {
            let trimmed = value.trim();
            !trimmed.is_empty() && trimmed != "0"
        })
        .unwrap_or(false)
}

fn discover_slangc_or_skip() -> Option<SlangcToolchain> {
    match SlangcToolchain::discover() {
        Ok(toolchain) => Some(toolchain),
        Err(err) if slangc_is_required() => {
            panic!("UNBOUND_REQUIRE_SLANGC is set, but SlangcToolchain::discover() failed: {err}");
        }
        Err(_) => None,
    }
}

fn build_quad(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 3],
) -> (Vec<PbrVertex>, Vec<u32>) {
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let v = |position: [f32; 3], uv0: [f32; 2]| PbrVertex {
        position,
        normal,
        uv0,
        tangent,
        color,
        pad: 0.0,
    };
    let vertices = vec![
        v(p0, [0.0, 1.0]),
        v(p1, [1.0, 1.0]),
        v(p2, [1.0, 0.0]),
        v(p3, [0.0, 0.0]),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    (vertices, indices)
}

fn build_box(min: [f32; 3], max: [f32; 3], color: [f32; 3]) -> (Vec<PbrVertex>, Vec<u32>) {
    let cx = 0.5 * (min[0] + max[0]);
    let cy = 0.5 * (min[1] + max[1]);
    let cz = 0.5 * (min[2] + max[2]);

    let corners = [
        [min[0], min[1], max[2]],
        [max[0], min[1], max[2]],
        [max[0], max[1], max[2]],
        [min[0], max[1], max[2]],
        [min[0], min[1], min[2]],
        [max[0], min[1], min[2]],
        [max[0], max[1], min[2]],
        [min[0], max[1], min[2]],
    ];

    let vertices: Vec<PbrVertex> = corners
        .iter()
        .map(|&p| {
            let dx = p[0] - cx;
            let dy = p[1] - cy;
            let dz = p[2] - cz;
            let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-6);
            PbrVertex {
                position: p,
                normal: [dx / len, dy / len, dz / len],
                uv0: [0.5, 0.5],
                tangent: [1.0, 0.0, 0.0, 1.0],
                color,
                pad: 0.0,
            }
        })
        .collect();

    let indices = vec![
        0, 1, 2, 0, 2, 3, 5, 4, 7, 5, 7, 6, 4, 0, 3, 4, 3, 7, 1, 5, 6, 1, 6, 2, 3, 2, 6, 3, 6, 7,
        4, 5, 1, 4, 1, 0,
    ];
    (vertices, indices)
}

fn mixed_test_camera() -> CameraState {
    CameraState {
        position: [0.0, 0.05, 3.2],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 40.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 50.0_f32.to_radians(),
        },
    }
}

fn region_mean_rgb(
    rgba8: &[u8],
    width: u32,
    height: u32,
    u0: f32,
    u1: f32,
    v0: f32,
    v1: f32,
) -> [f64; 3] {
    let x0 = ((u0.clamp(0.0, 1.0)) * (width as f32)).floor() as u32;
    let x1 = ((u1.clamp(0.0, 1.0)) * (width as f32))
        .ceil()
        .min(width as f32) as u32;
    let y0 = ((v0.clamp(0.0, 1.0)) * (height as f32)).floor() as u32;
    let y1 = ((v1.clamp(0.0, 1.0)) * (height as f32))
        .ceil()
        .min(height as f32) as u32;

    let mut sum = [0.0_f64; 3];
    let mut count = 0_u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * width + x) * 4) as usize;
            sum[0] += f64::from(rgba8[idx]);
            sum[1] += f64::from(rgba8[idx + 1]);
            sum[2] += f64::from(rgba8[idx + 2]);
            count += 1;
        }
    }
    assert!(count > 0, "sampling region must cover at least one pixel");
    let inv = 1.0 / (count as f64);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn luma(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn assert_rgba16f_all_finite(bytes: &[u8], label: &str) {
    assert_eq!(bytes.len() % 2, 0, "{label} byte length must be even");
    for (idx, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let exp = (bits >> 10) & 0x1F;
        assert_ne!(
            exp, 0x1F,
            "{label} contains NaN/Inf half-float at half-index {idx} (bits=0x{bits:04x})"
        );
    }
}

#[test]
fn mixed_style_lavapipe_zero_duplication_occlusion_and_toon_reception_weights() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession init");

    let pbr_layer = RenderLayerMask::layer(0);
    let toon_face_layer = RenderLayerMask::layer(1);
    let toon_cloth_layer = RenderLayerMask::layer(2);
    let toon_all = toon_face_layer.union(toon_cloth_layer);
    let prepass_all = pbr_layer.union(toon_all);

    let (mut pbr_env_verts, mut pbr_env_indices) = build_quad(
        [-2.2, -1.2, -0.55],
        [2.2, -1.2, -0.55],
        [2.2, 1.4, -0.55],
        [-2.2, 1.4, -0.55],
        [0.0, 0.0, 1.0],
        [0.65, 0.65, 0.70],
    );
    let (roof_v, roof_i) = build_box([-1.8, 0.78, -0.55], [1.8, 0.96, 1.25], [0.45, 0.45, 0.48]);
    let base = pbr_env_verts.len() as u32;
    pbr_env_verts.extend(roof_v);
    pbr_env_indices.extend(roof_i.into_iter().map(|i| i + base));

    let (pbr_wall_verts, pbr_wall_indices) = build_quad(
        [-1.1, -0.95, 0.65],
        [-0.10, -0.95, 0.65],
        [-0.10, 0.95, 0.65],
        [-1.1, 0.95, 0.65],
        [0.0, 0.0, 1.0],
        [0.20, 0.45, 0.85],
    );

    let (face_verts, face_indices) =
        build_box([-0.32, 0.02, -0.15], [0.42, 0.58, 0.15], [1.0, 1.0, 1.0]);

    let (cloth_verts, cloth_indices) =
        build_box([-0.32, -0.58, -0.15], [0.42, -0.02, 0.15], [1.0, 1.0, 1.0]);

    let mesh_env = MeshId::new(1);
    let mesh_wall = MeshId::new(2);
    let mesh_face = MeshId::new(3);
    let mesh_cloth = MeshId::new(4);

    let make_instance =
        |id: u32, mesh_id: MeshId, mat: u32, layer_mask: RenderLayerMask| RenderableInstanceEntry {
            instance_id: id,
            mesh_id,
            layer_mask,
            material: MaterialHandle::new(mat),
            visible: true,
            buffer_slot: id,
        };

    inspector
        .upload_mesh(mesh_env, &pbr_env_verts, &pbr_env_indices)
        .expect("upload pbr env");
    inspector
        .upload_mesh(mesh_wall, &pbr_wall_verts, &pbr_wall_indices)
        .expect("upload pbr wall");
    inspector
        .upload_mesh(mesh_face, &face_verts, &face_indices)
        .expect("upload toon face");
    inspector
        .upload_mesh(mesh_cloth, &cloth_verts, &cloth_indices)
        .expect("upload toon cloth");

    let build_strategy = || -> MixedStyleStrategy {
        let mut cfg = MixedStyleConfig::default();
        cfg.layers.pbr_mask = pbr_layer;
        cfg.layers.toon_mask = toon_all;
        cfg.layers.outline_mask = toon_all;
        cfg.layers.prepass_mask = prepass_all;
        cfg.layers.shadow_caster_mask = prepass_all;
        cfg.sun_direction = [0.05, 0.92, 0.38];
        cfg.sun_intensity = 0.55;
        cfg.bloom_tonemap_config.exposure = 0.85;
        cfg.pbr_settings.base_color = [0.85, 0.85, 0.85];
        cfg.default_toon_material = ToonMaterial::default()
            .with_base_color([0.92, 0.90, 0.88, 1.0])
            .with_outline([0.95, 0.08, 0.08, 1.0], 0.065, 0.5, 25.0);

        let face_mat = cfg
            .default_toon_material
            .with_reception_weights(MaterialReceptionWeights::TOON_FACE);
        let cloth_mat = cfg
            .default_toon_material
            .with_reception_weights(MaterialReceptionWeights::new(0.90, 0.80, 1.0));
        cfg.toon_layer_overrides = vec![
            ToonLayerOverride::new(toon_face_layer, face_mat),
            ToonLayerOverride::new(toon_cloth_layer, cloth_mat),
        ];
        cfg.height_fog_config.fog.density = 0.002;
        cfg.bloom_tonemap_config.bloom_enabled = false;
        MixedStyleStrategy::with_config(cfg).expect("build MixedStyleStrategy")
    };

    let width = 160_u32;
    let height = 160_u32;
    let mut input = StrategyFrameInput::new(width, height);
    input.camera = mixed_test_camera();

    inspector.set_instances(vec![
        make_instance(1, mesh_env, 1, pbr_layer),
        make_instance(2, mesh_wall, 2, pbr_layer),
        make_instance(3, mesh_face, 3, toon_face_layer),
        make_instance(4, mesh_cloth, 4, toon_cloth_layer),
    ]);

    let mut strategy = build_strategy();
    let plan_for_audit = strategy
        .build_frame_plan(&input)
        .expect("build plan for pass audit");
    let counts = MixedStyleStrategy::audit_pass_counts(&plan_for_audit, strategy.config());
    assert_eq!(counts.depth_normal_prepass, 1, "prepass must run once");
    assert_eq!(counts.csm_shadow_root, 1, "csm_shadow must run once");
    assert_eq!(counts.gtao_compute, 1, "gtao must run once");
    assert_eq!(counts.hdr_pbr_opaque, 1, "hdr_pbr_opaque must run once");
    assert_eq!(counts.hdr_toon_opaque, 1, "hdr_toon_opaque must run once");
    assert_eq!(counts.hdr_toon_outline, 1, "hdr_toon_outline must run once");
    assert_eq!(counts.sky_atmosphere, 1, "sky_atmosphere must run once");
    assert_eq!(counts.height_fog, 1, "height_fog must run once");
    assert_eq!(counts.bloom_tonemap_final, 1, "bloom_tonemap must run once");

    let requests = PassCaptureRequestSet::new()
        .with_primary(MIXED_HDR_PBR_PASS_NAME)
        .with_primary(MIXED_HDR_TOON_PASS_NAME)
        .with_primary(MIXED_HDR_OUTLINE_PASS_NAME)
        .with_primary("post_tonemap");

    let report_with_wall = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute MixedStyleStrategy on Lavapipe");

    for must_run_once in [
        "depth_normal_prepass",
        "csm_shadow_cascade_0",
        "gtao_compute",
        MIXED_HDR_PBR_PASS_NAME,
        MIXED_HDR_TOON_PASS_NAME,
        MIXED_HDR_OUTLINE_PASS_NAME,
        "post_tonemap",
    ] {
        let matching: Vec<_> = report_with_wall
            .diagnostics
            .passes
            .iter()
            .filter(|p| p.name == must_run_once && p.status == RenderPassStatus::Executed)
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "pass '{must_run_once}' must execute exactly once in diagnostics"
        );
    }

    let hdr_outline = report_with_wall
        .captures
        .iter()
        .find(|c| c.pass_name == MIXED_HDR_OUTLINE_PASS_NAME)
        .expect("hdr_toon_outline capture");
    assert_rgba16f_all_finite(&hdr_outline.raw_bytes, MIXED_HDR_OUTLINE_PASS_NAME);

    let final_cap = report_with_wall
        .captures
        .iter()
        .find(|c| c.pass_name == "post_tonemap")
        .expect("post_tonemap capture");
    let stats = compute_rgba8_channel_stats(final_cap);
    assert!(
        stats.mean_rgba[0].is_finite()
            && stats.mean_rgba[1].is_finite()
            && stats.mean_rgba[2].is_finite()
    );

    let face_rgb = region_mean_rgb(&final_cap.raw_bytes, width, height, 0.54, 0.62, 0.56, 0.66);
    let cloth_rgb = region_mean_rgb(&final_cap.raw_bytes, width, height, 0.54, 0.62, 0.34, 0.44);
    let face_luma = luma(face_rgb);
    let cloth_luma = luma(cloth_rgb);
    assert!(
        face_luma > cloth_luma + 10.0,
        "Toon face (shadow=0, ao=0) luma ({face_luma:.2}) must be significantly brighter than Toon cloth (shadow=0.9, ao=0.8) luma ({cloth_luma:.2}); face_rgb={face_rgb:?}, cloth_rgb={cloth_rgb:?}"
    );

    let occluded_wall_rgb =
        region_mean_rgb(&final_cap.raw_bytes, width, height, 0.36, 0.45, 0.36, 0.62);
    assert!(
        occluded_wall_rgb[2] > occluded_wall_rgb[0] + 15.0,
        "Foreground blue PBR wall must occlude Toon mesh and red outline (expected B > R + 15, got {occluded_wall_rgb:?})"
    );

    inspector.set_instances(vec![
        make_instance(1, mesh_env, 1, pbr_layer),
        make_instance(3, mesh_face, 3, toon_face_layer),
        make_instance(4, mesh_cloth, 4, toon_cloth_layer),
    ]);
    let mut strategy_no_wall = build_strategy();
    let report_no_wall = inspector
        .capture_strategy(&mut strategy_no_wall, &input, &requests)
        .expect("execute MixedStyleStrategy without wall");
    let final_no_wall = report_no_wall
        .captures
        .iter()
        .find(|c| c.pass_name == "post_tonemap")
        .expect("post_tonemap capture without wall");
    let exposed_toon_rgb = region_mean_rgb(
        &final_no_wall.raw_bytes,
        width,
        height,
        0.36,
        0.45,
        0.36,
        0.46,
    );
    assert!(
        exposed_toon_rgb[0] > occluded_wall_rgb[0] + 20.0,
        "Removing foreground PBR wall must expose occluded Toon/outline region (with_wall={occluded_wall_rgb:?}, without_wall={exposed_toon_rgb:?})"
    );
}

#[test]
fn toon_entry_shaders_compile_and_pass_spirv_val() {
    let Some(toolchain) = discover_slangc_or_skip() else {
        return;
    };

    let shader_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let modules_root = builtin_slang_module_root();
    let specs = [
        ("toon.vert.slang", ShaderStage::Vertex),
        ("toon.frag.slang", ShaderStage::Fragment),
        ("toon_outline.vert.slang", ShaderStage::Vertex),
        ("toon_outline.frag.slang", ShaderStage::Fragment),
    ];

    for (file_name, stage) in specs {
        let source_path = shader_dir.join(file_name);
        let source = std::fs::read_to_string(&source_path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", source_path.display()));
        assert!(
            !source.contains("pbr.frag") && !source.contains("PbrMaterial"),
            "{file_name} must not hardcode PBR dependencies"
        );

        let req = SlangcCompileRequest {
            source_path: source_path.clone(),
            entry_point: "main".to_owned(),
            stage,
            source_label: file_name.to_owned(),
            include_dirs: vec![modules_root.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv: true,
        };
        let compiled = toolchain
            .compile_to_module(&req)
            .unwrap_or_else(|e| panic!("slangc + spirv-val failed for {file_name}: {e}"));
        assert!(
            !compiled.module.spirv_words.is_empty(),
            "compiled SPIR-V for {file_name} must be non-empty"
        );
    }
}

#[test]
fn mixed_style_strategy_wires_gi_probes_hiz_ssr_and_session_history_validity() {
    // 1. Default MixedStyleStrategy must skip Hi-Z / SSR and allocate zero History canvases.
    let mut default_strategy =
        MixedStyleStrategy::new().expect("default MixedStyleStrategy must init");
    let base_input = StrategyFrameInput::new(320, 180);
    let base_plan = default_strategy
        .build_frame_plan(&base_input)
        .expect("default MixedStyleStrategy plan must build");
    base_plan
        .validate()
        .expect("default MixedStyleStrategy plan must validate");
    assert!(
        !base_plan
            .canvases
            .iter()
            .any(|c| c.lifetime == CanvasLifetime::History),
        "default MixedStyleStrategy must not allocate History canvases"
    );
    let base_topo = default_strategy
        .last_topology()
        .expect("topology must be recorded");
    assert!(base_topo.hiz_pass_name.is_none());
    assert!(base_topo.ssr_trace_pass_name.is_none());
    assert!(base_topo.ssr_composite_pass_name.is_none());

    // 2. Enabling GI probe bindings + Hi-Z + SSR must attach passes and validate cleanly.
    let cfg = MixedStyleConfig {
        gi_probe_bindings: GiProbeBindings {
            reflection_probe_buffer: 3,
            reflection_probe_count: 1,
            sh9_volume_buffer: 5,
            sh9_volume_count: 1,
        },
        hiz_config: Some(HiZPyramidConfig {
            is_history: false,
            ..HiZPyramidConfig::default()
        }),
        ssr_config: Some(SsrConfig {
            enabled: true,
            ..SsrConfig::default()
        }),
        ..MixedStyleConfig::default()
    };
    let mut wired_strategy =
        MixedStyleStrategy::with_config(cfg).expect("wired MixedStyleStrategy must init");
    let wired_plan = wired_strategy
        .build_frame_plan(&base_input)
        .expect("wired MixedStyleStrategy plan must build");
    wired_plan
        .validate()
        .expect("wired MixedStyleStrategy plan must validate");
    assert!(
        !wired_plan
            .canvases
            .iter()
            .any(|c| c.lifetime == CanvasLifetime::History),
        "non-history Hi-Z in MixedStyleStrategy must not allocate History canvases"
    );
    let wired_topo = wired_strategy
        .last_topology()
        .expect("wired topology must be recorded");
    assert!(wired_topo.hiz_pass_name.is_some());
    assert_eq!(wired_topo.ssr_trace_pass_name.as_deref(), Some("ssr_trace"));
    assert_eq!(
        wired_topo.ssr_composite_pass_name.as_deref(),
        Some("ssr_composite")
    );

    // 3. Verify OffscreenGraphSession exposes executor.is_history_valid() transitions.
    let mut session = OffscreenGraphSession::new().expect("offscreen graph session must init");
    assert!(
        !session.is_history_valid(),
        "fresh session must start with invalid history before frame 0"
    );
    let mut history_strategy = MixedStyleStrategy::with_config(MixedStyleConfig {
        hiz_config: Some(HiZPyramidConfig {
            is_history: true,
            ..HiZPyramidConfig::default()
        }),
        ssr_config: Some(SsrConfig {
            enabled: true,
            ..SsrConfig::default()
        }),
        ..MixedStyleConfig::default()
    })
    .expect("history-enabled MixedStyleStrategy must init");
    let frame0_input = StrategyFrameInput::new(64, 64);
    session
        .execute_strategy_with_captures(&mut history_strategy, &frame0_input, &[])
        .expect("execute frame 0 with history Hi-Z on Lavapipe");
    assert!(
        session.is_history_valid(),
        "session history must become valid after executing a frame with a History canvas"
    );
    session.invalidate_history(HistoryResetReason::CAMERA_CUT);
    assert!(
        !session.is_history_valid(),
        "CAMERA_CUT invalidation must clear session history validity"
    );
}
