use glam::Vec3;
use unbound_3d_core::{
    Aabb, CameraState, CullMode, DebugShadingMode, EnvironmentSource, LightingConfig, MeshData,
    PbrMaterial, PbrVertex, RenderQualityTier, Submesh,
};
use unbound_3d_pipelines::{
    GpuSh9Probe, HdriFormat, HdriImage, HeadlessPbrRenderer, MAX_HDRI_HEIGHT, MAX_HDRI_WIDTH,
    RenderPassInput, decode_hdri_bytes, detect_hdri_format, encode_exr_f16_bytes, encode_hdr_bytes,
};

fn build_front_quad_mesh(material: PbrMaterial) -> MeshData {
    let vertices = vec![
        PbrVertex {
            position: [-1.5, -1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [1.5, -1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [1.5, 1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [-1.5, 1.5, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    MeshData::new(
        vertices,
        indices,
        vec![Submesh {
            index_offset: 0,
            index_count: 6,
            material_index: 0,
            bounds: Some(Aabb {
                min: [-1.5, -1.5, -0.01],
                max: [1.5, 1.5, 0.01],
            }),
        }],
        vec![material],
    )
}

fn white_furnace_pass_input(width: u32, height: u32) -> RenderPassInput {
    let camera = CameraState {
        position: [0.0, 0.0, 2.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        ..CameraState::default()
    };

    let lighting = LightingConfig {
        key_light_intensity: 0.0,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 1.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
        ..LightingConfig::default()
    };

    let mut input = RenderPassInput::new(width, height);
    input.camera = camera;
    input.lighting = lighting;
    input.quality_tier = RenderQualityTier::Preview;
    input.debug_mode = DebugShadingMode::SolidLit;
    input.cull_mode = CullMode::None;
    input.shadows_enabled = false;
    input.show_ground_grid = false;
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input
}

#[test]
fn hdri_hdr_and_exr_decode_clamp_and_sanitize() {
    let hdr_pixels = vec![[1.25_f32, 0.75, 0.50]; 32 * 16];
    let hdr_bytes = encode_hdr_bytes(32, 16, &hdr_pixels);
    assert_eq!(
        detect_hdri_format(&hdr_bytes),
        Some(HdriFormat::RadianceHdr)
    );
    let decoded_hdr = decode_hdri_bytes(&hdr_bytes).expect("decode Radiance .hdr");
    assert_eq!((decoded_hdr.width, decoded_hdr.height), (32, 16));
    assert!(!decoded_hdr.was_clamped);
    let px = decoded_hdr.rgba_f32[0];
    assert!((px[0] - 1.25).abs() < 0.03, "hdr r mismatch: {}", px[0]);
    assert!((px[1] - 0.75).abs() < 0.03, "hdr g mismatch: {}", px[1]);
    assert!((px[2] - 0.50).abs() < 0.03, "hdr b mismatch: {}", px[2]);

    let exr_pixels = vec![[2.5_f32, 1.5, 0.25]; 32 * 16];
    let exr_bytes = encode_exr_f16_bytes(32, 16, &exr_pixels).expect("encode .exr");
    assert_eq!(detect_hdri_format(&exr_bytes), Some(HdriFormat::OpenExr));
    let decoded_exr = decode_hdri_bytes(&exr_bytes).expect("decode OpenEXR .exr");
    assert_eq!((decoded_exr.width, decoded_exr.height), (32, 16));
    assert!(!decoded_exr.was_clamped);
    let epx = decoded_exr.rgba_f32[0];
    assert!((epx[0] - 2.5).abs() < 0.02, "exr r mismatch: {}", epx[0]);
    assert!((epx[1] - 1.5).abs() < 0.02, "exr g mismatch: {}", epx[1]);
    assert!((epx[2] - 0.25).abs() < 0.02, "exr b mismatch: {}", epx[2]);

    let mut big = vec![[1.0_f32, 2.0, 3.0, 1.0]; 4096 * 2048];
    big[0] = [f32::NAN, f32::INFINITY, -5.0, 1.0];
    let clamped = HdriImage::from_rgba_f32(4096, 2048, big).expect("clamp 4096x2048");
    assert!(clamped.was_clamped);
    assert_eq!((clamped.source_width, clamped.source_height), (4096, 2048));
    assert_eq!(
        (clamped.width, clamped.height),
        (MAX_HDRI_WIDTH, MAX_HDRI_HEIGHT)
    );
    assert!(
        clamped
            .rgba_f32
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite() && *v >= 0.0))
    );
}

#[test]
fn sh9_probe_layout_and_directional_accuracy_lavapipe() {
    assert_eq!(core::mem::size_of::<GpuSh9Probe>(), 112);

    let mut headless = HeadlessPbrRenderer::new().expect("create HeadlessPbrRenderer");

    let white_hdri = HdriImage::uniform(64, 32, [1.0, 1.0, 1.0]);
    headless
        .load_hdri_image(&white_hdri)
        .expect("bake uniform white HDRI");
    let probe = headless.ibl_runtime().current_sh9_probe();
    assert!(probe.is_finite(), "SH9 probe contains NaN/Inf");
    assert!((probe.validity() - 1.0).abs() < 1e-4);

    let l0 = probe.eval_ambient_l0();
    assert!(
        (l0.x - 1.0).abs() < 0.02 && (l0.y - 1.0).abs() < 0.02 && (l0.z - 1.0).abs() < 0.02,
        "SH9 L0 ambient expected ~(1,1,1), got {l0:?}"
    );
    for dir in [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ] {
        let irr = probe.eval_irradiance(dir);
        let expected = core::f32::consts::PI;
        assert!(
            (irr.x - expected).abs() < 0.05
                && (irr.y - expected).abs() < 0.05
                && (irr.z - expected).abs() < 0.05,
            "SH9 irradiance along {dir:?} expected ~{expected}, got {irr:?}"
        );
    }

    let (w, h) = (64usize, 32usize);
    let mut pixels = vec![[0.05_f32, 0.05, 0.05, 1.0]; w * h];
    for y in 0..(h / 4) {
        for x in 0..w {
            pixels[y * w + x] = [6.0, 5.5, 5.0, 1.0];
        }
    }
    pixels[0] = [10_000.0, 10_000.0, 10_000.0, 1.0];
    let top_hdri = HdriImage::from_rgba_f32(w as u32, h as u32, pixels).expect("top HDRI");
    headless
        .load_hdri_image(&top_hdri)
        .expect("bake directional top HDRI");
    let top_probe = headless.ibl_runtime().current_sh9_probe();
    assert!(top_probe.is_finite());
    let dom = top_probe.eval_dominant_direction();
    assert!(
        dom.y > 0.9,
        "dominant SH9 direction expected +Y, got {dom:?}"
    );
    assert!(top_probe.eval_irradiance(Vec3::Y).x > top_probe.eval_irradiance(Vec3::NEG_Y).x * 3.0);

    let reclaim = headless.reclaim_bindless().expect("reclaim bindless");
    assert!(
        reclaim.deferred_resources_reclaimed > 0,
        "source equirect & intermediate env cubemap must be reclaimed via FrameGeneration"
    );
}

#[test]
fn white_furnace_energy_conservation_lavapipe() {
    let mut headless = HeadlessPbrRenderer::new().expect("create HeadlessPbrRenderer");

    let exr_white = encode_exr_f16_bytes(64, 32, &vec![[1.0_f32, 1.0, 1.0]; 64 * 32])
        .expect("encode white exr");
    headless
        .load_hdri_bytes(&exr_white)
        .expect("bake white furnace EXR");
    let _ = headless.reclaim_bindless().expect("reclaim");

    let (w, h) = (32u32, 32u32);
    let center_idx = ((h / 2) * w + (w / 2)) as usize;
    let roughness_samples = [0.04_f32, 0.25, 0.5, 0.85, 1.0];

    for metallic in [0.0_f32, 1.0] {
        for &roughness in &roughness_samples {
            let mat = PbrMaterial {
                base_color: [1.0, 1.0, 1.0, 1.0],
                metallic,
                roughness,
                occlusion_strength: 1.0,
                ..PbrMaterial::default()
            };
            headless
                .upload_mesh(build_front_quad_mesh(mat))
                .expect("upload white furnace quad");
            let input = white_furnace_pass_input(w, h);
            let linear_pixels = headless
                .render_hdr_linear_f32(&input)
                .expect("render linear HDR");

            for (idx, px) in linear_pixels.iter().enumerate() {
                assert!(
                    px.iter().all(|v| v.is_finite()),
                    "non-finite pixel at idx={idx} (metallic={metallic}, roughness={roughness}): {px:?}"
                );
            }

            let center = linear_pixels[center_idx];
            for (ch_name, val) in [("R", center[0]), ("G", center[1]), ("B", center[2])] {
                assert!(
                    (0.95..=1.02).contains(&val),
                    "white furnace energy violation ({ch_name}={val:.4}, metallic={metallic}, roughness={roughness}), expected [0.95, 1.02]"
                );
            }
        }
    }
}

#[test]
fn dynamic_hdri_hot_swap_dual_slot_blend_and_zero_leak_lavapipe() {
    let mut headless = HeadlessPbrRenderer::new().expect("create HeadlessPbrRenderer");

    let mat = PbrMaterial {
        base_color: [1.0, 1.0, 1.0, 1.0],
        metallic: 0.2,
        roughness: 0.45,
        ..PbrMaterial::default()
    };
    headless
        .upload_mesh(build_front_quad_mesh(mat))
        .expect("upload test quad");
    let input = white_furnace_pass_input(32, 32);
    let center_idx = (16 * 32 + 16) as usize;

    let warm_hdr = encode_hdr_bytes(32, 16, &vec![[2.0_f32, 0.6, 0.2]; 32 * 16]);
    headless.load_hdri_bytes(&warm_hdr).expect("load warm .hdr");
    let warm_px = headless.render_hdr_linear_f32(&input).expect("render warm")[center_idx];
    assert!(
        warm_px[0] > warm_px[2] * 3.0,
        "warm HDRI should be red-dominant, got {warm_px:?}"
    );

    let cool_hdri = HdriImage::uniform(32, 16, [0.2, 0.6, 2.0]);
    headless
        .stage_pending_hdri_image(&cool_hdri, 0.5)
        .expect("stage cool pending HDRI");
    let blend_px = headless
        .render_hdr_linear_f32(&input)
        .expect("render blended")[center_idx];
    assert!(
        (blend_px[0] - blend_px[2]).abs() < 0.25,
        "50% warm/cool blend should balance R & B, got {blend_px:?}"
    );

    headless.commit_pending_ibl().expect("commit pending IBL");
    let cool_px = headless.render_hdr_linear_f32(&input).expect("render cool")[center_idx];
    assert!(
        cool_px[2] > cool_px[0] * 3.0,
        "cool HDRI should be blue-dominant, got {cool_px:?}"
    );

    let cool_exr =
        encode_exr_f16_bytes(32, 16, &vec![[0.2_f32, 0.8, 1.8]; 32 * 16]).expect("encode cool exr");
    for iter in 0..5 {
        if iter % 2 == 0 {
            headless.load_hdri_bytes(&warm_hdr).expect("swap to hdr");
        } else {
            headless.load_hdri_bytes(&cool_exr).expect("swap to exr");
        }
        let _ = headless.render_hdr_linear_f32(&input).expect("render loop");
        let _ = headless.reclaim_bindless().expect("reclaim after frame");
    }

    assert_eq!(
        headless.ibl_runtime().brdf_bake_count(),
        1,
        "BRDF LUT singleton must never be rebuilt on HDRI switches"
    );
    let stats = headless.bindless_pool_stats();
    assert_eq!(
        stats.live_cubemaps, 1,
        "expected exactly 1 live prefilter cubemap after reclaim, got {stats:?}"
    );
    assert_eq!(
        stats.live_storage_buffers, 1,
        "expected exactly 1 live SH9 SSBO after reclaim, got {stats:?}"
    );
    assert_eq!(
        stats.pending_deferred_resources, 0,
        "expected 0 pending deferred resources after reclaim, got {stats:?}"
    );
    assert_eq!(
        stats.total_pending_retire(),
        0,
        "expected 0 total pending retirements after reclaim, got {stats:?}"
    );
}
