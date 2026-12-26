use unbound_3d_core::{
    AlphaMode, AntiAliasingConfig, AntiAliasingMode, CameraProjection, CameraState,
    DebugShadingMode, GtaoConfig, HeightFogConfig, LightingConfig, MaterialHandle, MeshData,
    PbrMaterial, PbrVertex, RenderQualityTier, Submesh,
};
use unbound_3d_pipelines::passes::{HiZPyramidConfig, SsrConfig};
use unbound_3d_pipelines::sh9::{SH9_VOLUME_FLAG_ENABLED, Sh9VolumeDescInput};
use unbound_3d_pipelines::sh9_bake::{bake_sh9_probe_from_radiance_fn, upload_sh9_volume};
use unbound_3d_pipelines::{
    DEFAULT_PBR_STRATEGY_NAME, DefaultPbrConfig, DefaultPbrStrategy, GiProbeBindings,
    HeadlessPbrRenderer, PbrMaterialHandle, PbrMaterialTextureFlags, RenderPassInput,
};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessResourcePool, CAMERA_HISTORY_VALID, CanvasExtent, CanvasLifetime,
    HeadlessDevice, OutputColorContract, RenderStrategy, StrategyFrameInput, VulkanBindlessPool,
};

#[test]
fn default_pbr_strategy_plans_all_quality_tiers_and_debug_modes() {
    let mut strategy = DefaultPbrStrategy::new();
    assert_eq!(strategy.name(), DEFAULT_PBR_STRATEGY_NAME);
    assert_eq!(
        strategy.output_color_contract(),
        OutputColorContract::SrgbEncodedUnorm8
    );

    strategy.on_resize(1280, 720);
    assert_eq!(strategy.last_extent(), Some((1280, 720)));

    let input = StrategyFrameInput::new(1280, 720);

    strategy.set_quality_tier(RenderQualityTier::Preview);
    let preview_plan = strategy
        .build_frame_plan(&input)
        .expect("Preview strategy plan must validate");
    let preview_names: Vec<&str> = preview_plan
        .passes
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(
        preview_names,
        vec!["main_hdr_pbr", "sky_atmosphere", "post_tonemap"]
    );
    assert_eq!(strategy.effective_csm_cascade_count(), 0);
    assert!(!strategy.effective_bloom_enabled());

    strategy.set_quality_tier(RenderQualityTier::Studio);
    let studio_plan = strategy
        .build_frame_plan(&input)
        .expect("Studio strategy plan must validate");
    assert_eq!(strategy.effective_csm_cascade_count(), 3);
    assert!(strategy.effective_bloom_enabled());
    assert_eq!(studio_plan.passes[0].name, "csm_shadow_cascade_0");
    assert_eq!(studio_plan.passes[1].name, "csm_shadow_cascade_1");
    assert_eq!(studio_plan.passes[2].name, "csm_shadow_cascade_2");
    assert_eq!(studio_plan.passes[3].name, "main_hdr_pbr");
    assert_eq!(studio_plan.passes[4].name, "sky_atmosphere");
    assert!(
        studio_plan
            .passes
            .iter()
            .any(|p| p.name == "post_bloom_extract")
    );
    assert_eq!(
        studio_plan.passes.last().map(|p| p.name.as_str()),
        Some("post_tonemap")
    );
    assert_eq!(
        studio_plan.canvases[1].extent,
        CanvasExtent::Absolute {
            width: 1024,
            height: 1024,
        }
    );

    strategy.set_quality_tier(RenderQualityTier::Ultra);
    let ultra_plan = strategy
        .build_frame_plan(&input)
        .expect("Ultra strategy plan must validate");
    assert_eq!(strategy.effective_csm_cascade_count(), 4);
    assert_eq!(ultra_plan.passes[0].name, "csm_shadow_cascade_0");
    assert_eq!(ultra_plan.passes[3].name, "csm_shadow_cascade_3");
    assert_eq!(ultra_plan.passes[4].name, "main_hdr_pbr");
    assert_eq!(
        ultra_plan.canvases[1].extent,
        CanvasExtent::Absolute {
            width: 2048,
            height: 2048,
        }
    );

    assert_eq!(DebugShadingMode::ALL.len(), 12);
    for mode in DebugShadingMode::ALL {
        strategy.set_debug_mode(mode);
        let plan = strategy
            .build_frame_plan(&input)
            .expect("all 12 debug shading modes must produce valid plan");
        assert!(plan.validate().is_ok());
    }

    strategy.set_debug_mode(DebugShadingMode::SolidLit);
    strategy.set_shadows_enabled(false);
    let no_shadow_plan = strategy
        .build_frame_plan(&input)
        .expect("shadow-disabled plan must validate");
    assert!(
        !no_shadow_plan
            .passes
            .iter()
            .any(|p| p.name.starts_with("csm_shadow_"))
    );
    assert_eq!(no_shadow_plan.passes[0].name, "main_hdr_pbr");

    strategy.on_detach();
    assert_eq!(strategy.last_extent(), None);
    assert_eq!(strategy.detach_count(), 1);
}

#[test]
fn pbr_material_handle_runs_as_typed_wrapper_over_generic_bindless_material_handle() {
    let device = HeadlessDevice::new().expect("headless Vulkan 1.3 Bindless device must init");
    let mut pool = VulkanBindlessPool::new(
        device.device_context().clone(),
        BindlessPoolConfig::standard(),
    )
    .expect("create VulkanBindlessPool");

    let pbr_mat = PbrMaterial::default()
        .with_base_color([0.85, 0.25, 0.15, 1.0])
        .with_metallic(0.7)
        .with_roughness(0.3)
        .with_alpha_mode(AlphaMode::Mask { cutoff: 0.45 });
    let flags = PbrMaterialTextureFlags::from_material(&pbr_mat);

    let pbr_handle = PbrMaterialHandle::upload(&mut pool, &pbr_mat, flags)
        .expect("upload PbrMaterial via generic Bindless MaterialHandle");
    assert!(pbr_handle.is_valid());

    let raw_handle: MaterialHandle = pbr_handle.into();
    assert_eq!(raw_handle, pbr_handle.as_material_handle());
    assert!(pbr_handle.is_alive_in(&pool));
    assert!(pool.is_material_valid(raw_handle));

    let updated = pbr_mat.with_roughness(0.8);
    pbr_handle
        .update(&mut pool, &updated, flags)
        .expect("update PbrMaterial in generic Bindless SSBO");
    assert!(pbr_handle.is_alive_in(&pool));

    let _retired_gen = pool.advance_generation();
    pbr_handle
        .destroy(&mut pool)
        .expect("schedule deferred destroy of PbrMaterialHandle");
    assert!(!pbr_handle.is_alive_in(&pool));

    let next_gen = pool.advance_generation();
    let reclaimed = pool.reclaim(next_gen).expect("reclaim retired material");
    assert_eq!(reclaimed.materials_reclaimed, 1);

    pool.destroy();
}

#[test]
fn migrated_default_pbr_renders_all_three_quality_tiers_on_lavapipe() {
    let mut renderer = HeadlessPbrRenderer::new().expect("headless PBR renderer must init");

    let vertices = vec![
        PbrVertex {
            position: [-0.9, -0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [0.9, -0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [0.9, 0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [-0.9, 0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    let mesh = MeshData::new(
        vertices,
        vec![0, 1, 2, 0, 2, 3],
        vec![Submesh::new(0, 6, 0)],
        vec![
            PbrMaterial::default()
                .with_base_color([0.75, 0.55, 0.35, 1.0])
                .with_roughness(0.45),
        ],
    );
    renderer.upload_mesh(mesh).expect("upload test quad mesh");

    for tier in [
        RenderQualityTier::Preview,
        RenderQualityTier::Studio,
        RenderQualityTier::Ultra,
    ] {
        let cfg = DefaultPbrConfig {
            quality_tier: tier,
            shadows_enabled: true,
            debug_mode: DebugShadingMode::SolidLit,
            ..DefaultPbrConfig::default()
        };
        let mut input = RenderPassInput::new(64, 64);
        input.camera = CameraState {
            position: [0.0, 0.0, 3.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 20.0,
            projection: CameraProjection::Orthographic { half_height: 1.5 },
        };
        input.lighting = LightingConfig::default();
        input.quality_tier = cfg.quality_tier;
        input.shadows_enabled = cfg.shadows_enabled;
        input.debug_mode = cfg.debug_mode;

        let rgba = renderer
            .render_rgba8(&input)
            .expect("render DefaultPbrStrategy tier");
        let center_idx = (32 * 64 + 32) * 4;
        let center = &rgba[center_idx..center_idx + 4];
        assert!(
            center[0] > 30 || center[1] > 30 || center[2] > 30,
            "quality tier {tier:?} must render lit pixels at center, got {center:?}"
        );
        let snap = renderer.diagnostics_snapshot();
        assert_eq!(snap.shadow_resolution, cfg.effective_shadow_resolution());
    }
}

#[test]
fn default_pbr_strategy_wires_gi_probes_hiz_ssr_and_history_flags() {
    let mut strategy = DefaultPbrStrategy::new();
    assert_eq!(strategy.gi_probe_bindings(), GiProbeBindings::default());
    assert!(strategy.hiz_config().is_none());
    assert!(strategy.ssr_config().is_none());

    let base_input = StrategyFrameInput::new(320, 180);
    let base_plan = strategy
        .build_frame_plan(&base_input)
        .expect("default plan must build");
    base_plan.validate().expect("default plan must validate");
    assert!(
        !base_plan
            .canvases
            .iter()
            .any(|c| c.lifetime == CanvasLifetime::History),
        "default PBR plan must not allocate History canvases"
    );
    assert!(
        !base_plan.passes.iter().any(|p| p.name.contains("ssr")),
        "default PBR plan must not attach SSR passes"
    );

    strategy
        .set_hiz_config(Some(HiZPyramidConfig {
            is_history: false,
            ..HiZPyramidConfig::default()
        }))
        .expect("set non-history Hi-Z config");
    strategy
        .set_ssr_config(Some(SsrConfig {
            enabled: false,
            ..SsrConfig::default()
        }))
        .expect("set disabled SSR config");
    let disabled_ssr_plan = strategy
        .build_frame_plan(&base_input)
        .expect("plan with disabled SSR must build");
    disabled_ssr_plan
        .validate()
        .expect("plan with disabled SSR must validate");
    assert!(
        !disabled_ssr_plan
            .canvases
            .iter()
            .any(|c| c.lifetime == CanvasLifetime::History),
        "disabled SSR + non-history Hi-Z must skip History canvas allocation"
    );
    assert!(
        !disabled_ssr_plan
            .passes
            .iter()
            .any(|p| p.name.contains("ssr")),
        "disabled SSR must not attach SSR passes"
    );

    let probes = GiProbeBindings {
        reflection_probe_buffer: 7,
        reflection_probe_count: 2,
        sh9_volume_buffer: 11,
        sh9_volume_count: 1,
    };
    strategy.set_gi_probe_bindings(probes);
    assert_eq!(strategy.gi_probe_bindings(), probes);
    strategy
        .set_hiz_config(Some(HiZPyramidConfig {
            is_history: true,
            ..HiZPyramidConfig::default()
        }))
        .expect("set history Hi-Z config");
    strategy
        .set_ssr_config(Some(SsrConfig {
            enabled: true,
            ..SsrConfig::default()
        }))
        .expect("set enabled SSR config");

    let history_input = StrategyFrameInput::new(320, 180).with_history_valid(true);
    let cam_valid = history_input.build_camera_uniform();
    assert_eq!(
        cam_valid.history_flags & CAMERA_HISTORY_VALID,
        CAMERA_HISTORY_VALID
    );
    assert!(cam_valid.is_history_valid());

    let cam_invalid = StrategyFrameInput::new(320, 180)
        .with_history_valid(false)
        .build_camera_uniform();
    assert_eq!(cam_invalid.history_flags & CAMERA_HISTORY_VALID, 0);
    assert!(!cam_invalid.is_history_valid());

    let wired_plan = strategy
        .build_frame_plan(&history_input)
        .expect("wired Hi-Z + SSR plan must build");
    wired_plan
        .validate()
        .expect("wired Hi-Z + SSR plan must validate");
    assert!(
        wired_plan
            .canvases
            .iter()
            .any(|c| c.name == "spec_ibl_after_probe"),
        "enabled SSR must declare Split-Specular-IBL canvas"
    );
    assert!(
        wired_plan
            .passes
            .iter()
            .any(|p| p.name.starts_with("hiz_pyramid")),
        "enabled Hi-Z must attach hiz_pyramid passes"
    );
    assert!(
        wired_plan.passes.iter().any(|p| p.name == "ssr_trace"),
        "enabled SSR must attach ssr_trace pass"
    );
    assert!(
        wired_plan.passes.iter().any(|p| p.name == "ssr_composite"),
        "enabled SSR must attach ssr_composite pass"
    );
}

#[test]
fn pbr_renderer_wires_sh9_volume_handle_and_reverts_cleanly_on_lavapipe() {
    let mut renderer = HeadlessPbrRenderer::new().expect("headless PBR renderer must init");

    let vertices = vec![
        PbrVertex {
            position: [-0.9, -0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [0.9, -0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [0.9, 0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [-0.9, 0.9, 0.0],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    let mesh = MeshData::new(
        vertices,
        vec![0, 1, 2, 0, 2, 3],
        vec![Submesh::new(0, 6, 0)],
        vec![
            PbrMaterial::default()
                .with_base_color([1.0, 1.0, 1.0, 1.0])
                .with_roughness(0.95)
                .with_metallic(0.0),
        ],
    );
    renderer.upload_mesh(mesh).expect("upload matte white quad");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 20.0,
        projection: CameraProjection::Orthographic { half_height: 1.5 },
    };
    input.lighting = LightingConfig::default();
    input.lighting.key_light_intensity = 0.0;
    input.shadows_enabled = false;

    let sky_rgba = renderer
        .render_rgba8(&input)
        .expect("render baseline sky IBL");
    let center_idx = (32 * 64 + 32) * 4;
    let sky_px = [
        sky_rgba[center_idx],
        sky_rgba[center_idx + 1],
        sky_rgba[center_idx + 2],
    ];

    let green_probe = bake_sh9_probe_from_radiance_fn(16, |_| [0.02, 2.2, 0.02]);
    let probes = vec![green_probe; 8];
    let vol_input = Sh9VolumeDescInput {
        aabb_min: [-2.0, -2.0, -2.0],
        aabb_max: [2.0, 2.0, 2.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.0,
        priority: 10,
        flags: SH9_VOLUME_FLAG_ENABLED,
        probe_buffer_handle: 0,
        probe_offset: 0,
    };
    let (uploaded_vol, vol_desc_buf) = {
        let pool = renderer.bindless_pool_mut();
        let uploaded = upload_sh9_volume(pool, &vol_input, &probes)
            .expect("upload SH9 probe volume into renderer bindless pool");
        let desc_buf = pool
            .create_storage_buffer_from_slice(&[uploaded.desc])
            .expect("upload SH9 volume descriptor array");
        (uploaded, desc_buf)
    };
    renderer
        .set_sh9_volume_buffer(vol_desc_buf, 1)
        .expect("bind SH9 volume buffer");

    let sh9_rgba = renderer
        .render_rgba8(&input)
        .expect("render with wired SH9 volume");
    let sh9_px = [
        sh9_rgba[center_idx],
        sh9_rgba[center_idx + 1],
        sh9_rgba[center_idx + 2],
    ];
    assert!(
        sh9_px[1] > sh9_px[0].saturating_add(40) && sh9_px[1] > sh9_px[2].saturating_add(40),
        "wired SH9 green volume must dominate diffuse IBL (sky={sky_px:?}, sh9={sh9_px:?})"
    );

    renderer
        .clear_gi_probe_bindings()
        .expect("clear GI probe bindings");
    let reverted_rgba = renderer
        .render_rgba8(&input)
        .expect("render after clearing GI probe bindings");
    let reverted_px = [
        reverted_rgba[center_idx],
        reverted_rgba[center_idx + 1],
        reverted_rgba[center_idx + 2],
    ];
    assert_eq!(
        reverted_px, sky_px,
        "clearing GI probe bindings must restore exact Sky IBL output"
    );

    let pool = renderer.bindless_pool_mut();
    pool.destroy_storage_buffer(vol_desc_buf)
        .expect("destroy volume desc buffer");
    uploaded_vol
        .destroy(pool)
        .expect("destroy uploaded SH9 volume");
}

#[test]
fn default_pbr_strategy_assembles_full_r2_pass_chain_in_order() {
    let cfg = DefaultPbrConfig {
        gtao: GtaoConfig {
            enabled: true,
            ..GtaoConfig::default()
        },
        height_fog: HeightFogConfig {
            enabled: true,
            ..HeightFogConfig::default()
        },
        anti_aliasing: AntiAliasingConfig {
            mode: AntiAliasingMode::Smaa,
            ..AntiAliasingConfig::default()
        },
        transparent_refraction_enabled: true,
        motion_vectors_enabled: true,
        ..DefaultPbrConfig::default()
    };

    let mut strategy = DefaultPbrStrategy::with_config(cfg);
    assert_eq!(
        strategy.output_color_contract(),
        OutputColorContract::SrgbEncodedUnorm8
    );

    let input = StrategyFrameInput::new(320, 180);
    let plan = strategy
        .build_frame_plan(&input)
        .expect("full R2 frame plan should validate cleanly");
    let pass_names: Vec<&str> = plan.passes.iter().map(|p| p.name.as_str()).collect();

    let pos = |needle: &str| -> usize {
        pass_names
            .iter()
            .position(|name| name.contains(needle))
            .unwrap_or_else(|| panic!("missing pass containing `{needle}` in {pass_names:?}"))
    };

    let idx_prepass = pos("depth_normal_prepass");
    let idx_gtao = pos("gtao");
    let idx_mv = pos("motion_vectors");
    let idx_csm = pos("csm_shadow");
    let idx_main = pos("main_hdr_pbr");
    let idx_sky = pos("sky_atmosphere");
    let idx_fog = pos("height_fog");
    let idx_snap = pos("scene_color_snapshot");
    let idx_refract = pos("transparent_refraction");
    let idx_tonemap = pos("tonemap");
    let idx_smaa = pos("smaa");

    assert!(idx_prepass < idx_gtao, "prepass must precede GTAO");
    assert!(idx_prepass < idx_mv, "prepass must precede motion vectors");
    assert!(idx_gtao < idx_main, "GTAO must precede main PBR pass");
    assert!(idx_csm < idx_main, "CSM shadows must precede main PBR pass");
    assert!(idx_main < idx_sky, "main PBR must precede sky atmosphere");
    assert!(idx_sky < idx_fog, "sky atmosphere must precede height fog");
    assert!(
        idx_fog < idx_snap,
        "height fog must precede opaque scene snapshot"
    );
    assert!(
        idx_snap < idx_refract,
        "scene snapshot must precede transparent refraction"
    );
    assert!(
        idx_refract < idx_tonemap,
        "transparent refraction must precede bloom/tonemap"
    );
    assert!(
        idx_tonemap < idx_smaa,
        "bloom/tonemap must precede post-tonemap SMAA"
    );
}

#[test]
fn default_pbr_strategy_r2_toggles_and_debug_mode_aa_bypass() {
    let mut strategy = DefaultPbrStrategy::new();
    let input = StrategyFrameInput::new(256, 256);

    let r1_plan = strategy
        .build_frame_plan(&input)
        .expect("default R1 plan should succeed");
    assert!(
        !r1_plan
            .passes
            .iter()
            .any(|p| p.name.contains("gtao") || p.name.contains("height_fog")),
        "default config must not inject R2 passes when disabled"
    );

    strategy
        .set_anti_aliasing_config(AntiAliasingConfig {
            mode: AntiAliasingMode::Fxaa,
            ..AntiAliasingConfig::default()
        })
        .expect("valid FXAA config");

    for mode in DebugShadingMode::ALL {
        strategy.set_debug_mode(mode);
        let plan = strategy
            .build_frame_plan(&input)
            .expect("debug mode frame plan must validate");
        let has_fxaa = plan.passes.iter().any(|p| p.name.contains("fxaa"));
        let expected_fxaa = matches!(
            mode,
            DebugShadingMode::SolidLit | DebugShadingMode::SolidWithWireframe
        );
        assert_eq!(
            has_fxaa, expected_fxaa,
            "unexpected FXAA presence for debug mode {mode:?}"
        );
    }
}

#[test]
fn default_pbr_strategy_has_zero_ash_private_backdoors() {
    let source = include_str!("../src/strategy.rs");
    assert!(
        !source.contains("ash::"),
        "DefaultPbrStrategy must remain 100% parity-compliant with zero ash:: backdoors"
    );
}
