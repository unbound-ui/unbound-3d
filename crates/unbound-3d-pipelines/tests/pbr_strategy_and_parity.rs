use unbound_3d_core::{
    AlphaMode, AntiAliasingConfig, AntiAliasingMode, CameraProjection, CameraState,
    DebugShadingMode, GtaoConfig, HeightFogConfig, LightingConfig, MaterialHandle, MeshData,
    PbrMaterial, PbrVertex, RenderQualityTier, Submesh,
};
use unbound_3d_pipelines::passes::volumetric_cloud::{
    VolumetricCloudAtmosphereInput, VolumetricCloudBindlessHandles, VolumetricCloudConfig,
    VolumetricCloudFrameInput, VolumetricCloudNoiseHandles, VolumetricCloudShadowBindlessHandles,
    VolumetricCloudShadowConfig,
};
use unbound_3d_pipelines::passes::{
    BloomTonemapConfig, HiZPyramidConfig, SkyAtmosphereConfig, SsrConfig,
};
use unbound_3d_pipelines::renderer::PbrExecutionBackend;
use unbound_3d_pipelines::sh9::{SH9_VOLUME_FLAG_ENABLED, Sh9VolumeDescInput};
use unbound_3d_pipelines::sh9_bake::{bake_sh9_probe_from_radiance_fn, upload_sh9_volume};
use unbound_3d_pipelines::strategy::MainPbrPassInjection;
use unbound_3d_pipelines::{
    DEFAULT_PBR_STRATEGY_NAME, DefaultPbrConfig, DefaultPbrStrategy, GiProbeBindings,
    HeadlessPbrRenderer, PbrMaterialHandle, PbrMaterialTextureFlags, R5VolumetricCloudRuntime,
    R6VolumetricCloudShadowRuntime, RenderPassInput,
};
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessResourcePool, BindlessSamplerHandle,
    BindlessStorageImage2dHandle, BindlessTexture3dHandle, BindlessTextureHandle, BlendState,
    CAMERA_HISTORY_VALID, CanvasExtent, CanvasFormat, CanvasLifetime, ComputePipelineDesc,
    DepthState, DispatchComputeCommand, DrawCommand, DrawPrimitive, GraphicsPipelineDesc,
    HeadlessDevice, HistoryResetReason, LoadOp, OutputColorContract, PassBufferAccess,
    PassBufferBinding, PassCommand, PolygonMode, PrimitiveTopology, RenderStrategy,
    SPIRV_MAGIC_NUMBER, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle,
    ShaderReflectionDesc, ShaderStage, StencilState, StrategyFrameInput, VertexInputLayout,
    VulkanBindlessPool,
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
        vec![
            "csm_shadow_cascade_0",
            "csm_shadow_cascade_1",
            "main_hdr_pbr",
            "sky_atmosphere",
            "post_tonemap"
        ]
    );
    assert_eq!(strategy.effective_csm_cascade_count(), 2);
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
            width: 2048,
            height: 2048,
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
            width: 4096,
            height: 4096,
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

fn minimal_valid_spirv_words() -> Vec<u32> {
    vec![SPIRV_MAGIC_NUMBER, 0x0001_0000, 0, 1, 0]
}

fn sample_injected_graphics_pipeline(label: &str) -> ShaderPipelineDesc {
    ShaderPipelineDesc::Graphics(Box::new(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: minimal_valid_spirv_words(),
            reflection: ShaderReflectionDesc::default(),
            source_label: format!("{label}.vert"),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: minimal_valid_spirv_words(),
            reflection: ShaderReflectionDesc::default(),
            source_label: format!("{label}.frag"),
        }),
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: unbound_3d_core::CullMode::None,
        front_face: unbound_3d_core::FrontFace::CounterClockwise,
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::default()],
        color_formats: vec![CanvasFormat::Rgba16Float],
        depth_stencil_format: Some(CanvasFormat::D32Float),
        msaa_samples: 1,
        push_constant_size: 4,
    }))
}

fn build_parity_quad_mesh() -> MeshData {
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
    MeshData::new(
        vertices,
        vec![0, 1, 2, 0, 2, 3],
        vec![Submesh::new(0, 6, 0)],
        vec![
            PbrMaterial::default()
                .with_base_color([0.75, 0.55, 0.35, 1.0])
                .with_roughness(0.45),
        ],
    )
}

#[test]
fn pbr_renderer_direct_legacy_and_render_graph_unified_backend_parity_on_lavapipe() {
    let mut renderer = HeadlessPbrRenderer::new().expect("headless PBR renderer must init");
    assert_eq!(
        renderer.renderer().execution_backend(),
        PbrExecutionBackend::RenderGraphUnified
    );
    renderer
        .upload_mesh(build_parity_quad_mesh())
        .expect("upload parity quad mesh");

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
    input.requested_msaa = 1;
    input.clear_color = [0.05, 0.08, 0.12, 1.0];

    for tier in [
        RenderQualityTier::Preview,
        RenderQualityTier::Studio,
        RenderQualityTier::Ultra,
    ] {
        input.quality_tier = tier;
        input.shadows_enabled = true;
        input.debug_mode = DebugShadingMode::SolidLit;

        renderer
            .renderer_mut()
            .set_execution_backend(PbrExecutionBackend::DirectLegacy);
        let legacy_rgba = renderer
            .render_rgba8(&input)
            .expect("render DirectLegacy frame");
        let legacy_shadow_res = renderer.diagnostics_snapshot().shadow_resolution;

        renderer
            .renderer_mut()
            .set_execution_backend(PbrExecutionBackend::RenderGraphUnified);
        let unified_rgba = renderer
            .render_rgba8(&input)
            .expect("render RenderGraphUnified frame");
        let unified_snap = renderer.diagnostics_snapshot().clone();

        assert_eq!(unified_snap.shadow_resolution, legacy_shadow_res);
        assert!(renderer.renderer().unified_frame_count() > 0);
        assert!(renderer.renderer().unified_transient_slot_count() > 0);
        assert!(renderer.renderer().unified_transient_heap_count() > 0);

        let max_diff = legacy_rgba
            .iter()
            .zip(unified_rgba.iter())
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        assert!(
            max_diff <= 2,
            "tier {tier:?} DirectLegacy vs RenderGraphUnified max channel diff must be <= 2, got {max_diff}"
        );
    }

    renderer
        .renderer_mut()
        .set_sky_atmosphere(Some(SkyAtmosphereConfig::noon()))
        .expect("enable sky atmosphere");
    renderer
        .renderer_mut()
        .set_bloom_config(BloomTonemapConfig::with_bloom(1.0, 0.25, 1.0))
        .expect("enable bloom");
    input.quality_tier = RenderQualityTier::Studio;

    renderer
        .renderer_mut()
        .set_execution_backend(PbrExecutionBackend::DirectLegacy);
    let legacy_sky_bloom = renderer
        .render_rgba8(&input)
        .expect("render DirectLegacy sky+bloom");

    renderer
        .renderer_mut()
        .set_execution_backend(PbrExecutionBackend::RenderGraphUnified);
    let unified_sky_bloom = renderer
        .render_rgba8(&input)
        .expect("render RenderGraphUnified sky+bloom");

    let sky_bloom_max_diff = legacy_sky_bloom
        .iter()
        .zip(unified_sky_bloom.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert!(
        sky_bloom_max_diff <= 2,
        "sky+bloom DirectLegacy vs RenderGraphUnified max channel diff must be <= 2, got {sky_bloom_max_diff}"
    );

    let hdr_pixels = renderer
        .render_hdr_linear_f32(&input)
        .expect("render HDR linear f32 in RenderGraphUnified mode");
    assert_eq!(hdr_pixels.len(), 64 * 64);
    let center_hdr = hdr_pixels[32 * 64 + 32];
    assert!(
        center_hdr[0].is_finite()
            && center_hdr[1].is_finite()
            && center_hdr[2].is_finite()
            && (center_hdr[0] > 0.01 || center_hdr[1] > 0.01 || center_hdr[2] > 0.01),
        "unified HDR center pixel must be finite and lit, got {center_hdr:?}"
    );
}

#[test]
fn default_pbr_strategy_main_pbr_injection_wires_pipelines_commands_and_preserves_cloud_shadow() {
    let mut strategy = DefaultPbrStrategy::new();

    let bad_compute = MainPbrPassInjection {
        pipelines: vec![ShaderPipelineDesc::Compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: minimal_valid_spirv_words(),
                reflection: ShaderReflectionDesc::default(),
                source_label: "bad.comp".to_owned(),
            },
            workgroup_size: [8, 8, 1],
            push_constant_size: 0,
        })],
        ..MainPbrPassInjection::new()
    };
    assert!(strategy.set_main_pbr_injection(Some(bad_compute)).is_err());

    let bad_cmd = MainPbrPassInjection {
        pipelines: vec![sample_injected_graphics_pipeline("pbr_mdi")],
        commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
            pipeline: ShaderPipelineHandle::new(0),
            push_constants: Vec::new(),
            group_count: [1, 1, 1],
        })],
        ..MainPbrPassInjection::new()
    };
    assert!(strategy.set_main_pbr_injection(Some(bad_cmd)).is_err());

    let bad_handle = MainPbrPassInjection {
        pipelines: vec![sample_injected_graphics_pipeline("pbr_mdi")],
        commands: vec![PassCommand::Draw(DrawCommand {
            pipeline: ShaderPipelineHandle::new(3),
            push_constants: Vec::new(),
            primitive: DrawPrimitive::FullscreenTriangle,
        })],
        ..MainPbrPassInjection::new()
    };
    assert!(strategy.set_main_pbr_injection(Some(bad_handle)).is_err());

    let mut bad_buf = MainPbrPassInjection::new();
    bad_buf.add_buffer_access(PassBufferBinding::whole(
        BindlessBufferHandle::INVALID,
        PassBufferAccess::IndirectCommandRead,
    ));
    assert!(strategy.set_main_pbr_injection(Some(bad_buf)).is_err());

    let bad_clear = MainPbrPassInjection::new().with_clear_color([f32::NAN, 0.0, 0.0, 1.0]);
    assert!(strategy.set_main_pbr_injection(Some(bad_clear)).is_err());

    let noise = VolumetricCloudNoiseHandles {
        shape_noise_3d: BindlessTexture3dHandle::new(51),
        detail_noise_3d: BindlessTexture3dHandle::new(52),
        weather_map_2d: BindlessTextureHandle::new(53),
        repeat_sampler: BindlessSamplerHandle::new(54),
        clamp_sampler: BindlessSamplerHandle::new(57),
    };
    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let cloud_rt = R5VolumetricCloudRuntime {
        frame: VolumetricCloudFrameInput {
            inv_view_proj: identity,
            prev_view_proj: identity,
            camera_position: [0.0, 2.0, 6.0],
            near_plane: 0.1,
            far_plane: 120.0,
            elapsed_time_sec: 1.0,
            frame_index: 0,
            history_flags: 0,
            history_reset: HistoryResetReason::NONE,
            atmosphere: VolumetricCloudAtmosphereInput::default(),
        },
        bindless: VolumetricCloudBindlessHandles {
            uniform_buffer: BindlessBufferHandle::new(50),
            noise,
            prev_history_tex: BindlessTextureHandle::new(56),
            out_history_rw: BindlessStorageImage2dHandle::new(58),
            depth_tex: BindlessTextureHandle::new(55),
        },
    };
    strategy
        .set_r5_volumetric_cloud(Some(VolumetricCloudConfig::lavapipe_ci()), Some(cloud_rt))
        .expect("configure volumetric cloud");
    let cloud_shadow_consumer_buf = BindlessBufferHandle::new(201);
    let shadow_rt = R6VolumetricCloudShadowRuntime::new(
        VolumetricCloudShadowBindlessHandles {
            uniform_buffer: BindlessBufferHandle::new(150),
            noise,
            out_shadow_rw: BindlessStorageImage2dHandle::new(151),
        },
        [0.0, 0.0, 0.0],
    )
    .with_consumer_bindings(cloud_shadow_consumer_buf, BindlessTextureHandle::new(202));
    strategy
        .set_r6_volumetric_cloud_shadow(
            Some(VolumetricCloudShadowConfig::lavapipe_ci()),
            Some(shadow_rt),
        )
        .expect("configure 2D cloud shadow");

    let mdi_indirect_buf = BindlessBufferHandle::new(301);
    let mdi_meta_buf = BindlessBufferHandle::new(302);
    let custom_clear = [0.11, 0.22, 0.33, 1.0];
    let mut injection = MainPbrPassInjection::new()
        .with_clear_color(custom_clear)
        .with_side_effect(true);
    let local_pipe = injection.add_pipeline(sample_injected_graphics_pipeline("main_pbr_mdi"));
    assert_eq!(local_pipe, ShaderPipelineHandle::new(0));
    injection.add_draw_command(DrawCommand {
        pipeline: local_pipe,
        push_constants: vec![1, 2, 3, 4],
        primitive: DrawPrimitive::FullscreenTriangle,
    });
    injection.add_buffer_access(PassBufferBinding::whole(
        mdi_indirect_buf,
        PassBufferAccess::IndirectCommandRead,
    ));
    injection.add_buffer_access(PassBufferBinding::whole(
        mdi_meta_buf,
        PassBufferAccess::ShaderRead,
    ));

    strategy
        .set_main_pbr_injection(Some(injection))
        .expect("set valid MainPbrPassInjection");
    assert!(strategy.main_pbr_injection().is_some());

    let mut input = StrategyFrameInput::new(320, 180);
    input.output_format = CanvasFormat::Rgba8Unorm;
    input.viewport_role = ViewportRole::Primary;
    let plan = strategy
        .build_frame_plan(&input)
        .expect("frame plan with MainPbrPassInjection and cloud shadow must validate");
    plan.validate().expect("plan must validate cleanly");

    let main_pass = plan
        .passes
        .iter()
        .find(|p| p.name == "main_hdr_pbr")
        .expect("main_hdr_pbr pass must exist");
    assert!(main_pass.side_effect);
    assert_eq!(
        main_pass.color_attachments[0].load_op,
        LoadOp::Clear(custom_clear)
    );
    assert_eq!(main_pass.commands.len(), 1);
    let PassCommand::Draw(remapped_draw) = &main_pass.commands[0] else {
        panic!("expected DrawCommand in main_hdr_pbr");
    };
    assert!(
        remapped_draw.pipeline.raw() > 0,
        "local handle 0 must be remapped past preceding CSM/cloud pipelines"
    );
    let ShaderPipelineDesc::Graphics(g) = &plan.pipelines[remapped_draw.pipeline.raw() as usize]
    else {
        panic!("remapped handle must reference injected graphics pipeline");
    };
    assert_eq!(g.vertex_shader.source_label, "main_pbr_mdi.vert");

    assert!(main_pass.buffer_accesses.iter().any(|b| {
        b.buffer == mdi_indirect_buf && b.access == PassBufferAccess::IndirectCommandRead
    }));
    assert!(
        main_pass
            .buffer_accesses
            .iter()
            .any(|b| { b.buffer == mdi_meta_buf && b.access == PassBufferAccess::ShaderRead })
    );
    assert!(
        main_pass.buffer_accesses.iter().any(|b| {
            b.buffer == cloud_shadow_consumer_buf && b.access == PassBufferAccess::ShaderRead
        }),
        "2D cloud shadow consumer buffer auto-wiring must remain intact when MainPbrPassInjection is active"
    );

    strategy.clear_main_pbr_injection();
    assert!(strategy.main_pbr_injection().is_none());
    let reverted = strategy
        .build_frame_plan(&input)
        .expect("reverted plan must validate");
    let reverted_main = reverted
        .passes
        .iter()
        .find(|p| p.name == "main_hdr_pbr")
        .expect("reverted main_hdr_pbr pass");
    assert!(reverted_main.commands.is_empty());
    assert!(reverted_main.buffer_accesses.iter().any(|b| {
        b.buffer == cloud_shadow_consumer_buf && b.access == PassBufferAccess::ShaderRead
    }));
}

#[test]
fn pbr_renderer_unified_backend_executes_with_main_pbr_injection_buffer_barriers_on_lavapipe() {
    let mut renderer = HeadlessPbrRenderer::new().expect("headless PBR renderer must init");
    renderer
        .upload_mesh(build_parity_quad_mesh())
        .expect("upload quad mesh");
    renderer
        .renderer_mut()
        .set_execution_backend(PbrExecutionBackend::RenderGraphUnified);

    let indirect_buf = renderer
        .bindless_pool_mut()
        .create_storage_buffer_from_slice(&[0_u32; 16])
        .expect("create bindless storage buffer for MainPbrPassInjection");

    let mut injection = MainPbrPassInjection::new();
    let local_pipe = injection.add_pipeline(sample_injected_graphics_pipeline("wave2_mdi_stub"));
    injection.add_draw_command(DrawCommand {
        pipeline: local_pipe,
        push_constants: Vec::new(),
        primitive: DrawPrimitive::FullscreenTriangle,
    });
    injection.add_buffer_access(PassBufferBinding::whole(
        indirect_buf,
        PassBufferAccess::ShaderRead,
    ));

    renderer
        .renderer_mut()
        .unified_strategy_mut()
        .set_main_pbr_injection(Some(injection))
        .expect("wire MainPbrPassInjection on unified strategy");

    let mut input = RenderPassInput::new(64, 64);
    input.camera = CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 20.0,
        projection: CameraProjection::Orthographic { half_height: 1.5 },
    };
    input.requested_msaa = 1;

    let rgba = renderer
        .render_rgba8(&input)
        .expect("render unified backend with MainPbrPassInjection buffer barriers");
    let center_idx = (32 * 64 + 32) * 4;
    let center = &rgba[center_idx..center_idx + 4];
    assert!(
        center[0] > 30 || center[1] > 30 || center[2] > 30,
        "unified backend with MainPbrPassInjection must render lit center pixels, got {center:?}"
    );
    assert_eq!(renderer.renderer().unified_frame_count(), 1);

    renderer
        .renderer_mut()
        .unified_strategy_mut()
        .clear_main_pbr_injection();
    renderer
        .bindless_pool_mut()
        .destroy_storage_buffer(indirect_buf)
        .expect("destroy bindless buffer");
}

#[test]
fn r7_w2_default_pbr_strategy_wires_main_pbr_mdi_part_and_async_compute_hints() {
    use std::collections::BTreeMap;

    use bytemuck::Zeroable;
    use unbound_3d_pipelines::passes::ddgi::DdgiPassConfig;
    use unbound_3d_pipelines::passes::main_pbr_mdi::{
        MainPbrMdiBindings, MainPbrMdiConfig, MainPbrMdiPart,
    };
    use unbound_3d_pipelines::passes::volumetric_cloud::{
        VolumetricCloudAtmosphereInput, VolumetricCloudBindlessHandles, VolumetricCloudConfig,
        VolumetricCloudFrameInput, VolumetricCloudNoiseHandles,
        VolumetricCloudShadowBindlessHandles, VolumetricCloudShadowConfig,
    };
    use unbound_3d_pipelines::passes::volumetric_fog::{
        FogMode, VolumetricFogCompositePushConstants, VolumetricFogConfig,
        VolumetricFogInjectPushConstants, VolumetricFogIntegratePushConstants, VolumetricFogTier,
    };
    use unbound_3d_pipelines::{
        MdiBatchMeta, MdiCompactionBufferSet, R5DdgiRuntime, R5VolumetricCloudRuntime,
        R5VolumetricFogRuntime, R6VolumetricCloudShadowRuntime,
    };
    use unbound_3d_render::{
        BindlessSamplerHandle, BindlessStorageImage2dHandle, BindlessTexture3dHandle,
        BindlessTextureHandle, CompiledRenderGraph, HistoryResetReason, MeshId, PassQueueHint,
        ShaderPipelineHandle,
    };

    let mut strategy = DefaultPbrStrategy::new();
    let mdi_part = MainPbrMdiPart::new(MainPbrMdiConfig::standard()).expect("valid MainPbrMdiPart");
    let mdi_bindings = MainPbrMdiBindings {
        mdi: MdiCompactionBufferSet {
            params_buf: BindlessBufferHandle::new(1),
            instances_buf: BindlessBufferHandle::new(2),
            templates_buf: BindlessBufferHandle::new(3),
            buckets_buf: BindlessBufferHandle::new(4),
            indirect_cmds_buf: BindlessBufferHandle::new(5),
            batch_counters_buf: BindlessBufferHandle::new(6),
            visible_meta_buf: Some(BindlessBufferHandle::new(7)),
            visibility_bitset_buf: None,
            frustum_bitset_buf: None,
        },
        instance_data_buf: BindlessBufferHandle::new(16),
        frame_globals_buf: BindlessBufferHandle::new(17),
        material_buf: BindlessBufferHandle::new(18),
        material_count: 8,
        default_material_slot: 0,
    };
    let mdi_batches = [MdiBatchMeta {
        mesh_id: MeshId::new(1),
        pipeline: ShaderPipelineHandle::new(0),
        cmd_offset: 0,
        max_draws: 16,
        counter_index: 0,
    }];
    let wired = strategy
        .set_main_pbr_mdi(&mdi_part, &mdi_bindings, &mdi_batches)
        .expect("wire MainPbrMdiPart into DefaultPbrStrategy");
    assert!(
        wired,
        "MainPbrMdiPart must produce active MainPbrPassInjection"
    );

    let ddgi_cfg = DdgiPassConfig {
        enabled: true,
        ..DdgiPassConfig::default()
    };
    let ddgi_rt = R5DdgiRuntime {
        cascade_idx: 0,
        irradiance_atlas_extent: (16, 16),
        visibility_atlas_extent: (16, 16),
        probe_meta_buf: BindlessBufferHandle::new(20),
        ray_payload_buf: BindlessBufferHandle::new(21),
        active_list_buf: BindlessBufferHandle::new(22),
        trace_args_buf: BindlessBufferHandle::new(23),
        update_args_buf: BindlessBufferHandle::new(24),
        shared_secondary_ddgi: false,
    };
    strategy
        .set_r5_ddgi(Some(ddgi_cfg), Some(ddgi_rt))
        .expect("wire DDGI runtime");

    let noise = VolumetricCloudNoiseHandles {
        shape_noise_3d: BindlessTexture3dHandle::new(51),
        detail_noise_3d: BindlessTexture3dHandle::new(52),
        weather_map_2d: BindlessTextureHandle::new(53),
        repeat_sampler: BindlessSamplerHandle::new(54),
        clamp_sampler: BindlessSamplerHandle::new(57),
    };
    let cloud_cfg = VolumetricCloudConfig::lavapipe_ci();
    let cloud_rt = R5VolumetricCloudRuntime {
        frame: VolumetricCloudFrameInput {
            inv_view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            prev_view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            camera_position: [0.0, 2.0, 6.0],
            near_plane: 0.1,
            far_plane: 120.0,
            elapsed_time_sec: 1.0,
            frame_index: 0,
            history_flags: 0,
            history_reset: HistoryResetReason::NONE,
            atmosphere: VolumetricCloudAtmosphereInput::default(),
        },
        bindless: VolumetricCloudBindlessHandles {
            uniform_buffer: BindlessBufferHandle::new(50),
            noise,
            prev_history_tex: BindlessTextureHandle::new(56),
            out_history_rw: BindlessStorageImage2dHandle::new(58),
            depth_tex: BindlessTextureHandle::new(55),
        },
    };
    strategy
        .set_r5_volumetric_cloud(Some(cloud_cfg), Some(cloud_rt))
        .expect("wire volumetric cloud");

    let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
    let shadow_rt = R6VolumetricCloudShadowRuntime {
        shadow_handles: VolumetricCloudShadowBindlessHandles {
            uniform_buffer: BindlessBufferHandle::new(60),
            noise,
            out_shadow_rw: BindlessStorageImage2dHandle::new(61),
        },
        shadow_world_center: [0.0, 0.0, 0.0],
        shadow_tex_handle: Some(BindlessTextureHandle::new(62)),
        linear_sampler_handle: Some(BindlessSamplerHandle::new(57)),
        consumer_buf_handle: Some(BindlessBufferHandle::new(63)),
        intensity_override: None,
    };
    strategy
        .set_r6_volumetric_cloud_shadow(Some(shadow_cfg), Some(shadow_rt))
        .expect("wire volumetric cloud shadow");

    let mut fog_cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
    fog_cfg.fog_mode = FogMode::VolumetricOnly;
    let fog_rt = R5VolumetricFogRuntime {
        inject_push_constants: VolumetricFogInjectPushConstants::zeroed(),
        integrate_push_constants: VolumetricFogIntegratePushConstants::zeroed(),
        composite_push_constants: VolumetricFogCompositePushConstants::zeroed(),
        history_reset: HistoryResetReason::NONE,
        frame_index: 0,
        dt: 1.0 / 60.0,
    };
    strategy
        .set_r5_volumetric_fog(Some(fog_cfg), Some(fog_rt))
        .expect("wire volumetric fog");

    let input = StrategyFrameInput::new(320, 180);
    let plan = strategy
        .build_frame_plan(&input)
        .expect("build converged R7 W2 frame plan");
    plan.validate().expect("converged plan must validate");

    let main_pass = plan
        .passes
        .iter()
        .find(|p| p.name == "main_hdr_pbr")
        .expect("main_hdr_pbr pass must exist");
    assert_eq!(main_pass.commands.len(), 1);
    assert!(matches!(
        &main_pass.commands[0],
        PassCommand::Draw(draw) if matches!(draw.primitive, DrawPrimitive::IndirectCount { .. })
    ));
    assert!(main_pass.buffer_accesses.iter().any(|b| {
        b.buffer == mdi_bindings.mdi.indirect_cmds_buf
            && b.access == PassBufferAccess::IndirectCommandRead
    }));

    for expected_async in [
        "ddgi_c0_clear_args",
        "ddgi_c0_classify",
        "ddgi_c0_trace_shade",
        "ddgi_c0_atlas_update",
        "volumetric_cloud_shadow",
        "volumetric_fog_inject",
    ] {
        assert_eq!(
            plan.pass_queue_hint(expected_async),
            PassQueueHint::AsyncCompute,
            "heavy compute pass '{expected_async}' must carry AsyncCompute queue hint"
        );
    }

    let mut external_initial = BTreeMap::new();
    for (idx, canvas) in plan.canvases.iter().enumerate() {
        if canvas.name == "ddgi_irradiance_prev" || canvas.name == "ddgi_visibility_prev" {
            external_initial.insert(
                unbound_3d_render::CanvasId::new(idx as u32),
                unbound_3d_render::ResourceState::ComputeShaderRead,
            );
        }
    }
    let compiled = CompiledRenderGraph::from_strategy_plan_with_inspection(
        &plan,
        320,
        180,
        &BTreeMap::new(),
        &external_initial,
        None,
    )
    .expect("compile converged StrategyFramePlan with AsyncCompute hints");
    assert!(
        compiled.has_async_compute_passes(),
        "compiled graph must preserve AsyncCompute queue hints"
    );
}

#[test]
fn r7_w2_pipeline_cache_persistence_roundtrip_for_pbr_renderer_and_offscreen_session_on_lavapipe() {
    use unbound_3d_render::OffscreenGraphSession;
    use unbound_3d_render::cache_store::{PipelineCacheInvalidateReason, PipelineCacheLoadOutcome};

    let tmp_dir = std::env::temp_dir().join(format!(
        "unbound3d_r7_w2_cache_roundtrip_{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&tmp_dir).expect("create temp cache dir");
    let pbr_cache_path = tmp_dir.join("pbr_renderer.vkcache");
    let graph_cache_path = tmp_dir.join("offscreen_graph.vkcache");
    let _ = std::fs::remove_file(&pbr_cache_path);
    let _ = std::fs::remove_file(&graph_cache_path);

    let headless = HeadlessPbrRenderer::new().expect("headless PBR renderer must init");
    assert_eq!(
        headless.renderer().execution_backend(),
        PbrExecutionBackend::RenderGraphUnified
    );
    let exported_pbr = headless
        .renderer()
        .export_pipeline_cache_bytes()
        .expect("export PbrRenderer persisted pipeline cache bytes");
    assert!(!exported_pbr.is_empty());
    headless
        .renderer()
        .save_pipeline_cache_to_path(&pbr_cache_path)
        .expect("atomically save PbrRenderer pipeline cache");
    let saved_bytes = std::fs::read(&pbr_cache_path).expect("read saved PbrRenderer cache");
    assert_eq!(saved_bytes, exported_pbr);

    let session_cold = OffscreenGraphSession::new_with_pipeline_cache_path(&graph_cache_path)
        .expect("cold OffscreenGraphSession with pipeline cache path");
    assert_eq!(
        session_cold.pipeline_cache_load_outcome(),
        PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::EmptyInput)
    );
    session_cold
        .save_pipeline_cache_to_path(&graph_cache_path)
        .expect("atomically save OffscreenGraphSession pipeline cache");
    drop(session_cold);

    let session_warm = OffscreenGraphSession::new_with_pipeline_cache_path(&graph_cache_path)
        .expect("warm OffscreenGraphSession with pipeline cache path");
    assert_eq!(
        session_warm.pipeline_cache_load_outcome(),
        PipelineCacheLoadOutcome::Loaded
    );
    drop(session_warm);

    let session_from_pbr = OffscreenGraphSession::new_with_persisted_pipeline_cache(&exported_pbr)
        .expect("OffscreenGraphSession loading PbrRenderer persisted cache");
    assert_eq!(
        session_from_pbr.pipeline_cache_load_outcome(),
        PipelineCacheLoadOutcome::Loaded
    );
    drop(session_from_pbr);
    drop(headless);

    let _ = std::fs::remove_file(&pbr_cache_path);
    let _ = std::fs::remove_file(&graph_cache_path);
    let _ = std::fs::remove_dir(&tmp_dir);
}
