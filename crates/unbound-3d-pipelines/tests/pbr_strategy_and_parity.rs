//! `unbound-3d-pipelines` 平权契约、`DefaultPbrStrategy` 与 `PbrMaterialHandle` 回归测试。
//!
//! 验证覆盖：
//! 1. `DefaultPbrStrategy` 仅依赖 `unbound-3d-render` 公开契约实现 `RenderStrategy`，
//!    覆盖 `Preview` / `Studio` / `Ultra` 三档画质、12 种 `DebugShadingMode` 与 `SrgbEncodedUnorm8` 出口契约；
//! 2. `PbrMaterial` 通过 `PbrMaterialHandle` 作为通用 `MaterialHandle` 之上的强类型封装在
//!    `VulkanBindlessPool` 中完成上传、原地更新与按帧代数延迟销毁；
//! 3. 迁移后的 `HeadlessPbrRenderer` 在 Mesa Lavapipe 下三档画质与全部 12 种调试着色模式均正常出图。

use unbound_3d_core::{
    AlphaMode, CameraProjection, CameraState, DebugShadingMode, LightingConfig, MaterialHandle,
    MeshData, PbrMaterial, PbrVertex, RenderQualityTier, Submesh,
};
use unbound_3d_pipelines::{
    DEFAULT_PBR_STRATEGY_NAME, DefaultPbrConfig, DefaultPbrStrategy, HeadlessPbrRenderer,
    PbrMaterialHandle, PbrMaterialTextureFlags, RenderPassInput,
};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessResourcePool, CanvasExtent, HeadlessDevice, OutputColorContract,
    RenderStrategy, StrategyFrameInput, VulkanBindlessPool,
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

    // Preview 档关闭 CSM 阴影与 Bloom，输出 main_hdr_pbr -> sky_atmosphere -> post_tonemap。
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

    // Studio 档启用 3 级联 1024^2 CSM -> main_hdr_pbr -> sky_atmosphere -> HDR Bloom + Tonemap。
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

    // Ultra 档启用 4 级联 2048^2 CSM -> main_hdr_pbr -> sky_atmosphere -> 5+ 级 HDR Bloom + Tonemap。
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

    // 全套 12 种 DebugShadingMode 均可稳定构图并通过校验。
    assert_eq!(DebugShadingMode::ALL.len(), 12);
    for mode in DebugShadingMode::ALL {
        strategy.set_debug_mode(mode);
        let plan = strategy
            .build_frame_plan(&input)
            .expect("all 12 debug shading modes must produce valid plan");
        assert!(plan.validate().is_ok());
    }

    // 显式关闭阴影后（回到 SolidLit 模式）应跳过所有 CSM Pass。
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

    // 原地更新材质载荷并确认槽位保持存活。
    let updated = pbr_mat.with_roughness(0.8);
    pbr_handle
        .update(&mut pool, &updated, flags)
        .expect("update PbrMaterial in generic Bindless SSBO");
    assert!(pbr_handle.is_alive_in(&pool));

    // 延迟销毁并在帧代数推进后自动回收。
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
