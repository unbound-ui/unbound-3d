use std::collections::BTreeMap;
use std::ffi::CStr;

use unbound_3d_core::{
    CameraProjection, CameraState, HeightFogConfig, MaterialHandle, PbrVertex, RenderLayerMask,
    RenderQualityTier, SurfaceShadingFlags, ToonMaterial,
};
use unbound_3d_pipelines::passes::ddgi::{DdgiCascadeConfig, DdgiPassConfig};
use unbound_3d_pipelines::passes::decal_cluster::{
    DecalClusterConfig, DecalClusterCullPushConstants,
};
use unbound_3d_pipelines::passes::depth_normal_prepass::{
    DepthNormalPrepassConfig, PrepassStencilWriteGroup, STENCIL_BIT_TABLE_ALL_USED,
    STENCIL_RECEIVE_DECALS, STENCIL_SHADING_MODEL_PBR, STENCIL_SHADING_MODEL_TAG,
    STENCIL_SHADING_MODEL_TOON, STENCIL_STYLIZED_OUTLINE_EXCLUDE,
    stencil_outline_exclude_test_state, stencil_shading_model_write_state, stencil_test_bits_equal,
    stencil_write_bits,
};
use unbound_3d_pipelines::passes::gpu_particles::{
    ComputeVfxBuffers, ComputeVfxConfig, ComputeVfxFrameParams,
};
use unbound_3d_pipelines::passes::hiz_occlusion_cull::{
    HiZCullBucketMeta, HiZCullBufferSet, HiZOcclusionCullConfig,
};
use unbound_3d_pipelines::passes::hiz_pyramid::HiZPyramidConfig;
use unbound_3d_pipelines::passes::ssgi::SsgiConfig;
use unbound_3d_pipelines::passes::volumetric_cloud::{
    VolumetricCloudAtmosphereInput, VolumetricCloudBindlessHandles, VolumetricCloudConfig,
    VolumetricCloudFrameInput, VolumetricCloudNoiseHandles, VolumetricCloudQuality,
};
use unbound_3d_pipelines::passes::volumetric_fog::{
    FogMode, VolumetricFogConfig, VolumetricFogTier,
};
use unbound_3d_pipelines::strategy::{
    R5ComputeVfxRuntime, R5DdgiRuntime, R5HiZCullRuntime, R5VolumetricCloudRuntime,
    R5VolumetricFogRuntime,
};
use unbound_3d_pipelines::{
    DefaultPbrConfig, DefaultPbrStrategy, IntermediateCaptureInspector,
    MIXED_HDR_OUTLINE_PASS_NAME, MIXED_HDR_PBR_PASS_NAME, MIXED_HDR_TOON_PASS_NAME,
    MixedStyleConfig, MixedStyleStrategy, PassCaptureRequestSet, compute_rgba8_channel_stats,
};
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::{
    BindlessBufferHandle, BindlessSamplerHandle, BindlessStorageImage2dHandle,
    BindlessTexture3dHandle, BindlessTextureHandle, CanvasFormat, CanvasId, CanvasLifetime,
    CompiledRenderGraph, HistoryResetReason, MeshId, RenderStrategy, RenderableInstanceEntry,
    ResourceState, ShaderPipelineHandle, StrategyFrameInput, StrategyFramePlan,
};

const CI_SMOKE_MAX_PARTICLES: u32 = 16_384;
const CI_SMOKE_MAX_INSTANCES: u32 = 4_096;
const CI_SMOKE_MAX_ACTIVE_DECALS: u32 = 128;
const CI_SMOKE_FROXEL_DIMS: [u32; 3] = [64, 36, 32];
const CI_SMOKE_FROXEL_MAX_BYTES: u64 = 1_800_000;
const CI_SMOKE_DDGI_PROBES: [u32; 3] = [8, 4, 8];
const CI_SMOKE_DDGI_RAYS_PER_PROBE: u32 = 32;
const CI_SMOKE_CLOUD_PRIMARY_STEPS: u32 = 16;
const CI_SMOKE_CLOUD_LIGHT_STEPS: u32 = 2;

const IDENTITY_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn gpu_tests_enabled() -> bool {
    std::env::var_os("UNBOUND_TEST_GPU").is_some()
}

fn test_camera() -> CameraState {
    CameraState {
        position: [0.0, 1.2, 4.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 120.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 55.0_f32.to_radians(),
        },
    }
}

fn make_frame_input(
    viewport_role: ViewportRole,
    frame_index: u64,
    history_valid: bool,
) -> StrategyFrameInput {
    let mut input = StrategyFrameInput::new(128, 72);
    input.camera = test_camera();
    input.viewport_role = viewport_role;
    input.frame_index = frame_index;
    input.history_valid = history_valid;
    input
}

fn build_ci_smoke_r5_strategy() -> DefaultPbrStrategy {
    const {
        assert!(CI_SMOKE_MAX_PARTICLES <= 16_384);
        assert!(CI_SMOKE_MAX_INSTANCES <= 4_096);
        assert!(CI_SMOKE_MAX_ACTIVE_DECALS <= 128);
    }
    assert_eq!(
        VolumetricFogTier::LavapipeCi.grid_dims(),
        CI_SMOKE_FROXEL_DIMS
    );
    assert!(VolumetricFogTier::LavapipeCi.total_volume_bytes() <= CI_SMOKE_FROXEL_MAX_BYTES);
    assert_eq!(
        CI_SMOKE_DDGI_PROBES[0] * CI_SMOKE_DDGI_PROBES[1] * CI_SMOKE_DDGI_PROBES[2],
        256
    );
    assert_eq!(CI_SMOKE_DDGI_RAYS_PER_PROBE, 32);
    assert_eq!(VolumetricCloudQuality::LavapipeCi.scale_milli(), 250);
    assert_eq!(CI_SMOKE_CLOUD_PRIMARY_STEPS, 16);
    assert_eq!(CI_SMOKE_CLOUD_LIGHT_STEPS, 2);

    let cfg = DefaultPbrConfig {
        quality_tier: RenderQualityTier::Studio,
        shadows_enabled: true,
        height_fog: HeightFogConfig {
            enabled: true,
            ..HeightFogConfig::default()
        },
        ..DefaultPbrConfig::default()
    };
    let mut strategy = DefaultPbrStrategy::with_config(cfg);
    strategy
        .set_hiz_config(Some(HiZPyramidConfig::standard()))
        .expect("valid hiz config");

    strategy
        .set_r5_hiz_cull(
            Some(HiZOcclusionCullConfig::standard()),
            Some(R5HiZCullRuntime {
                buffers: HiZCullBufferSet {
                    params_pass1_buf: BindlessBufferHandle::new(10),
                    params_pass2_buf: BindlessBufferHandle::new(11),
                    instances_buf: BindlessBufferHandle::new(12),
                    templates_buf: BindlessBufferHandle::new(13),
                    buckets_buf: BindlessBufferHandle::new(14),
                    indirect_cmds_pass1_buf: BindlessBufferHandle::new(15),
                    draw_counts_pass1_buf: BindlessBufferHandle::new(16),
                    indirect_cmds_pass2_buf: BindlessBufferHandle::new(17),
                    draw_counts_pass2_buf: BindlessBufferHandle::new(18),
                    visibility_bitset_buf: BindlessBufferHandle::new(19),
                    frustum_bitset_buf: BindlessBufferHandle::new(20),
                },
                instance_buffer: BindlessBufferHandle::new(12),
                buckets: vec![HiZCullBucketMeta {
                    mesh_id: MeshId::new(1),
                    pipeline: ShaderPipelineHandle::new(1),
                    cmd_offset: 0,
                    max_draws: CI_SMOKE_MAX_INSTANCES,
                    count_offset: 0,
                }],
                instance_count: 64,
                roughness: 0.5,
                surface_flags: SurfaceShadingFlags::from_bits_truncate(0),
            }),
        )
        .expect("valid hiz cull config");

    let mut decal_cfg = DecalClusterConfig::standard();
    decal_cfg.max_active_decals = CI_SMOKE_MAX_ACTIVE_DECALS;
    let decal_pc = DecalClusterCullPushConstants {
        inv_view_proj: IDENTITY_MAT4,
        decal_buffer_handle: 30,
        cluster_header_buffer_handle: 31,
        cluster_index_buffer_handle: 32,
        decal_count: 16,
        near_plane: 0.1,
        far_plane: 120.0,
        cluster_dim_x: decal_cfg.cluster_dim[0],
        cluster_dim_y: decal_cfg.cluster_dim[1],
        cluster_dim_z: decal_cfg.cluster_dim[2],
        max_decals_per_cluster: decal_cfg.max_decals_per_cluster,
        _pad0: 0,
        _pad1: 0,
    };
    strategy
        .set_r5_decal_cluster(Some(decal_cfg), Some(decal_pc))
        .expect("valid decal config");

    let mut ddgi_cascade = DdgiCascadeConfig::standard_preset();
    ddgi_cascade.probe_counts = CI_SMOKE_DDGI_PROBES;
    ddgi_cascade.rays_per_probe = CI_SMOKE_DDGI_RAYS_PER_PROBE;
    let ddgi_cfg = DdgiPassConfig {
        enabled: true,
        cascades: vec![ddgi_cascade],
    };
    strategy
        .set_r5_ddgi(
            Some(ddgi_cfg),
            Some(R5DdgiRuntime {
                cascade_idx: 0,
                probe_meta_buf: BindlessBufferHandle::new(40),
                ray_payload_buf: BindlessBufferHandle::new(41),
                active_list_buf: BindlessBufferHandle::new(42),
                trace_args_buf: BindlessBufferHandle::new(43),
                update_args_buf: BindlessBufferHandle::new(44),
                irradiance_atlas_extent: (64, 32),
                visibility_atlas_extent: (128, 64),
                shared_secondary_ddgi: true,
            }),
        )
        .expect("valid ddgi config");

    strategy
        .set_r5_ssgi(Some(SsgiConfig::standard()))
        .expect("valid ssgi config");

    let mut fog_cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
    fog_cfg.fog_mode = FogMode::VolumetricOnly;
    let fog_rt = R5VolumetricFogRuntime {
        inject_push_constants: bytemuck::Zeroable::zeroed(),
        integrate_push_constants: bytemuck::Zeroable::zeroed(),
        composite_push_constants: bytemuck::Zeroable::zeroed(),
        history_reset: HistoryResetReason::NONE,
        frame_index: 0,
        dt: 1.0 / 60.0,
    };
    strategy
        .set_r5_volumetric_fog(Some(fog_cfg), Some(fog_rt))
        .expect("valid volumetric fog config");

    let cloud_cfg = VolumetricCloudConfig::lavapipe_ci();
    let cloud_rt = R5VolumetricCloudRuntime {
        frame: VolumetricCloudFrameInput {
            inv_view_proj: IDENTITY_MAT4,
            prev_view_proj: IDENTITY_MAT4,
            camera_position: [0.0, 1.2, 4.0],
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
            noise: VolumetricCloudNoiseHandles {
                shape_noise_3d: BindlessTexture3dHandle::new(51),
                detail_noise_3d: BindlessTexture3dHandle::new(52),
                weather_map_2d: BindlessTextureHandle::new(53),
                repeat_sampler: BindlessSamplerHandle::new(54),
                clamp_sampler: BindlessSamplerHandle::new(55),
            },
            prev_history_tex: BindlessTextureHandle::new(56),
            out_history_rw: BindlessStorageImage2dHandle::new(57),
            depth_tex: BindlessTextureHandle::new(58),
        },
    };
    strategy
        .set_r5_volumetric_cloud(Some(cloud_cfg), Some(cloud_rt))
        .expect("valid volumetric cloud config");

    let mut vfx_cfg = ComputeVfxConfig::standard();
    vfx_cfg.max_particles = CI_SMOKE_MAX_PARTICLES;
    let vfx_rt = R5ComputeVfxRuntime {
        buffers: ComputeVfxBuffers {
            dead_list: BindlessBufferHandle::new(60),
            alive_list_a: BindlessBufferHandle::new(61),
            alive_list_b: BindlessBufferHandle::new(62),
            alive_alpha_list: BindlessBufferHandle::new(63),
            alive_additive_list: BindlessBufferHandle::new(64),
            particle_state: BindlessBufferHandle::new(65),
            counters: BindlessBufferHandle::new(66),
            bucket_counters: BindlessBufferHandle::new(67),
            sim_indirect: BindlessBufferHandle::new(68),
            draw_indirect: BindlessBufferHandle::new(69),
            emit_requests: BindlessBufferHandle::new(70),
            camera_uniform: BindlessBufferHandle::new(71),
            billboard_mesh_id: MeshId::new(2),
        },
        params: ComputeVfxFrameParams {
            frame_index: 0,
            emit_count: 64,
            emit_requests_capacity: 256,
            dt: 1.0 / 60.0,
            gravity: [0.0, -9.81, 0.0],
            drag: 0.1,
            depth_collision_enabled: false,
            collision_restitution: 0.4,
            collision_thickness: 0.05,
            soft_particles_enabled: true,
            soft_fade_scale: 1.0,
            depth_snapshot_tex_handle: 72,
            linear_sampler_handle: 73,
            froxel_tex3d_handle: 0,
            froxel_sampler_handle: 0,
            froxel_near: 0.1,
            froxel_far: 120.0,
        },
    };
    strategy
        .set_r5_compute_vfx(Some(vfx_cfg), Some(vfx_rt))
        .expect("valid compute vfx config");

    strategy
}

fn find_pass_pos(plan: &StrategyFramePlan, prefix: &str) -> usize {
    plan.passes
        .iter()
        .position(|p| p.name.starts_with(prefix))
        .unwrap_or_else(|| panic!("expected pass starting with '{prefix}' in plan"))
}

fn compile_r5_plan(plan: &StrategyFramePlan) -> CompiledRenderGraph {
    let mut external_initial_states = BTreeMap::new();
    for (idx, canvas) in plan.canvases.iter().enumerate() {
        if canvas.name == "ddgi_irradiance_prev" || canvas.name == "ddgi_visibility_prev" {
            external_initial_states
                .insert(CanvasId::new(idx as u32), ResourceState::ComputeShaderRead);
        }
    }
    CompiledRenderGraph::from_strategy_plan_with_inspection(
        plan,
        128,
        72,
        &BTreeMap::new(),
        &external_initial_states,
        None,
    )
    .expect("R5 plan must compile without cycle or invalid state transition")
}

#[test]
fn r5_full_10_stage_acyclic_render_graph_assembly() {
    let mut strategy = build_ci_smoke_r5_strategy();

    let frame1_input = make_frame_input(ViewportRole::Primary, 0, false);
    let plan1 = strategy
        .build_frame_plan(&frame1_input)
        .expect("frame 1 R5 full plan");
    let graph1 = compile_r5_plan(&plan1);
    assert!(graph1.execution_order().len() >= 15);

    let frame2_input = make_frame_input(ViewportRole::Primary, 1, true);
    let plan2 = strategy
        .build_frame_plan(&frame2_input)
        .expect("frame 2 R5 full plan with hiz_pyramid@prev");
    let graph2 = compile_r5_plan(&plan2);
    assert!(graph2.execution_order().len() >= 15);

    let p_csm = find_pass_pos(&plan2, "csm_shadow_cascade_0");
    let p_cull1 = find_pass_pos(&plan2, "hiz_cull_pass1");
    let p_pre1 = find_pass_pos(&plan2, "prepass_pass1");
    let p_cull2 = find_pass_pos(&plan2, "hiz_cull_pass2");
    let p_pre2 = find_pass_pos(&plan2, "prepass_pass2");
    let p_decal = find_pass_pos(&plan2, "decal_cluster");
    let p_ddgi = find_pass_pos(&plan2, "ddgi_");
    let p_main = find_pass_pos(&plan2, "main_hdr_pbr");
    let p_ssgi = find_pass_pos(&plan2, "ssgi");
    let p_sky = find_pass_pos(&plan2, "sky_atmosphere");
    let p_cloud_trace = find_pass_pos(&plan2, "volumetric_cloud_trace");
    let p_cloud_comp = find_pass_pos(&plan2, "volumetric_cloud_composite");
    let p_fog_inj = find_pass_pos(&plan2, "volumetric_fog_inject");
    let p_fog_int = find_pass_pos(&plan2, "volumetric_fog_integrate");
    let p_fog_comp = find_pass_pos(&plan2, "volumetric_fog_composite");
    let p_vfx = find_pass_pos(&plan2, "vfx_");
    let p_bloom = find_pass_pos(&plan2, "post_tonemap");

    assert!(p_csm < p_cull1);
    assert!(p_cull1 < p_pre1);
    assert!(p_pre1 < p_cull2);
    assert!(p_cull2 < p_pre2);
    assert!(p_pre2 < p_decal);
    assert!(p_decal < p_main);
    assert!(p_ddgi < p_main);
    assert!(p_main < p_ssgi);
    assert!(p_ssgi < p_sky);
    assert!(p_sky < p_cloud_trace);
    assert!(p_cloud_trace < p_cloud_comp);
    assert!(p_cloud_comp < p_fog_comp);
    assert!(p_fog_inj < p_fog_int);
    assert!(p_fog_int < p_fog_comp);
    assert!(p_fog_comp < p_vfx);
    assert!(p_vfx < p_bloom);
}

#[test]
fn r5_toggle_off_zero_history_canvas_allocation() {
    let input = make_frame_input(ViewportRole::Primary, 1, true);

    {
        let mut s = build_ci_smoke_r5_strategy();
        s.set_r5_hiz_cull(None, None).expect("disable hiz cull");
        s.set_r5_ssgi(None).expect("disable ssgi");
        s.set_hiz_config(None).expect("disable hiz");
        let plan = s.build_frame_plan(&input).expect("plan without hiz");
        assert!(!plan.canvases.iter().any(|c| c.name.contains("hiz")));
        assert!(!plan.passes.iter().any(|p| p.name.contains("hiz")));
        compile_r5_plan(&plan);
    }

    {
        let mut s = build_ci_smoke_r5_strategy();
        s.set_r5_ddgi(None, None).expect("disable ddgi");
        let plan = s.build_frame_plan(&input).expect("plan without ddgi");
        assert!(!plan.canvases.iter().any(|c| c.name.contains("ddgi")));
        assert!(!plan.passes.iter().any(|p| p.name.contains("ddgi")));
        compile_r5_plan(&plan);
    }

    {
        let mut s = build_ci_smoke_r5_strategy();
        s.set_r5_volumetric_fog(None, None)
            .expect("disable volumetric fog");
        let plan = s.build_frame_plan(&input).expect("plan without fog");
        assert!(
            !plan
                .canvases
                .iter()
                .any(|c| c.name.contains("volumetric_fog"))
        );
        assert!(
            !plan
                .passes
                .iter()
                .any(|p| p.name.contains("volumetric_fog"))
        );
        compile_r5_plan(&plan);
    }

    {
        let mut s = build_ci_smoke_r5_strategy();
        s.set_r5_volumetric_cloud(None, None)
            .expect("disable volumetric cloud");
        let plan = s.build_frame_plan(&input).expect("plan without cloud");
        assert!(
            !plan
                .canvases
                .iter()
                .any(|c| c.name.contains("volumetric_cloud"))
        );
        assert!(
            !plan
                .passes
                .iter()
                .any(|p| p.name.contains("volumetric_cloud"))
        );
        compile_r5_plan(&plan);
    }

    {
        let mut s = build_ci_smoke_r5_strategy();
        s.set_r5_decal_cluster(None, None)
            .expect("disable decal cluster");
        let plan = s.build_frame_plan(&input).expect("plan without decal");
        assert!(!plan.passes.iter().any(|p| p.name.contains("decal")));
        compile_r5_plan(&plan);
    }

    {
        let mut s = build_ci_smoke_r5_strategy();
        s.set_r5_compute_vfx(None, None).expect("disable vfx");
        let plan = s.build_frame_plan(&input).expect("plan without vfx");
        assert!(!plan.passes.iter().any(|p| p.name.starts_with("vfx_")));
        compile_r5_plan(&plan);
    }
}

#[test]
fn r5_multi_viewport_primary_secondary_preview_routing_and_fow27() {
    let mut strategy = build_ci_smoke_r5_strategy();

    let primary_plan = strategy
        .build_frame_plan(&make_frame_input(ViewportRole::Primary, 1, true))
        .expect("primary plan");
    assert!(
        primary_plan
            .passes
            .iter()
            .any(|p| p.name.contains("hiz_cull"))
    );
    assert!(
        primary_plan
            .passes
            .iter()
            .any(|p| p.name.starts_with("ddgi_"))
    );
    assert!(
        primary_plan
            .passes
            .iter()
            .any(|p| p.name.contains("volumetric_fog"))
    );
    assert!(
        primary_plan
            .passes
            .iter()
            .any(|p| p.name.contains("volumetric_cloud"))
    );

    let secondary_plan = strategy
        .build_frame_plan(&make_frame_input(ViewportRole::Secondary, 1, true))
        .expect("secondary plan");
    assert!(
        !secondary_plan
            .passes
            .iter()
            .any(|p| p.name.contains("hiz_cull"))
    );
    assert!(
        !secondary_plan
            .passes
            .iter()
            .any(|p| p.name.starts_with("ddgi_"))
    );
    assert!(
        !secondary_plan
            .passes
            .iter()
            .any(|p| p.name.contains("volumetric_fog"))
    );
    assert!(
        !secondary_plan
            .passes
            .iter()
            .any(|p| p.name.contains("volumetric_cloud"))
    );

    let shared_ddgi_canvas = secondary_plan
        .canvases
        .iter()
        .enumerate()
        .find(|(_, c)| c.name == "ddgi_irradiance")
        .map(|(i, _)| CanvasId::new(i as u32))
        .expect("secondary viewport must expose shared readonly ddgi_irradiance canvas");

    let mut external_initial_states = BTreeMap::new();
    external_initial_states.insert(shared_ddgi_canvas, ResourceState::FragmentShaderRead);
    let secondary_graph = CompiledRenderGraph::from_strategy_plan_with_inspection(
        &secondary_plan,
        128,
        72,
        &BTreeMap::new(),
        &external_initial_states,
        None,
    )
    .expect("secondary graph with FOW-27 external initial state must compile");
    let ddgi_res = secondary_graph
        .canvas_resource_id(shared_ddgi_canvas)
        .expect("ddgi res");
    for pass_id in secondary_graph.execution_order() {
        assert!(
            !secondary_graph
                .barriers_for_pass(*pass_id)
                .iter()
                .any(|b| b.resource == ddgi_res),
            "secondary shared readonly ddgi_irradiance must not emit redundant Undefined barrier"
        );
    }

    let preview_plan = strategy
        .build_frame_plan(&make_frame_input(ViewportRole::Preview, 1, true))
        .expect("preview plan");
    assert!(
        !preview_plan
            .canvases
            .iter()
            .any(|c| c.lifetime == CanvasLifetime::History)
    );
    assert!(
        !preview_plan
            .canvases
            .iter()
            .any(|c| c.name.contains("ddgi"))
    );
    assert!(
        !preview_plan
            .canvases
            .iter()
            .any(|c| c.name.contains("volumetric_fog"))
    );
    assert!(
        !preview_plan
            .canvases
            .iter()
            .any(|c| c.name.contains("volumetric_cloud"))
    );
    assert!(
        !preview_plan
            .passes
            .iter()
            .any(|p| p.name.contains("hiz_cull"))
    );
    CompiledRenderGraph::compile_strategy_plan(&preview_plan, 128, 72)
        .expect("preview graph compiles");
}

#[test]
fn r5_fog_mode_three_tier_routing_no_double_fog() {
    let input = make_frame_input(ViewportRole::Primary, 1, true);

    let set_mode = |mode: FogMode| -> StrategyFramePlan {
        let mut s = build_ci_smoke_r5_strategy();
        let mut fog_cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
        fog_cfg.fog_mode = mode;
        let fog_rt = R5VolumetricFogRuntime {
            inject_push_constants: bytemuck::Zeroable::zeroed(),
            integrate_push_constants: bytemuck::Zeroable::zeroed(),
            composite_push_constants: bytemuck::Zeroable::zeroed(),
            history_reset: HistoryResetReason::NONE,
            frame_index: 1,
            dt: 1.0 / 60.0,
        };
        s.set_r5_volumetric_fog(Some(fog_cfg), Some(fog_rt))
            .expect("set fog mode");
        let plan = s.build_frame_plan(&input).expect("build plan for fog mode");
        let _ = compile_r5_plan(&plan);
        plan
    };

    let analytic_plan = set_mode(FogMode::AnalyticOnly);
    assert!(
        analytic_plan
            .passes
            .iter()
            .any(|p| p.name.contains("height_fog"))
    );
    assert!(
        !analytic_plan
            .passes
            .iter()
            .any(|p| p.name.contains("volumetric_fog"))
    );
    assert!(
        !analytic_plan
            .canvases
            .iter()
            .any(|c| c.name.contains("volumetric_fog"))
    );

    let volumetric_only_plan = set_mode(FogMode::VolumetricOnly);
    assert!(
        volumetric_only_plan
            .passes
            .iter()
            .any(|p| p.name.contains("volumetric_fog_composite"))
    );
    assert!(
        !volumetric_only_plan
            .passes
            .iter()
            .any(|p| p.name.contains("height_fog")),
        "VolumetricOnly must disable analytic height_fog to prevent double-fog"
    );

    let hybrid_plan = set_mode(FogMode::VolumetricWithDistantHeightFog { fog_far: 64.0 });
    assert!(
        hybrid_plan
            .passes
            .iter()
            .any(|p| p.name.contains("volumetric_fog_composite"))
    );
    assert!(
        hybrid_plan
            .passes
            .iter()
            .any(|p| p.name.contains("height_fog"))
    );
}

#[test]
fn r5_stencil_bit_table_contract_and_isolation_guards() {
    assert_eq!(STENCIL_RECEIVE_DECALS, 0x01);
    assert_eq!(STENCIL_STYLIZED_OUTLINE_EXCLUDE, 0x02);
    assert_eq!(STENCIL_SHADING_MODEL_TAG, 0x0C);
    assert_eq!(STENCIL_SHADING_MODEL_PBR, 0x00);
    assert_eq!(STENCIL_SHADING_MODEL_TOON, 0x04);
    assert_eq!(STENCIL_RECEIVE_DECALS & STENCIL_STYLIZED_OUTLINE_EXCLUDE, 0);
    assert_eq!(STENCIL_RECEIVE_DECALS & STENCIL_SHADING_MODEL_TAG, 0);
    assert_eq!(
        STENCIL_STYLIZED_OUTLINE_EXCLUDE & STENCIL_SHADING_MODEL_TAG,
        0
    );
    assert_eq!(
        STENCIL_RECEIVE_DECALS | STENCIL_STYLIZED_OUTLINE_EXCLUDE | STENCIL_SHADING_MODEL_TAG,
        STENCIL_BIT_TABLE_ALL_USED
    );
    const {
        assert!(STENCIL_BIT_TABLE_ALL_USED < 0xFF);
    }

    let pbr_write = stencil_shading_model_write_state(STENCIL_SHADING_MODEL_PBR, true, false);
    assert!(pbr_write.enabled);
    assert_eq!(pbr_write.front.write_mask, STENCIL_BIT_TABLE_ALL_USED);
    assert_eq!(pbr_write.front.reference, STENCIL_RECEIVE_DECALS);

    let toon_write = stencil_shading_model_write_state(STENCIL_SHADING_MODEL_TOON, false, true);
    assert_eq!(toon_write.front.write_mask, STENCIL_BIT_TABLE_ALL_USED);
    assert_eq!(
        toon_write.front.reference,
        STENCIL_SHADING_MODEL_TOON | STENCIL_STYLIZED_OUTLINE_EXCLUDE
    );

    let outline_test = stencil_outline_exclude_test_state();
    assert_eq!(
        outline_test.front.compare_mask,
        STENCIL_STYLIZED_OUTLINE_EXCLUDE
    );
    assert_eq!(outline_test.front.write_mask, 0);
    assert_eq!(outline_test.front.reference, 0);

    let pbr_test = stencil_test_bits_equal(STENCIL_SHADING_MODEL_TAG, STENCIL_SHADING_MODEL_PBR);
    assert_eq!(pbr_test.front.compare_mask, STENCIL_SHADING_MODEL_TAG);
    assert_eq!(pbr_test.front.write_mask, 0);

    let bad_cfg = DepthNormalPrepassConfig::standard_with_stencil(RenderLayerMask::ALL)
        .with_stencil_write_groups(vec![PrepassStencilWriteGroup {
            layer_mask: RenderLayerMask::layer(0),
            write_mask: 0xFF,
            reference: 0x01,
        }]);
    assert!(bad_cfg.validate().is_err());

    let ok_cfg = DepthNormalPrepassConfig::standard_with_stencil(RenderLayerMask::ALL)
        .with_stencil_write_groups(vec![PrepassStencilWriteGroup {
            layer_mask: RenderLayerMask::layer(0),
            write_mask: STENCIL_BIT_TABLE_ALL_USED,
            reference: STENCIL_RECEIVE_DECALS,
        }]);
    assert_eq!(ok_cfg.depth_format, CanvasFormat::D32FloatS8Uint);
    assert!(ok_cfg.validate().is_ok());

    let _ = stencil_write_bits(STENCIL_RECEIVE_DECALS, STENCIL_RECEIVE_DECALS);
}

#[test]
fn r5_vvl_sync2_layer_extension_probe_and_mixed_style_lavapipe_smoke() {
    if !gpu_tests_enabled() {
        return;
    }

    // SAFETY: Loading the Vulkan entry library to inspect validation layer extensions is read-only.
    let entry = unsafe { ash::Entry::load() }
        .expect("UNBOUND_TEST_GPU is set, failed to load Vulkan entry");
    let validation_layer = c"VK_LAYER_KHRONOS_validation";
    // SAFETY: Enumerating instance layer properties on a valid Vulkan entry is read-only.
    let layers = unsafe { entry.enumerate_instance_layer_properties() }
        .expect("enumerate instance layer properties");
    let has_vvl = layers.iter().any(|l| {
        // SAFETY: Vulkan layer_name is a NUL-terminated ASCII C string.
        let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
        name == validation_layer
    });
    if has_vvl {
        // SAFETY: Enumerating layer-level instance extensions for VK_LAYER_KHRONOS_validation.
        let exts = unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
            .expect("enumerate validation layer extensions");
        let has_validation_features = exts.iter().any(|e| {
            // SAFETY: Vulkan extension_name is a NUL-terminated ASCII C string.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::validation_features::NAME
        });
        assert!(
            has_validation_features,
            "VK_EXT_validation_features must be enumerated at VK_LAYER_KHRONOS_validation layer level"
        );
    }

    let mut inspector = IntermediateCaptureInspector::new()
        .expect("UNBOUND_TEST_GPU is set, failed to create IntermediateCaptureInspector");

    let pbr_layer = RenderLayerMask::layer(0);
    let toon_layer = RenderLayerMask::layer(1);
    let toon_no_outline_layer = RenderLayerMask::layer(2);
    let all_layers = pbr_layer.union(toon_layer).union(toon_no_outline_layer);

    let quad = |z: f32, x0: f32, x1: f32, color: [f32; 3]| {
        let v = |pos: [f32; 3], uv: [f32; 2]| PbrVertex {
            position: pos,
            normal: [0.0, 0.0, 1.0],
            uv0: uv,
            tangent: [1.0, 0.0, 0.0, 1.0],
            color,
            pad: 0.0,
        };
        (
            vec![
                v([x0, -0.7, z], [0.0, 1.0]),
                v([x1, -0.7, z], [1.0, 1.0]),
                v([x1, 0.7, z], [1.0, 0.0]),
                v([x0, 0.7, z], [0.0, 0.0]),
            ],
            vec![0_u32, 1, 2, 0, 2, 3],
        )
    };

    let (pbr_v, pbr_i) = quad(-0.3, -1.2, -0.1, [0.3, 0.6, 0.9]);
    let (toon_v, toon_i) = quad(0.0, 0.0, 0.6, [0.95, 0.85, 0.75]);
    let (toon_excl_v, toon_excl_i) = quad(0.0, 0.65, 1.2, [0.85, 0.95, 0.75]);

    inspector
        .upload_mesh(MeshId::new(1), &pbr_v, &pbr_i)
        .expect("upload pbr quad");
    inspector
        .upload_mesh(MeshId::new(2), &toon_v, &toon_i)
        .expect("upload toon quad");
    inspector
        .upload_mesh(MeshId::new(3), &toon_excl_v, &toon_excl_i)
        .expect("upload toon excluded quad");

    let mut cfg = MixedStyleConfig::default();
    cfg.layers.pbr_mask = pbr_layer;
    cfg.layers.toon_mask = toon_layer.union(toon_no_outline_layer);
    cfg.layers.outline_mask = toon_layer.union(toon_no_outline_layer);
    cfg.layers.prepass_mask = all_layers;
    cfg.layers.shadow_caster_mask = all_layers;
    cfg.outline_exclude_mask = toon_no_outline_layer;
    cfg.decal_receiver_mask = Some(pbr_layer);
    cfg.default_toon_material = ToonMaterial::default()
        .with_base_color([0.9, 0.85, 0.8, 1.0])
        .with_outline([0.9, 0.1, 0.1, 1.0], 0.05, 0.5, 25.0);

    let mut strategy = MixedStyleStrategy::with_config(cfg).expect("valid mixed style config");
    let mut frame = StrategyFrameInput::new(128, 72);
    frame.camera = test_camera();
    inspector.set_instances(vec![
        RenderableInstanceEntry {
            instance_id: 1,
            mesh_id: MeshId::new(1),
            layer_mask: pbr_layer,
            material: MaterialHandle::new(0),
            visible: true,
            buffer_slot: 0,
        },
        RenderableInstanceEntry {
            instance_id: 2,
            mesh_id: MeshId::new(2),
            layer_mask: toon_layer,
            material: MaterialHandle::new(1),
            visible: true,
            buffer_slot: 1,
        },
        RenderableInstanceEntry {
            instance_id: 3,
            mesh_id: MeshId::new(3),
            layer_mask: toon_no_outline_layer,
            material: MaterialHandle::new(2),
            visible: true,
            buffer_slot: 2,
        },
    ]);

    let plan = strategy
        .build_frame_plan(&frame)
        .expect("mixed style plan with D32FloatS8Uint stencil");
    let depth_canvas = plan
        .canvases
        .iter()
        .find(|c| c.name == "prepass_depth")
        .expect("prepass_depth canvas");
    assert_eq!(depth_canvas.format, CanvasFormat::D32FloatS8Uint);
    assert!(
        plan.passes
            .iter()
            .any(|p| p.name == MIXED_HDR_PBR_PASS_NAME)
    );
    assert!(
        plan.passes
            .iter()
            .any(|p| p.name == MIXED_HDR_TOON_PASS_NAME)
    );
    assert!(
        plan.passes
            .iter()
            .any(|p| p.name == MIXED_HDR_OUTLINE_PASS_NAME)
    );

    let captures = PassCaptureRequestSet::new()
        .with_primary(MIXED_HDR_OUTLINE_PASS_NAME)
        .with_primary("post_tonemap");
    let report = inspector
        .capture_strategy(&mut strategy, &frame, &captures)
        .expect("mixed style Lavapipe execution with 8-bit stencil bit table");
    let final_cap = report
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
    let non_zero_pixels = final_cap
        .raw_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        .count();
    assert!(non_zero_pixels > 0, "rendered frame must not be black");
}
