use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use ash::vk;
use unbound_3d_core::{
    CameraState, DebugShadingMode, GpuLightBuffer, HeightFogConfig, RenderQualityTier,
    SurfaceShadingFlags,
};
use unbound_3d_pipelines::passes::ddgi::{
    DDGI_IRRADIANCE_BINDING_FLAG_HAS_PROBE_META,
    DDGI_IRRADIANCE_BINDING_FLAG_PROBE_RELOCATION_ENABLED, DDGI_PROBE_STATE_ACTIVE,
    DdgiCascadeConfig, DdgiIrradianceVolumeBinding, DdgiPassConfig, DdgiProbeMetadata,
    DdgiProbeRelocationConfig, GpuDdgiVolumeParams,
};
use unbound_3d_pipelines::passes::height_fog::HeightFogUniform;
use unbound_3d_pipelines::passes::hiz_occlusion_cull::{
    DrawIndexedIndirectCommand, GpuCullInstance, GpuMdiBatchCounters, GpuMeshDrawTemplate,
    HiZCullBucketMeta, HiZCullBufferSet, HiZCullInstanceInput, HiZOcclusionCullConfig,
    HiZOcclusionCullPart, INVALID_HIZ_CULL_HANDLE, MdiCompactionBufferSet, MdiCompactionParamsGpu,
    build_mdi_compaction_plan,
};
use unbound_3d_pipelines::passes::sky_atmosphere::SkyAtmosphereConfig;
use unbound_3d_pipelines::passes::volumetric_cloud::{
    VolumetricCloudAtmosphereInput, VolumetricCloudBindlessHandles, VolumetricCloudConfig,
    VolumetricCloudFrameInput, VolumetricCloudNoiseHandles, VolumetricCloudNoiseResources,
    VolumetricCloudPart, VolumetricCloudShadowBindlessHandles, VolumetricCloudShadowConfig,
};
use unbound_3d_pipelines::passes::volumetric_fog::{
    FogMode, VOLUMETRIC_FOG_FLAG_USE_DDGI, VOLUMETRIC_FOG_INVALID_HANDLE, VolumetricFogConfig,
    VolumetricFogDdgiCouplingUniform, VolumetricFogDispatchPC, VolumetricFogInjectPushConstants,
    VolumetricFogIntegratePushConstants, VolumetricFogTier,
};
use unbound_3d_pipelines::strategy::{
    R5AssemblyConfig, R5DdgiRuntime, R5HiZCullRuntime, R5VolumetricCloudRuntime,
    R5VolumetricFogRuntime, R6HiZMdiRuntime, R6VolumetricCloudShadowRuntime,
};
use unbound_3d_pipelines::{DefaultPbrConfig, DefaultPbrStrategy};
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::math::camera_view_and_proj;
use unbound_3d_render::render_graph::{
    CompiledRenderGraph, RenderGraphExecutor, ResolvedCanvas, ResourceState,
};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageDesc, cmd_transition_image, create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessSamplerDesc, BindlessSamplerHandle,
    BindlessStorageImage2dHandle, BindlessTexture3dHandle, BindlessTextureHandle, CanvasFormat,
    CanvasId, DeviceContext, HistoryResetReason, ImageBarrierDesc, MeshId, PassBufferAccess,
    PassCommand, PassResourceAccess, RenderStrategy, ShaderPipelineDesc, ShaderPipelineHandle,
    StrategyFrameInput, StrategyFramePlan, VulkanBindlessPool, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};

const IDENTITY_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn sample_frame_input(frame_index: u64, history_valid: bool) -> StrategyFrameInput {
    let camera = CameraState {
        position: [0.0, 1.6, 5.0],
        target: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 120.0,
        ..CameraState::default()
    };
    let mut input = StrategyFrameInput::new(320, 180);
    input.output_format = CanvasFormat::Rgba8Unorm;
    input.camera = camera;
    input.viewport_role = ViewportRole::Primary;
    input.frame_index = frame_index;
    input.history_valid = history_valid;
    input
}

fn build_r6_full_strategy_for_plan() -> (
    DefaultPbrStrategy,
    BindlessBufferHandle,
    BindlessBufferHandle,
    BindlessBufferHandle,
) {
    let cfg = DefaultPbrConfig {
        quality_tier: RenderQualityTier::Studio,
        shadows_enabled: true,
        debug_mode: DebugShadingMode::SolidLit,
        ..DefaultPbrConfig::default()
    };
    let mut strategy = DefaultPbrStrategy::with_config(cfg);
    strategy
        .set_sky_atmosphere(Some(SkyAtmosphereConfig::noon()))
        .expect("valid sky config");

    let draw_indirect_buf = BindlessBufferHandle::new(115);
    let batch_counters_buf = BindlessBufferHandle::new(116);
    let mdi_buffers = MdiCompactionBufferSet {
        params_buf: BindlessBufferHandle::new(110),
        instances_buf: BindlessBufferHandle::new(111),
        templates_buf: BindlessBufferHandle::new(112),
        buckets_buf: BindlessBufferHandle::new(113),
        indirect_cmds_buf: draw_indirect_buf,
        batch_counters_buf,
        visible_meta_buf: Some(BindlessBufferHandle::new(117)),
        visibility_bitset_buf: None,
        frustum_bitset_buf: None,
    };
    let mdi_plan = build_mdi_compaction_plan(&[
        HiZCullInstanceInput {
            mesh_id: MeshId::new(1),
            pipeline: ShaderPipelineHandle::new(1),
            instance: GpuCullInstance {
                aabb_min: [-0.5, 0.0, -0.5],
                mesh_template_id: 0,
                aabb_max: [0.5, 1.0, 0.5],
                instance_data_idx: 0,
                lod_distances: [0.0; 4],
                cull_flags: 0,
                layer_mask_low32: 0xffff_ffff,
                material_slot: 0,
                bucket_idx: 0,
            },
        },
        HiZCullInstanceInput {
            mesh_id: MeshId::new(1),
            pipeline: ShaderPipelineHandle::new(1),
            instance: GpuCullInstance {
                aabb_min: [1.0, 0.0, -0.5],
                mesh_template_id: 0,
                aabb_max: [2.0, 1.0, 0.5],
                instance_data_idx: 1,
                lod_distances: [0.0; 4],
                cull_flags: 0,
                layer_mask_low32: 0xffff_ffff,
                material_slot: 0,
                bucket_idx: 0,
            },
        },
    ]);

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
                    max_draws: 16,
                    count_offset: 0,
                }],
                instance_count: 2,
                roughness: 0.5,
                surface_flags: SurfaceShadingFlags::from_bits_truncate(0),
            }),
        )
        .expect("valid hiz cull");
    strategy
        .set_r6_hiz_mdi(
            true,
            Some(R6HiZMdiRuntime::new(
                mdi_buffers,
                mdi_plan.batches,
                draw_indirect_buf,
                batch_counters_buf,
            )),
        )
        .expect("valid r6 hiz mdi");

    let mut ddgi_cascade = DdgiCascadeConfig::standard_preset();
    ddgi_cascade.probe_counts = [4, 4, 4];
    ddgi_cascade.rays_per_probe = 16;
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
                irradiance_atlas_extent: (32, 32),
                visibility_atlas_extent: (64, 64),
                shared_secondary_ddgi: true,
            }),
        )
        .expect("valid ddgi");
    strategy
        .set_r6_ddgi_relocation(Some(DdgiProbeRelocationConfig::default()))
        .expect("valid ddgi relocation");

    let mut fog_cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
    fog_cfg.fog_mode = FogMode::VolumetricOnly;
    fog_cfg.gi_indirect_weight = 1.0;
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
        .expect("valid volumetric fog");
    let ddgi_coupling_buf = BindlessBufferHandle::new(145);
    strategy
        .set_r6_volumetric_fog_ddgi_coupling_buf(Some(ddgi_coupling_buf))
        .expect("valid ddgi coupling buf");

    let cloud_cfg = VolumetricCloudConfig::lavapipe_ci();
    let cloud_noise = VolumetricCloudNoiseHandles {
        shape_noise_3d: BindlessTexture3dHandle::new(51),
        detail_noise_3d: BindlessTexture3dHandle::new(52),
        weather_map_2d: BindlessTextureHandle::new(53),
        repeat_sampler: BindlessSamplerHandle::new(54),
        clamp_sampler: BindlessSamplerHandle::new(57),
    };
    let cloud_rt = R5VolumetricCloudRuntime {
        frame: VolumetricCloudFrameInput {
            inv_view_proj: IDENTITY_MAT4,
            prev_view_proj: IDENTITY_MAT4,
            camera_position: [0.0, 1.6, 5.0],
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
            noise: cloud_noise,
            prev_history_tex: BindlessTextureHandle::new(56),
            out_history_rw: BindlessStorageImage2dHandle::new(58),
            depth_tex: BindlessTextureHandle::new(55),
        },
    };
    strategy
        .set_r5_volumetric_cloud(Some(cloud_cfg), Some(cloud_rt))
        .expect("valid volumetric cloud");
    strategy.set_r6_sky_cloud_coupling_enabled(true);
    let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
    let shadow_rt = R6VolumetricCloudShadowRuntime::new(
        VolumetricCloudShadowBindlessHandles {
            uniform_buffer: BindlessBufferHandle::new(150),
            noise: cloud_noise,
            out_shadow_rw: BindlessStorageImage2dHandle::new(151),
        },
        [0.0, 0.0, 0.0],
    );
    strategy
        .set_r6_volumetric_cloud_shadow(Some(shadow_cfg), Some(shadow_rt))
        .expect("valid cloud shadow");

    (
        strategy,
        draw_indirect_buf,
        batch_counters_buf,
        ddgi_coupling_buf,
    )
}

#[test]
fn r6_default_config_backward_compat_zero_regression() {
    let legacy_r5_json = "{}";
    let parsed_r5: R5AssemblyConfig =
        serde_json::from_str(legacy_r5_json).expect("legacy R5 JSON must deserialize");
    assert!(!parsed_r5.hiz_mdi_enabled);
    assert!(!parsed_r5.sky_cloud_coupling_enabled);
    assert!(parsed_r5.volumetric_cloud_shadow.is_none());

    let input = sample_frame_input(0, false);
    let mut default_strategy = DefaultPbrStrategy::with_config(DefaultPbrConfig::default());
    let mut explicit_off_strategy = DefaultPbrStrategy::with_config(DefaultPbrConfig::default());
    explicit_off_strategy
        .set_r6_hiz_mdi(false, None)
        .expect("disable mdi");
    explicit_off_strategy.set_r6_sky_cloud_coupling_enabled(false);
    explicit_off_strategy
        .set_r6_volumetric_cloud_shadow(None, None)
        .expect("disable cloud shadow");
    explicit_off_strategy
        .set_r6_ddgi_relocation(None)
        .expect("disable ddgi relocation");
    explicit_off_strategy
        .set_r6_volumetric_fog_ddgi_coupling_buf(None)
        .expect("disable ddgi fog coupling");

    let plan_default = default_strategy
        .build_frame_plan(&input)
        .expect("default plan");
    let plan_off = explicit_off_strategy
        .build_frame_plan(&input)
        .expect("explicit off plan");

    assert_eq!(plan_default.canvases.len(), plan_off.canvases.len());
    for (a, b) in plan_default.canvases.iter().zip(plan_off.canvases.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.format, b.format);
        assert_eq!(a.lifetime, b.lifetime);
        assert_eq!(a.usage, b.usage);
    }
    assert_eq!(plan_default.passes.len(), plan_off.passes.len());
    for (a, b) in plan_default.passes.iter().zip(plan_off.passes.iter()) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.kind, b.kind);
        assert_eq!(a.accesses, b.accesses);
        assert_eq!(a.buffer_accesses, b.buffer_accesses);
    }
    assert_eq!(plan_default.pipelines.len(), plan_off.pipelines.len());

    let coupling = default_strategy
        .sky_coupling_params()
        .expect("default sky coupling params");
    let expected = SkyAtmosphereConfig::noon().to_coupling_params();
    assert_eq!(coupling, expected);
}

fn ddgi_prev_initial_states(plan: &StrategyFramePlan) -> BTreeMap<CanvasId, ResourceState> {
    let mut states = BTreeMap::new();
    for (idx, canvas) in plan.canvases.iter().enumerate() {
        if canvas.name == "ddgi_irradiance_prev" || canvas.name == "ddgi_visibility_prev" {
            states.insert(CanvasId::new(idx as u32), ResourceState::ComputeShaderRead);
        }
    }
    states
}

#[test]
fn r6_full_pipeline_plan_topology_aliasing_and_buffer_dag() {
    let (mut strategy, draw_indirect_buf, batch_counters_buf, ddgi_coupling_buf) =
        build_r6_full_strategy_for_plan();
    let input = sample_frame_input(1, true);
    let plan = strategy
        .build_frame_plan(&input)
        .expect("build R6 full plan");

    let external_initial_states = ddgi_prev_initial_states(&plan);
    let compiled = CompiledRenderGraph::from_strategy_plan_with_inspection(
        &plan,
        320,
        180,
        &BTreeMap::new(),
        &external_initial_states,
        None,
    )
    .expect("compile R6 full plan");

    let pass_order: Vec<&str> = compiled
        .execution_order()
        .iter()
        .map(|&pid| compiled.pass_name(pid).unwrap_or(""))
        .collect();
    let idx_of = |name: &str| -> usize {
        pass_order
            .iter()
            .position(|&p| p == name)
            .unwrap_or_else(|| panic!("expected pass '{name}' in compiled order: {pass_order:?}"))
    };

    let idx_mdi_cull = idx_of("hiz_cull_mdi_compact");
    let idx_prepass_mdi = idx_of("prepass_mdi");
    let idx_cloud_shadow = idx_of("volumetric_cloud_shadow");
    let idx_main_pbr = idx_of("main_hdr_pbr");
    let idx_fog_inject = idx_of("volumetric_fog_inject");
    let idx_ddgi_update = pass_order
        .iter()
        .position(|p| p.contains("ddgi"))
        .expect("ddgi pass in compiled order");

    assert!(
        idx_mdi_cull < idx_prepass_mdi,
        "MDI compaction must precede prepass_mdi: {pass_order:?}"
    );
    assert!(
        idx_cloud_shadow < idx_main_pbr,
        "volumetric_cloud_shadow must precede main_hdr_pbr: {pass_order:?}"
    );
    assert!(
        idx_main_pbr < idx_fog_inject,
        "main_hdr_pbr must precede volumetric_fog_inject: {pass_order:?}"
    );
    assert!(
        idx_ddgi_update < idx_fog_inject,
        "DDGI update must precede volumetric_fog_inject: {pass_order:?}"
    );

    let prepass_mdi_pid = compiled.execution_order()[idx_prepass_mdi];
    let prepass_buf_barriers = compiled.buffer_barriers_for_pass(prepass_mdi_pid);
    let has_indirect_barrier = prepass_buf_barriers.iter().any(|b| {
        b.src_stage
            .contains(vk::PipelineStageFlags2::COMPUTE_SHADER)
            && b.dst_stage.contains(vk::PipelineStageFlags2::DRAW_INDIRECT)
    });
    assert!(
        has_indirect_barrier,
        "prepass_mdi must receive COMPUTE_SHADER -> DRAW_INDIRECT buffer barrier, got: {prepass_buf_barriers:?}"
    );
    let prepass_desc = plan
        .passes
        .iter()
        .find(|p| p.name == "prepass_mdi")
        .expect("prepass_mdi pass desc");
    assert!(
        prepass_desc
            .buffer_accesses
            .iter()
            .any(|b| b.buffer == draw_indirect_buf
                && b.access == PassBufferAccess::IndirectCommandRead),
        "prepass_mdi must declare IndirectArgsRead on mdi_draw_indirect_buf"
    );
    assert!(
        prepass_desc
            .buffer_accesses
            .iter()
            .any(|b| b.buffer == batch_counters_buf
                && b.access == PassBufferAccess::IndirectCommandRead),
        "prepass_mdi must declare IndirectArgsRead on mdi_batch_counters_buf"
    );

    let shadow_canvas_idx = plan
        .canvases
        .iter()
        .position(|c| c.name == "volumetric_cloud_shadow_map")
        .expect("volumetric_cloud_shadow canvas") as u32;
    let main_desc = plan
        .passes
        .iter()
        .find(|p| p.name == "main_hdr_pbr")
        .expect("main_hdr_pbr pass desc");
    assert!(
        main_desc.accesses.iter().any(|a| {
            a.canvas.raw() == shadow_canvas_idx && a.access == PassResourceAccess::SampledRead
        }),
        "main_hdr_pbr must declare SampledRead on volumetric_cloud_shadow canvas"
    );

    let ddgi_irr_idx = plan
        .canvases
        .iter()
        .position(|c| c.name == "ddgi_irradiance")
        .expect("ddgi_irradiance canvas") as u32;
    let fog_inject_desc = plan
        .passes
        .iter()
        .find(|p| p.name == "volumetric_fog_inject")
        .expect("volumetric_fog_inject pass desc");
    assert!(
        fog_inject_desc.accesses.iter().any(|a| {
            a.canvas.raw() == shadow_canvas_idx && a.access == PassResourceAccess::SampledRead
        }),
        "volumetric_fog_inject must declare SampledRead on volumetric_cloud_shadow canvas"
    );
    assert!(
        fog_inject_desc.accesses.iter().any(|a| {
            a.canvas.raw() == ddgi_irr_idx && a.access == PassResourceAccess::SampledRead
        }),
        "volumetric_fog_inject must declare SampledRead on ddgi_irradiance canvas"
    );
    assert!(
        fog_inject_desc
            .buffer_accesses
            .iter()
            .any(|b| { b.buffer == ddgi_coupling_buf && b.access == PassBufferAccess::ShaderRead }),
        "volumetric_fog_inject must declare ShaderRead on ddgi_coupling_buf"
    );
    let Some(PassCommand::DispatchCompute(inject_dispatch)) = fog_inject_desc.commands.first()
    else {
        panic!("volumetric_fog_inject must emit a DispatchCompute command");
    };
    let inject_pc: VolumetricFogInjectPushConstants =
        *bytemuck::from_bytes(&inject_dispatch.push_constants);
    assert_eq!(
        inject_pc.ddgi_coupling_buf_handle(),
        ddgi_coupling_buf.raw()
    );

    let fog_integrate_desc = plan
        .passes
        .iter()
        .find(|p| p.name == "volumetric_fog_integrate")
        .expect("volumetric_fog_integrate pass desc");
    let Some(PassCommand::DispatchCompute(integrate_dispatch)) =
        fog_integrate_desc.commands.first()
    else {
        panic!("volumetric_fog_integrate must emit a DispatchCompute command");
    };
    let integrate_pc: VolumetricFogIntegratePushConstants =
        *bytemuck::from_bytes(&integrate_dispatch.push_constants);
    assert_ne!(integrate_pc.flags & VOLUMETRIC_FOG_FLAG_USE_DDGI, 0);

    let aliasing_stats = compiled.memory_aliasing_plan().stats;
    assert!(
        aliasing_stats.aliased_peak_bytes < aliasing_stats.unaliased_total_bytes,
        "expected transient memory aliasing savings: aliased={} unaliased={}",
        aliasing_stats.aliased_peak_bytes,
        aliasing_stats.unaliased_total_bytes
    );
}

#[derive(Default)]
struct VvlLog {
    errors: Vec<String>,
}

unsafe extern "system" fn vvl_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    if callback_data.is_null() || user_data.is_null() {
        return vk::FALSE;
    }
    // SAFETY: Vulkan loader guarantees callback_data and user_data match registered messenger.
    let msg = unsafe {
        let data = &*callback_data;
        if data.p_message.is_null() {
            String::new()
        } else {
            CStr::from_ptr(data.p_message)
                .to_string_lossy()
                .into_owned()
        }
    };
    // SAFETY: user_data points to Arc-backed Mutex<VvlLog> alive for the lifetime of the messenger.
    let log = unsafe { &*(user_data as *const Mutex<VvlLog>) };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        && let Ok(mut guard) = log.lock()
    {
        guard.errors.push(msg);
    }
    vk::FALSE
}

fn gpu_test_env_requested() -> Option<String> {
    std::env::var("UNBOUND_TEST_GPU")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

fn require_vvl_env() -> bool {
    std::env::var("UNBOUND_REQUIRE_VVL")
        .ok()
        .is_some_and(|v| v.trim() == "1" || v.trim().eq_ignore_ascii_case("true"))
}

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let frac = bits & 0x007f_ffff;
    if exp > 15 {
        sign | 0x7c00
    } else if exp < -14 {
        sign
    } else {
        sign | (((exp + 15) as u16) << 10) | ((frac >> 13) as u16)
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14_i32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn decode_rgba16f(raw: &[u8]) -> Vec<[f32; 4]> {
    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            [
                f16_to_f32(u16::from_le_bytes([c[0], c[1]])),
                f16_to_f32(u16::from_le_bytes([c[2], c[3]])),
                f16_to_f32(u16::from_le_bytes([c[4], c[5]])),
                f16_to_f32(u16::from_le_bytes([c[6], c[7]])),
            ]
        })
        .collect()
}

struct R6VvlHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    destroyed: bool,
}

impl R6VvlHarness {
    fn try_new() -> Option<(Self, VulkanBindlessPool)> {
        let env_gpu = gpu_test_env_requested();
        let require_vvl = require_vvl_env();
        let force_cpu = env_gpu
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("cpu") || v.eq_ignore_ascii_case("lavapipe"));

        // SAFETY: Loading Vulkan loader shared library.
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(err) => {
                if env_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set, failed to load Vulkan loader: {err}");
                }
                return None;
            }
        };

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        // SAFETY: Entry is validly loaded.
        let available_layers =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = available_layers.iter().any(|l| {
            // SAFETY: Layer name is null-terminated C string.
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation_layer
        });
        // SAFETY: Entry is validly loaded.
        let available_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let vvl_exts = if has_vvl {
            // SAFETY: Enumerating layer-level instance extensions for VK_LAYER_KHRONOS_validation.
            unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                .expect("enumerate validation layer extensions")
        } else {
            Vec::new()
        };
        let has_debug_utils = available_exts.iter().chain(vvl_exts.iter()).any(|e| {
            // SAFETY: Extension name is null-terminated C string.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = available_exts.iter().chain(vvl_exts.iter()).any(|e| {
            // SAFETY: Extension name is null-terminated C string.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::validation_features::NAME
        });

        if require_vvl {
            assert!(
                has_vvl,
                "UNBOUND_REQUIRE_VVL=1 requires VK_LAYER_KHRONOS_validation"
            );
            assert!(
                has_val_features,
                "UNBOUND_REQUIRE_VVL=1 requires VK_EXT_validation_features"
            );
            assert!(
                has_debug_utils,
                "UNBOUND_REQUIRE_VVL=1 requires VK_EXT_debug_utils"
            );
        } else if has_vvl {
            assert!(
                has_val_features,
                "VK_EXT_validation_features must be available when VK_LAYER_KHRONOS_validation is present"
            );
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-r6-integration-lavapipe")
            .api_version(vk::API_VERSION_1_3);

        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        if has_vvl {
            layers.push(validation_layer.as_ptr());
        }
        if has_debug_utils {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        if has_vvl && has_val_features {
            extensions.push(ash::ext::validation_features::NAME.as_ptr());
        }

        let enabled_val_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut val_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_val_features);

        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if has_vvl && has_val_features {
            create_info = create_info.push_next(&mut val_features);
        }

        // SAFETY: Instance create info and pointers are valid for the call.
        let instance = match unsafe { entry.create_instance(&create_info, None) } {
            Ok(inst) => inst,
            Err(err) => {
                if env_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set, failed to create Vulkan instance: {err}");
                }
                return None;
            }
        };

        let vvl_log = Arc::new(Mutex::new(VvlLog::default()));
        let (debug_utils, debug_messenger) = if has_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let msg_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vvl_debug_callback))
                .user_data(Arc::as_ptr(&vvl_log) as *mut c_void);
            // SAFETY: Debug utils instance and callback user_data are valid.
            let messenger = unsafe { loader.create_debug_utils_messenger(&msg_info, None) }
                .expect("create debug utils messenger");
            (Some(loader), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        // SAFETY: Instance is valid.
        let physical_devices = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
        let selected = physical_devices
            .into_iter()
            .filter_map(|pd| {
                // SAFETY: Physical device handle is valid.
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if props.api_version < vk::API_VERSION_1_3 {
                    return None;
                }
                // SAFETY: Physical device handle is valid.
                let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
                let family = queues.iter().position(|q| {
                    q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })?;
                let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
                if force_cpu && !is_cpu {
                    return None;
                }
                let score = if is_cpu { 100 } else { 10 };
                Some((score, pd, family as u32))
            })
            .max_by_key(|(score, _, _)| *score);

        let Some((_, physical_device, queue_family)) = selected else {
            if env_gpu.is_some() {
                panic!("UNBOUND_TEST_GPU is set, no Vulkan 1.3 graphics+compute device found");
            }
            if let Some(ref du) = debug_utils {
                // SAFETY: Destroying messenger before instance.
                unsafe { du.destroy_debug_utils_messenger(debug_messenger, None) };
            }
            // SAFETY: Destroying instance on early skip.
            unsafe { instance.destroy_instance(None) };
            return None;
        };

        let mut features12_supported = vk::PhysicalDeviceVulkan12Features::default();
        let mut features2_query =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut features12_supported);
        // SAFETY: Querying physical device Vulkan 1.2 feature support.
        unsafe { instance.get_physical_device_features2(physical_device, &mut features2_query) };
        validate_bindless_vulkan12_features(&features12_supported)
            .expect("selected Vulkan device must support required bindless Vulkan 1.2 features");

        let mut features12 = required_bindless_vulkan12_features();
        features12.draw_indirect_count = features12_supported.draw_indirect_count;
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true);
        let queue_priorities = [1.0_f32];
        let queue_create = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&queue_priorities);
        let device_create = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_create))
            .push_next(&mut features12)
            .push_next(&mut features13);

        // SAFETY: Logical device creation info and features are valid.
        let device = unsafe { instance.create_device(physical_device, &device_create, None) }
            .expect("create logical device");
        // SAFETY: Queue family index and queue index 0 are valid.
        let graphics_queue = unsafe { device.get_device_queue(queue_family, 0) };
        // SAFETY: Valid Vulkan instance, physical device, logical device, and queue handles.
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device,
                graphics_queue,
                queue_family,
            )
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: Device and pool_info are valid.
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
            .expect("create command pool");

        let bindless_pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
            .expect("create bindless pool");

        Some((
            Self {
                _entry: entry,
                instance,
                debug_utils,
                debug_messenger,
                vvl_log,
                ctx,
                command_pool,
                destroyed: false,
            },
            bindless_pool,
        ))
    }

    fn take_vvl_errors(&self) -> Vec<String> {
        let mut guard = self.vvl_log.lock().expect("lock vvl log");
        core::mem::take(&mut guard.errors)
    }

    fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        // SAFETY: Waiting for device idle and destroying owned Vulkan handles in reverse order.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some(ref du) = self.debug_utils {
                du.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

impl Drop for R6VvlHarness {
    fn drop(&mut self) {
        self.destroy();
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    spirv_words: &[u32],
    push_constant_size: u32,
) -> (vk::ShaderModule, vk::PipelineLayout, vk::Pipeline) {
    let shader = create_shader_module(device, bytemuck::cast_slice(spirv_words))
        .expect("create compute shader module");
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_range));
    // SAFETY: Device and layout info are valid.
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .expect("create compute pipeline layout");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: Device and compute pipeline create info are valid.
    let pipeline = unsafe {
        device
            .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
            .expect("create compute pipeline")
    }[0];
    (shader, layout, pipeline)
}

fn find_compute_spirv(plan: &StrategyFramePlan, source_label: &str) -> Vec<u32> {
    plan.pipelines
        .iter()
        .find_map(|p| match p {
            ShaderPipelineDesc::Compute(c) if c.compute_shader.source_label == source_label => {
                Some(c.compute_shader.spirv_words.clone())
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing compute pipeline SPIR-V for {source_label}"))
}

#[test]
fn r6_wave2_end_to_end_lavapipe_zero_vvl_sync2() {
    let Some((mut harness, mut pool)) = R6VvlHarness::try_new() else {
        return;
    };
    let ctx = harness.ctx.clone();
    let cmd_pool = harness.command_pool;

    let mut executor = RenderGraphExecutor::new(ctx.clone());

    let mut out_image = GpuImage::new(
        &ctx,
        ImageDesc {
            width: 64,
            height: 64,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create output image");

    let camera = CameraState {
        position: [0.0, 1.6, 5.0],
        target: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 120.0,
        ..CameraState::default()
    };
    let (_, view_proj) = camera_view_and_proj(&camera, 1.0);

    let mdi_plan = build_mdi_compaction_plan(&[
        HiZCullInstanceInput {
            mesh_id: MeshId::new(1),
            pipeline: ShaderPipelineHandle::new(1),
            instance: GpuCullInstance {
                aabb_min: [-0.6, 0.4, -0.6],
                mesh_template_id: 0,
                aabb_max: [0.6, 1.6, 0.6],
                instance_data_idx: 0,
                lod_distances: [0.0; 4],
                cull_flags: 0,
                layer_mask_low32: 0xffff_ffff,
                material_slot: 0,
                bucket_idx: 0,
            },
        },
        HiZCullInstanceInput {
            mesh_id: MeshId::new(1),
            pipeline: ShaderPipelineHandle::new(1),
            instance: GpuCullInstance {
                aabb_min: [0.8, 0.4, -0.6],
                mesh_template_id: 0,
                aabb_max: [1.6, 1.4, 0.6],
                instance_data_idx: 1,
                lod_distances: [0.0; 4],
                cull_flags: 0,
                layer_mask_low32: 0xffff_ffff,
                material_slot: 0,
                bucket_idx: 0,
            },
        },
    ]);
    let templates = [GpuMeshDrawTemplate {
        index_count: 36,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    }];
    let storage_flags = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let host_props = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

    let mut mdi_instances_buf = GpuBuffer::new(
        &ctx,
        (mdi_plan.instances.len()
            * size_of::<unbound_3d_pipelines::passes::hiz_occlusion_cull::GpuCullInstance>())
            as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("mdi instances buf");
    mdi_instances_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&mdi_plan.instances))
        .expect("write mdi instances");
    let mut mdi_templates_buf = GpuBuffer::new(
        &ctx,
        size_of::<GpuMeshDrawTemplate>() as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("mdi templates buf");
    mdi_templates_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&templates))
        .expect("write mdi templates");
    let mut mdi_buckets_buf = GpuBuffer::new(
        &ctx,
        (mdi_plan.gpu_buckets.len()
            * size_of::<unbound_3d_pipelines::passes::hiz_occlusion_cull::GpuHiZCullBucket>())
            as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("mdi buckets buf");
    mdi_buckets_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&mdi_plan.gpu_buckets))
        .expect("write mdi buckets");
    let mut mdi_cmds_buf = GpuBuffer::new(
        &ctx,
        (mdi_plan.total_cmd_capacity.max(1) as usize * size_of::<DrawIndexedIndirectCommand>())
            as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("mdi cmds buf");
    let mut mdi_counters_buf = GpuBuffer::new(
        &ctx,
        (mdi_plan.batches.len().max(1) * size_of::<GpuMdiBatchCounters>()) as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("mdi counters buf");
    let mut mdi_params_buf = GpuBuffer::new(
        &ctx,
        size_of::<MdiCompactionParamsGpu>() as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("mdi params buf");

    let h_mdi_instances = pool
        .register_external_storage_buffer(mdi_instances_buf.buffer, mdi_instances_buf.size)
        .expect("reg mdi instances");
    let h_mdi_templates = pool
        .register_external_storage_buffer(mdi_templates_buf.buffer, mdi_templates_buf.size)
        .expect("reg mdi templates");
    let h_mdi_buckets = pool
        .register_external_storage_buffer(mdi_buckets_buf.buffer, mdi_buckets_buf.size)
        .expect("reg mdi buckets");
    let h_mdi_cmds = pool
        .register_external_storage_buffer(mdi_cmds_buf.buffer, mdi_cmds_buf.size)
        .expect("reg mdi cmds");
    let h_mdi_counters = pool
        .register_external_storage_buffer(mdi_counters_buf.buffer, mdi_counters_buf.size)
        .expect("reg mdi counters");
    let h_mdi_params = pool
        .register_external_storage_buffer(mdi_params_buf.buffer, mdi_params_buf.size)
        .expect("reg mdi params");

    let mdi_params = MdiCompactionParamsGpu {
        hiz_view_proj: view_proj,
        frustum_view_proj: view_proj,
        viewport_width: 64,
        viewport_height: 64,
        hiz_mip_count: 1,
        instance_count: mdi_plan.instances.len() as u32,
        instances_buf_handle: h_mdi_instances.raw(),
        templates_buf_handle: h_mdi_templates.raw(),
        buckets_buf_handle: h_mdi_buckets.raw(),
        indirect_cmds_buf_handle: h_mdi_cmds.raw(),
        batch_counters_buf_handle: h_mdi_counters.raw(),
        visible_meta_buf_handle: INVALID_HIZ_CULL_HANDLE,
        visibility_bitset_buf_handle: INVALID_HIZ_CULL_HANDLE,
        frustum_bitset_buf_handle: INVALID_HIZ_CULL_HANDLE,
        hiz_tex_handle: INVALID_HIZ_CULL_HANDLE,
        hiz_sampler_handle: INVALID_HIZ_CULL_HANDLE,
        history_valid: 0,
        layer_mask_filter: 0xffff_ffff,
        batch_count: mdi_plan.batches.len() as u32,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    mdi_params_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&mdi_params))
        .expect("write mdi params");

    let mut cloud_noise =
        VolumetricCloudNoiseResources::generate_on_gpu(&ctx, cmd_pool, &mut pool, 42)
            .expect("generate cloud noise");
    let cloud_cfg = VolumetricCloudConfig::lavapipe_ci();
    let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
    let shadow_res = shadow_cfg.resolution;
    let sky_cfg = SkyAtmosphereConfig::noon();
    let coupling = sky_cfg.to_coupling_params();
    let cloud_part = VolumetricCloudPart::new(cloud_cfg.clone()).expect("cloud part");
    let shadow_ubo = cloud_part
        .build_shadow_uniform(&shadow_cfg, [0.0, 0.0, 0.0], coupling.sun_direction, 1.0)
        .expect("build shadow uniform");
    let mut cloud_shadow_ubo_buf = GpuBuffer::new(
        &ctx,
        size_of::<unbound_3d_pipelines::passes::volumetric_cloud::VolumetricCloudShadowUniform>()
            as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("cloud shadow ubo");
    cloud_shadow_ubo_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&shadow_ubo))
        .expect("write cloud shadow ubo");
    let h_cloud_shadow_ubo = pool
        .register_external_storage_buffer(cloud_shadow_ubo_buf.buffer, cloud_shadow_ubo_buf.size)
        .expect("reg cloud shadow ubo");

    let mut cloud_shadow_img = GpuImage::new(
        &ctx,
        ImageDesc {
            width: shadow_res,
            height: shadow_res,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("cloud shadow img");
    let h_cloud_shadow_rw = pool
        .register_external_storage_image_2d(cloud_shadow_img.view)
        .expect("reg cloud shadow rw");

    let mut ddgi_cascade = DdgiCascadeConfig::standard_preset();
    ddgi_cascade.probe_counts = [4, 4, 4];
    ddgi_cascade.origin_ws = [-4.0, -2.0, -4.0];
    ddgi_cascade.probe_spacing_ws = [4.0, 4.0, 4.0];
    let ddgi_reloc = DdgiProbeRelocationConfig::default();
    ddgi_reloc.validate().expect("valid ddgi relocation");
    let ddgi_vol_params = ddgi_cascade.build_volume_params(0, [0, 0, 0], 1, true, false);
    let mut ddgi_vol_buf = GpuBuffer::new(
        &ctx,
        size_of::<GpuDdgiVolumeParams>() as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("ddgi vol buf");
    ddgi_vol_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&ddgi_vol_params))
        .expect("write ddgi vol");
    let h_ddgi_vol = pool
        .register_external_storage_buffer(ddgi_vol_buf.buffer, ddgi_vol_buf.size)
        .expect("reg ddgi vol");

    let probe_count = 64_usize;
    let probe_metas = vec![
        DdgiProbeMetadata {
            offset_ws: [0.0; 3],
            state_flags: DDGI_PROBE_STATE_ACTIVE
        };
        probe_count
    ];
    let mut ddgi_meta_buf = GpuBuffer::new(
        &ctx,
        (probe_count * size_of::<DdgiProbeMetadata>()) as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("ddgi meta buf");
    ddgi_meta_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&probe_metas))
        .expect("write ddgi meta");
    let h_ddgi_meta = pool
        .register_external_storage_buffer(ddgi_meta_buf.buffer, ddgi_meta_buf.size)
        .expect("reg ddgi meta");

    let irr_dim = 32_u32;
    let mut ddgi_irr_img = GpuImage::new(
        &ctx,
        ImageDesc {
            width: irr_dim,
            height: irr_dim,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("ddgi irr img");
    let irr_pixel = [
        f32_to_f16(1.8),
        f32_to_f16(1.2),
        f32_to_f16(0.7),
        f32_to_f16(1.0),
    ];
    let irr_bytes: Vec<u8> = (0..(irr_dim * irr_dim))
        .flat_map(|_| {
            [
                irr_pixel[0].to_le_bytes(),
                irr_pixel[1].to_le_bytes(),
                irr_pixel[2].to_le_bytes(),
                irr_pixel[3].to_le_bytes(),
            ]
            .into_iter()
            .flatten()
        })
        .collect();
    let mut irr_stage = GpuBuffer::new(
        &ctx,
        irr_bytes.len() as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        host_props,
    )
    .expect("irr staging");
    irr_stage
        .write_bytes(&ctx.device, &irr_bytes)
        .expect("write irr staging");

    let mut ddgi_vis_img = GpuImage::new(
        &ctx,
        ImageDesc {
            width: irr_dim,
            height: irr_dim,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("ddgi vis img");

    submit_one_time(&ctx, cmd_pool, |cmd| {
        for img in [ddgi_irr_img.image, ddgi_vis_img.image] {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: irr_dim,
                    height: irr_dim,
                    depth: 1,
                });
            // SAFETY: Command buffer, staging buffer, and destination image are valid.
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    irr_stage.buffer,
                    img,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    std::slice::from_ref(&region),
                );
            }
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: cloud_shadow_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("init ddgi & shadow images");

    let h_linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("create linear sampler");
    let h_ddgi_irr = pool
        .register_external_texture_2d(ddgi_irr_img.view)
        .expect("reg ddgi irr");
    let h_ddgi_vis = pool
        .register_external_texture_2d(ddgi_vis_img.view)
        .expect("reg ddgi vis");

    let ddgi_binding = DdgiIrradianceVolumeBinding {
        volume_params_buf_handle: h_ddgi_vol.raw(),
        probe_meta_buf_handle: h_ddgi_meta.raw(),
        irradiance_tex_handle: h_ddgi_irr.raw(),
        visibility_tex_handle: h_ddgi_vis.raw(),
        linear_sampler_handle: h_linear_sampler.raw(),
        cascade_idx: 0,
        probe_counts: ddgi_cascade.probe_counts,
        probe_spacing_ws: ddgi_cascade.probe_spacing_ws,
        origin_ws: ddgi_cascade.origin_ws,
        scroll_offset: [0, 0, 0],
        normal_bias: ddgi_vol_params.normal_bias,
        view_bias: ddgi_vol_params.view_bias,
        relocation: ddgi_reloc,
        flags: DDGI_IRRADIANCE_BINDING_FLAG_HAS_PROBE_META
            | DDGI_IRRADIANCE_BINDING_FLAG_PROBE_RELOCATION_ENABLED,
    };
    let fog_ddgi_uniform_on =
        VolumetricFogDdgiCouplingUniform::from_ddgi_binding(&ddgi_binding, 1.0)
            .expect("fog ddgi uniform on");
    let fog_ddgi_uniform_off =
        VolumetricFogDdgiCouplingUniform::from_ddgi_binding(&ddgi_binding, 0.0)
            .expect("fog ddgi uniform off");
    let mut fog_ddgi_buf = GpuBuffer::new(
        &ctx,
        size_of::<VolumetricFogDdgiCouplingUniform>() as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("fog ddgi buf");
    fog_ddgi_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&fog_ddgi_uniform_on))
        .expect("write fog ddgi buf");
    let h_fog_ddgi_buf = pool
        .register_external_storage_buffer(fog_ddgi_buf.buffer, fog_ddgi_buf.size)
        .expect("reg fog ddgi buf");

    let mut fog_cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
    fog_cfg.fog_mode = FogMode::VolumetricOnly;
    fog_cfg.fog_near = 0.2;
    fog_cfg.fog_far = 6.0;
    fog_cfg.use_csm = false;
    fog_cfg.use_noise = false;
    fog_cfg.gi_indirect_weight = 1.0;
    let fog_dims = fog_cfg.tier.grid_dims();

    let mut fog_history_img = GpuImage::new_3d(
        &ctx,
        fog_dims[0],
        fog_dims[1],
        fog_dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
    )
    .expect("fog history 3d img");
    let h_fog_history_rw = pool
        .register_external_storage_image_3d(fog_history_img.view)
        .expect("reg fog history rw");

    submit_one_time(&ctx, cmd_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: fog_history_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::SHADER_STORAGE_READ,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("transition fog history 3d");

    let fog_ubo_on = fog_cfg.build_uniform(
        camera.near,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
    );
    let mut fog_ubo_buf = GpuBuffer::new(
        &ctx,
        size_of::<unbound_3d_pipelines::passes::volumetric_fog::VolumetricFogUniform>()
            as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("fog ubo buf");
    fog_ubo_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&fog_ubo_on))
        .expect("write fog ubo");
    let h_fog_ubo = pool
        .register_external_storage_buffer(fog_ubo_buf.buffer, fog_ubo_buf.size)
        .expect("reg fog ubo");

    let mut light_buf = GpuBuffer::new(
        &ctx,
        size_of::<GpuLightBuffer>() as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("light buf");
    light_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&GpuLightBuffer::default()))
        .expect("write light buf");
    let h_light_buf = pool
        .register_external_storage_buffer(light_buf.buffer, light_buf.size)
        .expect("reg light buf");

    let frame_input_0 = sample_frame_input(0, false);
    let cam_ubo = frame_input_0.build_camera_uniform();
    let mut cam_ubo_buf = GpuBuffer::new(
        &ctx,
        size_of::<unbound_3d_render::CameraUniform>() as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("cam ubo buf");
    cam_ubo_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&cam_ubo))
        .expect("write cam ubo");
    let h_cam_ubo = pool
        .register_external_storage_buffer(cam_ubo_buf.buffer, cam_ubo_buf.size)
        .expect("reg cam ubo");

    let hf_cfg = HeightFogConfig {
        enabled: true,
        fog_color: [1.0, 1.0, 1.0],
        density: 0.30,
        height_falloff: 0.0,
        base_height: 0.0,
        start_distance: 0.0,
        max_opacity: 1.0,
        ..HeightFogConfig::default()
    };
    let hf_ubo = HeightFogUniform::from_config(&hf_cfg, [0.0, 1.0, 0.0]);
    let mut hf_buf = GpuBuffer::new(
        &ctx,
        size_of::<HeightFogUniform>() as vk::DeviceSize,
        storage_flags,
        host_props,
    )
    .expect("hf buf");
    hf_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&hf_ubo))
        .expect("write hf buf");
    let h_hf_buf = pool
        .register_external_storage_buffer(hf_buf.buffer, hf_buf.size)
        .expect("reg hf buf");

    let inject_pc_base = VolumetricFogInjectPushConstants {
        dispatch: VolumetricFogDispatchPC::build(
            fog_cfg.tier,
            0,
            HistoryResetReason::FIRST_FRAME,
            1.0 / 60.0,
        ),
        buf_handles: [
            h_cam_ubo.raw(),
            h_fog_ubo.raw(),
            h_hf_buf.raw(),
            h_light_buf.raw(),
        ],
        aux_handles: [
            h_fog_history_rw.raw(),
            h_fog_history_rw.raw(),
            VOLUMETRIC_FOG_INVALID_HANDLE,
            h_linear_sampler.raw(),
        ],
        extra_handles: [
            VOLUMETRIC_FOG_INVALID_HANDLE,
            VOLUMETRIC_FOG_INVALID_HANDLE,
            VOLUMETRIC_FOG_INVALID_HANDLE,
            VOLUMETRIC_FOG_INVALID_HANDLE,
        ],
    };

    let mut strategy = DefaultPbrStrategy::with_config(DefaultPbrConfig::default());
    strategy.set_sky_atmosphere(Some(sky_cfg)).expect("set sky");
    strategy
        .set_r5_hiz_cull(
            Some(HiZOcclusionCullConfig::standard()),
            Some(R5HiZCullRuntime {
                buffers: HiZCullBufferSet {
                    params_pass1_buf: h_mdi_params,
                    params_pass2_buf: h_mdi_params,
                    instances_buf: h_mdi_instances,
                    templates_buf: h_mdi_templates,
                    buckets_buf: h_mdi_buckets,
                    indirect_cmds_pass1_buf: h_mdi_cmds,
                    draw_counts_pass1_buf: h_mdi_counters,
                    indirect_cmds_pass2_buf: h_mdi_cmds,
                    draw_counts_pass2_buf: h_mdi_counters,
                    visibility_bitset_buf: h_mdi_counters,
                    frustum_bitset_buf: h_mdi_counters,
                },
                instance_buffer: h_mdi_instances,
                buckets: vec![HiZCullBucketMeta {
                    mesh_id: MeshId::new(1),
                    pipeline: ShaderPipelineHandle::new(1),
                    cmd_offset: 0,
                    max_draws: 8,
                    count_offset: 0,
                }],
                instance_count: mdi_plan.instances.len() as u32,
                roughness: 0.5,
                surface_flags: SurfaceShadingFlags::from_bits_truncate(0),
            }),
        )
        .expect("set hiz cull");
    strategy
        .set_r6_hiz_mdi(
            true,
            Some(R6HiZMdiRuntime::new(
                MdiCompactionBufferSet {
                    params_buf: h_mdi_params,
                    instances_buf: h_mdi_instances,
                    templates_buf: h_mdi_templates,
                    buckets_buf: h_mdi_buckets,
                    indirect_cmds_buf: h_mdi_cmds,
                    batch_counters_buf: h_mdi_counters,
                    visible_meta_buf: None,
                    visibility_bitset_buf: None,
                    frustum_bitset_buf: None,
                },
                mdi_plan.batches.clone(),
                h_mdi_cmds,
                h_mdi_counters,
            )),
        )
        .expect("set r6 mdi");
    strategy
        .set_r5_ddgi(
            Some(DdgiPassConfig {
                enabled: true,
                cascades: vec![ddgi_cascade],
            }),
            Some(R5DdgiRuntime {
                cascade_idx: 0,
                probe_meta_buf: h_ddgi_meta,
                ray_payload_buf: h_ddgi_vol,
                active_list_buf: h_ddgi_vol,
                trace_args_buf: h_ddgi_vol,
                update_args_buf: h_ddgi_vol,
                irradiance_atlas_extent: (irr_dim, irr_dim),
                visibility_atlas_extent: (irr_dim, irr_dim),
                shared_secondary_ddgi: true,
            }),
        )
        .expect("set ddgi");
    strategy
        .set_r6_ddgi_relocation(Some(ddgi_reloc))
        .expect("set ddgi reloc");
    strategy
        .set_r5_volumetric_fog(
            Some(fog_cfg.clone()),
            Some(R5VolumetricFogRuntime {
                inject_push_constants: inject_pc_base,
                integrate_push_constants: VolumetricFogIntegratePushConstants {
                    fog_ubo_buf: h_fog_ubo.raw(),
                    src_rw3d_handle: h_fog_history_rw.raw(),
                    dst_rw3d_handle: h_fog_history_rw.raw(),
                    flags: fog_cfg.flags_bits(),
                    grid_w: fog_dims[0],
                    grid_h: fog_dims[1],
                    grid_d: fog_dims[2],
                    _pad0: 0,
                },
                composite_push_constants: bytemuck::Zeroable::zeroed(),
                history_reset: HistoryResetReason::FIRST_FRAME,
                frame_index: 0,
                dt: 1.0 / 60.0,
            }),
        )
        .expect("set fog");
    strategy
        .set_r6_volumetric_fog_ddgi_coupling_buf(Some(h_fog_ddgi_buf))
        .expect("set fog ddgi buf");
    strategy
        .set_r5_volumetric_cloud(
            Some(cloud_cfg),
            Some(R5VolumetricCloudRuntime {
                frame: VolumetricCloudFrameInput {
                    inv_view_proj: IDENTITY_MAT4,
                    prev_view_proj: IDENTITY_MAT4,
                    camera_position: camera.position,
                    near_plane: camera.near,
                    far_plane: camera.far,
                    elapsed_time_sec: 1.0,
                    frame_index: 0,
                    history_flags: 0,
                    history_reset: HistoryResetReason::FIRST_FRAME,
                    atmosphere: VolumetricCloudAtmosphereInput::default(),
                },
                bindless: VolumetricCloudBindlessHandles {
                    uniform_buffer: h_cloud_shadow_ubo,
                    noise: cloud_noise.handles,
                    prev_history_tex: h_ddgi_irr,
                    out_history_rw: h_cloud_shadow_rw,
                    depth_tex: h_ddgi_irr,
                },
            }),
        )
        .expect("set cloud");
    strategy.set_r6_sky_cloud_coupling_enabled(true);
    strategy
        .set_r6_volumetric_cloud_shadow(
            Some(shadow_cfg),
            Some(R6VolumetricCloudShadowRuntime::new(
                VolumetricCloudShadowBindlessHandles {
                    uniform_buffer: h_cloud_shadow_ubo,
                    noise: cloud_noise.handles,
                    out_shadow_rw: h_cloud_shadow_rw,
                },
                [0.0, 0.0, 0.0],
            )),
        )
        .expect("set cloud shadow");

    let plan_f0 = strategy
        .build_frame_plan(&sample_frame_input(0, false))
        .expect("plan f0");
    let fog_inject_spirv = find_compute_spirv(&plan_f0, "volumetric_fog_inject.comp");

    let (mdi_shader, mdi_layout, mdi_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        HiZOcclusionCullPart::mdi_compact_shader_spirv(),
        size_of::<unbound_3d_pipelines::passes::hiz_occlusion_cull::HiZCullPushConstants>() as u32,
    );
    let (shadow_shader, shadow_layout, shadow_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        VolumetricCloudPart::shadow_shader_spirv(),
        size_of::<unbound_3d_pipelines::passes::volumetric_cloud::VolumetricCloudShadowPushConstants>(
        ) as u32,
    );
    let (fog_shader, fog_layout, fog_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        &fog_inject_spirv,
        size_of::<VolumetricFogInjectPushConstants>() as u32,
    );

    let buffer_bindings = [
        (h_mdi_params, mdi_params_buf.buffer),
        (h_mdi_instances, mdi_instances_buf.buffer),
        (h_mdi_templates, mdi_templates_buf.buffer),
        (h_mdi_buckets, mdi_buckets_buf.buffer),
        (h_mdi_cmds, mdi_cmds_buf.buffer),
        (h_mdi_counters, mdi_counters_buf.buffer),
        (h_cloud_shadow_ubo, cloud_shadow_ubo_buf.buffer),
        (h_fog_ddgi_buf, fog_ddgi_buf.buffer),
        (h_ddgi_meta, ddgi_meta_buf.buffer),
        (h_ddgi_vol, ddgi_vol_buf.buffer),
    ];

    let readback_fog_energy = |fog_img: vk::Image| -> f32 {
        let voxel_count = (fog_dims[0] * fog_dims[1] * fog_dims[2]) as usize;
        let byte_len = voxel_count * 8;
        let mut rb = GpuBuffer::new(
            &ctx,
            byte_len as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_DST,
            host_props,
        )
        .expect("fog rb buf");
        submit_one_time(&ctx, cmd_pool, |cmd| {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: fog_img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: fog_dims[0],
                    height: fog_dims[1],
                    depth: fog_dims[2],
                });
            // SAFETY: Command buffer, 3D image, and readback buffer are valid.
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    fog_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb.buffer,
                    std::slice::from_ref(&region),
                );
            }
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: fog_img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE
                        | vk::AccessFlags2::SHADER_STORAGE_READ,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: vk::ImageLayout::GENERAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            Ok(())
        })
        .expect("copy fog 3d to readback");
        let raw = rb.read_bytes(&ctx.device, byte_len).expect("read fog rb");
        rb.destroy(&ctx.device);
        decode_rgba16f(&raw)
            .iter()
            .map(|p| p[0] + p[1] + p[2])
            .sum::<f32>()
    };

    let mut fog_cfg_off = fog_cfg.clone();
    fog_cfg_off.gi_indirect_weight = 0.0;
    let fog_ubo_off = fog_cfg_off.build_uniform(
        camera.near,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
    );
    fog_ubo_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&fog_ubo_off))
        .expect("write fog ubo off");
    fog_ddgi_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&fog_ddgi_uniform_off))
        .expect("write fog ddgi off");
    submit_one_time(&ctx, cmd_pool, |cmd| {
        let ds = pool.descriptor_set();
        let pc = inject_pc_base.with_ddgi_coupling_buf(h_fog_ddgi_buf.raw());
        let groups = fog_cfg_off.tier.inject_dispatch_groups();
        // SAFETY: Compute pipeline, descriptor set, and push constants are valid.
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, fog_pipe);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                fog_layout,
                0,
                &[ds],
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd,
                fog_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            ctx.device
                .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
        }
        Ok(())
    })
    .expect("run baseline fog without ddgi");
    let energy_without_ddgi = readback_fog_energy(fog_history_img.image);

    fog_ubo_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&fog_ubo_on))
        .expect("write fog ubo on");
    fog_ddgi_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&fog_ddgi_uniform_on))
        .expect("write fog ddgi on");

    for frame_idx in 0_u64..2_u64 {
        let zero_counters = vec![GpuMdiBatchCounters::default(); mdi_plan.batches.len().max(1)];
        mdi_counters_buf
            .write_bytes(&ctx.device, bytemuck::cast_slice(&zero_counters))
            .expect("zero mdi counters");

        let frame_input = sample_frame_input(frame_idx, frame_idx > 0);
        let plan = strategy
            .build_frame_plan(&frame_input)
            .expect("build frame plan");
        let output_binding = ResolvedCanvas {
            image: out_image.image,
            view: out_image.view,
            sampled_view: out_image.view,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: (64, 64, 1),
            mip_levels: 1,
            array_layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
        };
        let ds = pool.descriptor_set();
        let external_initial_states = ddgi_prev_initial_states(&plan);
        let mut external_bindings = vec![(plan.output_canvas, output_binding)];
        for (idx, canvas) in plan.canvases.iter().enumerate() {
            if canvas.name == "ddgi_irradiance_prev" {
                external_bindings.push((
                    CanvasId::new(idx as u32),
                    ResolvedCanvas {
                        image: ddgi_irr_img.image,
                        view: ddgi_irr_img.view,
                        sampled_view: ddgi_irr_img.view,
                        format: vk::Format::R16G16B16A16_SFLOAT,
                        extent: (irr_dim, irr_dim, 1),
                        mip_levels: 1,
                        array_layers: 1,
                        aspect: vk::ImageAspectFlags::COLOR,
                    },
                ));
            } else if canvas.name == "ddgi_visibility_prev" {
                external_bindings.push((
                    CanvasId::new(idx as u32),
                    ResolvedCanvas {
                        image: ddgi_vis_img.image,
                        view: ddgi_vis_img.view,
                        sampled_view: ddgi_vis_img.view,
                        format: vk::Format::R16G16B16A16_SFLOAT,
                        extent: (irr_dim, irr_dim, 1),
                        mip_levels: 1,
                        array_layers: 1,
                        aspect: vk::ImageAspectFlags::COLOR,
                    },
                ));
            }
        }

        submit_one_time(&ctx, cmd_pool, |cmd| {
            executor.execute_plan_with_external_states(
                cmd,
                &plan,
                64,
                64,
                &external_bindings,
                &external_initial_states,
                &buffer_bindings,
                &[],
                |pass_ctx| {
                    let Some(pass_desc) = pass_ctx.pass_desc else {
                        return Ok(Default::default());
                    };
                    let pass_name = pass_desc.name.as_str();
                    if pass_name == "hiz_cull_mdi_compact"
                        && let Some(PassCommand::DispatchCompute(dc)) = pass_desc.commands.first()
                    {
                        // SAFETY: Valid compute pipeline and bindless descriptor set.
                        unsafe {
                            ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                mdi_pipe,
                            );
                            ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                mdi_layout,
                                0,
                                &[ds],
                                &[],
                            );
                            ctx.device.cmd_push_constants(
                                pass_ctx.cmd,
                                mdi_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                &dc.push_constants,
                            );
                            ctx.device.cmd_dispatch(
                                pass_ctx.cmd,
                                dc.group_count[0],
                                dc.group_count[1],
                                dc.group_count[2],
                            );
                        }
                    } else if pass_name == "volumetric_cloud_shadow"
                        && let Some(PassCommand::DispatchCompute(dc)) = pass_desc.commands.first()
                    {
                        // SAFETY: Valid compute pipeline and bindless descriptor set.
                        unsafe {
                            ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                shadow_pipe,
                            );
                            ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                shadow_layout,
                                0,
                                &[ds],
                                &[],
                            );
                            ctx.device.cmd_push_constants(
                                pass_ctx.cmd,
                                shadow_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                &dc.push_constants,
                            );
                            ctx.device.cmd_dispatch(
                                pass_ctx.cmd,
                                dc.group_count[0],
                                dc.group_count[1],
                                dc.group_count[2],
                            );
                        }
                    } else if pass_name == "volumetric_fog_inject"
                        && let Some(PassCommand::DispatchCompute(dc)) = pass_desc.commands.first()
                    {
                        // SAFETY: Valid compute pipeline and bindless descriptor set.
                        unsafe {
                            ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                fog_pipe,
                            );
                            ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                fog_layout,
                                0,
                                &[ds],
                                &[],
                            );
                            ctx.device.cmd_push_constants(
                                pass_ctx.cmd,
                                fog_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                &dc.push_constants,
                            );
                            ctx.device.cmd_dispatch(
                                pass_ctx.cmd,
                                dc.group_count[0],
                                dc.group_count[1],
                                dc.group_count[2],
                            );
                        }
                    }
                    Ok(Default::default())
                },
            )?;
            Ok(())
        })
        .expect("execute R6 integrated frame");
    }

    let aliasing_plan = executor.last_memory_aliasing_plan();
    let unaliased_vram = executor.unaliased_transient_vram_bytes();
    assert!(
        aliasing_plan.stats.aliased_peak_bytes < unaliased_vram,
        "Lavapipe executor aliasing must save VRAM: aliased={} unaliased={}",
        aliasing_plan.stats.aliased_peak_bytes,
        unaliased_vram
    );

    let counters_raw = mdi_counters_buf
        .read_bytes(&ctx.device, size_of::<GpuMdiBatchCounters>())
        .expect("read mdi counters");
    let counters: GpuMdiBatchCounters = *bytemuck::from_bytes(&counters_raw);
    assert!(
        counters.draw_count > 0,
        "MDI compaction must produce non-zero draw_count, got {counters:?}"
    );
    let first_cmd_raw = mdi_cmds_buf
        .read_bytes(&ctx.device, size_of::<DrawIndexedIndirectCommand>())
        .expect("read first indirect cmd");
    let first_cmd: DrawIndexedIndirectCommand = *bytemuck::from_bytes(&first_cmd_raw);
    assert!(
        first_cmd.instance_count > 0 && first_cmd.index_count == 36,
        "MDI indirect command must be populated, got {first_cmd:?}"
    );

    let shadow_byte_len = (shadow_res as usize) * (shadow_res as usize) * 8;
    let mut shadow_rb = GpuBuffer::new(
        &ctx,
        shadow_byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        host_props,
    )
    .expect("shadow readback buf");
    submit_one_time(&ctx, cmd_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: cloud_shadow_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: shadow_res,
                height: shadow_res,
                depth: 1,
            });
        // SAFETY: Valid image and readback buffer.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                cloud_shadow_img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                shadow_rb.buffer,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    })
    .expect("readback cloud shadow");
    let shadow_raw = shadow_rb
        .read_bytes(&ctx.device, shadow_byte_len)
        .expect("read shadow rb bytes");
    shadow_rb.destroy(&ctx.device);
    let shadow_pixels = decode_rgba16f(&shadow_raw);
    let mut min_r = f32::INFINITY;
    let mut max_r = f32::NEG_INFINITY;
    for px in &shadow_pixels {
        assert!(
            px[0].is_finite() && (0.0..=1.001).contains(&px[0]),
            "cloud shadow transmittance must be finite in [0, 1], got {px:?}"
        );
        min_r = min_r.min(px[0]);
        max_r = max_r.max(px[0]);
    }
    assert!(
        max_r - min_r > 1e-3,
        "cloud shadow map must exhibit non-uniform occlusion: min_r={min_r} max_r={max_r}"
    );

    let energy_with_ddgi = readback_fog_energy(fog_history_img.image);
    assert!(
        energy_with_ddgi > energy_without_ddgi + 1e-4,
        "DDGI volumetric fog coupling must increase scattering energy: with={energy_with_ddgi} without={energy_without_ddgi}"
    );

    // SAFETY: Waiting for idle before cleaning up all Vulkan resources.
    unsafe {
        let _ = ctx.device.device_wait_idle();
        ctx.device.destroy_pipeline(mdi_pipe, None);
        ctx.device.destroy_pipeline_layout(mdi_layout, None);
        ctx.device.destroy_shader_module(mdi_shader, None);
        ctx.device.destroy_pipeline(shadow_pipe, None);
        ctx.device.destroy_pipeline_layout(shadow_layout, None);
        ctx.device.destroy_shader_module(shadow_shader, None);
        ctx.device.destroy_pipeline(fog_pipe, None);
        ctx.device.destroy_pipeline_layout(fog_layout, None);
        ctx.device.destroy_shader_module(fog_shader, None);
    }

    executor.destroy();
    cloud_noise.destroy(&ctx, &mut pool);
    out_image.destroy(&ctx.device);
    cloud_shadow_img.destroy(&ctx.device);
    ddgi_irr_img.destroy(&ctx.device);
    ddgi_vis_img.destroy(&ctx.device);
    fog_history_img.destroy(&ctx.device);
    mdi_instances_buf.destroy(&ctx.device);
    mdi_templates_buf.destroy(&ctx.device);
    mdi_buckets_buf.destroy(&ctx.device);
    mdi_cmds_buf.destroy(&ctx.device);
    mdi_counters_buf.destroy(&ctx.device);
    mdi_params_buf.destroy(&ctx.device);
    cloud_shadow_ubo_buf.destroy(&ctx.device);
    ddgi_vol_buf.destroy(&ctx.device);
    ddgi_meta_buf.destroy(&ctx.device);
    irr_stage.destroy(&ctx.device);
    fog_ddgi_buf.destroy(&ctx.device);
    fog_ubo_buf.destroy(&ctx.device);
    light_buf.destroy(&ctx.device);
    hf_buf.destroy(&ctx.device);
    cam_ubo_buf.destroy(&ctx.device);
    pool.destroy();

    let vvl_errors = harness.take_vvl_errors();
    harness.destroy();
    assert!(
        vvl_errors.is_empty(),
        "R6 Wave-2 Lavapipe + VVL Sync2 regression reported {} errors:\n{}",
        vvl_errors.len(),
        vvl_errors.join("\n---\n")
    );
}
