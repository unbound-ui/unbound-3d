use std::collections::BTreeMap;
use std::f32::consts::PI;

use unbound_3d_core::{
    AlphaMode, AntiAliasingConfig, AntiAliasingMode, CameraProjection, CameraState,
    DebugShadingMode, GtaoConfig, HeightFogConfig, LightingConfig, MeshData, PbrMaterial,
    PbrVertex, RenderLayerMask, RenderQualityTier, Submesh, generate_tangents,
};
use unbound_3d_pipelines::passes::ddgi::{DdgiCascadeConfig, DdgiPassConfig};
use unbound_3d_pipelines::passes::decal_cluster::{
    DecalClusterConfig, DecalClusterCullPushConstants,
};
use unbound_3d_pipelines::passes::gpu_particles::{
    ComputeVfxBuffers, ComputeVfxConfig, ComputeVfxFrameParams,
};
use unbound_3d_pipelines::passes::hiz_pyramid::HiZPyramidConfig;
use unbound_3d_pipelines::passes::ssgi::SsgiConfig;
use unbound_3d_pipelines::passes::volumetric_cloud::{
    VolumetricCloudAtmosphereInput, VolumetricCloudBindlessHandles, VolumetricCloudConfig,
    VolumetricCloudFrameInput, VolumetricCloudNoiseHandles,
};
use unbound_3d_pipelines::passes::volumetric_fog::{
    FogMode, VolumetricFogCompositePushConstants, VolumetricFogConfig, VolumetricFogDispatchPC,
    VolumetricFogInjectPushConstants, VolumetricFogIntegratePushConstants, VolumetricFogTier,
};
use unbound_3d_pipelines::strategy::{
    R5ComputeVfxRuntime, R5DdgiRuntime, R5VolumetricCloudRuntime, R5VolumetricFogRuntime,
};
use unbound_3d_pipelines::{
    BloomTonemapConfig, CsmShadowConfig, DefaultPbrConfig, DefaultPbrStrategy, PbrRenderer,
    SkyAtmosphereConfig,
};
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::{
    BindlessBufferHandle, BindlessSamplerHandle, BindlessStorageImage2dHandle,
    BindlessTexture3dHandle, BindlessTextureHandle, CanvasId, CompiledRenderGraph,
    HistoryResetReason, MeshId, RenderResult, RenderStrategy, ResourceState, StrategyFrameInput,
    StrategyFramePlan,
};
use unbound_3d_ui::{
    R5DiagnosticSnapshot, R5FeatureDiagnosticStatus, R5FeatureId, R5InspectorPresetId,
    R5InspectorSettings,
};

pub const R5_BASELINE_MAX_PARTICLES: u32 = 16_384;
pub const R5_BASELINE_MAX_ACTIVE_DECALS: u32 = 128;
pub const R5_BASELINE_DDGI_PROBES: [u32; 3] = [8, 4, 8];
pub const R5_BASELINE_DDGI_RAYS_PER_PROBE: u32 = 32;

const IDENTITY_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

#[derive(Debug, Clone)]
pub struct LookDevR5Scene {
    pub mesh: MeshData,
    pub camera: CameraState,
    pub lighting: LightingConfig,
    pub sky: SkyAtmosphereConfig,
    pub bloom: BloomTonemapConfig,
    pub csm: CsmShadowConfig,
    pub r5_settings: R5InspectorSettings,
}

impl LookDevR5Scene {
    #[must_use]
    pub fn from_preset(preset: R5InspectorPresetId) -> Self {
        build_lookdev_r5_scene(R5InspectorSettings::from_preset(preset))
    }

    #[must_use]
    pub fn gtao_config(&self) -> GtaoConfig {
        GtaoConfig {
            enabled: true,
            layer_mask: RenderLayerMask::ALL,
            half_res: true,
            radius: 0.75,
            slice_count: 3,
            steps_per_slice: 3,
            falloff: 0.65,
            intensity: 1.15,
            bilateral_blur_enabled: true,
        }
    }

    #[must_use]
    pub fn height_fog_config(&self) -> HeightFogConfig {
        HeightFogConfig {
            enabled: self.r5_settings.volumetric_fog.enabled,
            fog_color: [0.58, 0.72, 0.88],
            density: 0.045,
            height_falloff: 0.32,
            base_height: -0.5,
            start_distance: 3.0,
            max_opacity: 0.88,
            inscattering_color: [1.0, 0.88, 0.74],
            inscattering_exponent: 8.0,
            sky_horizon_blend: 0.65,
            layer_mask: RenderLayerMask::ALL,
        }
    }

    #[must_use]
    pub fn anti_aliasing_config(&self) -> AntiAliasingConfig {
        AntiAliasingConfig {
            mode: AntiAliasingMode::Fxaa,
            fxaa_subpixel_quality: 0.75,
            smaa_edge_threshold: 0.1,
        }
    }

    pub fn apply_to_renderer(&self, renderer: &mut PbrRenderer) -> RenderResult<()> {
        renderer.upload_mesh(self.mesh.clone())?;
        renderer.set_csm_config(self.csm.clone())?;
        if self.r5_settings.sky_atmosphere.enabled {
            renderer.set_sky_atmosphere(Some(self.sky.clone()))?;
        } else {
            renderer.set_sky_atmosphere(None)?;
        }
        renderer.set_bloom_config(self.bloom.clone())?;
        renderer.set_gtao_config(self.gtao_config())?;
        renderer.set_height_fog_config(self.height_fog_config())?;
        renderer.set_anti_aliasing_config(self.anti_aliasing_config())?;
        renderer.set_transparent_refraction_enabled(true);
        renderer.set_motion_vectors_enabled(true);
        Ok(())
    }

    pub fn build_strategy(
        &self,
        quality_tier: RenderQualityTier,
        shadows_enabled: bool,
        debug_mode: DebugShadingMode,
    ) -> RenderResult<DefaultPbrStrategy> {
        let clean = self.r5_settings.sanitized();
        let cfg = DefaultPbrConfig {
            quality_tier,
            shadows_enabled,
            debug_mode,
            gtao: self.gtao_config(),
            height_fog: self.height_fog_config(),
            anti_aliasing: self.anti_aliasing_config(),
            transparent_refraction_enabled: true,
            motion_vectors_enabled: true,
        };
        let mut strategy = DefaultPbrStrategy::with_config(cfg);
        strategy.set_csm_config(self.csm.clone())?;
        strategy.set_bloom_config(self.bloom.clone())?;

        if clean.sky_atmosphere.enabled {
            strategy.set_sky_atmosphere(Some(self.sky.clone()))?;
        } else {
            strategy.set_sky_atmosphere(None)?;
        }

        if clean.ssgi.enabled {
            strategy.set_hiz_config(Some(HiZPyramidConfig::standard()))?;
            strategy.set_r5_ssgi(Some(SsgiConfig::standard()))?;
        } else {
            strategy.set_r5_ssgi(None)?;
            strategy.set_hiz_config(None)?;
        }

        if clean.decals.enabled {
            let mut decal_cfg = DecalClusterConfig::standard();
            decal_cfg.max_active_decals = R5_BASELINE_MAX_ACTIVE_DECALS;
            let decal_pc = DecalClusterCullPushConstants {
                inv_view_proj: IDENTITY_MAT4,
                decal_buffer_handle: 30,
                cluster_header_buffer_handle: 31,
                cluster_index_buffer_handle: 32,
                decal_count: 16,
                near_plane: self.camera.near,
                far_plane: self.camera.far,
                cluster_dim_x: decal_cfg.cluster_dim[0],
                cluster_dim_y: decal_cfg.cluster_dim[1],
                cluster_dim_z: decal_cfg.cluster_dim[2],
                max_decals_per_cluster: decal_cfg.max_decals_per_cluster,
                _pad0: 0,
                _pad1: 0,
            };
            strategy.set_r5_decal_cluster(Some(decal_cfg), Some(decal_pc))?;
        } else {
            strategy.set_r5_decal_cluster(None, None)?;
        }

        if clean.ddgi.enabled {
            let mut cascade = DdgiCascadeConfig::standard_preset();
            cascade.probe_counts = R5_BASELINE_DDGI_PROBES;
            cascade.rays_per_probe = R5_BASELINE_DDGI_RAYS_PER_PROBE;
            let ddgi_cfg = DdgiPassConfig {
                enabled: true,
                cascades: vec![cascade],
            };
            let ddgi_rt = R5DdgiRuntime {
                cascade_idx: 0,
                probe_meta_buf: BindlessBufferHandle::new(40),
                ray_payload_buf: BindlessBufferHandle::new(41),
                active_list_buf: BindlessBufferHandle::new(42),
                trace_args_buf: BindlessBufferHandle::new(43),
                update_args_buf: BindlessBufferHandle::new(44),
                irradiance_atlas_extent: (64, 32),
                visibility_atlas_extent: (128, 64),
                shared_secondary_ddgi: true,
            };
            strategy.set_r5_ddgi(Some(ddgi_cfg), Some(ddgi_rt))?;
        } else {
            strategy.set_r5_ddgi(None, None)?;
        }

        if clean.volumetric_fog.enabled {
            let mut fog_cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
            fog_cfg.fog_mode = FogMode::VolumetricOnly;
            let dims = VolumetricFogTier::LavapipeCi.grid_dims();
            let fog_rt = R5VolumetricFogRuntime {
                inject_push_constants: VolumetricFogInjectPushConstants {
                    dispatch: VolumetricFogDispatchPC::build(
                        VolumetricFogTier::LavapipeCi,
                        0,
                        HistoryResetReason::NONE,
                        1.0 / 60.0,
                    ),
                    buf_handles: [0; 4],
                    aux_handles: [0; 4],
                    extra_handles: [0; 4],
                },
                integrate_push_constants: VolumetricFogIntegratePushConstants {
                    fog_ubo_buf: 0,
                    src_rw3d_handle: 0,
                    dst_rw3d_handle: 0,
                    flags: 0,
                    grid_w: dims[0],
                    grid_h: dims[1],
                    grid_d: dims[2],
                    _pad0: 0,
                },
                composite_push_constants: VolumetricFogCompositePushConstants {
                    tex_handles: [0; 4],
                    buf_handles: [0; 4],
                    tint_and_floor: [1.0, 1.0, 1.0, 0.0],
                },
                history_reset: HistoryResetReason::NONE,
                frame_index: 0,
                dt: 1.0 / 60.0,
            };
            strategy.set_r5_volumetric_fog(Some(fog_cfg), Some(fog_rt))?;
        } else {
            strategy.set_r5_volumetric_fog(None, None)?;
        }

        if clean.volumetric_cloud.enabled {
            let cloud_cfg = VolumetricCloudConfig::lavapipe_ci();
            let cloud_rt = R5VolumetricCloudRuntime {
                frame: VolumetricCloudFrameInput {
                    inv_view_proj: IDENTITY_MAT4,
                    prev_view_proj: IDENTITY_MAT4,
                    camera_position: self.camera.position,
                    near_plane: self.camera.near,
                    far_plane: self.camera.far,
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
            strategy.set_r5_volumetric_cloud(Some(cloud_cfg), Some(cloud_rt))?;
        } else {
            strategy.set_r5_volumetric_cloud(None, None)?;
        }

        if clean.gpu_particles.enabled {
            let mut vfx_cfg = ComputeVfxConfig::standard();
            vfx_cfg.max_particles = R5_BASELINE_MAX_PARTICLES;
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
                    froxel_near: self.camera.near,
                    froxel_far: self.camera.far,
                },
            };
            strategy.set_r5_compute_vfx(Some(vfx_cfg), Some(vfx_rt))?;
        } else {
            strategy.set_r5_compute_vfx(None, None)?;
        }

        Ok(strategy)
    }

    pub fn compile_frame_plan(
        &self,
        strategy: &mut DefaultPbrStrategy,
        width: u32,
        height: u32,
        viewport_role: ViewportRole,
        frame_index: u64,
        history_valid: bool,
    ) -> RenderResult<(StrategyFramePlan, CompiledRenderGraph)> {
        let mut input = StrategyFrameInput::new(width, height);
        input.camera = self.camera;
        input.viewport_role = viewport_role;
        input.frame_index = frame_index;
        input.history_valid = history_valid;

        let plan = strategy.build_frame_plan(&input)?;
        let mut external_initial_states = BTreeMap::new();
        for (idx, canvas) in plan.canvases.iter().enumerate() {
            let canvas_id = CanvasId::new(idx as u32);
            if canvas.name == "ddgi_irradiance_prev" || canvas.name == "ddgi_visibility_prev" {
                external_initial_states.insert(canvas_id, ResourceState::ComputeShaderRead);
            } else if viewport_role == ViewportRole::Secondary && canvas.name == "ddgi_irradiance" {
                external_initial_states.insert(canvas_id, ResourceState::FragmentShaderRead);
            }
        }

        let graph = CompiledRenderGraph::from_strategy_plan_with_inspection(
            &plan,
            width,
            height,
            &BTreeMap::new(),
            &external_initial_states,
            None,
        )?;
        Ok((plan, graph))
    }

    #[must_use]
    pub fn build_diagnostic_snapshot(
        &self,
        plan: &StrategyFramePlan,
        frame_gpu_time_ms: f32,
    ) -> R5DiagnosticSnapshot {
        let mut snapshot = R5DiagnosticSnapshot::from_settings(&self.r5_settings);
        let active_features: Vec<R5FeatureId> = R5FeatureId::ALL
            .into_iter()
            .filter(|feature| plan_contains_r5_feature(plan, *feature))
            .collect();
        let per_feature_ms = if active_features.is_empty() {
            0.0
        } else {
            (frame_gpu_time_ms.max(0.0)) / (active_features.len() as f32)
        };

        for feature in R5FeatureId::ALL {
            let present = active_features.contains(&feature);
            let entry = snapshot.entry_mut(feature);
            let status = if entry.enabled && present {
                R5FeatureDiagnosticStatus::Active
            } else if entry.enabled {
                R5FeatureDiagnosticStatus::Unavailable
            } else {
                R5FeatureDiagnosticStatus::Disabled
            };
            let gpu_time_ms = if status == R5FeatureDiagnosticStatus::Active {
                per_feature_ms
            } else {
                0.0
            };
            let estimated_vram_mb = entry.estimated_vram_mb;
            *entry = entry.with_runtime_telemetry(status, gpu_time_ms, estimated_vram_mb);
        }

        snapshot.sanitized()
    }
}

#[must_use]
pub fn plan_contains_r5_feature(plan: &StrategyFramePlan, feature: R5FeatureId) -> bool {
    let prefix = match feature {
        R5FeatureId::Ddgi => "ddgi_",
        R5FeatureId::Ssgi => "ssgi",
        R5FeatureId::VolumetricFog => "volumetric_fog_",
        R5FeatureId::VolumetricCloud => "volumetric_cloud_",
        R5FeatureId::Decals => "decal_cluster",
        R5FeatureId::SkyAtmosphere => "sky_atmosphere",
        R5FeatureId::GpuParticles => "vfx_",
    };
    plan.passes.iter().any(|pass| pass.name.starts_with(prefix))
}

#[must_use]
pub fn build_lookdev_r5_scene(r5_settings: R5InspectorSettings) -> LookDevR5Scene {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut submeshes = Vec::new();

    let start_ground = indices.len() as u32;
    append_box(
        &mut vertices,
        &mut indices,
        [0.0, -0.8, -3.0],
        [16.0, 0.3, 20.0],
        [0.50, 0.52, 0.56],
    );
    submeshes.push(Submesh::new(
        start_ground,
        indices.len() as u32 - start_ground,
        0,
    ));

    let start_gi_alcove = indices.len() as u32;
    append_box(
        &mut vertices,
        &mut indices,
        [-2.35, 0.55, -2.5],
        [3.4, 2.4, 0.3],
        [0.84, 0.32, 0.24],
    );
    append_box(
        &mut vertices,
        &mut indices,
        [2.35, 0.55, -2.5],
        [3.4, 2.4, 0.3],
        [0.24, 0.72, 0.42],
    );
    append_box(
        &mut vertices,
        &mut indices,
        [0.0, 1.85, -2.5],
        [8.1, 0.28, 2.8],
        [0.86, 0.85, 0.82],
    );
    submeshes.push(Submesh::new(
        start_gi_alcove,
        indices.len() as u32 - start_gi_alcove,
        1,
    ));

    let start_decal_wall = indices.len() as u32;
    append_box(
        &mut vertices,
        &mut indices,
        [0.0, 0.5, -3.6],
        [4.2, 2.3, 0.35],
        [0.78, 0.76, 0.72],
    );
    submeshes.push(Submesh::new(
        start_decal_wall,
        indices.len() as u32 - start_decal_wall,
        2,
    ));

    let start_hero_spheres = indices.len() as u32;
    append_uv_sphere(
        &mut vertices,
        &mut indices,
        [-1.05, 0.25, -0.85],
        0.62,
        24,
        16,
        [0.92, 0.76, 0.44],
    );
    append_uv_sphere(
        &mut vertices,
        &mut indices,
        [1.05, 0.25, -0.85],
        0.62,
        24,
        16,
        [0.34, 0.56, 0.86],
    );
    submeshes.push(Submesh::new(
        start_hero_spheres,
        indices.len() as u32 - start_hero_spheres,
        3,
    ));

    let start_fog_pillars = indices.len() as u32;
    for (idx, &(x, y, z, w, h, d)) in [
        (-3.2_f32, 0.8_f32, -7.2_f32, 1.8_f32, 2.8_f32, 1.2_f32),
        (0.0, 1.1, -9.8, 2.2, 3.4, 1.4),
        (3.4, 0.9, -8.2, 1.9, 3.0, 1.3),
    ]
    .iter()
    .enumerate()
    {
        let shade = 0.42 + (idx as f32) * 0.06;
        append_box(
            &mut vertices,
            &mut indices,
            [x, y, z],
            [w, h, d],
            [shade, shade + 0.04, shade + 0.08],
        );
    }
    submeshes.push(Submesh::new(
        start_fog_pillars,
        indices.len() as u32 - start_fog_pillars,
        4,
    ));

    let start_translucent = indices.len() as u32;
    append_uv_sphere(
        &mut vertices,
        &mut indices,
        [0.0, 0.30, 0.15],
        0.52,
        24,
        16,
        [0.84, 0.94, 1.0],
    );
    submeshes.push(Submesh::new(
        start_translucent,
        indices.len() as u32 - start_translucent,
        5,
    ));

    generate_tangents(&mut vertices, &indices);

    let materials = vec![
        PbrMaterial::default()
            .with_base_color([0.46, 0.48, 0.52, 1.0])
            .with_roughness(0.86)
            .with_metallic(0.0),
        PbrMaterial::default()
            .with_base_color([0.85, 0.82, 0.78, 1.0])
            .with_roughness(0.90)
            .with_metallic(0.0),
        PbrMaterial::default()
            .with_base_color([0.76, 0.74, 0.70, 1.0])
            .with_roughness(0.68)
            .with_metallic(0.04),
        PbrMaterial::default()
            .with_base_color([0.92, 0.84, 0.72, 1.0])
            .with_roughness(0.22)
            .with_metallic(0.85),
        PbrMaterial::default()
            .with_base_color([0.38, 0.44, 0.52, 1.0])
            .with_roughness(0.82)
            .with_metallic(0.05),
        PbrMaterial::default()
            .with_base_color([0.84, 0.94, 1.0, 0.38])
            .with_roughness(0.06)
            .with_metallic(0.0)
            .with_alpha_mode(AlphaMode::Blend),
    ];

    let mesh = MeshData::new(vertices, indices, submeshes, materials);

    let camera = CameraState {
        position: [0.0, 1.55, 4.45],
        target: [0.0, 0.35, -1.8],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 120.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 46.0_f32.to_radians(),
        },
    };

    let sun_dir = normalize3([0.36, 0.68, -0.64]);
    let lighting = LightingConfig {
        key_light_direction: [-sun_dir[0], -sun_dir[1], -sun_dir[2]],
        key_light_intensity: 3.1,
        ..LightingConfig::default()
    };

    let mut sky = SkyAtmosphereConfig::noon();
    sky.sun_direction = sun_dir;

    let bloom = BloomTonemapConfig::with_bloom(1.05, 0.22, 1.0);

    let mut csm = CsmShadowConfig::standard(lighting.key_light_direction, RenderLayerMask::ALL);
    csm.atlas_layout = true;

    LookDevR5Scene {
        mesh,
        camera,
        lighting,
        sky,
        bloom,
        csm,
        r5_settings: r5_settings.sanitized(),
    }
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn append_box(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    size: [f32; 3],
    color: [f32; 3],
) {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
        ),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    for (normal, corners) in faces {
        let base = vertices.len() as u32;
        for (corner, uv) in corners.iter().zip(uvs.iter()) {
            vertices.push(PbrVertex {
                position: [
                    center[0] + corner[0],
                    center[1] + corner[1],
                    center[2] + corner[2],
                ],
                normal,
                uv0: *uv,
                tangent: [1.0, 0.0, 0.0, 1.0],
                color,
                pad: 0.0,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

fn append_uv_sphere(
    vertices: &mut Vec<PbrVertex>,
    indices: &mut Vec<u32>,
    center: [f32; 3],
    radius: f32,
    segments: u32,
    rings: u32,
    color: [f32; 3],
) {
    let base = vertices.len() as u32;
    for r in 0..=rings {
        let v_frac = (r as f32) / (rings as f32);
        let theta = v_frac * PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for s in 0..=segments {
            let u_frac = (s as f32) / (segments as f32);
            let phi = u_frac * 2.0 * PI;
            let nx = sin_t * phi.cos();
            let ny = cos_t;
            let nz = sin_t * phi.sin();
            vertices.push(PbrVertex {
                position: [
                    center[0] + nx * radius,
                    center[1] + ny * radius,
                    center[2] + nz * radius,
                ],
                normal: [nx, ny, nz],
                uv0: [u_frac, v_frac],
                tangent: [1.0, 0.0, 0.0, 1.0],
                color,
                pad: 0.0,
            });
        }
    }
    let stride = segments + 1;
    for r in 0..rings {
        for s in 0..segments {
            let a = base + r * stride + s;
            let b = a + stride;
            indices.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
}
