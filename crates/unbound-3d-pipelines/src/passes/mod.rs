pub mod anti_aliasing;
pub mod bloom_tonemap;
pub mod csm_shadow;
pub mod ddgi;
pub mod ddgi_bvh;
mod ddgi_bvh_spv;
pub mod ddgi_ray_query;
mod ddgi_ray_query_spv;
mod ddgi_spv;
pub mod decal_cluster;
mod decal_shaders_spv;
pub mod depth_normal_prepass;
pub mod gpu_particles;
mod gpu_particles_spv;
pub mod gtao;
pub mod height_fog;
pub mod hiz_occlusion_cull;
mod hiz_occlusion_cull_spv;
pub mod hiz_pyramid;
mod hiz_pyramid_spv;
pub mod main_pbr_mdi;
mod main_pbr_mdi_spv;
pub mod motion_vectors;
pub mod reflection_probe;
pub mod scene_snapshot;
mod shaders_spv;
pub mod sky_atmosphere;
pub mod ssgi;
mod ssgi_spv;
pub mod ssr;
mod ssr_spv;
pub mod taa;
mod taa_shaders_spv;
pub mod transparent_refraction;
mod transparent_shaders_spv;
pub mod visibility_buffer;
mod visibility_buffer_spv;
pub mod volumetric_cloud;
mod volumetric_cloud_spv;
pub mod volumetric_fog;
mod volumetric_fog_spv;

use core::mem::{offset_of, size_of};

use unbound_3d_core::PbrVertex;
use unbound_3d_render::{
    VertexAttributeDesc, VertexAttributeFormat, VertexBindingDesc, VertexInputLayout,
};

pub use anti_aliasing::{
    AntiAliasingOutputs, AntiAliasingPart, AntiAliasingPassConfig, DEFAULT_FXAA_EDGE_THRESHOLD,
    DEFAULT_SMAA_MAX_SEARCH_STEPS, MAX_SMAA_SEARCH_STEPS,
};
pub use bloom_tonemap::{BloomTonemapConfig, BloomTonemapOutputs, BloomTonemapPart};
pub use csm_shadow::{
    CsmCascadeInfo, CsmCascadePlan, CsmShadowConfig, CsmShadowOutputs, CsmShadowPart,
    compute_csm_cascades,
};
pub use ddgi::{
    DDGI_ATLAS_UPDATE_WORKGROUP_SIZE, DDGI_CLASSIFY_WORKGROUP_SIZE,
    DDGI_DEFAULT_BACKFACE_SLEEP_RATIO, DDGI_DEFAULT_HYSTERESIS, DDGI_DEFAULT_MULTI_BOUNCE_WEIGHT,
    DDGI_EVAL_WORKGROUP_SIZE, DDGI_INVALID_HANDLE, DDGI_IRRADIANCE_INNER_SIZE,
    DDGI_IRRADIANCE_TILE_SIZE, DDGI_PROBE_STATE_ACTIVE, DDGI_PROBE_STATE_NEWLY_SCROLLED,
    DDGI_PROBE_STATE_SLEEPING, DDGI_RELOCATE_WORKGROUP_SIZE, DDGI_SUDDEN_HYSTERESIS,
    DDGI_TRACE_WORKGROUP_SIZE, DDGI_VISIBILITY_INNER_SIZE, DDGI_VISIBILITY_TILE_SIZE,
    DdgiAtlasUpdatePushConstants, DdgiCascadeConfig, DdgiCascadeResources,
    DdgiClassifyPushConstants, DdgiClearArgsPushConstants, DdgiComputePipelines,
    DdgiDispatchIndirectArgs, DdgiEvalQueryGpu, DdgiEvalResultGpu, DdgiEvalSamplePushConstants,
    DdgiOutputs, DdgiPart, DdgiPassConfig, DdgiProbeMetadata, DdgiRayPayload,
    DdgiRelocatePushConstants, DdgiTraceShadePushConstants, GpuDdgiShadeParams,
    GpuDdgiVolumeParams, compute_toroidal_scroll, ddgi_atlas_update_comp_spv,
    ddgi_classify_comp_spv, ddgi_clear_args_comp_spv, ddgi_eval_sample_comp_spv,
    ddgi_oct_decode_cpu, ddgi_oct_encode_cpu, ddgi_relocate_comp_spv, ddgi_trace_shade_comp_spv,
    mark_newly_scrolled_probes,
};
pub use ddgi_bvh::{
    CpuBlasPool, CpuBvhMeshRef, DDGI_BVH_FRAME_RING_LEN, DDGI_BVH_HIT_FLAG_BACKFACE,
    DDGI_BVH_HIT_FLAG_HIT, DDGI_BVH_INSTANCE_FLAG_NEGATIVE_SCALE, DDGI_BVH_INSTANCE_FLAG_OPAQUE,
    DDGI_BVH_INSTANCE_FLAG_TWO_SIDED, DDGI_BVH_INVALID_INDEX, DDGI_BVH_MAX_LEAF_PRIMS,
    DDGI_BVH_TRACE_WORKGROUP_SIZE, DdgiBvhFrameHandles, DdgiBvhInstanceInput,
    DdgiBvhTracePushConstants, DdgiGpuBvh, GpuBlasDesc, GpuBvhInstance, GpuBvhNode,
    SwBvhGpuHitResult, SwBvhRay, ddgi_bvh_trace_test_spv, trace_ray_cpu_reference, transform_aabb,
};
pub use ddgi_ray_query::{
    DDGI_RAY_QUERY_INVALID_HANDLE, DDGI_RAY_QUERY_WORKGROUP_SIZE,
    DdgiRayQueryAccelerationResources, DdgiRayQueryConfig, DdgiRayQueryPipeline,
    DdgiRayQueryPushConstants, GpuRayQueryInstanceMeta, align_as_scratch_offset,
    ddgi_trace_ray_query_comp_spv,
};
pub use decal_cluster::{
    CLUSTER_DIM, DECAL_BLEND_ALPHA, DECAL_BLEND_EMISSIVE, DECAL_BLEND_MULTIPLY,
    DECAL_BLEND_NORMAL_ONLY, DECAL_CLUSTER_COUNT, DECAL_CULL_WORKGROUP_SIZE,
    DECAL_FLAG_AFFECT_ALBEDO, DECAL_FLAG_AFFECT_NORMAL, DECAL_FLAG_AFFECT_ORM,
    DECAL_FLAG_TOON_MODULATE, DECAL_FLAGS_DEFAULT, DecalBlendMode, DecalClusterConfig,
    DecalClusterCullPushConstants, DecalClusterHeader, DecalClusterOutputs, DecalClusterPart,
    GpuDecalData, INVALID_DECAL_HANDLE, MAX_ACTIVE_DECALS, MAX_DECALS_PER_CLUSTER,
    STENCIL_RECEIVE_DECALS, compute_decal_cluster_coord_cpu, compute_decal_cluster_index_cpu,
    decal_stencil_write_state, flatten_decal_cluster_coord_cpu,
};
pub use depth_normal_prepass::{
    DepthNormalEncoding, DepthNormalIndirectBucket, DepthNormalPrepassConfig,
    DepthNormalPrepassOutputs, DepthNormalPrepassPart, DepthNormalPrepassTarget,
    InstancedPrepassPushConstants, decode_octahedral_normal, encode_octahedral_normal,
    instanced_prepass_vertex_layout, pack_surface_shading_flags, unpack_surface_shading_flags,
};
pub use gpu_particles::{
    ComputeVfxBuffers, ComputeVfxConfig, ComputeVfxFrameParams, ComputeVfxOutputs, ComputeVfxPart,
    DEFAULT_MAX_VFX_PARTICLES, GpuParticle, INVALID_VFX_BINDLESS_HANDLE,
    MAX_VFX_PARTICLES_HARD_CAP, ParticleBlendMode, ParticleBucketCounters, ParticleCounters,
    ParticleDrawIndexedIndirectCommand, SimDispatchIndirectArgs, VFX_ADDITIVE_BLEND_STATE,
    VFX_BILLBOARD_INDEX_COUNT, VFX_BLEND_ADDITIVE, VFX_BLEND_ALPHA, VFX_DRAW_INDIRECT_STRIDE_BYTES,
    VFX_RENDER_FLAG_SOFT_PARTICLES, VFX_WORKGROUP_SIZE, VfxEmitPushConstants,
    VfxPrepDrawArgsPushConstants, VfxPrepSimArgsPushConstants, VfxRenderPushConstants,
    VfxSimulatePushConstants, composite_vfx_particle_cpu, compute_soft_particle_fade_cpu,
    pack_particle_atlas_and_blend, unpack_particle_blend_mode, vfx_billboard_quad_mesh_data,
};
pub use gtao::{
    DEFAULT_GTAO_BILATERAL_DEPTH_SIGMA, DEFAULT_GTAO_BILATERAL_NORMAL_POWER,
    DEFAULT_GTAO_BILATERAL_RADIUS_SCALE, GTAO_WORKGROUP_SIZE, GtaoCameraParams, GtaoOutputs,
    GtaoPart, GtaoPassConfig,
};
pub use height_fog::{
    HEIGHT_FOG_SKY_DEPTH_THRESHOLD, HeightFogEvalCpu, HeightFogOutputs, HeightFogPart,
    HeightFogPassConfig, HeightFogUniform, apply_height_fog_cpu, eval_fog_inscattering_color_cpu,
    eval_height_fog_cpu, eval_sky_horizon_fog_cpu,
};
pub use hiz_occlusion_cull::{
    CULL_FLAG_CAST_SHADOW, CULL_FLAG_DISABLE_OCCLUSION, CULL_FLAG_RECEIVE_DECALS, GpuCullInstance,
    GpuHiZCullBucket, GpuMeshDrawTemplate, HIZ_CULL_MAX_CI_SMOKE_INSTANCES,
    HIZ_CULL_WORKGROUP_SIZE, HiZCullBucketMeta, HiZCullBucketPlan, HiZCullBufferSet,
    HiZCullCpuDecision, HiZCullInstanceInput, HiZCullParamsGpu, HiZCullPassOutputs,
    HiZCullPushConstants, HiZOcclusionCullConfig, HiZOcclusionCullPart, HiZTwoPassPrepassOutputs,
    INVALID_HIZ_CULL_HANDLE, build_hiz_cull_buckets, evaluate_frustum_visible_cpu,
    evaluate_hiz_cull_cpu, hiz_cull_bitset_u32_words,
};
pub use hiz_pyramid::{
    HIZ_WORKGROUP_SIZE, HiZPyramidConfig, HiZPyramidOutputs, HiZPyramidPart,
    compute_hiz_full_mip_levels, compute_hiz_mip_extents, downsample_hiz_min_cpu,
};
pub use main_pbr_mdi::{
    BINDLESS_PBR_MAT_FLAG_ALPHA_MASK, BINDLESS_PBR_MAT_FLAG_DOUBLE_SIDED,
    BINDLESS_PBR_MAT_FLAG_UNLIT, BindlessPbrFrameGlobalsGpu, BindlessPbrMaterialGpu,
    INVALID_MAIN_PBR_MDI_HANDLE, MainPbrMdiBindings, MainPbrMdiConfig, MainPbrMdiOutputs,
    MainPbrMdiPart, MainPbrMdiPushConstants, MainPbrMdiTarget, main_pbr_mdi_vertex_layout,
    pbr_bindless_mdi_frag_spv, pbr_bindless_mdi_vert_spv,
};
pub use motion_vectors::{
    DynamicMotionDraw, MotionVectorDynamicInstanceGpu, MotionVectorsConfig,
    MotionVectorsFrameParams, MotionVectorsOutputs, MotionVectorsPart, compute_motion_vector_cpu,
    pack_dynamic_motion_instances,
};
pub use scene_snapshot::{SceneSnapshotConfig, SceneSnapshotOutputs, SceneSnapshotPart};
pub use sky_atmosphere::{
    SkyAtmosphereConfig, SkyAtmosphereOutputs, SkyAtmospherePart, evaluate_sky_radiance,
};
pub use ssgi::{
    DEFAULT_SSGI_BILATERAL_DEPTH_SIGMA, DEFAULT_SSGI_BILATERAL_NORMAL_POWER,
    DEFAULT_SSGI_EDGE_FADE, DEFAULT_SSGI_MAX_LUMA_CLAMP, DEFAULT_SSGI_MAX_STEPS,
    DEFAULT_SSGI_NEAR_RADIUS_M, DEFAULT_SSGI_RAY_COUNT, DEFAULT_SSGI_THICKNESS_M, GiBaseSource,
    SSGI_FLAG_HISTORY_VALID, SSGI_FLAG_LINEAR_FALLBACK, SSGI_VRAM_BUDGET_MAX_BYTES_1080P,
    SSGI_WORKGROUP_SIZE, SsgiBilateralPushConstants, SsgiCompositePushConstants, SsgiConfig,
    SsgiFrameParams, SsgiInputs, SsgiOutputs, SsgiPart, SsgiTraceMode, SsgiTracePushConstants,
    blend_ssgi_energy_conserving_cpu, is_ssgi_toon_suppressed, ssgi_bilateral_blur_comp_spv,
    ssgi_composite_comp_spv, ssgi_trace_comp_spv,
};
pub use ssr::{
    DEFAULT_SSR_EDGE_FADE, DEFAULT_SSR_MAX_DISTANCE, DEFAULT_SSR_ROUGHNESS_FADE_END,
    DEFAULT_SSR_ROUGHNESS_FADE_START, DEFAULT_SSR_THICKNESS, SSR_WORKGROUP_SIZE, SsrConfig,
    SsrFrameParams, SsrInputs, SsrOutputs, SsrPart, SsrTraceMode,
    composite_ssr_energy_conserving_cpu,
};
pub use taa::{
    DEFAULT_TAA_CLAMP_MAX_LUMA, DEFAULT_TAA_HISTORY_BLEND_MAX, DEFAULT_TAA_HISTORY_MIP_LEVELS,
    DEFAULT_TAA_VARIANCE_CLIP_GAMMA, MAX_TAA_HISTORY_MIP_LEVELS, MAX_TAA_VARIANCE_CLIP_GAMMA,
    MIN_TAA_VARIANCE_CLIP_GAMMA, TaaCameraMatrices, TaaFrameParams, TaaJitterPeriod, TaaOutputs,
    TaaPart, TaaPassConfig, TaaTemporalState, apply_ndc_jitter, compute_history_mip_extents,
    halton_jitter_ndc, halton_jitter_pixels, halton_radical_inverse,
};
pub use transparent_refraction::{
    TransparentDrawInput, TransparentHeightFogHook, TransparentRefractionConfig,
    TransparentRefractionMaterialParams, TransparentRefractionOutputs, TransparentRefractionPart,
    TransparentRefractionPushConstants, transparent_pbr_vertex_layout,
};
pub use visibility_buffer::{
    CLUSTER_CULL_WORKGROUP_SIZE, CLUSTER_TASK_FLAG_DISABLE_BACKFACE_CULL, ClusterCullPart,
    ClusterCullPushConstants, DecodedVisbufId, GpuClusterCullCounters, GpuClusterCullParams,
    GpuClusterCullTask, GpuVisibleClusterMeta, INVALID_VISBUF_HANDLE, VISBUF_CLUSTER_ID_MASK,
    VISBUF_INSTANCE_ID_MASK, VISBUF_MATERIAL_SLOT_MASK, VISBUF_MAX_TRIANGLES_PER_MESHLET,
    VISBUF_PRIMITIVE_ID_MASK, VISBUF_SHADE_WORKGROUP_SIZE, VISBUF_VALID_BIT,
    VisbufShadePushConstants, VisbufWritePushConstants, VisibilityBufferBindings,
    VisibilityBufferConfig, VisibilityBufferOutputs, VisibilityBufferPart, cluster_cull_comp_spv,
    extract_frustum_planes_from_view_proj, pack_meshlet_draw_indices, pack_visbuf_id,
    unpack_visbuf_id, visbuf_shade_comp_spv, visbuf_write_frag_spv, visbuf_write_vert_spv,
};
pub use volumetric_cloud::{
    BAYER_2X2_OFFSETS, BAYER_4X4_OFFSETS, CLOUD_DETAIL_NOISE_BYTES, CLOUD_DETAIL_NOISE_DIM,
    CLOUD_SHAPE_NOISE_BYTES, CLOUD_SHAPE_NOISE_DIM, CLOUD_TOTAL_NOISE_BYTES,
    CLOUD_WEATHER_MAP_BYTES, CLOUD_WEATHER_MAP_DIM, DEFAULT_CLOUD_BILATERAL_DEPTH_SIGMA,
    DEFAULT_CLOUD_MAX_MARCH_DISTANCE_M, DEFAULT_CLOUD_SHELL_MAX_M, DEFAULT_CLOUD_SHELL_MIN_M,
    DEFAULT_CLOUD_SKY_DEPTH_THRESHOLD, DEFAULT_PLANET_RADIUS_M,
    VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE, VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE,
    VolumetricCloudAtmosphereInput, VolumetricCloudBindlessHandles,
    VolumetricCloudCompositePushConstants, VolumetricCloudConfig, VolumetricCloudFrameInput,
    VolumetricCloudInputs, VolumetricCloudNoiseHandles, VolumetricCloudNoisePushConstants,
    VolumetricCloudNoiseResources, VolumetricCloudOutputs, VolumetricCloudPart,
    VolumetricCloudQuality, VolumetricCloudTracePushConstants, VolumetricCloudUniform,
    bayer_offset_cpu, cloud_history_memory_bytes, compute_cloud_shell_interval_cpu,
    dual_lobe_phase_cpu, intersect_shifted_sphere_cpu,
};
pub use volumetric_fog::{
    FogMode, VOLUMETRIC_FOG_BYTES_PER_VOXEL, VOLUMETRIC_FOG_DEFAULT_EXTINCTION_SCALE,
    VOLUMETRIC_FOG_DEFAULT_FAR, VOLUMETRIC_FOG_DEFAULT_HISTORY_WEIGHT, VOLUMETRIC_FOG_DEFAULT_NEAR,
    VOLUMETRIC_FOG_DEFAULT_PHASE_G, VOLUMETRIC_FOG_FLAG_DISTANT_HEIGHT_FOG,
    VOLUMETRIC_FOG_FLAG_ENABLED, VOLUMETRIC_FOG_FLAG_USE_CSM, VOLUMETRIC_FOG_FLAG_USE_NOISE,
    VOLUMETRIC_FOG_INJECT_WORKGROUP_SIZE, VOLUMETRIC_FOG_INTEGRATE_WORKGROUP_SIZE,
    VOLUMETRIC_FOG_INVALID_HANDLE, VOLUMETRIC_FOG_NOISE_BYTES, VOLUMETRIC_FOG_NOISE_DIM,
    VOLUMETRIC_FOG_VOLUME_COUNT, VolumetricFogCompositePushConstants, VolumetricFogConfig,
    VolumetricFogDispatchPC, VolumetricFogInjectPushConstants, VolumetricFogInputs,
    VolumetricFogIntegratePushConstants, VolumetricFogOutputs, VolumetricFogPart,
    VolumetricFogTier, VolumetricFogUniform, apply_volumetric_fog_additive_cpu,
    apply_volumetric_fog_cpu, apply_volumetric_fog_forward_cpu,
    apply_volumetric_fog_premultiplied_cpu, apply_volumetric_fog_stylized_cpu,
    eval_distant_height_fog_for_mode_cpu, eval_sky_horizon_fog_for_mode_cpu,
    volumetric_fog_depth_to_slice_index_cpu, volumetric_fog_depth_to_slice_w_cpu,
    volumetric_fog_halton_3d_cpu, volumetric_fog_halton_cpu, volumetric_fog_henyey_greenstein_cpu,
    volumetric_fog_integrate_slice_cpu, volumetric_fog_slice_index_to_depth_cpu,
    volumetric_fog_slice_w_to_depth_cpu,
};

#[must_use]
pub fn standard_pbr_vertex_layout() -> VertexInputLayout {
    VertexInputLayout {
        bindings: vec![VertexBindingDesc {
            binding: 0,
            stride: size_of::<PbrVertex>() as u32,
            per_instance: false,
        }],
        attributes: vec![
            VertexAttributeDesc {
                location: 0,
                binding: 0,
                offset: offset_of!(PbrVertex, position) as u32,
                format: VertexAttributeFormat::Float3,
            },
            VertexAttributeDesc {
                location: 1,
                binding: 0,
                offset: offset_of!(PbrVertex, normal) as u32,
                format: VertexAttributeFormat::Float3,
            },
        ],
    }
}

#[must_use]
pub(crate) fn position_only_pbr_vertex_layout() -> VertexInputLayout {
    VertexInputLayout {
        bindings: vec![VertexBindingDesc {
            binding: 0,
            stride: size_of::<PbrVertex>() as u32,
            per_instance: false,
        }],
        attributes: vec![VertexAttributeDesc {
            location: 0,
            binding: 0,
            offset: offset_of!(PbrVertex, position) as u32,
            format: VertexAttributeFormat::Float3,
        }],
    }
}
