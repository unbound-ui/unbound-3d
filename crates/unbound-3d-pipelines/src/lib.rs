pub mod capture;
pub mod hdri;
pub mod headless;
pub mod ibl;
pub mod ibl_bake;
pub mod light_culling;
pub mod material;
pub mod mixed_style;
mod mixed_style_spv;
pub mod passes;
mod pipeline;
pub mod reflection_probe;
pub mod renderer;
pub mod sh9;
pub mod sh9_bake;
pub mod shadow_cascades;
pub mod strategy;

pub use capture::{
    CaptureChannelStats, IntermediateCaptureInspector, PassCaptureRequestSet,
    compute_rgba8_channel_stats,
};
pub use hdri::{
    HdriFormat, HdriImage, MAX_HDRI_HEIGHT, MAX_HDRI_WIDTH, decode_exr_bytes, decode_hdr_bytes,
    decode_hdri_bytes, detect_hdri_format, encode_exr_f16_bytes, encode_hdr_bytes,
};
pub use headless::{HeadlessPbrRenderer, HeadlessRenderer};
pub use ibl::{ProceduralIblResources, SkyIblParams, f32_to_f16};
pub use ibl_bake::{
    BakedIblEnvironment, DEFAULT_MAX_PREFILTER_LOD, EnvironmentConstants, GiProbeBindings,
    IblBakeConfig, IblRuntime, synthesize_sky_hdri, synthesize_studio_hdri,
};
pub use light_culling::{
    CulledLight, DEFAULT_MAX_DIRECTIONAL_LIGHTS, DEFAULT_MAX_LOCAL_LIGHTS,
    DEFAULT_MAX_TOTAL_LIGHTS, GpuLightPackStats, LightCullingConfig, LightCullingPipeline,
    LightCullingStats, LightInput, LightKind, pack_gpu_light_buffer_from_culled,
};
pub use material::{PbrMaterialHandle, PbrMaterialTextureFlags};
pub use mixed_style::{
    DEFAULT_MIXED_PBR_LAYER, DEFAULT_MIXED_TOON_LAYER, MIXED_HDR_COLOR_CANVAS_NAME,
    MIXED_HDR_OUTLINE_PASS_NAME, MIXED_HDR_PBR_PASS_NAME, MIXED_HDR_TOON_PASS_NAME,
    MIXED_STYLE_STRATEGY_NAME, MixedStyleConfig, MixedStyleFrameTopology, MixedStyleLayerConfig,
    MixedStylePassCounts, MixedStylePbrSettings, MixedStyleStrategy, ToonLayerOverride,
};
pub use passes::csm_shadow::{CsmAtlasTile, CsmPcfKernel, CsmShadowUniform};
pub use passes::ddgi::{
    DDGI_IRRADIANCE_BINDING_FLAG_HAS_PROBE_META,
    DDGI_IRRADIANCE_BINDING_FLAG_PROBE_RELOCATION_ENABLED, DdgiIrradianceVolumeBinding,
    DdgiProbeRelocationConfig, DdgiProbeStateSummary, GpuDdgiIrradianceBinding,
};
pub use passes::hiz_occlusion_cull::{
    DrawIndexedIndirectCommand, GpuMdiBatchCounters, GpuMdiVisibleInstanceMeta, MdiBatchMeta,
    MdiCompactionBufferSet, MdiCompactionParamsGpu, MdiCompactionPlan, MdiCpuCompactionBatch,
    MdiCpuCompactionResult, build_mdi_compaction_plan, evaluate_mdi_compaction_cpu,
};
pub use passes::main_pbr_mdi::{
    BINDLESS_PBR_MAT_FLAG_ALPHA_MASK, BINDLESS_PBR_MAT_FLAG_DOUBLE_SIDED,
    BINDLESS_PBR_MAT_FLAG_UNLIT, BindlessPbrFrameGlobalsGpu, BindlessPbrMaterialGpu,
    INVALID_MAIN_PBR_MDI_HANDLE, MainPbrMdiBindings, MainPbrMdiConfig, MainPbrMdiOutputs,
    MainPbrMdiPart, MainPbrMdiPushConstants, MainPbrMdiTarget, main_pbr_mdi_vertex_layout,
    pbr_bindless_mdi_frag_spv, pbr_bindless_mdi_vert_spv,
};
pub use passes::sky_atmosphere::{
    SkyAtmosphereCouplingParams, evaluate_sky_coupling, evaluate_sky_transmittance,
};
pub use passes::visibility_buffer::{
    CLUSTER_CULL_WORKGROUP_SIZE, CLUSTER_TASK_FLAG_DISABLE_BACKFACE_CULL, ClusterCullPart,
    ClusterCullPushConstants, DecodedVisbufId, GpuClusterCullCounters, GpuClusterCullParams,
    GpuClusterCullTask, GpuVisibleClusterMeta, INVALID_VISBUF_HANDLE, PASS_NAME_CLUSTER_CULL,
    PASS_NAME_VISBUF_SHADE, PASS_NAME_VISBUF_WRITE, VISBUF_CLUSTER_ID_MASK, VISBUF_INDEX_TRI_MASK,
    VISBUF_INDEX_TRI_SHIFT, VISBUF_INDEX_VERTEX_MASK, VISBUF_INSTANCE_ID_MASK,
    VISBUF_MATERIAL_SLOT_MASK, VISBUF_MAX_TRIANGLES_PER_MESHLET, VISBUF_PRIMITIVE_ID_MASK,
    VISBUF_SHADE_WORKGROUP_SIZE, VISBUF_VALID_BIT, VisbufShadePushConstants,
    VisbufWritePushConstants, VisibilityBufferBindings, VisibilityBufferConfig,
    VisibilityBufferOutputs, VisibilityBufferPart, VisibilityBufferPlanIds,
    cluster_cull_comp_spv, extract_frustum_planes_from_view_proj, pack_meshlet_draw_indices,
    pack_visbuf_id, unpack_visbuf_id, visbuf_shade_comp_spv, visbuf_write_frag_spv,
    visbuf_write_vert_spv,
};
pub use passes::volumetric_cloud::{
    VolumetricCloudShadowBindlessHandles, VolumetricCloudShadowConfig,
    VolumetricCloudShadowOutputs, VolumetricCloudShadowProjection,
    VolumetricCloudShadowPushConstants, VolumetricCloudShadowUniform,
};
pub use passes::volumetric_fog::{
    VOLUMETRIC_FOG_DEFAULT_GI_INDIRECT_WEIGHT, VOLUMETRIC_FOG_FLAG_USE_DDGI,
    VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT, VolumetricFogDdgiCouplingUniform,
    volumetric_fog_ddgi_inscatter_cpu,
};
pub use passes::{
    AntiAliasingOutputs, AntiAliasingPart, AntiAliasingPassConfig, BloomTonemapConfig,
    BloomTonemapOutputs, BloomTonemapPart, CsmCascadeInfo, CsmCascadePlan, CsmShadowConfig,
    CsmShadowOutputs, CsmShadowPart, DEFAULT_FXAA_EDGE_THRESHOLD, DEFAULT_SMAA_MAX_SEARCH_STEPS,
    DEFAULT_TAA_CLAMP_MAX_LUMA, DEFAULT_TAA_HISTORY_BLEND_MAX, DEFAULT_TAA_HISTORY_MIP_LEVELS,
    DEFAULT_TAA_VARIANCE_CLIP_GAMMA, DepthNormalPrepassConfig, DepthNormalPrepassOutputs,
    DepthNormalPrepassPart, DynamicMotionDraw, GtaoCameraParams, GtaoOutputs, GtaoPart,
    GtaoPassConfig, HEIGHT_FOG_SKY_DEPTH_THRESHOLD, HeightFogEvalCpu, HeightFogOutputs,
    HeightFogPart, HeightFogPassConfig, HeightFogUniform, MAX_SMAA_SEARCH_STEPS,
    MAX_TAA_HISTORY_MIP_LEVELS, MAX_TAA_VARIANCE_CLIP_GAMMA, MIN_TAA_VARIANCE_CLIP_GAMMA,
    MotionVectorDynamicInstanceGpu, MotionVectorsConfig, MotionVectorsFrameParams,
    MotionVectorsOutputs, MotionVectorsPart, SceneSnapshotConfig, SceneSnapshotOutputs,
    SceneSnapshotPart, SkyAtmosphereConfig, SkyAtmosphereOutputs, SkyAtmospherePart,
    TaaCameraMatrices, TaaFrameParams, TaaJitterPeriod, TaaOutputs, TaaPart, TaaPassConfig,
    TaaTemporalState, TransparentDrawInput, TransparentHeightFogHook, TransparentRefractionConfig,
    TransparentRefractionMaterialParams, TransparentRefractionOutputs, TransparentRefractionPart,
    TransparentRefractionPushConstants, apply_height_fog_cpu, apply_ndc_jitter,
    compute_csm_cascades, compute_history_mip_extents, compute_motion_vector_cpu,
    eval_fog_inscattering_color_cpu, eval_height_fog_cpu, eval_sky_horizon_fog_cpu,
    evaluate_sky_radiance, halton_jitter_ndc, halton_jitter_pixels, halton_radical_inverse,
    pack_dynamic_motion_instances, standard_pbr_vertex_layout, transparent_pbr_vertex_layout,
};
pub use pipeline::{PbrPipelineKey, PbrPipelineVariant, resolve_pbr_pipeline_key};
pub use renderer::{
    FrameUniform, HelperLinesKey, MaterialUniform, PbrExecutionBackend, PbrPushConstants,
    PbrRenderer, RenderPassInput, TonemapPushConstants, build_main_viewport_and_scissor,
    build_standard_viewport_and_scissor, compute_light_view_proj, compute_shadow_normal_bias,
    resolve_hdr_extent, sanitize_clear_color,
};
pub use sh9::GpuSh9Probe;
pub use shadow_cascades::vsm::{
    self, PASS_NAME_VSM_MARK_PAGES, PASS_NAME_VSM_PAGE_ALLOC, PASS_NAME_VSM_RASTER,
    VSM_MAX_ATLAS_EXTENT, VSM_MAX_LAYERS, VSM_MAX_PAGE_TABLE_DIM, VSM_MAX_POOL_AXIS_PAGES,
    VsmClipmapLevel, VsmDirtyPageTask, VsmError, VsmFrameInput, VsmFrameStats, VsmGeometryInput,
    VsmLocalLightView, VsmPageEntry, VsmPageTableConfig, VsmPart, VsmPhysicalPagePool, VsmPlanIds,
};
pub use shadow_cascades::{
    CsmCameraInput, CsmCascadeSet, CsmConfig, MAX_SHADOW_CASCADES, ShadowCascade,
    compute_practical_splits,
};
pub use strategy::{
    DEFAULT_PBR_STRATEGY_NAME, DefaultPbrConfig, DefaultPbrStrategy, PbrGeometryPath,
    PbrShadowPath, R5AssemblyConfig, R5ComputeVfxRuntime, R5DdgiRuntime, R5HiZCullRuntime,
    R5VolumetricCloudRuntime, R5VolumetricFogRuntime, R6HiZMdiRuntime,
    R6VolumetricCloudShadowRuntime,
};
pub use unbound_3d_core::{
    GpuDirectionalLight, GpuLightBuffer, GpuLightBufferHeader, GpuPointLight, GpuSpotLight,
    LightValidationError, MAX_GPU_DIRECTIONAL_LIGHTS, MAX_GPU_POINT_LIGHTS, MAX_GPU_SPOT_LIGHTS,
    PointLightDesc, SpotLightDesc,
};
