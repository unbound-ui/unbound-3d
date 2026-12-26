//! `unbound-3d-pipelines`：ADR-0003 `5+1` 拓扑下的平权官方渲染策略、PBR 管线与可插拔通用 Pass 零件库。
//!
//! 本 crate 严格仅依赖 `unbound-3d-render` 的公开 API（严禁任何私有 Vulkan 后门访问），
//! 由 Rust 编译器物理保证官方 [`DefaultPbrStrategy`]、通用 Pass 零件与外部自定义风格化方案 100% 平权：
//! - [`DefaultPbrStrategy`]：官方前向 PBR 渲染策略（支持 `Preview`/`Studio`/`Ultra` 与 12 种 `DebugShadingMode`）；
//! - [`PbrMaterialHandle`]：`PbrMaterial` 在通用 [`unbound_3d_core::MaterialHandle`] 之上的强类型封装；
//! - [`PbrRenderer`] 与 [`HeadlessPbrRenderer`]：完整前向 PBR + 阴影 + 程序化 IBL + ACES Tonemap 执行器；
//! - [`ProceduralIblResources`]：程序化棚拍 Split-Sum BRDF LUT 与预滤波环境 Cubemap；
//! - [`passes`] 与 [`capture`]：画风中立的可插拔通用 Pass 零件库与中间 Pass 抓图检视封装。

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
    BakedIblEnvironment, DEFAULT_MAX_PREFILTER_LOD, EnvironmentConstants, IblBakeConfig,
    IblRuntime, synthesize_sky_hdri, synthesize_studio_hdri,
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
    FrameUniform, HelperLinesKey, MaterialUniform, PbrPushConstants, PbrRenderer, RenderPassInput,
    TonemapPushConstants, build_main_viewport_and_scissor, build_standard_viewport_and_scissor,
    compute_light_view_proj, compute_shadow_normal_bias, resolve_hdr_extent, sanitize_clear_color,
};
pub use sh9::GpuSh9Probe;
pub use shadow_cascades::{
    CsmCameraInput, CsmCascadeSet, CsmConfig, MAX_SHADOW_CASCADES, ShadowCascade,
    compute_practical_splits,
};
pub use strategy::{DEFAULT_PBR_STRATEGY_NAME, DefaultPbrConfig, DefaultPbrStrategy};
pub use unbound_3d_core::{
    GpuDirectionalLight, GpuLightBuffer, GpuLightBufferHeader, GpuPointLight, GpuSpotLight,
    LightValidationError, MAX_GPU_DIRECTIONAL_LIGHTS, MAX_GPU_POINT_LIGHTS, MAX_GPU_SPOT_LIGHTS,
    PointLightDesc, SpotLightDesc,
};
