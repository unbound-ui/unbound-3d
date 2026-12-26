//! 画风中立、按需插拔的通用 Pass 零件库。
//!
//! 每个零件仅通过 `unbound-3d-render` 公开契约（[`StrategyFramePlan`](unbound_3d_render::StrategyFramePlan)、
//! [`CanvasDesc`](unbound_3d_render::CanvasDesc)、[`ShaderPipelineDesc`](unbound_3d_render::ShaderPipelineDesc)、
//! [`PassDesc`](unbound_3d_render::PassDesc)）向调用方帧计划注入画布、PSO 与 Pass，
//! 外部自定义 `RenderStrategy` 可自由挑选复用而无需整套接入 PBR：
//! - [`DepthNormalPrepassPart`]：Depth + 编码法线预通道；
//! - [`CsmShadowPart`]：CSM 多级联方向光阴影深度通道与纯 CPU 级联视锥分割；
//! - [`GtaoPart`]：复用 DepthNormal 的画风中立 GTAO Compute Pass 与双边降噪；
//! - [`BloomTonemapPart`]：可选 Bloom（亮部提取 + 9-tap 高斯模糊）+ ACES Filmic 色调映射与 sRGB 编码后处理；
//! - [`SkyAtmospherePart`]：物理近似 Rayleigh/Mie 程序化大气天空盒与太阳盘 HDR 背景通道；
//! - [`HeightFogPart`]：HDR 距离/指数高度雾、太阳方向前向散射与天空地平线柔化后处理；
//! - [`AntiAliasingPart`]：LDR 后处理抗锯齿（`Off` / `Fxaa` / `Smaa` / `Taa` 互斥跳过，严禁覆写出口 Alpha）；
//! - [`MotionVectorsPart`]：R4 前置 `Rg16Float` 速度缓冲（全屏深度重投影 + 动态实例覆盖）；
//! - [`TaaPart`]：R4 线性 HDR 空间 TAA 时序抗锯齿、Halton(2,3) 抖动与 5–6 级 `HistoryColorMipGen`。

pub mod anti_aliasing;
pub mod bloom_tonemap;
pub mod csm_shadow;
pub mod depth_normal_prepass;
pub mod gtao;
pub mod height_fog;
pub mod hiz_pyramid;
mod hiz_pyramid_spv;
pub mod motion_vectors;
pub mod reflection_probe;
pub mod scene_snapshot;
mod shaders_spv;
pub mod sky_atmosphere;
pub mod ssr;
mod ssr_spv;
pub mod taa;
mod taa_shaders_spv;
pub mod transparent_refraction;
mod transparent_shaders_spv;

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
pub use depth_normal_prepass::{
    DepthNormalEncoding, DepthNormalPrepassConfig, DepthNormalPrepassOutputs,
    DepthNormalPrepassPart, decode_octahedral_normal, encode_octahedral_normal,
    pack_surface_shading_flags, unpack_surface_shading_flags,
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
pub use hiz_pyramid::{
    HIZ_WORKGROUP_SIZE, HiZPyramidConfig, HiZPyramidOutputs, HiZPyramidPart,
    compute_hiz_full_mip_levels, compute_hiz_mip_extents, downsample_hiz_min_cpu,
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

/// 构造标准 [`PbrVertex`]（64 字节步长，`location 0 = position`，`location 1 = normal`）的顶点输入布局，
/// 供通用几何 Pass 零件复用。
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

/// 构造仅读取顶点位置（`location 0 = position`）的最小顶点输入布局，供纯深度/阴影 Pass 复用。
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
