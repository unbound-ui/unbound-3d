//! `unbound-3d-pipelines`：平权官方管线与画风中立的可插拔通用 Pass 零件库（ADR-0003）。
//!
//! 本 crate 严格遵循官方平权红线：
//! - 零 `ash` 依赖、零裸 Vulkan 内部句柄访问；
//! - 所有通用 Pass 零件与中间 Pass 抓图封装均 100% 通过 `unbound-3d-render` 公开原语实现；
//! - 外部自定义 [`RenderStrategy`](unbound_3d_render::RenderStrategy) 可按需挑选单个或多个 Pass 零件组合，无需整套接入 PBR。

pub mod capture;
pub mod passes;

pub use capture::{
    CaptureChannelStats, IntermediateCaptureInspector, PassCaptureRequestSet,
    compute_rgba8_channel_stats,
};
pub use passes::{
    BloomTonemapConfig, BloomTonemapOutputs, BloomTonemapPart, CsmCascadeInfo, CsmCascadePlan,
    CsmShadowConfig, CsmShadowOutputs, CsmShadowPart, DepthNormalPrepassConfig,
    DepthNormalPrepassOutputs, DepthNormalPrepassPart, compute_csm_cascades,
    standard_pbr_vertex_layout,
};
