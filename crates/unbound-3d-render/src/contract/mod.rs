//! 无上限渲染底座公开契约骨架（ADR-0003）。
//!
//! 统一冻结并导出：
//! - Bindless 资源句柄与帧世代（[`bindless`]）；
//! - `ShaderPipeline`（Graphics / Compute PSO）描述符与确定性缓存键（[`shader_pipeline`]）；
//! - 画布（Render Target / History Buffer）、Pass 描述符与灵活绘制原语（[`pass_desc`]）；
//! - 可替换整帧渲染策略 [`RenderStrategy`] 与单帧声明式构图计划（[`strategy`]）。
//!
//! 本模块严格遵循两项硬红线：
//! 1. 不包含任何 PBR 专属特权类型；
//! 2. 不泄漏任何裸 `ash::vk::*` 内部句柄。

pub mod bindless;
pub mod pass_desc;
pub mod shader_pipeline;
pub mod strategy;

pub use bindless::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessHandleKind, BindlessResourcePool,
    BindlessSamplerHandle, BindlessTextureHandle, FrameGeneration, MaterialHandle, RenderLayerMask,
};
pub use pass_desc::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, DispatchComputeCommand, DrawCommand,
    DrawPrimitive, DrawSortMode, HistoryResetReason, LoadOp, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, StoreOp, full_mip_chain_levels,
};
pub use shader_pipeline::{
    BlendFactor, BlendOp, BlendState, ColorWriteMask, CompareOp, ComputePipelineDesc, DepthState,
    GraphicsPipelineDesc, PolygonMode, PrimitiveTopology, ShaderBindingDesc, ShaderBindingKind,
    ShaderModuleDesc, ShaderPipelineCacheKey, ShaderPipelineDesc, ShaderPipelineHandle,
    ShaderReflectionDesc, ShaderStage, StencilFaceState, StencilOp, StencilState,
    VertexAttributeDesc, VertexAttributeFormat, VertexBindingDesc, VertexInputLayout,
};
pub use strategy::{OutputColorContract, RenderStrategy, StrategyFrameInput, StrategyFramePlan};
