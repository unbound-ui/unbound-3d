//! `unbound-3d-render`：基于 Vulkan 1.3（Dynamic Rendering + Synchronization2）的 PBR 渲染内核。
//!
//! 同时支持两种运行形态：
//! - 通过 [`DeviceContext`] + [`PbrRenderer`] 嵌入外部宿主渲染管线（零冗余桥梁）；
//! - 通过 [`HeadlessRenderer`] 独立创建无头 Vulkan 1.3 设备执行离屏像素回归测试。

pub mod bindless;
pub mod contract;
pub mod diagnostics;
pub mod error;
pub mod headless;
pub mod helpers;
pub mod ibl;
pub mod instancing;
pub mod math;
pub mod mesh_gpu;
mod pipeline;
pub mod render_graph;
pub mod renderer;
pub mod skinning;
pub mod texture;
pub mod vk_helpers;

pub use bindless::{
    BINDLESS_MATERIALS_BINDING, BINDLESS_SAMPLERS_BINDING, BINDLESS_SET_INDEX,
    BINDLESS_STORAGE_BUFFERS_BINDING, BINDLESS_TEXTURES_BINDING, BindlessDeviceCapabilities,
    BindlessPoolConfig, BindlessPoolStats, BindlessReclaimStats, BindlessSamplerDesc,
    MATERIAL_SLOT_ALIGNMENT, VulkanBindlessPool, probe_bindless_capabilities,
    query_bindless_support, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};
pub use contract::{
    BindlessBufferHandle, BindlessHandleKind, BindlessResourcePool, BindlessSamplerHandle,
    BindlessTextureHandle, BlendFactor, BlendOp, BlendState, CanvasDesc, CanvasDimension,
    CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage, ColorAttachmentDesc,
    ColorWriteMask, CompareOp, ComputePipelineDesc, DepthState, DepthStencilAttachmentDesc,
    DispatchComputeCommand, DrawCommand, DrawPrimitive, FrameGeneration, GraphicsPipelineDesc,
    LoadOp, MaterialHandle, OutputColorContract, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology, RenderLayerMask,
    RenderStrategy, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineCacheKey,
    ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilFaceState,
    StencilOp, StencilState, StoreOp, StrategyFrameInput, StrategyFramePlan, VertexAttributeDesc,
    VertexAttributeFormat, VertexBindingDesc, VertexInputLayout,
};
pub use diagnostics::{
    CullingDiagnostics, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
    RenderResourceDiagnostics,
};
pub use error::{RenderError, RenderResult};
pub use headless::HeadlessRenderer;
pub use helpers::{GroundGridConfig, LineVertex, UpAxis};
pub use ibl::{ProceduralIblResources, f32_to_f16};
pub use instancing::{
    GpuInstanceData, InstanceBatch, InstanceSortKey, MeshId, ResolvedInstance, SceneInstance,
    build_scene_bvh, cull_and_batch_view,
};
pub use math::{
    Mat4Array, camera_view_and_proj_glam, camera_view_proj_glam, look_at_rh_glam,
    orthographic_rh_zo_glam, orthographic_rh_zo_reverse_z_glam, perspective_rh_zo_glam,
    perspective_rh_zo_reverse_z_glam, viewport_aspect,
};
pub use mesh_gpu::{DEFAULT_VBO_RING_LEN, GpuMesh, compute_submesh_draw_order};
pub use pipeline::{PbrPipelineKey, PbrPipelineVariant, resolve_pbr_pipeline_key};
pub use render_graph::{
    CompiledRenderGraph, PassBuilder, PassExecutionStats, PassId, PlannedBarrier,
    RenderGraphBuilder, RenderGraphError, ResourceId, ResourceState,
};
pub use renderer::{
    FrameUniform, HelperLinesKey, MaterialUniform, PbrPushConstants, PbrRenderer, RenderPassInput,
    TonemapPushConstants, build_main_viewport_and_scissor, build_standard_viewport_and_scissor,
    compute_light_view_proj, compute_shadow_normal_bias, resolve_hdr_extent, sanitize_clear_color,
};
pub use skinning::{DEFAULT_SKIN_RING_LEN, SkinningPalettePool, skin_vertex_input_descriptions};
pub use texture::{TextureRgba8, TextureStore};
pub use vk_helpers::{DeviceContext, ImageBarrierDesc, resolve_msaa_sample_count};
