//! `unbound-3d-render`：基于 Vulkan 1.3（Dynamic Rendering + Synchronization2）的 PBR 渲染内核。
//!
//! 同时支持两种运行形态：
//! - 通过 [`DeviceContext`] + [`PbrRenderer`] 嵌入外部宿主渲染管线（零冗余桥梁）；
//! - 通过 [`HeadlessRenderer`] 独立创建无头 Vulkan 1.3 设备执行离屏像素回归测试。

pub mod bindless;
pub mod contract;
pub mod diagnostics;
pub mod draw_primitives;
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
pub mod shader_pipeline;
pub mod shader_toolchain;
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
pub use draw_primitives::{
    DrawExecutionStats, DrawResourceResolver, FilteredDrawBatch, FilteredInstancePlan,
    FilteredInstanceSource, MeshDrawBinding, RenderableInstanceEntry, SimpleDrawResourceTable,
    filter_and_batch_by_layer, filter_scene_instances_by_layer, record_dispatch_compute,
    record_draw_command, record_draw_primitive, validate_indirect_draw_params,
    validate_push_constant_slice,
};
pub use error::{RenderError, RenderResult};
pub use headless::HeadlessRenderer;
pub use helpers::{GroundGridConfig, LineVertex, UpAxis};
pub use ibl::{ProceduralIblResources, f32_to_f16};
pub use instancing::{
    GpuInstanceData, InstanceBatch, InstanceSortKey, MeshId, ResolvedInstance, SceneInstance,
    build_scene_bvh, cull_and_batch_view, cull_and_batch_view_with_layer_mask,
};
pub use math::{
    Mat4Array, camera_view_and_proj_glam, camera_view_proj_glam, look_at_rh_glam,
    orthographic_rh_zo_glam, orthographic_rh_zo_reverse_z_glam, perspective_rh_zo_glam,
    perspective_rh_zo_reverse_z_glam, viewport_aspect,
};
pub use mesh_gpu::{DEFAULT_VBO_RING_LEN, GpuMesh, compute_submesh_draw_order};
pub use pipeline::{PbrPipelineKey, PbrPipelineVariant, resolve_pbr_pipeline_key};
pub use render_graph::{
    CanvasPool, CanvasResourceSpec, CapturedCanvas, CapturedCanvasSummary, CapturedFrameReport,
    CapturedFrameSummary, CompiledRenderGraph, OffscreenGraphSession, PassBuilder,
    PassCaptureTarget, PassExecutionContext, PassExecutionStats, PassId, PendingCaptureReadback,
    PlannedBarrier, RenderGraphBuilder, RenderGraphError, RenderGraphExecutor, ResolvedCanvas,
    ResourceId, ResourceState, TransientSlotKey, canvas_capture_format_info, canvas_format_aspect,
    canvas_msaa_to_vk, canvas_usage_to_vk,
};
pub use renderer::{
    FrameUniform, HelperLinesKey, MaterialUniform, PbrPushConstants, PbrRenderer, RenderPassInput,
    TonemapPushConstants, build_main_viewport_and_scissor, build_standard_viewport_and_scissor,
    compute_light_view_proj, compute_shadow_normal_bias, resolve_hdr_extent, sanitize_clear_color,
};
pub use shader_pipeline::{
    CompiledPipelineInfo, SPIRV_MAGIC_NUMBER, ShaderPipelineCache, ShaderPipelineCacheStats,
    blend_factor_to_vk, blend_op_to_vk, blend_state_to_vk, build_pipeline_layout,
    canvas_format_to_vk, color_write_mask_to_vk, compare_op_to_vk, cull_mode_to_vk,
    depth_stencil_state_to_vk, front_face_to_vk, msaa_samples_to_vk, polygon_mode_to_vk,
    primitive_topology_to_vk, shader_binding_kind_to_vk, shader_stage_to_vk, stencil_face_to_vk,
    stencil_op_to_vk, validate_compute_pipeline_runtime_invariants,
    validate_graphics_pipeline_runtime_invariants, vertex_attribute_format_to_vk,
    vertex_input_layout_to_vk,
};
pub use shader_toolchain::{
    DiagnosticSeverity, SPIRV_MIN_WORD_COUNT, ShaderDiagnostic, ShaderHotReloader,
    ShaderReloadEvent, ShaderReloadPolicy, ShaderToolchainError, ShaderWatchSpec,
    SlangOptimizationLevel, SlangcCompileRequest, SlangcCompiledArtifact, SlangcToolchain,
    builtin_slang_module_root, load_reflection_desc_from_file, load_spirv_module_from_bytes,
    load_spirv_module_from_files, parse_slang_reflection_json, parse_slangc_diagnostics,
    save_reflection_desc_to_file, spirv_bytes_to_words, spirv_words_to_bytes, stage_mask_for,
    stage_to_slang_name, validate_spirv_words,
};
pub use skinning::{DEFAULT_SKIN_RING_LEN, SkinningPalettePool, skin_vertex_input_descriptions};
pub use texture::{TextureRgba8, TextureStore};
pub use vk_helpers::{DeviceContext, ImageBarrierDesc, resolve_msaa_sample_count};
