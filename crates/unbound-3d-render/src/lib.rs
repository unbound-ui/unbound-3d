pub mod batching;
pub mod bindless;
pub mod contract;
pub mod debug_draw;
pub mod diagnostics;
pub mod draw_primitives;
pub mod error;
pub mod frame_ring;
pub mod headless;
pub mod helpers;
pub mod instancing;
pub mod material;
pub mod math;
pub mod mesh_gpu;
pub mod offscreen_qa;
pub mod render_graph;
pub mod sh9;
pub mod shader_pipeline;
pub mod shader_toolchain;
pub mod skinning;
pub mod texture;
pub mod vk_helpers;
#[cfg(any(test, feature = "vvl-test-support"))]
pub mod vvl_test_support;

pub use batching::{
    BatchPipelineStats, DrawSortKey, InstancedDrawBatch, MAX_LOD_LEVELS, RenderBatchPipeline,
    RenderPassBucket, RenderableInstanceInput, SortedDrawItem,
};
pub use bindless::{
    BINDLESS_CUBEMAPS_BINDING, BINDLESS_MATERIALS_BINDING, BINDLESS_SAMPLERS_BINDING,
    BINDLESS_SET_INDEX, BINDLESS_STORAGE_BUFFERS_BINDING, BINDLESS_STORAGE_IMAGES_2D_BINDING,
    BINDLESS_STORAGE_IMAGES_3D_BINDING, BINDLESS_TEXTURES_3D_BINDING, BINDLESS_TEXTURES_BINDING,
    BindlessDeviceCapabilities, BindlessPoolConfig, BindlessPoolStats, BindlessReclaimStats,
    BindlessSamplerDesc, BindlessTextureUploadDesc, MATERIAL_SLOT_ALIGNMENT,
    RECOMMENDED_MIN_SAMPLED_IMAGES, VulkanBindlessPool, probe_bindless_capabilities,
    query_bindless_support, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};
pub use contract::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessHandleKind, BindlessResourcePool,
    BindlessSamplerHandle, BindlessStorageImage2dHandle, BindlessStorageImage3dHandle,
    BindlessTexture3dHandle, BindlessTextureHandle, BlendFactor, BlendOp, BlendState, CanvasDesc,
    CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, ColorWriteMask, CompareOp, ComputePipelineDesc, DepthState,
    DepthStencilAttachmentDesc, DispatchComputeCommand, DispatchComputeIndirectCommand,
    DrawCommand, DrawPrimitive, DrawSortMode, FrameGeneration, GraphicsPipelineDesc,
    HistoryResetReason, LoadOp, MaterialHandle, OutputColorContract, PassBufferAccess,
    PassBufferBinding, PassCommand, PassDesc, PassKind, PassQueueHint, PassQueueHintOverride,
    PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology, RenderLayerMask,
    RenderStrategy, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineCacheKey,
    ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilFaceState,
    StencilOp, StencilState, StoreOp, StrategyFrameInput, StrategyFramePlan, VertexAttributeDesc,
    VertexAttributeFormat, VertexBindingDesc, VertexInputLayout, full_mip_chain_levels,
};
pub use debug_draw::{DEFAULT_DEBUG_LAYER, DebugWireframeQueue};
pub use diagnostics::{
    CullingDiagnostics, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
    RenderResourceDiagnostics,
};
pub use draw_primitives::{
    DrawExecutionStats, DrawResourceResolver, FilteredDrawBatch, FilteredInstancePlan,
    FilteredInstanceSource, MeshDrawBinding, RenderableInstanceEntry, SimpleDrawResourceTable,
    SortedInstanceMetadata, filter_and_batch_by_layer, filter_and_sort_instances,
    filter_scene_instances_by_layer, record_dispatch_compute, record_dispatch_compute_indirect,
    record_draw_command, record_draw_primitive, validate_indirect_draw_params,
    validate_push_constant_slice,
};
pub use error::{RenderError, RenderResult};
pub use frame_ring::{
    DEFAULT_FRAMES_IN_FLIGHT, DeferredResourceRetireQueue, FrameInFlightConfig, FrameInFlightRing,
    FrameSlotTicket, MAX_FRAMES_IN_FLIGHT, MIN_FRAMES_IN_FLIGHT, StagingAllocation,
    StagingRingAllocator,
};
pub use headless::HeadlessDevice;
pub use helpers::{GroundGridConfig, LineVertex, UpAxis};
pub use instancing::{
    GpuInstanceData, InstanceBatch, InstanceSortKey, MeshId, ResolvedInstance, SceneInstance,
    build_scene_bvh, cull_and_batch_view, cull_and_batch_view_with_layer_mask,
};
pub use material::{
    MAT_EXT_BLOCK_NONE, MAT_FLAG_ANISOTROPY, MAT_FLAG_CLEARCOAT, MAT_FLAG_RECEIVE_DECALS,
    MAT_FLAG_SUBSURFACE, MAT_FLAG_TRANSMISSION_INLINE, MAT_FLAGS_PBR_EXT_MASK, MAT_TEX_HANDLE_NONE,
    PbrMaterialSlot,
};
pub use math::{
    CAMERA_HISTORY_VALID, CameraUniform, Mat4Array, camera_projection, camera_view_and_proj,
    camera_view_and_proj_glam, camera_view_and_projection, camera_view_proj_glam,
    canonicalize_mat4, canonicalize_zero, compute_motion_vector, compute_motion_vector_from_clip,
    look_at_rh_glam, ndc_to_uv, orthographic_rh_zo_glam, orthographic_rh_zo_reverse_z_glam,
    perspective_rh_zo_glam, perspective_rh_zo_reverse_z_glam, reconstruct_view_pos,
    reconstruct_world_pos, uv_to_ndc, viewport_aspect, world_to_view_normal,
};
pub use mesh_gpu::{DEFAULT_VBO_RING_LEN, GpuMesh, compute_submesh_draw_order};
pub use offscreen_qa::{
    FrameDiffConfig, FrameDiffReport, KeyframeSampleContract, OffscreenQaError, RgbaFrameBuffer,
    compare_rgba_frames, render_debug_queue_reference_frame, render_wireframe_reference_frame,
};
pub use render_graph::{
    CanvasPool, CanvasResourceSpec, CapturedCanvas, CapturedCanvasSummary, CapturedFrameReport,
    CapturedFrameSummary, CompiledRenderGraph, OffscreenGraphSession, PassBuilder,
    PassCaptureTarget, PassExecutionContext, PassExecutionStats, PassId, PendingCaptureReadback,
    PlannedBarrier, PlannedQfotBarrier, QueueDomain, RenderGraphBuilder, RenderGraphError,
    RenderGraphExecutor, ResolvedCanvas, ResourceId, ResourceState, SegmentedSubmitConfig,
    SegmentedSubmitReport, TransientSlotKey, canvas_capture_format_info, canvas_format_aspect,
    canvas_msaa_to_vk, canvas_usage_to_vk,
};
pub use shader_pipeline::cache_store::{
    PIPELINE_CACHE_FORMAT_VERSION, PIPELINE_CACHE_HEADER_SIZE, PIPELINE_CACHE_MAGIC,
    PipelineCacheHeader, PipelineCacheInvalidateReason, PipelineCacheLoadOutcome,
    PipelineCacheLoadResult, encode_persisted_pipeline_cache, load_pipeline_cache_validated,
    save_pipeline_cache_atomic, validate_persisted_pipeline_cache,
};
pub use shader_pipeline::{
    CompiledPipelineInfo, SPIRV_MAGIC_NUMBER, ShaderPipelineCache, ShaderPipelineCacheStats,
    blend_factor_to_vk, blend_op_to_vk, blend_state_to_vk, build_pipeline_layout, cache_store,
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
pub use vk_helpers::{
    AsyncComputeDiagnostics, BufferBarrierDesc, DdgiBackendDiagnostics, DdgiFallbackReason,
    DdgiTraceBackend, DeviceContext, ImageBarrierDesc, ImageSubresourceBarrierDesc,
    RayQueryCapabilities, cmd_pipeline_buffer_barriers, cmd_transition_image_subresource,
    probe_ray_query_capabilities, resolve_ddgi_trace_backend_from_caps, resolve_msaa_sample_count,
};
