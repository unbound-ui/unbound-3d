//! `unbound-3d-render`：基于 Vulkan 1.3（Dynamic Rendering + Synchronization2）的 PBR 渲染内核。
//!
//! 同时支持两种运行形态：
//! - 通过 [`DeviceContext`] + [`PbrRenderer`] 嵌入外部宿主渲染管线（零冗余桥梁）；
//! - 通过 [`HeadlessRenderer`] 独立创建无头 Vulkan 1.3 设备执行离屏像素回归测试。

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

pub use diagnostics::{
    CullingDiagnostics, RenderDiagnosticsSnapshot, RenderPassDiagnostics, RenderPassStatus,
    RenderResourceDiagnostics,
};
pub use error::{RenderError, RenderResult};
pub use headless::HeadlessRenderer;
pub use helpers::{GroundGridConfig, LineVertex, UpAxis};
pub use ibl::{ProceduralIblResources, f32_to_f16};
pub use instancing::{GpuInstanceData, InstanceBatch, MeshId, SceneInstance};
pub use math::{
    Mat4Array, camera_view_and_proj_glam, camera_view_proj_glam, look_at_rh_glam,
    orthographic_rh_zo_glam, orthographic_rh_zo_reverse_z_glam, perspective_rh_zo_glam,
    perspective_rh_zo_reverse_z_glam, viewport_aspect,
};
pub use mesh_gpu::{DEFAULT_VBO_RING_LEN, GpuMesh};
pub use render_graph::{
    CompiledRenderGraph, PassBuilder, PassExecutionStats, PassId, PlannedBarrier,
    RenderGraphBuilder, RenderGraphError, ResourceId, ResourceState,
};
pub use renderer::{PbrRenderer, RenderPassInput};
pub use skinning::{DEFAULT_SKIN_RING_LEN, SkinningPalettePool, skin_vertex_input_descriptions};
pub use texture::{TextureRgba8, TextureStore};
pub use vk_helpers::{DeviceContext, ImageBarrierDesc};
