//! 无头 Mesa Lavapipe（`UNBOUND_TEST_GPU=cpu`）端到端测试：
//! 验证完整 Graphics/Compute `ShaderPipeline` 状态翻译与 PSO 缓存，以及灵活绘制原语：
//! - 无顶点全屏三角形（`DrawPrimitive::FullscreenTriangle`）与 PSO 缓存命中/失效；
//! - 自定义 Blend（`ALPHA_BLEND`、`ADDITIVE`、自定义 `ColorWriteMask`）；
//! - 8 位硬件 Stencil 遮罩写入与剔除（`CompareOp::Equal` / `NotEqual` + `D32FloatS8Uint`）；
//! - MRT 双颜色附件输出 + `CullMode` + Reverse-Z `DepthState`；
//! - 64 位 `RenderLayerMask` 分层过滤批量绘制（`DrawPrimitive::FilteredInstances`）；
//! - `DrawPrimitive::VertexPulling`（空顶点布局从 SSBO 拉取顶点）、`Instanced` 与 `Indirect`；
//! - Compute `ShaderPipeline` 编译、缓存与 `record_dispatch_compute` SSBO 回读。

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{CullMode, FrontFace, MaterialHandle, RenderLayerMask};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BlendState, CanvasFormat, ColorWriteMask, CompareOp, ComputePipelineDesc,
    DepthState, DispatchComputeCommand, DrawCommand, DrawPrimitive, GraphicsPipelineDesc,
    HeadlessRenderer, MeshDrawBinding, MeshId, PolygonMode, PrimitiveTopology,
    RenderableInstanceEntry, ShaderModuleDesc, ShaderPipelineCache, ShaderPipelineDesc,
    ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, SimpleDrawResourceTable,
    StencilFaceState, StencilOp, StencilState, VertexAttributeDesc, VertexAttributeFormat,
    VertexBindingDesc, VertexInputLayout, build_pipeline_layout, record_dispatch_compute,
    record_draw_command,
};

// 下方 7 组 SPIR-V 指令字均由 GLSL 450 经 `glslc --target-env=vulkan1.3 -O` 编译并经
// `spirv-val --target-env vulkan1.3` 严格校验，内置零外部编译工具依赖以确保跨平台确定性运行。
const FULLSCREEN_COLOR_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000030, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001f, 0x00000029,
    0x0000002c, 0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00050048, 0x0000001d, 0x00000000,
    0x0000000b, 0x00000000, 0x00050048, 0x0000001d, 0x00000001, 0x0000000b, 0x00000001, 0x00050048,
    0x0000001d, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001d, 0x00000003, 0x0000000b,
    0x00000004, 0x00030047, 0x0000001d, 0x00000002, 0x00040047, 0x00000029, 0x0000001e, 0x00000000,
    0x00050048, 0x0000002a, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000002a, 0x00000002,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001,
    0x00020014, 0x0000000f, 0x0004002b, 0x00000006, 0x00000011, 0x40400000, 0x0004002b, 0x00000006,
    0x00000012, 0xbf800000, 0x0004002b, 0x0000000a, 0x00000015, 0x00000002, 0x00040017, 0x00000019,
    0x00000006, 0x00000004, 0x00040015, 0x0000001a, 0x00000020, 0x00000000, 0x0004002b, 0x0000001a,
    0x0000001b, 0x00000001, 0x0004001c, 0x0000001c, 0x00000006, 0x0000001b, 0x0006001e, 0x0000001d,
    0x00000019, 0x00000006, 0x0000001c, 0x0000001c, 0x00040020, 0x0000001e, 0x00000003, 0x0000001d,
    0x0004003b, 0x0000001e, 0x0000001f, 0x00000003, 0x0004002b, 0x0000000a, 0x00000020, 0x00000000,
    0x0004002b, 0x00000006, 0x00000022, 0x3f000000, 0x0004002b, 0x00000006, 0x00000023, 0x3f800000,
    0x00040020, 0x00000027, 0x00000003, 0x00000019, 0x0004003b, 0x00000027, 0x00000029, 0x00000003,
    0x0003001e, 0x0000002a, 0x00000019, 0x00040020, 0x0000002b, 0x00000009, 0x0000002a, 0x0004003b,
    0x0000002b, 0x0000002c, 0x00000009, 0x00040020, 0x0000002d, 0x00000009, 0x00000019, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000a,
    0x0000000d, 0x0000000c, 0x000500aa, 0x0000000f, 0x00000010, 0x0000000d, 0x0000000e, 0x000600a9,
    0x00000006, 0x00000013, 0x00000010, 0x00000011, 0x00000012, 0x000500aa, 0x0000000f, 0x00000016,
    0x0000000d, 0x00000015, 0x000600a9, 0x00000006, 0x00000017, 0x00000016, 0x00000011, 0x00000012,
    0x00070050, 0x00000019, 0x00000026, 0x00000013, 0x00000017, 0x00000022, 0x00000023, 0x00050041,
    0x00000027, 0x00000028, 0x0000001f, 0x00000020, 0x0003003e, 0x00000028, 0x00000026, 0x00050041,
    0x0000002d, 0x0000002e, 0x0000002c, 0x00000020, 0x0004003d, 0x00000019, 0x0000002f, 0x0000002e,
    0x0003003e, 0x00000029, 0x0000002f, 0x000100fd, 0x00010038,
];

const VERTEX_COLOR_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000b, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000b,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040020, 0x0000000a,
    0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000007, 0x0000000c,
    0x0000000b, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038,
];

const POS2D_PC_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x00000016,
    0x00000027, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b,
    0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003,
    0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x0000000b, 0x00000002,
    0x00040047, 0x00000012, 0x0000001e, 0x00000000, 0x00050048, 0x00000014, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x00000014, 0x00000001, 0x00000023, 0x00000010, 0x00030047, 0x00000014,
    0x00000002, 0x00040047, 0x00000027, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009,
    0x00000001, 0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007,
    0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b,
    0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x00000006, 0x00000002, 0x00040020,
    0x00000011, 0x00000001, 0x00000010, 0x0004003b, 0x00000011, 0x00000012, 0x00000001, 0x0004001e,
    0x00000014, 0x00000007, 0x00000007, 0x00040020, 0x00000015, 0x00000009, 0x00000014, 0x0004003b,
    0x00000015, 0x00000016, 0x00000009, 0x0004002b, 0x0000000e, 0x00000017, 0x00000001, 0x00040020,
    0x00000018, 0x00000009, 0x00000007, 0x0004002b, 0x00000008, 0x0000001d, 0x00000002, 0x00040020,
    0x0000001e, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000021, 0x3f800000, 0x00040020,
    0x00000025, 0x00000003, 0x00000007, 0x0004003b, 0x00000025, 0x00000027, 0x00000003, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000010,
    0x00000013, 0x00000012, 0x00050041, 0x00000018, 0x00000019, 0x00000016, 0x00000017, 0x0004003d,
    0x00000007, 0x0000001a, 0x00000019, 0x0007004f, 0x00000010, 0x0000001b, 0x0000001a, 0x0000001a,
    0x00000000, 0x00000001, 0x00050081, 0x00000010, 0x0000001c, 0x00000013, 0x0000001b, 0x00060041,
    0x0000001e, 0x0000001f, 0x00000016, 0x00000017, 0x0000001d, 0x0004003d, 0x00000006, 0x00000020,
    0x0000001f, 0x00050051, 0x00000006, 0x00000022, 0x0000001c, 0x00000000, 0x00050051, 0x00000006,
    0x00000023, 0x0000001c, 0x00000001, 0x00070050, 0x00000007, 0x00000024, 0x00000022, 0x00000023,
    0x00000020, 0x00000021, 0x00050041, 0x00000025, 0x00000026, 0x0000000d, 0x0000000f, 0x0003003e,
    0x00000026, 0x00000024, 0x00050041, 0x00000018, 0x00000028, 0x00000016, 0x0000000f, 0x0004003d,
    0x00000007, 0x00000029, 0x00000028, 0x0003003e, 0x00000027, 0x00000029, 0x000100fd, 0x00010038,
];

const MRT_TWO_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000016, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00000012,
    0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00050048,
    0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000a, 0x00000001, 0x00000023,
    0x00000010, 0x00030047, 0x0000000a, 0x00000002, 0x00040047, 0x00000012, 0x0000001e, 0x00000001,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007,
    0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0004001e, 0x0000000a, 0x00000007, 0x00000007,
    0x00040020, 0x0000000b, 0x00000009, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009,
    0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000,
    0x00040020, 0x0000000f, 0x00000009, 0x00000007, 0x0004003b, 0x00000008, 0x00000012, 0x00000003,
    0x0004002b, 0x0000000d, 0x00000013, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e,
    0x0004003d, 0x00000007, 0x00000011, 0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x00050041,
    0x0000000f, 0x00000014, 0x0000000c, 0x00000013, 0x0004003d, 0x00000007, 0x00000015, 0x00000014,
    0x0003003e, 0x00000012, 0x00000015, 0x000100fd, 0x00010038,
];

const VERTEX_PULLING_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x0000002c, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000f, 0x00000013, 0x0000001e,
    0x00000024, 0x00050048, 0x0000000b, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000b,
    0x00000001, 0x00000023, 0x00000010, 0x00040047, 0x0000000c, 0x00000006, 0x00000020, 0x00040048,
    0x0000000d, 0x00000000, 0x00000018, 0x00050048, 0x0000000d, 0x00000000, 0x00000023, 0x00000000,
    0x00030047, 0x0000000d, 0x00000002, 0x00040047, 0x0000000f, 0x00000022, 0x00000000, 0x00040047,
    0x0000000f, 0x00000021, 0x00000000, 0x00040047, 0x00000013, 0x0000000b, 0x0000002a, 0x00050048,
    0x0000001c, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000001c, 0x00000001, 0x0000000b,
    0x00000001, 0x00050048, 0x0000001c, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001c,
    0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x0000001c, 0x00000002, 0x00040047, 0x00000024,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x0004001e, 0x00000008,
    0x00000007, 0x00000007, 0x0004001e, 0x0000000b, 0x00000007, 0x00000007, 0x0003001d, 0x0000000c,
    0x0000000b, 0x0003001e, 0x0000000d, 0x0000000c, 0x00040020, 0x0000000e, 0x0000000c, 0x0000000d,
    0x0004003b, 0x0000000e, 0x0000000f, 0x0000000c, 0x00040015, 0x00000010, 0x00000020, 0x00000001,
    0x0004002b, 0x00000010, 0x00000011, 0x00000000, 0x00040020, 0x00000012, 0x00000001, 0x00000010,
    0x0004003b, 0x00000012, 0x00000013, 0x00000001, 0x00040020, 0x00000015, 0x0000000c, 0x0000000b,
    0x00040015, 0x00000019, 0x00000020, 0x00000000, 0x0004002b, 0x00000019, 0x0000001a, 0x00000001,
    0x0004001c, 0x0000001b, 0x00000006, 0x0000001a, 0x0006001e, 0x0000001c, 0x00000007, 0x00000006,
    0x0000001b, 0x0000001b, 0x00040020, 0x0000001d, 0x00000003, 0x0000001c, 0x0004003b, 0x0000001d,
    0x0000001e, 0x00000003, 0x00040020, 0x00000022, 0x00000003, 0x00000007, 0x0004003b, 0x00000022,
    0x00000024, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003d, 0x00000010, 0x00000014, 0x00000013, 0x00060041, 0x00000015, 0x00000016,
    0x0000000f, 0x00000011, 0x00000014, 0x0004003d, 0x0000000b, 0x00000017, 0x00000016, 0x00040190,
    0x00000008, 0x00000018, 0x00000017, 0x00050051, 0x00000007, 0x0000002a, 0x00000018, 0x00000000,
    0x00050051, 0x00000007, 0x0000002b, 0x00000018, 0x00000001, 0x00050041, 0x00000022, 0x00000023,
    0x0000001e, 0x00000011, 0x0003003e, 0x00000023, 0x0000002a, 0x0003003e, 0x00000024, 0x0000002b,
    0x000100fd, 0x00010038,
];

const INSTANCED_POS2D_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000022, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000a000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x00000014,
    0x0000001e, 0x00000020, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x0000000b,
    0x00000002, 0x00040047, 0x00000012, 0x0000001e, 0x00000000, 0x00040047, 0x00000014, 0x0000001e,
    0x00000001, 0x00040047, 0x0000001e, 0x0000001e, 0x00000000, 0x00040047, 0x00000020, 0x0000001e,
    0x00000002, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
    0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020,
    0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a, 0x00000006,
    0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020,
    0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015,
    0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x00040017,
    0x00000010, 0x00000006, 0x00000002, 0x00040020, 0x00000011, 0x00000001, 0x00000010, 0x0004003b,
    0x00000011, 0x00000012, 0x00000001, 0x0004003b, 0x00000011, 0x00000014, 0x00000001, 0x0004002b,
    0x00000006, 0x00000017, 0x3f000000, 0x0004002b, 0x00000006, 0x00000018, 0x3f800000, 0x00040020,
    0x0000001c, 0x00000003, 0x00000007, 0x0004003b, 0x0000001c, 0x0000001e, 0x00000003, 0x00040020,
    0x0000001f, 0x00000001, 0x00000007, 0x0004003b, 0x0000001f, 0x00000020, 0x00000001, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000010,
    0x00000013, 0x00000012, 0x0004003d, 0x00000010, 0x00000015, 0x00000014, 0x00050081, 0x00000010,
    0x00000016, 0x00000013, 0x00000015, 0x00050051, 0x00000006, 0x00000019, 0x00000016, 0x00000000,
    0x00050051, 0x00000006, 0x0000001a, 0x00000016, 0x00000001, 0x00070050, 0x00000007, 0x0000001b,
    0x00000019, 0x0000001a, 0x00000017, 0x00000018, 0x00050041, 0x0000001c, 0x0000001d, 0x0000000d,
    0x0000000f, 0x0003003e, 0x0000001d, 0x0000001b, 0x0004003d, 0x00000007, 0x00000021, 0x00000020,
    0x0003003e, 0x0000001e, 0x00000021, 0x000100fd, 0x00010038,
];

const COMPUTE_WRITE_COMP_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x000d000b, 0x00000023, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000013, 0x00000019,
    0x00060010, 0x00000004, 0x00000011, 0x00000001, 0x00000001, 0x00000001, 0x00040047, 0x0000000b,
    0x0000000b, 0x0000001c, 0x00040047, 0x00000010, 0x00000006, 0x00000004, 0x00050048, 0x00000011,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000011, 0x00000002, 0x00040047, 0x00000013,
    0x00000022, 0x00000000, 0x00040047, 0x00000013, 0x00000021, 0x00000000, 0x00050048, 0x00000017,
    0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000017, 0x00000002, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017,
    0x00000009, 0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b,
    0x0000000a, 0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020,
    0x0000000d, 0x00000001, 0x00000006, 0x0003001d, 0x00000010, 0x00000006, 0x0003001e, 0x00000011,
    0x00000010, 0x00040020, 0x00000012, 0x0000000c, 0x00000011, 0x0004003b, 0x00000012, 0x00000013,
    0x0000000c, 0x00040015, 0x00000014, 0x00000020, 0x00000001, 0x0004002b, 0x00000014, 0x00000015,
    0x00000000, 0x0003001e, 0x00000017, 0x00000006, 0x00040020, 0x00000018, 0x00000009, 0x00000017,
    0x0004003b, 0x00000018, 0x00000019, 0x00000009, 0x00040020, 0x0000001a, 0x00000009, 0x00000006,
    0x0004002b, 0x00000006, 0x0000001e, 0x0000000a, 0x00040020, 0x00000021, 0x0000000c, 0x00000006,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041,
    0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d, 0x00000006, 0x0000000f, 0x0000000e,
    0x00050041, 0x0000001a, 0x0000001b, 0x00000019, 0x00000015, 0x0004003d, 0x00000006, 0x0000001c,
    0x0000001b, 0x00050084, 0x00000006, 0x0000001f, 0x0000000f, 0x0000001e, 0x00050080, 0x00000006,
    0x00000020, 0x0000001c, 0x0000001f, 0x00060041, 0x00000021, 0x00000022, 0x00000013, 0x00000015,
    0x0000000f, 0x0003003e, 0x00000022, 0x00000020, 0x000100fd, 0x00010038,
];

fn spv_module(stage: ShaderStage, words: &[u32], label: &str) -> ShaderModuleDesc {
    ShaderModuleDesc {
        stage,
        entry_point: "main".to_owned(),
        spirv_words: words.to_vec(),
        source_label: label.to_owned(),
        reflection: ShaderReflectionDesc::default(),
    }
}

fn create_color_target(ctx: &DeviceContext, width: u32, height: u32) -> GpuImage {
    GpuImage::new(
        ctx,
        ImageDesc {
            width,
            height,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create color target")
}

fn create_depth_stencil_target(
    ctx: &DeviceContext,
    width: u32,
    height: u32,
    with_stencil: bool,
) -> GpuImage {
    let (format, aspect) = if with_stencil {
        (
            vk::Format::D32_SFLOAT_S8_UINT,
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        )
    } else {
        (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH)
    };
    GpuImage::new(
        ctx,
        ImageDesc {
            width,
            height,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect,
        },
    )
    .expect("create depth/stencil target")
}

fn create_host_buffer(ctx: &DeviceContext, usage: vk::BufferUsageFlags, bytes: &[u8]) -> GpuBuffer {
    let buf = GpuBuffer::new(
        ctx,
        bytes.len().max(16) as vk::DeviceSize,
        usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create host buffer");
    if !bytes.is_empty() {
        buf.write_bytes(&ctx.device, bytes)
            .expect("write host buffer");
    }
    buf
}

fn readback_image_rgba8(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    image: &GpuImage,
) -> Vec<u8> {
    let byte_len = (image.width as usize) * (image.height as usize) * 4;
    let mut readback = GpuBuffer::new(
        ctx,
        byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback buffer");

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: image.width,
                height: image.height,
                depth: 1,
            });
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    })
    .expect("readback submit");

    let pixels = readback
        .read_bytes(&ctx.device, byte_len)
        .expect("readback bytes");
    readback.destroy(&ctx.device);
    pixels
}

fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn set_viewport_scissor(device: &ash::Device, cmd: vk::CommandBuffer, width: u32, height: u32) {
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: width as f32,
        height: height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
    };
    unsafe {
        device.cmd_set_viewport(cmd, 0, &[viewport]);
        device.cmd_set_scissor(cmd, 0, &[scissor]);
    }
}

fn transition_color_to_attachment(device: &ash::Device, cmd: vk::CommandBuffer, image: vk::Image) {
    cmd_transition_image(
        device,
        cmd,
        ImageBarrierDesc {
            image,
            aspect: vk::ImageAspectFlags::COLOR,
            src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
            src_access: vk::AccessFlags2::NONE,
            dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
            dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            mip_levels: 1,
            array_layers: 1,
        },
    );
}

fn fullscreen_pipeline_desc(
    blend: BlendState,
    stencil: StencilState,
    depth_stencil_format: Option<CanvasFormat>,
) -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: spv_module(
            ShaderStage::Vertex,
            FULLSCREEN_COLOR_VERT_SPV,
            "fullscreen_color.vert",
        ),
        fragment_shader: Some(spv_module(
            ShaderStage::Fragment,
            VERTEX_COLOR_FRAG_SPV,
            "vertex_color.frag",
        )),
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: stencil,
        blend_states: vec![blend],
        color_formats: vec![CanvasFormat::Rgba8Unorm],
        depth_stencil_format,
        msaa_samples: 1,
        push_constant_size: 16,
    })
}

#[test]
fn fullscreen_triangle_and_pso_cache_hit_miss_behavior() {
    let renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let ctx = renderer.device_context();
    let pool = renderer.command_pool();
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pso cache");
    let layout = build_pipeline_layout(
        &ctx.device,
        &[],
        16,
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    )
    .expect("create pipeline layout");

    let desc_a = fullscreen_pipeline_desc(BlendState::OPAQUE, StencilState::default(), None);
    let pso_1 = cache
        .get_or_create(ctx, &desc_a, layout)
        .expect("compile fullscreen pso");
    let pso_2 = cache
        .get_or_create(ctx, &desc_a, layout)
        .expect("cache hit fullscreen pso");
    assert_eq!(pso_1.pipeline, pso_2.pipeline);
    assert_eq!(cache.stats().misses, 1);
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().graphics_count, 1);

    // 任意 Blend 状态变动均必须生成独立 PSO。
    let desc_b = fullscreen_pipeline_desc(BlendState::ALPHA_BLEND, StencilState::default(), None);
    let pso_b = cache
        .get_or_create(ctx, &desc_b, layout)
        .expect("compile blend pso");
    assert_ne!(pso_1.pipeline, pso_b.pipeline);
    assert_eq!(cache.stats().misses, 2);
    assert_eq!(cache.stats().entries, 2);

    let width = 32;
    let height = 32;
    let mut target = create_color_target(ctx, width, height);
    let resolver = SimpleDrawResourceTable::new();
    let color: [f32; 4] = [0.25, 0.5, 1.0, 1.0];

    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, target.image);
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
        }
        set_viewport_scissor(&ctx.device, cmd, width, height);
        let draw = DrawCommand {
            pipeline: ShaderPipelineHandle::new(0),
            push_constants: bytemuck::bytes_of(&color).to_vec(),
            primitive: DrawPrimitive::FullscreenTriangle,
        };
        let stats = record_draw_command(&ctx.device, cmd, &pso_1, &draw, &resolver)?;
        assert_eq!(stats.draw_calls, 1);
        assert_eq!(stats.instances_drawn, 1);
        unsafe {
            ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("fullscreen draw submit");

    let rgba = readback_image_rgba8(ctx, pool, &target);
    for (x, y) in [(0, 0), (16, 16), (31, 31)] {
        let px = pixel_at(&rgba, width, x, y);
        assert!(
            (i32::from(px[0]) - 64).abs() <= 2
                && (i32::from(px[1]) - 128).abs() <= 2
                && px[2] == 255
                && px[3] == 255,
            "unexpected fullscreen pixel at ({x},{y}): {px:?}"
        );
    }

    target.destroy(&ctx.device);
    cache.destroy(&ctx.device);
    unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
}

#[test]
fn custom_blend_alpha_additive_and_color_write_mask() {
    let renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let ctx = renderer.device_context();
    let pool = renderer.command_pool();
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pso cache");
    let layout = build_pipeline_layout(
        &ctx.device,
        &[],
        16,
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    )
    .expect("create pipeline layout");

    let opaque_pso = cache
        .get_or_create(
            ctx,
            &fullscreen_pipeline_desc(BlendState::OPAQUE, StencilState::default(), None),
            layout,
        )
        .expect("opaque pso");
    let alpha_pso = cache
        .get_or_create(
            ctx,
            &fullscreen_pipeline_desc(BlendState::ALPHA_BLEND, StencilState::default(), None),
            layout,
        )
        .expect("alpha pso");
    let additive_pso = cache
        .get_or_create(
            ctx,
            &fullscreen_pipeline_desc(BlendState::ADDITIVE, StencilState::default(), None),
            layout,
        )
        .expect("additive pso");
    let green_only_blend = BlendState {
        write_mask: ColorWriteMask::G,
        ..BlendState::OPAQUE
    };
    let green_mask_pso = cache
        .get_or_create(
            ctx,
            &fullscreen_pipeline_desc(green_only_blend, StencilState::default(), None),
            layout,
        )
        .expect("green mask pso");

    let width = 32;
    let height = 32;
    let mut target = create_color_target(ctx, width, height);
    let resolver = SimpleDrawResourceTable::new();

    // 步骤 1：纯蓝底 (0, 0, 1, 1) + Alpha 混合半透明红 (1, 0, 0, 0.5) => (0.5, 0, 0.5, 1)
    // 步骤 2：Additive 混合绿色 (0, 0.25, 0, 1.0) => (0.5, 0.25, 0.5, 1)
    // 步骤 3：仅写 G 通道覆盖 (1, 1, 1, 1) => (0.5, 1.0, 0.5, 1)
    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, target.image);
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
        }
        set_viewport_scissor(&ctx.device, cmd, width, height);

        let blue: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
        let half_red: [f32; 4] = [1.0, 0.0, 0.0, 0.5];
        let add_green: [f32; 4] = [0.0, 0.25, 0.0, 1.0];
        let white: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

        record_draw_command(
            &ctx.device,
            cmd,
            &opaque_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: bytemuck::bytes_of(&blue).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            },
            &resolver,
        )?;
        record_draw_command(
            &ctx.device,
            cmd,
            &alpha_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(1),
                push_constants: bytemuck::bytes_of(&half_red).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            },
            &resolver,
        )?;
        record_draw_command(
            &ctx.device,
            cmd,
            &additive_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(2),
                push_constants: bytemuck::bytes_of(&add_green).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            },
            &resolver,
        )?;
        record_draw_command(
            &ctx.device,
            cmd,
            &green_mask_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(3),
                push_constants: bytemuck::bytes_of(&white).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            },
            &resolver,
        )?;

        unsafe {
            ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("blend submit");

    let rgba = readback_image_rgba8(ctx, pool, &target);
    let px = pixel_at(&rgba, width, 16, 16);
    assert!(
        (i32::from(px[0]) - 128).abs() <= 3
            && px[1] == 255
            && (i32::from(px[2]) - 128).abs() <= 3
            && px[3] == 255,
        "custom blend + write_mask result mismatch: {px:?}"
    );

    target.destroy(&ctx.device);
    cache.destroy(&ctx.device);
    unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
}

#[test]
fn stencil_mask_write_and_cull_end_to_end() {
    let renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let ctx = renderer.device_context();
    let pool = renderer.command_pool();
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pso cache");

    let pos_layout = build_pipeline_layout(
        &ctx.device,
        &[],
        32,
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    )
    .expect("pos layout");
    let fs_layout = build_pipeline_layout(
        &ctx.device,
        &[],
        16,
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    )
    .expect("fs layout");

    // Pass 1：仅向左半屏写入 Stencil = 1，不写入颜色（ColorWriteMask::NONE）。
    let stencil_write_face = StencilFaceState {
        fail_op: StencilOp::Keep,
        pass_op: StencilOp::Replace,
        depth_fail_op: StencilOp::Keep,
        compare_op: CompareOp::Always,
        compare_mask: 0xff,
        write_mask: 0xff,
        reference: 1,
    };
    let stencil_writer_desc = ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: spv_module(ShaderStage::Vertex, POS2D_PC_VERT_SPV, "pos2d_pc.vert"),
        fragment_shader: Some(spv_module(
            ShaderStage::Fragment,
            VERTEX_COLOR_FRAG_SPV,
            "vertex_color.frag",
        )),
        vertex_layout: VertexInputLayout {
            bindings: vec![VertexBindingDesc {
                binding: 0,
                stride: 8,
                per_instance: false,
            }],
            attributes: vec![VertexAttributeDesc {
                location: 0,
                binding: 0,
                offset: 0,
                format: VertexAttributeFormat::Float2,
            }],
        },
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: StencilState {
            enabled: true,
            front: stencil_write_face,
            back: stencil_write_face,
        },
        blend_states: vec![BlendState {
            write_mask: ColorWriteMask::NONE,
            ..BlendState::OPAQUE
        }],
        color_formats: vec![CanvasFormat::Rgba8Unorm],
        depth_stencil_format: Some(CanvasFormat::D32FloatS8Uint),
        msaa_samples: 1,
        push_constant_size: 32,
    });

    // Pass 2：模板 == 1 通过 -> 绘制绿色。
    let stencil_eq_face = StencilFaceState {
        fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        compare_op: CompareOp::Equal,
        compare_mask: 0xff,
        write_mask: 0x00,
        reference: 1,
    };
    let stencil_eq_desc = fullscreen_pipeline_desc(
        BlendState::OPAQUE,
        StencilState {
            enabled: true,
            front: stencil_eq_face,
            back: stencil_eq_face,
        },
        Some(CanvasFormat::D32FloatS8Uint),
    );

    // Pass 3：模板 != 1 通过 -> 绘制红色。
    let stencil_ne_face = StencilFaceState {
        compare_op: CompareOp::NotEqual,
        ..stencil_eq_face
    };
    let stencil_ne_desc = fullscreen_pipeline_desc(
        BlendState::OPAQUE,
        StencilState {
            enabled: true,
            front: stencil_ne_face,
            back: stencil_ne_face,
        },
        Some(CanvasFormat::D32FloatS8Uint),
    );

    let writer_pso = cache
        .get_or_create(ctx, &stencil_writer_desc, pos_layout)
        .expect("stencil writer pso");
    let eq_pso = cache
        .get_or_create(ctx, &stencil_eq_desc, fs_layout)
        .expect("stencil eq pso");
    let ne_pso = cache
        .get_or_create(ctx, &stencil_ne_desc, fs_layout)
        .expect("stencil ne pso");

    // 左半屏矩形顶点（NDC x in [-1, 0], y in [-1, 1]）。
    let left_quad_verts: [[f32; 2]; 6] = [
        [-1.0, -1.0],
        [0.0, -1.0],
        [0.0, 1.0],
        [-1.0, -1.0],
        [0.0, 1.0],
        [-1.0, 1.0],
    ];
    let mut vbo = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&left_quad_verts),
    );

    let width = 64;
    let height = 64;
    let mut color_target = create_color_target(ctx, width, height);
    let mut ds_target = create_depth_stencil_target(ctx, width, height, true);

    let mut resolver = SimpleDrawResourceTable::new();
    resolver.insert_mesh(
        MeshId::new(1),
        MeshDrawBinding::non_indexed(Some(vbo.buffer), 6),
    );
    resolver.set_filtered_instances(
        vec![RenderableInstanceEntry {
            instance_id: 0,
            mesh_id: MeshId::new(1),
            layer_mask: RenderLayerMask::DEFAULT,
            material: MaterialHandle::INVALID,
            visible: true,
            buffer_slot: 0,
        }],
        None,
        1,
    );

    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, color_target.image);
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: ds_target.image,
                aspect: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(color_target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(ds_target.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let stencil_att = vk::RenderingAttachmentInfo::default()
            .image_view(ds_target.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att))
            .depth_attachment(&depth_att)
            .stencil_attachment(&stencil_att);

        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
        }
        set_viewport_scissor(&ctx.device, cmd, width, height);

        let pc_zero: [f32; 8] = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.5, 0.0];
        record_draw_command(
            &ctx.device,
            cmd,
            &writer_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: bytemuck::bytes_of(&pc_zero).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: RenderLayerMask::DEFAULT,
                    material_override: None,
                },
            },
            &resolver,
        )?;

        let green: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        record_draw_command(
            &ctx.device,
            cmd,
            &eq_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(1),
                push_constants: bytemuck::bytes_of(&green).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            },
            &resolver,
        )?;

        let red: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
        record_draw_command(
            &ctx.device,
            cmd,
            &ne_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(2),
                push_constants: bytemuck::bytes_of(&red).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            },
            &resolver,
        )?;

        unsafe {
            ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("stencil test submit");

    let rgba = readback_image_rgba8(ctx, pool, &color_target);
    let left_px = pixel_at(&rgba, width, 16, 32);
    let right_px = pixel_at(&rgba, width, 48, 32);
    assert_eq!(left_px, [0, 255, 0, 255], "stencil==1 region must be green");
    assert_eq!(right_px, [255, 0, 0, 255], "stencil!=1 region must be red");

    vbo.destroy(&ctx.device);
    color_target.destroy(&ctx.device);
    ds_target.destroy(&ctx.device);
    cache.destroy(&ctx.device);
    unsafe {
        ctx.device.destroy_pipeline_layout(pos_layout, None);
        ctx.device.destroy_pipeline_layout(fs_layout, None);
    }
}

#[test]
fn mrt_two_targets_cull_mode_and_reverse_z_depth() {
    let renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let ctx = renderer.device_context();
    let pool = renderer.command_pool();
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pso cache");
    let layout = build_pipeline_layout(
        &ctx.device,
        &[],
        32,
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    )
    .expect("mrt layout");

    let mrt_desc = ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: spv_module(ShaderStage::Vertex, POS2D_PC_VERT_SPV, "pos2d_pc.vert"),
        fragment_shader: Some(spv_module(
            ShaderStage::Fragment,
            MRT_TWO_FRAG_SPV,
            "mrt_two.frag",
        )),
        vertex_layout: VertexInputLayout {
            bindings: vec![VertexBindingDesc {
                binding: 0,
                stride: 8,
                per_instance: false,
            }],
            attributes: vec![VertexAttributeDesc {
                location: 0,
                binding: 0,
                offset: 0,
                format: VertexAttributeFormat::Float2,
            }],
        },
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::Back,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::REVERSE_Z_READ_WRITE,
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE, BlendState::OPAQUE],
        color_formats: vec![CanvasFormat::Rgba8Unorm, CanvasFormat::Rgba8Unorm],
        depth_stencil_format: Some(CanvasFormat::D32Float),
        msaa_samples: 1,
        push_constant_size: 32,
    });
    let mrt_pso = cache
        .get_or_create(ctx, &mrt_desc, layout)
        .expect("compile mrt pso");

    // Vulkan NDC Y 向下：CCW 正面三角形与 CW 背面三角形（CW 将被 CullMode::Back 剔除）。
    let ccw_tri: [[f32; 2]; 3] = [[-0.9, -0.9], [-0.9, 0.9], [0.9, 0.0]];
    let cw_tri: [[f32; 2]; 3] = [[-0.9, -0.9], [0.9, 0.0], [-0.9, 0.9]];
    let mut vbo_ccw = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&ccw_tri),
    );
    let mut vbo_cw = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&cw_tri),
    );

    let width = 32;
    let height = 32;
    let mut mrt0 = create_color_target(ctx, width, height);
    let mut mrt1 = create_color_target(ctx, width, height);
    let mut depth = create_depth_stencil_target(ctx, width, height, false);

    let mut resolver = SimpleDrawResourceTable::new();
    resolver.insert_mesh(
        MeshId::new(1),
        MeshDrawBinding::non_indexed(Some(vbo_ccw.buffer), 3),
    );
    resolver.insert_mesh(
        MeshId::new(2),
        MeshDrawBinding::non_indexed(Some(vbo_cw.buffer), 3),
    );

    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, mrt0.image);
        transition_color_to_attachment(&ctx.device, cmd, mrt1.image);
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: depth.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        let clear_black = vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        };
        let color_atts = [
            vk::RenderingAttachmentInfo::default()
                .image_view(mrt0.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_black),
            vk::RenderingAttachmentInfo::default()
                .image_view(mrt1.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(clear_black),
        ];
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(&color_atts)
            .depth_attachment(&depth_att);
        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
        }
        set_viewport_scissor(&ctx.device, cmd, width, height);

        // 1) CCW 正面三角形（Reverse-Z z = 0.7）写入 MRT0=红、MRT1=青。
        // 注意：POS2D_PC_VERT_SPV 的 pc.offset_depth 与 MRT_TWO_FRAG_SPV 的 pc.color1 共享 [16..32)，
        // 因此让 offset_depth = [0.0, 0.0, 0.7, 1.0]，MRT1 预期输出 (0, 0, 178, 255)。
        resolver.set_filtered_instances(
            vec![RenderableInstanceEntry {
                instance_id: 1,
                mesh_id: MeshId::new(1),
                layer_mask: RenderLayerMask::DEFAULT,
                material: MaterialHandle::INVALID,
                visible: true,
                buffer_slot: 0,
            }],
            None,
            1,
        );
        let pc_near: [f32; 8] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.7, 1.0];
        record_draw_command(
            &ctx.device,
            cmd,
            &mrt_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: bytemuck::bytes_of(&pc_near).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: RenderLayerMask::DEFAULT,
                    material_override: None,
                },
            },
            &resolver,
        )?;

        // 2) 更远深度（Reverse-Z z = 0.2 < 0.7）的 CCW 绿色三角形应被深度测试剔除。
        let pc_far: [f32; 8] = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.2, 1.0];
        record_draw_command(
            &ctx.device,
            cmd,
            &mrt_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: bytemuck::bytes_of(&pc_far).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: RenderLayerMask::DEFAULT,
                    material_override: None,
                },
            },
            &resolver,
        )?;

        // 3) 更近深度（Reverse-Z z = 0.9）但 CW 绕序的黄色三角形应被 CullMode::Back 剔除。
        resolver.set_filtered_instances(
            vec![RenderableInstanceEntry {
                instance_id: 2,
                mesh_id: MeshId::new(2),
                layer_mask: RenderLayerMask::DEFAULT,
                material: MaterialHandle::INVALID,
                visible: true,
                buffer_slot: 0,
            }],
            None,
            1,
        );
        let pc_backface: [f32; 8] = [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.9, 1.0];
        record_draw_command(
            &ctx.device,
            cmd,
            &mrt_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: bytemuck::bytes_of(&pc_backface).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: RenderLayerMask::DEFAULT,
                    material_override: None,
                },
            },
            &resolver,
        )?;

        unsafe {
            ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("mrt submit");

    let rgba0 = readback_image_rgba8(ctx, pool, &mrt0);
    let rgba1 = readback_image_rgba8(ctx, pool, &mrt1);
    let px0 = pixel_at(&rgba0, width, 12, 16);
    let px1 = pixel_at(&rgba1, width, 12, 16);
    assert_eq!(
        px0,
        [255, 0, 0, 255],
        "MRT0 must keep near CCW red triangle"
    );
    assert!(
        px1[0] == 0 && px1[1] == 0 && (i32::from(px1[2]) - 179).abs() <= 2 && px1[3] == 255,
        "MRT1 must receive second attachment output: {px1:?}"
    );

    vbo_ccw.destroy(&ctx.device);
    vbo_cw.destroy(&ctx.device);
    mrt0.destroy(&ctx.device);
    mrt1.destroy(&ctx.device);
    depth.destroy(&ctx.device);
    cache.destroy(&ctx.device);
    unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Instance2D {
    offset: [f32; 2],
    color: [f32; 4],
}

fn build_instanced_2d_pipeline(
    ctx: &DeviceContext,
    cache: &mut ShaderPipelineCache,
    layout: vk::PipelineLayout,
) -> unbound_3d_render::CompiledPipelineInfo {
    let desc = ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: spv_module(
            ShaderStage::Vertex,
            INSTANCED_POS2D_VERT_SPV,
            "instanced_pos2d.vert",
        ),
        fragment_shader: Some(spv_module(
            ShaderStage::Fragment,
            VERTEX_COLOR_FRAG_SPV,
            "vertex_color.frag",
        )),
        vertex_layout: VertexInputLayout {
            bindings: vec![
                VertexBindingDesc {
                    binding: 0,
                    stride: 8,
                    per_instance: false,
                },
                VertexBindingDesc {
                    binding: 1,
                    stride: core::mem::size_of::<Instance2D>() as u32,
                    per_instance: true,
                },
            ],
            attributes: vec![
                VertexAttributeDesc {
                    location: 0,
                    binding: 0,
                    offset: 0,
                    format: VertexAttributeFormat::Float2,
                },
                VertexAttributeDesc {
                    location: 1,
                    binding: 1,
                    offset: 0,
                    format: VertexAttributeFormat::Float2,
                },
                VertexAttributeDesc {
                    location: 2,
                    binding: 1,
                    offset: 8,
                    format: VertexAttributeFormat::Float4,
                },
            ],
        },
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE],
        color_formats: vec![CanvasFormat::Rgba8Unorm],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size: 0,
    });
    cache
        .get_or_create(ctx, &desc, layout)
        .expect("compile instanced 2d pso")
}

#[test]
fn render_layer_mask_filtered_instances_draw_primitive() {
    let renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let ctx = renderer.device_context();
    let pool = renderer.command_pool();
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pso cache");
    let layout = build_pipeline_layout(&ctx.device, &[], 0, vk::ShaderStageFlags::empty())
        .expect("empty layout");
    let pso = build_instanced_2d_pipeline(ctx, &mut cache, layout);

    // 局部小方块（半宽 0.2），通过每实例 offset 分别放置在左、中、右三处。
    let quad_verts: [[f32; 2]; 4] = [[-0.2, -0.2], [0.2, -0.2], [0.2, 0.2], [-0.2, 0.2]];
    let quad_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut vbo = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&quad_verts),
    );
    let mut ibo = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::INDEX_BUFFER,
        bytemuck::cast_slice(&quad_indices),
    );

    let inst_data = [
        Instance2D {
            offset: [-0.65, 0.0],
            color: [1.0, 0.0, 0.0, 1.0],
        },
        Instance2D {
            offset: [0.0, 0.0],
            color: [0.0, 1.0, 0.0, 1.0],
        },
        Instance2D {
            offset: [0.65, 0.0],
            color: [0.0, 0.0, 1.0, 1.0],
        },
    ];
    let mut inst_buf = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&inst_data),
    );

    let mut resolver = SimpleDrawResourceTable::new();
    resolver.insert_mesh(
        MeshId::new(1),
        MeshDrawBinding::indexed(Some(vbo.buffer), ibo.buffer, 6),
    );
    resolver.set_filtered_instances(
        vec![
            RenderableInstanceEntry {
                instance_id: 1,
                mesh_id: MeshId::new(1),
                layer_mask: RenderLayerMask::DEFAULT,
                material: MaterialHandle::new(1),
                visible: true,
                buffer_slot: 0,
            },
            RenderableInstanceEntry {
                instance_id: 2,
                mesh_id: MeshId::new(1),
                layer_mask: RenderLayerMask::layer(1),
                material: MaterialHandle::new(2),
                visible: true,
                buffer_slot: 1,
            },
            RenderableInstanceEntry {
                instance_id: 3,
                mesh_id: MeshId::new(1),
                layer_mask: RenderLayerMask::layer(63),
                material: MaterialHandle::new(3),
                visible: true,
                buffer_slot: 2,
            },
        ],
        Some(inst_buf.buffer),
        1,
    );

    let width = 96;
    let height = 32;
    let mut target = create_color_target(ctx, width, height);

    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, target.image);
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(target.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
        }
        set_viewport_scissor(&ctx.device, cmd, width, height);

        // 仅绘制第 0 层与第 63 层：左红、右蓝必须出现，中间绿（第 1 层）必须被过滤。
        let stats = record_draw_command(
            &ctx.device,
            cmd,
            &pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: Vec::new(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: RenderLayerMask::DEFAULT | RenderLayerMask::layer(63),
                    material_override: Some(MaterialHandle::new(7)),
                },
            },
            &resolver,
        )?;
        assert_eq!(stats.instances_drawn, 2);
        assert_eq!(stats.filtered_out_instances, 1);

        unsafe {
            ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("filtered instances submit");

    let rgba = readback_image_rgba8(ctx, pool, &target);
    let left_px = pixel_at(&rgba, width, 17, 16);
    let mid_px = pixel_at(&rgba, width, 48, 16);
    let right_px = pixel_at(&rgba, width, 79, 16);
    assert_eq!(left_px, [255, 0, 0, 255], "layer 0 instance must draw red");
    assert_eq!(
        mid_px,
        [0, 0, 0, 255],
        "layer 1 instance must be filtered out"
    );
    assert_eq!(
        right_px,
        [0, 0, 255, 255],
        "layer 63 instance must draw blue"
    );

    vbo.destroy(&ctx.device);
    ibo.destroy(&ctx.device);
    inst_buf.destroy(&ctx.device);
    target.destroy(&ctx.device);
    cache.destroy(&ctx.device);
    unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PullVertex {
    pos: [f32; 4],
    color: [f32; 4],
}

#[test]
fn vertex_pulling_instanced_and_indirect_draw_primitives() {
    let renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let ctx = renderer.device_context();
    let pool = renderer.command_pool();
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pso cache");

    let width = 64;
    let height = 32;

    // 1) VertexPulling：空顶点布局，直接从 SSBO 按 gl_VertexIndex 拉取三角形顶点。
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::VERTEX);
    let ds_layout = unsafe {
        ctx.device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(std::slice::from_ref(&binding)),
                None,
            )
            .expect("ds layout")
    };
    let pull_layout =
        build_pipeline_layout(&ctx.device, &[ds_layout], 0, vk::ShaderStageFlags::empty())
            .expect("pull layout");

    let pull_desc = ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: spv_module(
            ShaderStage::Vertex,
            VERTEX_PULLING_VERT_SPV,
            "vertex_pulling.vert",
        ),
        fragment_shader: Some(spv_module(
            ShaderStage::Fragment,
            VERTEX_COLOR_FRAG_SPV,
            "vertex_color.frag",
        )),
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE],
        color_formats: vec![CanvasFormat::Rgba8Unorm],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size: 0,
    });
    let pull_pso = cache
        .get_or_create(ctx, &pull_desc, pull_layout)
        .expect("pull pso");

    let pull_verts = [
        PullVertex {
            pos: [-1.0, -1.0, 0.5, 1.0],
            color: [1.0, 0.0, 1.0, 1.0],
        },
        PullVertex {
            pos: [3.0, -1.0, 0.5, 1.0],
            color: [1.0, 0.0, 1.0, 1.0],
        },
        PullVertex {
            pos: [-1.0, 3.0, 0.5, 1.0],
            color: [1.0, 0.0, 1.0, 1.0],
        },
    ];
    let mut pull_ssbo = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        bytemuck::cast_slice(&pull_verts),
    );

    let pool_size = vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: 1,
    };
    let ds_pool = unsafe {
        ctx.device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(std::slice::from_ref(&pool_size)),
                None,
            )
            .expect("ds pool")
    };
    let ds_set = unsafe {
        ctx.device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(ds_pool)
                    .set_layouts(std::slice::from_ref(&ds_layout)),
            )
            .expect("alloc ds")[0]
    };
    let buf_info = vk::DescriptorBufferInfo::default()
        .buffer(pull_ssbo.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(ds_set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(std::slice::from_ref(&buf_info));
    unsafe { ctx.device.update_descriptor_sets(&[write], &[]) };

    let mut target_pull = create_color_target(ctx, width, height);
    let mut resolver = SimpleDrawResourceTable::new();
    let pull_handle = BindlessBufferHandle::new(10);
    resolver.insert_buffer(pull_handle, pull_ssbo.buffer);

    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, target_pull.image);
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(target_pull.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pull_layout,
                0,
                &[ds_set],
                &[],
            );
        }
        set_viewport_scissor(&ctx.device, cmd, width, height);
        record_draw_command(
            &ctx.device,
            cmd,
            &pull_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: Vec::new(),
                primitive: DrawPrimitive::VertexPulling {
                    vertex_count: 3,
                    instance_count: 1,
                    buffer: pull_handle,
                },
            },
            &resolver,
        )?;
        unsafe { ctx.device.cmd_end_rendering(cmd) };
        Ok(())
    })
    .expect("vertex pulling submit");

    let rgba_pull = readback_image_rgba8(ctx, pool, &target_pull);
    assert_eq!(
        pixel_at(&rgba_pull, width, 32, 16),
        [255, 0, 255, 255],
        "vertex pulling from SSBO must output magenta"
    );

    // 2) Instanced 与 Indirect 绘制原语端到端验证。
    let empty_layout = build_pipeline_layout(&ctx.device, &[], 0, vk::ShaderStageFlags::empty())
        .expect("empty layout");
    let inst_pso = build_instanced_2d_pipeline(ctx, &mut cache, empty_layout);

    let quad_verts: [[f32; 2]; 4] = [[-0.3, -0.5], [0.3, -0.5], [0.3, 0.5], [-0.3, 0.5]];
    let quad_indices: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut vbo = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&quad_verts),
    );
    let mut ibo = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::INDEX_BUFFER,
        bytemuck::cast_slice(&quad_indices),
    );
    let inst_entries = [
        Instance2D {
            offset: [-0.5, 0.0],
            color: [1.0, 1.0, 0.0, 1.0],
        },
        Instance2D {
            offset: [0.5, 0.0],
            color: [0.0, 1.0, 1.0, 1.0],
        },
    ];
    let mut inst_buf = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&inst_entries),
    );

    let inst_handle = BindlessBufferHandle::new(11);
    resolver.insert_mesh(
        MeshId::new(2),
        MeshDrawBinding::indexed(Some(vbo.buffer), ibo.buffer, 6),
    );
    resolver.insert_buffer(inst_handle, inst_buf.buffer);

    let mut target_inst = create_color_target(ctx, width, height);
    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, target_inst.image);
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(target_inst.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        unsafe { ctx.device.cmd_begin_rendering(cmd, &rendering_info) };
        set_viewport_scissor(&ctx.device, cmd, width, height);
        let stats = record_draw_command(
            &ctx.device,
            cmd,
            &inst_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(1),
                push_constants: Vec::new(),
                primitive: DrawPrimitive::Instanced {
                    mesh_id: MeshId::new(2),
                    instance_buffer: inst_handle,
                    instance_count: 2,
                    first_instance: 0,
                },
            },
            &resolver,
        )?;
        assert_eq!(stats.draw_calls, 1);
        assert_eq!(stats.instances_drawn, 2);
        unsafe { ctx.device.cmd_end_rendering(cmd) };
        Ok(())
    })
    .expect("instanced submit");

    let rgba_inst = readback_image_rgba8(ctx, pool, &target_inst);
    assert_eq!(pixel_at(&rgba_inst, width, 16, 16), [255, 255, 0, 255]);
    assert_eq!(pixel_at(&rgba_inst, width, 48, 16), [0, 255, 255, 255]);

    // 3) Indirect 绘制验证：使用 DrawIndexedIndirectCommand 绘制单个居中绿色方块。
    let pos_layout = build_pipeline_layout(
        &ctx.device,
        &[],
        32,
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
    )
    .expect("pos layout");
    let ind_pso_desc = ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: spv_module(ShaderStage::Vertex, POS2D_PC_VERT_SPV, "pos2d_pc.vert"),
        fragment_shader: Some(spv_module(
            ShaderStage::Fragment,
            VERTEX_COLOR_FRAG_SPV,
            "vertex_color.frag",
        )),
        vertex_layout: VertexInputLayout {
            bindings: vec![VertexBindingDesc {
                binding: 0,
                stride: 8,
                per_instance: false,
            }],
            attributes: vec![VertexAttributeDesc {
                location: 0,
                binding: 0,
                offset: 0,
                format: VertexAttributeFormat::Float2,
            }],
        },
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE],
        color_formats: vec![CanvasFormat::Rgba8Unorm],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size: 32,
    });
    let ind_pso = cache
        .get_or_create(ctx, &ind_pso_desc, pos_layout)
        .expect("indirect pso");

    let indirect_cmd = vk::DrawIndexedIndirectCommand {
        index_count: 6,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    };
    let indirect_bytes = unsafe {
        std::slice::from_raw_parts(
            (&raw const indirect_cmd).cast::<u8>(),
            core::mem::size_of::<vk::DrawIndexedIndirectCommand>(),
        )
    };
    let mut indirect_buf =
        create_host_buffer(ctx, vk::BufferUsageFlags::INDIRECT_BUFFER, indirect_bytes);
    let indirect_handle = BindlessBufferHandle::new(12);
    resolver.insert_buffer(indirect_handle, indirect_buf.buffer);

    let mut target_ind = create_color_target(ctx, width, height);
    let pc_green: [f32; 8] = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.5, 0.0];
    submit_one_time(ctx, pool, |cmd| {
        transition_color_to_attachment(&ctx.device, cmd, target_ind.image);
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(target_ind.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        unsafe { ctx.device.cmd_begin_rendering(cmd, &rendering_info) };
        set_viewport_scissor(&ctx.device, cmd, width, height);
        record_draw_command(
            &ctx.device,
            cmd,
            &ind_pso,
            &DrawCommand {
                pipeline: ShaderPipelineHandle::new(2),
                push_constants: bytemuck::bytes_of(&pc_green).to_vec(),
                primitive: DrawPrimitive::Indirect {
                    mesh_id: MeshId::new(2),
                    indirect_buffer: indirect_handle,
                    offset_bytes: 0,
                    draw_count: 1,
                    stride_bytes: core::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32,
                },
            },
            &resolver,
        )?;
        unsafe { ctx.device.cmd_end_rendering(cmd) };
        Ok(())
    })
    .expect("indirect submit");

    let rgba_ind = readback_image_rgba8(ctx, pool, &target_ind);
    assert_eq!(
        pixel_at(&rgba_ind, width, 32, 16),
        [0, 255, 0, 255],
        "indirect draw must render centered green quad"
    );

    pull_ssbo.destroy(&ctx.device);
    vbo.destroy(&ctx.device);
    ibo.destroy(&ctx.device);
    inst_buf.destroy(&ctx.device);
    indirect_buf.destroy(&ctx.device);
    target_pull.destroy(&ctx.device);
    target_inst.destroy(&ctx.device);
    target_ind.destroy(&ctx.device);
    cache.destroy(&ctx.device);
    unsafe {
        ctx.device.destroy_descriptor_pool(ds_pool, None);
        ctx.device.destroy_descriptor_set_layout(ds_layout, None);
        ctx.device.destroy_pipeline_layout(pull_layout, None);
        ctx.device.destroy_pipeline_layout(empty_layout, None);
        ctx.device.destroy_pipeline_layout(pos_layout, None);
    }
}

#[test]
fn compute_shader_pipeline_compile_cache_and_dispatch() {
    let renderer = HeadlessRenderer::new().expect("headless Vulkan 1.3 renderer must init");
    let ctx = renderer.device_context();
    let pool = renderer.command_pool();
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pso cache");

    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let ds_layout = unsafe {
        ctx.device
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(std::slice::from_ref(&binding)),
                None,
            )
            .expect("compute ds layout")
    };
    let layout = build_pipeline_layout(&ctx.device, &[ds_layout], 4, vk::ShaderStageFlags::COMPUTE)
        .expect("compute layout");

    let compute_desc = ShaderPipelineDesc::compute(ComputePipelineDesc {
        compute_shader: spv_module(
            ShaderStage::Compute,
            COMPUTE_WRITE_COMP_SPV,
            "compute_write.comp",
        ),
        workgroup_size: [1, 1, 1],
        push_constant_size: 4,
    });
    let pso1 = cache
        .get_or_create(ctx, &compute_desc, layout)
        .expect("compile compute pso");
    let pso2 = cache
        .get_or_create(ctx, &compute_desc, layout)
        .expect("cache hit compute pso");
    assert_eq!(pso1.pipeline, pso2.pipeline);
    assert_eq!(cache.stats().compute_count, 1);
    assert_eq!(cache.stats().hits, 1);

    let zeros = [0_u32; 8];
    let mut ssbo = create_host_buffer(
        ctx,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        bytemuck::cast_slice(&zeros),
    );

    let pool_size = vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: 1,
    };
    let ds_pool = unsafe {
        ctx.device
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(std::slice::from_ref(&pool_size)),
                None,
            )
            .expect("compute ds pool")
    };
    let ds_set = unsafe {
        ctx.device
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(ds_pool)
                    .set_layouts(std::slice::from_ref(&ds_layout)),
            )
            .expect("alloc compute ds")[0]
    };
    let buf_info = vk::DescriptorBufferInfo::default()
        .buffer(ssbo.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(ds_set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(std::slice::from_ref(&buf_info));
    unsafe { ctx.device.update_descriptor_sets(&[write], &[]) };

    let base_val: u32 = 100;
    submit_one_time(ctx, pool, |cmd| {
        unsafe {
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[ds_set],
                &[],
            );
        }
        record_dispatch_compute(
            &ctx.device,
            cmd,
            &pso1,
            &DispatchComputeCommand {
                pipeline: ShaderPipelineHandle::new(0),
                push_constants: base_val.to_le_bytes().to_vec(),
                group_count: [8, 1, 1],
            },
        )
    })
    .expect("compute dispatch submit");

    let out_bytes = ssbo.read_bytes(&ctx.device, 32).expect("read ssbo");
    let out_u32: &[u32] = bytemuck::cast_slice(&out_bytes);
    assert_eq!(out_u32, &[100, 110, 120, 130, 140, 150, 160, 170]);

    ssbo.destroy(&ctx.device);
    cache.destroy(&ctx.device);
    unsafe {
        ctx.device.destroy_descriptor_pool(ds_pool, None);
        ctx.device.destroy_descriptor_set_layout(ds_layout, None);
        ctx.device.destroy_pipeline_layout(layout, None);
    }
}
