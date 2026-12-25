---
id: 2026-12-25-shader-pipeline-and-draw-primitives
kind: new-system
crates:
  - unbound-3d-render
adrs:
  - ADR-0003
summary: 开放完整 Graphics/Compute ShaderPipeline 状态翻译与 PSO 缓存（Depth/Stencil/Blend/Cull/MRT），新增不写死顶点格式的灵活绘制原语与 64 位 RenderLayerMask 分层过滤。
verification:
  - cargo check --workspace --all-targets
  - UNBOUND_TEST_GPU=cpu cargo nextest run -p unbound-3d-render
---

## 变更摘要

- `unbound-3d-render::shader_pipeline`：新增完整 `ShaderPipelineDesc`（Graphics 与 Compute）到 Vulkan 1.3 的显式状态翻译函数，以及带共享 `vk::PipelineCache` 和确定性缓存键的 `ShaderPipelineCache`（完整支持 Depth、8 位硬件 Stencil 正背面、Blend、ColorWriteMask、Cull、FrontFace、Topology、PolygonMode、MRT 附件格式与空顶点输入布局）。
- `unbound-3d-render::draw_primitives`：新增不写死顶点格式的 5 类 `DrawPrimitive`（`FilteredInstances`、`FullscreenTriangle`、`VertexPulling`、`Instanced`、`Indirect`）录制器 `record_draw_command` / `record_draw_primitive`、Compute 调度器 `record_dispatch_compute`，以及 64 位 `RenderLayerMask` 纯 CPU 确定性筛选合批 `filter_and_batch_by_layer` 与 `DrawResourceResolver` 解耦接口。
- `unbound-3d-render::instancing`：`SceneInstance` 新增带 `#[serde(default)]` 的 `layer_mask: RenderLayerMask`（默认 `RenderLayerMask::DEFAULT`）与 `material_handle: MaterialHandle`（默认 `MaterialHandle::INVALID`）字段及对应 builder 方法，并新增 `cull_and_batch_view_with_layer_mask`。

## 迁移步骤

1. 使用 `SceneInstance::new(...)` 或 `SceneInstance::from_cols_array_2d(...)` 的既有代码无需修改，自动获得默认 `RenderLayerMask::DEFAULT` 与 `MaterialHandle::INVALID`。
2. 若下游通过结构体字面量直接构造 `SceneInstance { .. }`，请补充 `layer_mask: RenderLayerMask::DEFAULT` 与 `material_handle: MaterialHandle::INVALID`，或改用构造器与 `with_layer_mask` / `with_material_handle`。
3. 自定义风格化渲染策略可直接通过 `ShaderPipelineCache` 编译与复用 Graphics/Compute PSO，并通过 `record_draw_command` / `record_dispatch_compute` 录制灵活绘制原语。

## 验证要点

- 运行 `cargo check --workspace --all-targets` 确认全工作区编译无错误。
- 在 Mesa Lavapipe（`UNBOUND_TEST_GPU=cpu`）下运行 `cargo nextest run -p unbound-3d-render`，验证 Stencil 遮罩剔除、自定义 Blend、MRT/Cull/Depth、无顶点全屏三角形、Vertex Pulling、Instanced、Indirect、Compute PSO 与 64 位 `RenderLayerMask` 分层过滤全部通过。
