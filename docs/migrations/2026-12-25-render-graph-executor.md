---
id: 2026-12-25-render-graph-executor
kind: new-system
crates:
  - unbound-3d-render
adrs:
  - 0003-unbounded-render-base-and-equal-pipelines
summary: 升级 RenderGraph 为支持任意格式/维度瞬态画布（含 MRT、Depth+Stencil、3D、D2Array、Cubemap）、瞬态显存别名复用、跨帧 History Ping-Pong 与 Graphics/Compute 混排同步的执行器。
verification:
  - cargo test -p unbound-3d-render --lib render_graph
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-render --test render_graph_lavapipe
  - cargo clippy -p unbound-3d-render --tests -- -D warnings
---

## 变更摘要

1. **`RenderGraph` 编译期扩展（`unbound_3d_render::render_graph`）**：
   - `ResourceState` 新增 `DepthStencilAttachmentWrite`、`DepthStencilRead`、`ComputeShaderRead`、`ShaderRead`、`ComputeStorageRead`、`ComputeStorageWrite`、`ComputeStorageReadWrite`、`TransferDst` 语义状态，支持 Graphics 与 Compute 混排自动推导 `Synchronization2` 同步屏障。
   - `RenderGraphError` 新增 `InvalidStrategyPlan`、`HistoryReadOnNonHistoryResource`、`PassKindAccessMismatch` 确定性构图期错误变体。
   - `CompiledRenderGraph` 新增 `from_strategy_plan` / `compile_strategy_plan`，可直接消费 `StrategyFramePlan`（自动解析任意格式/尺寸画布、为 `HistoryPreviousRead` 注册伴生 `<name>@prev` 资源并执行贪心区间着色瞬态别名槽位分配）。
2. **画布显存池与 GPU 执行器（`CanvasPool` / `RenderGraphExecutor`）**：
   - 新增 `CanvasPool`、`CanvasResourceSpec`、`TransientSlotKey`、`ResolvedCanvas`，支持 `D2` / `D2Array` / `D3` / `Cube` 与全量 `CanvasFormat` 物理图像分配、瞬态显存别名复用、跨帧双缓冲 `History` Ping-Pong 及窗口缩放自动重建。
   - 新增 `RenderGraphExecutor` 与 `PassExecutionContext`，按拓扑顺序自动发射 `Synchronization2` 屏障、为 Graphics Pass 自动驱动 Vulkan 1.3 Dynamic Rendering（含 MRT、MSAA Resolve 与 Depth+Stencil），与 Compute Pass 任意混排并输出确定性 `RenderDiagnosticsSnapshot`。
   - `HeadlessRenderer` 新增 `device_context`、`command_pool` 与 `submit_one_time` 只读辅助入口，供离屏底座测试复用。

## 迁移步骤

1. 既有使用 `RenderGraphBuilder` / `CompiledRenderGraph` 的调用方保持向后兼容，无需立即改动。
2. 对 `ResourceState` 或 `RenderGraphError` 执行穷尽 `match` 的下游代码，请补充新增变体分支。
3. 新建自定义 `RenderStrategy` 管线时，可直接通过 `RenderGraphExecutor::execute_plan` 执行 `StrategyFramePlan`，无需手写底层 Vulkan 屏障或画布分配代码。
