---
id: 2026-12-25-render-graph-contract-and-migrations
kind: breaking
crates:
  - unbound-3d-render
  - unbound-3d-host
adrs: []
summary: 补齐 #152 Render Graph 破坏性 API 变更账本，弃用 unbound-3d-render::math::Mat4 同名数组别名，显式区分外部托管资源与缺失物理图像绑定，并加固环检测与确定性诊断比对。
verification:
  - cargo nextest run -p unbound-3d-core -p unbound-3d-render -p unbound-3d-host
---

## 变更摘要

### 1. 补齐 PR `#152`（commit `8178109`）的破坏性公开 API 变更
- `PbrRenderer::record_tonemap_pass` 接收者签名由 `&self` 调整为 `&mut self`，以在 Tonemap Pass 录制结束后合并 `PendingGraphFrame` 并刷新 `RenderDiagnosticsSnapshot`。
- `RenderError`（未标记 `#[non_exhaustive]`）新增 `RenderError::RenderGraph(RenderGraphError)` 变体，用于在 `PbrRenderer::pre_render` 路径向上透传单线程 Render Graph 编译与屏障校验错误。

### 2. `#154` 跨仓契约与 Render Graph 边界加固
- **消除 `Mat4` 同名异型冲突与根模块重导出**：`unbound_3d_render::math::Mat4Array` 取代原始 `[[f32; 4]; 4]` 数组矩阵类型，旧 `unbound_3d_render::math::Mat4` 保留为 `#[deprecated]` 过渡别名（避免与 `unbound_3d_core::Mat4` 即 `glam::Mat4` 冲突）；`unbound_3d_render` 根模块补齐 `Mat4Array`、全部 `*_glam` 相机/投影函数与 `ImageBarrierDesc` 重导出。
- **显式区分外部托管终态资源与缺失绑定**：`RenderGraphBuilder` 新增 `import_externally_managed_image`（`PbrRenderer` 对 `output_color` 改用该入口，不再为宿主托管输出目标生成虚拟 `PlannedBarrier`）；`CompiledRenderGraph` 新增 `is_resource_externally_managed` 与 `resolve_barriers_for_pass`；`CompiledRenderGraph::emit_barriers_for_pass` 返回类型由 `()` 调整为 `Result<(), RenderGraphError>`，图内托管资源缺失绑定或绑定 `vk::Image::null()` 时返回 `RenderGraphError::MissingImageBinding` 而不再静默跳过。
- **Render Graph 边界校验与确定性诊断比对**：`RenderGraphError` 新增 `EmptyResourceName`、`DuplicateResourceName(String)` 与 `MissingImageBinding { pass, resource }` 变体；`CycleDetected { passes }` 通过 Tarjan 强连通分量算法收敛至真实环路节点（不再混入环下游或双环桥接非环节点）；`RenderDiagnosticsSnapshot` 与 `RenderPassDiagnostics` 新增 `without_timings()` 及 `RenderDiagnosticsSnapshot::eq_deterministic()` 辅助方法以剥离墙钟 `cpu_record_time_us`。

## 迁移步骤

1. 调用 `PbrRenderer::record_tonemap_pass` 的宿主代码需持有 `&mut PbrRenderer`（`unbound-3d-host` 已于 `#152` 同步适配）。
2. 对 `RenderError` 或 `RenderGraphError` 执行穷尽 `match` 的下游代码，请补充 `RenderError::RenderGraph(_)` 及 `RenderGraphError::{EmptyResourceName, DuplicateResourceName, MissingImageBinding}` 分支。
3. 将 `unbound_3d_render::math::Mat4` 替换为 `unbound_3d_render::Mat4Array`（若需原始列主序数组）或 `unbound_3d_core::Mat4`（`glam::Mat4`）。
4. 对由宿主外部管理布局转换的图像资源（如输出颜色目标），改用 `RenderGraphBuilder::import_externally_managed_image` 声明；调用 `CompiledRenderGraph::emit_barriers_for_pass` 时请使用 `?` 或显式处理返回的 `Result<(), RenderGraphError>`。
5. 无头回归测试比对 `RenderDiagnosticsSnapshot` 时，优先使用 `snap_a.eq_deterministic(&snap_b)` 或 `snap.without_timings()` 剥离墙钟耗时波动。
