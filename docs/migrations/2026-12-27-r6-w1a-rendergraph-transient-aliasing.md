---
id: 2026-12-27-r6-w1a-rendergraph-transient-aliasing
kind: new-system
crates:
  - unbound-3d-render
summary: 在 RenderGraph 中实现瞬态资源生命周期分析、确定性显存区间别名规划器与 Buffer 资源读写 DAG 屏障追踪，并完成 Lavapipe + VVL Sync2 回归验证。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render --all-targets -- -D warnings
  - cargo test -p unbound-3d-render
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-render --test render_graph_aliasing_and_buffer_dag
---

## 变更摘要

- **瞬态资源生命周期与显存区间别名规划器（`crates/unbound-3d-render/src/render_graph/aliasing.rs`）**：
  - 新增 `TransientResourceKind`、`TransientResourceLifetime`、`MemoryAliasingInput`、`AliasedAllocation`、`AliasedHeapPlan`、`MemoryAliasingStats`、`MemoryAliasingPlan` 与 `PlannedAliasBarrier`。
  - 实现确定性规划函数 `plan_transient_memory_aliasing`：按 `memory_pool_key` 分桶、按资源体积降序与生命周期区间确定性排序，在满足对齐要求的前提下复用非重叠生命周期 `[first_pass, last_pass]` 的显存区间，产出精确前驱集合 `aliased_predecessors` 与未别名/别名峰值/节省字节与千分比统计。
- **物理显存堆别名绑定与零 VVL Sync2 归属切换屏障（`crates/unbound-3d-render/src/render_graph/canvas_pool.rs`、`executor.rs`）**：
  - `CanvasPool` 新增 `TransientSlotAllocationRequest`、`sync_aliased_transient_slots`、`transient_aliasing_plan`、`unaliased_transient_vram_bytes` 与 `transient_heap_count`，使用 `vk::ImageCreateFlags::ALIAS` 创建可别名瞬态图像并基于真实 `vk::MemoryRequirements` 绑定至共享 `vk::DeviceMemory` 堆，同时完整保留既有 `CanvasPool` 公共接口。
  - `RenderGraphExecutor` 新增 `last_compiled_aliasing_plan`、`last_memory_aliasing_plan`、`unaliased_transient_vram_bytes` 与 `transient_heap_count`；在资源归属切换时合并发射 `vk::MemoryBarrier2` 并将前驱同步范围并入 `UNDEFINED` 布局转换的 `vk::ImageMemoryBarrier2`，消除 VVL Sync2 WAR/WAW 冒险。
- **Buffer 资源读写 DAG 依赖与编译期屏障追踪（`crates/unbound-3d-render/src/render_graph/mod.rs`、`executor.rs`）**：
  - 新增 `BufferResourceState`、`PlannedBufferBarrier`，以及 `RenderGraphBuilder::{import_buffer, import_bindless_buffer, create_transient_buffer}` 与 `PassBuilder::{read_buffer, read_buffer_range, write_buffer, write_buffer_range, read_write_buffer, read_write_buffer_range}`。
  - 将 `StrategyFramePlan` 中 `PassDesc::buffer_accesses` 自动纳入编译期 DAG（RAW/WAR/WAW 依赖边、拓扑排序、环检测与死 Pass 裁剪），并由 `CompiledRenderGraph::buffer_barriers_for_pass` 驱动 `RenderGraphExecutor` 的 `vk::BufferMemoryBarrier2` 发射。
  - 保留所有现有公共 API（含 `PlannedBarrier` 结构体字面量字段与 `alias_slot_of`）100% 向后兼容。
- **单元与 Lavapipe + VVL Sync2 回归测试**：
  - 在 `crates/unbound-3d-render/src/render_graph/mod.rs`、`aliasing.rs` 与 `crates/unbound-3d-render/tests/render_graph_aliasing_and_buffer_dag.rs` 中补充生命周期区间、显存节省统计、Buffer DAG 拓扑排序/环检测/未初始化读取拦截，以及同格式与跨格式真实 Lavapipe + VVL `SYNCHRONIZATION_VALIDATION` 零报错回归测试。

## 迁移步骤

1. 既有调用方无需改动，所有现有 `RenderGraphBuilder`、`CompiledRenderGraph`、`CanvasPool` 与 `RenderGraphExecutor` 公共接口完全向后兼容。
2. 需要显式在图构建期追踪 Buffer 依赖或声明瞬态 Buffer 时，可调用 `RenderGraphBuilder::import_buffer` / `create_transient_buffer` 与 `PassBuilder::read_buffer` / `write_buffer` / `read_write_buffer`。
3. 需要查询瞬态显存别名规划与显存节省指标时，可调用 `CompiledRenderGraph::memory_aliasing_plan()` / `transient_lifetimes()` / `alias_barriers_for_pass()` 或 `RenderGraphExecutor::last_memory_aliasing_plan()` / `unaliased_transient_vram_bytes()`。
