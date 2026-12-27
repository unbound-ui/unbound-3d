---
id: 2026-12-27-r8-fix2-async-compute-history-init
kind: new-system
crates:
  - unbound-3d-render
summary: 修复 Async Compute 首段录制历史画布初始化的队列族合规缺陷，将历史画布清零固定约束在 Graphics 队列域并补齐跨队列 Timeline Semaphore 与 QFOT 同步。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render --all-targets --features vvl-test-support -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-render --features vvl-test-support --test async_compute_graph_lavapipe
---

## 变更摘要

- **历史画布初始化队列族放置规划（`crates/unbound-3d-render/src/render_graph/executor.rs`、`canvas_pool.rs`、`mod.rs`）**：
  - 新增 `CanvasPool::needs_history_previous_init` 以仅在历史画布前帧尚未初始化时触发预清零，避免稳态帧产生冗余提交。
  - 新增 `HistoryInitPlacement`、`PendingHistoryInitSpec`、`HistoryInitQfotTransfer`、`HistoryInitSegmentPlan` 与 `plan_history_init_submission`，彻底禁止向 `QueueDomain::AsyncCompute` 命令缓冲录制 `pending_history_inits`（消除 compute-only 队列录制 `vkCmdClearDepthStencilImage` 违反 `VUID-vkCmdClearDepthStencilImage-commandBuffer-cmdpool` 的问题）。
  - 当所有待初始化历史画布的首次消费段均不早于首个 `QueueDomain::Graphics` 段时，固定将其录制在首个 Graphics 段起始处；若首个消费段是 `QueueDomain::AsyncCompute`（或整图无 Graphics 段），则在分段循环之前插入独立的 Graphics 预初始化提交，通过 Graphics Timeline Semaphore 同步至消费段（同时平移后续 Graphics 段信号/等待值），并在独立计算队列族启用时自动配对发射 `graphics_qf -> compute_qf` QFOT Release/Acquire 屏障。
- **回归测试（`crates/unbound-3d-render/tests/async_compute_graph_lavapipe.rs`）**：
  - 新增 `history_init_planner_never_records_into_async_compute_segment` 拓扑单测，覆盖 AsyncCompute 首段消费、延迟至首个 Graphics 段、Graphics 首段移交 AsyncCompute 消费与纯 AsyncCompute 图四种场景。
  - 新增 `lavapipe_vvl_sync2_async_compute_first_segment_with_depth_and_color_history_init` Lavapipe + Vulkan 1.3 + VVL Sync2 集成测试，验证首段为 `AsyncCompute` 且同时存在深度/彩色历史画布初始化时的首帧预初始化、稳态次帧复用与延迟至 Graphics 段初始化全程 0 VVL Error。

## 迁移步骤

1. 既有 `RenderGraphExecutor::execute_plan_segmented` 调用方完全向后兼容，无需调整接口。
2. 若上层测试或诊断需检查历史画布分段初始化策略，可直接从 `unbound_3d_render::render_graph` 导入 `plan_history_init_submission` 与 `HistoryInitPlacement`。
