---
id: 2026-12-27-r7-w1b-async-compute-topology
kind: new-system
crates:
  - unbound-3d-render
summary: 实现 RenderGraph Async Compute 队列拓扑（QueueDomain、CrossQueueSyncPoint、成对 PlannedQfotBarrier）、按队列域隔离的瞬态别名池、vkQueueSubmit2 + Timeline Semaphore 分段提交与 Lavapipe 单队列优雅降级，并补充 Sync2 + Timeline Semaphore VVL 端到端回归测试。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render --all-targets --features vvl-test-support -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-render --features vvl-test-support --test async_compute_graph_lavapipe
  - cargo test -p unbound-3d-render --lib
---

## 变更摘要

- **能力探测与降级诊断（`vk_helpers.rs`）**：
  - 新增 `AsyncComputeCapabilities`、`AsyncComputeMode`、`AsyncComputeFallbackReason`、`AsyncComputeDiagnostics`、`probe_async_compute_capabilities(...)` 与 `resolve_async_compute_mode(...)`。
  - 扩展 `DeviceContext` 支持独立计算队列绑定 `with_compute_queue(...)`、`with_timeline_semaphore_enabled(...)`、`effective_compute_queue()` 与 `resolve_async_compute_mode(...)`。
  - 在 CPU/Lavapipe 或缺少独立 Compute 队列族、Timeline Semaphore、Sync2 特性时自动输出确定性降级原因并回落至 `SingleQueueFallback`。
- **Pass 队列提示契约（`contract/pass_desc.rs`）**：
  - 新增 `PassQueueHint { Auto, Graphics, AsyncCompute }`（默认 `Auto`）与 `#[serde(default)]` 覆盖描述 `PassQueueHintOverride`，并在 `PassDesc` 提供 `default_queue_hint()` / `resolve_queue_hint(...)`。
  - **Wave-1 写入栅栏兼容说明**：仓内 `unbound-3d-pipelines`（103 处）、`unbound-3d-host`（19 处）及外部测试（66 处）存在 188 处未带 `..Default::default()` 的 `PassDesc` 详尽字面量构造。为严格遵守 R7 Wave-1 文件写入栅栏（不触碰下游 crate），本工单通过 `PassQueueHintOverride`、`PassBuilder::queue_hint(...)`、`CompiledRenderGraph::from_strategy_plan_with_queue_hints(...)` 与 `RenderGraphExecutor::set_pass_queue_hint(s)` 无破坏接线；后续 Wave-2 放开下游栅栏后可将 `#[serde(default)] pub queue_hint: PassQueueHint` 直接提升为 `PassDesc` 字段。
- **RenderGraph 跨队列拓扑、别名隔离与分段执行（`render_graph/{mod,aliasing,executor}.rs`）**：
  - `render_graph/mod.rs`：编译器按 `QueueDomain` 划分 `CompiledSubmissionSegment`，为跨队列图像/缓冲交接生成 `CrossQueueSyncPoint` 与成对 `PlannedQfotBarrier`（生产者 `Release` + 消费者 `Acquire`），并在 `merge_readonly` 合并时尊重队列域边界。
  - `render_graph/aliasing.rs`：新增 `QueueDomain`、`memory_pool_key_for_domain`、`memory_pool_key_for_cross_queue`、`DomainAliasingInput` 与 `plan_transient_memory_aliasing_by_domain`，按 `(QueueDomain, is_cross_queue)` 严格隔离瞬态内存别名池与瞬态槽位，杜绝跨队列内存覆盖。
  - `render_graph/executor.rs`：新增 `SegmentedSubmitConfig`、`SegmentedSubmitReport` 与 `execute_plan_segmented(...)`，使用 `vkQueueSubmit2` + Timeline Semaphore 执行分段提交；同队列族（如 Lavapipe）自动将 QFOT 屏障折叠为同队列 Sync2 屏障（`VK_QUEUE_FAMILY_IGNORED`），并提供 `force_same_queue_timeline_segments` 开关用于在单队列设备上验证多段 Timeline Semaphore 提交路径。
- **VVL 测试底座与端到端回归（`vvl_test_support.rs`、`tests/async_compute_graph_lavapipe.rs`）**：
  - `VvlHarnessConfig` 新增 `enable_timeline_semaphore`（默认 `true`）及 `with_timeline_semaphore(...)`，设备初始化自动探测并启用 Vulkan 1.2 Timeline Semaphore 及可选独立计算队列。
  - 新增 `tests/async_compute_graph_lavapipe.rs`，覆盖降级决策矩阵、`PassQueueHint` 序列化与解析、编译器分段/同步点/QFOT 成对与折叠、别名域隔离，以及 Lavapipe + VVL Sync2 + Timeline Semaphore 端到端计算与像素读回回归（0 VVL Error）。

## 迁移步骤

1. 本次变更为向后兼容增量能力，所有既有 `StrategyFramePlan` 与 `RenderGraphExecutor::execute_plan*` 调用方无需修改即可继续运行。
2. 需要启用异步计算调度的 Pass，可通过 `RenderGraphExecutor::set_pass_queue_hint("pass_name", PassQueueHint::AsyncCompute)` 配合 `execute_plan_segmented(...)` 接入。
