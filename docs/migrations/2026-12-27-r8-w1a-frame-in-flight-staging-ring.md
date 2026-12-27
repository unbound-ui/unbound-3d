---
id: 2026-12-27-r8-w1a-frame-in-flight-staging-ring
kind: new-system
crates:
  - unbound-3d-render
summary: 在 unbound-3d-render 新增基于 Vulkan 1.2 Timeline Semaphore 的多帧在途调度环（FrameInFlightRing）、持久化线性子分配上传环（StagingRingAllocator）与延迟资源退役队列（DeferredResourceRetireQueue）。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render --all-targets --features vvl-test-support -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-render --features vvl-test-support --test frame_ring_lavapipe
---

## 变更摘要

- **新增 `unbound_3d_render::vk_helpers::frame_ring`（`crates/unbound-3d-render/src/frame_ring.rs`，经 `crates/unbound-3d-render/src/vk_helpers.rs` 导出）**：
  - `FrameInFlightConfig` 与 `FrameInFlightRing`：默认 `frames_in_flight: 2`（严格校验 `2..=3`），基于 Vulkan 1.2 Timeline Semaphore 管理每帧槽位与单调递增 timeline 计数，提供 `begin_frame`、`signal_value_for_slot`、`wait_for_slot`、`wait_for_value`、`poll_completed_value`、`signal_submit_info`、`wait_submit_info`、`wait_idle` 与幂等显式 `destroy`，在 `DeviceContext::timeline_semaphore_enabled == false` 时 Fail-Fast 返回显式错误。
  - `StagingRingAllocator` 与 `StagingAllocation`：持有持久化映射 `HOST_VISIBLE | HOST_COHERENT` 的 `TRANSFER_SRC` 环形 `GpuBuffer`，支持按 2 的幂次对齐 `allocate(size, align, timeline_value)`、`write` / `allocate_and_write`、尾部自动回卷、超容量或未回收在途区域显式报错、`reclaim_up_to(completed_timeline)` 精准回收与显式 `destroy`。
  - `DeferredResourceRetireQueue<T>`：按 `retire_at_timeline` 挂起待销毁 GPU 资源，提供 `push`、`drain_completed` / `drain_completed_with`、`drain_all` / `drain_all_with` 以及 pending 计数与 timeline 边界查询。
- **新增 Lavapipe + VVL Sync2 集成测试（`crates/unbound-3d-render/tests/frame_ring_lavapipe.rs`）**：
  - 覆盖 `FrameInFlightConfig` 边界校验、`DeferredResourceRetireQueue` 精准按 timeline 释放、双帧/三帧 `vkQueueSubmit2` Timeline 推进、Staging Ring 子分配拷贝至 `DEVICE_LOCAL` 缓冲并回读校验、环形回卷复用与耗尽报错、延迟退役队列精准释放 GPU 缓冲以及禁用 Timeline Semaphore 时的 Fail-Fast 拒绝，全程 0 VVL Error、0 资源泄漏。

## 迁移步骤

1. 本次变更为纯增量新模块，不影响既有 `unbound-3d-render` API 或渲染管线行为。
2. 后续 R8 多帧并发渲染器与上传通道可直接引入 `unbound_3d_render::vk_helpers::frame_ring::{FrameInFlightConfig, FrameInFlightRing, StagingRingAllocator, DeferredResourceRetireQueue}`，在 `DeviceContext::with_timeline_semaphore_enabled(true)` 上接入 `vkQueueSubmit2` Timeline 同步与零每帧分配上传环。
