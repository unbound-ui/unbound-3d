---
id: 2026-12-27-r8-w2-unified-convergence
kind: new-system
crates:
  - unbound-3d-render
  - unbound-3d-pipelines
  - unbound-3d-host
summary: "R8 Wave-2 统一收束：收敛 render/pipelines 公开导出、将多帧在途环与持久化 Staging Ring 接入高频上传路径、把可选 Visibility Buffer 与 VSM 管线编排接入 DefaultPbrStrategy/PbrRenderer 并标注 AsyncCompute，同时在 Host 控制器补齐管线缓存落盘、执行后端切换与诊断只读查询。"
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-pipelines --test r8_integration_lavapipe
---

## 变更摘要

- **公开导出收敛（`unbound-3d-render` / `unbound-3d-pipelines`）**：
  - 在 `crates/unbound-3d-render/src/lib.rs` 顶层规范导出 `frame_ring` 模块及 `FrameInFlightRing`、`FrameInFlightConfig`、`FrameSlotTicket`、`StagingRingAllocator`、`StagingAllocation`、`DeferredResourceRetireQueue`、`AsyncComputeDiagnostics`、`PipelineCacheLoadOutcome`、`SegmentedSubmitConfig`、`SegmentedSubmitReport`、`QueueDomain` 与 `PlannedQfotBarrier`（同时在 `vk_helpers` 保留 `pub use crate::frame_ring` 兼容路径）。
  - 在 `crates/unbound-3d-pipelines/src/lib.rs` 顶层规范导出 `VisibilityBufferPart`、`ClusterCullPart`、`VsmPart`、`PbrExecutionBackend`、`PbrGeometryPath`、`PbrShadowPath`、`MainPbrMdiPart` 以及全部配套配置、计划 ID 与诊断类型。
- **多帧在途环与持久化 Staging Ring 高频上传接入**：
  - 为 `RenderGraphExecutor` 新增可选的 `FrameInFlightRing` 与 `StagingRingAllocator` 管理（`init_frame_ring`、`init_staging_ring`、`begin_frame_in_flight`、`allocate_frame_staging`、`reclaim_staging_up_to`、`wait_frame_ring_idle`），并在 `destroy` 中安全释放。
  - 为 `TextureStore` 新增 `upload_rgba8_with_staging_ring`，为 `VulkanBindlessPool` 新增 `upload_texture_rgba8_with_staging_ring` 与 `upload_texture_2d_with_staging_ring`，支持在录制命令缓冲期间零临时分配复用持久化 Staging Ring；既有同步辅助路径完整保留。
- **可选 Visibility Buffer 与 VSM 管线编排接入及 AsyncCompute 标注**：
  - 在 `DefaultPbrConfig` 与 `DefaultPbrStrategy` 中新增 `PbrGeometryPath`（`ClassicMainPbr` / `VisibilityBuffer`）与 `PbrShadowPath`（`Csm` / `Vsm`）切换配置以及 `set_r8_visibility_buffer` / `set_r8_vsm` 入口，与既有 `MainPbrMdiPart` / `CsmShadowPart` 和平共存。
  - 为 `VisibilityBufferPart::attach_to_plan` 与 `VsmPart::attach_to_plan` 自动对 `cluster_cull` 与 `vsm_mark_pages` Pass 标注 `PassQueueHint::AsyncCompute`（多队列硬件自动分离至 Async Compute 队列，Lavapipe 单队列环境安全折叠）。
  - 在 `PbrRenderer` 中补齐 `new_with_submit_and_pipeline_cache_path`、`async_compute_diagnostics`、`geometry_path` / `shadow_path` 切换以及可选 `VisibilityBufferPart` / `VsmPart` 挂载与销毁。
- **Host 控制器收束（`unbound-3d-host`）**：
  - 在 `crates/unbound-3d-host/src/strategy.rs` 为 `Viewport3DHostController` 补齐 `set_pipeline_cache_path` / `pipeline_cache_path`（在 `on_detach` 退出时自动执行原子落盘）、`set_pbr_execution_backend` / `pbr_execution_backend` 切换入口，以及 `async_compute_diagnostics` / `pipeline_cache_load_outcome` 只读查询接口；同步为 `CustomStrategyRunner` 补齐持久化管线缓存加载与落盘支持。

## 迁移步骤

1. 下游如需使用 R8 多帧在途环与持久化 Staging Ring，直接从 `unbound_3d_render` 顶层导入 `FrameInFlightRing`、`StagingRingAllocator`、`DeferredResourceRetireQueue` 即可，无需再穿透内部子模块。
2. 需要启用 Visibility Buffer 或 VSM 的场景，可在 `DefaultPbrStrategy` 上调用 `set_r8_visibility_buffer(Some(cfg))` / `set_r8_vsm(Some(cfg))`（或切换 `geometry_path` / `shadow_path`）；默认仍保持 `ClassicMainPbr` 与 `Csm` 零破坏兼容。
3. 宿主应用如需启用 `VkPipelineCache` 磁盘持久化与退出原子落盘，可在 `Viewport3DHostController` 上调用 `controller.set_pipeline_cache_path(Some(path))`，并通过 `controller.pipeline_cache_load_outcome()` 与 `controller.async_compute_diagnostics()` 读取运行时诊断。
