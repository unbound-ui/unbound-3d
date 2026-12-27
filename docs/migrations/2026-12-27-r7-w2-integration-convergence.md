---
id: 2026-12-27-r7-w2-integration-convergence
kind: new-system
crates:
  - unbound-3d-render
  - unbound-3d-pipelines
  - unbound-3d-host
summary: "R7 Wave-2 收束总装：将 W1-A 管线缓存持久化、W1-B Async Compute 队列拓扑、W1-C 主 PBR Bindless MDI 与 W1-D PbrRenderer 统一渲染图后端全链路合流并切换默认后端。"
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo nextest run --no-tests=fail -p unbound-3d-render -p unbound-3d-pipelines -p unbound-3d-host
---

## 变更摘要

- **主 PBR Bindless MDI 接入与 `PbrRenderer` 默认后端切换**：
  - 为 `MainPbrMdiPart` 新增 `build_injection(...) -> RenderResult<Option<MainPbrPassInjection>>`，并在 `DefaultPbrStrategy` 中新增 `MainPbrPassInjection::from_main_pbr_mdi(...)` 与 `DefaultPbrStrategy::set_main_pbr_mdi(...)`，支持将纯 Bindless MDI 管线、IndirectCount 绘制命令与缓冲屏障直接合流至 `main_hdr_pbr`。
  - 将 `PbrExecutionBackend` 默认值及 `PbrRenderer::new_internal` 默认后端由 `DirectLegacy` 切换为 `RenderGraphUnified`，同时完整保留 `DirectLegacy` 显式回退路径与向后兼容。
  - 在 `PbrRenderer::pre_render_unified` 中补齐 4x MSAA 外部解析目标绑定（`hdr_msaa_color` -> `resolve_target: hdr_color` + 外部 MSAA `hdr_depth`）以及 `shadow_depth` / `tonemap` 诊断统计对齐。
- **重 Compute Pass Async Compute 队列标注**：
  - 在 `StrategyFramePlan` 中新增 `pass_queue_hints: BTreeMap<String, PassQueueHint>`（`#[serde(default)]`）及 `set_pass_queue_hint` / `pass_queue_hint`，并在 `CompiledRenderGraph::from_strategy_plan_with_external_canvases_and_queue_hints` 中自动透传（执行器显式覆盖优先于计划标注）。
  - 为 `ddgi_*`（`clear_args` / `classify` / `trace_shade` / `atlas_update` / `relocate`）、`volumetric_cloud_shadow` 与 `volumetric_fog_inject` 自动标注 `PassQueueHint::AsyncCompute`：多队列硬件自动分离至 Async Compute 队列，Lavapipe 单队列环境自动折叠为同队列 Sync2 屏障。
  - 在 `crates/unbound-3d-render/src/lib.rs` 重新导出 `PassQueueHint` 与 `PassQueueHintOverride`。
- **`VkPipelineCache` 持久化全链路贯通与 `null()` 清零**：
  - 在 `crates/unbound-3d-render/src/lib.rs` 重新导出 `cache_store`。
  - 为 `RenderGraphExecutor` 新增 `set_pipeline_cache` / `clear_pipeline_cache`，并将持久化 `ShaderPipelineCache` 接入 `OffscreenGraphSession`（`new_with_persisted_pipeline_cache` / `new_with_pipeline_cache_path` / `save_pipeline_cache_to_path`）与 `PbrRenderer`（`new_with_persisted_pipeline_cache` / `new_with_pipeline_cache_path` / `export_pipeline_cache_bytes` / `save_pipeline_cache_to_path`）。
  - 消除 `crates/unbound-3d-render/src/render_graph/inspection.rs`、`crates/unbound-3d-pipelines/src/ibl_bake.rs` 与 `crates/unbound-3d-host/src/strategy.rs` 中残余的 `vk::PipelineCache::null()`。

## 迁移步骤

1. `PbrRenderer` 默认已启用 `PbrExecutionBackend::RenderGraphUnified`；如需回退至旧版直接录制路径，可显式调用 `renderer.set_execution_backend(PbrExecutionBackend::DirectLegacy)`。
2. 需要启用持久化管线缓存的宿主或工具链，可使用 `PbrRenderer::new_with_pipeline_cache_path(...)` 或 `OffscreenGraphSession::new_with_pipeline_cache_path(...)`，并在退出或首帧后调用 `save_pipeline_cache_to_path(...)` 原子落盘。
3. 使用 `DefaultPbrStrategy` 接入主 PBR Bindless MDI 时，调用 `strategy.set_main_pbr_mdi(&mdi_part, &bindings, &batches)` 即可自动注入 `main_hdr_pbr` 并保留 2D 云影等其它缓冲屏障。
