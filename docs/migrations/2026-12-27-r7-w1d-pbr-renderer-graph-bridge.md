---
id: 2026-12-27-r7-w1d-pbr-renderer-graph-bridge
kind: new-system
crates:
  - unbound-3d-pipelines
summary: "R7 W1-D：为 PbrRenderer 新增 PbrExecutionBackend（DirectLegacy / RenderGraphUnified）统一执行后端，并在 DefaultPbrStrategy 中预留 MainPbrPassInjection 主 PBR Pass 注入点。"
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-pipelines --test pbr_strategy_and_parity
  - cargo test -p unbound-3d-pipelines --lib strategy::tests
---

## 变更摘要

- **`PbrRenderer` 统一执行后端桥接（`crates/unbound-3d-pipelines/src/renderer.rs`）**：
  - 新增 `PbrExecutionBackend { DirectLegacy, RenderGraphUnified }` 枚举，默认保持 `DirectLegacy` 以保证向后兼容与零回归，并提供 `execution_backend()`、`set_execution_backend(...)`、`unified_strategy()`、`unified_strategy_mut()`、`unified_executor()` 及统一执行器观测接口（`unified_frame_count`、`unified_transient_slot_count`、`unified_transient_heap_count`）。
  - 在 `RenderGraphUnified` 模式下，`PbrRenderer::pre_render` 自动将当前帧输入与光照/阴影/天空/Bloom/后处理配置同步至内部 `DefaultPbrStrategy`，生成完整 `StrategyFramePlan`，并通过 `RenderGraphExecutor::execute_plan_with_buffers` 复用 R5/R6 Pass 编排、Transient 显存别名与 Bindless 缓冲 Synchronization2 屏障。
  - `vram_bytes()` 与 `destroy()` 完整纳入 `unified_executor` 的显存统计与资源回收生命周期，确保零泄露与零 VVL 告警。
- **主 PBR Pass 注入点（`crates/unbound-3d-pipelines/src/strategy.rs`）**：
  - 新增 `MainPbrPassInjection` 及 `DefaultPbrStrategy::{set_main_pbr_injection, main_pbr_injection, clear_main_pbr_injection, set_clear_color, clear_color}`，支持注入自定义主 PBR 图形管线、绘制命令（自动重映射局部管线句柄）、Bindless 缓冲访问、额外 Canvas 访问与清屏色，并在配置入口执行 Fail-Fast 校验。
  - 完整保留 `aedfead2`（R6-FIX-4）新增的 2D 云影消费句柄与投影参数自动透传逻辑，当 `MainPbrPassInjection` 与 2D 云影同时启用时，两者缓冲访问声明自动合并且互不覆盖，为 Wave-2 接入 `MainPbrMdiPart` 铺平道路。
- **一致性与接线回归测试（`crates/unbound-3d-pipelines/tests/pbr_strategy_and_parity.rs`）**：
  - 补充 `DirectLegacy` 与 `RenderGraphUnified` 双后端同场景（含 Preview/Studio/Ultra 三档画质、天空大气 + Bloom 及 HDR 线性回读）像素一致性回归测试。
  - 补充 `MainPbrPassInjection` 校验、管线句柄重映射、与 2D 云影并存接线单测，以及 `RenderGraphUnified` 下带 Bindless 缓冲屏障的 Lavapipe VVL 集成测试。

## 迁移步骤

1. 既有调用方无需改动，`PbrRenderer` 默认继续使用 `PbrExecutionBackend::DirectLegacy`。
2. 需要启用统一 RenderGraph 执行后端的调用方，可调用 `renderer.set_execution_backend(PbrExecutionBackend::RenderGraphUnified)`，并可通过 `renderer.unified_strategy_mut()` 配置 R5/R6 策略或主 PBR 注入点。
3. Wave-2 接入 `MainPbrMdiPart` 时，可通过构造 `MainPbrPassInjection` 并调用 `strategy.set_main_pbr_injection(Some(injection))` 无痛替换 `main_hdr_pbr` 的管线、绘制命令与缓冲访问声明。
