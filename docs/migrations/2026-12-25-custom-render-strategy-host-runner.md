---
id: 2026-12-25-custom-render-strategy-host-runner
kind: new-system
crates:
  - unbound-3d-host
adrs:
  - ADR-0003
summary: 在 unbound-3d-host 接入自定义 RenderStrategy 的 RenderGraphExecutor 真实 GPU 执行与 1:1 宿主呈现路径，并补齐自定义风格化策略与双视口混搭 Lavapipe 端到端回归（#178）。
verification:
  - cargo clippy -p unbound-3d-host --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-host --test stylized_dual_viewport_e2e
---

## 变更摘要

- `unbound-3d-host` 在 `SharedHostAssetPool` 新增内部绘制资源表构建方法 `build_draw_resource_table`，直接复用同设备共享显存池中的 `GpuMesh` VBO/IBO（多视口零重复上传），保留各视口 `SceneInstance` 的 64 位 `RenderLayerMask` 与可见性。
- `unbound-3d-host` 新增 `CustomStrategyRunner`，基于 `unbound-3d-render` 公开底座（`RenderGraphExecutor`、`ShaderPipelineCache`、`record_draw_command`、`record_dispatch_compute`）在宿主 `pre_render` 中完整执行声明式 Graphics + Compute 多 Pass 计划，并在宿主 `HostManaged` 动态渲染通道内通过 1:1 全屏采样管线呈现 `output_canvas`（支持含 stencil 方面的宿主深度格式与按帧代数安全延迟回收）。
- 新增 `crates/unbound-3d-host/tests/stylized_dual_viewport_e2e.rs` 及 5 套自定义 Slang 着色器与预编译 SPIR-V / 反射资产，端到端验证自定义风格化 `RenderStrategy` 与 `DefaultPbrStrategy` 同进程双视口显存共享、零串帧与 `SrgbEncodedUnorm8` 出口契约。

## 迁移步骤

1. 既有使用 `DefaultPbrStrategy` 或仅声明清屏 Pass 的自定义 `RenderStrategy` 宿主调用方保持 100% 向后兼容，无需改动。
2. 当自定义 `RenderStrategy` 在 `StrategyFramePlan` 中声明实际 `pipelines` 与 Pass `commands` 时，需确保其 `output_canvas` 的 `CanvasUsage` 包含 `CanvasUsage::SAMPLED`，以便宿主 `record_pass` 将策略输出 1:1 呈现至视口目标。

## 验证要点

- 运行 `cargo clippy -p unbound-3d-host --all-targets -- -D warnings` 确认零告警。
- 运行 `UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-host --test stylized_dual_viewport_e2e` 确认单视口自定义风格化管线、同进程双视口混搭与 `DeviceLost` 恢复均在 Lavapipe 上稳定通过。
