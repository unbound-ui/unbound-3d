---
id: 2026-12-13-custom-viewport-pass-v2-and-ui-crate
kind: new-system
crates:
  - unbound-3d-core
  - unbound-3d-host
  - unbound-3d-ui
adrs:
  - ADR-0001
  - ADR-0002
summary: 确立四层架构、CustomViewportPass v2 宿主桥接与零直接 Vulkan 依赖的 unbound-3d-ui 控件套件。
verification:
  - cargo check --workspace
  - cargo nextest run -p unbound-3d-host -p unbound-3d-ui
---

## 变更摘要

- `unbound-3d-core` 统一相机与上轴单一事实源（`OrbitCamera`、`UpAxis`、`ViewPreset`、`ProjectionMode`、`CameraConstraints`、`CameraPresetTransition`）。
- `unbound-3d-host` 提供基于 `unbound-ui` `CustomViewportPass` v2 契约的 `Unbound3DViewportPass` 与 `Viewport3DHostController`，完整实现 `on_attach`、`on_detach`、`vram_bytes` 与 `DeviceLost` 恢复闭环。
- 新增 `unbound-3d-ui`（零直接 `ash`/Vulkan 依赖），提供 `Viewport3DState`、`Viewport3DController`、`emit_viewport_3d`、工具栏、方向指示器、光照方向盘、比例尺、相机检视器与性能 HUD 等可复用组件。

## 迁移步骤

1. 在宿主应用注册 `Unbound3DViewportPass` 工厂以接入 `CustomViewportPass` v2 生命周期，并通过 `Viewport3DHostController` 推送相机、材质与网格状态。
2. 在 UI 层改用 `unbound-3d-ui` 提供的 `Viewport3DState`、`Viewport3DController` 与 `emit_viewport_3d`，移除应用内重复维护的轨道相机或视口交互状态机。
3. 直接从 `unbound-3d-core`（或 `unbound-3d-ui` 重导出）引用 `OrbitCamera` 与 `UpAxis`。

## 验证要点

- 运行 `cargo check --workspace` 确认四层依赖边界与类型对齐无报错。
- 运行 `cargo nextest run -p unbound-3d-host -p unbound-3d-ui` 验证宿主桥接与视口交互回归测试通过。
