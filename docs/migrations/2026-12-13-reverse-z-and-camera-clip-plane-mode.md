---
id: 2026-12-13-reverse-z-and-camera-clip-plane-mode
kind: new-system
crates:
  - unbound-3d-core
  - unbound-3d-render
  - unbound-3d-ui
adrs:
  - ADR-0001
  - ADR-0002
summary: 为 OrbitCamera 引入 Auto/Manual ClipPlaneMode 与 1e-6 尺度地板，主渲染通道升级 Reverse-Z 深度并补齐相机检视器控件。
verification:
  - cargo check --workspace
  - cargo nextest run -p unbound-3d-core -p unbound-3d-render -p unbound-3d-ui
---

## 变更摘要

- `unbound-3d-core` 为 `OrbitCamera` 新增 `ClipPlaneMode`（默认 `ClipPlaneMode::Auto`）并将相机与包围盒尺度地板下探至 `1e-6`，支持微米级至公里级跨尺度资产观察。
- `unbound-3d-render` 主渲染通道升级为 Reverse-Z 深度缓冲，并解除阴影与辅助网格的尺度地板限制。
- `unbound-3d-ui` 相机检视器支持 `Auto`/`Manual` 裁剪面切换，并在视口工具栏提供相机检视器折叠入口。

## 迁移步骤

1. 若下游手动构造 `OrbitCamera` 或覆盖近/远裁剪面，请显式设置 `clip_mode`（`ClipPlaneMode::Auto` 或 `ClipPlaneMode::Manual`）。
2. 若下游自定义着色器或后处理读取 `unbound-3d-render` 主通道深度缓冲，需适配 Reverse-Z 深度约定（近平面 `1.0`、远平面 `0.0`，深度比较为 `GREATER_OR_EQUAL`）。
3. 如使用 `unbound-3d-ui` 相机检视器与工具栏，可直接使用内置裁剪面模式事件，无需再在外层单独维护裁剪面表单。

## 验证要点

- 运行 `cargo check --workspace` 确认所有 `OrbitCamera` 构造与字段访问无编译错误。
- 运行 `cargo nextest run -p unbound-3d-core -p unbound-3d-render -p unbound-3d-ui` 验证 Reverse-Z 与裁剪面测试通过。
