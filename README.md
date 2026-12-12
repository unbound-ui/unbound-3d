# unbound-3d

面向 `unbound-ui` 生态的独立跨平台 Rust + Vulkan 1.3 3D 渲染引擎与 3D UI 控件工作区。

## 工作区结构（4+1）

- `crates/unbound-3d-core`：纯 CPU、零 Vulkan 依赖的核心数据契约与几何算法单一事实源（`PbrVertex`、`PbrMaterial`、`MeshData`、`OrbitCamera`、`UpAxis`、`DebugShadingMode` 12 模式、`LightingConfig`、`RenderQualityTier`、`Aabb`）。
- `crates/unbound-3d-render`：Vulkan 1.3 Metallic-Roughness PBR、程序化棚拍 IBL、PCF 阴影、HDR + ACES 合成与调试着色渲染内核（支持 Mesa Lavapipe 无头像素回归）。
- `crates/unbound-3d-host`：对接 `unbound-ui` `CustomViewportPass` v2 契约的薄宿主桥接层，维护线程安全 CPU 影子状态与 `DeviceLost` 确定性恢复（不反向依赖 `unbound-3d-ui`）。
- `crates/unbound-3d-ui`：零直接 Vulkan 依赖的 3D UI 7 控件套件（`Viewport3D`、`OrientationGizmo3D`、`Viewport3DToolbar`、`Viewport3DStatsOverlay`、`Viewport3DScaleBar`、`Viewport3DCameraInspector`、`LightDirectionPad3D`）与 `Viewport3DState` / `Viewport3DController`（可选 `host-bridge` 特性一键同步至 `unbound-3d-host`）。
- `apps/sandbox`：官方交互式 3D Showcase 应用与 Lavapipe L3 离屏视觉回归展台（内置 3 种程序化几何体预设、多子网格 Alpha、程序化 PBR/MatCap 贴图、12 种调试着色模式、`YUp`/`ZUp` 切换与 0-FPS 休眠契约）。

## 运行官方 3D Showcase 与测试分区

```bash
# 运行官方 3D Showcase
cargo run -p unbound-3d-sandbox

# 按声明式分区运行测试（详见 .pengj-templates/test-partitions.toml）
just test-part core
just test-part ui
just test-part ui-host-bridge
just test-part render
just test-part host
```

## 架构文档与工具链

- 架构决策记录：`docs/adr/0001-architecture-and-render-contract.md`、`docs/adr/0002-four-layer-architecture-and-3d-showcase.md`
- 领域术语表：`GLOSSARY.md`
- 工具链：Rust `nightly` · `edition = "2024"` · `cargo-nextest`
- CI 与提交门禁由 `.github/workflows/gate.yml` 与 `.github/workflows/ci.yml` 托管。
