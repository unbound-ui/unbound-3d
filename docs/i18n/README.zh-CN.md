# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](../../LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](../../rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](../adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](../../.github/workflows/gate.yml)

[English](../../README.md) | **简体中文** | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md) | [Español](./README.es.md) | [Deutsch](./README.de.md) | [Français](./README.fr.md)

面向 `unbound-ui` 生态的独立跨平台 Rust + Vulkan 1.3 3D 渲染引擎与 3D UI 控件工作区。

## 核心特性

- **Metallic-Roughness PBR 与程序化棚拍 IBL**：基于 Cook-Torrance GGX 着色模型，严格区分 sRGB（`BaseColor`/`Emissive`）与线性（`Normal`/`ORM`：`R=AO, G=Roughness, B=Metallic`）采样；支持独立 U/V 寻址（含 `MirroredRepeat`）、`Opaque` / `Mask` / 由远及近 `Blend` 子网格排序、`double_sided` 双面渲染、内置程序化棚拍 IBL 与预积分 BRDF LUT，并预留 `EnvironmentSource::ExternalCubemap` 外部环境扩展口。
- **阴影、Reverse-Z 与 HDR 合成**：单向主光 PCF 阴影、Reverse-Z 深度配合 `Auto` / `Manual` 裁剪面（`ClipPlaneMode`）、线性 HDR（`R16G16B16A16_SFLOAT`）渲染与 ACES Filmic Tonemap、4x MSAA、动态 `render_scale`，以及与宿主 RGBA8 严格闭环的 `SrgbEncodedUnorm8` 离屏合成契约。
- **三档画质配置**：`Preview`（关闭阴影、1x MSAA、`0.75` 渲染缩放）、`Studio`（默认：`1024²` 主光 PCF 阴影、4x MSAA、`1.0` 缩放）与 `Ultra`（`2048²` 主光 PCF 阴影、4x MSAA、`1.0` 缩放）。
- **零拷贝几何与逐帧动画热更新**：严格 64 字节对齐的 `#[repr(C)]` `PbrVertex`、`SimpleMeshUpload` 零材质快速上传（自动补齐单位正交切线），以及面向 `FrameVertexUpdate` 的多帧环形缓冲 `vbo_ring`（热更顶点无需重建 IBO）。
- **单向无环 4+1 架构与 0-FPS 休眠契约**：纯 CPU `unbound-3d-core` 单一事实源、零直接 Vulkan 依赖的 `unbound-3d-ui` 控件套件、独立解耦的 `unbound-3d-host`（`CustomViewportPass` v2 + 线程安全 CPU 影子状态 + `DeviceLost` 确定性恢复）、只读 `view()` 0-FPS 静止休眠契约，以及 Mesa Lavapipe 无头像素回归（`UNBOUND_TEST_GPU=cpu`）。

## 工作区结构（4+1）

依赖拓扑严格单向无环：`unbound-ui` 永不依赖 `unbound-3d`，`unbound-3d-host` 永不依赖 `unbound-3d-ui`。

| Crate / 路径 | 定位 | 核心类型与能力 | 架构约束 |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](../../crates/unbound-3d-core) | 纯 CPU 核心数据契约与几何算法（单一事实源） | `PbrVertex`、`PbrMaterial`、`MeshData`、`SimpleMeshUpload`、`OrbitCamera`、`UpAxis`、`ClipPlaneMode`、`DebugShadingMode`（12 模式）、`LightingConfig`、`RenderQualityTier`、`Aabb`、`FrameVertexUpdate` | 零 Vulkan 依赖；毫秒级纯 CPU 单测 |
| [`crates/unbound-3d-render`](../../crates/unbound-3d-render) | Vulkan 1.3 PBR 与调试着色渲染内核 | Metallic-Roughness PBR、程序化棚拍 IBL、PCF 阴影、Reverse-Z 深度、HDR + ACES 色调映射、`vbo_ring`、12 种调试着色模式 | 最小依赖（`ash`、`bytemuck`、`unbound-3d-core`）；支持 Mesa Lavapipe 无头回归 |
| [`crates/unbound-3d-host`](../../crates/unbound-3d-host) | `unbound-ui` 薄宿主桥接层（`CustomViewportPass` v2） | `pre_render` + `record_pass` 两阶段录制、`Viewport3DHostController`、线程安全 CPU 影子状态、`DeviceLost` 确定性恢复、`vram_bytes` 显存诊断 | 严禁反向依赖 `unbound-3d-ui` |
| [`crates/unbound-3d-ui`](../../crates/unbound-3d-ui) | 3D UI 7 控件套件、状态机与通用事件控制器 | 7 个 3D UI 控件（见下表）、`Viewport3DState`、`Viewport3DDisplaySettings`、`Viewport3DController`、`Viewport3DNavigationPreset`（`Standard` / `Blender` / `Maya`） | 默认零直接 Vulkan 依赖；可选 `host-bridge` 特性一键同步至 `unbound-3d-host` |
| [`apps/sandbox`](../../apps/sandbox) | 官方交互式 3D Showcase 与 L3 视觉回归展台 | 3 种程序化几何体预设（`TorusKnot`、`UvSphere`、`BeveledCube`）、多子网格 Alpha、程序化 PBR/MatCap 贴图、12 种调试模式、`YUp`/`ZUp` 切换、0-FPS 休眠 | 集成全部 4 层 crate、`host-bridge` 与 `OffscreenTestHarness` |

## 3D UI 控件套件（7 控件）

`unbound-3d-ui` 直接绑定 `unbound-3d-core` 单一事实源，完整提供 7 个可组合 3D UI 控件以及 `Viewport3DState` / `Viewport3DController`。其中 `OrientationGizmo3D`、`Viewport3DPointerTracker`、`OrbitCamera` 与 `Viewport3DNavigationPreset` 支持脱离 `Viewport3D` 容器独立复用。

| 控件 | 分类 | 说明 |
| --- | --- | --- |
| `Viewport3D` | 主视口容器 | 3D 主视口，内置指针/手势追踪、`Standard`/`Blender`/`Maya` 导航预设与 HUD 锚点 |
| `OrientationGizmo3D` | 内嵌 HUD | 六向交互方向球，适配 `YUp`/`ZUp` 坐标系并支持平滑视角过渡 |
| `Viewport3DToolbar` | 内嵌 HUD | 快捷工具栏，循环切换全部 12 种 `DebugShadingMode`、投影模式与相机检视器开关 |
| `Viewport3DStatsOverlay` | 内嵌 HUD | 可折叠的实时帧率与场景统计信息叠层 |
| `Viewport3DScaleBar` | 内嵌 HUD | 动态世界空间比例尺，支持低至 `1e-6` 的微米级尺度 |
| `Viewport3DCameraInspector` | 独立侧边检视器 | 相机姿态、FOV、视距、投影模式及对数刻度 `Auto`/`Manual` 近远裁剪面调节 |
| `LightDirectionPad3D` | 独立侧边检视器 | 半球主光方向盘、曝光、IBL 旋转/强度滑条，以及线框色板与材质调试覆盖 |

为 `unbound-3d-ui` 启用可选特性 `host-bridge` 后，可通过 `sync_state_to_host_controller` / `Viewport3DStateHostExt` 一键无损同步状态至 `Viewport3DHostController`。

## 调试着色模式（12 模式）

`DebugShadingMode::ALL` 完整覆盖 11 种诊断着色模式与 1 种单槽 `MatCap` 兼容模式：

| 模式 | 用途 |
| --- | --- |
| `SolidLit` | 完整 Metallic-Roughness PBR + 程序化棚拍 IBL + 主光阴影（默认） |
| `Wireframe` | 纯线框渲染 |
| `Normals` | 世界空间法线可视化（`N * 0.5 + 0.5`） |
| `PointCloud` | 顶点点云可视化 |
| `Faceted` | 基于屏幕空间导数的平直刻面着色 |
| `SolidWithWireframe` | 实体 PBR 光照叠加线框 |
| `UvChecker` | UV 棋盘格拉伸与接缝诊断 |
| `Tangent` | 切线向量与副切线手性可视化 |
| `VertexColor` | 原始顶点色直出 |
| `Depth` | 线性化深度缓冲可视化 |
| `Overdraw` | 叠加混合过度绘制热力图 |
| `MatCap` | 单槽球面环境映射（MatCap）兼容模式 |

## 快速开始与测试分区

### 运行官方 3D Showcase

```bash
cargo run -p unbound-3d-sandbox
```

### 运行声明式测试分区

测试分区定义于 [`.pengj-templates/test-partitions.toml`](../../.pengj-templates/test-partitions.toml)，统一通过 `just` 与 `cargo-nextest` 执行：

```bash
# 纯 CPU 分区（无需 Vulkan 运行时）
just test-part core
just test-part ui
just test-part ui-host-bridge

# Vulkan 1.3 无头回归分区（通过 UNBOUND_TEST_GPU=cpu 使用 Mesa Lavapipe）
just test-part render
just test-part host
```

## 架构文档与术语表

- **ADR-0001**：[工作区架构、`SrgbEncodedUnorm8` 离屏色彩契约与 v1.0 渲染能力边界](../adr/0001-architecture-and-render-contract.md)
- **ADR-0002**：[四层工作区拓扑、零直接 Vulkan 3D UI 约束与官方 3D Showcase 定位](../adr/0002-four-layer-architecture-and-3d-showcase.md)
- **领域术语表**：[`GLOSSARY.md`](../../GLOSSARY.md)

## 工具链与环境要求

- **Rust**：`nightly` 工具链（`edition = "2024"`，详见 [`rust-toolchain.toml`](../../rust-toolchain.toml)），包含 `rustfmt` 与 `clippy`
- **测试与任务工具**：`cargo-nextest`、`just`（`>= 1.56.0`）
- **图形与无头 CI**：支持 Vulkan 1.3 的 GPU 驱动，或 Mesa Lavapipe（`mesa-vulkan-drivers`、`libvulkan1`、`vulkan-tools`、`glslc`、`spirv-tools`）配合 `UNBOUND_TEST_GPU=cpu`
- **CI 与提交门禁**：由 [`.github/workflows/gate.yml`](../../.github/workflows/gate.yml) 与 [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) 托管

## 贡献指南

仓库克隆、只读环境体检（`doctor`）与自动化环境初始化（`setup`）请查阅 [`CONTRIBUTING.md`](../../CONTRIBUTING.md)。

## 开源许可

本项目采用双许可协议，您可任选其一使用：

- [MIT License](../../LICENSE-MIT)
- [Apache License, Version 2.0](../../LICENSE-APACHE)
