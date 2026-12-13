# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](../../LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](../../rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](../adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](../../.github/workflows/gate.yml)

[English](../../README.md) | [简体中文](./README.zh-CN.md) | **繁體中文** | [日本語](./README.ja.md) | [한국어](./README.ko.md) | [Español](./README.es.md) | [Deutsch](./README.de.md) | [Français](./README.fr.md)

面向 `unbound-ui` 生態系的獨立跨平台 Rust + Vulkan 1.3 3D 渲染引擎與 3D UI 元件工作區。

## 核心特性

- **Metallic-Roughness PBR 與程序化棚拍 IBL**：採用 Cook-Torrance GGX 著色模型，嚴格區分 sRGB（`BaseColor`/`Emissive`）與線性（`Normal`/`ORM`：`R=AO, G=Roughness, B=Metallic`）取樣；支援獨立 U/V 定址（含 `MirroredRepeat`）、`Opaque` / `Mask` / 由遠至近 `Blend` 子網格排序、`double_sided` 雙面渲染、內建程序化棚拍 IBL 與預積分 BRDF LUT，並預留 `EnvironmentSource::ExternalCubemap` 外部環境擴充介面。
- **陰影、Reverse-Z 與 HDR 合成**：單向主光 PCF 陰影、Reverse-Z 深度搭配 `Auto` / `Manual` 裁剪面（`ClipPlaneMode`）、線性 HDR（`R16G16B16A16_SFLOAT`）渲染與 ACES Filmic Tonemap、4x MSAA、動態 `render_scale`，以及與宿主 RGBA8 嚴格閉環的 `SrgbEncodedUnorm8` 離屏合成契約。
- **三檔畫質配置**：`Preview`（關閉陰影、1x MSAA、`0.75` 渲染縮放）、`Studio`（預設：`1024²` 主光 PCF 陰影、4x MSAA、`1.0` 縮放）與 `Ultra`（`2048²` 主光 PCF 陰影、4x MSAA、`1.0` 縮放）。
- **零拷貝幾何與逐幀動畫熱更新**：嚴格 64 位元組對齊的 `#[repr(C)]` `PbrVertex`、`SimpleMeshUpload` 零材質快速上傳（自動補齊單位正交切線），以及面向 `FrameVertexUpdate` 的多幀環形緩衝 `vbo_ring`（熱更新頂點無需重建 IBO）。
- **單向無環 4+1 架構與 0-FPS 休眠契約**：純 CPU `unbound-3d-core` 單一事實來源、零直接 Vulkan 依賴的 `unbound-3d-ui` 元件套件、獨立解耦的 `unbound-3d-host`（`CustomViewportPass` v2 + 執行緒安全 CPU 影子狀態 + `DeviceLost` 確定性恢復）、唯讀 `view()` 0-FPS 靜止休眠契約，以及 Mesa Lavapipe 無頭像素回歸（`UNBOUND_TEST_GPU=cpu`）。

## 工作區結構（4+1）

依賴拓撲嚴格單向無環：`unbound-ui` 永不依賴 `unbound-3d`，`unbound-3d-host` 永不依賴 `unbound-3d-ui`。

| Crate / 路徑 | 定位 | 核心型別與能力 | 架構約束 |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](../../crates/unbound-3d-core) | 純 CPU 核心資料契約與幾何演算法（單一事實來源） | `PbrVertex`、`PbrMaterial`、`MeshData`、`SimpleMeshUpload`、`OrbitCamera`、`UpAxis`、`ClipPlaneMode`、`DebugShadingMode`（12 模式）、`LightingConfig`、`RenderQualityTier`、`Aabb`、`FrameVertexUpdate` | 零 Vulkan 依賴；毫秒級純 CPU 單元測試 |
| [`crates/unbound-3d-render`](../../crates/unbound-3d-render) | Vulkan 1.3 PBR 與除錯著色渲染核心 | Metallic-Roughness PBR、程序化棚拍 IBL、PCF 陰影、Reverse-Z 深度、HDR + ACES 色調映射、`vbo_ring`、12 種除錯著色模式 | 最小依賴（`ash`、`bytemuck`、`unbound-3d-core`）；支援 Mesa Lavapipe 無頭回歸 |
| [`crates/unbound-3d-host`](../../crates/unbound-3d-host) | `unbound-ui` 薄宿主橋接層（`CustomViewportPass` v2） | `pre_render` + `record_pass` 兩階段錄製、`Viewport3DHostController`、執行緒安全 CPU 影子狀態、`DeviceLost` 確定性恢復、`vram_bytes` 顯存診斷 | 嚴禁反向依賴 `unbound-3d-ui` |
| [`crates/unbound-3d-ui`](../../crates/unbound-3d-ui) | 3D UI 7 元件套件、狀態機與通用事件控制器 | 7 個 3D UI 元件（見下表）、`Viewport3DState`、`Viewport3DDisplaySettings`、`Viewport3DController`、`Viewport3DNavigationPreset`（`Standard` / `Blender` / `Maya`） | 預設零直接 Vulkan 依賴；可選 `host-bridge` 特性一鍵同步至 `unbound-3d-host` |
| [`apps/sandbox`](../../apps/sandbox) | 官方互動式 3D Showcase 與 L3 視覺回歸展台 | 3 種程序化幾何體預設（`TorusKnot`、`UvSphere`、`BeveledCube`）、多子網格 Alpha、程序化 PBR/MatCap 貼圖、12 種除錯模式、`YUp`/`ZUp` 切換、0-FPS 休眠 | 整合全部 4 層 crate、`host-bridge` 與 `OffscreenTestHarness` |

## 3D UI 元件套件（7 元件）

`unbound-3d-ui` 直接繫結 `unbound-3d-core` 單一事實來源，完整提供 7 個可組合 3D UI 元件以及 `Viewport3DState` / `Viewport3DController`。其中 `OrientationGizmo3D`、`Viewport3DPointerTracker`、`OrbitCamera` 與 `Viewport3DNavigationPreset` 支援脫離 `Viewport3D` 容器獨立複用。

| 元件 | 分類 | 說明 |
| --- | --- | --- |
| `Viewport3D` | 主視埠容器 | 3D 主視埠，內建指標/手勢追蹤、`Standard`/`Blender`/`Maya` 導覽預設與 HUD 錨點 |
| `OrientationGizmo3D` | 內嵌 HUD | 六向互動方向球，支援 `YUp`/`ZUp` 座標系與平滑視角過渡 |
| `Viewport3DToolbar` | 內嵌 HUD | 快捷工具列，循環切換全部 12 種 `DebugShadingMode`、投影模式與相機檢視器開關 |
| `Viewport3DStatsOverlay` | 內嵌 HUD | 可摺疊的即時幀率與場景統計資訊疊層 |
| `Viewport3DScaleBar` | 內嵌 HUD | 動態世界空間比例尺，支援低至 `1e-6` 的微米級尺度 |
| `Viewport3DCameraInspector` | 獨立側邊檢視器 | 相機姿態、FOV、視距、投影模式與對數刻度 `Auto`/`Manual` 近遠裁剪面調整 |
| `LightDirectionPad3D` | 獨立側邊檢視器 | 半球主光方向盤、曝光、IBL 旋轉/強度滑桿，以及線框色盤與材質除錯覆寫 |

為 `unbound-3d-ui` 啟用可選特性 `host-bridge` 後，可透過 `sync_state_to_host_controller` / `Viewport3DStateHostExt` 一鍵無損同步狀態至 `Viewport3DHostController`。

## 除錯著色模式（12 模式）

`DebugShadingMode::ALL` 完整涵蓋 11 種診斷著色模式與 1 種單槽 `MatCap` 相容模式：

| 模式 | 用途 |
| --- | --- |
| `SolidLit` | 完整 Metallic-Roughness PBR + 程序化棚拍 IBL + 主光陰影（預設） |
| `Wireframe` | 純線框渲染 |
| `Normals` | 世界空間法線視覺化（`N * 0.5 + 0.5`） |
| `PointCloud` | 頂點點雲視覺化 |
| `Faceted` | 基於螢幕空間導數的平直刻面著色 |
| `SolidWithWireframe` | 實體 PBR 光照疊加線框 |
| `UvChecker` | UV 棋盤格拉伸與接縫診斷 |
| `Tangent` | 切線向量與副切線手性視覺化 |
| `VertexColor` | 原始頂點色直出 |
| `Depth` | 線性化深度緩衝視覺化 |
| `Overdraw` | 疊加混合過度繪製熱力圖 |
| `MatCap` | 單槽球面環境映射（MatCap）相容模式 |

## 快速開始與測試分區

### 執行官方 3D Showcase

```bash
cargo run -p unbound-3d-sandbox
```

### 執行宣告式測試分區

測試分區定義於 [`.pengj-templates/test-partitions.toml`](../../.pengj-templates/test-partitions.toml)，統一透過 `just` 與 `cargo-nextest` 執行：

```bash
# 純 CPU 分區（無需 Vulkan 執行環境）
just test-part core
just test-part ui
just test-part ui-host-bridge

# Vulkan 1.3 無頭回歸分區（透過 UNBOUND_TEST_GPU=cpu 使用 Mesa Lavapipe）
just test-part render
just test-part host
```

## 架構文件與術語表

- **ADR-0001**：[工作區架構、`SrgbEncodedUnorm8` 離屏色彩契約與 v1.0 渲染能力邊界](../adr/0001-architecture-and-render-contract.md)
- **ADR-0002**：[四層工作區拓撲、零直接 Vulkan 3D UI 約束與官方 3D Showcase 定位](../adr/0002-four-layer-architecture-and-3d-showcase.md)
- **領域術語表**：[`GLOSSARY.md`](../../GLOSSARY.md)

## 工具鏈與環境需求

- **Rust**：`nightly` 工具鏈（`edition = "2024"`，詳見 [`rust-toolchain.toml`](../../rust-toolchain.toml)），包含 `rustfmt` 與 `clippy`
- **測試與任務工具**：`cargo-nextest`、`just`（`>= 1.56.0`）
- **圖形與無頭 CI**：支援 Vulkan 1.3 的 GPU 驅動程式，或 Mesa Lavapipe（`mesa-vulkan-drivers`、`libvulkan1`、`vulkan-tools`、`glslc`、`spirv-tools`）搭配 `UNBOUND_TEST_GPU=cpu`
- **CI 與提交門禁**：由 [`.github/workflows/gate.yml`](../../.github/workflows/gate.yml) 與 [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) 託管

## 貢獻指南

儲存庫複製、唯讀環境健檢（`doctor`）與自動化環境初始化（`setup`）請參閱 [`CONTRIBUTING.md`](../../CONTRIBUTING.md)。

## 開源授權

本專案採用雙重授權，您可任選其一使用：

- [MIT License](../../LICENSE-MIT)
- [Apache License, Version 2.0](../../LICENSE-APACHE)
