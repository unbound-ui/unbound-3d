# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](../../LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](../../rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](../adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](../../.github/workflows/gate.yml)

[English](../../README.md) | [简体中文](./README.zh-CN.md) | [繁體中文](./README.zh-TW.md) | **日本語** | [한국어](./README.ko.md) | [Español](./README.es.md) | [Deutsch](./README.de.md) | [Français](./README.fr.md)

`unbound-ui` エコシステム向けに設計された、独立型クロスプラットフォーム Rust + Vulkan 1.3 3D レンダリングエンジンおよび 3D UI ウィジェットワークスペース。

## 主な機能

- **Metallic-Roughness PBR とプロシージャル・スタジオ IBL**：Cook-Torrance GGX シェーディングを採用し、sRGB（`BaseColor`/`Emissive`）とリニア（`Normal`/`ORM`：`R=AO, G=Roughness, B=Metallic`）の色空間を厳密に分離。独立した U/V アドレッシング（`MirroredRepeat` 対応）、`Opaque` / `Mask` / 奥から手前への `Blend` サブメッシュソート、`double_sided` 描画、事前積分 BRDF LUT 付きプロシージャル IBL、`EnvironmentSource::ExternalCubemap` 拡張スロットを備えています。
- **シャドウ・Reverse-Z・HDR コンポジット**：単方向キーライト PCF シャドウ、`Auto` / `Manual` クリップ面（`ClipPlaneMode`）を備えた Reverse-Z 深度、リニア HDR（`R16G16B16A16_SFLOAT`）レンダリングと ACES Filmic Tonemap、4x MSAA、動的 `render_scale`、ホスト RGBA8 出力と厳密に整合する `SrgbEncodedUnorm8` 合成コントラクトを提供します。
- **3 段階の品質ティア**：`Preview`（シャドウ無効、1x MSAA、`0.75` スケール）、`Studio`（既定：`1024²` PCF シャドウ、4x MSAA、`1.0` スケール）、`Ultra`（`2048²` PCF シャドウ、4x MSAA、`1.0` スケール）。
- **ゼロコピー幾何データとフレーム頂点ホットアップデート**：厳密に 64 バイト整列された `#[repr(C)]` `PbrVertex`、タンジェント自動生成付きの `SimpleMeshUpload` 高速パス、IBO を再構築せずに毎フレーム頂点を更新できるマルチフレーム `vbo_ring`（`FrameVertexUpdate`）を搭載しています。
- **非循環 4+1 アーキテクチャと 0-FPS アイドルスリープ**：純 CPU の `unbound-3d-core` 単一情報源、直接 Vulkan 依存ゼロの `unbound-3d-ui` ウィジェット群、疎結合な `unbound-3d-host`（`CustomViewportPass` v2・スレッドセーフ CPU シャドウ状態・決定論的 `DeviceLost` 復旧）、読み取り専用 `view()` による 0-FPS 休止契約、Mesa Lavapipe ヘッドレスピクセル回帰（`UNBOUND_TEST_GPU=cpu`）を実現します。

## ワークスペース構成（4+1）

依存方向は厳格に非循環です。`unbound-ui` は `unbound-3d` に依存せず、`unbound-3d-host` は `unbound-3d-ui` に依存しません。

| Crate / パス | 役割 | 主な型と機能 | 設計制約 |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](../../crates/unbound-3d-core) | 純 CPU コアデータ契約と幾何アルゴリズム（単一情報源） | `PbrVertex`、`PbrMaterial`、`MeshData`、`SimpleMeshUpload`、`OrbitCamera`、`UpAxis`、`ClipPlaneMode`、`DebugShadingMode`（12 モード）、`LightingConfig`、`RenderQualityTier`、`Aabb`、`FrameVertexUpdate` | Vulkan 依存ゼロ；ミリ秒単位の CPU 単体テスト |
| [`crates/unbound-3d-render`](../../crates/unbound-3d-render) | Vulkan 1.3 PBR・デバッグシェーディングカーネル | Metallic-Roughness PBR、プロシージャル・スタジオ IBL、PCF シャドウ、Reverse-Z 深度、HDR + ACES トーンマップ、`vbo_ring`、12 種のデバッグシェーディング | 最小依存（`ash`、`bytemuck`、`unbound-3d-core`）；Mesa Lavapipe ヘッドレス回帰対応 |
| [`crates/unbound-3d-host`](../../crates/unbound-3d-host) | `unbound-ui` 薄型ホストブリッジ（`CustomViewportPass` v2） | `pre_render` + `record_pass` 2 段階記録、`Viewport3DHostController`、スレッドセーフ CPU シャドウ状態、決定論的 `DeviceLost` 復旧、`vram_bytes` 診断 | `unbound-3d-ui` への逆依存禁止 |
| [`crates/unbound-3d-ui`](../../crates/unbound-3d-ui) | 3D UI 7 ウィジェット群・状態機械・汎用イベントコントローラ | 7 ウィジェット（下表）、`Viewport3DState`、`Viewport3DDisplaySettings`、`Viewport3DController`、`Viewport3DNavigationPreset`（`Standard` / `Blender` / `Maya`） | 既定では直接 Vulkan 依存ゼロ；任意 `host-bridge` 機能で `unbound-3d-host` へ同期 |
| [`apps/sandbox`](../../apps/sandbox) | 公式インタラクティブ 3D Showcase・L3 視覚回帰ハーネス | 3 種のプロシージャル形状（`TorusKnot`、`UvSphere`、`BeveledCube`）、マルチサブメッシュ Alpha、プロシージャル PBR/MatCap テクスチャ、12 シェーディングモード、`YUp`/`ZUp` 切替、0-FPS 休止 | 全 4 層 crate・`host-bridge`・`OffscreenTestHarness` を統合 |

## 3D UI ウィジェット群（7 種類）

`unbound-3d-ui` は `unbound-3d-core` に直接バインドされた 7 つの合成可能ウィジェットと `Viewport3DState` / `Viewport3DController` を提供します。`OrientationGizmo3D`、`Viewport3DPointerTracker`、`OrbitCamera`、`Viewport3DNavigationPreset` は `Viewport3D` コンテナ外でも単独で組み合わせて再利用できます。

| ウィジェット | 分類 | 説明 |
| --- | --- | --- |
| `Viewport3D` | メインビューポート | ポインタ/ジェスチャー追跡、`Standard`/`Blender`/`Maya` ナビゲーションプリセット、HUD アンカーを備えた 3D ビューポートコンテナ |
| `OrientationGizmo3D` | 埋め込み HUD | `YUp`/`ZUp` 対応の 6 軸インタラクティブ方位ギズモ（滑らかな視点プリセット遷移付き） |
| `Viewport3DToolbar` | 埋め込み HUD | 12 種の `DebugShadingMode` 循環切替、投影モード切替、カメラインスペクタ開閉などのツールバー |
| `Viewport3DStatsOverlay` | 埋め込み HUD | 折りたたみ可能なリアルタイムフレーム・シーン統計オーバーレイ |
| `Viewport3DScaleBar` | 埋め込み HUD | `1e-6` の極小スケールまで対応する動的ワールド空間スケールバー |
| `Viewport3DCameraInspector` | サイドインスペクタ | カメラ姿勢、FOV、距離、投影モード、対数スケールの `Auto`/`Manual` ニア・ファークリップ面調整 |
| `LightDirectionPad3D` | サイドインスペクタ | 半球キーライト方向パッド、露出、IBL 回転/強度スライダ、ワイヤーフレーム色・マテリアルデバッグ上書き |

`unbound-3d-ui` で任意の `host-bridge` 機能を有効化すると、`sync_state_to_host_controller` / `Viewport3DStateHostExt` により `Viewport3DHostController` へロスレス同期できます。

## デバッグシェーディングモード（12 種類）

`DebugShadingMode::ALL` は 11 種の診断シェーディングモードと 1 種のシングルスロット `MatCap` 互換モードを網羅します。

| モード | 用途 |
| --- | --- |
| `SolidLit` | フル Metallic-Roughness PBR + プロシージャル・スタジオ IBL + 主光シャドウ（既定） |
| `Wireframe` | 純ワイヤーフレーム描画 |
| `Normals` | ワールド空間法線の可視化（`N * 0.5 + 0.5`） |
| `PointCloud` | 頂点ポイントクラウド可視化 |
| `Faceted` | スクリーン空間微分によるフラットファセットシェーディング |
| `SolidWithWireframe` | ソリッド PBR 描画へのワイヤーフレーム重畳 |
| `UvChecker` | UV チェッカーボードによる伸縮・シーム診断 |
| `Tangent` | タンジェントベクトルと従法線ハンドネスの可視化 |
| `VertexColor` | 生の頂点カラー出力 |
| `Depth` | リニア化深度バッファの可視化 |
| `Overdraw` | 加算ブレンドによるオーバードローヒートマップ |
| `MatCap` | シングルスロット球面環境マッピング（MatCap）互換モード |

## クイックスタートとテストパーティション

### 公式 3D Showcase の起動

```bash
cargo run -p unbound-3d-sandbox
```

### 宣言的テストパーティションの実行

テストパーティションは [`.pengj-templates/test-partitions.toml`](../../.pengj-templates/test-partitions.toml) に定義されており、`just` と `cargo-nextest` で実行します。

```bash
# 純 CPU パーティション（Vulkan ランタイム不要）
just test-part core
just test-part ui
just test-part ui-host-bridge

# Vulkan 1.3 ヘッドレス回帰パーティション（UNBOUND_TEST_GPU=cpu で Mesa Lavapipe を使用）
just test-part render
just test-part host
```

## アーキテクチャ文書と用語集

- **ADR-0001**：[ワークスペース構成、`SrgbEncodedUnorm8` オフスクリーン色空間契約、v1.0 レンダリング境界](../adr/0001-architecture-and-render-contract.md)
- **ADR-0002**：[4 層ワークスペーストポロジ、直接 Vulkan 依存ゼロの 3D UI 制約、公式 3D Showcase](../adr/0002-four-layer-architecture-and-3d-showcase.md)
- **ドメイン用語集**：[`GLOSSARY.md`](../../GLOSSARY.md)

## ツールチェーンと動作要件

- **Rust**：`nightly` ツールチェーン（`edition = "2024"`、[`rust-toolchain.toml`](../../rust-toolchain.toml) 参照）、`rustfmt` および `clippy`
- **テスト・タスクランナー**：`cargo-nextest`、`just`（`>= 1.56.0`）
- **グラフィックス / ヘッドレス CI**：Vulkan 1.3 対応 GPU ドライバ、または `UNBOUND_TEST_GPU=cpu` 構成の Mesa Lavapipe（`mesa-vulkan-drivers`、`libvulkan1`、`vulkan-tools`、`glslc`、`spirv-tools`）
- **CI・コミットゲート**：[`.github/workflows/gate.yml`](../../.github/workflows/gate.yml) および [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) により管理

## コントリビューション

リポジトリのクローン、読み取り専用環境診断（`doctor`）、自動セットアップ（`setup`）については [`CONTRIBUTING.md`](../../CONTRIBUTING.md) をご覧ください。

## ライセンス

以下のいずれかのライセンスの下でデュアルライセンスされています。

- [MIT License](../../LICENSE-MIT)
- [Apache License, Version 2.0](../../LICENSE-APACHE)
