---
id: 2026-12-27-ui-r5-inspector-presets
kind: new-system
crates:
  - unbound-3d-ui
summary: 为 unbound-3d-ui 新增 R5 渲染特性一等只读诊断模型、质量档位预设、边界校验与文本序列化支持，并提供与 Viewport3DDebugInspectorPanel 的无损绑定。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-ui --all-targets -- -D warnings
  - cargo test -p unbound-3d-ui
---

## 变更摘要

- **新增 `unbound_3d_ui::r5_inspector` 模块（纯数据驱动、零新增依赖）**：
  - 覆盖 R5 全部 7 项核心渲染特性：`Ddgi`、`Ssgi`、`VolumetricFog`、`VolumetricCloud`、`Decals`、`SkyAtmosphere`、`GpuParticles`（`R5FeatureId`）。
  - 提供统一质量档位 `R5QualityLevel`（`Off` / `Low` / `Medium` / `High` / `Ultra`）及与 `RenderQualityTier` 的显式映射。
  - 提供 6 套内置检查器与展示预设 `R5InspectorPresetId`（`Performance`、`Balanced`、`StudioLookdev`、`CinematicUltra`、`AtmosphereShowcase`、`GiDiagnostics`）与配置结构 `R5InspectorSettings` / `R5FeatureToggleState`，支持 `is_valid()`、`sanitized()` 边界收敛及 `schema_version=1` 的确定性文本往返序列化（`to_preset_text` / `from_preset_text`）。
  - 提供一等只读诊断视图元数据 `R5DiagnosticViewId` / `R5DiagnosticViewMetadata`（覆盖 10 个 R5 标准 Pass/Canvas 诊断缓冲）与只读诊断快照 `R5DiagnosticSnapshot` / `R5FeatureDiagnosticEntry` / `R5FeatureDiagnosticStatus`，支持 `DebugBufferOption` 双向映射及 GPU 耗时 / VRAM 估算汇总。
- **`Viewport3DDebugInspectorPanel` 向后兼容扩展**：
  - 新增 `Viewport3DDebugInspectorPanel::with_r5_diagnostic_snapshot(&R5DiagnosticSnapshot)` 构建器方法，自动填充 R5 诊断缓冲选项并选中当前激活的 R5 诊断视图；所有既有字段与方法签名保持 100% 兼容。

## 迁移步骤

1. 既有 `unbound-3d-ui` 调用方无需任何改动。
2. 如需在调试面板中展示 R5 特性预设与诊断视图，使用 `R5InspectorSettings::from_preset(...)` 生成配置并通过 `R5DiagnosticSnapshot::from_settings(&settings)` 绑定至 `Viewport3DDebugInspectorPanel::with_r5_diagnostic_snapshot(&snapshot)`。
