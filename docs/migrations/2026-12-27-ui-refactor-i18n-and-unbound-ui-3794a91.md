---
id: 2026-12-27-ui-refactor-i18n-and-unbound-ui-3794a91
kind: ui-refactor
crates:
  - unbound-3d-ui
  - unbound-3d-sandbox
summary: 升级 unbound-ui 上游指针至 3794a912298e6b0a2c5a030e61311fc48694304d，补齐 Viewport3DDebugInspectorLabels 全量本地化与防溢出布局，净室重构 sandbox 3D 设置页与主视口交互，根治 7 语种 i18n 并清除用户可见内部代号。
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - cargo test -p unbound-3d-ui -p unbound-3d-sandbox --lib
---

## 变更摘要

- **升级 `unbound-ui` 上游指针至 `3794a912298e6b0a2c5a030e61311fc48694304d`**：
  - 统一更新根 `Cargo.toml`、`crates/workspace-hack/Cargo.toml` 与 `Cargo.lock`。
  - 沿用上游透明无边框标题栏默认样式（`transparent_background=true, show_bottom_divider=false`）。
- **`unbound-3d-ui` 调试面板与文案升级**：
  - `Viewport3DDebugInspectorLabels` 新增 `badge_idle`、`badge_compiling`、`badge_ok`、`badge_error` 字段，提供 `ShaderReloadBadgeState::localized_badge_text(&self, labels)`，默认面板宽度扩至 `296.0` 并修复图层按钮网格溢出错位。
  - 将面向用户的 `AABB` / `GTAO` 文案替换为自然表达（`Bounds` / `Ambient Occlusion`）。
- **`unbound-3d-sandbox` UI 净室重构与 7 语种 i18n 根治**：
  - 3D 视口设置页全面改用上游 `SettingsPage::section` + `SettingsCardGroup`（`segmented_card` / `toggle_switch_card`），与 Track 2 非零阴影分辨率联动。
  - 语言设置接入上游 `LocaleOption::default_locales()`（`auto` + 7 语种共 8 项）与 `store_resolved_locale(_with_system)`，根治 `auto` 在 `zh-CN` 系统下回落英文的缺陷。

## 迁移步骤

1. 若下游直接以结构体字面量构造 `Viewport3DDebugInspectorLabels`，需补齐 `badge_idle`、`badge_compiling`、`badge_ok`、`badge_error` 字段（或使用 `..Viewport3DDebugInspectorLabels::default()`）。
2. `Viewport3DSettingsHooks` 已迁移至 `CARD_SETTINGS_VP_*` 卡片控件键与 `settings_card_control_key(...)` 派发。
