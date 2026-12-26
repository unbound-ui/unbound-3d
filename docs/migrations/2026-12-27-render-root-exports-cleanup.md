---
id: 2026-12-27-render-root-exports-cleanup
kind: breaking
crates:
  - unbound-3d-render
summary: 在 unbound-3d-render 根模块补齐 camera_projection 与 camera_view_and_projection 重导出，并移除已弃用且全仓零引用的 unbound_3d_render::math::Mat4 类型别名。
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - cargo test -p unbound-3d-render --lib
---

## 变更摘要

- **`unbound-3d-render` 根模块投影函数重导出**：
  - 在 `unbound_3d_render` 根模块补齐 `camera_projection` 与 `camera_view_and_projection` 重导出，与既有 `camera_view_and_proj` 等数学辅助函数保持一致的导入体验。
- **移除已弃用的 `unbound_3d_render::math::Mat4` 别名**：
  - 确认全仓零引用后，移除在 `2026-12-25-render-graph-contract-and-migrations` 中标记为 `#[deprecated]` 的 `unbound_3d_render::math::Mat4`（原始 `[[f32; 4]; 4]` 数组别名），彻底消除与 `unbound_3d_core::Mat4`（`glam::Mat4`）的同名异型混淆。
- **注释门禁清理**：
  - 清除 `crates/unbound-3d-render/src/math.rs` 中纯投影辅助函数上的非豁免文档注释，保持与仓库禁注释门禁一致。

## 迁移步骤

1. 下游如需原始列主序 `[[f32; 4]; 4]` 矩阵数组类型，请使用 `unbound_3d_render::Mat4Array`（或 `unbound_3d_render::math::Mat4Array`）；如需 `glam::Mat4`，请使用 `unbound_3d_core::Mat4`。
2. 下游可直接从 `unbound_3d_render::{camera_projection, camera_view_and_projection}` 导入纯投影辅助函数，无需再通过 `unbound_3d_render::math::*` 深层路径引用。
