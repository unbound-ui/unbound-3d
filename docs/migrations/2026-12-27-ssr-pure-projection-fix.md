---
id: 2026-12-27-ssr-pure-projection-fix
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 修复 SsrFrameParams::from_camera 将 view_proj 误作纯投影矩阵导致非单位旋转相机焦距失真的问题，并清除 Hi-Z/SSR/Volumetric Fog 集成测试中的二次乘 view 缺陷。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-pipelines --lib passes::ssr::tests
---

## 变更摘要

- **`unbound-3d-pipelines::passes::ssr` 矩阵修复（`[FOW-22]`）**：
  - `SsrFrameParams::from_camera` 改用 `unbound_3d_render::math::camera_view_and_projection` 获取纯投影矩阵 `proj`，避免在非单位旋转相机（如 Yaw 90°）下提取 `proj[0][0]` / `proj[1][1]` 时因左乘视图矩阵旋转分量归零而导致 SSR 焦距与逆投影参数失真。
  - 新增 `ssr_proj_params_focal_lengths_are_invariant_to_camera_rotation` 单元测试覆盖默认朝向、Yaw 90° 及 Yaw 90° + Pitch 30° 相机。
- **集成测试矩阵双乘修复**：
  - 修复 `hiz_ssr_lavapipe.rs`、`r4_lavapipe_gate/gate3_hiz_ssr.rs` 与 `volumetric_fog_lavapipe.rs` 共 5 处将 `camera_view_and_proj` 返回的 `view_proj` 误作纯 `proj` 并再次右乘 `view` 的缺陷，统一命名为 `view_proj` 直接使用。

## 迁移步骤

1. 通过 `SsrFrameParams::from_camera` 构建 SSR 帧参数的调用方自动获得修复，无需改动。
2. 手动填充 `SsrFrameParams { view, proj, .. }` 的自定义调用方请确保 `proj` 传入纯投影矩阵（来自 `camera_projection` / `camera_view_and_projection`），而非 `view_proj`。
