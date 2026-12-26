---
id: 2026-12-27-r5-ssgi-math-and-ddgi-assembly
kind: new-system
crates:
  - unbound-3d-render
  - unbound-3d-pipelines
summary: 新增纯投影矩阵辅助函数 camera_projection / camera_view_and_projection、修复 SsgiFrameParams::from_camera 矩阵误用，并补齐 R5 DDGI/SSGI 与 10 阶段无环总装迁移账本记录。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-render --lib math::tests
  - cargo test -p unbound-3d-pipelines --lib passes::ssgi::tests
---

## 变更摘要

- **`unbound-3d-render::math` 纯投影矩阵辅助函数**：
  - 新增 `camera_projection(camera, aspect)` 与 `camera_view_and_projection(camera, aspect)`，返回未左乘视图矩阵的纯 Reverse-Z 投影矩阵 `proj`。
  - 保留既有 `camera_view_and_proj(camera, aspect)` 语义不变（返回 `(view, view_proj)`，即 `(view, mul_mat4(proj, view))`），并在文档注释中显式标注返回值语义。
- **`unbound-3d-pipelines::passes::ssgi` 矩阵修复（`[FOW-22]`）**：
  - `SsgiFrameParams::from_camera` 改用 `camera_view_and_projection` 获取纯投影矩阵 `proj`，修复非单位旋转相机（如 Yaw 90°、Pitch 30°）下将 `view_proj` 误作 `proj` 导致 `proj_params` 焦距失真的问题。
- **补齐 R5 前序变更迁移记录（`#284` / `#285`）**：
  - `#284` 新增可选 DDGI RayQuery 硬件加速与近场 `SsgiPart` 融合管线，以及 `vk_helpers` 中的加速结构/RayQuery 辅助能力（均默认向后兼容）。
  - `#285` 完成 R5 10 阶段无环总装、Stencil 位表隔离与 RenderGraph 执行器相关扩展（向后兼容既有策略配置）。

## 迁移步骤

1. 既有调用 `camera_view_and_proj` 获取 `(view, view_proj)` 的代码无需修改。
2. 需要提取纯透视/正交投影矩阵（如焦距 `proj[0][0]` / `proj[1][1]`）的自定义 Pass 应改用 `unbound_3d_render::math::camera_projection` 或 `camera_view_and_projection`。
3. 如启用 R5 DDGI/SSGI 与 10 阶段混合总装，直接复用 `DefaultPbrStrategy` / `MixedStyleStrategy` 默认配置并按需开启对应可选 Pass。
