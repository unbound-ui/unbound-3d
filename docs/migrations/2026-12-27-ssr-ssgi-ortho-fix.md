---
id: 2026-12-27-ssr-ssgi-ortho-fix
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 为 SSR 与 SSGI 追踪通道补齐正交相机投影与 Reverse-Z 深度线性化分支，消除正交相机下屏幕空间反射与近场全局光照深度/投影失真。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --lib passes::ssr::tests
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --lib passes::ssgi::tests
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test hiz_ssr_lavapipe
---

## 变更摘要

- **Push Constants 正交标志位（保持 128 字节 16 字节对齐）**：
  - 在 `SsrTracePushConstants`（`SSR_FLAG_IS_ORTHO = 1 << 2`）与 `SsgiTracePushConstants`（`SSGI_FLAG_IS_ORTHO = 1 << 2`）的 `view_row2_flags.w` 标志位中新增正交投影位，依据纯投影矩阵特征（`proj[3][3] == 1.0` 且 `proj[2][3] == 0.0`）自动判定，不破坏既有结构体字段布局与调用方签名。
- **Slang 着色器正交分支与 SPIR-V 同步**：
  - 参照 `height_fog.frag.slang` 与 `gtao.comp.slang`，为 `ssr_trace.comp.slang` 与 `ssgi_trace.comp.slang` 的 `linearize_reverse_z`、`reconstruct_view_pos`、`project_view_to_screen` 增加正交投影分支（线性 Reverse-Z 反算、去透视除法与正交平行视线向量），并同步重编内嵌 SPIR-V（`ssr_spv.rs`、`ssgi_spv.rs`）。
- **正交相机单元测试**：
  - 在 `ssr.rs` 与 `ssgi.rs` 补充 `CameraProjection::Orthographic` 单元测试，覆盖标志位编码、Push Constants 16 字节对齐、投影参数提取与正交 Reverse-Z 往返一致性。

## 迁移步骤

1. 通过 `SsrFrameParams::from_camera` / `SsgiFrameParams::from_camera` 或传入纯投影矩阵的调用方自动获得正交相机支持，无需额外改动。
2. 若下游自定义渲染通道手动构造 `SsrFrameParams` / `SsgiFrameParams`，保持 `proj` 为纯投影矩阵即可自动触发正确的正交或透视分支。
