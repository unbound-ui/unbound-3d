---
id: 2026-12-27-gi-slang-stub-cleanup
kind: breaking
crates:
  - unbound-3d-render
  - unbound-3d-pipelines
summary: 清理 unbound.gi 中残留的无 Bindless 占位重载（eval_sh9_volume_indirect_diffuse 与 11 参 eval_ddgi_indirect_diffuse）并统一结构体命名为 GpuSh9VolumeDesc，迁移 GI 契约测试至规范 Bindless 重载。
verification:
  - cargo fmt --all -- --check
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-render --test r5_gi_shader_contracts
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test sh9_light_probes_lavapipe
---

## 变更摘要

- **清理 `unbound.gi` 已废弃占位重载（`[FOW-NEW-1]`）**：
  - 移除无 Bindless 的 `eval_sh9_volume_indirect_diffuse` 占位函数（此前恒返回零辐照度）。
  - 移除 11 参数的无 Bindless `eval_ddgi_indirect_diffuse` 占位重载（此前恒返回零辐照度）。
- **统一 SH9 体积描述符命名**：
  - 将 `unbound.gi` 中的结构体直接命名为 `GpuSh9VolumeDesc`，移除旧别名 `GiSh9VolumeDesc`，与 Rust 侧 `unbound_3d_render::sh9::GpuSh9VolumeDesc` 及 `unbound.gi_sh9_volume` 保持完全一致。
- **更新 GI 契约与 Lavapipe 测试**：
  - 将 `r5_gi_shader_contracts.rs` 中的计算与片元契约着色器迁移至 `GpuSh9VolumeDesc`、`unbound.gi_sh9_volume::sample_sh9_volume` 及规范的 16 参数 Bindless `eval_ddgi_indirect_diffuse` 重载（分别覆盖 `RWByteAddressBuffer[]` 与 `ByteAddressBuffer[]`），并新增防回退断言。
  - 同步更新 `sh9_light_probes_lavapipe.rs` 中对 `GpuSh9VolumeDesc` 的直接引用。

## 迁移步骤

1. 将自定义 Slang 着色器中对 `GiSh9VolumeDesc` 的引用替换为 `GpuSh9VolumeDesc`（二进制布局保持 64 字节不变）。
2. 将对已删除占位函数 `eval_sh9_volume_indirect_diffuse` 的调用替换为 `unbound.gi_sh9_volume::sample_sh9_volume` 与 `unbound.gi::eval_sh9_irradiance`。
3. 将对 11 参 `eval_ddgi_indirect_diffuse` 的调用替换为带 Bindless 数组参数（`Texture2D[]`、`SamplerState[]`、`ByteAddressBuffer[]` / `RWByteAddressBuffer[]`）的 16 参 `eval_ddgi_indirect_diffuse` 或 `eval_ddgi_indirect_diffuse_detailed`。
