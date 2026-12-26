---
id: 2026-12-26-r4-ibl-compute-bake
kind: new-system
crates:
  - unbound-3d-pipelines
adrs:
  - ADR-0003
summary: 交付 R4 HDRI/EXR 等距柱状解码、4 阶段 GPU Compute IBL 预过滤烘焙、画风中立 unbound/gi.slang SH9 模块与 PBR Bindless binding=4 动态热切换（#215）。
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test ibl_bake_lavapipe
  - UNBOUND_TEST_GPU=cpu cargo test --workspace
---

# 迁移台账：R4 HDRI/EXR 解码、GPU Compute IBL 预过滤烘焙与 Bindless 动态切换（#215）

- **日期**：2026-12-26
- **关联工单**：`unbound-ui/unbound-3d#215`（PR `#262`，父 Spec `#195`，总 Goal `#197`）
- **影响范围**：`unbound-3d-pipelines`（新增 `crates/unbound-3d-render/shaders/modules/unbound/gi.slang` 着色器模块；零修改 `unbound-3d-render` Rust 代码，零 `unbound-engine` 依赖，零 `ash::` 私有后门）

## 1. HDRI / EXR 解码与画风中立 GI 模块

| 变更项 | 新增/修改内容 | 向后兼容性 |
| --- | --- | --- |
| `hdri.rs` | 新增 Radiance `.hdr`（RGBE 自适应 RLE / 非压缩）与 OpenEXR `.exr`（`f16`/`f32`）等距柱状线性 HDR 解码，盒滤波钳制上限 `2048×1024`，清洗 NaN/Inf/负值并打包 RGBA16F | 纯增量导出 |
| `sh9.rs` & `unbound/gi.slang` | 新增 112B `GpuSh9Probe` 与 48B `EnvironmentConstants` 契约，提供 `eval_sh9_irradiance`、`eval_sh9_ambient_l0`、`eval_sh9_dominant_direction` 与 Fdez-Agüera 2019 多重散射能量守恒 IBL | 纯增量导出 |

## 2. 4 阶段 GPU Compute IBL 烘焙与 PBR Bindless 迁移

- **`ibl_bake.rs`（`IblRuntime`）**：
  - `Compute 0`（`ibl_brdf_lut.comp.slang`）：全局单例 `256² R16G16_SFLOAT` Split-Sum BRDF LUT（1024 samples），注册入 Bindless `binding=0`，切换 HDRI 永不重建。
  - `Compute 1`（`ibl_equirect_to_cube.comp.slang`）：Equirect → `512²×6 RGBA16F` 环境 Cubemap（全 mip 链 + 可配置 `max_radiance` 防尖峰钳制）。
  - `Compute 2`（`ibl_sh9_reduce.comp.slang`）：Env Cubemap → Diffuse SH9 (L2) `groupshared` 并行归约输出 112B `GpuSh9Probe` SSBO。
  - `Compute 3`（`ibl_prefilter_specular.comp.slang`）：Env Cubemap → `256²×6 RGBA16F`（6 mip，`MAX_PREFILTER_LOD = 5.0`）GGX Prefiltered Specular，经屏障注册入 Bindless `binding=4`。
- **`pbr.frag.slang`、`PbrRenderer` 与 `HeadlessPbrRenderer`**：
  - 全面切换至 Set 2 Bindless `binding=4` + `unbound/gi.slang` SH9 漫反射与 `binding=8`（`EnvironmentConstants`），移除旧式 `binding=1/2` 绑定与最高 mip 冒充漫反射逻辑。
  - 支持双槽位 `current`/`pending` + `env_blend` 运行时热切换，源等距柱状图、中间 Cubemap 与淘汰环境均经 `VulkanBindlessPool` + `FrameGeneration` 延迟回收。

## 3. 回归验证

- `crates/unbound-3d-pipelines/tests/ibl_bake_lavapipe.rs` 在 Mesa Lavapipe + Vulkan Validation Layers 下定量验证：
  - 均匀白炉 `L_i=(1,1,1)`、`r ∈ {0.04, 0.25, 0.5, 0.85, 1.0}`（金属与非金属）能量守恒误差落入 `[0.95, 1.02]` 且 0 NaN/Inf；
  - SH9 精度、双槽混合、5 次连续热切换（`brdf_bake_count == 1`，零泄漏、零 VVL 报错）。
