---
id: 2026-12-27-r6-w1c-sky-cloud-shadow
kind: new-system
crates:
  - unbound-3d-pipelines
summary: "R6 Wave-1 W1-C：打通 sky_atmosphere 太阳透射率与环境天光耦合接口，并新增 volumetric_cloud 2D 投影云影图 Compute Pass 与 Lavapipe VVL 回归测试。"
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-pipelines --lib passes::sky_atmosphere::tests
  - cargo test -p unbound-3d-pipelines --lib passes::volumetric_cloud::tests
  - UNBOUND_TEST_GPU=lavapipe cargo test -p unbound-3d-pipelines --test r6_sky_cloud_shadow_lavapipe
---

## 变更摘要

- **`sky_atmosphere` 太阳透射率与环境天光耦合接口**：
  - 在 `crates/unbound-3d-pipelines/src/passes/sky_atmosphere.rs` 新增 `SkyAtmosphereCouplingParams`（96B `Pod`/`Zeroable`）、`evaluate_sky_transmittance`、`evaluate_sky_coupling`、`SkyAtmosphereConfig::to_coupling_params` 与 `SkyAtmospherePart::coupling_params`。
  - 与 `sky_atmosphere.frag.slang` 共享同一物理光学厚度/瑞利-米氏衰减参数，输出太阳方向大气透射率、太阳辐射度及天顶/地平线/地面三向环境天光采样能力，供体积云与体积雾复用。
- **`volumetric_cloud` 2D 云影投影 Compute Pass**：
  - 新增 `crates/unbound-3d-pipelines/shaders/volumetric_cloud_shadow.comp.slang`，经 Slang 编译为 SPIR-V 1.6 并以 `VOLUMETRIC_CLOUD_SHADOW_COMP_SPV` 嵌入 `crates/unbound-3d-pipelines/src/passes/volumetric_cloud_spv.rs`。
  - 在 `crates/unbound-3d-pipelines/src/passes/volumetric_cloud.rs` 新增 `VolumetricCloudAtmosphereInput::from_sky_coupling`、`VolumetricCloudShadowConfig`、`VolumetricCloudShadowProjection`（含 `world_to_shadow_uv` 列主序 4x4 矩阵、太阳光线不变投影及 `edge_fade_weight` 平滑边缘衰减）、`VolumetricCloudShadowUniform`（192B）、`VolumetricCloudShadowPushConstants`（32B）、`VolumetricCloudShadowBindlessHandles`、`VolumetricCloudShadowOutputs` 及 `VolumetricCloudPart::{shadow_shader_spirv, build_shadow_uniform, attach_shadow_map}`。
  - 输出 `RGBA16F` 2D 云影图（`R=final_transmittance`、`G=effective_optical_depth`、`B=edge_weight`、`A=1.0`），100% 兼容 Linux Mesa Lavapipe。
- **Lavapipe + VVL Sync2 端到端回归测试**：
  - 新增 `crates/unbound-3d-pipelines/tests/r6_sky_cloud_shadow_lavapipe.rs`，启用 `VK_LAYER_KHRONOS_validation` 与层级别 `VK_EXT_validation_features`（`SYNCHRONIZATION_VALIDATION`），端到端验证大气耦合参数一致性、2D 云影图生成、边缘平滑衰减至 `1.0`、太阳角变化引起的投影位移及零 VVL 报错。

## 迁移步骤

1. 既有 `SkyAtmospherePart` 与 `VolumetricCloudPart` 调用方无需修改，保持 100% 向后兼容。
2. 下游体积雾与地表阴影着色阶段可直接调用 `SkyAtmospherePart::coupling_params()` 获取大气透射率与环境天光，并通过 `VolumetricCloudPart::build_shadow_uniform` / `attach_shadow_map` 接入 2D 云影图及 `world_to_shadow_uv` 投影矩阵。
