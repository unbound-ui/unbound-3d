---
id: 2026-12-27-r6-fix1-cloud-shadow-consume
kind: new-system
crates:
  - unbound-3d-pipelines
summary: "R6-FIX-1：在主 PBR 片元着色器与体积雾注入计算着色器中接入 W1-C 2D 云影 Bindless 真实采样消费，配套 Uniform 绑定构造器、SPIR-V 重编与 Lavapipe VVL 数值回归测试。"
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-pipelines --lib passes::volumetric_cloud::tests
  - cargo test -p unbound-3d-pipelines --lib passes::volumetric_fog::tests
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test volumetric_cloud_lavapipe
---

## 变更摘要

- **2D 云影消费绑定契约与构造器（`volumetric_cloud.rs`、`volumetric_fog.rs`）**：
  - 在 `crates/unbound-3d-pipelines/src/passes/volumetric_cloud.rs` 新增 144 字节 `Pod`/`Zeroable` 对齐结构 `VolumetricCloudShadowConsumerUniform`（内含 `VolumetricCloudShadowProjection`、`shadow_tex_handle`、`linear_sampler_handle`、`flags`、`intensity`），以及常量 `VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE`、`VOLUMETRIC_CLOUD_SHADOW_BINDING_FLAG_ENABLED`、`ENVIRONMENT_FLAG_CLOUD_SHADOW`。
  - 提供 `VolumetricCloudShadowConsumerUniform::{disabled, new, from_shadow_outputs, apply_to_environment, clear_from_environment, evaluate_cpu}`，复用 `EnvironmentConstants` 既有 `flags`（bit 16）与 `_pad0` 传递 Bindless SSBO 句柄，不破坏 64 字节 ABI 与既有调用方。
  - 在 `crates/unbound-3d-pipelines/src/passes/volumetric_fog.rs` 新增 `VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW`（`1 << 5`）、`VolumetricFogUniform::{with_cloud_shadow_binding_buf, cloud_shadow_binding_buf_handle, uses_cloud_shadow}` 与 `VolumetricFogConfig::build_uniform_with_cloud_shadow`，不改变 64 字节 `VolumetricFogUniform` 与 80 字节 `VolumetricFogInjectPushConstants` 布局。
- **PBR 与体积雾着色器真实采样消费与 SPIR-V 重编（`pbr.frag.slang`、`volumetric_fog_inject.comp.slang`、`pbr.frag.spv`、`volumetric_fog_spv.rs`）**：
  - `pbr.frag.slang` 通过 Set 2 `binding = 2` Bindless SSBO 槽位 `bindless_cloud_shadows[]` 与 `sample_cloud_shadow(world_pos)` 采样 2D 云影透射率，调制主直射太阳光与 Clearcoat 直射光能量；未置位 `ENV_FLAG_CLOUD_SHADOW` 或句柄无效时零开销早退返回 `1.0`。
  - `volumetric_fog_inject.comp.slang` 在 `VOL_FOG_FLAG_USE_CLOUD_SHADOW` 置位且句柄有效时，从 `fog_p.handle_and_flags.y` 指向的 Bindless 缓冲读取投影矩阵与 2D 云影纹理/采样器句柄，对主方向光（`i == 0`）散射注入能量进行投影衰减；未启用时零开销早退。
  - 使用 `slangc` 重编两份着色器并通过 `spirv-val --target-env vulkan1.3` 校验，同步更新 `crates/unbound-3d-pipelines/shaders/spv/pbr.frag.spv` 与 `crates/unbound-3d-pipelines/src/passes/volumetric_fog_spv.rs`。
- **Lavapipe + VVL 数值回归验证（`volumetric_cloud_lavapipe.rs`）**：
  - 新增 `volumetric_fog_inject_cloud_shadow_consumption_modulates_direct_sun_and_zero_vvl` 与 `pbr_fragment_cloud_shadow_consumption_modulates_direct_sun_and_zero_vvl` 两条端到端测试：验证未绑定云影时画面/雾注入与基线完全一致（零回归），绑定非均匀 2D 云影图后遮蔽区直射光/雾注入能量严格低于晴空区，且全程 0 VVL Error。

## 迁移步骤

1. 既有调用方无需改动，默认未启用云影消费标志位时保持零开销早退与默认画面零回归。
2. 消费侧只需构建 `VolumetricCloudShadowConsumerUniform` 并上传至 Bindless Storage Buffer：PBR 路径调用 `VolumetricCloudShadowConsumerUniform::apply_to_environment(env, buf_handle)`，体积雾路径调用 `VolumetricFogUniform::with_cloud_shadow_binding_buf(buf_handle)` 或 `VolumetricFogConfig::build_uniform_with_cloud_shadow(...)`。
