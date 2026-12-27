---
id: 2026-12-27-r6-fix4-strategy-cloud-shadow-wire
kind: new-system
crates:
  - unbound-3d-pipelines
summary: "R6-FIX-4：在 DefaultPbrStrategy 中自动将 2D 云影 shadow_outputs 投影与 Bindless 消费句柄透传至 volumetric_fog_inject 与 main_hdr_pbr 参数构造及 Pass 缓冲访问声明。"
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-pipelines --lib strategy::tests
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test r6_integration_lavapipe
---

## 变更摘要

- **2D 云影消费绑定扩展（`strategy.rs`）**：
  - 在 `R6VolumetricCloudShadowRuntime` 新增可选消费绑定字段与链式构造器 `with_consumer_bindings`、`with_linear_sampler`、`with_intensity_override` 及 `validate()`；既有 `R6VolumetricCloudShadowRuntime::new` 签名与行为完全向后兼容。
  - 新增 `R6CloudShadowFrameBinding` 结构并在 `DefaultPbrStrategy` 内部维护 `r6_last_cloud_shadow_binding`（每次 `build_frame_plan` 按最新帧状态刷新，并在 `on_detach` 或禁用时清零）。
- **帧图与参数构造自动接线（`strategy.rs`）**：
  - 当 `volumetric_cloud_shadow` 启用并产出 `shadow_out` 时，自动调用 `VolumetricCloudShadowConsumerUniform::from_shadow_outputs` 生成包含实时投影矩阵与 2D 纹理/采样器句柄的消费 Uniform；当提供有效 `consumer_buf_handle` 且强度 > 0 时，自动向 `main_hdr_pbr` 与 `volumetric_fog_inject` 追加 `PassBufferBinding::whole(cs_buf, PassBufferAccess::ShaderRead)`。
  - 在 `DefaultPbrStrategy` 新增 `last_cloud_shadow_binding`、`active_cloud_shadow_consumer_buf`、`build_volumetric_fog_uniform`、`apply_cloud_shadow_to_volumetric_fog_uniform` 与 `apply_cloud_shadow_to_environment`，自动将活跃云影消费缓冲句柄与标志位透传写入 `VolumetricFogUniform` 与 `EnvironmentConstants`；默认未开启或强度为 0 时零开销早退并清除标志位。
- **单元测试（`strategy.rs`）**：
  - 补充 `strategy::tests`，覆盖默认关闭零开销向后兼容、开启后 `volumetric_fog_inject` 与 `main_hdr_pbr` 自动注入与 Uniform/Environment 构造、副视口与 `on_detach` 清理、以及非法句柄/强度参数的 Fail-Fast 校验。

## 迁移步骤

1. 既有调用方无需改动，默认未启用或沿用 `R6VolumetricCloudShadowRuntime::new` 时保持零开销与向后兼容。
2. 需要启用 `DefaultPbrStrategy` 自动透传 2D 云影消费句柄的调用方，可在构造 `R6VolumetricCloudShadowRuntime` 时链式调用 `.with_consumer_bindings(consumer_buf_handle, shadow_tex_handle)`，在 `build_frame_plan` 后通过 `last_cloud_shadow_binding()` 获取待上传的 `VolumetricCloudShadowConsumerUniform`，并调用 `build_volumetric_fog_uniform(...)` / `apply_cloud_shadow_to_environment(...)` 自动注入对应参数。
