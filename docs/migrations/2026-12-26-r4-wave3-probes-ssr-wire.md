---
id: 2026-12-26-r4-wave3-probes-ssr-wire
kind: new-system
crates:
  - unbound-3d-render
  - unbound-3d-pipelines
  - unbound-3d-host
summary: 完成 R4 Wave 3 阶段 B 统一接线，将 Reflection Probes、SH9 Light Probes 与 Hi-Z/SSR 正式接入 PBR/Toon 着色器、策略与帧历史联动。
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test ibl_bake_lavapipe --test reflection_probes_lavapipe --test sh9_light_probes_lavapipe --test hiz_ssr_lavapipe --test taa_lavapipe --test mixed_style_lavapipe --test pbr_strategy_and_parity --test pluggable_passes_lavapipe -- --test-threads=1
---

## 变更摘要

- **`EnvironmentConstants`（64B，16 字节对齐）**：在 `unbound.gi` 与 `unbound_3d_pipelines::EnvironmentConstants` 中扩展 Reflection Probe（`probe_buffer_handle` / `probe_count`）与 SH9 Volume（`sh9_volume_buffer_handle` / `sh9_volume_count`）Bindless 句柄；默认 `u32::MAX` 零开销回退至 Sky IBL。
- **`pbr.frag.slang` 与 `toon.frag.slang`**：
  - `pbr.frag.slang` 共用一次 `select_top2_probes` 评估覆盖 Base 与 Clearcoat，接入 SH9 Volume 漫反射，并导出 `SV_Target1`（`spec_ibl_after_probe`）供 `SsrPart` 执行能量守恒合成（单 MRT 管线零像素回归）。
  - `toon.frag.slang` 保持 128B `MixedToonPushConstants` 不变，经 `g_env`（`binding(8, 0)`）与 Bindless Set 2 接入 `SURFACE_FLAG_RECEIVE_IBL` 门控的 SH9 L0 环境光与主导方向引导。
- **策略与帧历史联动**：`DefaultPbrStrategy`、`MixedStyleStrategy` 与 `PbrRenderer` 支持透传 `GiProbeBindings` 与可选挂接 `HiZPyramidPart` / `SsrPart`（关闭或 `is_history == false` 时跳过所有额外与 History 画布分配）；`StrategyFrameInput.history_valid` 联动 `CameraUniform.history_flags`（`CAMERA_HISTORY_VALID`）与 `RenderGraphExecutor::is_history_valid()`。

## 迁移步骤

1. 下游以字面量构造 `StrategyFrameInput` 时补充 `history_valid: false`（或优先使用 `StrategyFrameInput::new(w, h)`）。
2. 下游以字面量构造 `MixedStyleConfig` 时建议追加 `..MixedStyleConfig::default()` 以兼容新增的 `gi_probe_bindings` / `hiz_config` / `ssr_config` 字段。
3. 需在运行时绑定 Reflection Probes 或 SH9 Volumes 时，调用 `PbrRenderer::set_gi_probe_bindings` / `set_reflection_probe_buffer` / `set_sh9_volume_buffer` 或在 `DefaultPbrStrategy` / `MixedStyleConfig` 上设置对应句柄。
