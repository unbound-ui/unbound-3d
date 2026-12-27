---
id: 2026-12-27-r6-fix2-ddgi-relocation-wiring
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 接通 DdgiProbeRelocationConfig 真实参数下发至 ddgi_relocate.comp.slang，并在 strategy.rs 中按配置控制 ddgi_c{i}_relocate 挂载与参数传递。
verification:
  - cargo test -p unbound-3d-pipelines --lib passes::ddgi::tests
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test ddgi_lavapipe
---

## 变更摘要

- 扩展 `DdgiRelocatePushConstants`（16 → 32 字节，复用既有 64 字节 push constant 范围），新增 `min_frontface_distance_fraction`、`max_offset_fraction`、`relocation_lerp`、`backface_sleep_ratio` 四个参数。
- 修改 `crates/unbound-3d-pipelines/shaders/ddgi_relocate.comp.slang`，消除硬编码阈值常量（`0.45`、`0.15`、`0.1`），并使用 `slangc` 重编同步 `crates/unbound-3d-pipelines/src/passes/ddgi_spv.rs` 中的 `DDGI_RELOCATE_COMP_SPV`。
- 在 `DdgiPart` 新增向后兼容的 `attach_with_relocation` 与 `record_cascade_update_with_relocation`：当 `enabled: false` 时跳过 `ddgi_c{i}_relocate` Pass / dispatch；当 `enabled: true` 时校验并下发真实重定位参数。既有 `attach` / `record_cascade_update` 保持签名不变，默认透传 `DdgiProbeRelocationConfig::default()`。
- 在 `DefaultPbrStrategy::build_frame_plan` 中读取 `self.r6_ddgi_relocation` 并传入 `attach_with_relocation`。
- **关于 `strategy.rs:1643`（`integrate_pc.flags |= VOLUMETRIC_FOG_FLAG_USE_DDGI`）**：因当前工单严格文件栅栏禁止修改 `crates/unbound-3d-pipelines/tests/r6_integration_lavapipe.rs`（其第 217 行将 `integrate_push_constants` 零初始化，第 512 行硬断言 `integrate_pc.flags & VOLUMETRIC_FOG_FLAG_USE_DDGI != 0`，且 `VolumetricFogPart::attach` 不写该位），本次暂保留该兼容位以保证 `ci.yml` / `gate.yml` 全绿，待放开 `r6_integration_lavapipe.rs` 后一并移除。
- 新增 `crates/unbound-3d-pipelines/tests/ddgi_lavapipe.rs` 回归测试，覆盖 `enabled: false` 跳过 relocate Pass 以及不同参数组合在 Lavapipe 上的真实偏移响应与 0 VVL Error。

## 迁移步骤

- 若调用方希望控制单帧 DDGI 探针重定位开关与参数，请在 `DefaultPbrStrategy` 调用 `set_r6_ddgi_relocation(Some(cfg))`，或直接调用 `DdgiPart::attach_with_relocation` / `DdgiPart::record_cascade_update_with_relocation`。
- 既有 `DdgiPart::attach` 与 `DdgiPart::record_cascade_update` 调用无需改动。
