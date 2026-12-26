---
id: 2026-12-27-t7a-vvl-test-support
kind: new-system
crates:
  - unbound-3d-render
  - unbound-3d-host
  - unbound-3d-pipelines
summary: 在 unbound-3d-render 抽离全仓共享的 VVL + Lavapipe 测试底座模块 vvl_test_support（受 vvl-test-support feature 门控），并在 unbound-3d-host 与 unbound-3d-pipelines 的 dev-dependencies 中启用该 feature，为后续并行迁移全仓既有测试副本奠定唯一事实源。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render --all-targets --features vvl-test-support -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-render --lib vvl_test_support
---

## 变更摘要

- **`unbound-3d-render::vvl_test_support` 共享测试底座**：
  - 在 `crates/unbound-3d-render/Cargo.toml` 新增可选 feature `vvl-test-support = []`，并在 `[dev-dependencies]` 中对自身启用该 feature。
  - 在 `crates/unbound-3d-render/src/lib.rs` 中仅通过 `#[cfg(any(test, feature = "vvl-test-support"))] pub mod vvl_test_support;` 导出，不影响生产构建产物。
  - 实现 `VvlHarnessConfig`、`VvlLog` 与 `VvlLavapipeHarness`，统一收敛全仓既有 VVL + Lavapipe 测试副本的能力差异：
    - 枚举并启用层级别 `VK_EXT_validation_features`（`SYNCHRONIZATION_VALIDATION`）；
    - 统一 `UNBOUND_TEST_GPU`、`UNBOUND_REQUIRE_VVL`、`VK_INSTANCE_LAYERS` 严格 fail-fast 环境变量语义；
    - 支持按需配置 `enable_shader_draw_parameters`、`enable_image_cube_array`、`enable_sampler_anisotropy`、`enable_draw_indirect_count`、`enable_multi_draw_indirect` 与 `fail_on_warnings`；
    - 提供 `try_new`、`require_or_skip`、`device_context`、`command_pool`、`device_name`、`validation_enabled`、`sync_validation_enabled`、`take_errors`、`take_warnings`、`assert_zero_vvl_errors`、`destroy_device_and_assert_clean` 与 `submit_one_time` 完整接口。
  - 附带 `#[cfg(test)]` 单元测试，覆盖配置构造、环境变量解析、`VvlLog` 状态及 Lavapipe + VVL Sync2 启动、提交与干净销毁自检。
- **下游测试依赖接线**：
  - 在 `crates/unbound-3d-host/Cargo.toml` 与 `crates/unbound-3d-pipelines/Cargo.toml` 的 `[dev-dependencies]` 中启用 `unbound-3d-render = { path = "../unbound-3d-render", features = ["vvl-test-support"] }`。

## 迁移步骤

1. 本次变更仅新增共享底座与自测，不修改任何既有集成测试文件，完全向后兼容。
2. 后续 T7-B / T7-C 迁移各 crate 下既有 `*_lavapipe.rs` 测试时，可直接导入 `unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness, VvlLog}` 替换本地重复的 VVL 设备初始化代码。
