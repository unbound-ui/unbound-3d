---
id: 2026-12-27-slangc-vvl-ci-gate
kind: new-system
crates:
  - unbound-3d-render
  - unbound-3d-pipelines
summary: 在 8 个 Slang 编译测试文件中引入 UNBOUND_REQUIRE_SLANGC 强校验开关以消除静默跳过假绿，并在测试分区配置中补齐 CI VVL 门禁环境变量。
verification:
  - cargo fmt --all -- --check
  - gh workflow run ci.yml (render / pipelines / host)
---

## 变更摘要

- **消除 `slangc` 静默跳过假绿**：在 `crates/unbound-3d-render`（`src/shader_toolchain/tests.rs`、`tests/mixed_style_contract.rs`、`tests/r5_gi_shader_contracts.rs`）与 `crates/unbound-3d-pipelines`（`tests/csm_shadow_lavapipe.rs`、`tests/gtao_lavapipe.rs`、`tests/mixed_style_lavapipe.rs`、`tests/multi_light_culling.rs`、`tests/sh9_light_probes_lavapipe.rs`）共 8 个测试文件中统一引入 `UNBOUND_REQUIRE_SLANGC` 环境变量判定。设置 `UNBOUND_REQUIRE_SLANGC=1`（或任意非空非 `0` 值）且 `SlangcToolchain::discover()` 失败时直接 `panic!`，未设置时保持本地开发友好跳过。
- **补齐 CI VVL 门禁配置**：在 `.pengj-templates/test-partitions.toml` 中为已安装 `vulkan-validationlayers` 的 Lavapipe 分区注入 `UNBOUND_REQUIRE_VVL = "1"`。当前 Ubuntu CI runner 镜像未预装 `slangc`，因此 `UNBOUND_REQUIRE_SLANGC` 保持就绪待镜像具备 `slangc` 后开启。

## 迁移步骤

1. 无破坏性 API 变更，下游仓库无需修改源码。
2. 如需在自有 CI 或验证环境中强制要求 `slangc` 参与编译测试，注入 `UNBOUND_REQUIRE_SLANGC=1` 即可。
