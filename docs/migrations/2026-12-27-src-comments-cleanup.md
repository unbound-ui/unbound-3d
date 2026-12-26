---
id: 2026-12-27-src-comments-cleanup
kind: new-system
crates:
  - unbound-3d-pipelines
  - unbound-3d-render
summary: 清理 6 个核心源码文件中残留的非豁免注释以满足仓库禁止代码注释门禁规范，零公共 API 与运行时逻辑变更。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-render --lib shader_toolchain::hot_reload::tests
  - cargo test -p unbound-3d-pipelines --lib passes::ddgi::tests
---

## 变更摘要

- **清理非豁免代码注释**：移除以下 5 个源码文件中所有非豁免的 `//` 与 `///` 注释（完整保留 `// SAFETY:` 豁免注释，不改动任何实现逻辑）：
  - `crates/unbound-3d-pipelines/src/headless.rs`
  - `crates/unbound-3d-pipelines/src/ibl_bake.rs`
  - `crates/unbound-3d-pipelines/src/renderer.rs`
  - `crates/unbound-3d-pipelines/src/passes/ddgi.rs`
  - `crates/unbound-3d-pipelines/src/passes/ddgi_spv.rs`
- **消除测试夹具中的裸注释语法字面量**：将 `crates/unbound-3d-render/src/shader_toolchain/hot_reload.rs` 单测中含模拟注释行的多行原始字符串改为等价 `concat!` 拼接，避免源码注释扫描误报，运行时输入字符串逐字节不变。

## 迁移步骤

本次变更为纯源码注释门禁合规清理，无公共接口、类型签名或行为变化，下游仓库无需额外适配。
