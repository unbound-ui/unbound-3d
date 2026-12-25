---
id: 2026-12-25-slang-toolchain-reflection-and-modules
kind: new-system
crates:
  - unbound-3d-render
adrs:
  - 0003
summary: 新增基于 slangc CLI 的 Slang 离线编译与反射导出工具链、开发期热重载管理器、纯 SPIR-V 运行时加载器及可选 unbound.* Slang 公共模块（#173）。
verification:
  - cargo nextest run --no-tests=fail -p unbound-3d-render -E 'test(shader_toolchain)'
---

## 变更摘要

- **`unbound_3d_render::shader_toolchain` 新子系统（纯 SPIR-V 运行时 + `slangc` CLI 工具链）**：
  - 提供 `load_spirv_module_from_bytes`、`load_spirv_module_from_files` 与 `validate_spirv_words`，运行时仅消费纯 SPIR-V 指令字与 `ShaderReflectionDesc`，零 C++ `libslang` FFI 依赖。
  - 提供 `SlangcToolchain`、`SlangcCompileRequest`、`parse_slang_reflection_json` 与离线脚本 `scripts/compile_slang.py`，统一调用 `slangc -target spirv -profile spirv_1_6 -reflection-json` 导出 SPIR-V 与标准化 `.refl.json` 反射元数据（含 Push Constant 大小、Compute 工作组尺寸与 `count == 0` 未定长 Bindless 数组）。
  - 提供 `ShaderHotReloader`、`ShaderWatchSpec`、`ShaderReloadPolicy` 与 `parse_slangc_diagnostics`，支持开发期监听主着色器与 `include_dirs` 内 `.slang` 模块变化；编译失败时保留上一已知可用 `ShaderModuleDesc` 且返回带精确文件路径与行号的 `ShaderToolchainError::CompileFailed`。
- **可选 `unbound.*` Slang 公共模块（`builtin_slang_module_root()`）**：
  - 新增 `unbound.camera`、`unbound.lighting`、`unbound.skinning` 与 `unbound.bindless` 四个画风中立的可选模块，不强制任何填空式表面着色器模板，从零手写的 Vertex/Fragment/Compute 着色器同样直接受支持。
- **构建期离线反射伴随产物**：
  - `crates/unbound-3d-render/build.rs` 同步支持 `SLANGC` / `SPIRV_VAL` / `VULKAN_SDK` 查找、`-I shaders/modules` 模块路径与 `.refl.json` 反射产物导出，并为 9 个内置着色器签入 `shaders/spv/*.refl.json` 预编译反射元数据。

## 下游迁移指引

- 纯新增公开能力，无既有 API 破坏性变更。
- 业务或自定义 `RenderStrategy` 可直接通过 `load_spirv_module_from_files` 在运行时加载离线导出的 `.spv` + `.refl.json`，或在开发期通过 `ShaderHotReloader` 实现带错误行号诊断与失败回滚的 `.slang` 热重载。
