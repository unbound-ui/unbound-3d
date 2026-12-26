//! Slang 工具链离线编译、反射导出、开发期热重载与纯 SPIR-V 运行时加载模块（ADR-0003）。
//!
//! 设计红线：
//! - 运行时仅消费纯 SPIR-V 字节码字序列与 [`crate::contract::ShaderReflectionDesc`]，零 C++ `libslang` FFI 依赖；
//! - 构建期离线编译与开发期热重载统一通过外部 `slangc` CLI 完成；
//! - 提供可选复用的 `unbound.*` Slang 公共模块（`camera`、`lighting`、`skinning`、`bindless`），
//!   同时允许着色器作者不导入任何内置模块、从零编写完整的 Vertex / Fragment / Compute 着色器。

pub mod compiler;
pub mod error;
pub mod hot_reload;
pub mod reflection;
pub mod spirv;

pub use compiler::{
    SlangOptimizationLevel, SlangcCompileRequest, SlangcCompiledArtifact, SlangcToolchain,
    builtin_slang_module_root,
};
pub use error::{
    DiagnosticSeverity, ShaderDiagnostic, ShaderToolchainError, parse_slangc_diagnostics,
};
pub use hot_reload::{
    ShaderDependencyGraph, ShaderEntryReloadStatus, ShaderHotReloadStatus, ShaderHotReloader,
    ShaderReloadErrorSummary, ShaderReloadEvent, ShaderReloadPolicy, ShaderWatchSpec,
    resolve_transitive_dependencies,
};
pub use reflection::{
    load_reflection_desc_from_file, parse_slang_reflection_json, save_reflection_desc_to_file,
    stage_mask_for, stage_to_slang_name,
};
pub use spirv::{
    SPIRV_MAGIC_NUMBER, SPIRV_MIN_WORD_COUNT, load_spirv_module_from_bytes,
    load_spirv_module_from_files, spirv_bytes_to_words, spirv_words_to_bytes, validate_spirv_words,
};

#[cfg(test)]
mod tests;
