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
