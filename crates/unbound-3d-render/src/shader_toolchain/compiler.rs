use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::contract::{ShaderModuleDesc, ShaderStage};
use crate::shader_toolchain::error::{ShaderToolchainError, parse_slangc_diagnostics};
use crate::shader_toolchain::reflection::{
    parse_slang_reflection_json, save_reflection_desc_to_file, stage_to_slang_name,
};
use crate::shader_toolchain::spirv::{load_spirv_module_from_bytes, spirv_words_to_bytes};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlangOptimizationLevel {
    None,
    Default,
    High,
    Maximal,
}

impl SlangOptimizationLevel {
    #[inline]
    const fn as_cli_flag(self) -> &'static str {
        match self {
            Self::None => "-O0",
            Self::Default => "-O1",
            Self::High => "-O2",
            Self::Maximal => "-O3",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlangcCompileRequest {
    pub source_path: PathBuf,
    pub stage: ShaderStage,
    pub entry_point: String,
    pub source_label: String,
    pub include_dirs: Vec<PathBuf>,
    pub defines: Vec<(String, Option<String>)>,
    pub optimization: SlangOptimizationLevel,
    pub validate_spirv: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlangcCompiledArtifact {
    pub module: ShaderModuleDesc,
    pub raw_reflection_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlangcToolchain {
    slangc_path: PathBuf,
    spirv_val_path: Option<PathBuf>,
}

impl SlangcToolchain {
    #[must_use]
    pub const fn new(slangc_path: PathBuf, spirv_val_path: Option<PathBuf>) -> Self {
        Self {
            slangc_path,
            spirv_val_path,
        }
    }

    pub fn discover() -> Result<Self, ShaderToolchainError> {
        let slangc_path = find_binary("SLANGC", "slangc", "-v").ok_or_else(|| {
            ShaderToolchainError::ToolNotFound {
                tool: "slangc".to_owned(),
                detail: "set SLANGC, install Vulkan SDK (VULKAN_SDK), or add slangc to PATH"
                    .to_owned(),
            }
        })?;
        let spirv_val_path = find_binary("SPIRV_VAL", "spirv-val", "--version");
        Ok(Self {
            slangc_path,
            spirv_val_path,
        })
    }

    #[inline]
    #[must_use]
    pub fn slangc_path(&self) -> &Path {
        &self.slangc_path
    }

    #[inline]
    #[must_use]
    pub fn spirv_val_path(&self) -> Option<&Path> {
        self.spirv_val_path.as_deref()
    }

    pub fn compile_to_module(
        &self,
        request: &SlangcCompileRequest,
    ) -> Result<SlangcCompiledArtifact, ShaderToolchainError> {
        validate_compile_request(request)?;

        let temp_dir = TempDirGuard::create()?;
        let spv_path = temp_dir.path().join("shader.spv");
        let refl_path = temp_dir.path().join("shader.slang_refl.json");

        let mut cmd = Command::new(&self.slangc_path);
        cmd.arg("-target")
            .arg("spirv")
            .arg("-profile")
            .arg("spirv_1_6")
            .arg("-entry")
            .arg(&request.entry_point)
            .arg("-stage")
            .arg(stage_to_slang_name(request.stage))
            .arg("-matrix-layout-column-major")
            .arg(request.optimization.as_cli_flag())
            .arg("-reflection-json")
            .arg(&refl_path)
            .arg("-o")
            .arg(&spv_path);

        for inc in &request.include_dirs {
            cmd.arg("-I").arg(inc);
        }
        for (name, value) in &request.defines {
            match value {
                Some(v) => {
                    cmd.arg(format!("-D{name}={v}"));
                }
                None => {
                    cmd.arg(format!("-D{name}"));
                }
            }
        }
        cmd.arg(&request.source_path);

        let output = cmd.output().map_err(|source| ShaderToolchainError::Io {
            context: format!(
                "spawning slangc ({}) for {}",
                self.slangc_path.display(),
                request.source_path.display()
            ),
            source,
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            let raw_output = if stderr.trim().is_empty() {
                stdout.into_owned()
            } else if stdout.trim().is_empty() {
                stderr.into_owned()
            } else {
                format!("{stderr}\n{stdout}")
            };
            let diagnostics = parse_slangc_diagnostics(&raw_output);
            return Err(ShaderToolchainError::CompileFailed {
                source_path: request.source_path.clone(),
                diagnostics,
                raw_output,
            });
        }

        if request.validate_spirv {
            let spirv_val = self.spirv_val_path.as_deref().ok_or_else(|| {
                ShaderToolchainError::ToolNotFound {
                    tool: "spirv-val".to_owned(),
                    detail: "validate_spirv was requested but spirv-val is unavailable".to_owned(),
                }
            })?;
            run_spirv_val(spirv_val, &spv_path, &request.source_label)?;
        }

        let spv_bytes = fs::read(&spv_path).map_err(|source| ShaderToolchainError::Io {
            context: format!("reading compiled SPIR-V {}", spv_path.display()),
            source,
        })?;
        let raw_reflection_json =
            fs::read_to_string(&refl_path).map_err(|source| ShaderToolchainError::Io {
                context: format!("reading slangc reflection JSON {}", refl_path.display()),
                source,
            })?;

        let reflection =
            parse_slang_reflection_json(&raw_reflection_json, request.stage, &request.entry_point)?;
        let module = load_spirv_module_from_bytes(
            request.stage,
            request.entry_point.clone(),
            request.source_label.clone(),
            &spv_bytes,
            reflection,
        )?;

        Ok(SlangcCompiledArtifact {
            module,
            raw_reflection_json,
        })
    }

    pub fn compile_to_files(
        &self,
        request: &SlangcCompileRequest,
        spirv_out_path: &Path,
        reflection_out_path: &Path,
    ) -> Result<SlangcCompiledArtifact, ShaderToolchainError> {
        let artifact = self.compile_to_module(request)?;

        if let Some(parent) = spirv_out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|source| ShaderToolchainError::Io {
                context: format!("creating SPIR-V output dir {}", parent.display()),
                source,
            })?;
        }
        let spv_bytes = spirv_words_to_bytes(&artifact.module.spirv_words);
        fs::write(spirv_out_path, &spv_bytes).map_err(|source| ShaderToolchainError::Io {
            context: format!("writing SPIR-V output {}", spirv_out_path.display()),
            source,
        })?;
        save_reflection_desc_to_file(reflection_out_path, &artifact.module.reflection)?;

        Ok(artifact)
    }
}

#[must_use]
pub fn builtin_slang_module_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("shaders")
        .join("modules")
}

fn validate_compile_request(request: &SlangcCompileRequest) -> Result<(), ShaderToolchainError> {
    if request.entry_point.trim().is_empty() {
        return Err(ShaderToolchainError::InvalidRequest(
            "entry_point must not be empty".to_owned(),
        ));
    }
    if request.source_label.trim().is_empty() {
        return Err(ShaderToolchainError::InvalidRequest(
            "source_label must not be empty".to_owned(),
        ));
    }
    if !request.source_path.is_file() {
        return Err(ShaderToolchainError::InvalidRequest(format!(
            "shader source file does not exist: {}",
            request.source_path.display()
        )));
    }
    Ok(())
}

fn run_spirv_val(
    spirv_val: &Path,
    spv_path: &Path,
    label: &str,
) -> Result<(), ShaderToolchainError> {
    let output = Command::new(spirv_val)
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(spv_path)
        .output()
        .map_err(|source| ShaderToolchainError::Io {
            context: format!("spawning spirv-val ({})", spirv_val.display()),
            source,
        })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        let detail = if stderr.is_empty() { stdout } else { stderr };
        return Err(ShaderToolchainError::ValidationFailed {
            target: label.to_owned(),
            detail,
        });
    }
    Ok(())
}

fn find_binary(env_override: &str, program: &str, probe_flag: &str) -> Option<PathBuf> {
    if let Ok(explicit) = env::var(env_override) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if tool_available(&candidate, probe_flag) {
                return Some(candidate);
            }
        }
    }

    if let Ok(sdk_dir) = env::var("VULKAN_SDK") {
        let bin_name = if cfg!(windows) {
            format!("{program}.exe")
        } else {
            program.to_owned()
        };
        let sdk_candidate = PathBuf::from(sdk_dir).join("bin").join(bin_name);
        if sdk_candidate.is_file() && tool_available(&sdk_candidate, probe_flag) {
            return Some(sdk_candidate);
        }
    }

    let path_candidate = PathBuf::from(program);
    tool_available(&path_candidate, probe_flag).then_some(path_candidate)
}

fn tool_available(program: &Path, probe_flag: &str) -> bool {
    Command::new(program)
        .arg(probe_flag)
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create() -> Result<Self, ShaderToolchainError> {
        let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = env::temp_dir().join(format!("unbound_3d_slangc_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).map_err(|source| ShaderToolchainError::Io {
            context: format!("creating temp directory {}", dir.display()),
            source,
        })?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}
