//! 开发期 `.slang` 着色器热重载管理器。
//!
//! 监听主源码文件及其 `include_dirs` 下的公共/自定义 `.slang` 模块变化；
//! 当编辑引入语法或类型错误时绝不崩溃，完整保留上一个已知可用 [`ShaderModuleDesc`]，
//! 并返回带精确源码行号的结构化编译错误。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::contract::{ShaderModuleDesc, ShaderStage};
use crate::shader_toolchain::compiler::{
    SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain,
};
use crate::shader_toolchain::error::ShaderToolchainError;

/// 热重载编译策略（显式传入所有参数，避免隐式默认值）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReloadPolicy {
    /// 模块搜索目录列表（如可选 `unbound.*` 公共模块根目录或业务自定义模块目录）。
    pub include_dirs: Vec<PathBuf>,
    /// 预处理器宏定义列表。
    pub defines: Vec<(String, Option<String>)>,
    /// `slangc` 优化等级。
    pub optimization: SlangOptimizationLevel,
    /// 是否强制使用 `spirv-val` 校验重编后的 SPIR-V。
    pub validate_spirv: bool,
}

/// 单个受监控着色器的注册规格。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderWatchSpec {
    /// 着色器唯一标识（同时用作 `source_label`）。
    pub id: String,
    /// `.slang` 源文件路径。
    pub source_path: PathBuf,
    /// 着色器阶段。
    pub stage: ShaderStage,
    /// 入口函数名。
    pub entry_point: String,
    /// 编译策略。
    pub policy: ShaderReloadPolicy,
}

/// 单次轮询产生着色器热重载事件。
#[derive(Debug)]
pub enum ShaderReloadEvent {
    /// 重编译成功，已原子切换至新版本纯 SPIR-V 模块。
    Updated {
        /// 着色器唯一标识。
        id: String,
        /// 递增后的模块版本号。
        version: u64,
        /// 新编译产出的纯 SPIR-V 模块与反射信息。
        module: ShaderModuleDesc,
    },
    /// 重编译失败，已安全保留上一个可用版本（零崩溃、零黑屏）。
    Failed {
        /// 着色器唯一标识。
        id: String,
        /// 带准确源码文件路径与行号的编译错误。
        error: ShaderToolchainError,
        /// 当前仍保留生效的已知可用版本号。
        retained_version: u64,
    },
}

#[derive(Debug)]
struct WatchedShaderEntry {
    spec: ShaderWatchSpec,
    current_module: ShaderModuleDesc,
    version: u64,
    last_fingerprint: u64,
}

/// 开发期 `.slang` 着色器热重载管理器。
#[derive(Debug)]
pub struct ShaderHotReloader {
    toolchain: SlangcToolchain,
    entries: BTreeMap<String, WatchedShaderEntry>,
}

impl ShaderHotReloader {
    /// 使用指定 [`SlangcToolchain`] 创建热重载管理器。
    #[must_use]
    pub const fn new(toolchain: SlangcToolchain) -> Self {
        Self {
            toolchain,
            entries: BTreeMap::new(),
        }
    }

    /// 返回底层工具链只读引用。
    #[inline]
    #[must_use]
    pub const fn toolchain(&self) -> &SlangcToolchain {
        &self.toolchain
    }

    /// 注册 `.slang` 着色器并立即执行首次编译（版本从 `1` 开始）。
    pub fn register_and_compile(
        &mut self,
        spec: ShaderWatchSpec,
    ) -> Result<&ShaderModuleDesc, ShaderToolchainError> {
        validate_watch_spec(&spec)?;
        let fingerprint = compute_shader_fingerprint(&spec)?;
        let request = build_compile_request(&spec);
        let artifact = self.toolchain.compile_to_module(&request)?;
        let id = spec.id.clone();

        self.entries.insert(
            id.clone(),
            WatchedShaderEntry {
                spec,
                current_module: artifact.module,
                version: 1,
                last_fingerprint: fingerprint,
            },
        );

        self.entries
            .get(&id)
            .map(|entry| &entry.current_module)
            .ok_or_else(|| {
                ShaderToolchainError::InvalidRequest(format!(
                    "failed to retain registered shader `{id}`"
                ))
            })
    }

    /// 以离线预编译的纯 SPIR-V 模块作为初始版本（版本 `1`）注册热重载条目。
    pub fn register_with_initial_module(
        &mut self,
        spec: ShaderWatchSpec,
        initial_module: ShaderModuleDesc,
    ) -> Result<(), ShaderToolchainError> {
        validate_watch_spec(&spec)?;
        if initial_module.stage != spec.stage {
            return Err(ShaderToolchainError::InvalidRequest(format!(
                "initial module stage ({:?}) does not match watch spec stage ({:?})",
                initial_module.stage, spec.stage
            )));
        }
        let fingerprint = compute_shader_fingerprint(&spec)?;
        self.entries.insert(
            spec.id.clone(),
            WatchedShaderEntry {
                spec,
                current_module: initial_module,
                version: 1,
                last_fingerprint: fingerprint,
            },
        );
        Ok(())
    }

    /// 获取指定着色器当前生效的纯 SPIR-V [`ShaderModuleDesc`]。
    #[must_use]
    pub fn current_module(&self, id: &str) -> Option<&ShaderModuleDesc> {
        self.entries.get(id).map(|entry| &entry.current_module)
    }

    /// 获取指定着色器当前生效版本号。
    #[must_use]
    pub fn current_version(&self, id: &str) -> Option<u64> {
        self.entries.get(id).map(|entry| entry.version)
    }

    /// 显式触发单个着色器的热重载；编译失败时保留上一可用版本并返回带行号的错误。
    pub fn reload_shader(&mut self, id: &str) -> Result<u64, ShaderToolchainError> {
        let entry = self.entries.get_mut(id).ok_or_else(|| {
            ShaderToolchainError::InvalidRequest(format!("unknown watched shader id `{id}`"))
        })?;
        let new_fingerprint = compute_shader_fingerprint(&entry.spec)?;
        let request = build_compile_request(&entry.spec);
        entry.last_fingerprint = new_fingerprint;

        let artifact = self.toolchain.compile_to_module(&request)?;
        entry.current_module = artifact.module;
        entry.version = entry.version.saturating_add(1);
        Ok(entry.version)
    }

    /// 轮询所有已注册着色器及其依赖模块的内容指纹变化，仅对发生改动的条目执行热重载。
    ///
    /// 编译失败不会中断轮询也不会崩溃，调用方可在 [`ShaderReloadEvent::Failed`] 中读取
    /// 精确源码行号诊断，同时继续渲染上一个可用版本。
    pub fn poll_changes(&mut self) -> Vec<ShaderReloadEvent> {
        let mut events = Vec::new();
        for (id, entry) in &mut self.entries {
            let new_fingerprint = match compute_shader_fingerprint(&entry.spec) {
                Ok(fp) => fp,
                Err(error) => {
                    events.push(ShaderReloadEvent::Failed {
                        id: id.clone(),
                        error,
                        retained_version: entry.version,
                    });
                    continue;
                }
            };

            if new_fingerprint == entry.last_fingerprint {
                continue;
            }

            // 无论本次编译成功还是失败均更新指纹，避免对同一份错误源码逐帧重复触发编译。
            entry.last_fingerprint = new_fingerprint;
            let request = build_compile_request(&entry.spec);
            match self.toolchain.compile_to_module(&request) {
                Ok(artifact) => {
                    entry.current_module = artifact.module.clone();
                    entry.version = entry.version.saturating_add(1);
                    events.push(ShaderReloadEvent::Updated {
                        id: id.clone(),
                        version: entry.version,
                        module: artifact.module,
                    });
                }
                Err(error) => {
                    events.push(ShaderReloadEvent::Failed {
                        id: id.clone(),
                        error,
                        retained_version: entry.version,
                    });
                }
            }
        }
        events
    }
}

fn validate_watch_spec(spec: &ShaderWatchSpec) -> Result<(), ShaderToolchainError> {
    if spec.id.trim().is_empty() {
        return Err(ShaderToolchainError::InvalidRequest(
            "watch spec id must not be empty".to_owned(),
        ));
    }
    if spec.entry_point.trim().is_empty() {
        return Err(ShaderToolchainError::InvalidRequest(
            "watch spec entry_point must not be empty".to_owned(),
        ));
    }
    Ok(())
}

fn build_compile_request(spec: &ShaderWatchSpec) -> SlangcCompileRequest {
    SlangcCompileRequest {
        source_path: spec.source_path.clone(),
        stage: spec.stage,
        entry_point: spec.entry_point.clone(),
        source_label: spec.id.clone(),
        include_dirs: spec.policy.include_dirs.clone(),
        defines: spec.policy.defines.clone(),
        optimization: spec.policy.optimization,
        validate_spirv: spec.policy.validate_spirv,
    }
}

/// 计算主源文件及所有 `include_dirs` 内 `.slang` 文件的确定性 64 位 FNV-1a 内容指纹。
fn compute_shader_fingerprint(spec: &ShaderWatchSpec) -> Result<u64, ShaderToolchainError> {
    let mut tracked_files = vec![spec.source_path.clone()];
    for dir in &spec.policy.include_dirs {
        if dir.is_dir() {
            collect_slang_files(dir, &mut tracked_files)?;
        }
    }
    tracked_files.sort();
    tracked_files.dedup();

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for path in &tracked_files {
        let bytes = fs::read(path).map_err(|source| ShaderToolchainError::Io {
            context: format!("hashing watched shader file {}", path.display()),
            source,
        })?;
        hash = fnv1a_update(hash, path.to_string_lossy().as_bytes());
        hash = fnv1a_update(hash, &[0xff]);
        hash = fnv1a_update(hash, &bytes);
        hash = fnv1a_update(hash, &[0x00]);
    }
    Ok(hash)
}

fn collect_slang_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), ShaderToolchainError> {
    let entries = fs::read_dir(dir).map_err(|source| ShaderToolchainError::Io {
        context: format!("scanning shader include dir {}", dir.display()),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| ShaderToolchainError::Io {
            context: format!("reading directory entry in {}", dir.display()),
            source,
        })?;
        let path = entry.path();
        if path.is_dir() {
            collect_slang_files(&path, out)?;
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("slang" | "slangh" | "hlsl")
        ) {
            out.push(path);
        }
    }
    Ok(())
}

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}
