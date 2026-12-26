//! 开发期 `.slang` 着色器异步依赖图热重载管理器。
//!
//! 特性：
//! - 解析 `.slang` 的 `import` 与 `#include` 传递依赖边并维护正向/反向索引，
//!   修改共享模块（如 `unbound/*.slang`）时仅重编实际引用该模块的入口着色器；
//! - 在后台工作线程异步执行 `slangc` CLI 编译，主线程轮询接口严格零阻塞；
//! - 暴露显式 [`ShaderHotReloader::notify_paths_changed`] 路径推送接口，不强绑任何 OS 文件监控依赖；
//! - 当编辑引入语法或类型错误时绝不崩溃，完整保留上一个已知可用 [`ShaderModuleDesc`]，
//!   并在 [`ShaderHotReloadStatus`] 中输出版本号、编译耗时与带精确源码行号的结构化错误诊断。

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::contract::{ShaderModuleDesc, ShaderStage};
use crate::shader_toolchain::compiler::{
    SlangOptimizationLevel, SlangcCompileRequest, SlangcCompiledArtifact, SlangcToolchain,
};
use crate::shader_toolchain::error::{ShaderDiagnostic, ShaderToolchainError};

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

/// 单次轮询产生的着色器热重载事件。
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

/// 结构化热重载错误诊断快照（便于调试面板、宿主控制器与测试直接消费）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReloadErrorSummary {
    /// 人类可读的错误摘要消息。
    pub summary: String,
    /// 触发错误的源文件路径（如有）。
    pub source_path: Option<PathBuf>,
    /// 解析后的结构化编译器诊断列表（含文件、行号、列号与错误码）。
    pub diagnostics: Vec<ShaderDiagnostic>,
}

impl ShaderReloadErrorSummary {
    /// 从 [`ShaderToolchainError`] 提取结构化错误诊断快照。
    #[must_use]
    pub fn from_error(error: &ShaderToolchainError) -> Self {
        match error {
            ShaderToolchainError::CompileFailed {
                source_path,
                diagnostics,
                ..
            } => Self {
                summary: error.to_string(),
                source_path: Some(source_path.clone()),
                diagnostics: diagnostics.clone(),
            },
            _ => Self {
                summary: error.to_string(),
                source_path: None,
                diagnostics: Vec::new(),
            },
        }
    }
}

/// 单个受监控着色器的结构化热重载状态快照。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderEntryReloadStatus {
    /// 着色器唯一标识。
    pub id: String,
    /// 入口源文件路径。
    pub source_path: PathBuf,
    /// 当前生效版本号（从 `1` 开始，每次成功热替换递增）。
    pub version: u64,
    /// 是否有后台异步编译任务正在执行中。
    pub compiling: bool,
    /// 最近一次编译耗时（毫秒，尚未触发过编译时为 `None`）。
    pub last_compile_duration_ms: Option<u64>,
    /// 最近一次失败的结构化错误诊断（成功恢复后自动清空）。
    pub last_error: Option<ShaderReloadErrorSummary>,
    /// 当前依赖图追踪的传递依赖文件数量（含入口文件自身）。
    pub tracked_dependency_count: usize,
}

/// 整个 [`ShaderHotReloader`] 的聚合结构化热重载状态快照。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderHotReloadStatus {
    /// 已注册受监控着色器总数。
    pub watched_count: usize,
    /// 当前后台工作线程中正在编译的任务数。
    pub pending_compilations: usize,
    /// 累计成功热重载次数。
    pub total_reloads_succeeded: u64,
    /// 累计失败热重载次数（已自动回退保留旧版本）。
    pub total_reloads_failed: u64,
    /// 最近一次完成的编译耗时（毫秒）。
    pub last_compile_duration_ms: Option<u64>,
    /// 最近一次失败的着色器 ID 与错误诊断（若有）。
    pub last_error: Option<(String, ShaderReloadErrorSummary)>,
    /// 按着色器 ID 排序的逐条目状态快照。
    pub entries: Vec<ShaderEntryReloadStatus>,
}

/// Slang 源文件 `import` / `#include` 传递依赖图与反向索引。
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ShaderDependencyGraph {
    /// 正向索引：入口着色器 ID -> 其传递依赖的所有规范化文件路径（含自身）。
    forward: BTreeMap<String, BTreeSet<PathBuf>>,
    /// 反向索引：规范化文件路径 -> 所有直接或间接依赖该文件的入口着色器 ID。
    reverse: BTreeMap<PathBuf, BTreeSet<String>>,
}

impl ShaderDependencyGraph {
    /// 创建空依赖图。
    #[must_use]
    pub const fn new() -> Self {
        Self {
            forward: BTreeMap::new(),
            reverse: BTreeMap::new(),
        }
    }

    /// 更新指定入口着色器的传递依赖集合，并同步刷新反向索引。
    pub fn update_shader(&mut self, id: &str, deps: BTreeSet<PathBuf>) {
        if let Some(old_deps) = self.forward.remove(id) {
            for old_path in old_deps {
                if let Some(dependents) = self.reverse.get_mut(&old_path) {
                    dependents.remove(id);
                    if dependents.is_empty() {
                        self.reverse.remove(&old_path);
                    }
                }
            }
        }

        for path in &deps {
            self.reverse
                .entry(path.clone())
                .or_default()
                .insert(id.to_owned());
        }
        self.forward.insert(id.to_owned(), deps);
    }

    /// 移除指定入口着色器的所有正向与反向依赖边。
    pub fn remove_shader(&mut self, id: &str) {
        if let Some(old_deps) = self.forward.remove(id) {
            for old_path in old_deps {
                if let Some(dependents) = self.reverse.get_mut(&old_path) {
                    dependents.remove(id);
                    if dependents.is_empty() {
                        self.reverse.remove(&old_path);
                    }
                }
            }
        }
    }

    /// 查询指定入口着色器当前追踪的全部传递依赖文件路径（含入口文件自身）。
    #[must_use]
    pub fn dependencies_of(&self, id: &str) -> Option<&BTreeSet<PathBuf>> {
        self.forward.get(id)
    }

    /// 查询直接或间接依赖指定文件路径的所有入口着色器 ID（按字典序去重）。
    #[must_use]
    pub fn dependents_of(&self, path: &Path) -> Vec<String> {
        let normalized = normalize_path(path);
        self.reverse
            .get(&normalized)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// 给定一组发生变更的文件路径，返回所有受影响的入口着色器 ID（按字典序去重）。
    #[must_use]
    pub fn affected_shaders(&self, changed_paths: &[PathBuf]) -> Vec<String> {
        let mut affected = BTreeSet::new();
        for path in changed_paths {
            let normalized = normalize_path(path);
            if let Some(dependents) = self.reverse.get(&normalized) {
                for id in dependents {
                    affected.insert(id.clone());
                }
            }
        }
        affected.into_iter().collect()
    }
}

struct CompileJob {
    id: String,
    generation: u64,
    request: SlangcCompileRequest,
}

struct CompileOutcome {
    id: String,
    generation: u64,
    duration_ms: u64,
    result: Result<SlangcCompiledArtifact, ShaderToolchainError>,
}

struct AsyncCompileWorker {
    job_tx: Option<Sender<CompileJob>>,
    outcome_rx: Receiver<CompileOutcome>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncCompileWorker {
    fn spawn(toolchain: SlangcToolchain) -> Self {
        let (job_tx, job_rx) = mpsc::channel::<CompileJob>();
        let (outcome_tx, outcome_rx) = mpsc::channel::<CompileOutcome>();
        let handle = thread::Builder::new()
            .name("unbound-slang-hot-reload".to_owned())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    let started = Instant::now();
                    let result = toolchain.compile_to_module(&job.request);
                    let duration_ms =
                        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                    if outcome_tx
                        .send(CompileOutcome {
                            id: job.id,
                            generation: job.generation,
                            duration_ms,
                            result,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .ok();

        Self {
            job_tx: Some(job_tx),
            outcome_rx,
            handle,
        }
    }

    fn enqueue(&self, job: CompileJob) -> Result<(), ShaderToolchainError> {
        let Some(tx) = self.job_tx.as_ref() else {
            return Err(ShaderToolchainError::InvalidRequest(
                "async shader compiler worker channel is closed".to_owned(),
            ));
        };
        tx.send(job).map_err(|_| {
            ShaderToolchainError::InvalidRequest(
                "async shader compiler worker thread terminated unexpectedly".to_owned(),
            )
        })
    }

    fn try_recv(&self) -> Result<CompileOutcome, TryRecvError> {
        self.outcome_rx.try_recv()
    }
}

impl Drop for AsyncCompileWorker {
    fn drop(&mut self) {
        // 先关闭发送端，通知后台线程退出循环，再等待线程干净收尾。
        drop(self.job_tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl fmt::Debug for AsyncCompileWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncCompileWorker")
            .field("active", &self.job_tx.is_some())
            .finish()
    }
}

#[derive(Debug)]
struct WatchedShaderEntry {
    spec: ShaderWatchSpec,
    current_module: ShaderModuleDesc,
    version: u64,
    last_fingerprint: u64,
    in_flight_generation: u64,
    compiling: bool,
    last_compile_duration_ms: Option<u64>,
    last_error: Option<ShaderReloadErrorSummary>,
}

/// 开发期 `.slang` 着色器异步依赖图热重载管理器。
#[derive(Debug)]
pub struct ShaderHotReloader {
    toolchain: SlangcToolchain,
    entries: BTreeMap<String, WatchedShaderEntry>,
    dep_graph: ShaderDependencyGraph,
    worker: Option<AsyncCompileWorker>,
    total_reloads_succeeded: u64,
    total_reloads_failed: u64,
    last_compile_duration_ms: Option<u64>,
    last_error: Option<(String, ShaderReloadErrorSummary)>,
}

impl ShaderHotReloader {
    /// 使用指定 [`SlangcToolchain`] 创建热重载管理器。
    ///
    /// 后台编译线程按需懒启动，并在管理器销毁时自动安全回收。
    #[must_use]
    pub const fn new(toolchain: SlangcToolchain) -> Self {
        Self {
            toolchain,
            entries: BTreeMap::new(),
            dep_graph: ShaderDependencyGraph::new(),
            worker: None,
            total_reloads_succeeded: 0,
            total_reloads_failed: 0,
            last_compile_duration_ms: None,
            last_error: None,
        }
    }

    /// 返回底层工具链只读引用。
    #[inline]
    #[must_use]
    pub const fn toolchain(&self) -> &SlangcToolchain {
        &self.toolchain
    }

    /// 返回当前维护的 `.slang` 依赖图与反向索引只读引用。
    #[inline]
    #[must_use]
    pub const fn dependency_graph(&self) -> &ShaderDependencyGraph {
        &self.dep_graph
    }

    /// 查询指定入口着色器当前追踪的全部传递依赖文件路径（含入口文件自身）。
    #[must_use]
    pub fn dependencies_of(&self, id: &str) -> Option<&BTreeSet<PathBuf>> {
        self.dep_graph.dependencies_of(id)
    }

    /// 查询直接或间接依赖指定文件路径的所有入口着色器 ID（按字典序去重）。
    #[must_use]
    pub fn dependents_of(&self, path: &Path) -> Vec<String> {
        self.dep_graph.dependents_of(path)
    }

    /// 返回当前是否有后台异步编译任务正在执行。
    #[must_use]
    pub fn has_pending_compilations(&self) -> bool {
        self.entries.values().any(|entry| entry.compiling)
    }

    /// 返回当前后台异步编译中的任务数量。
    #[must_use]
    pub fn pending_compilation_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.compiling)
            .count()
    }

    /// 返回单个受监控着色器的结构化状态快照。
    #[must_use]
    pub fn entry_status(&self, id: &str) -> Option<ShaderEntryReloadStatus> {
        let entry = self.entries.get(id)?;
        let tracked_dependency_count = self.dep_graph.dependencies_of(id).map_or(0, BTreeSet::len);
        Some(ShaderEntryReloadStatus {
            id: id.to_owned(),
            source_path: entry.spec.source_path.clone(),
            version: entry.version,
            compiling: entry.compiling,
            last_compile_duration_ms: entry.last_compile_duration_ms,
            last_error: entry.last_error.clone(),
            tracked_dependency_count,
        })
    }

    /// 返回聚合热重载状态快照（含版本号、耗时、最后一次错误诊断及逐条目状态）。
    #[must_use]
    pub fn status(&self) -> ShaderHotReloadStatus {
        let entries = self
            .entries
            .keys()
            .filter_map(|id| self.entry_status(id))
            .collect();
        ShaderHotReloadStatus {
            watched_count: self.entries.len(),
            pending_compilations: self.pending_compilation_count(),
            total_reloads_succeeded: self.total_reloads_succeeded,
            total_reloads_failed: self.total_reloads_failed,
            last_compile_duration_ms: self.last_compile_duration_ms,
            last_error: self.last_error.clone(),
            entries,
        }
    }

    /// 注册 `.slang` 着色器、解析其传递依赖图并立即执行首次编译（版本从 `1` 开始）。
    pub fn register_and_compile(
        &mut self,
        spec: ShaderWatchSpec,
    ) -> Result<&ShaderModuleDesc, ShaderToolchainError> {
        validate_watch_spec(&spec)?;
        let deps = resolve_transitive_dependencies(&spec);
        let fingerprint = compute_dependencies_fingerprint(&deps)?;
        let request = build_compile_request(&spec);

        let started = Instant::now();
        let artifact = self.toolchain.compile_to_module(&request)?;
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        let id = spec.id.clone();
        self.dep_graph.update_shader(&id, deps);
        self.last_compile_duration_ms = Some(duration_ms);

        self.entries.insert(
            id.clone(),
            WatchedShaderEntry {
                spec,
                current_module: artifact.module,
                version: 1,
                last_fingerprint: fingerprint,
                in_flight_generation: 0,
                compiling: false,
                last_compile_duration_ms: Some(duration_ms),
                last_error: None,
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

    /// 以离线预编译的纯 SPIR-V 模块作为初始版本（版本 `1`）注册热重载条目并构建依赖图。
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
        let deps = resolve_transitive_dependencies(&spec);
        let fingerprint = compute_dependencies_fingerprint(&deps)?;
        let id = spec.id.clone();
        self.dep_graph.update_shader(&id, deps);
        self.entries.insert(
            id,
            WatchedShaderEntry {
                spec,
                current_module: initial_module,
                version: 1,
                last_fingerprint: fingerprint,
                in_flight_generation: 0,
                compiling: false,
                last_compile_duration_ms: None,
                last_error: None,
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

    /// 显式推送外部检测到的变更文件路径，仅对依赖图中受影响的入口着色器派发异步重编。
    ///
    /// 本接口**严格零阻塞**：立即返回本次派发至后台工作线程的着色器 ID 列表，
    /// 调用方在渲染主循环中通过 [`Self::poll_async_results`] 非阻塞回收编译结果。
    pub fn notify_paths_changed(&mut self, changed_paths: &[PathBuf]) -> Vec<String> {
        let affected = self.dep_graph.affected_shaders(changed_paths);
        if affected.is_empty() {
            return Vec::new();
        }

        let mut dispatched = Vec::with_capacity(affected.len());
        for id in affected {
            if self.enqueue_async_reload(&id).is_ok() {
                dispatched.push(id);
            }
        }
        dispatched
    }

    /// 显式将单个受监控着色器派发至后台工作线程执行异步重编（零阻塞）。
    pub fn enqueue_async_reload(&mut self, id: &str) -> Result<u64, ShaderToolchainError> {
        let (spec, generation) = {
            let entry = self.entries.get_mut(id).ok_or_else(|| {
                ShaderToolchainError::InvalidRequest(format!("unknown watched shader id `{id}`"))
            })?;
            entry.in_flight_generation = entry.in_flight_generation.saturating_add(1);
            entry.compiling = true;
            (entry.spec.clone(), entry.in_flight_generation)
        };

        // 刷新依赖图与指纹，确保新加入或移除的 `import` / `#include` 及时反映在反向索引中。
        let deps = resolve_transitive_dependencies(&spec);
        if let Ok(fp) = compute_dependencies_fingerprint(&deps)
            && let Some(entry) = self.entries.get_mut(id)
        {
            entry.last_fingerprint = fp;
        }
        self.dep_graph.update_shader(id, deps);

        let request = build_compile_request(&spec);
        let worker = self.ensure_worker_started();
        if let Err(err) = worker.enqueue(CompileJob {
            id: id.to_owned(),
            generation,
            request,
        }) {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.compiling = false;
            }
            return Err(err);
        }

        Ok(generation)
    }

    /// 扫描所有受监控着色器各自依赖集合的内容指纹变化，并将发生改动的条目派发至后台异步编译。
    ///
    /// 与同步 [`Self::poll_changes`] 不同，本接口不等待 `slangc` 返回，适合无外部文件监控时的
    /// 低开销主循环轮询。
    pub fn scan_and_enqueue_changes(&mut self) -> Vec<String> {
        let ids: Vec<String> = self.entries.keys().cloned().collect();
        let mut dispatched = Vec::new();
        for id in ids {
            let Some(spec) = self.entries.get(&id).map(|e| e.spec.clone()) else {
                continue;
            };
            let deps = resolve_transitive_dependencies(&spec);
            let changed = match compute_dependencies_fingerprint(&deps) {
                Ok(new_fp) => {
                    let prev_fp = self.entries.get(&id).map_or(0, |e| e.last_fingerprint);
                    if new_fp != prev_fp {
                        if let Some(entry) = self.entries.get_mut(&id) {
                            entry.last_fingerprint = new_fp;
                        }
                        self.dep_graph.update_shader(&id, deps);
                        true
                    } else {
                        false
                    }
                }
                Err(_) => true,
            };

            if changed && self.enqueue_async_reload(&id).is_ok() {
                dispatched.push(id);
            }
        }
        dispatched
    }

    /// 非阻塞回收后台编译工作线程已完成的全部热重载结果。
    ///
    /// - 严格使用 `try_recv()`，主线程零阻塞；
    /// - 对快速连续编辑产生的过期编译任务自动丢弃，仅应用最新 `generation` 的结果；
    /// - 编译失败时完整保留上一版有效 [`ShaderModuleDesc`] 与版本号，并记录结构化错误诊断。
    pub fn poll_async_results(&mut self) -> Vec<ShaderReloadEvent> {
        let mut outcomes = Vec::new();
        if let Some(worker) = self.worker.as_ref() {
            loop {
                match worker.try_recv() {
                    Ok(outcome) => outcomes.push(outcome),
                    Err(TryRecvError::Empty | TryRecvError::Disconnected) => break,
                }
            }
        }

        let mut events = Vec::with_capacity(outcomes.len());
        for outcome in outcomes {
            let Some(entry) = self.entries.get_mut(&outcome.id) else {
                continue;
            };
            // 丢弃已被更新一次派发取代的过期后台任务结果，防止旧结果覆盖新编辑。
            if outcome.generation < entry.in_flight_generation {
                continue;
            }

            entry.compiling = false;
            entry.last_compile_duration_ms = Some(outcome.duration_ms);
            self.last_compile_duration_ms = Some(outcome.duration_ms);

            match outcome.result {
                Ok(artifact) => {
                    entry.current_module = artifact.module.clone();
                    entry.version = entry.version.saturating_add(1);
                    entry.last_error = None;
                    self.total_reloads_succeeded = self.total_reloads_succeeded.saturating_add(1);
                    let spec = entry.spec.clone();
                    let version = entry.version;
                    let deps = resolve_transitive_dependencies(&spec);
                    if let Ok(fp) = compute_dependencies_fingerprint(&deps)
                        && let Some(updated_entry) = self.entries.get_mut(&outcome.id)
                    {
                        updated_entry.last_fingerprint = fp;
                    }
                    self.dep_graph.update_shader(&outcome.id, deps);
                    events.push(ShaderReloadEvent::Updated {
                        id: outcome.id,
                        version,
                        module: artifact.module,
                    });
                }
                Err(error) => {
                    let summary = ShaderReloadErrorSummary::from_error(&error);
                    entry.last_error = Some(summary.clone());
                    let retained_version = entry.version;
                    self.total_reloads_failed = self.total_reloads_failed.saturating_add(1);
                    self.last_error = Some((outcome.id.clone(), summary));
                    events.push(ShaderReloadEvent::Failed {
                        id: outcome.id,
                        error,
                        retained_version,
                    });
                }
            }
        }
        events
    }

    /// 显式同步触发单个着色器的热重载；编译失败时保留上一可用版本并返回带行号的错误。
    pub fn reload_shader(&mut self, id: &str) -> Result<u64, ShaderToolchainError> {
        let spec = self
            .entries
            .get(id)
            .ok_or_else(|| {
                ShaderToolchainError::InvalidRequest(format!("unknown watched shader id `{id}`"))
            })?
            .spec
            .clone();

        let deps = resolve_transitive_dependencies(&spec);
        let new_fingerprint = compute_dependencies_fingerprint(&deps)?;
        self.dep_graph.update_shader(id, deps);
        let request = build_compile_request(&spec);

        if let Some(entry) = self.entries.get_mut(id) {
            entry.last_fingerprint = new_fingerprint;
        }

        let started = Instant::now();
        let compile_res = self.toolchain.compile_to_module(&request);
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.last_compile_duration_ms = Some(duration_ms);

        match compile_res {
            Ok(artifact) => {
                let entry = self.entries.get_mut(id).ok_or_else(|| {
                    ShaderToolchainError::InvalidRequest(format!(
                        "unknown watched shader id `{id}`"
                    ))
                })?;
                entry.current_module = artifact.module;
                entry.version = entry.version.saturating_add(1);
                entry.last_compile_duration_ms = Some(duration_ms);
                entry.last_error = None;
                self.total_reloads_succeeded = self.total_reloads_succeeded.saturating_add(1);
                Ok(entry.version)
            }
            Err(error) => {
                let summary = ShaderReloadErrorSummary::from_error(&error);
                if let Some(entry) = self.entries.get_mut(id) {
                    entry.last_compile_duration_ms = Some(duration_ms);
                    entry.last_error = Some(summary.clone());
                }
                self.total_reloads_failed = self.total_reloads_failed.saturating_add(1);
                self.last_error = Some((id.to_owned(), summary));
                Err(error)
            }
        }
    }

    /// 同步轮询所有已注册着色器各自依赖图内的内容指纹变化，仅对受影响的条目执行热重载。
    ///
    /// 编译失败不会中断轮询也不会崩溃，调用方可在 [`ShaderReloadEvent::Failed`] 中读取
    /// 精确源码行号诊断，同时继续渲染上一个可用版本。
    pub fn poll_changes(&mut self) -> Vec<ShaderReloadEvent> {
        let ids: Vec<String> = self.entries.keys().cloned().collect();
        let mut events = Vec::new();
        for id in ids {
            let Some(spec) = self.entries.get(&id).map(|entry| entry.spec.clone()) else {
                continue;
            };
            let deps = resolve_transitive_dependencies(&spec);
            let new_fingerprint = match compute_dependencies_fingerprint(&deps) {
                Ok(fp) => fp,
                Err(error) => {
                    let summary = ShaderReloadErrorSummary::from_error(&error);
                    let retained_version = self.entries.get_mut(&id).map_or(0, |entry| {
                        entry.last_error = Some(summary.clone());
                        entry.version
                    });
                    self.total_reloads_failed = self.total_reloads_failed.saturating_add(1);
                    self.last_error = Some((id.clone(), summary));
                    events.push(ShaderReloadEvent::Failed {
                        id,
                        error,
                        retained_version,
                    });
                    continue;
                }
            };

            let prev_fingerprint = self
                .entries
                .get(&id)
                .map_or(0, |entry| entry.last_fingerprint);
            if new_fingerprint == prev_fingerprint {
                continue;
            }

            // 无论本次编译成功还是失败均更新指纹与依赖图，避免对同一份错误源码逐帧重复触发编译。
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.last_fingerprint = new_fingerprint;
            }
            self.dep_graph.update_shader(&id, deps);

            let request = build_compile_request(&spec);
            let started = Instant::now();
            let compile_res = self.toolchain.compile_to_module(&request);
            let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
            self.last_compile_duration_ms = Some(duration_ms);

            match compile_res {
                Ok(artifact) => {
                    let version = if let Some(entry) = self.entries.get_mut(&id) {
                        entry.current_module = artifact.module.clone();
                        entry.version = entry.version.saturating_add(1);
                        entry.last_compile_duration_ms = Some(duration_ms);
                        entry.last_error = None;
                        entry.version
                    } else {
                        continue;
                    };
                    self.total_reloads_succeeded = self.total_reloads_succeeded.saturating_add(1);
                    events.push(ShaderReloadEvent::Updated {
                        id,
                        version,
                        module: artifact.module,
                    });
                }
                Err(error) => {
                    let summary = ShaderReloadErrorSummary::from_error(&error);
                    let retained_version = self.entries.get_mut(&id).map_or(0, |entry| {
                        entry.last_compile_duration_ms = Some(duration_ms);
                        entry.last_error = Some(summary.clone());
                        entry.version
                    });
                    self.total_reloads_failed = self.total_reloads_failed.saturating_add(1);
                    self.last_error = Some((id.clone(), summary));
                    events.push(ShaderReloadEvent::Failed {
                        id,
                        error,
                        retained_version,
                    });
                }
            }
        }
        events
    }

    fn ensure_worker_started(&mut self) -> &AsyncCompileWorker {
        let toolchain = self.toolchain.clone();
        self.worker
            .get_or_insert_with(|| AsyncCompileWorker::spawn(toolchain))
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

/// 解析单个 `.slang` 入口着色器的所有传递 `import` / `#include` 依赖文件（含自身，防环）。
#[must_use]
pub fn resolve_transitive_dependencies(spec: &ShaderWatchSpec) -> BTreeSet<PathBuf> {
    let root = normalize_path(&spec.source_path);
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    visited.insert(root.clone());
    queue.push_back(root);

    while let Some(current_file) = queue.pop_front() {
        let Ok(source) = fs::read_to_string(&current_file) else {
            continue;
        };
        let directives = parse_slang_dependency_directives(&source);
        let current_dir = current_file.parent().unwrap_or_else(|| Path::new(""));
        for directive in directives {
            if let Some(resolved) =
                resolve_directive_path(&directive, current_dir, &spec.policy.include_dirs)
            {
                let normalized = normalize_path(&resolved);
                if visited.insert(normalized.clone()) {
                    queue.push_back(normalized);
                }
            }
        }
    }

    visited
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DependencyDirective {
    /// `import foo.bar;` 模块路径。
    Module(String),
    /// `#include "rel/path.slang"` 或 `import "rel/path.slang";`。
    RelativePath(String),
    /// `#include <path/to/header.slangh>`。
    SystemPath(String),
}

/// 从 Slang 源码中提取所有 `import` 与 `#include` 依赖指令（自动跳过单行与块注释）。
fn parse_slang_dependency_directives(source: &str) -> Vec<DependencyDirective> {
    let stripped = strip_slang_comments(source);
    let mut directives = Vec::new();

    for raw_line in stripped.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

        // 1. 预处理指令：`#include "foo.slang"` 或 `#include <foo.slangh>`。
        if let Some(after_hash) = trimmed.strip_prefix('#') {
            let after_hash = after_hash.trim_start();
            if let Some(after_inc) = after_hash.strip_prefix("include")
                && after_inc
                    .chars()
                    .next()
                    .is_some_and(|ch| ch.is_whitespace() || ch == '"' || ch == '<')
            {
                let rest = after_inc.trim_start();
                if let Some(quoted) = rest.strip_prefix('"')
                    && let Some(end) = quoted.find('"')
                {
                    let target = quoted[..end].trim();
                    if !target.is_empty() {
                        directives.push(DependencyDirective::RelativePath(target.to_owned()));
                    }
                } else if let Some(angled) = rest.strip_prefix('<')
                    && let Some(end) = angled.find('>')
                {
                    let target = angled[..end].trim();
                    if !target.is_empty() {
                        directives.push(DependencyDirective::SystemPath(target.to_owned()));
                    }
                }
                continue;
            }
        }

        // 2. Slang `import` 语句（支持 `import a.b;`, `exported import a.b;`, `__exported import a.b;`, `import "a/b.slang";`）。
        for statement in trimmed.split(';') {
            let stmt = statement.trim();
            if stmt.is_empty() {
                continue;
            }
            let after_export = stmt
                .strip_prefix("__exported")
                .or_else(|| stmt.strip_prefix("exported"))
                .filter(|rest| rest.chars().next().is_some_and(char::is_whitespace))
                .map_or(stmt, str::trim_start);

            let Some(after_import) = after_export.strip_prefix("import") else {
                continue;
            };
            if !after_import
                .chars()
                .next()
                .is_some_and(|ch| ch.is_whitespace() || ch == '"')
            {
                continue;
            }
            let target = after_import.trim();
            if let Some(quoted) = target.strip_prefix('"') {
                if let Some(end) = quoted.find('"') {
                    let path_str = quoted[..end].trim();
                    if !path_str.is_empty() {
                        directives.push(DependencyDirective::RelativePath(path_str.to_owned()));
                    }
                }
            } else if !target.is_empty() {
                // 模块名允许 `a.b.c` 或带空格的 `a . b`，提取合法标识符与点号序列。
                let module_name: String = target
                    .chars()
                    .filter(|ch| !ch.is_whitespace())
                    .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '_' || *ch == '.')
                    .collect();
                if !module_name.is_empty() {
                    directives.push(DependencyDirective::Module(module_name));
                }
            }
        }
    }

    directives
}

/// 剥离 `//` 行注释与 `/* ... */` 块注释，同时完整保留字符串字面量与换行结构。
fn strip_slang_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let bytes = source.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_string = false;
    let mut in_block_comment = false;

    while i < len {
        if in_block_comment {
            if bytes[i] == b'*' && i + 1 < len && bytes[i + 1] == b'/' {
                in_block_comment = false;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }

        if in_string {
            let ch = source[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            if ch == '\\' && i + 1 < len {
                let next_ch = source[i + 1..].chars().next().unwrap_or('\0');
                out.push(next_ch);
                i += 1 + next_ch.len_utf8();
            } else {
                if ch == '"' {
                    in_string = false;
                }
                i += ch.len_utf8();
            }
            continue;
        }

        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            in_block_comment = true;
            i += 2;
            continue;
        }

        let ch = source[i..].chars().next().unwrap_or('\0');
        if ch == '"' {
            in_string = true;
        }
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn resolve_directive_path(
    directive: &DependencyDirective,
    current_dir: &Path,
    include_dirs: &[PathBuf],
) -> Option<PathBuf> {
    match directive {
        DependencyDirective::Module(module_name) => {
            let mut rel = PathBuf::new();
            for seg in module_name.split('.').filter(|s| !s.is_empty()) {
                rel.push(seg);
            }
            let search_roots =
                std::iter::once(current_dir).chain(include_dirs.iter().map(PathBuf::as_path));
            for root in search_roots {
                for ext in ["slang", "slangh", "hlsl"] {
                    let candidate = root.join(&rel).with_extension(ext);
                    if candidate.is_file() {
                        return Some(candidate);
                    }
                }
            }
            None
        }
        DependencyDirective::RelativePath(rel_str) => {
            let rel = Path::new(rel_str);
            let search_roots =
                std::iter::once(current_dir).chain(include_dirs.iter().map(PathBuf::as_path));
            resolve_file_in_roots(rel, search_roots)
        }
        DependencyDirective::SystemPath(rel_str) => {
            let rel = Path::new(rel_str);
            let search_roots = include_dirs
                .iter()
                .map(PathBuf::as_path)
                .chain(std::iter::once(current_dir));
            resolve_file_in_roots(rel, search_roots)
        }
    }
}

fn resolve_file_in_roots<'a>(rel: &Path, roots: impl Iterator<Item = &'a Path>) -> Option<PathBuf> {
    if rel.is_absolute() && rel.is_file() {
        return Some(rel.to_path_buf());
    }
    for root in roots {
        let candidate = root.join(rel);
        if candidate.is_file() {
            return Some(candidate);
        }
        if rel.extension().is_none() {
            for ext in ["slang", "slangh", "hlsl"] {
                let with_ext = candidate.with_extension(ext);
                if with_ext.is_file() {
                    return Some(with_ext);
                }
            }
        }
    }
    None
}

fn normalize_path(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

/// 计算单个着色器实际传递依赖文件集合的确定性 64 位 FNV-1a 内容指纹。
fn compute_dependencies_fingerprint(
    tracked_files: &BTreeSet<PathBuf>,
) -> Result<u64, ShaderToolchainError> {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for path in tracked_files {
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

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::{DependencyDirective, parse_slang_dependency_directives};

    #[test]
    fn parses_import_and_include_directives_ignoring_comments() {
        let src = r#"
// import ignored.commented_out;
/*
   #include "also_ignored.slangh"
   import ignored.block_comment;
*/
import unbound.camera;
exported import unbound.lighting;
__exported import custom.toon_helper;
import "local/palette.slang";
#include "shared/noise.slangh"
#include <unbound/common.slangh>
"#;
        let parsed = parse_slang_dependency_directives(src);
        assert_eq!(
            parsed,
            vec![
                DependencyDirective::Module("unbound.camera".to_owned()),
                DependencyDirective::Module("unbound.lighting".to_owned()),
                DependencyDirective::Module("custom.toon_helper".to_owned()),
                DependencyDirective::RelativePath("local/palette.slang".to_owned()),
                DependencyDirective::RelativePath("shared/noise.slangh".to_owned()),
                DependencyDirective::SystemPath("unbound/common.slangh".to_owned()),
            ]
        );
    }
}
