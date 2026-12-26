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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReloadPolicy {
    pub include_dirs: Vec<PathBuf>,
    pub defines: Vec<(String, Option<String>)>,
    pub optimization: SlangOptimizationLevel,
    pub validate_spirv: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderWatchSpec {
    pub id: String,
    pub source_path: PathBuf,
    pub stage: ShaderStage,
    pub entry_point: String,
    pub policy: ShaderReloadPolicy,
}

#[derive(Debug)]
pub enum ShaderReloadEvent {
    Updated {
        id: String,
        version: u64,
        module: ShaderModuleDesc,
    },
    Failed {
        id: String,
        error: ShaderToolchainError,
        retained_version: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReloadErrorSummary {
    pub summary: String,
    pub source_path: Option<PathBuf>,
    pub diagnostics: Vec<ShaderDiagnostic>,
}

impl ShaderReloadErrorSummary {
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderEntryReloadStatus {
    pub id: String,
    pub source_path: PathBuf,
    pub version: u64,
    pub compiling: bool,
    pub last_compile_duration_ms: Option<u64>,
    pub last_error: Option<ShaderReloadErrorSummary>,
    pub tracked_dependency_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderHotReloadStatus {
    pub watched_count: usize,
    pub pending_compilations: usize,
    pub total_reloads_succeeded: u64,
    pub total_reloads_failed: u64,
    pub last_compile_duration_ms: Option<u64>,
    pub last_error: Option<(String, ShaderReloadErrorSummary)>,
    pub entries: Vec<ShaderEntryReloadStatus>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ShaderDependencyGraph {
    forward: BTreeMap<String, BTreeSet<PathBuf>>,
    reverse: BTreeMap<PathBuf, BTreeSet<String>>,
}

impl ShaderDependencyGraph {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            forward: BTreeMap::new(),
            reverse: BTreeMap::new(),
        }
    }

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

    #[must_use]
    pub fn dependencies_of(&self, id: &str) -> Option<&BTreeSet<PathBuf>> {
        self.forward.get(id)
    }

    #[must_use]
    pub fn dependents_of(&self, path: &Path) -> Vec<String> {
        let normalized = normalize_path(path);
        self.reverse
            .get(&normalized)
            .map(|set| set.iter().cloned().collect())
            .unwrap_or_default()
    }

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

    #[inline]
    #[must_use]
    pub const fn toolchain(&self) -> &SlangcToolchain {
        &self.toolchain
    }

    #[inline]
    #[must_use]
    pub const fn dependency_graph(&self) -> &ShaderDependencyGraph {
        &self.dep_graph
    }

    #[must_use]
    pub fn dependencies_of(&self, id: &str) -> Option<&BTreeSet<PathBuf>> {
        self.dep_graph.dependencies_of(id)
    }

    #[must_use]
    pub fn dependents_of(&self, path: &Path) -> Vec<String> {
        self.dep_graph.dependents_of(path)
    }

    #[must_use]
    pub fn has_pending_compilations(&self) -> bool {
        self.entries.values().any(|entry| entry.compiling)
    }

    #[must_use]
    pub fn pending_compilation_count(&self) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.compiling)
            .count()
    }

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

    #[must_use]
    pub fn current_module(&self, id: &str) -> Option<&ShaderModuleDesc> {
        self.entries.get(id).map(|entry| &entry.current_module)
    }

    #[must_use]
    pub fn current_version(&self, id: &str) -> Option<u64> {
        self.entries.get(id).map(|entry| entry.version)
    }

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

    pub fn enqueue_async_reload(&mut self, id: &str) -> Result<u64, ShaderToolchainError> {
        let (spec, generation) = {
            let entry = self.entries.get_mut(id).ok_or_else(|| {
                ShaderToolchainError::InvalidRequest(format!("unknown watched shader id `{id}`"))
            })?;
            entry.in_flight_generation = entry.in_flight_generation.saturating_add(1);
            entry.compiling = true;
            (entry.spec.clone(), entry.in_flight_generation)
        };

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
    Module(String),
    RelativePath(String),
    SystemPath(String),
}

fn parse_slang_dependency_directives(source: &str) -> Vec<DependencyDirective> {
    let stripped = strip_slang_comments(source);
    let mut directives = Vec::new();

    for raw_line in stripped.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }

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
        let src = concat!(
            "\n",
            "/",
            "/ import ignored.commented_out;\n",
            "/",
            "*\n",
            "   #include \"also_ignored.slangh\"\n",
            "   import ignored.block_comment;\n",
            "*",
            "/\n",
            "import unbound.camera;\n",
            "exported import unbound.lighting;\n",
            "__exported import custom.toon_helper;\n",
            "import \"local/palette.slang\";\n",
            "#include \"shared/noise.slangh\"\n",
            "#include <unbound/common.slangh>\n",
        );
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
