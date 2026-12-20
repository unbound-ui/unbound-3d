//! Unbound 3D Showcase 真实自更新闭环集成层。
//!
//! 本模块将 `unbound-updater`（[`AppUpdaterRuntime`]）接入 3D Showcase 桌面宿主，负责：
//! - 构造面向公开仓库 `unbound-ui/unbound-3d` Releases 的更新配置与运行时；
//! - 向侧边栏 UI 投影简洁的只读状态摘要与动态主/次操作按钮标签；
//! - 处理手动检查、下载、暂停/恢复、取消、重启交接与打开 Releases 页面的用户交互；
//! - 处理窗口启动时的自动检查（默认在无头与单测中关闭，保持严格 0-FPS 休眠）与
//!   应用正常退出时的 `on_exit` 延迟交接。

use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use unbound_updater_ui::{
    AppUpdaterConfig, AppUpdaterRuntime, ExternalUpdaterLaunchPlan, UpdateBannerSnapshot,
    UpdaterBackend, UpdaterResult,
};

/// 3D Showcase 公开 GitHub 发布仓库标识。
pub const SHOWCASE_3D_RELEASE_REPO: &str = "unbound-ui/unbound-3d";
/// 3D Showcase 对外应用名称。
pub const SHOWCASE_3D_APP_NAME: &str = "Unbound 3D Showcase";
/// 3D Showcase 伴生外部更新器可执行文件名。
#[cfg(windows)]
pub const SHOWCASE_3D_EXTERNAL_UPDATER_BIN: &str = "unbound-3d-showcase-updater.exe";
/// 3D Showcase 伴生外部更新器可执行文件名。
#[cfg(not(windows))]
pub const SHOWCASE_3D_EXTERNAL_UPDATER_BIN: &str = "unbound-3d-showcase-updater";

/// 侧边栏更新区动作执行结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateActionOutcome {
    /// 未触发状态变化。
    None,
    /// 已向后台更新运行时派发任务或更新提示文本。
    Dispatched,
    /// 已拉起外部更新器，请求宿主立即优雅退出主进程。
    RequestAppExit(ExternalUpdaterLaunchPlan),
}

/// 侧边栏更新区只读视图投影。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateUiProjection {
    /// 单行状态摘要文案（含当前版本号或阶段进度）。
    pub status_line: String,
    /// 主按钮标签（如 `Check Updates` / `Download v0.2.0` / `Restart & Update`）。
    pub primary_label: String,
    /// 可选次按钮标签（如 `Cancel` / `Releases`）。
    pub secondary_label: Option<String>,
}

/// 3D Showcase 主壳层持有的自更新控制器。
#[derive(Clone)]
pub struct ShowcaseUpdater {
    runtime: Arc<AppUpdaterRuntime>,
    startup_auto_check_enabled: bool,
    exit_handoff_dispatched: Arc<AtomicBool>,
    last_error_note: Option<String>,
}

impl ShowcaseUpdater {
    /// 构造 3D Showcase 生产环境默认 [`AppUpdaterConfig`]。
    #[must_use]
    pub fn default_config() -> AppUpdaterConfig {
        AppUpdaterConfig::new(
            SHOWCASE_3D_RELEASE_REPO,
            SHOWCASE_3D_APP_NAME,
            env!("CARGO_PKG_VERSION"),
            SHOWCASE_3D_EXTERNAL_UPDATER_BIN,
        )
        .with_ed25519_public_key_hex(option_env!("UNBOUND_RELEASE_ED25519_PUBLIC_KEY_HEX"))
        .with_auto_download(false)
    }

    /// 使用默认生产后端构造实时更新控制器（默认禁用启动自动检查以保护无头测试）。
    #[must_use]
    pub fn new_default() -> Self {
        let config = Self::default_config();
        let runtime = AppUpdaterRuntime::new(config).unwrap_or_else(|_| {
            // 兜底最小配置仅涉及内存状态初始化，确保构造路径永不失败。
            let fallback = AppUpdaterConfig::new(
                SHOWCASE_3D_RELEASE_REPO,
                SHOWCASE_3D_APP_NAME,
                env!("CARGO_PKG_VERSION"),
                SHOWCASE_3D_EXTERNAL_UPDATER_BIN,
            )
            .with_ed25519_public_key_hex(option_env!("UNBOUND_RELEASE_ED25519_PUBLIC_KEY_HEX"));
            AppUpdaterRuntime::new(fallback).expect("fallback AppUpdaterRuntime must initialize")
        });
        Self {
            runtime: Arc::new(runtime),
            startup_auto_check_enabled: false,
            exit_handoff_dispatched: Arc::new(AtomicBool::new(false)),
            last_error_note: None,
        }
    }

    /// 使用自定义配置与后端构造更新控制器（供确定性离线测试注入）。
    pub fn with_backend(
        config: AppUpdaterConfig,
        backend: Arc<dyn UpdaterBackend>,
    ) -> UpdaterResult<Self> {
        let runtime = AppUpdaterRuntime::with_backend(config, backend)?;
        Ok(Self {
            runtime: Arc::new(runtime),
            startup_auto_check_enabled: false,
            exit_handoff_dispatched: Arc::new(AtomicBool::new(false)),
            last_error_note: None,
        })
    }

    /// 启用或禁用启动阶段自动检查更新（仅窗口模式开启，单测与离屏模式保持关闭）。
    #[must_use]
    pub fn with_startup_auto_check(mut self, enabled: bool) -> Self {
        self.startup_auto_check_enabled = enabled;
        self
    }

    /// 返回底层 [`AppUpdaterRuntime`] 引用。
    #[must_use]
    pub fn runtime(&self) -> &Arc<AppUpdaterRuntime> {
        &self.runtime
    }

    /// 在应用初始化阶段按开关幂等触发启动 `auto_check`。
    pub fn on_startup(&self) -> bool {
        if self.startup_auto_check_enabled {
            self.runtime.maybe_trigger_startup_auto_check()
        } else {
            false
        }
    }

    /// 返回后台检查或下载任务是否仍在运行（决定 Tick 是否需要轮询刷新）。
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.runtime.coordinator().is_busy()
    }

    /// 获取当前 [`UpdateBannerSnapshot`]。
    #[must_use]
    pub fn banner_snapshot(&self) -> UpdateBannerSnapshot {
        self.runtime.banner_snapshot()
    }

    /// 生成面向侧边栏更新区的只读文案与按钮投影。
    #[must_use]
    pub fn ui_projection(&self) -> UpdateUiProjection {
        let version = env!("CARGO_PKG_VERSION");
        if let Some(note) = &self.last_error_note {
            return UpdateUiProjection {
                status_line: format!("v{version} | {note}"),
                primary_label: String::from("Check Updates"),
                secondary_label: Some(String::from("Releases")),
            };
        }

        let snapshot = self.runtime.banner_snapshot();
        match snapshot {
            UpdateBannerSnapshot::Hidden => {
                if self.is_busy() {
                    UpdateUiProjection {
                        status_line: format!("v{version} | Checking for updates..."),
                        primary_label: String::from("Cancel"),
                        secondary_label: None,
                    }
                } else {
                    UpdateUiProjection {
                        status_line: format!("v{version} | Up to date"),
                        primary_label: String::from("Check Updates"),
                        secondary_label: Some(String::from("Releases")),
                    }
                }
            }
            UpdateBannerSnapshot::Available {
                target_version,
                download_bytes,
                is_incremental,
                managed_readonly,
                ..
            } => {
                let tag = format_version_tag(&target_version);
                if managed_readonly {
                    UpdateUiProjection {
                        status_line: format!("Update {tag} available (managed install)"),
                        primary_label: String::from("Open Releases"),
                        secondary_label: Some(String::from("Recheck")),
                    }
                } else {
                    let size_hint = if download_bytes > 0 {
                        let kind = if is_incremental { "delta" } else { "full" };
                        format!(" ({kind} {})", format_compact_bytes(download_bytes))
                    } else {
                        String::new()
                    };
                    UpdateUiProjection {
                        status_line: format!("Update {tag} available{size_hint}"),
                        primary_label: format!("Download {tag}"),
                        secondary_label: Some(String::from("Releases")),
                    }
                }
            }
            UpdateBannerSnapshot::Downloading {
                target_version,
                progress_percent,
                paused,
                stage_detail,
            } => {
                let tag = format_version_tag(&target_version);
                let pct = progress_percent.map_or_else(
                    || stage_detail.clone(),
                    |p| format!("{p}% ({stage_detail})"),
                );
                let prefix = if paused { "Paused" } else { "Updating" };
                UpdateUiProjection {
                    status_line: format!("{prefix} {tag}: {pct}"),
                    primary_label: if paused {
                        String::from("Resume")
                    } else {
                        String::from("Pause")
                    },
                    secondary_label: Some(String::from("Cancel")),
                }
            }
            UpdateBannerSnapshot::ReadyToRestart {
                target_version,
                requires_elevation,
            } => {
                let tag = format_version_tag(&target_version);
                let suffix = if requires_elevation { " (Admin)" } else { "" };
                UpdateUiProjection {
                    status_line: format!("Ready to install {tag}{suffix}"),
                    primary_label: String::from("Restart & Update"),
                    secondary_label: None,
                }
            }
            UpdateBannerSnapshot::Failed {
                summary,
                can_resume,
                ..
            } => UpdateUiProjection {
                status_line: format!("Update failed: {summary}"),
                primary_label: if can_resume {
                    String::from("Resume Update")
                } else {
                    String::from("Retry Check")
                },
                secondary_label: Some(String::from("Releases")),
            },
        }
    }

    /// 响应侧边栏更新区主按钮点击。
    pub fn handle_primary_click(&mut self) -> UpdateActionOutcome {
        self.last_error_note = None;
        match self.runtime.banner_snapshot() {
            UpdateBannerSnapshot::Hidden => {
                if self.is_busy() {
                    let _ = self.runtime.cancel_active();
                } else {
                    let _ = self.runtime.check_for_updates();
                }
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::Available {
                managed_readonly: true,
                ..
            } => {
                open_external_url(&releases_page_url());
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::Available {
                managed_readonly: false,
                ..
            } => {
                let _ = self.runtime.download_update();
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::Downloading { paused: false, .. } => {
                let _ = self.runtime.pause_download();
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::Downloading { paused: true, .. } => {
                let _ = self.runtime.resume_download();
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::ReadyToRestart { .. } => {
                match self.runtime.commit_and_restart() {
                    Ok(plan) => UpdateActionOutcome::RequestAppExit(plan),
                    Err(err) => {
                        self.last_error_note = Some(format!("Restart handoff failed: {err}"));
                        UpdateActionOutcome::Dispatched
                    }
                }
            }
            UpdateBannerSnapshot::Failed { can_resume, .. } => {
                if can_resume {
                    let _ = self.runtime.resume_download();
                } else {
                    let _ = self.runtime.check_for_updates();
                }
                UpdateActionOutcome::Dispatched
            }
        }
    }

    /// 响应侧边栏更新区次按钮点击（取消下载、重新检查或打开 GitHub Releases）。
    pub fn handle_secondary_click(&mut self) -> UpdateActionOutcome {
        self.last_error_note = None;
        match self.runtime.banner_snapshot() {
            UpdateBannerSnapshot::Downloading { .. } => {
                let _ = self.runtime.cancel_active();
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::Available {
                managed_readonly: true,
                ..
            } => {
                let _ = self.runtime.check_for_updates();
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::Hidden
            | UpdateBannerSnapshot::Available {
                managed_readonly: false,
                ..
            }
            | UpdateBannerSnapshot::Failed { .. } => {
                open_external_url(&releases_page_url());
                UpdateActionOutcome::Dispatched
            }
            UpdateBannerSnapshot::ReadyToRestart { .. } => UpdateActionOutcome::None,
        }
    }

    /// 宿主正常退出临界区调用（进程生命周期内幂等，仅触发一次）：
    /// 若存在已暂存待应用事务且开启了退出应用，则拉起伴生外部更新器。
    pub fn on_exit(&self) -> UpdaterResult<Option<ExternalUpdaterLaunchPlan>> {
        if self.exit_handoff_dispatched.swap(true, Ordering::AcqRel) {
            return Ok(None);
        }
        self.runtime.on_exit()
    }
}

/// 返回本仓库公开 GitHub Releases 页面地址。
#[must_use]
pub fn releases_page_url() -> String {
    format!("https://github.com/{SHOWCASE_3D_RELEASE_REPO}/releases")
}

/// 使用系统默认浏览器打开指定外部链接（仅允许 http/https）。
pub fn open_external_url(url: &str) {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("cmd").args(["/C", "start", "", url]).spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(url).spawn();
    }
}

fn format_version_tag(raw: &str) -> String {
    if raw.starts_with('v') || raw.starts_with('V') {
        raw.to_owned()
    } else {
        format!("v{raw}")
    }
}

fn format_compact_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let value = bytes as f64;
    if value >= MIB {
        format!("{:.1} MiB", value / MIB)
    } else if value >= KIB {
        format!("{:.0} KiB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_targets_unbound_3d_repo_and_companion_updater() {
        let cfg = ShowcaseUpdater::default_config();
        assert_eq!(cfg.repo, SHOWCASE_3D_RELEASE_REPO);
        assert_eq!(cfg.app_name, SHOWCASE_3D_APP_NAME);
        assert_eq!(cfg.external_updater_name, SHOWCASE_3D_EXTERNAL_UPDATER_BIN);
        assert!(!cfg.auto_download);
        assert!(releases_page_url().contains("unbound-ui/unbound-3d"));
    }

    #[test]
    fn default_updater_starts_idle_without_startup_network_activity() {
        let updater = ShowcaseUpdater::new_default();
        assert!(!updater.on_startup());
        assert!(!updater.is_busy());
        let ui = updater.ui_projection();
        assert!(ui.status_line.contains("Up to date"));
        assert_eq!(ui.primary_label, "Check Updates");
        assert_eq!(ui.secondary_label.as_deref(), Some("Releases"));
    }
}
