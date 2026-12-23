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

use crate::i18n::SandboxStrings;
use unbound_i18n::{Locale, global_locale};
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

/// 侧边栏/状态卡更新器语义阶段（供 UI 与动作分发单一事实源绑定）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateUiPhase {
    /// 空闲（当前已是最新版本）。
    Idle,
    /// 后台正在检查更新。
    Checking,
    /// 发现可自动下载的新版本。
    Available,
    /// 发现新版本但当前为受管只读安装（禁止伪下载）。
    AvailableManagedReadonly,
    /// 正在下载更新包。
    Downloading,
    /// 下载已暂停。
    Paused,
    /// 更新包已就绪，等待重启安装。
    ReadyToRestart,
    /// 用户已选择稍后重启，保持可随时恢复重启状态。
    RestartDeferred,
    /// 更新流程发生错误。
    Failed,
}

/// 更新器单一语义动作标识（杜绝同一按钮在生命周期内复用冲突语义）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateActionKind {
    /// 无操作。
    None,
    /// 发起手动检查更新。
    CheckUpdates,
    /// 独立取消后台检查任务。
    CancelCheck,
    /// 开始下载新版本。
    Download,
    /// 打开 GitHub Releases 页面。
    OpenReleases,
    /// 重新检查更新。
    Recheck,
    /// 暂停当前下载。
    Pause,
    /// 恢复已暂停的下载。
    Resume,
    /// 独立取消下载任务。
    CancelDownload,
    /// 立即重启并交接外部更新器安装。
    RestartNow,
    /// 稍后提醒并推迟重启安装。
    RemindLater,
    /// 失败后重试检查。
    RetryCheck,
    /// 关闭错误或推迟提示。
    Dismiss,
}

/// 侧边栏更新区只读视图投影。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateUiProjection {
    /// 当前更新器语义阶段。
    pub phase: UpdateUiPhase,
    /// 单行状态摘要文案（含当前版本号或阶段进度）。
    pub status_line: String,
    /// 主按钮标签（如 `Check Updates` / `Download v0.2.0` / `Restart Now`）。
    pub primary_label: String,
    /// 主按钮对应的唯一语义动作。
    pub primary_action: UpdateActionKind,
    /// 可选次按钮标签（如 `Remind Later` / `Cancel` / `Dismiss` / `Releases`）。
    pub secondary_label: Option<String>,
    /// 可选次按钮对应的唯一语义动作。
    pub secondary_action: Option<UpdateActionKind>,
    /// 独立取消操作位标签（仅在检查中 / 下载中 / 已暂停阶段提供）。
    pub cancel_label: Option<String>,
    /// 独立取消操作位对应的唯一语义动作。
    pub cancel_action: Option<UpdateActionKind>,
    /// 下载确定百分比（0..=100），若无确定进度则为 `None`。
    pub progress_percent: Option<u8>,
    /// 是否为受管只读安装（禁止呈现伪下载按钮）。
    pub is_managed_readonly: bool,
}

/// 3D Showcase 主壳层持有的自更新控制器。
#[derive(Clone)]
pub struct ShowcaseUpdater {
    runtime: Arc<AppUpdaterRuntime>,
    startup_auto_check_enabled: bool,
    exit_handoff_dispatched: Arc<AtomicBool>,
    last_error_note: Option<String>,
    deferred_restart_version: Option<String>,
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
            deferred_restart_version: None,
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
            deferred_restart_version: None,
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

    /// 返回用户已选择“稍后提醒”的目标版本标签（若存在）。
    #[must_use]
    pub fn deferred_restart_version(&self) -> Option<&str> {
        self.deferred_restart_version.as_deref()
    }

    /// 生成面向侧边栏更新区的只读文案与按钮投影（使用当前全局语种）。
    #[must_use]
    pub fn ui_projection(&self) -> UpdateUiProjection {
        self.ui_projection_for_locale(global_locale())
    }

    /// 生成面向侧边栏更新区的指定语种只读文案与按钮投影。
    #[must_use]
    pub fn ui_projection_for_locale(&self, locale: Locale) -> UpdateUiProjection {
        let snapshot = self.runtime.banner_snapshot();
        project_banner_snapshot(
            &snapshot,
            self.is_busy(),
            env!("CARGO_PKG_VERSION"),
            self.last_error_note.as_deref(),
            self.deferred_restart_version.as_deref(),
            locale,
        )
    }

    /// 按显式单一语义动作执行更新器操作。
    pub fn handle_action(&mut self, action: UpdateActionKind) -> UpdateActionOutcome {
        match action {
            UpdateActionKind::None => UpdateActionOutcome::None,
            UpdateActionKind::CheckUpdates
            | UpdateActionKind::Recheck
            | UpdateActionKind::RetryCheck => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                let _ = self.runtime.check_for_updates();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::CancelCheck | UpdateActionKind::CancelDownload => {
                self.last_error_note = None;
                let _ = self.runtime.cancel_active();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::Download => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                let _ = self.runtime.download_update();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::OpenReleases => {
                open_external_url(&releases_page_url());
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::Pause => {
                let _ = self.runtime.pause_download();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::Resume => {
                self.last_error_note = None;
                let _ = self.runtime.resume_download();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::RestartNow => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                match self.runtime.commit_and_restart() {
                    Ok(plan) => UpdateActionOutcome::RequestAppExit(plan),
                    Err(err) => {
                        let strings = SandboxStrings::for_locale(global_locale());
                        self.last_error_note = Some(strings.fmt_updater_error_handoff_failed(err));
                        UpdateActionOutcome::Dispatched
                    }
                }
            }
            UpdateActionKind::RemindLater => {
                if let UpdateBannerSnapshot::ReadyToRestart { target_version, .. } =
                    self.runtime.banner_snapshot()
                {
                    self.deferred_restart_version = Some(format_version_tag(&target_version));
                    UpdateActionOutcome::Dispatched
                } else {
                    UpdateActionOutcome::None
                }
            }
            UpdateActionKind::Dismiss => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                UpdateActionOutcome::Dispatched
            }
        }
    }

    /// 响应侧边栏更新区主按钮点击（严格映射当前投影的 `primary_action`）。
    pub fn handle_primary_click(&mut self) -> UpdateActionOutcome {
        let action = self.ui_projection().primary_action;
        self.handle_action(action)
    }

    /// 响应侧边栏更新区次按钮点击（严格映射当前投影的 `secondary_action`）。
    pub fn handle_secondary_click(&mut self) -> UpdateActionOutcome {
        let action = self
            .ui_projection()
            .secondary_action
            .unwrap_or(UpdateActionKind::None);
        self.handle_action(action)
    }

    /// 响应独立取消操作位点击（严格映射当前投影的 `cancel_action`）。
    pub fn handle_cancel_click(&mut self) -> UpdateActionOutcome {
        let action = self
            .ui_projection()
            .cancel_action
            .unwrap_or(UpdateActionKind::None);
        self.handle_action(action)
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

fn project_banner_snapshot(
    snapshot: &UpdateBannerSnapshot,
    is_busy: bool,
    version: &str,
    last_error_note: Option<&str>,
    deferred_restart_version: Option<&str>,
    locale: Locale,
) -> UpdateUiProjection {
    let strings = SandboxStrings::for_locale(locale);
    if let Some(note) = last_error_note {
        return UpdateUiProjection {
            phase: UpdateUiPhase::Failed,
            status_line: strings.fmt_updater_status_with_version(note, version),
            primary_label: String::from(strings.updater_btn_retry_check),
            primary_action: UpdateActionKind::RetryCheck,
            secondary_label: Some(String::from(strings.updater_btn_dismiss)),
            secondary_action: Some(UpdateActionKind::Dismiss),
            cancel_label: None,
            cancel_action: None,
            progress_percent: None,
            is_managed_readonly: false,
        };
    }

    match snapshot {
        UpdateBannerSnapshot::Hidden => {
            if is_busy {
                UpdateUiProjection {
                    phase: UpdateUiPhase::Checking,
                    status_line: strings.fmt_updater_status_checking(version),
                    primary_label: String::from(strings.updater_btn_cancel_check),
                    primary_action: UpdateActionKind::CancelCheck,
                    secondary_label: None,
                    secondary_action: None,
                    cancel_label: Some(String::from(strings.updater_btn_cancel_check)),
                    cancel_action: Some(UpdateActionKind::CancelCheck),
                    progress_percent: None,
                    is_managed_readonly: false,
                }
            } else {
                UpdateUiProjection {
                    phase: UpdateUiPhase::Idle,
                    status_line: strings.fmt_updater_status_up_to_date(version),
                    primary_label: String::from(strings.updater_btn_check_updates),
                    primary_action: UpdateActionKind::CheckUpdates,
                    secondary_label: Some(String::from(strings.updater_btn_releases)),
                    secondary_action: Some(UpdateActionKind::OpenReleases),
                    cancel_label: None,
                    cancel_action: None,
                    progress_percent: None,
                    is_managed_readonly: false,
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
            let tag = format_version_tag(target_version);
            if *managed_readonly {
                UpdateUiProjection {
                    phase: UpdateUiPhase::AvailableManagedReadonly,
                    status_line: strings.fmt_updater_status_available_managed(&tag),
                    primary_label: String::from(strings.updater_btn_open_releases),
                    primary_action: UpdateActionKind::OpenReleases,
                    secondary_label: Some(String::from(strings.updater_btn_recheck)),
                    secondary_action: Some(UpdateActionKind::Recheck),
                    cancel_label: None,
                    cancel_action: None,
                    progress_percent: None,
                    is_managed_readonly: true,
                }
            } else {
                let status_line = if *download_bytes > 0 {
                    let kind = if *is_incremental {
                        strings.updater_size_kind_delta
                    } else {
                        strings.updater_size_kind_full
                    };
                    let size = format_compact_bytes(*download_bytes);
                    strings.fmt_updater_status_available_with_size(kind, size, &tag)
                } else {
                    strings.fmt_updater_status_available(&tag)
                };
                UpdateUiProjection {
                    phase: UpdateUiPhase::Available,
                    status_line,
                    primary_label: strings.fmt_updater_btn_download(&tag),
                    primary_action: UpdateActionKind::Download,
                    secondary_label: Some(String::from(strings.updater_btn_releases)),
                    secondary_action: Some(UpdateActionKind::OpenReleases),
                    cancel_label: None,
                    cancel_action: None,
                    progress_percent: None,
                    is_managed_readonly: false,
                }
            }
        }
        UpdateBannerSnapshot::Downloading {
            target_version,
            progress_percent,
            paused,
            stage_detail,
        } => {
            let tag = format_version_tag(target_version);
            let detail = progress_percent.map_or_else(
                || stage_detail.clone(),
                |p| strings.fmt_updater_status_downloading_percent(stage_detail, p),
            );
            let status_line = if *paused {
                strings.fmt_updater_status_downloading_paused(&detail, &tag)
            } else {
                strings.fmt_updater_status_downloading_active(&detail, &tag)
            };
            let (phase, primary_label, primary_action) = if *paused {
                (
                    UpdateUiPhase::Paused,
                    strings.updater_btn_resume,
                    UpdateActionKind::Resume,
                )
            } else {
                (
                    UpdateUiPhase::Downloading,
                    strings.updater_btn_pause,
                    UpdateActionKind::Pause,
                )
            };
            UpdateUiProjection {
                phase,
                status_line,
                primary_label: String::from(primary_label),
                primary_action,
                secondary_label: Some(String::from(strings.updater_btn_cancel)),
                secondary_action: Some(UpdateActionKind::CancelDownload),
                cancel_label: Some(String::from(strings.updater_btn_cancel)),
                cancel_action: Some(UpdateActionKind::CancelDownload),
                progress_percent: *progress_percent,
                is_managed_readonly: false,
            }
        }
        UpdateBannerSnapshot::ReadyToRestart {
            target_version,
            requires_elevation,
        } => {
            let tag = format_version_tag(target_version);
            if deferred_restart_version.is_some_and(|deferred| deferred == tag) {
                return UpdateUiProjection {
                    phase: UpdateUiPhase::RestartDeferred,
                    status_line: strings.fmt_updater_status_restart_deferred(&tag),
                    primary_label: String::from(strings.updater_btn_restart_now),
                    primary_action: UpdateActionKind::RestartNow,
                    secondary_label: Some(String::from(strings.updater_btn_dismiss)),
                    secondary_action: Some(UpdateActionKind::Dismiss),
                    cancel_label: None,
                    cancel_action: None,
                    progress_percent: Some(100),
                    is_managed_readonly: false,
                };
            }
            let status_line = if *requires_elevation {
                strings.fmt_updater_status_ready_to_install_admin(&tag)
            } else {
                strings.fmt_updater_status_ready_to_install(&tag)
            };
            UpdateUiProjection {
                phase: UpdateUiPhase::ReadyToRestart,
                status_line,
                primary_label: String::from(strings.updater_btn_restart_now),
                primary_action: UpdateActionKind::RestartNow,
                secondary_label: Some(String::from(strings.updater_btn_remind_later)),
                secondary_action: Some(UpdateActionKind::RemindLater),
                cancel_label: None,
                cancel_action: None,
                progress_percent: Some(100),
                is_managed_readonly: false,
            }
        }
        UpdateBannerSnapshot::Failed {
            summary,
            can_resume,
            ..
        } => {
            let (primary_label, primary_action) = if *can_resume {
                (strings.updater_btn_resume_update, UpdateActionKind::Resume)
            } else {
                (
                    strings.updater_btn_retry_check,
                    UpdateActionKind::RetryCheck,
                )
            };
            UpdateUiProjection {
                phase: UpdateUiPhase::Failed,
                status_line: strings.fmt_updater_status_failed(summary),
                primary_label: String::from(primary_label),
                primary_action,
                secondary_label: Some(String::from(strings.updater_btn_dismiss)),
                secondary_action: Some(UpdateActionKind::Dismiss),
                cancel_label: None,
                cancel_action: None,
                progress_percent: None,
                is_managed_readonly: false,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        SHOWCASE_3D_APP_NAME, SHOWCASE_3D_EXTERNAL_UPDATER_BIN, SHOWCASE_3D_RELEASE_REPO,
        ShowcaseUpdater, UpdateActionKind, UpdateUiPhase, project_banner_snapshot,
        releases_page_url,
    };
    use unbound_i18n::Locale;
    use unbound_updater_ui::UpdateBannerSnapshot;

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
        let ui = updater.ui_projection_for_locale(Locale::EnUs);
        assert_eq!(ui.phase, UpdateUiPhase::Idle);
        assert!(ui.status_line.contains("Up to date"));
        assert_eq!(ui.primary_label, "Check Updates");
        assert_eq!(ui.primary_action, UpdateActionKind::CheckUpdates);
        assert_eq!(ui.secondary_label.as_deref(), Some("Releases"));
        assert_eq!(ui.secondary_action, Some(UpdateActionKind::OpenReleases));
        assert!(ui.cancel_action.is_none());
    }

    #[test]
    fn ready_to_restart_splits_restart_now_and_remind_later_buttons() {
        let snapshot = UpdateBannerSnapshot::ReadyToRestart {
            target_version: String::from("0.2.0"),
            requires_elevation: false,
        };
        let ui = project_banner_snapshot(&snapshot, false, "0.1.0", None, None, Locale::EnUs);
        assert_eq!(ui.phase, UpdateUiPhase::ReadyToRestart);
        assert_eq!(ui.primary_action, UpdateActionKind::RestartNow);
        assert_eq!(ui.primary_label, "Restart Now");
        assert_eq!(ui.secondary_action, Some(UpdateActionKind::RemindLater));
        assert_eq!(ui.secondary_label.as_deref(), Some("Remind Later"));
        assert_eq!(ui.progress_percent, Some(100));

        let deferred = project_banner_snapshot(
            &snapshot,
            false,
            "0.1.0",
            None,
            Some("v0.2.0"),
            Locale::ZhCn,
        );
        assert_eq!(deferred.phase, UpdateUiPhase::RestartDeferred);
        assert_eq!(deferred.primary_action, UpdateActionKind::RestartNow);
        assert_eq!(deferred.secondary_action, Some(UpdateActionKind::Dismiss));
        assert!(deferred.status_line.contains("v0.2.0"));
    }

    #[test]
    fn checking_and_downloading_expose_independent_cancel_slots() {
        let checking = project_banner_snapshot(
            &UpdateBannerSnapshot::Hidden,
            true,
            "0.1.0",
            None,
            None,
            Locale::EnUs,
        );
        assert_eq!(checking.phase, UpdateUiPhase::Checking);
        assert_eq!(checking.cancel_action, Some(UpdateActionKind::CancelCheck));
        assert_eq!(checking.cancel_label.as_deref(), Some("Cancel Check"));

        let downloading = project_banner_snapshot(
            &UpdateBannerSnapshot::Downloading {
                target_version: String::from("0.2.0"),
                progress_percent: Some(42),
                paused: false,
                stage_detail: String::from("1.0 / 2.4 MiB"),
            },
            true,
            "0.1.0",
            None,
            None,
            Locale::EnUs,
        );
        assert_eq!(downloading.phase, UpdateUiPhase::Downloading);
        assert_eq!(downloading.primary_action, UpdateActionKind::Pause);
        assert_eq!(
            downloading.secondary_action,
            Some(UpdateActionKind::CancelDownload)
        );
        assert_eq!(
            downloading.cancel_action,
            Some(UpdateActionKind::CancelDownload)
        );
        assert_eq!(downloading.progress_percent, Some(42));

        let managed = project_banner_snapshot(
            &UpdateBannerSnapshot::Available {
                target_version: String::from("0.2.0"),
                download_bytes: 0,
                full_package_bytes: 0,
                is_incremental: false,
                managed_readonly: true,
            },
            false,
            "0.1.0",
            None,
            None,
            Locale::EnUs,
        );
        assert_eq!(managed.phase, UpdateUiPhase::AvailableManagedReadonly);
        assert!(managed.is_managed_readonly);
        assert_ne!(managed.primary_action, UpdateActionKind::Download);
        assert_eq!(managed.primary_action, UpdateActionKind::OpenReleases);
    }

    #[test]
    fn all_seven_locales_projection_covers_all_banner_states() {
        let cases = [
            (UpdateBannerSnapshot::Hidden, false),
            (UpdateBannerSnapshot::Hidden, true),
            (
                UpdateBannerSnapshot::Available {
                    target_version: String::from("0.2.0"),
                    download_bytes: 2 * 1024 * 1024,
                    full_package_bytes: 8 * 1024 * 1024,
                    is_incremental: true,
                    managed_readonly: false,
                },
                false,
            ),
            (
                UpdateBannerSnapshot::Available {
                    target_version: String::from("0.2.0"),
                    download_bytes: 0,
                    full_package_bytes: 0,
                    is_incremental: false,
                    managed_readonly: true,
                },
                false,
            ),
            (
                UpdateBannerSnapshot::Downloading {
                    target_version: String::from("0.2.0"),
                    progress_percent: Some(42),
                    paused: false,
                    stage_detail: String::from("1.0 / 2.4 MiB"),
                },
                true,
            ),
            (
                UpdateBannerSnapshot::Downloading {
                    target_version: String::from("0.2.0"),
                    progress_percent: None,
                    paused: true,
                    stage_detail: String::from("paused"),
                },
                false,
            ),
            (
                UpdateBannerSnapshot::ReadyToRestart {
                    target_version: String::from("0.2.0"),
                    requires_elevation: true,
                },
                false,
            ),
            (
                UpdateBannerSnapshot::Failed {
                    summary: String::from("HTTP 502"),
                    can_resume: true,
                    is_network_related: true,
                },
                false,
            ),
            (
                UpdateBannerSnapshot::Failed {
                    summary: String::from("HTTP 504"),
                    can_resume: false,
                    is_network_related: true,
                },
                false,
            ),
        ];

        for (snapshot, is_busy) in &cases {
            let en = project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, None, Locale::EnUs);
            let zh_cn =
                project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, None, Locale::ZhCn);
            let zh_tw =
                project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, None, Locale::ZhTw);

            let is_downloading_active = matches!(
                snapshot,
                UpdateBannerSnapshot::Downloading { paused: false, .. }
            );
            if !is_downloading_active {
                assert_ne!(
                    zh_tw.status_line, zh_cn.status_line,
                    "zh-TW status_line must differ from zh-CN for {snapshot:?}"
                );
            }
            for locale in Locale::ALL {
                let ui = project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, None, locale);
                assert!(!ui.status_line.is_empty());
                assert!(!ui.primary_label.is_empty());
                if matches!(snapshot, UpdateBannerSnapshot::ReadyToRestart { .. }) {
                    assert!(ui.secondary_label.is_some());
                    assert_eq!(ui.secondary_action, Some(UpdateActionKind::RemindLater));
                }
                if matches!(
                    locale,
                    Locale::JaJp | Locale::KoKr | Locale::DeDe | Locale::FrFr
                ) {
                    assert_ne!(
                        ui.status_line, en.status_line,
                        "{locale:?} status_line fell back to en-US for {snapshot:?}"
                    );
                }
            }
        }
    }
}
