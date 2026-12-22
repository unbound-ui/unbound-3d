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
            locale,
        )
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
                        let strings = SandboxStrings::for_locale(global_locale());
                        self.last_error_note = Some(strings.fmt_updater_error_handoff_failed(err));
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

fn project_banner_snapshot(
    snapshot: &UpdateBannerSnapshot,
    is_busy: bool,
    version: &str,
    last_error_note: Option<&str>,
    locale: Locale,
) -> UpdateUiProjection {
    let strings = SandboxStrings::for_locale(locale);
    if let Some(note) = last_error_note {
        return UpdateUiProjection {
            status_line: strings.fmt_updater_status_with_version(note, version),
            primary_label: String::from(strings.updater_btn_check_updates),
            secondary_label: Some(String::from(strings.updater_btn_releases)),
        };
    }

    match snapshot {
        UpdateBannerSnapshot::Hidden => {
            if is_busy {
                UpdateUiProjection {
                    status_line: strings.fmt_updater_status_checking(version),
                    primary_label: String::from(strings.updater_btn_cancel),
                    secondary_label: None,
                }
            } else {
                UpdateUiProjection {
                    status_line: strings.fmt_updater_status_up_to_date(version),
                    primary_label: String::from(strings.updater_btn_check_updates),
                    secondary_label: Some(String::from(strings.updater_btn_releases)),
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
                    status_line: strings.fmt_updater_status_available_managed(&tag),
                    primary_label: String::from(strings.updater_btn_open_releases),
                    secondary_label: Some(String::from(strings.updater_btn_recheck)),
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
                    status_line,
                    primary_label: strings.fmt_updater_btn_download(&tag),
                    secondary_label: Some(String::from(strings.updater_btn_releases)),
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
            UpdateUiProjection {
                status_line,
                primary_label: String::from(if *paused {
                    strings.updater_btn_resume
                } else {
                    strings.updater_btn_pause
                }),
                secondary_label: Some(String::from(strings.updater_btn_cancel)),
            }
        }
        UpdateBannerSnapshot::ReadyToRestart {
            target_version,
            requires_elevation,
        } => {
            let tag = format_version_tag(target_version);
            let status_line = if *requires_elevation {
                strings.fmt_updater_status_ready_to_install_admin(&tag)
            } else {
                strings.fmt_updater_status_ready_to_install(&tag)
            };
            UpdateUiProjection {
                status_line,
                primary_label: String::from(strings.updater_btn_restart_and_update),
                secondary_label: None,
            }
        }
        UpdateBannerSnapshot::Failed {
            summary,
            can_resume,
            ..
        } => UpdateUiProjection {
            status_line: strings.fmt_updater_status_failed(summary),
            primary_label: String::from(if *can_resume {
                strings.updater_btn_resume_update
            } else {
                strings.updater_btn_retry_check
            }),
            secondary_label: Some(String::from(strings.updater_btn_releases)),
        },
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
        let ui = updater.ui_projection_for_locale(Locale::EnUs);
        assert!(ui.status_line.contains("Up to date"));
        assert_eq!(ui.primary_label, "Check Updates");
        assert_eq!(ui.secondary_label.as_deref(), Some("Releases"));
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
        ];

        for (snapshot, is_busy) in &cases {
            let en = project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, Locale::EnUs);
            let zh_cn = project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, Locale::ZhCn);
            let zh_tw = project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, Locale::ZhTw);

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
                let ui = project_banner_snapshot(snapshot, *is_busy, "0.1.0", None, locale);
                assert!(!ui.status_line.is_empty());
                assert!(!ui.primary_label.is_empty());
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
