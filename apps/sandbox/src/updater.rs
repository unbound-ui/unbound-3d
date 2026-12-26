use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::i18n::SandboxStrings;
use unbound_i18n::{Locale, global_locale};
use unbound_settings::{SettingsEvent, SettingsStore, SettingsViewState};
use unbound_updater_ui::{
    AppUpdaterConfig, AppUpdaterRuntime, BridgeEventOutcome, ExternalUpdaterLaunchPlan,
    UpdateBannerSnapshot, UpdateSettingsBridge, UpdateStatusBadgeSnapshot, UpdaterBackend,
    UpdaterResult,
};
use unbound_widgets::{UpdateBannerState, UpdateStatusBadgeState};

pub const SHOWCASE_3D_RELEASE_REPO: &str = "unbound-ui/unbound-3d";
pub const SHOWCASE_3D_APP_NAME: &str = "Unbound 3D Showcase";
#[cfg(windows)]
pub const SHOWCASE_3D_EXTERNAL_UPDATER_BIN: &str = "unbound-3d-showcase-updater.exe";
#[cfg(not(windows))]
pub const SHOWCASE_3D_EXTERNAL_UPDATER_BIN: &str = "unbound-3d-showcase-updater";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateActionOutcome {
    None,
    Dispatched,
    RequestAppExit(ExternalUpdaterLaunchPlan),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateUiPhase {
    Idle,
    Checking,
    Available,
    AvailableManagedReadonly,
    Downloading,
    Paused,
    ReadyToRestart,
    RestartDeferred,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateActionKind {
    None,
    CheckUpdates,
    CancelCheck,
    Download,
    OpenReleases,
    Recheck,
    Pause,
    Resume,
    CancelDownload,
    RestartNow,
    RemindLater,
    RetryCheck,
    Dismiss,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateUiProjection {
    pub phase: UpdateUiPhase,
    pub status_line: String,
    pub primary_label: String,
    pub primary_action: UpdateActionKind,
    pub secondary_label: Option<String>,
    pub secondary_action: Option<UpdateActionKind>,
    pub cancel_label: Option<String>,
    pub cancel_action: Option<UpdateActionKind>,
    pub progress_percent: Option<u8>,
    pub is_managed_readonly: bool,
}

const MAX_EXTERNAL_URL_LEN: usize = 2048;

#[derive(Clone)]
pub struct ShowcaseUpdater {
    runtime: Option<Arc<AppUpdaterRuntime>>,
    bridge: Option<UpdateSettingsBridge>,
    startup_auto_check_enabled: bool,
    exit_handoff_dispatched: Arc<AtomicBool>,
    activity_pending: Arc<AtomicBool>,
    last_error_note: Option<String>,
    deferred_restart_version: Option<String>,
    banner_dismissed: bool,
}

impl ShowcaseUpdater {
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

    #[must_use]
    pub fn new_default() -> Self {
        let config = Self::default_config();
        let init_result = AppUpdaterRuntime::new(config).or_else(|_| {
            let fallback = AppUpdaterConfig::new(
                SHOWCASE_3D_RELEASE_REPO,
                SHOWCASE_3D_APP_NAME,
                env!("CARGO_PKG_VERSION"),
                SHOWCASE_3D_EXTERNAL_UPDATER_BIN,
            )
            .with_ed25519_public_key_hex(option_env!("UNBOUND_RELEASE_ED25519_PUBLIC_KEY_HEX"));
            AppUpdaterRuntime::new(fallback)
        });
        match init_result {
            Ok(runtime) => {
                let runtime = Arc::new(runtime);
                let bridge = UpdateSettingsBridge::new(Arc::clone(&runtime));
                Self {
                    runtime: Some(runtime),
                    bridge: Some(bridge),
                    startup_auto_check_enabled: false,
                    exit_handoff_dispatched: Arc::new(AtomicBool::new(false)),
                    activity_pending: Arc::new(AtomicBool::new(false)),
                    last_error_note: None,
                    deferred_restart_version: None,
                    banner_dismissed: false,
                }
            }
            Err(err) => {
                eprintln!("unbound-3d-sandbox: updater runtime disabled after init error: {err}");
                Self {
                    runtime: None,
                    bridge: None,
                    startup_auto_check_enabled: false,
                    exit_handoff_dispatched: Arc::new(AtomicBool::new(false)),
                    activity_pending: Arc::new(AtomicBool::new(false)),
                    last_error_note: Some(format!("Updater unavailable: {err}")),
                    deferred_restart_version: None,
                    banner_dismissed: true,
                }
            }
        }
    }

    pub fn with_backend(
        config: AppUpdaterConfig,
        backend: Arc<dyn UpdaterBackend>,
    ) -> UpdaterResult<Self> {
        let runtime = Arc::new(AppUpdaterRuntime::with_backend(config, backend)?);
        let bridge = UpdateSettingsBridge::new(Arc::clone(&runtime));
        Ok(Self {
            runtime: Some(runtime),
            bridge: Some(bridge),
            startup_auto_check_enabled: false,
            exit_handoff_dispatched: Arc::new(AtomicBool::new(false)),
            activity_pending: Arc::new(AtomicBool::new(false)),
            last_error_note: None,
            deferred_restart_version: None,
            banner_dismissed: false,
        })
    }

    #[must_use]
    pub fn with_startup_auto_check(mut self, enabled: bool) -> Self {
        self.startup_auto_check_enabled = enabled;
        self
    }

    #[must_use]
    pub fn runtime(&self) -> Option<&Arc<AppUpdaterRuntime>> {
        self.runtime.as_ref()
    }

    #[must_use]
    pub fn bridge(&self) -> Option<&UpdateSettingsBridge> {
        self.bridge.as_ref()
    }

    pub fn mark_activity_pending(&self) {
        self.activity_pending.store(true, Ordering::Release);
    }

    pub fn sync_to_settings(&self, view_state: &mut SettingsViewState) {
        if let Some(bridge) = &self.bridge {
            bridge.sync(view_state);
        }
    }

    pub fn handle_settings_event(
        &self,
        event: &SettingsEvent,
        store: &mut SettingsStore,
        view_state: &mut SettingsViewState,
    ) -> BridgeEventOutcome {
        let Some(bridge) = &self.bridge else {
            return BridgeEventOutcome::Ignored;
        };
        let outcome = bridge.handle_event(event, store, view_state);
        if !matches!(outcome, BridgeEventOutcome::Ignored) {
            self.mark_activity_pending();
        }
        outcome
    }

    pub fn on_startup(&self) -> bool {
        if !self.startup_auto_check_enabled {
            return false;
        }
        let Some(runtime) = &self.runtime else {
            return false;
        };
        let triggered = runtime.maybe_trigger_startup_auto_check();
        if triggered {
            self.mark_activity_pending();
        }
        triggered
    }

    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.runtime
            .as_ref()
            .is_some_and(|runtime| runtime.coordinator().is_busy())
    }

    #[must_use]
    pub fn banner_snapshot(&self) -> UpdateBannerSnapshot {
        self.runtime
            .as_ref()
            .map_or(UpdateBannerSnapshot::Hidden, |runtime| {
                runtime.banner_snapshot()
            })
    }

    #[must_use]
    pub fn badge_snapshot(&self) -> UpdateStatusBadgeSnapshot {
        self.runtime
            .as_ref()
            .map_or(UpdateStatusBadgeSnapshot::None, |runtime| {
                runtime.badge_snapshot()
            })
    }

    pub fn sync_ui_projection_if_changed(
        &self,
        current: &mut UpdateUiProjection,
        last_locale: &mut Locale,
        locale: Locale,
    ) -> bool {
        let busy = self.is_busy();
        if !busy && *last_locale == locale && !self.activity_pending.load(Ordering::Acquire) {
            return false;
        }
        let next = self.ui_projection_for_locale(locale);
        *last_locale = locale;
        if !busy {
            self.activity_pending.store(false, Ordering::Release);
        }
        if next != *current {
            *current = next;
            true
        } else {
            false
        }
    }

    #[must_use]
    pub fn title_bar_badge_state(&self) -> UpdateStatusBadgeState {
        map_badge_snapshot(&self.badge_snapshot())
    }

    #[must_use]
    pub fn global_banner_state(&self) -> Option<UpdateBannerState> {
        if self.banner_dismissed {
            return None;
        }
        map_banner_snapshot_to_widget(&self.banner_snapshot())
    }

    pub fn dismiss_banner(&mut self) {
        self.banner_dismissed = true;
    }

    #[must_use]
    pub fn deferred_restart_version(&self) -> Option<&str> {
        self.deferred_restart_version.as_deref()
    }

    #[must_use]
    pub fn ui_projection(&self) -> UpdateUiProjection {
        self.ui_projection_for_locale(global_locale())
    }

    #[must_use]
    pub fn ui_projection_for_locale(&self, locale: Locale) -> UpdateUiProjection {
        let snapshot = self.banner_snapshot();
        project_banner_snapshot(
            &snapshot,
            self.is_busy(),
            env!("CARGO_PKG_VERSION"),
            self.last_error_note.as_deref(),
            self.deferred_restart_version.as_deref(),
            locale,
        )
    }

    pub fn handle_action(&mut self, action: UpdateActionKind) -> UpdateActionOutcome {
        match action {
            UpdateActionKind::None => UpdateActionOutcome::None,
            UpdateActionKind::CheckUpdates
            | UpdateActionKind::Recheck
            | UpdateActionKind::RetryCheck => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                self.banner_dismissed = false;
                if let Some(runtime) = &self.runtime {
                    let _ = runtime.check_for_updates();
                }
                self.mark_activity_pending();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::CancelCheck | UpdateActionKind::CancelDownload => {
                self.last_error_note = None;
                if let Some(runtime) = &self.runtime {
                    let _ = runtime.cancel_active();
                }
                self.mark_activity_pending();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::Download => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                self.banner_dismissed = false;
                if let Some(runtime) = &self.runtime {
                    let _ = runtime.download_update();
                }
                self.mark_activity_pending();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::OpenReleases => {
                open_external_url(&releases_page_url());
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::Pause => {
                if let Some(runtime) = &self.runtime {
                    let _ = runtime.pause_download();
                }
                self.mark_activity_pending();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::Resume => {
                self.last_error_note = None;
                self.banner_dismissed = false;
                if let Some(runtime) = &self.runtime {
                    let _ = runtime.resume_download();
                }
                self.mark_activity_pending();
                UpdateActionOutcome::Dispatched
            }
            UpdateActionKind::RestartNow => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                self.mark_activity_pending();
                let Some(runtime) = &self.runtime else {
                    return UpdateActionOutcome::None;
                };
                match runtime.commit_and_restart() {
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
                    self.banner_snapshot()
                {
                    self.deferred_restart_version = Some(format_version_tag(&target_version));
                    self.banner_dismissed = true;
                    self.mark_activity_pending();
                    UpdateActionOutcome::Dispatched
                } else {
                    UpdateActionOutcome::None
                }
            }
            UpdateActionKind::Dismiss => {
                self.last_error_note = None;
                self.deferred_restart_version = None;
                self.banner_dismissed = true;
                self.mark_activity_pending();
                UpdateActionOutcome::Dispatched
            }
        }
    }

    pub fn handle_primary_click(&mut self) -> UpdateActionOutcome {
        let action = self.ui_projection().primary_action;
        self.handle_action(action)
    }

    pub fn handle_secondary_click(&mut self) -> UpdateActionOutcome {
        let action = self
            .ui_projection()
            .secondary_action
            .unwrap_or(UpdateActionKind::None);
        self.handle_action(action)
    }

    pub fn handle_cancel_click(&mut self) -> UpdateActionOutcome {
        let action = self
            .ui_projection()
            .cancel_action
            .unwrap_or(UpdateActionKind::None);
        self.handle_action(action)
    }

    pub fn on_exit(&self) -> UpdaterResult<Option<ExternalUpdaterLaunchPlan>> {
        if self.exit_handoff_dispatched.swap(true, Ordering::AcqRel) {
            return Ok(None);
        }
        let Some(runtime) = self.runtime.as_ref() else {
            return Ok(None);
        };
        runtime.on_exit()
    }
}

#[must_use]
pub fn map_badge_snapshot(snapshot: &UpdateStatusBadgeSnapshot) -> UpdateStatusBadgeState {
    match snapshot {
        UpdateStatusBadgeSnapshot::None => UpdateStatusBadgeState::Hidden,
        UpdateStatusBadgeSnapshot::AvailableDot { .. } => UpdateStatusBadgeState::AvailableDot,
        UpdateStatusBadgeSnapshot::Progress {
            progress_percent, ..
        } => UpdateStatusBadgeState::Downloading {
            progress: progress_percent.map(|p| f32::from(p.min(100)) / 100.0),
            phase: 0.0,
        },
        UpdateStatusBadgeSnapshot::ReadyToRestart { .. } => UpdateStatusBadgeState::ReadyToRestart,
        UpdateStatusBadgeSnapshot::Error => UpdateStatusBadgeState::Failed,
    }
}

#[must_use]
pub fn map_banner_snapshot_to_widget(snapshot: &UpdateBannerSnapshot) -> Option<UpdateBannerState> {
    match snapshot {
        UpdateBannerSnapshot::Hidden => None,
        UpdateBannerSnapshot::Available {
            target_version,
            download_bytes,
            ..
        } => Some(UpdateBannerState::Available {
            version: format_version_tag(target_version),
            summary: (*download_bytes > 0).then(|| format_compact_bytes(*download_bytes)),
        }),
        UpdateBannerSnapshot::Downloading {
            target_version,
            progress_percent,
            stage_detail,
            ..
        } => Some(UpdateBannerState::Downloading {
            version: format_version_tag(target_version),
            progress: progress_percent.map(|p| f32::from(p.min(100)) / 100.0),
            detail: (!stage_detail.is_empty()).then(|| stage_detail.clone()),
        }),
        UpdateBannerSnapshot::ReadyToRestart { target_version, .. } => {
            Some(UpdateBannerState::ReadyToRestart {
                version: format_version_tag(target_version),
            })
        }
        UpdateBannerSnapshot::Failed { summary, .. } => Some(UpdateBannerState::Failed {
            reason: summary.clone(),
        }),
    }
}

#[must_use]
pub fn releases_page_url() -> String {
    format!("https://github.com/{SHOWCASE_3D_RELEASE_REPO}/releases")
}

#[must_use]
pub fn validate_external_url(url: &str) -> Option<&str> {
    let trimmed = url.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_EXTERNAL_URL_LEN {
        return None;
    }
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    if host.is_empty() || host.starts_with('.') || host.ends_with('.') {
        return None;
    }
    if trimmed.chars().any(|ch| {
        ch.is_control()
            || ch.is_whitespace()
            || matches!(
                ch,
                '"' | '\'' | '`' | '<' | '>' | '|' | '&' | '^' | ';' | '\\' | '\0'
            )
    }) {
        return None;
    }
    Some(trimmed)
}

pub fn open_external_url(url: &str) {
    let Some(safe_url) = validate_external_url(url) else {
        return;
    };
    #[cfg(target_os = "windows")]
    {
        let _ = Command::new("cmd")
            .args(["/C", "start", "", safe_url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(safe_url).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(safe_url).spawn();
    }
}

fn format_version_tag(raw: &str) -> String {
    let cleaned: String = raw.trim().chars().filter(|ch| !ch.is_control()).collect();
    if cleaned.is_empty() {
        return String::from("v0.0.0");
    }
    if cleaned.starts_with('v') || cleaned.starts_with('V') {
        cleaned
    } else {
        format!("v{cleaned}")
    }
}

fn format_compact_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let value = bytes as f64;
    if value >= GIB {
        format!("{:.2} GiB", value / GIB)
    } else if value >= MIB {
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
                secondary_label: None,
                secondary_action: None,
                cancel_label: Some(String::from(strings.updater_btn_cancel)),
                cancel_action: Some(UpdateActionKind::CancelDownload),
                progress_percent: progress_percent.map(|p| p.min(100)),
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
        ShowcaseUpdater, UpdateActionKind, UpdateUiPhase, map_badge_snapshot,
        map_banner_snapshot_to_widget, project_banner_snapshot, releases_page_url,
    };
    use unbound_i18n::Locale;
    use unbound_updater_ui::{UpdateBannerSnapshot, UpdateStatusBadgeSnapshot};
    use unbound_widgets::{UpdateBannerState, UpdateStatusBadgeState};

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
        assert_eq!(
            updater.title_bar_badge_state(),
            UpdateStatusBadgeState::Hidden
        );
        assert!(updater.global_banner_state().is_none());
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
    fn badge_and_banner_widget_state_mappings_cover_all_variants() {
        assert_eq!(
            map_badge_snapshot(&UpdateStatusBadgeSnapshot::None),
            UpdateStatusBadgeState::Hidden
        );
        assert_eq!(
            map_badge_snapshot(&UpdateStatusBadgeSnapshot::AvailableDot {
                target_version: String::from("0.2.0"),
            }),
            UpdateStatusBadgeState::AvailableDot
        );
        assert_eq!(
            map_badge_snapshot(&UpdateStatusBadgeSnapshot::Progress {
                progress_percent: Some(50),
                paused: false,
            }),
            UpdateStatusBadgeState::Downloading {
                progress: Some(0.5),
                phase: 0.0,
            }
        );
        assert_eq!(
            map_badge_snapshot(&UpdateStatusBadgeSnapshot::ReadyToRestart {
                requires_elevation: false,
            }),
            UpdateStatusBadgeState::ReadyToRestart
        );
        assert_eq!(
            map_badge_snapshot(&UpdateStatusBadgeSnapshot::Error),
            UpdateStatusBadgeState::Failed
        );

        assert!(map_banner_snapshot_to_widget(&UpdateBannerSnapshot::Hidden).is_none());
        assert!(matches!(
            map_banner_snapshot_to_widget(&UpdateBannerSnapshot::ReadyToRestart {
                target_version: String::from("0.2.0"),
                requires_elevation: false,
            }),
            Some(UpdateBannerState::ReadyToRestart { version }) if version == "v0.2.0"
        ));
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
        assert_eq!(downloading.secondary_action, None);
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

    #[test]
    fn validate_external_url_blocks_injection_and_invalid_schemes() {
        assert_eq!(
            super::validate_external_url("https://github.com/unbound-ui/unbound-3d/releases"),
            Some("https://github.com/unbound-ui/unbound-3d/releases")
        );
        assert_eq!(
            super::validate_external_url("  http://example.com/path?a=1  "),
            Some("http://example.com/path?a=1")
        );
        assert!(super::validate_external_url("").is_none());
        assert!(super::validate_external_url("file:///etc/passwd").is_none());
        assert!(super::validate_external_url("javascript:alert(1)").is_none());
        assert!(super::validate_external_url("https://").is_none());
        assert!(super::validate_external_url("https://example.com/a&calc.exe").is_none());
        assert!(super::validate_external_url("https://example.com/a|whoami").is_none());
        assert!(super::validate_external_url("https://example.com/a b").is_none());
        assert!(super::validate_external_url("https://example.com/\nfoo").is_none());
        let oversized = format!("https://example.com/{}", "a".repeat(2049));
        assert!(super::validate_external_url(&oversized).is_none());
    }

    #[test]
    fn progress_percent_clamps_and_idle_projection_short_circuits() {
        let badge = map_badge_snapshot(&UpdateStatusBadgeSnapshot::Progress {
            progress_percent: Some(250),
            paused: false,
        });
        assert_eq!(
            badge,
            UpdateStatusBadgeState::Downloading {
                progress: Some(1.0),
                phase: 0.0,
            }
        );

        let downloading = UpdateBannerSnapshot::Downloading {
            target_version: String::from(" 0.2.0\n"),
            progress_percent: Some(250),
            paused: false,
            stage_detail: String::from("downloading"),
        };
        let widget = map_banner_snapshot_to_widget(&downloading);
        assert_eq!(
            widget,
            Some(UpdateBannerState::Downloading {
                version: String::from("v0.2.0"),
                progress: Some(1.0),
                detail: Some(String::from("downloading")),
            })
        );
        let projected =
            project_banner_snapshot(&downloading, false, "0.1.0", None, None, Locale::EnUs);
        assert_eq!(projected.progress_percent, Some(100));

        let updater = ShowcaseUpdater::new_default();
        let mut cached = updater.ui_projection_for_locale(Locale::EnUs);
        let mut last_locale = Locale::EnUs;
        assert!(!updater.sync_ui_projection_if_changed(
            &mut cached,
            &mut last_locale,
            Locale::EnUs
        ));
        assert!(updater.sync_ui_projection_if_changed(&mut cached, &mut last_locale, Locale::ZhCn));
        assert_eq!(last_locale, Locale::ZhCn);
    }
}
