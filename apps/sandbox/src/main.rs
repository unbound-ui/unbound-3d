#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

use unbound_3d_sandbox::ShowcaseApp;
use unbound_3d_sandbox::settings::ShowcaseSettings;
use unbound_app::ctl::maybe_run_ctl_for;
use unbound_app::prelude::{
    HostProfile, SurfaceAlpha, WindowBackdropMaterial, WindowConfig, run_windowed_with_host,
};
use unbound_ui::crash::{CrashPreset, CrashRuntime};

fn env_non_empty_abs_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
}

fn default_crash_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    let base = env_non_empty_abs_path("LOCALAPPDATA")
        .or_else(|| env_non_empty_abs_path("APPDATA"))
        .unwrap_or_else(std::env::temp_dir);
    #[cfg(not(target_os = "windows"))]
    let base = env_non_empty_abs_path("XDG_STATE_HOME")
        .or_else(|| env_non_empty_abs_path("HOME").map(|h| h.join(".local/state")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("unbound-3d-showcase").join("crashes")
}

fn main() {
    if let Some(exit_code) = maybe_run_ctl_for("unbound-3d-showcase") {
        std::process::exit(exit_code);
    }

    let crash_dir = default_crash_dir();
    let _ = std::fs::create_dir_all(&crash_dir);
    let _crash_runtime = CrashRuntime::builder("unbound-3d-showcase", crash_dir)
        .app_version(env!("CARGO_PKG_VERSION"))
        .preset(CrashPreset::DesktopApp)
        .issue_url("https://github.com/unbound-ui/unbound-3d/issues/new")
        .install();

    let settings = ShowcaseSettings::new_persistent();
    let _ = settings.sync_global_locale();
    let initial_title = settings.initial_window_title().to_owned();
    let app = ShowcaseApp::new()
        .with_persistent_settings(true)
        .with_settings(settings)
        .with_startup_auto_check(true);
    let updater = app.updater_handle();
    let config = WindowConfig {
        title: initial_title,
        width: 1280,
        height: 800,
        decorations: false,
        backdrop: Some(WindowBackdropMaterial::Mica),
        surface_alpha: SurfaceAlpha::PreMultiplied,
        ..WindowConfig::default()
    };
    if let Err(err) = run_windowed_with_host(HostProfile::DesktopApp, app, config) {
        eprintln!("unbound-3d-showcase exited with error: {err}");
    }
    if let Err(err) = updater.on_exit() {
        eprintln!("unbound-3d-showcase updater exit handoff failed: {err}");
    }
}
