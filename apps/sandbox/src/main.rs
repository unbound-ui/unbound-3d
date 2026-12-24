//! `unbound-3d-showcase` 官方 3D Showcase 窗口化可执行入口。
//!
//! 完整接入 `unbound-ui` 桌面窗口体系（无边框自定义标题栏、Mica 后景、预乘透明表面、
//! 崩溃钩子、`ctl` 自动化入口）、统一声明式设置中心持久化以及 `unbound-updater` 自更新闭环。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;

use unbound_3d_sandbox::ShowcaseApp;
use unbound_app::ctl::maybe_run_ctl_for;
use unbound_app::prelude::{SurfaceAlpha, WindowBackdropMaterial, WindowConfig, run_windowed};
use unbound_ui::crash::{CrashPreset, CrashRuntime};

/// 解析跨平台默认崩溃日志目录（Windows：`%LOCALAPPDATA%`/`%APPDATA%`，Linux：`$XDG_STATE_HOME`/`~/.local/state`）。
fn default_crash_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    let base = std::env::var_os("LOCALAPPDATA")
        .or_else(|| std::env::var_os("APPDATA"))
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    #[cfg(not(target_os = "windows"))]
    let base = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))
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

    let strings =
        unbound_3d_sandbox::i18n::SandboxStrings::for_locale(unbound_i18n::global_locale());
    let app = ShowcaseApp::new()
        .with_persistent_settings(true)
        .with_startup_auto_check(true);
    let updater = app.updater_handle();
    let config = WindowConfig {
        title: strings.app_title.to_owned(),
        width: 1280,
        height: 800,
        decorations: false,
        backdrop: Some(WindowBackdropMaterial::Mica),
        surface_alpha: SurfaceAlpha::PreMultiplied,
        ..WindowConfig::default()
    };
    if let Err(err) = run_windowed(app, config) {
        eprintln!("unbound-3d-showcase exited with error: {err}");
    }
    // 窗口正常退出临界区：若存在已暂存待应用更新且开启退出应用，则拉起伴生外部更新器。
    if let Err(err) = updater.on_exit() {
        eprintln!("unbound-3d-showcase updater exit handoff failed: {err}");
    }
}
