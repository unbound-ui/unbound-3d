//! `unbound-3d-showcase` 官方 3D Showcase 窗口化可执行入口。
//!
//! 完整接入 `unbound-ui` 桌面窗口体系（无边框自定义标题栏、Mica 后景、预乘透明表面、
//! 崩溃钩子、`ctl` 自动化入口）、统一声明式设置中心持久化以及 `unbound-updater` 自更新闭环。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use unbound_3d_sandbox::ShowcaseApp;
use unbound_app::ctl::maybe_run_ctl_for;
use unbound_app::prelude::{SurfaceAlpha, WindowBackdropMaterial, WindowConfig, run_windowed};
use unbound_app::{CrashReportConfig, install_panic_hook};

fn main() {
    if let Some(exit_code) = maybe_run_ctl_for("unbound-3d-showcase") {
        std::process::exit(exit_code);
    }

    install_panic_hook(CrashReportConfig::new(
        "unbound-3d-showcase",
        env!("CARGO_PKG_VERSION"),
    ));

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
