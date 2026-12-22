//! `unbound-3d-showcase` 官方 3D Showcase 窗口化可执行入口。
//!
//! 通过 `unbound_app::prelude::run_windowed` 启动原生窗口（支持 `--headless` 无头分流），
//! 呈现完整的 `unbound-3d-ui` 7 控件套件、`unbound-3d-host` 桥接、Vulkan 1.3 PBR 渲染
//! 以及基于 `unbound-updater` 的自更新闭环。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use unbound_3d_sandbox::ShowcaseApp;
use unbound_app::prelude::{WindowConfig, run_windowed};

fn main() {
    let strings =
        unbound_3d_sandbox::i18n::SandboxStrings::for_locale(unbound_i18n::global_locale());
    let app = ShowcaseApp::new().with_startup_auto_check(true);
    let updater = app.updater_handle();
    let config = WindowConfig {
        title: strings.app_title.to_owned(),
        width: 1280,
        height: 800,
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
