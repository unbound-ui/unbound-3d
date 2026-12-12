//! `unbound-3d-sandbox` 官方 3D Showcase 窗口化可执行入口。
//!
//! 通过 `unbound_app::prelude::run_windowed` 启动原生窗口（支持 `--headless` 无头分流），
//! 呈现完整的 `unbound-3d-ui` 7 控件套件、`unbound-3d-host` 桥接与 Vulkan 1.3 PBR 渲染闭环。

use unbound_3d_sandbox::ShowcaseApp;
use unbound_app::prelude::{WindowConfig, run_windowed};

fn main() {
    let config = WindowConfig {
        title: "Unbound 3D Official Showcase".to_owned(),
        width: 1280,
        height: 800,
        ..WindowConfig::default()
    };
    if let Err(err) = run_windowed(ShowcaseApp::new(), config) {
        eprintln!("unbound-3d-sandbox exited with error: {err}");
    }
}
