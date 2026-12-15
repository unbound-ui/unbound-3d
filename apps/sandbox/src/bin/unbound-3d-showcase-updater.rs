//! Unbound 3D Showcase 伴生外部事务更新器（Thin Binary）。
//!
//! 本可执行文件仅负责在主程序退出后执行原子替换、失败回滚与自动重拉主程序，
//! 全部事务状态机由底层纯标准库 `pengj-updater` 提供。

#![cfg_attr(windows, windows_subsystem = "windows")]

use std::process::ExitCode;

use unbound_updater_core::external_updater::{ExternalUpdaterOptions, run_cli};

fn main() -> ExitCode {
    run_cli(ExternalUpdaterOptions::new(
        "unbound-3d-showcase-updater",
        env!("CARGO_PKG_VERSION"),
    ))
}
