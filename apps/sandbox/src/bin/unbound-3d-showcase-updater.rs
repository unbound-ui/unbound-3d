#![cfg_attr(windows, windows_subsystem = "windows")]

use std::process::ExitCode;

use unbound_updater_core::external_updater::{ExternalUpdaterOptions, run_cli};

fn main() -> ExitCode {
    run_cli(ExternalUpdaterOptions::new(
        "unbound-3d-showcase-updater",
        env!("CARGO_PKG_VERSION"),
    ))
}
