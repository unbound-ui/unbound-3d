//! R4 Mesa Lavapipe 5-Gate headless visual convergence and zero-VVL integration gate.
//!
//! Covers all five R4 exit gates in a single deterministic suite:
//! - Gate 1: IBL white-furnace energy conservation, prefilter mip variance monotonicity, and HDRI hot-swap
//! - Gate 2: Reflection & Light Probe joint scene (OBB parallax, Top-2 fallback, SH9 trilinear, PBR+Toon)
//! - Gate 3: Hi-Z 9-level conservative pyramid & SSR hit/fallback (`HiZ` vs `LinearBinary`)
//! - Gate 4: TAA 8-16 frame Halton(2,3) convergence, `CAMERA_CUT`, `ReactiveMask`, and AA pass exclusion
//! - Gate 5: VVL (with Synchronization Validation) zero-error assertion, R3 `PassInspectionTarget` live
//!   inspection (`OctahedralNormal` + `with_mip_level`), and zero `unbound-engine` dependency guard.

mod gate1_ibl;
mod gate2_probes;
mod gate3_hiz_ssr;
mod gate4_taa;
mod gate5_inspect_and_deps;
mod metrics;
mod spv_helpers;
mod vvl_device;

use std::time::Instant;

use crate::gate1_ibl::run_gate1_ibl;
use crate::gate2_probes::run_gate2_probes;
use crate::gate3_hiz_ssr::run_gate3_hiz_ssr;
use crate::gate4_taa::run_gate4_taa;
use crate::gate5_inspect_and_deps::{assert_zero_unbound_engine_dependency, run_gate5_vvl_inspect};
use crate::metrics::{R4GateReport, R4GatesReport, write_report_json};
use crate::vvl_device::ValidatedLavapipeDevice;

#[test]
fn zero_unbound_engine_dependency_gate() {
    assert!(assert_zero_unbound_engine_dependency());
}

#[test]
fn r4_lavapipe_five_gate_suite() {
    let Some(dev) = ValidatedLavapipeDevice::try_new() else {
        return;
    };

    let suite_start = Instant::now();
    let device_name = dev.device_name().to_owned();
    let validation_enabled = dev.validation_enabled();
    let sync_validation_enabled = dev.sync_validation_enabled();

    let zero_unbound_engine_dep = assert_zero_unbound_engine_dependency();
    let gate1 = run_gate1_ibl(&dev);
    let gate2 = run_gate2_probes(&dev);
    let gate3 = run_gate3_hiz_ssr();
    let gate4 = run_gate4_taa();
    let gate5 = run_gate5_vvl_inspect(&dev);

    let (vvl_error_count, vvl_warning_count) = dev.destroy_device_and_assert_clean();
    let total_elapsed_ms = suite_start.elapsed().as_millis() as u64;

    let report = R4GateReport {
        schema_version: 1,
        resolution: [320, 180],
        device_name,
        validation_enabled,
        sync_validation_enabled,
        vvl_error_count,
        vvl_warning_count,
        zero_unbound_engine_dep,
        gates: R4GatesReport {
            gate1_ibl: gate1,
            gate2_probes: gate2,
            gate3_hiz_ssr: gate3,
            gate4_taa: gate4,
            gate5_vvl_inspect: gate5,
        },
        total_elapsed_ms,
        passed: vvl_error_count == 0 && zero_unbound_engine_dep,
    };

    let report_path = write_report_json(&report);
    let wf_mean_avg: f32 = report
        .gates
        .gate1_ibl
        .white_furnace_means
        .values()
        .copied()
        .sum::<f32>()
        / report.gates.gate1_ibl.white_furnace_means.len().max(1) as f32;

    println!(
        "R4_GATE_SUMMARY device=\"{}\" vvl_errors={} vvl_warnings={} white_furnace_avg={:.4} ssr_hit_rate={:.3} taa_rmse_f1={:.4} taa_rmse_fn={:.4} taa_ratio={:.3} elapsed_ms={} report={}",
        report.device_name,
        report.vvl_error_count,
        report.vvl_warning_count,
        wf_mean_avg,
        report.gates.gate3_hiz_ssr.ssr_roi_hit_rate,
        report.gates.gate4_taa.taa_rmse_frame_1,
        report.gates.gate4_taa.taa_rmse_frame_n,
        report.gates.gate4_taa.taa_rmse_ratio,
        report.total_elapsed_ms,
        report_path.display()
    );
}
