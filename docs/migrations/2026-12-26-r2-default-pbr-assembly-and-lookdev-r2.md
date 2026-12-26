---
id: 2026-12-26-r2-default-pbr-assembly-and-lookdev-r2
kind: new-system
crates:
  - unbound-3d-pipelines
  - unbound-3d-sandbox
summary: 在 DefaultPbrStrategy 与 PbrRenderer 中装配 R2 全链路（GTAO、HeightFog、MotionVectors、TransparentRefraction、FXAA/SMAA），并落地独立 LookDevR2 展厅与 Lavapipe 回归测试。
verification:
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test pbr_strategy_and_parity -- --nocapture
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-sandbox --test lookdev_r2_regression -- --nocapture
  - cargo clippy --workspace --all-targets -- -D warnings
  - python3 scripts/check_visual_coverage.py
---

# R2 DefaultPbrStrategy Assembly & Standalone LookDev R2 Gallery Migration Ledger

- **Date**: 2026-12-26
- **Issue**: `unbound-ui/unbound-3d#225`
- **Scope**: `crates/unbound-3d-pipelines`, `apps/sandbox`, `.github/visual-manifest.toml`

## Summary of Changes

1. **R2 Pass Assembly in `DefaultPbrStrategy` (`crates/unbound-3d-pipelines/src/strategy.rs`)**
   - Extended `DefaultPbrConfig` with `gtao: GtaoConfig`, `height_fog: HeightFogConfig`, `anti_aliasing: AntiAliasingConfig`, `transparent_refraction_enabled: bool`, and `motion_vectors_enabled: bool` (all defaulting to disabled / `Off` so existing R1 callers keep identical frame topologies).
   - Wired the full R2 pass chain strictly through `unbound-3d-render` public contracts (zero `ash::` private backdoors):
     `DepthNormalPrepassPart` -> `GtaoPart` & `MotionVectorsPart` -> `CsmShadowPart` -> `main_hdr_pbr` (binding `gtao_ao` when active) -> `SkyAtmospherePart` -> `HeightFogPart` -> `SceneSnapshotPart` -> `TransparentRefractionPart` (with `TransparentHeightFogHook`) -> `BloomTonemapPart` -> `AntiAliasingPart` (`Fxaa` / `Smaa`).
   - Preserved `OutputColorContract::SrgbEncodedUnorm8` and bypassed post-tonemap AA on non-lit `DebugShadingMode` variants.

2. **`PbrRenderer` R2 Configuration Mirroring (`crates/unbound-3d-pipelines/src/renderer.rs`)**
   - Added fail-fast R2 getters/setters (`gtao_config`, `height_fog_config`, `anti_aliasing_config`, `transparent_refraction_enabled`, `motion_vectors_enabled`) and `default_pbr_config` / `apply_default_pbr_config` synchronization helpers while preserving Bindless IBL baking (`#262`).

3. **Standalone `LookDevR2` Gallery & Sandbox Integration (`apps/sandbox`)**
   - Added `apps/sandbox/src/lookdev_r2.rs` (`LookDevR2Settings`, `LookDevR2Scene`, `build_lookdev_r2_scene`) with deterministic procedural geometry for GTAO concave corners, valley/ridge height fog, multi-layer transparent glass + refractive sphere, and high-contrast diagonal AA bars.
   - Added `GeometryPreset::LookDevR2` (`ALL: [Self; 6]`), live R2 toggles in `apps/sandbox/src/{lib.rs,settings.rs}`, 7-locale i18n keys (`apps/sandbox/locales/*.toml`), and `preset-lookdev-r2` registration in `.github/visual-manifest.toml`.
   - Added `apps/sandbox/tests/lookdev_r2_regression.rs` with Lavapipe headless regression coverage and PR `#260`-compatible graceful skip when no Vulkan ICD is installed and `UNBOUND_TEST_GPU` is unset.

## Architectural Redlines Verified

- Zero `unbound-engine` dependency in `unbound-3d`.
- Zero `ash::` private backdoor in `DefaultPbrStrategy`.
- 100% Vulkan 1.3 + Bindless + Mesa Lavapipe compatibility.
