# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](docs/adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](.github/workflows/gate.yml)

**English** | [简体中文](docs/i18n/README.zh-CN.md) | [繁體中文](docs/i18n/README.zh-TW.md) | [日本語](docs/i18n/README.ja.md) | [한국어](docs/i18n/README.ko.md) | [Español](docs/i18n/README.es.md) | [Deutsch](docs/i18n/README.de.md) | [Français](docs/i18n/README.fr.md)

A standalone, cross-platform Rust + Vulkan 1.3 3D rendering engine and 3D UI widget workspace built for the `unbound-ui` ecosystem.

## Core Features

- **Metallic-Roughness PBR & Studio IBL**: Cook-Torrance GGX shading with sRGB `BaseColor`/`Emissive` and linear `Normal`/`ORM` (`R=AO, G=Roughness, B=Metallic`) sampling, independent U/V `WrapMode` (including `MirroredRepeat`), `Opaque` / `Mask` / back-to-front `Blend` submesh sorting, `double_sided` support, procedural studio IBL with pre-integrated BRDF LUT, and an `EnvironmentSource::ExternalCubemap` extension slot.
- **Shadows, Reverse-Z & HDR Compositing**: Directional key-light PCF shadows, Reverse-Z depth with `Auto` / `Manual` clip planes (`ClipPlaneMode`), linear HDR (`R16G16B16A16_SFLOAT`) rendering with ACES Filmic Tonemap, 4x MSAA, dynamic `render_scale`, and the `SrgbEncodedUnorm8` compositing contract for closed-loop RGBA8 host integration.
- **Three Quality Tiers**: `Preview` (no shadows, 1x MSAA, `0.75` render scale), `Studio` (default: `1024²` PCF shadows, 4x MSAA, `1.0` scale), and `Ultra` (`2048²` PCF shadows, 4x MSAA, `1.0` scale).
- **Zero-Copy Geometry & Animation Hot-Updates**: Strictly 64-byte `#[repr(C)]` `PbrVertex`, `SimpleMeshUpload` fast path with automatic tangent generation, and a multi-frame `vbo_ring` for per-frame `FrameVertexUpdate` animation without rebuilding index buffers.
- **Acyclic 4+1 Architecture & 0-FPS Idle Sleep**: Pure-CPU `unbound-3d-core` single source of truth, zero-direct-Vulkan `unbound-3d-ui` widget suite, decoupled `unbound-3d-host` (`CustomViewportPass` v2 + thread-safe CPU shadow state + deterministic `DeviceLost` recovery), strict `view()` read-only 0-FPS sleep contract, and Mesa Lavapipe headless pixel regression (`UNBOUND_TEST_GPU=cpu`).

## Workspace Structure (4+1)

Dependency direction is strictly acyclic: `unbound-ui` never depends on `unbound-3d`, and `unbound-3d-host` never depends on `unbound-3d-ui`.

| Crate / Path | Role | Key Types & Capabilities | Constraints |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](crates/unbound-3d-core) | Pure-CPU core data contract & geometry algorithms (single source of truth) | `PbrVertex`, `PbrMaterial`, `MeshData`, `SimpleMeshUpload`, `OrbitCamera`, `UpAxis`, `ClipPlaneMode`, `DebugShadingMode` (12 modes), `LightingConfig`, `RenderQualityTier`, `Aabb`, `FrameVertexUpdate` | Zero Vulkan dependencies; millisecond CPU unit tests |
| [`crates/unbound-3d-render`](crates/unbound-3d-render) | Vulkan 1.3 PBR & debug rendering kernel | Metallic-Roughness PBR, procedural studio IBL, PCF shadows, Reverse-Z depth, HDR + ACES tonemap, `vbo_ring`, 12 debug shading modes | Minimal deps (`ash`, `bytemuck`, `unbound-3d-core`); supports Mesa Lavapipe headless regression |
| [`crates/unbound-3d-host`](crates/unbound-3d-host) | Thin `unbound-ui` host bridge (`CustomViewportPass` v2) | Two-phase `pre_render` + `record_pass`, `Viewport3DHostController`, thread-safe CPU shadow state, deterministic `DeviceLost` recovery, `vram_bytes` diagnostics | Never depends on `unbound-3d-ui` |
| [`crates/unbound-3d-ui`](crates/unbound-3d-ui) | 3D UI 7-widget suite, state machine & generic event controller | 7 widgets (see below), `Viewport3DState`, `Viewport3DDisplaySettings`, `Viewport3DController`, `Viewport3DNavigationPreset` (`Standard` / `Blender` / `Maya`) | Zero direct Vulkan dependencies by default; optional `host-bridge` feature syncs to `unbound-3d-host` |
| [`apps/sandbox`](apps/sandbox) | Official interactive 3D Showcase & L3 visual regression harness | 3 procedural presets (`TorusKnot`, `UvSphere`, `BeveledCube`), multi-submesh alpha, procedural PBR/MatCap textures, 12 shading modes, `YUp`/`ZUp` toggle, 0-FPS idle sleep | Integrates all 4 crates with `host-bridge` & `OffscreenTestHarness` |

## 3D UI Widget Suite (7 Widgets)

`unbound-3d-ui` provides 7 composable widgets backed directly by `unbound-3d-core`, plus `Viewport3DState` and `Viewport3DController`. Widgets such as `OrientationGizmo3D`, `Viewport3DPointerTracker`, `OrbitCamera`, and `Viewport3DNavigationPreset` also compose independently outside `Viewport3D`.

| Widget | Category | Description |
| --- | --- | --- |
| `Viewport3D` | Main Viewport | Primary 3D viewport container with pointer/gesture tracking, `Standard`/`Blender`/`Maya` navigation presets, and HUD anchors |
| `OrientationGizmo3D` | Embedded HUD | Interactive 6-axis orientation gizmo with `YUp`/`ZUp` awareness and smooth view-preset transitions |
| `Viewport3DToolbar` | Embedded HUD | Quick-action bar cycling all 12 `DebugShadingMode`s, projection mode, camera inspector toggle, and viewport actions |
| `Viewport3DStatsOverlay` | Embedded HUD | Collapsible real-time frame and scene statistics overlay |
| `Viewport3DScaleBar` | Embedded HUD | Dynamic world-space scale bar supporting extreme scales down to `1e-6` |
| `Viewport3DCameraInspector` | Side Inspector | Camera pose, FOV, distance, projection, and logarithmic `Auto`/`Manual` near & far clip-plane controls |
| `LightDirectionPad3D` | Side Inspector | Hemisphere key-light direction pad, exposure, IBL rotation/intensity sliders, and wireframe/material debug overrides |

Enable the optional `host-bridge` feature on `unbound-3d-ui` to use `sync_state_to_host_controller` / `Viewport3DStateHostExt` for lossless one-call synchronization with `Viewport3DHostController`.

## Debug Shading Modes (12 Modes)

`DebugShadingMode::ALL` provides 11 diagnostic shading modes plus a single-slot `MatCap` compatibility mode:

| Mode | Purpose |
| --- | --- |
| `SolidLit` | Full Metallic-Roughness PBR + procedural studio IBL + directional key-light shadows (default) |
| `Wireframe` | Pure wireframe rendering |
| `Normals` | World-space normal visualization (`N * 0.5 + 0.5`) |
| `PointCloud` | Vertex point-cloud visualization |
| `Faceted` | Flat faceted shading via screen-space derivatives |
| `SolidWithWireframe` | Solid PBR lighting overlaid with wireframe |
| `UvChecker` | UV checkerboard stretch and seam diagnostics |
| `Tangent` | Tangent vector and bitangent handedness visualization |
| `VertexColor` | Raw vertex color output |
| `Depth` | Linearized depth buffer visualization |
| `Overdraw` | Additive-blended overdraw heatmap |
| `MatCap` | Single-slot spherical environment mapping (MatCap) compatibility mode |

## Quick Start & Testing

### Run the Official 3D Showcase

```bash
cargo run -p unbound-3d-sandbox
```

### Run Declarative Test Partitions

Test partitions are defined in [`.pengj-templates/test-partitions.toml`](.pengj-templates/test-partitions.toml) and executed via `just` and `cargo-nextest`:

```bash
# Pure-CPU partitions (no Vulkan runtime required)
just test-part core
just test-part ui
just test-part ui-host-bridge

# Vulkan 1.3 headless regression partitions (Mesa Lavapipe via UNBOUND_TEST_GPU=cpu)
just test-part render
just test-part host
```

## Architecture Docs & Glossary

- **ADR-0001**: [Workspace architecture, `SrgbEncodedUnorm8` offscreen color contract, and v1.0 rendering boundaries](docs/adr/0001-architecture-and-render-contract.md)
- **ADR-0002**: [Four-layer workspace topology, zero-direct-Vulkan 3D UI constraints, and official 3D Showcase](docs/adr/0002-four-layer-architecture-and-3d-showcase.md)
- **Domain Glossary**: [`GLOSSARY.md`](GLOSSARY.md)

## Toolchain & Requirements

- **Rust**: `nightly` toolchain (`edition = "2024"`, see [`rust-toolchain.toml`](rust-toolchain.toml)) with `rustfmt` and `clippy`
- **Test & Task Runners**: `cargo-nextest`, `just` (`>= 1.56.0`)
- **Graphics / Headless CI**: Vulkan 1.3 capable GPU driver, or Mesa Lavapipe (`mesa-vulkan-drivers`, `libvulkan1`, `vulkan-tools`, `glslc`, `spirv-tools`) with `UNBOUND_TEST_GPU=cpu`
- **CI & Commit Gates**: Managed by [`.github/workflows/gate.yml`](.github/workflows/gate.yml) and [`.github/workflows/ci.yml`](.github/workflows/ci.yml)

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for cloning, read-only environment diagnostics (`doctor`), and automated environment bootstrap (`setup`).

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
