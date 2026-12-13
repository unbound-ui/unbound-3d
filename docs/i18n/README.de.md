# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](../../LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](../../rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](../adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](../../.github/workflows/gate.yml)

[English](../../README.md) | [简体中文](./README.zh-CN.md) | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md) | [Español](./README.es.md) | **Deutsch** | [Français](./README.fr.md)

Eine eigenständige, plattformübergreifende Rust- + Vulkan-1.3-3D-Rendering-Engine und ein 3D-UI-Widget-Workspace für das `unbound-ui`-Ökosystem.

## Kernfunktionen

- **Metallic-Roughness PBR & prozedurales Studio-IBL**: Cook-Torrance-GGX-Shading mit strikter Trennung von sRGB-(`BaseColor`/`Emissive`) und linearem(`Normal`/`ORM`: `R=AO, G=Roughness, B=Metallic`) Sampling, unabhängigem U/V-`WrapMode` (inkl. `MirroredRepeat`), `Opaque`- / `Mask`- / Back-to-Front-`Blend`-Submesh-Sortierung, `double_sided`-Unterstützung, prozeduralem Studio-IBL mit vorintegrierter BRDF-LUT sowie dem Erweiterungspunkt `EnvironmentSource::ExternalCubemap`.
- **Schatten, Reverse-Z & HDR-Compositing**: Direktionale Hauptlicht-PCF-Schatten, Reverse-Z-Tiefenpuffer mit `Auto`- / `Manual`-Clip-Ebenen (`ClipPlaneMode`), lineares HDR-Rendering (`R16G16B16A16_SFLOAT`) mit ACES Filmic Tonemap, 4x MSAA, dynamischem `render_scale` sowie dem `SrgbEncodedUnorm8`-Compositing-Vertrag für geschlossene RGBA8-Host-Integration.
- **Drei Qualitätsstufen**: `Preview` (keine Schatten, 1x MSAA, `0.75` Skalierung), `Studio` (Standard: `1024²` PCF-Schatten, 4x MSAA, `1.0` Skalierung) und `Ultra` (`2048²` PCF-Schatten, 4x MSAA, `1.0` Skalierung).
- **Zero-Copy-Geometrie & Frame-Vertex-Hot-Updates**: Strikt 64-Byte-ausgerichtetes `#[repr(C)]` `PbrVertex`, schneller `SimpleMeshUpload`-Pfad mit automatischer Tangentengenerierung und ein mehrframefähiger `vbo_ring` für `FrameVertexUpdate`-Animationen ohne Neuaufbau des Index-Puffers.
- **Azyklische 4+1-Architektur & 0-FPS-Ruhezustand**: Reine CPU-Single-Source-of-Truth (`unbound-3d-core`), 3D-UI-Widget-Suite ohne direkte Vulkan-Abhängigkeit (`unbound-3d-ui`), entkoppelte Host-Brücke (`unbound-3d-host` mit `CustomViewportPass` v2, threadsicherem CPU-Schattenzustand und deterministischer `DeviceLost`-Wiederherstellung), strikter Read-only-`view()`-0-FPS-Ruhevertrag sowie Headless-Pixel-Regression via Mesa Lavapipe (`UNBOUND_TEST_GPU=cpu`).

## Workspace-Struktur (4+1)

Die Abhängigkeitsrichtung ist strikt azyklisch: `unbound-ui` hängt niemals von `unbound-3d` ab, und `unbound-3d-host` hängt niemals von `unbound-3d-ui` ab.

| Crate / Pfad | Rolle | Zentrale Typen & Fähigkeiten | Architekturvorgaben |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](../../crates/unbound-3d-core) | Reiner CPU-Datenvertrag & Geometriealgorithmen (Single Source of Truth) | `PbrVertex`, `PbrMaterial`, `MeshData`, `SimpleMeshUpload`, `OrbitCamera`, `UpAxis`, `ClipPlaneMode`, `DebugShadingMode` (12 Modi), `LightingConfig`, `RenderQualityTier`, `Aabb`, `FrameVertexUpdate` | Keine Vulkan-Abhängigkeiten; CPU-Unit-Tests in Millisekunden |
| [`crates/unbound-3d-render`](../../crates/unbound-3d-render) | Vulkan-1.3-PBR- & Debug-Shading-Rendering-Kernel | Metallic-Roughness PBR, prozedurales Studio-IBL, PCF-Schatten, Reverse-Z-Tiefe, HDR + ACES Tonemap, `vbo_ring`, 12 Debug-Shading-Modi | Minimale Abhängigkeiten (`ash`, `bytemuck`, `unbound-3d-core`); unterstützt Mesa-Lavapipe-Headless-Regression |
| [`crates/unbound-3d-host`](../../crates/unbound-3d-host) | Schlanke `unbound-ui`-Host-Brücke (`CustomViewportPass` v2) | Zweistufiges `pre_render` + `record_pass`, `Viewport3DHostController`, threadsicherer CPU-Schattenzustand, deterministische `DeviceLost`-Wiederherstellung, `vram_bytes`-Diagnose | Keine Rückwärtsabhängigkeit zu `unbound-3d-ui` |
| [`crates/unbound-3d-ui`](../../crates/unbound-3d-ui) | 3D-UI-7-Widget-Suite, Zustandsautomat & generischer Event-Controller | 7 Widgets (siehe unten), `Viewport3DState`, `Viewport3DDisplaySettings`, `Viewport3DController`, `Viewport3DNavigationPreset` (`Standard` / `Blender` / `Maya`) | Standardmäßig ohne direkte Vulkan-Abhängigkeit; optionales `host-bridge`-Feature synchronisiert mit `unbound-3d-host` |
| [`apps/sandbox`](../../apps/sandbox) | Offizielles interaktives 3D-Showcase & L3-Visuelle-Regression | 3 prozedurale Presets (`TorusKnot`, `UvSphere`, `BeveledCube`), Multi-Submesh-Alpha, prozedurale PBR/MatCap-Texturen, 12 Shading-Modi, `YUp`/`ZUp`-Umschaltung, 0-FPS-Ruhezustand | Integriert alle 4 Crates mit `host-bridge` & `OffscreenTestHarness` |

## 3D-UI-Widget-Suite (7 Widgets)

`unbound-3d-ui` bietet 7 kombinierbare Widgets direkt auf Basis von `unbound-3d-core` sowie `Viewport3DState` und `Viewport3DController`. Komponenten wie `OrientationGizmo3D`, `Viewport3DPointerTracker`, `OrbitCamera` und `Viewport3DNavigationPreset` lassen sich auch unabhängig außerhalb von `Viewport3D` zusammensetzen.

| Widget | Kategorie | Beschreibung |
| --- | --- | --- |
| `Viewport3D` | Haupt-Viewport | Primärer 3D-Viewport-Container mit Zeiger-/Gestenverfolgung, `Standard`/`Blender`/`Maya`-Navigationspresets und HUD-Ankern |
| `OrientationGizmo3D` | Eingebettetes HUD | Interaktiver 6-Achsen-Orientierungs-Gizmo mit `YUp`/`ZUp`-Unterstützung und weichen Ansichtsübergängen |
| `Viewport3DToolbar` | Eingebettetes HUD | Schnellzugriffsleiste zum Durchschalten aller 12 `DebugShadingMode`-Modi, Projektionswechsel und Kamera-Inspektor-Umschaltung |
| `Viewport3DStatsOverlay` | Eingebettetes HUD | Einklappbares Echtzeit-Overlay für Frame- und Szenenstatistiken |
| `Viewport3DScaleBar` | Eingebettetes HUD | Dynamische Weltmaßstabsleiste bis hinunter zu Mikroskalen von `1e-6` |
| `Viewport3DCameraInspector` | Seiten-Inspektor | Steuerung für Kamerapose, FOV, Distanz, Projektion sowie logarithmische `Auto`/`Manual`-Near- und Far-Clip-Ebenen |
| `LightDirectionPad3D` | Seiten-Inspektor | Hemisphärisches Hauptlicht-Richtungspad, Belichtung, IBL-Rotation/-Intensität sowie Wireframe- und Material-Debug-Overrides |

Mit dem optionalen Feature `host-bridge` in `unbound-3d-ui` synchronisieren `sync_state_to_host_controller` / `Viewport3DStateHostExt` den Zustand verlustfrei mit `Viewport3DHostController`.

## Debug-Shading-Modi (12 Modi)

`DebugShadingMode::ALL` umfasst 11 Diagnose-Shading-Modi sowie einen Single-Slot-`MatCap`-Kompatibilitätsmodus:

| Modus | Zweck |
| --- | --- |
| `SolidLit` | Vollständiges Metallic-Roughness PBR + prozedurales Studio-IBL + Hauptlichtschatten (Standard) |
| `Wireframe` | Reines Drahtgitter-Rendering |
| `Normals` | Visualisierung der Welt-Normalen (`N * 0.5 + 0.5`) |
| `PointCloud` | Vertex-Punktwolken-Visualisierung |
| `Faceted` | Flaches Facetten-Shading über Screen-Space-Ableitungen |
| `SolidWithWireframe` | Solide PBR-Beleuchtung mit überlagertem Drahtgitter |
| `UvChecker` | UV-Schachbrett-Diagnose für Verzerrungen und Nähte |
| `Tangent` | Visualisierung von Tangentenvektoren und Bitangenten-Händigkeit |
| `VertexColor` | Direkte Ausgabe der Vertex-Farben |
| `Depth` | Linearisierte Tiefenpuffer-Visualisierung |
| `Overdraw` | Additiv gemischte Overdraw-Heatmap |
| `MatCap` | Single-Slot-Spherical-Environment-Mapping (`MatCap`) |

## Schnellstart & Testpartitionen

### Offizielles 3D-Showcase starten

```bash
cargo run -p unbound-3d-sandbox
```

### Deklarative Testpartitionen ausführen

Testpartitionen sind in [`.pengj-templates/test-partitions.toml`](../../.pengj-templates/test-partitions.toml) definiert und werden über `just` und `cargo-nextest` ausgeführt:

```bash
# Reine CPU-Partitionen (keine Vulkan-Laufzeit erforderlich)
just test-part core
just test-part ui
just test-part ui-host-bridge

# Vulkan-1.3-Headless-Regressionspartitionen (Mesa Lavapipe via UNBOUND_TEST_GPU=cpu)
just test-part render
just test-part host
```

## Architekturdokumentation & Glossar

- **ADR-0001**: [Workspace-Architektur, `SrgbEncodedUnorm8`-Offscreen-Farbvertrag und v1.0-Rendering-Grenzen](../adr/0001-architecture-and-render-contract.md)
- **ADR-0002**: [Vierschichtige Workspace-Topologie, 3D-UI-Vorgaben ohne direktes Vulkan und offizielles 3D-Showcase](../adr/0002-four-layer-architecture-and-3d-showcase.md)
- **Domänen-Glossar**: [`GLOSSARY.md`](../../GLOSSARY.md)

## Toolchain & Voraussetzungen

- **Rust**: `nightly`-Toolchain (`edition = "2024"`, siehe [`rust-toolchain.toml`](../../rust-toolchain.toml)) mit `rustfmt` und `clippy`
- **Test- & Task-Runner**: `cargo-nextest`, `just` (`>= 1.56.0`)
- **Grafik / Headless-CI**: Vulkan-1.3-fähiger GPU-Treiber oder Mesa Lavapipe (`mesa-vulkan-drivers`, `libvulkan1`, `vulkan-tools`, `glslc`, `spirv-tools`) mit `UNBOUND_TEST_GPU=cpu`
- **CI & Commit-Gates**: Verwaltet durch [`.github/workflows/gate.yml`](../../.github/workflows/gate.yml) und [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)

## Mitwirken

Hinweise zum Klonen, zur schreibgeschützten Umgebungsprüfung (`doctor`) und zur automatischen Einrichtung (`setup`) finden sich in [`CONTRIBUTING.md`](../../CONTRIBUTING.md).

## Lizenz

Doppelt lizenziert nach eigener Wahl unter einer der folgenden Lizenzen:

- [MIT License](../../LICENSE-MIT)
- [Apache License, Version 2.0](../../LICENSE-APACHE)
