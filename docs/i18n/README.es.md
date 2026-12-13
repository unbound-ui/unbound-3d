# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](../../LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](../../rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](../adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](../../.github/workflows/gate.yml)

[English](../../README.md) | [简体中文](./README.zh-CN.md) | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md) | **Español** | [Deutsch](./README.de.md) | [Français](./README.fr.md)

Un motor de renderizado 3D independiente y multiplataforma en Rust + Vulkan 1.3, junto con un espacio de trabajo de widgets UI 3D diseñado para el ecosistema `unbound-ui`.

## Características principales

- **PBR Metallic-Roughness e IBL de estudio procedimental**: Sombreado Cook-Torrance GGX con muestreo sRGB para `BaseColor`/`Emissive` y muestreo lineal para `Normal`/`ORM` (`R=AO, G=Roughness, B=Metallic`), `WrapMode` U/V independiente (incluido `MirroredRepeat`), ordenación de submallas `Opaque` / `Mask` / `Blend` de atrás hacia delante, soporte `double_sided`, IBL de estudio procedimental con BRDF LUT preintegrada y ranura de extensión `EnvironmentSource::ExternalCubemap`.
- **Sombras, Reverse-Z y composición HDR**: Sombras PCF direccionales de luz principal, profundidad Reverse-Z con planos de recorte `Auto` / `Manual` (`ClipPlaneMode`), renderizado HDR lineal (`R16G16B16A16_SFLOAT`) con ACES Filmic Tonemap, 4x MSAA, `render_scale` dinámico y el contrato de composición `SrgbEncodedUnorm8` para integración RGBA8 de ciclo cerrado con el host.
- **Tres niveles de calidad**: `Preview` (sin sombras, 1x MSAA, escala `0.75`), `Studio` (predeterminado: sombras PCF `1024²`, 4x MSAA, escala `1.0`) y `Ultra` (sombras PCF `2048²`, 4x MSAA, escala `1.0`).
- **Geometría de copia cero y actualización en caliente por fotograma**: `PbrVertex` `#[repr(C)]` estrictamente alineado a 64 bytes, ruta rápida `SimpleMeshUpload` con generación automática de tangentes y búfer circular multifotograma `vbo_ring` para `FrameVertexUpdate` sin reconstruir los búferes de índices.
- **Arquitectura acíclica 4+1 y reposo 0-FPS**: `unbound-3d-core` puro en CPU como única fuente de verdad, suite `unbound-3d-ui` sin dependencias directas de Vulkan, `unbound-3d-host` desacoplado (`CustomViewportPass` v2, estado sombra en CPU seguro para hilos y recuperación determinista ante `DeviceLost`), contrato `view()` de solo lectura para reposo a 0-FPS y regresión de píxeles sin cabeza con Mesa Lavapipe (`UNBOUND_TEST_GPU=cpu`).

## Estructura del espacio de trabajo (4+1)

La dirección de dependencias es estrictamente acíclica: `unbound-ui` nunca depende de `unbound-3d` y `unbound-3d-host` nunca depende de `unbound-3d-ui`.

| Crate / Ruta | Rol | Tipos clave y capacidades | Restricciones |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](../../crates/unbound-3d-core) | Contrato de datos y algoritmos geométricos en CPU pura (única fuente de verdad) | `PbrVertex`, `PbrMaterial`, `MeshData`, `SimpleMeshUpload`, `OrbitCamera`, `UpAxis`, `ClipPlaneMode`, `DebugShadingMode` (12 modos), `LightingConfig`, `RenderQualityTier`, `Aabb`, `FrameVertexUpdate` | Sin dependencias de Vulkan; pruebas unitarias en CPU en milisegundos |
| [`crates/unbound-3d-render`](../../crates/unbound-3d-render) | Núcleo de renderizado PBR y depuración en Vulkan 1.3 | PBR Metallic-Roughness, IBL de estudio procedimental, sombras PCF, profundidad Reverse-Z, HDR + ACES tonemap, `vbo_ring`, 12 modos de sombreado de depuración | Dependencias mínimas (`ash`, `bytemuck`, `unbound-3d-core`); soporta regresión sin cabeza con Mesa Lavapipe |
| [`crates/unbound-3d-host`](../../crates/unbound-3d-host) | Puente ligero de host `unbound-ui` (`CustomViewportPass` v2) | Grabación en dos fases `pre_render` + `record_pass`, `Viewport3DHostController`, estado sombra en CPU seguro para hilos, recuperación determinista `DeviceLost`, diagnósticos `vram_bytes` | Nunca depende de `unbound-3d-ui` |
| [`crates/unbound-3d-ui`](../../crates/unbound-3d-ui) | Suite de 7 widgets UI 3D, máquina de estados y controlador genérico de eventos | 7 widgets (ver abajo), `Viewport3DState`, `Viewport3DDisplaySettings`, `Viewport3DController`, `Viewport3DNavigationPreset` (`Standard` / `Blender` / `Maya`) | Sin dependencias directas de Vulkan por defecto; la característica opcional `host-bridge` sincroniza con `unbound-3d-host` |
| [`apps/sandbox`](../../apps/sandbox) | Showcase 3D interactivo oficial y banco de regresión visual L3 | 3 preajustes procedimentales (`TorusKnot`, `UvSphere`, `BeveledCube`), alfa multi-submalla, texturas PBR/MatCap procedimentales, 12 modos de sombreado, cambio `YUp`/`ZUp`, reposo 0-FPS | Integra los 4 crates con `host-bridge` y `OffscreenTestHarness` |

## Suite de widgets UI 3D (7 widgets)

`unbound-3d-ui` ofrece 7 widgets componibles respaldados directamente por `unbound-3d-core`, junto con `Viewport3DState` y `Viewport3DController`. Componentes como `OrientationGizmo3D`, `Viewport3DPointerTracker`, `OrbitCamera` y `Viewport3DNavigationPreset` también se pueden componer de forma independiente fuera de `Viewport3D`.

| Widget | Categoría | Descripción |
| --- | --- | --- |
| `Viewport3D` | Visor principal | Contenedor de visor 3D principal con seguimiento de puntero/gestos, preajustes de navegación `Standard`/`Blender`/`Maya` y anclajes HUD |
| `OrientationGizmo3D` | HUD integrado | Gizmo de orientación interactivo de 6 ejes compatible con `YUp`/`ZUp` y transiciones suaves entre vistas |
| `Viewport3DToolbar` | HUD integrado | Barra de acciones rápidas para alternar los 12 `DebugShadingMode`, proyección, inspector de cámara y acciones del visor |
| `Viewport3DStatsOverlay` | HUD integrado | Superposición plegable de estadísticas de escena y fotogramas en tiempo real |
| `Viewport3DScaleBar` | HUD integrado | Barra de escala dinámica en espacio de mundo con soporte hasta escalas de `1e-6` |
| `Viewport3DCameraInspector` | Inspector lateral | Controles de pose de cámara, FOV, distancia, proyección y planos de recorte cercano/lejano `Auto`/`Manual` en escala logarítmica |
| `LightDirectionPad3D` | Inspector lateral | Panel hemisférico de dirección de luz principal, exposición, rotación/intensidad IBL y anulaciones de depuración de malla/material |

Activa la característica opcional `host-bridge` en `unbound-3d-ui` para usar `sync_state_to_host_controller` / `Viewport3DStateHostExt` y sincronizar sin pérdida con `Viewport3DHostController`.

## Modos de sombreado de depuración (12 modos)

`DebugShadingMode::ALL` incluye 11 modos de sombreado de diagnóstico más un modo compatible `MatCap` de ranura única:

| Modo | Propósito |
| --- | --- |
| `SolidLit` | PBR Metallic-Roughness completo + IBL de estudio procedimental + sombras direccionales (predeterminado) |
| `Wireframe` | Renderizado en malla de alambre pura |
| `Normals` | Visualización de normales en espacio de mundo (`N * 0.5 + 0.5`) |
| `PointCloud` | Visualización de nube de puntos de vértices |
| `Faceted` | Sombreado facetado plano mediante derivadas en espacio de pantalla |
| `SolidWithWireframe` | Iluminación PBR sólida superpuesta con malla de alambre |
| `UvChecker` | Diagnóstico de estiramiento y costuras UV con patrón de damero |
| `Tangent` | Visualización de vectores tangentes y quiralidad de bitangente |
| `VertexColor` | Salida directa de color de vértice |
| `Depth` | Visualización linealizada del búfer de profundidad |
| `Overdraw` | Mapa de calor de sobredibujado con mezcla aditiva |
| `MatCap` | Modo compatible de mapeo de entorno esférico (MatCap) de ranura única |

## Inicio rápido y particiones de prueba

### Ejecutar el Showcase 3D oficial

```bash
cargo run -p unbound-3d-sandbox
```

### Ejecutar particiones de prueba declarativas

Las particiones se definen en [`.pengj-templates/test-partitions.toml`](../../.pengj-templates/test-partitions.toml) y se ejecutan con `just` y `cargo-nextest`:

```bash
# Particiones de CPU pura (sin tiempo de ejecución Vulkan)
just test-part core
just test-part ui
just test-part ui-host-bridge

# Particiones de regresión sin cabeza Vulkan 1.3 (Mesa Lavapipe mediante UNBOUND_TEST_GPU=cpu)
just test-part render
just test-part host
```

## Documentación de arquitectura y glosario

- **ADR-0001**: [Arquitectura del espacio de trabajo, contrato de color fuera de pantalla `SrgbEncodedUnorm8` y límites de renderizado v1.0](../adr/0001-architecture-and-render-contract.md)
- **ADR-0002**: [Topología de cuatro capas, restricciones UI 3D sin Vulkan directo y Showcase 3D oficial](../adr/0002-four-layer-architecture-and-3d-showcase.md)
- **Glosario de dominio**: [`GLOSSARY.md`](../../GLOSSARY.md)

## Cadena de herramientas y requisitos

- **Rust**: Toolchain `nightly` (`edition = "2024"`, ver [`rust-toolchain.toml`](../../rust-toolchain.toml)) con `rustfmt` y `clippy`
- **Ejecutores de pruebas y tareas**: `cargo-nextest`, `just` (`>= 1.56.0`)
- **Gráficos / CI sin cabeza**: Controlador GPU compatible con Vulkan 1.3 o Mesa Lavapipe (`mesa-vulkan-drivers`, `libvulkan1`, `vulkan-tools`, `glslc`, `spirv-tools`) con `UNBOUND_TEST_GPU=cpu`
- **CI y puertas de commit**: Gestionados por [`.github/workflows/gate.yml`](../../.github/workflows/gate.yml) y [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)

## Contribuciones

Consulta [`CONTRIBUTING.md`](../../CONTRIBUTING.md) para clonar el repositorio, ejecutar diagnósticos de solo lectura (`doctor`) e inicializar el entorno automáticamente (`setup`).

## Licencia

Distribuido bajo licencia dual a tu elección:

- [MIT License](../../LICENSE-MIT)
- [Apache License, Version 2.0](../../LICENSE-APACHE)
