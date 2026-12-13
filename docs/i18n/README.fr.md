# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](../../LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](../../rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](../adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](../../.github/workflows/gate.yml)

[English](../../README.md) | [简体中文](./README.zh-CN.md) | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md) | [Español](./README.es.md) | [Deutsch](./README.de.md) | **Français**

Un moteur de rendu 3D Rust + Vulkan 1.3 autonome et multiplateforme accompagné d'un espace de travail de widgets UI 3D conçu pour l'écosystème `unbound-ui`.

## Fonctionnalités clés

- **PBR Metallic-Roughness et IBL de studio procédural** : Ombrage Cook-Torrance GGX avec échantillonnage sRGB (`BaseColor`/`Emissive`) et linéaire (`Normal`/`ORM` : `R=AO, G=Roughness, B=Metallic`), `WrapMode` U/V indépendant (dont `MirroredRepeat`), tri des sous-maillages `Opaque` / `Mask` / `Blend` d'arrière en avant, prise en charge `double_sided`, IBL de studio procédural avec BRDF LUT préintégrée et point d'extension `EnvironmentSource::ExternalCubemap`.
- **Ombres, Reverse-Z et composition HDR** : Ombres PCF directionnelles de lumière principale, profondeur Reverse-Z avec plans de découpe `Auto` / `Manual` (`ClipPlaneMode`), rendu HDR linéaire (`R16G16B16A16_SFLOAT`) avec ACES Filmic Tonemap, 4x MSAA, `render_scale` dynamique et contrat de composition `SrgbEncodedUnorm8` pour une intégration hôte RGBA8 en boucle fermée.
- **Trois niveaux de qualité** : `Preview` (sans ombres, 1x MSAA, échelle `0.75`), `Studio` (par défaut : ombres PCF `1024²`, 4x MSAA, échelle `1.0`) et `Ultra` (ombres PCF `2048²`, 4x MSAA, échelle `1.0`).
- **Géométrie zéro copie et mise à jour à chaud par image** : `PbrVertex` `#[repr(C)]` strictement aligné sur 64 octets, chemin rapide `SimpleMeshUpload` avec génération automatique des tangentes, et tampon circulaire multi-images `vbo_ring` pour `FrameVertexUpdate` sans reconstruire les tampons d'indices.
- **Architecture acyclique 4+1 et veille 0-FPS** : Source unique de vérité `unbound-3d-core` en CPU pur, suite de widgets `unbound-3d-ui` sans dépendance directe à Vulkan, passerelle hôte découplée `unbound-3d-host` (`CustomViewportPass` v2, état miroir CPU thread-safe et récupération déterministe `DeviceLost`), contrat `view()` en lecture seule pour veille 0-FPS et régression de pixels headless via Mesa Lavapipe (`UNBOUND_TEST_GPU=cpu`).

## Structure de l'espace de travail (4+1)

La direction des dépendances est strictement acyclique : `unbound-ui` ne dépend jamais de `unbound-3d` et `unbound-3d-host` ne dépend jamais de `unbound-3d-ui`.

| Crate / Chemin | Rôle | Types clés et capacités | Contraintes |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](../../crates/unbound-3d-core) | Contrat de données et algorithmes géométriques en CPU pur (source unique de vérité) | `PbrVertex`, `PbrMaterial`, `MeshData`, `SimpleMeshUpload`, `OrbitCamera`, `UpAxis`, `ClipPlaneMode`, `DebugShadingMode` (12 modes), `LightingConfig`, `RenderQualityTier`, `Aabb`, `FrameVertexUpdate` | Zéro dépendance Vulkan ; tests unitaires CPU en quelques millisecondes |
| [`crates/unbound-3d-render`](../../crates/unbound-3d-render) | Noyau de rendu PBR et d'ombrage de débogage Vulkan 1.3 | PBR Metallic-Roughness, IBL de studio procédural, ombres PCF, profondeur Reverse-Z, HDR + ACES tonemap, `vbo_ring`, 12 modes d'ombrage de débogage | Dépendances minimales (`ash`, `bytemuck`, `unbound-3d-core`) ; régression headless Mesa Lavapipe |
| [`crates/unbound-3d-host`](../../crates/unbound-3d-host) | Passerelle hôte légère `unbound-ui` (`CustomViewportPass` v2) | Enregistrement en deux phases `pre_render` + `record_pass`, `Viewport3DHostController`, état miroir CPU thread-safe, récupération déterministe `DeviceLost`, diagnostics `vram_bytes` | Ne dépend jamais de `unbound-3d-ui` |
| [`crates/unbound-3d-ui`](../../crates/unbound-3d-ui) | Suite de 7 widgets UI 3D, machine d'état et contrôleur d'événements générique | 7 widgets (voir ci-dessous), `Viewport3DState`, `Viewport3DDisplaySettings`, `Viewport3DController`, `Viewport3DNavigationPreset` (`Standard` / `Blender` / `Maya`) | Zéro dépendance Vulkan directe par défaut ; la fonctionnalité optionnelle `host-bridge` synchronise avec `unbound-3d-host` |
| [`apps/sandbox`](../../apps/sandbox) | Vitrine 3D interactive officielle et banc de régression visuelle L3 | 3 préréglages procéduraux (`TorusKnot`, `UvSphere`, `BeveledCube`), alpha multi-sous-maillages, textures PBR/MatCap procédurales, 12 modes d'ombrage, bascule `YUp`/`ZUp`, veille 0-FPS | Intègre les 4 crates avec `host-bridge` et `OffscreenTestHarness` |

## Suite de widgets UI 3D (7 widgets)

`unbound-3d-ui` fournit 7 widgets composables adossés directement à `unbound-3d-core`, ainsi que `Viewport3DState` et `Viewport3DController`. Des composants tels que `OrientationGizmo3D`, `Viewport3DPointerTracker`, `OrbitCamera` et `Viewport3DNavigationPreset` se composent également indépendamment hors de `Viewport3D`.

| Widget | Catégorie | Description |
| --- | --- | --- |
| `Viewport3D` | Fenêtre principale | Conteneur principal de vue 3D avec suivi pointeur/gestes, préréglages de navigation `Standard`/`Blender`/`Maya` et ancres HUD |
| `OrientationGizmo3D` | HUD intégré | Gizmo d'orientation interactif à 6 axes compatible `YUp`/`ZUp` avec transitions de vue fluides |
| `Viewport3DToolbar` | HUD intégré | Barre d'actions rapides pour parcourir les 12 `DebugShadingMode`, basculer la projection et ouvrir l'inspecteur caméra |
| `Viewport3DStatsOverlay` | HUD intégré | Superposition repliable des statistiques de scène et d'images en temps réel |
| `Viewport3DScaleBar` | HUD intégré | Barre d'échelle dynamique en espace monde prenant en charge jusqu'aux micro-échelles `1e-6` |
| `Viewport3DCameraInspector` | Inspecteur latéral | Contrôles de pose caméra, FOV, distance, projection et plans de découpe proche/lointain `Auto`/`Manual` en échelle logarithmique |
| `LightDirectionPad3D` | Inspecteur latéral | Pad hémisphérique de direction de lumière principale, exposition, rotation/intensité IBL et surcharges de débogage filaire/matériau |

Activez la fonctionnalité optionnelle `host-bridge` sur `unbound-3d-ui` pour utiliser `sync_state_to_host_controller` / `Viewport3DStateHostExt` et synchroniser sans perte avec `Viewport3DHostController`.

## Modes d'ombrage de débogage (12 modes)

`DebugShadingMode::ALL` propose 11 modes de diagnostic plus un mode compatible `MatCap` à emplacement unique :

| Mode | Usage |
| --- | --- |
| `SolidLit` | PBR Metallic-Roughness complet + IBL de studio procédural + ombres directionnelles (par défaut) |
| `Wireframe` | Rendu filaire pur |
| `Normals` | Visualisation des normales en espace monde (`N * 0.5 + 0.5`) |
| `PointCloud` | Visualisation en nuage de points de sommets |
| `Faceted` | Ombrage facetté plat par dérivées en espace écran |
| `SolidWithWireframe` | Éclairage PBR solide superposé d'un filaire |
| `UvChecker` | Diagnostic d'étirement et de coutures UV en damier |
| `Tangent` | Visualisation des vecteurs tangents et de la chiralité bitangente |
| `VertexColor` | Sortie brute des couleurs de sommets |
| `Depth` | Visualisation linéarisée du tampon de profondeur |
| `Overdraw` | Carte thermique de surdessin en mélange additif |
| `MatCap` | Mode compatible de mappage d'environnement sphérique (MatCap) à emplacement unique |

## Démarrage rapide et partitions de test

### Lancer la vitrine 3D officielle

```bash
cargo run -p unbound-3d-sandbox
```

### Exécuter les partitions de test déclaratives

Les partitions de test sont définies dans [`.pengj-templates/test-partitions.toml`](../../.pengj-templates/test-partitions.toml) et exécutées avec `just` et `cargo-nextest` :

```bash
# Partitions CPU pur (sans runtime Vulkan requis)
just test-part core
just test-part ui
just test-part ui-host-bridge

# Partitions de régression headless Vulkan 1.3 (Mesa Lavapipe via UNBOUND_TEST_GPU=cpu)
just test-part render
just test-part host
```

## Documentation d'architecture et glossaire

- **ADR-0001** : [Architecture de l'espace de travail, contrat couleur hors écran `SrgbEncodedUnorm8` et limites de rendu v1.0](../adr/0001-architecture-and-render-contract.md)
- **ADR-0002** : [Topologie à quatre couches, contraintes UI 3D sans Vulkan direct et vitrine 3D officielle](../adr/0002-four-layer-architecture-and-3d-showcase.md)
- **Glossaire du domaine** : [`GLOSSARY.md`](../../GLOSSARY.md)

## Chaîne d'outils et prérequis

- **Rust** : Chaîne `nightly` (`edition = "2024"`, voir [`rust-toolchain.toml`](../../rust-toolchain.toml)) avec `rustfmt` et `clippy`
- **Exécuteurs de tests et de tâches** : `cargo-nextest`, `just` (`>= 1.56.0`)
- **Graphismes / CI headless** : Pilote GPU compatible Vulkan 1.3 ou Mesa Lavapipe (`mesa-vulkan-drivers`, `libvulkan1`, `vulkan-tools`, `glslc`, `spirv-tools`) avec `UNBOUND_TEST_GPU=cpu`
- **CI et portes de commit** : Gérés par [`.github/workflows/gate.yml`](../../.github/workflows/gate.yml) et [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)

## Contribuer

Consultez [`CONTRIBUTING.md`](../../CONTRIBUTING.md) pour le clonage du dépôt, le diagnostic d'environnement en lecture seule (`doctor`) et l'initialisation automatisée (`setup`).

## Licence

Double licence au choix sous l'une des licences suivantes :

- [MIT License](../../LICENSE-MIT)
- [Apache License, Version 2.0](../../LICENSE-APACHE)
