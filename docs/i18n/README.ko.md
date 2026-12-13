# unbound-3d

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](../../LICENSE-MIT)
[![Rust Edition 2024](https://img.shields.io/badge/rust-edition%202024%20(nightly)-orange.svg)](../../rust-toolchain.toml)
[![Vulkan 1.3](https://img.shields.io/badge/vulkan-1.3-red.svg)](../adr/0001-architecture-and-render-contract.md)
[![Commit Gate](https://github.com/unbound-ui/unbound-3d/actions/workflows/gate.yml/badge.svg)](../../.github/workflows/gate.yml)

[English](../../README.md) | [简体中文](./README.zh-CN.md) | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | **한국어** | [Español](./README.es.md) | [Deutsch](./README.de.md) | [Français](./README.fr.md)

`unbound-ui` 생태계를 위해 설계된 독립형 크로스 플랫폼 Rust + Vulkan 1.3 3D 렌더링 엔진 및 3D UI 위젯 워크스페이스입니다.

## 핵심 기능

- **Metallic-Roughness PBR 및 프로시저럴 스튜디오 IBL**: Cook-Torrance GGX 셰이딩을 기반으로 sRGB(`BaseColor`/`Emissive`)와 선형(`Normal`/`ORM`: `R=AO, G=Roughness, B=Metallic`) 색 공간을 엄격히 분리합니다. 독립 U/V `WrapMode`(`MirroredRepeat` 포함), `Opaque` / `Mask` / 원거리-근거리 `Blend` 서브메시 정렬, `double_sided` 지원, 사전 적분 BRDF LUT가 포함된 프로시저럴 스튜디오 IBL, `EnvironmentSource::ExternalCubemap` 확장 슬롯을 제공합니다.
- **그림자, Reverse-Z 및 HDR 합성**: 단방향 키 라이트 PCF 그림자, `Auto` / `Manual` 클립 평면(`ClipPlaneMode`)을 지원하는 Reverse-Z 깊이 버퍼, 선형 HDR(`R16G16B16A16_SFLOAT`) 렌더링과 ACES Filmic Tonemap, 4x MSAA, 동적 `render_scale`, 호스트 RGBA8 출력과 완벽히 맞물리는 `SrgbEncodedUnorm8` 합성 계약을 지원합니다.
- **3단계 품질 티어**: `Preview`(그림자 비활성화, 1x MSAA, `0.75` 스케일), `Studio`(기본값: `1024²` PCF 그림자, 4x MSAA, `1.0` 스케일), `Ultra`(`2048²` PCF 그림자, 4x MSAA, `1.0` 스케일).
- **제로 카피 지오메트리 및 프레임 정점 핫 업데이트**: 엄격한 64바이트 정렬 `#[repr(C)]` `PbrVertex`, 자동 탄젠트 생성이 포함된 `SimpleMeshUpload` 빠른 경로, IBO를 재구축하지 않고 매 프레임 정점을 갱신하는 멀티 프레임 `vbo_ring`(`FrameVertexUpdate`)을 제공합니다.
- **비순환 4+1 아키텍처 및 0-FPS 유휴 절전**: 순수 CPU `unbound-3d-core` 단일 진실 공급원, 직접 Vulkan 의존성이 없는 `unbound-3d-ui` 위젯 스위트, 느슨하게 결합된 `unbound-3d-host`(`CustomViewportPass` v2, 스레드 안전 CPU 섀도우 상태, 결정론적 `DeviceLost` 복구), 읽기 전용 `view()` 기반 0-FPS 유휴 절전 계약 및 Mesa Lavapipe 헤드리스 픽셀 회귀(`UNBOUND_TEST_GPU=cpu`)를 지원합니다.

## 워크스페이스 구조 (4+1)

의존성 방향은 엄격히 비순환입니다. `unbound-ui`는 `unbound-3d`에 의존하지 않으며, `unbound-3d-host`는 `unbound-3d-ui`에 의존하지 않습니다.

| Crate / 경로 | 역할 | 주요 타입 및 기능 | 아키텍처 제약 |
| --- | --- | --- | --- |
| [`crates/unbound-3d-core`](../../crates/unbound-3d-core) | 순수 CPU 핵심 데이터 계약 및 지오메트리 알고리즘(단일 진실 공급원) | `PbrVertex`, `PbrMaterial`, `MeshData`, `SimpleMeshUpload`, `OrbitCamera`, `UpAxis`, `ClipPlaneMode`, `DebugShadingMode`(12모드), `LightingConfig`, `RenderQualityTier`, `Aabb`, `FrameVertexUpdate` | Vulkan 의존성 없음; 밀리초 단위 CPU 단위 테스트 |
| [`crates/unbound-3d-render`](../../crates/unbound-3d-render) | Vulkan 1.3 PBR 및 디버그 셰이딩 렌더링 커널 | Metallic-Roughness PBR, 프로시저럴 스튜디오 IBL, PCF 그림자, Reverse-Z 깊이, HDR + ACES 톤맵, `vbo_ring`, 12종 디버그 셰이딩 모드 | 최소 의존성(`ash`, `bytemuck`, `unbound-3d-core`); Mesa Lavapipe 헤드리스 회귀 지원 |
| [`crates/unbound-3d-host`](../../crates/unbound-3d-host) | `unbound-ui` 경량 호스트 브리지(`CustomViewportPass` v2) | 2단계 `pre_render` + `record_pass`, `Viewport3DHostController`, 스레드 안전 CPU 섀도우 상태, 결정론적 `DeviceLost` 복구, `vram_bytes` 진단 | `unbound-3d-ui` 역의존 금지 |
| [`crates/unbound-3d-ui`](../../crates/unbound-3d-ui) | 3D UI 7종 위젯 스위트, 상태 머신 및 범용 이벤트 컨트롤러 | 7종 위젯(아래 표 참조), `Viewport3DState`, `Viewport3DDisplaySettings`, `Viewport3DController`, `Viewport3DNavigationPreset`(`Standard` / `Blender` / `Maya`) | 기본값으로 직접 Vulkan 의존성 없음; 선택적 `host-bridge` 피처로 `unbound-3d-host` 동기화 |
| [`apps/sandbox`](../../apps/sandbox) | 공식 인터랙티브 3D Showcase 및 L3 시각 회귀 하네스 | 3종 프로시저럴 프리셋(`TorusKnot`, `UvSphere`, `BeveledCube`), 멀티 서브메시 Alpha, 프로시저럴 PBR/MatCap 텍스처, 12종 셰이딩 모드, `YUp`/`ZUp` 전환, 0-FPS 절전 | 4개 레이어 crate 전체, `host-bridge` 및 `OffscreenTestHarness` 통합 |

## 3D UI 위젯 스위트 (7종)

`unbound-3d-ui`는 `unbound-3d-core`에 직접 바인딩된 7개의 조합 가능한 위젯과 `Viewport3DState` / `Viewport3DController`를 제공합니다. `OrientationGizmo3D`, `Viewport3DPointerTracker`, `OrbitCamera`, `Viewport3DNavigationPreset`은 `Viewport3D` 컨테이너 외부에서도 독립적으로 조합하여 재사용할 수 있습니다.

| 위젯 | 분류 | 설명 |
| --- | --- | --- |
| `Viewport3D` | 메인 뷰포트 | 포인터/제스처 추적, `Standard`/`Blender`/`Maya` 내비게이션 프리셋, HUD 앵커를 갖춘 기본 3D 뷰포트 컨테이너 |
| `OrientationGizmo3D` | 내장 HUD | `YUp`/`ZUp` 좌표계를 인식하고 부드러운 뷰 프리셋 전환을 지원하는 6축 인터랙티브 방향 기즈모 |
| `Viewport3DToolbar` | 내장 HUD | 12종 `DebugShadingMode` 순환, 투영 모드 전환, 카메라 인스펙터 토글 등을 제공하는 빠른 작업 툴바 |
| `Viewport3DStatsOverlay` | 내장 HUD | 접을 수 있는 실시간 프레임 및 씬 통계 오버레이 |
| `Viewport3DScaleBar` | 내장 HUD | `1e-6`의 극소 스케일까지 지원하는 동적 월드 공간 스케일 바 |
| `Viewport3DCameraInspector` | 사이드 인스펙터 | 카메라 포즈, FOV, 거리, 투영 모드 및 로그 스케일 `Auto`/`Manual` 근·원거리 클립 평면 제어 |
| `LightDirectionPad3D` | 사이드 인스펙터 | 반구형 키 라이트 방향 패드, 노출, IBL 회전/강도 슬라이더, 와이어프레임 색상 및 머티리얼 디버그 오버라이드 |

`unbound-3d-ui`에서 선택적 `host-bridge` 피처를 활성화하면 `sync_state_to_host_controller` / `Viewport3DStateHostExt`를 통해 `Viewport3DHostController`와 무손실 단발 동기화가 가능합니다.

## 디버그 셰이딩 모드 (12종)

`DebugShadingMode::ALL`은 11종의 진단 셰이딩 모드와 1종의 단일 슬롯 `MatCap` 호환 모드를 제공합니다.

| 모드 | 용도 |
| --- | --- |
| `SolidLit` | 전체 Metallic-Roughness PBR + 프로시저럴 스튜디오 IBL + 키 라이트 그림자(기본값) |
| `Wireframe` | 순수 와이어프레임 렌더링 |
| `Normals` | 월드 공간 법선 시각화(`N * 0.5 + 0.5`) |
| `PointCloud` | 정점 포인트 클라우드 시각화 |
| `Faceted` | 스크린 공간 미분 기반 플랫 패싯 셰이딩 |
| `SolidWithWireframe` | 솔리드 PBR 조명 위에 와이어프레임 중첩 |
| `UvChecker` | UV 체커보드 왜곡 및 심(seam) 진단 |
| `Tangent` | 탄젠트 벡터 및 바이탄젠트 핸드니스 시각화 |
| `VertexColor` | 원본 정점 컬러 출력 |
| `Depth` | 선형화 깊이 버퍼 시각화 |
| `Overdraw` | 가산 블렌딩 오버드로우 히트맵 |
| `MatCap` | 단일 슬롯 구면 환경 매핑(MatCap) 호환 모드 |

## 빠른 시작 및 테스트 파티션

### 공식 3D Showcase 실행

```bash
cargo run -p unbound-3d-sandbox
```

### 선언적 테스트 파티션 실행

테스트 파티션은 [`.pengj-templates/test-partitions.toml`](../../.pengj-templates/test-partitions.toml)에 정의되어 있으며 `just`와 `cargo-nextest`로 실행합니다.

```bash
# 순수 CPU 파티션 (Vulkan 런타임 불필요)
just test-part core
just test-part ui
just test-part ui-host-bridge

# Vulkan 1.3 헤드리스 회귀 파티션 (UNBOUND_TEST_GPU=cpu로 Mesa Lavapipe 사용)
just test-part render
just test-part host
```

## 아키텍처 문서 및 용어집

- **ADR-0001**: [워크스페이스 아키텍처, `SrgbEncodedUnorm8` 오프스크린 색 공간 계약 및 v1.0 렌더링 경계](../adr/0001-architecture-and-render-contract.md)
- **ADR-0002**: [4계층 워크스페이스 토폴로지, 직접 Vulkan 의존성 없는 3D UI 제약 및 공식 3D Showcase](../adr/0002-four-layer-architecture-and-3d-showcase.md)
- **도메인 용어집**: [`GLOSSARY.md`](../../GLOSSARY.md)

## 툴체인 및 요구 사항

- **Rust**: `nightly` 툴체인(`edition = "2024"`, [`rust-toolchain.toml`](../../rust-toolchain.toml) 참조), `rustfmt` 및 `clippy` 포함
- **테스트 및 태스크 러너**: `cargo-nextest`, `just`(`>= 1.56.0`)
- **그래픽 / 헤드리스 CI**: Vulkan 1.3 지원 GPU 드라이버 또는 `UNBOUND_TEST_GPU=cpu` 환경의 Mesa Lavapipe(`mesa-vulkan-drivers`, `libvulkan1`, `vulkan-tools`, `glslc`, `spirv-tools`)
- **CI 및 커밋 게이트**: [`.github/workflows/gate.yml`](../../.github/workflows/gate.yml) 및 [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)에서 관리

## 기여 가이드

저장소 클론, 읽기 전용 환경 점검(`doctor`), 자동 환경 구성(`setup`) 방법은 [`CONTRIBUTING.md`](../../CONTRIBUTING.md)를 참고하세요.

## 라이선스

본 프로젝트는 다음 두 라이선스 중 하나를 선택하여 사용할 수 있는 듀얼 라이선스로 배포됩니다.

- [MIT License](../../LICENSE-MIT)
- [Apache License, Version 2.0](../../LICENSE-APACHE)
