# ADR-0001：3+1 工作区架构、离屏色彩契约与 v1.0 渲染能力边界

- 状态：Accepted
- 日期：2026-12-12
- 关联 Spec：[#2](https://github.com/unbound-ui/unbound-3d/issues/2)

## 背景

桌面 3D 资产预览与渲染调试应用需要一套具备完整 Metallic-Roughness PBR、棚拍 IBL、主光阴影、透明排序、动画顶点热更新与全套调试着色能力的 Vulkan 1.3 渲染引擎，同时需要以低耦合方式嵌入 `unbound-ui` 轻量化 UI 宿主视口中。若将重型 3D 引擎直接内置于 UI 框架，将引入编译负担与依赖膨胀；反之，若 UI 框架与 3D 引擎相互依赖，则会破坏 Cargo 依赖解析与 CI 独立性。

## 决策

### 1. 3+1 工作区划分与单向无环依赖

本仓库采用 3+1 工作区结构：

- `unbound-3d-core`：纯 CPU、零 Vulkan 依赖的数据模型与几何预处理层（64B `PbrVertex`、`PbrMaterial`、`Submesh`、`MeshData`、`SimpleMeshUpload`、`RenderQualityTier`、`DebugShadingMode`、`CullMode`/`FrontFace`、`LightingConfig`/`EnvironmentSource`、`CameraState`、`Aabb`、`FrameVertexUpdate` 与切线生成/透明排序算法）。
- `unbound-3d-render`：Vulkan 1.3 PBR 与调试渲染内核（仅依赖 `ash`、`unbound-3d-core` 等最小底层库，支持 `UNBOUND_TEST_GPU=cpu` Mesa Lavapipe 无头离屏像素回归）。
- `unbound-3d-host`：薄宿主桥接层，单向依赖上游 `unbound-ui`（通过 Cargo `git` + 锁定 `rev`），实现 `unbound-gpu::CustomViewportPass` v2 两阶段录制（`pre_render` + `record_pass`）、`on_attach`/`on_detach`/`vram_bytes` 与 `DeviceLost` 影子状态重建。
- `apps/sandbox`：独立重型 3D 交互演示与视觉回归展台。

依赖拓扑严格单向无环：`unbound-ui` 永不依赖 `unbound-3d`。

### 2. 离屏色彩空间契约（`SrgbEncodedUnorm8`）

v1.0 默认锁定 `SrgbEncodedUnorm8`（`R8G8B8A8_UNORM`）离屏合成契约：

- 材质输入严格区分色彩空间：`BaseColor` 与 `Emissive` 采样自 sRGB 并解码至线性空间；切线空间 `Normal` 与统一线性 `ORM`（`R=AO, G=Roughness, B=Metallic`）保持线性采样。
- 引擎内部全程在线性 HDR（`R16G16B16A16_SFLOAT`）离屏目标上完成 Cook-Torrance GGX PBR、程序化棚拍 IBL、单向主光 PCF 阴影与 4x MSAA 渲染。
- 在宿主 `record_pass` 合成阶段执行 ACES Filmic Tonemap 与 IEC 61966-2-1 `linear_to_srgb` 编码输出至宿主 `R8G8B8A8_UNORM` 目标，与主 UI 着色器默认 `flags: 0`（执行单次 `srgb_to_linear`）及 `readback_viewport_rgba8` 形成 100% 色彩闭环。

### 3. 画质档位与 v1.0 / v1.1+ 能力边界

- **画质档位**：
  - `Preview`：关闭主光阴影、1x 采样、0.75 动态渲染缩放，优先交互流畅度；
  - `Studio`（默认）：1024² 单向主光 PCF 阴影、4x MSAA、1.0 渲染缩放；
  - `Ultra`：2048² 单向主光 PCF 阴影、4x MSAA、1.0 渲染缩放。
- **v1.0 首期范围**：完整 Metallic-Roughness PBR（含 `Opaque`/`Mask`/`Blend` 透明排序、`double_sided`、独立 U/V 寻址含 `MirroredRepeat`）、程序化棚拍 IBL + 预积分 BRDF LUT、单向主光 PCF 阴影、HDR + ACES + 4x MSAA + 动态 `render_scale`、多子网格 + `SimpleMeshUpload` + `vbo_ring` 动画顶点热更、全套 11 种调试着色模式 + 单槽 `MatCap` + 动态 `CullMode`/`FrontFace` + 地面网格与 AABB 框线。
- **v1.1+ 扩展范围（v1.0 显式排除）**：级联阴影贴图（CSM）、外部 `.hdr`/`.exr` 环境解码器（v1.0 仅在 `EnvironmentSource::ExternalCubemap` 预留接口）、Bloom/TAA/SSAO 后处理链、GPU Compute 骨骼蒙皮、完整层级场景图、具体 3D 文件格式解析器以及 `LinearRgba16F` 宿主直出路径。

## 后果

- 纯 CPU 逻辑与数据结构可在无 GPU 环境中以毫秒级速度单测验收；
- 下游应用可按需仅依赖 `unbound-3d-core` 做数据预处理，或接入 `unbound-3d-host` 获得完整 Vulkan 1.3 渲染视口，同时保持纯 2D 应用零 3D 编译负担。
