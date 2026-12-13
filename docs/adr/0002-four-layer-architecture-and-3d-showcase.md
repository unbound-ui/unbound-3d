# ADR-0002：四层工作区拓扑、零直接 Vulkan 3D UI 约束与官方 3D Showcase 定位

- 状态：Accepted
- 日期：2026-12-13
- 关联 Spec：[#11](https://github.com/unbound-ui/unbound-3d/issues/11)
- 承接：[ADR-0001](./0001-architecture-and-render-contract.md)

## 背景

[ADR-0001](./0001-architecture-and-render-contract.md) 确立了 `unbound-3d` 初始 3+1 工作区（`core` / `render` / `host` + `apps/sandbox`）与单向无环依赖原则。随着上游 `unbound-ui` 完成领域边界收敛（退场内置网格渲染器与领域绑定 3D 控件，仅保留领域无关的 `CustomViewport` / `CustomViewportPass` v2 与通用布局回调原语），原本分散于 UI 框架与 3D 引擎之间的轨道相机、坐标系上轴约定、3D 视口控件套件与事件控制器需要收拢至 `unbound-3d` 内统一演进，避免出现两套重复的相机/着色参数类型，同时确保纯 CPU 3D UI 逻辑可在无 Vulkan 环境下独立测试与复用。

## 决策

### 1. 4+1 工作区拓扑与平级解耦依赖边界

本仓库由 3+1 演进为 4+1 工作区拓扑：

- **`unbound-3d-core`（纯 CPU 单一事实源）**：零 Vulkan 依赖，统一承载全部核心数据契约、几何算法、轨道相机交互模型与上轴约定（`OrbitCamera`、`UpAxis`、`CameraConstraints`、`ProjectionMode`、`ViewPreset`、`CameraPresetTransition`、`OrbitCamera::to_camera_state`、`DebugShadingMode` 全部 12 种模式与 `LightingConfig`）。
- **`unbound-3d-render`（Vulkan 1.3 渲染内核）**：仅依赖 `ash` 与 `unbound-3d-core` 等最小底层库，负责 PBR/IBL、阴影、HDR + ACES 合成与调试着色渲染。
- **`unbound-3d-host`（宿主桥接层）**：单向依赖 `unbound-3d-core`、`unbound-3d-render` 与 `unbound-ui` 通用 `CustomViewportPass` v2 契约；**严禁反向依赖 `unbound-3d-ui`**，以便无头场景或自研 UI 外壳可独立消费渲染宿主而无需拉入整套 3D 控件。
- **`unbound-3d-ui`（3D UI 控件套件与控制器）**：与 `unbound-3d-host` 平级解耦，默认特性下**零直接 Vulkan 依赖**（不直接依赖 `ash`、`unbound-3d-render` 或 `unbound-3d-host`），纯 CPU 可测。通过可选特性 `host-bridge` 提供 `sync_state_to_host_controller` / `Viewport3DStateHostExt`，将 `Viewport3DState` 无损同步至 `Viewport3DHostController`。
- **`apps/sandbox`（官方 3D Showcase）**：集成全部四层 crate 的官方交互式展台与视觉回归基准。

依赖方向保持严格单向无环：`unbound-ui` 永不依赖 `unbound-3d`；`unbound-3d-host` 永不依赖 `unbound-3d-ui`。

### 2. `unbound-3d-core` 单一事实源与零过渡包装壳

- `UpAxis` 从 `unbound-3d-render` 上提至 `unbound-3d-core`，与 `OrbitCamera` 及相关相机约束/过渡类型同源维护。
- `OrbitCamera::to_camera_state(&self) -> CameraState` 作为交互相机到渲染快照的唯一转换入口。
- `unbound-3d-ui` 直接绑定 `unbound-3d-core` 的 `OrbitCamera`、`UpAxis`、`DebugShadingMode`（12 种完整模式）与 `LightingConfig`，辅以 `Viewport3DDisplaySettings` 管理辅助线框、清屏色、MatCap 与材质调试覆盖；不保留任何历史内置网格渲染器过渡镜像类型。

### 3. 7 控件套件与脱离主容器的独立可组合性

`unbound-3d-ui` 完整提供 7 个 3D UI 控件与通用 `AppEvent` 控制器 `Viewport3DController`：

- 主视口与内嵌 HUD：`Viewport3D`、`OrientationGizmo3D`、`Viewport3DToolbar`、`Viewport3DStatsOverlay`、`Viewport3DScaleBar`；
- 独立侧边检视面板：`Viewport3DCameraInspector`、`LightDirectionPad3D`。

同时明确保持 `OrientationGizmo3D`、`Viewport3DPointerTracker`、`OrbitCamera` 与 `Viewport3DNavigationPreset` 脱离 `Viewport3D` 容器独立可组合，支持天空球、反射球等非主视口 3D 交互场景直接复用。

### 4. 官方 3D Showcase 定位、0-FPS 休眠契约与 L3 回归

`apps/sandbox` 升格为官方 3D Showcase，采用 `unbound-app::Application` + `ViewBuilder` 架构挂载完整 `CustomViewport`、7 控件套件、`host-bridge` 与内置程序化展品（`TorusKnot` / `UvSphere` / `BeveledCube`、多子网格 `Opaque`/`Mask`/`Blend` 与程序化 PBR/MatCap 贴图）：

- **单一 `render_scale` 真相源与宿主恒定 `1.0x` 契约**：`unbound-3d-render` 内部 HDR 渲染目标独占 `render_scale` 缩放职责，经单次 Tonemap 上采样输出至 `1.0x` 原生分辨率宿主离屏目标；`unbound-3d-host` 在未显式设置缩放覆盖时默认传 `1.0`，不再回退读取宿主 `ViewportRenderPassDesc::render_scale`，彻底消除宿主与内核双重降采样。
- **稳帧自适应 DRS 与 0-FPS 休眠契约**：`view()` 必须严格只读，严禁在绘制阶段推进动画相位；顶点热更新动画、Turntable 自动旋转、惯性阻尼与方向球视角过渡统一由 `AppEvent::Tick { dt }` 调度，静止态返回 `DirtyFlags::NONE`。交互期稳帧恒定保持 `base_render_scale` 绝不降采，单纯点击视口不进入交互态；仅在持续渲染态且连续超预算时按离散阶梯 `[1.0, 0.75, 0.50]` 受控降采，交互/惯性/转台结束时立即单次归位至 `base_render_scale`，绝不为分辨率恢复持有额外 `Tick` 定时器。
- **Lavapipe L3 离屏回归**：通过 `OffscreenTestHarness` 端到端验收 UI+3D 全栈合成、着色模式切换像素差分、方向球点击视角过渡、0-FPS 休眠与 `DeviceLost` 恢复，并纳入 `.pengj-templates/test-partitions.toml` CI 门禁。

## 后果

- `unbound-3d-core` 与 `unbound-3d-ui` 均可在无 GPU 环境中以毫秒级执行纯 CPU 单测（CI `core` / `ui` / `ui-host-bridge` 分区）；
- 3D 交互参数与渲染参数共享单一事实源，消除重复转换与着色模式截断问题；
- `unbound-3d-host` 保持对 UI 控件零耦合，而需要完整桌面 3D 交互体验的宿主应用只需启用 `unbound-3d-ui`（含可选 `host-bridge`）即可获得与官方 Showcase 一致的全套控件与 0-FPS 休眠行为。
