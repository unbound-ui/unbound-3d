# ADR-0003：无上限渲染底座、5+1 平权管线拓扑与跨视口渲染契约

- 状态：Accepted
- 日期：2026-12-25
- 承接：[ADR-0001](./0001-architecture-and-render-contract.md)、[ADR-0002](./0002-four-layer-architecture-and-3d-showcase.md)
- 跨仓联动：`unbound-engine` ADR-0002（渲染策略解耦与 Demo 仓边界）

## 背景

`unbound-3d` 面向 AI-First 引擎与桌面 3D 视口，未来需要支撑大规模风格化渲染（如混合延迟/前向、二次元卡通着色、自定义描边、Compute 粒子与 SDF、传送门与专属后处理等）。当前 `PbrRenderer` 将三段式前向 PBR（`shadow_depth -> main_hdr_pbr -> tonemap`）与 9 个固定 `.spv` 着色器写死在 `unbound-3d-render` 内部，导致两难：若完全暴露裸 Vulkan 给 Agent，同步屏障、内存与描述符样板会吞噬上下文并频发隐式黑屏；若做成高度封装的黑盒管线（如重度 URP），又会锁死风格化表达能力，逼迫业务层回退修改底层 Vulkan 代码。

因此需要把 `unbound-3d` 明确重构为**“无表达上限的现代 GPU 底座 + 平权可替换的官方渲染策略与零件库”**。

## 决策

### 1. 演进为 `5+1` 工作区拓扑与“官方 PBR 平权”原则

在 [ADR-0002](./0002-four-layer-architecture-and-3d-showcase.md) 的 `4+1` 基础上演进为 `5+1` 拓扑：

- **`unbound-3d-core`**（纯 CPU）：零 Vulkan 依赖，补充画风中立的跨仓基础契约 `RenderLayerMask(u64)` 与 `MaterialHandle(u32)`。
- **`unbound-3d-render`**（无上限渲染底座）：专注现代 Vulkan 1.3 GPU 基础设施、可执行 `RenderGraph` 运行时、Bindless 资源池、Slang 工具链集成与全局 Mesh/骨骼显存池，**彻底剥离任何 PBR 专属写死逻辑**。
- **`unbound-3d-pipelines`**（新增，官方渲染策略与通用零件库）：存放 `DefaultPbrStrategy` 以及可插拔通用 Pass 零件（CSM 阴影、Depth/Normal Prepass、Bloom/Tonemap、调试线框与中间 Pass 抓帧）。**强制仅依赖 `unbound-3d-render` 的公开 API，严禁访问私有 Vulkan 内部实现**，由 Rust 编译器物理保证官方 PBR 与外部自定义风格化方案享有 100% 对等能力。
- **`unbound-3d-host`** 与 **`unbound-3d-ui`** + **`apps/sandbox`**：保持既定单向无环边界；`unbound-3d-host` 默认挂载 `DefaultPbrStrategy`，并允许宿主按视口替换为任意 `RenderStrategy`。

### 2. 无上限渲染底座的 6 项核心原语与硬件底线

为确保现代实时渲染技术（延迟、前向、风格化、Compute、后处理等）无需改动 `ash`/Vulkan 代码即可实现，底座锁定以下 6 项公开原语与单轨硬件基线：

1. **任意画布与跨帧历史图**：支持自定义任意格式（含 MRT、Depth+Stencil、3D 纹理、Cubemap）、任意尺寸瞬态 Render Target，以及跨帧持久化的 History Buffer。
2. **一等公民 Graphics 与 Compute Pass**：Graphics Pass 全面开放 Depth、Stencil（硬件 8 位模板缓冲）、Blend、Cull 与 MRT 配置；Compute Pass 与 Graphics Pass 可在 `RenderGraph` 中任意混排。
3. **单轨 Vulkan 1.3 + Bindless + Lavapipe 基线**：强制要求 Vulkan 1.3 与 Descriptor Indexing（Bindless），所有贴图与自定义 SSBO 统一通过 `u32` 句柄访问并由底座负责安全延迟销毁；确保与 Linux Mesa Lavapipe 软光栅 100% 兼容，**不维护任何 Non-Bindless 回退分支**。
4. **灵活绘制原语**：支持按 `RenderLayerMask` 筛选的批量绘制、无顶点全屏三角形、Vertex Pulling、Instanced 与 Indirect 绘制。
5. **`RenderGraph` 单一事实源**：`RenderGraph` 唯一归属 `unbound-3d`，同时承担纯 CPU 确定性构图校验（拓扑排序、环检测、冲突读写、死 Pass 裁剪、`RenderDiagnosticsSnapshot`）与 GPU 自动 `Synchronization2` 屏障、图像布局转换及瞬态显存别名复用。
6. **Slang 工具链编译 + 纯 SPIR-V 运行时**：提供可选的 `unbound.*` Slang 公共模块（相机、灯光、蒙皮等），不强制填空式表面着色器模板；构建期与开发期热重载统一调用 `slangc` CLI 编译 `.slang -> .spv` 并导出反射元数据，运行时仅消费 SPIR-V（零 C++ `libslang` FFI 链接负担）。

### 3. 跨仓筛选、通用材质与多视口显存共享契约

- **`RenderLayerMask(u64)`**：挂在可渲染实例上的 64 位 CPU/场景级分组开关，语义完全由上层引擎/游戏定义，底层仅做高速位与过滤（`instance.mask & pass.filter != 0`），与显卡 8 位硬件 Stencil 缓冲无关。
- **`MaterialHandle(u32)` 与通用材质 SSBO**：底座允许上传任意 `#[repr(C)]` 材质字节块与 Bindless 贴图句柄；官方 `PbrMaterial` 仅为该机制之上的强类型封装，不享特权。
- **多视口显存共享与出口色彩契约**：同进程内多个视口（如主游戏视口、编辑器预览窗、小地图）共享同一 Vulkan 设备、Mesh 显存池、Bindless 贴图池与材质/骨骼 SSBO；每个 `Viewport3DHostController` 独立挂载自己的 `RenderStrategy` 与匹配尺寸的瞬态画布，最终出口统一遵守 [ADR-0001](./0001-architecture-and-render-contract.md) 的 `SrgbEncodedUnorm8` 契约，保证与 `unbound-ui` 零摩擦合成。

## 备选方案与否决理由

- **向 Agent 直接暴露裸 Vulkan**：同步屏障、布局转换与描述符样板极度消耗上下文且易触发隐式黑屏，违背 AI-First 工程效率目标。
- **单一写死的重度 URP 黑盒管线**：难以支撑未来风格化与混合延迟/前向需求，最终仍会逼迫业务层绕过框架修改 Vulkan。
- **细拆为 `rhi`/`graph`/`scene`/`pipelines` 7+ Crate**：过早切碎工作区会增加编译图深度与维护成本，当前 `5+1` 已足以通过编译器锁死平权边界。
- **运行时 FFI 链接 `libslang` / 维护 Non-Bindless 回退路径**：均会显著抬高跨平台分发与 CI 维护成本，收益远低于复杂度代价。

## 演进与影响

- 分两步落地：先在 `unbound-3d-render` 补齐 6 项原语与 `RenderGraph` 执行器（确保无头 Lavapipe 回归持续绿灯），再将现有 PBR 迁出至 `unbound-3d-pipelines` 验证零私有后门。
- 上游 `unbound-3d-core` / `unbound-3d-ui` 的纯 CPU 测试分区不受影响；现有 PBR 默认体验与 `apps/sandbox` 0-FPS 休眠契约保持兼容。

## R3 演进补充（2026-12-26）：同屏风格混搭、Slang 异步热重载与零回读中间 Pass 检视

在 `5+1` 拓扑与上述 6 项原语基础上，R3 进一步固化四项面向独立 3D LookDev 与编辑器共享迭代体验的底座契约（100% 沉淀于 `unbound-3d`，`unbound-engine` 仅做薄透传与 UI 挂载）：

1. **`RenderLayerMask` 与 `SurfaceShadingFlags` / `MaterialReceptionWeights` 正交分工**：
   - `RenderLayerMask(u64)` 负责 Pass 级实例分桶（经由 `MixedStyleLayerConfig` 配置 `prepass_mask`、`shadow_caster_mask`、`pbr_mask`、`toon_mask`、`outline_mask`）；
   - `SurfaceShadingFlags(u32)` 与 `MaterialReceptionWeights { shadow, ao, fog }` 负责材质级受光开关与权重调制（如卡通脸部 `TOON_FACE` 与服饰 `TOON_CLOTH`），不膨胀 96B `GpuInstanceData`。
2. **零 Pass 重复的 `MixedStyleStrategy`**：
   - 全帧仅执行 1 次 Depth-Normal Prepass、1 次 CSM 阴影、1 次 GTAO、1 次 Sky/Fog 与 1 次 Bloom/Tonemap；PBR 与 Toon 在共享 `hdr_color` 与 Reverse-Z `prepass_depth`（`DepthState::REVERSE_Z_READ_ONLY`）上分层着色并执行 `hdr_toon_outline` 反面外扩描边，实现写实几何与卡通描边精确互遮。
3. **无 OS Watcher 强绑的 Slang 异步依赖图热重载**：
   - `unbound-3d-render` 维护 `.slang` 的 `import` / `#include` 依赖图，通过后台线程异步调用 `slangc` 增量编译受影响的入口着色器，并在反射布局兼容时原子切换 `vk::Pipeline`（编译或布局失败自动保留上一版有效 PSO）；
   - `Viewport3DHostController` 暴露显式 `notify_shader_paths_changed` / `poll_shader_hot_reload` / `shader_reload_status`，由独立应用或 `unbound-engine-assets::ReloadDebounceQueue` 外部喂入变更路径。
4. **`PassInspectionTarget` 零回读实时检视与底座调试面板复用**：
   - `RenderGraph` 在存在活跃 `PassInspectionTarget` 时自动延长目标 Transient Canvas 生命周期并注入内部 `debug_inspect_blit` 全屏可视化 Pass（按 `PassChannelRemap` 直出 `SrgbEncodedUnorm8`），避免实时回读 Staging Buffer 拖垮帧率；
   - `unbound-3d-ui::Viewport3DDebugInspectorPanel` 提供通用的中间缓冲下拉、抓图按钮、分层开关与热重载诊断徽章，`apps/sandbox` 与 `unbound-engine-inspector` 直接复用同一套实现。

