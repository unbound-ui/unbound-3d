# unbound-3d 术语表

记录本仓库核心领域术语与不变量定义。

- **Aabb**：三维轴对齐包围盒（Axis-Aligned Bounding Box），由有限角点 `min` 与 `max` 定义，满足 `min[i] <= max[i]`，用于相机聚焦、透明子网格距离排序与包围盒框线绘制。
- **DebugShadingMode**：引擎调试与预览着色模式，覆盖 11 种诊断着色（`SolidLit`、`Wireframe`、`Normals`、`PointCloud`、`Faceted`、`SolidWithWireframe`、`UvChecker`、`Tangent`、`VertexColor`、`Depth`、`Overdraw`）及单槽 `MatCap` 兼容模式，共 12 种完整模式。
- **EnvironmentSource**：基于图像的光照（IBL）环境来源抽象；v1.0 默认提供内置 `ProceduralStudio` 程序化棚拍环境，并在 `ExternalCubemap` 变体预留外部环境贴图注入扩展口。
- **FrameVertexUpdate**：面向 `vbo_ring` 的逐帧动画顶点热更新载荷，允许仅刷新位置、法线与切线缓冲而无需重建索引缓冲（IBO）。
- **MaterialHandle**：指向全局材质 SSBO 中通用 `#[repr(C)]` 材质载荷与 Bindless 贴图编号的 `u32` 句柄；官方 `PbrMaterial` 与外部自定义风格化材质均通过该机制平等传递数据。
- **MaterialReceptionWeights**：材质级共享光照与屏幕空间效果接收权重（`shadow: f32`、`ao: f32`、`fog: f32`，各分量范围 `[0.0, 1.0]`），用于同屏混搭时在不拆分 Pass、不膨胀 96B `GpuInstanceData` 的前提下精细调制单个材质对共享 CSM、GTAO 与高度雾的受光比例（例如卡通角色脸部 `TOON_FACE = (0.0, 0.0, 1.0)` 保持通透，服饰 `TOON_CLOTH = (0.7, 0.25, 1.0)` 保留接触层次）。
- **MixedStyleStrategy**：位于 `unbound-3d-pipelines` 的写实 PBR + 卡通 Toon 同屏分层混搭 `RenderStrategy` 实现（`msaa_samples = 1`），在单帧 `RenderGraph` 内以零 Pass 重复拓扑复用单次 Depth-Normal Prepass、CSM 阴影、GTAO、Sky/Fog 与 Bloom/Tonemap，并按 `MixedStyleLayerConfig` 在共享 HDR 颜色与 Reverse-Z 深度画布上分层执行 `hdr_pbr_opaque`、`hdr_toon_opaque` 与 `hdr_toon_outline`。
- **OrbitCamera**：位于 `unbound-3d-core` 的纯 CPU 轨道相机单一事实源，维护目标焦点、偏航/俯仰角、视距、投影模式（透视/正交）、视野角与世界坐标系上轴约定，并通过 `to_camera_state` 输出供渲染内核消费的只读快照。
- **ORM**：统一线性材质通道打包约定，单张线性 RGBA 贴图中 `R = Ambient Occlusion`、`G = Roughness`、`B = Metallic`。
- **PassInspectionTarget**：面向 `RenderGraph` 零回读实时中间缓冲检视与离线抓图的统一目标契约，绑定源 Pass、Transient/History Canvas 名称、数组层索引与 `PassChannelRemap`（`Rgb` / `Alpha` / `LinearDepth` / `WorldNormal` / `ShadowCascade` / `AoGrayscale` / `HdrFalseColor`），由 `RenderGraph` 自动延长目标画布生命周期并注入内部 `debug_inspect_blit` 直出视口。
- **PbrVertex**：严格 64 字节对齐的 `#[repr(C)]` 标准 PBR 顶点格式，包含 `position: [f32; 3]`、`normal: [f32; 3]`、`tangent: [f32; 4]`（`w` 编码副切线手性 `+1.0`/`-1.0`）、`uv0: [f32; 2]`、`color: [f32; 3]` 与对齐填充字 `pad: f32`。
- **RenderGraph**：`unbound-3d` 唯一归属的声明式帧图系统，统一负责纯 CPU 依赖/环路/冲突校验与 GPU 端自动 `Synchronization2` 同步屏障、图像布局转换及瞬态显存别名复用。_避免使用_：`HeadlessFrameGraph`、`FrameGraph`
- **RenderLayerMask**：挂在可渲染实例上的 64 位（`u64`）CPU/场景级分组位掩码，用于按 Pass 过滤绘制对象（如区分场景、角色、描边目标等），与显卡 8 位硬件模板缓冲（Stencil Buffer）完全独立。_避免使用_：`RenderMask`、`StencilMask`
- **RenderQualityTier**：引擎画质档位枚举，包含 `Preview`（无阴影、1x、0.75 缩放）、`Studio`（默认，1024² 主光 PCF 阴影、4x MSAA）与 `Ultra`（2048² 主光 PCF 阴影、4x MSAA）。
- **RenderStrategy**：定义一整帧多 Pass 渲染流程的可替换策略（如官方 `DefaultPbrStrategy` 或业务自定义风格化方案），通过 `unbound-3d-render` 公开原语编排并按视口独立挂载。_避免使用_：裸称 `Pipeline`、`RenderPipeline`
- **ShaderPipeline**：单个 Pass 内编译后的 GPU 着色器与管线状态对象（分 Graphics 与 Compute PSO，含 Depth/Stencil/Blend/Cull 配置）。_避免使用_：与整帧方案 `RenderStrategy` 混称 `Pipeline`
- **SimpleMeshUpload**：单网格零材质快速上传路径，接收基础位置、法线与索引并在缺少切线或材质时自动补齐单位正交切线与默认 `PbrMaterial`。
- **SrgbEncodedUnorm8**：v1.0 默认离屏合成色彩契约：渲染内核在线性 HDR 空间完成光照，经 ACES Filmic Tonemap 与 `linear_to_srgb` 输出至宿主 `R8G8B8A8_UNORM` 目标，与主 UI 着色器默认单次 `srgb_to_linear` 及 RGBA8 回读严格闭环。
- **SurfaceShadingFlags**：位于 `unbound-3d-core` 的 32 位（`u32`）材质级着色特性开关位掩码（`RECEIVE_SHADOWS`、`RECEIVE_AO`、`RECEIVE_FOG`、`RECEIVE_IBL`、`RECEIVE_LOCAL_LIGHTS`、`CAST_OUTLINE`），与 Pass 级 64 位 `RenderLayerMask` 正交分工，允许同屏混搭材质按需开启或屏蔽共享渲染通道，且不增加顶点实例缓冲带宽。
- **UpAxis**：世界坐标系竖直上轴约定（`YUp` 或 `ZUp`），由 `unbound-3d-core` 统一定义，决定轨道相机极轴、地面网格所在平面以及六向预设视角的方位映射。
- **vbo_ring**：多帧环形顶点缓冲机制，按宿主帧槽与已完成世代（`completed_generation`）轮转写入逐帧动画顶点数据，避免在 GPU 仍在读取旧帧时覆写缓冲或重复分配显存。
- **Viewport3DController**：`unbound-3d-ui` 提供的通用事件控制器，消费宿主通用指针、滚轮、按键与节拍事件，驱动轨道/平移/缩放、方向球六向视角切换、工具栏动作、统计叠层折叠与标准快捷键，不依赖任何领域硬编码宿主事件。
- **Viewport3DDisplaySettings**：3D 视口辅助视觉与调试显示配置，涵盖清屏背景色、世界地面网格显隐与高程、AABB 框线叠加、线框颜色/不透明度、单槽 `MatCap` 绑定及可选 PBR 粗糙度/金属度调试覆盖。
- **Viewport3DNavigationPreset**：3D 视口鼠标与修饰键导航习惯预设（`Standard`、`Blender`、`Maya`），决定轨道旋转、视图平面平移与滚轮缩放的输入绑定方式，可独立于主视口容器复用。
- **Viewport3DState**：单个 3D 视口的纯 CPU 权威交互状态机，统一持有 `OrbitCamera`、场景包围盒、12 种 `DebugShadingMode`、`LightingConfig`、`Viewport3DDisplaySettings`、导航配置、自动旋转（Turntable）、视角平滑过渡与惯性阻尼，静止态支持宿主 0-FPS 休眠，并可通过可选 `host-bridge` 无损同步至 `Viewport3DHostController`。
