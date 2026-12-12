# unbound-3d 术语表

记录本仓库核心领域术语与不变量定义。

- **Aabb**：三维轴对齐包围盒（Axis-Aligned Bounding Box），由有限角点 `min` 与 `max` 定义，满足 `min[i] <= max[i]`，用于相机聚焦、透明子网格距离排序与包围盒框线绘制。
- **DebugShadingMode**：引擎调试与预览着色模式，覆盖 11 种诊断着色（`SolidLit`、`Wireframe`、`Normals`、`PointCloud`、`Faceted`、`SolidWithWireframe`、`UvChecker`、`Tangent`、`VertexColor`、`Depth`、`Overdraw`）及单槽 `MatCap` 兼容模式。
- **EnvironmentSource**：基于图像的光照（IBL）环境来源抽象；v1.0 默认提供内置 `ProceduralStudio` 程序化棚拍环境，并在 `ExternalCubemap` 变体预留外部环境贴图注入扩展口。
- **FrameVertexUpdate**：面向 `vbo_ring` 的逐帧动画顶点热更新载荷，允许仅刷新位置、法线与切线缓冲而无需重建索引缓冲（IBO）。
- **ORM**：统一线性材质通道打包约定，单张线性 RGBA 贴图中 `R = Ambient Occlusion`、`G = Roughness`、`B = Metallic`。
- **PbrVertex**：严格 64 字节对齐的 `#[repr(C)]` 标准 PBR 顶点格式，包含 `position: [f32; 3]`、`normal: [f32; 3]`、`tangent: [f32; 4]`（`w` 编码副切线手性 `+1.0`/`-1.0`）、`uv0: [f32; 2]`、`color: [f32; 3]` 与对齐填充字 `pad: f32`。
- **RenderQualityTier**：引擎画质档位枚举，包含 `Preview`（无阴影、1x、0.75 缩放）、`Studio`（默认，1024² 主光 PCF 阴影、4x MSAA）与 `Ultra`（2048² 主光 PCF 阴影、4x MSAA）。
- **SimpleMeshUpload**：单网格零材质快速上传路径，接收基础位置、法线与索引并在缺少切线或材质时自动补齐单位正交切线与默认 `PbrMaterial`。
- **SrgbEncodedUnorm8**：v1.0 默认离屏合成色彩契约：渲染内核在线性 HDR 空间完成光照，经 ACES Filmic Tonemap 与 `linear_to_srgb` 输出至宿主 `R8G8B8A8_UNORM` 目标，与主 UI 着色器默认单次 `srgb_to_linear` 及 RGBA8 回读严格闭环。
- **vbo_ring**：多帧环形顶点缓冲机制，按宿主帧槽与已完成世代（`completed_generation`）轮转写入逐帧动画顶点数据，避免在 GPU 仍在读取旧帧时覆写缓冲或重复分配显存。
