---
id: 2026-12-25-gpu-skinning-and-bounds-mode
kind: new-system
crates:
  - unbound-3d-core
  - unbound-3d-render
  - unbound-3d-host
adrs: []
summary: 新增分离式 GPU 蒙皮顶点流、48B Mat3x4 全局环形 SSBO 骨骼池与 BoundsMode 三态剔除契约。
verification:
  - cargo nextest run -p unbound-3d-core -p unbound-3d-render -p unbound-3d-host
---

## 变更摘要

- `unbound-3d-core` 新增 `SkinVertex`（24B，Binding 1：`JOINTS_0: [u16; 4]` + `WEIGHTS_0: [f32; 4]`）、`Mat3x4`（48B `std430` 16B 对齐 3×4 行主序仿射矩阵）与 `BoundsMode::{ConservativeStatic, PerJointUnion, Disabled}` 三态剔除契约；`MeshData` 新增可选字段 `skin_vertices: Option<Vec<SkinVertex>>`（`MeshData::new` 默认为 `None`，未蒙皮静态网格零额外分配）。
- `unbound-3d-render` 新增每帧环形全局 SSBO 骨骼矩阵池 `SkinningPalettePool`（Set 0 Binding 5）与 `pbr_skinned.vert.slang` / `shadow_skinned.vert.slang` 蒙皮着色器变体；`SceneInstance` 新增 `skin_palette_offset: Option<u32>` 与 `bounds_mode: BoundsMode`（均提供向后兼容默认值）；`PbrRenderer` 与 `HeadlessRenderer` 新增 `set_skin_matrices` / `clear_skin_matrices`。
- `unbound-3d-host` 的 `Viewport3DHostController` 新增 `set_skin_matrices` / `clear_skin_matrices` 并接入 CPU 影子状态与 `DeviceLost` 重放。

## 迁移步骤

1. 使用 `MeshData::new(...)` 或 `SceneInstance::new(...)` 构造的既有代码无需改动，默认走零额外分配的静态网格路径与 `BoundsMode::ConservativeStatic { padding: 0.0 }`。
2. 若下游通过结构体字面量直接构造 `MeshData { .. }` 或 `SceneInstance { .. }`，请补充 `skin_vertices: None` 与 `skin_palette_offset: None, bounds_mode: BoundsMode::default()`，或改用构造器与 builder 方法。
3. 启用 GPU 蒙皮时，通过 `MeshData::with_skin_vertices(...)` 上传蒙皮流，调用 `set_skin_matrices(...)` 上传全局 `Mat3x4` 骨骼池，并在实例上配置 `with_skin_palette_offset(Some(offset))` 与 `with_bounds_mode(...)`。
