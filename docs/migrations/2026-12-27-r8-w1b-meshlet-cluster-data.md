---
id: 2026-12-27-r8-w1b-meshlet-cluster-data
kind: new-system
crates:
  - unbound-3d-core
summary: 在 unbound-3d-core 新增纯 CPU 确定性 Meshlet 切分器（meshlet 模块）、Ritter 包围球与背面法线锥预计算以及 16B 对齐 GPU POD 簇数据结构（GpuMeshletDesc / GpuMeshletBounds）。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-core --all-targets -- -D warnings
  - cargo test -p unbound-3d-core --all-targets
---

## 变更摘要

- **新增 `unbound_3d_core::meshlet`（`crates/unbound-3d-core/src/meshlet.rs`）**：
  - 定义 `MeshletBuildConfig`（默认 `max_vertices: 64`、`max_triangles: 124`，内置 `3..=256` 顶点上限与 `1..=512` 三角形上限显式校验）及错误类型 `MeshletBuildError`。
  - 定义 16B 对齐 `#[repr(C)]` `bytemuck::Pod`/`Zeroable` GPU 结构体：
    - `GpuMeshletDesc`（16B：`vertex_offset`、`triangle_offset`、`vertex_count`、`triangle_count`）；
    - `GpuMeshletBounds`（32B：`center`、`radius`、`cone_axis`、`cone_cutoff`，附带 `bounding_sphere()`、`is_cone_degenerate()` 与 `is_backface_culled(camera_position)` 辅助方法）。
  - 定义 `MeshletBuildOutput`（`meshlets`、`bounds`、`vertex_indices`、`primitive_indices`、`deterministic_hash`）与确定性切分入口 `build_meshlets(&MeshData, MeshletBuildConfig)`：
    - 全程使用 CSR 邻接表与确定性索引数组，零非确定性哈希表迭代，并输出基于 `canonical_f32_bits` 与小端字节序列的 64 位 FNV-1a `deterministic_hash`；
    - 为每个簇计算保守 Ritter 包围球与背面法线锥（半角 $\ge 90^\circ$ 或零法线簇安全回退至 `cone_axis = [0.0, 0.0, 0.0]`、`cone_cutoff = 1.0`）。
- **顶层重导出（`crates/unbound-3d-core/src/lib.rs`）**：
  - 新增 `pub mod meshlet;` 及核心配置、错误、GPU POD 类型、常量与 `build_meshlets` 重导出。
- **新增集成测试（`crates/unbound-3d-core/tests/meshlet_builder.rs`）**：
  - 覆盖 16B 对齐与 `bytemuck` 字节往返、参数边界校验、空网格与单三角形、大网格硬上限与全三角形无损重建、包围球覆盖校验、闭合网格退化法线锥回退、曲面法线锥前后向与掠射剔除判定、重复构建字节级确定性哈希一致以及非法输入显式报错。

## 迁移步骤

1. 本次变更为纯增量新模块，不影响既有 `unbound-3d-core` API 或下游渲染管线。
2. 后续 R8 GPU 驱动 Meshlet 剔除与绘制管线可直接调用 `unbound_3d_core::build_meshlets(&mesh, MeshletBuildConfig::default())`，并将 `output.meshlets`、`output.bounds`、`output.vertex_indices` 与 `output.primitive_indices` 上传至 GPU 缓冲。
