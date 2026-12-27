---
id: 2026-12-27-r8-w1c-visibility-buffer-cluster-cull
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 在 unbound-3d-pipelines 新增 Compute 驱动 Meshlet 簇剔除、R32G32_UINT Visibility Buffer 写入与 Set-0 Bindless 延迟着色 Pass Part（零 VK_EXT_mesh_shader 依赖，兼容 Lavapipe + VVL Sync2）。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-pipelines --test visibility_buffer_lavapipe
---

## 变更摘要

- **新增 4 个风格中立 Slang 着色器并预编译内嵌至 `crates/unbound-3d-pipelines/src/passes/visibility_buffer_spv.rs`**：
  - `crates/unbound-3d-pipelines/shaders/cluster_cull.comp.slang`：消费 `unbound_3d_core::meshlet` 的 `GpuMeshletDesc` 与 `GpuMeshletBounds`，在世界空间执行 6 平面视锥剔除与背面法线锥剔除，原子输出 `VkDrawIndexedIndirectCommand`、可见簇元数据与 `GpuClusterCullCounters`（供 `vkCmdDrawIndexedIndirectCount` 直接消费）。
  - `crates/unbound-3d-pipelines/shaders/visbuf_write.vert.slang` 与 `visbuf_write.frag.slang`：基于 `SV_StartInstanceLocation` 与 Set-0 Bindless 顶点拉取（`SV_VertexID` 解包 `local_tri << 25 | vertex_index`，零 `geometryShader` 特性依赖），将 `instance_id` / `cluster_id` / `primitive_id` / `material_slot` 紧凑编码写入 `vk::Format::R32G32_UINT` Visibility Buffer。
  - `crates/unbound-3d-pipelines/shaders/visbuf_shade.comp.slang`：读取 `R32G32_UINT` Visibility Buffer，按 Set-0 Bindless 几何与材质缓冲重建三角形顶点、执行透视校正重心插值并输出着色结果至 HDR 目标（`R16G16B16A16_SFLOAT`）。
- **新增 Pass Part（`crates/unbound-3d-pipelines/src/passes/visibility_buffer.rs` 与 `mod.rs` 重导出）**：
  - 提供 `ClusterCullPart`、`VisibilityBufferPart`、`VisibilityBufferConfig`、`VisibilityBufferBindings`、`VisibilityBufferOutputs` 及显式幂等 `destroy`。
  - 提供 `pack_meshlet_draw_indices`、`extract_frustum_planes_from_view_proj`、`pack_visbuf_id`、`unpack_visbuf_id` 等 CPU 辅助函数与 16B 对齐 GPU POD 结构体。
  - 全程采用 Vulkan 1.3 Dynamic Rendering、Set-0 Bindless 描述符与 Synchronization2 屏障，零 `VK_EXT_mesh_shader` 依赖。
- **新增端到端 Lavapipe + VVL 回归测试（`crates/unbound-3d-pipelines/tests/visibility_buffer_lavapipe.rs`）**：
  - 串联 `build_meshlets` → `cluster_cull`（验证视锥外簇与背向簇分别剔除、可见簇存活）→ `visbuf_write`（验证非零 `R32G32_UINT` ID 编解码）→ `visbuf_shade`（验证跨材质 Bindless 延迟着色），全程 `UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1` 0 VVL Error。

## 迁移步骤

1. 本次变更为纯增量 Pass Part，不影响既有 `unbound-3d-pipelines` 管线与调用方。
2. 需接入 Meshlet Visibility Buffer 的渲染策略可调用 `unbound_3d_core::build_meshlets` 构建簇数据，使用 `pack_meshlet_draw_indices` 打包索引，并通过 `VisibilityBufferPart::create` 与 `record_full_pipeline` 录制三阶段管线；退出或重建时显式调用 `VisibilityBufferPart::destroy`。
