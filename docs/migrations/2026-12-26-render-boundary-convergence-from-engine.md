---
id: 2026-12-26-render-boundary-convergence-from-engine
kind: new-system
crates:
  - unbound-3d-core
  - unbound-3d-render
  - unbound-3d-pipelines
adrs:
  - ADR-0003
summary: 完成 `unbound-3d` 与 `unbound-engine` 渲染边界收敛，将 9 个零 ECS 依赖的通用 3D 算法与调试工具统一沉淀至 `unbound-3d-core`、`unbound-3d-render` 与 `unbound-3d-pipelines`，作为 R1 路线图（#192）前置基线。
verification:
  - cargo check --workspace --all-targets
  - cargo clippy --workspace --all-targets -- -D warnings
  - cargo nextest run --workspace
---

## 变更摘要

- **`unbound-3d-core`**：
  - `math` 新增 `canonical_f32_bits` 确定性浮点比特规范化函数；
  - `material` 新增 `linear_channel_to_srgb`、`linear_to_srgb`、`sanitize_linear_color` 线性色彩与 sRGB 转换工具；
  - `geometry` 新增 9 个程序化 PBR 几何原语生成器与向量工具（`safe_normalize`、`compute_tangent`、`append_oriented_box`、`append_aligned_prism`、`append_octahedron`、`append_pyramid`、`append_cylinder`、`append_ring`、`append_ground_quad`）；
  - `culling` 统一合并 `ViewFrustumPlanes`（别名 `FrustumPlanes`），与既有 `Frustum` 共享平面索引常量并提供 `to_frustum()` 互操作；
  - 新增 `lod` 模块（`LodHysteresisSelector` 防闪烁滞回 LOD 选择器）。
- **`unbound-3d-render`**：
  - 新增 `batching` 模块（`RenderBatchPipeline`、`DrawSortKey`、`RenderPassBucket`、`RenderableInstanceInput`、`SortedDrawItem`、`InstancedDrawBatch`、`BatchPipelineStats`、`MAX_LOD_LEVELS`），统一采用 64 位 `RenderLayerMask`；
  - 新增 `debug_draw` 模块（`DebugWireframeQueue`、`DEFAULT_DEBUG_LAYER`），基于 64 位 `RenderLayerMask` 与 `LineVertex`；
  - 新增 `offscreen_qa` 模块（`OffscreenQaError`、`RgbaFrameBuffer`、`KeyframeSampleContract`、`FrameDiffConfig`、`FrameDiffReport`、`compare_rgba_frames`、`render_wireframe_reference_frame`、`render_debug_queue_reference_frame`）。
- **`unbound-3d-pipelines`**：
  - 新增 `light_culling` 模块（`LightCullingPipeline`、`LightCullingConfig`、`LightInput`、`LightKind`、`CulledLight`、`LightCullingStats`）；
  - 新增 `shadow_cascades` 模块（`CsmCascadeSet`、`CsmConfig`、`CsmCameraInput`、`ShadowCascade`、`compute_practical_splits`、`MAX_SHADOW_CASCADES`），并与 `passes::csm_shadow::compute_csm_cascades` 共享单一 PSSM 分割实现。

## 迁移步骤

### Before

```rust
// 通用 3D 算法分散在下游引擎仓 `unbound-engine-render` 中重复维护
use unbound_engine_render::{
    CsmCascadeSet, DebugWireframeQueue, LightCullingPipeline, LodHysteresisSelector,
    RenderBatchPipeline, ViewFrustumPlanes,
};
```

### After

```rust
// 直接从独立 3D 底座 `unbound-3d` 对应分层 crate 消费单一真源
use unbound_3d_core::{
    LodHysteresisSelector, ViewFrustumPlanes, append_oriented_box, linear_to_srgb,
};
use unbound_3d_pipelines::{CsmCascadeSet, LightCullingPipeline};
use unbound_3d_render::{DebugWireframeQueue, RenderBatchPipeline, compare_rgba_frames};
```

## 验证要点

- 运行 `cargo clippy --workspace --all-targets -- -D warnings` 确认零告警。
- 运行 `cargo nextest run --workspace` 验证核心数学、剔除、合批、调试线框、离屏 QA、光源裁剪与 CSM 级联阴影测试全量通过。
