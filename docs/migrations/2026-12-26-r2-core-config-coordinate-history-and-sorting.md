---
id: 2026-12-26-r2-core-config-coordinate-history-and-sorting
kind: new-system
crates:
  - unbound-3d-core
  - unbound-3d-render
  - unbound-3d-host
adrs:
  - ADR-0003
summary: 冻结 R2 核心配置（GTAO/HeightFog/AA 与 PbrMaterial 折射字段）、正高度 Vulkan 视口与 Reverse-Z 坐标历史契约（mv = curr_uv - prev_uv，对齐 #223 TAA）及三队列确定性排序原语（#209）。
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - cargo test --workspace
---

# 迁移台账：冻结 R2 核心配置、坐标历史契约与三队列排序原语（#209）

- **日期**：2026-12-26
- **关联工单**：`unbound-ui/unbound-3d#209`（父 Spec `#193`，总 Goal `#197`，R4 TAA 对齐 `#223`）
- **影响范围**：`unbound-3d-core`、`unbound-3d-render`、`unbound-3d-host`（仅 `StrategyFrameInput` 字面量编译兼容）

## 1. 核心配置与材质折射字段（`unbound-3d-core`）

| 变更项 | 新增/修改内容 | 向后兼容性 |
| --- | --- | --- |
| `GtaoConfig` | 新增 GTAO 配置（`enabled`、`radius`、`intensity`、`falloff_start`、`falloff_end`、`slice_count`、`steps_per_slice`、`bilateral_sharpness`、`half_resolution`），提供 `is_valid()` / `sanitized()` 与 `#[serde(default)]` | 纯增量导出，零 `unbound-engine` 依赖 |
| `HeightFogConfig` | 新增指数高度雾配置（`enabled`、`density`、`height_falloff`、`base_height`、`color`、`inscatter_color`、`inscatter_exponent`、`start_distance`、`max_opacity`），提供 `is_valid()` / `sanitized()` | 纯增量导出 |
| `AntiAliasingMode` / `AntiAliasingConfig` | 新增 `Off` / `Fxaa` / `Smaa` 模式与配置（`fxaa_subpixel_quality`、`fxaa_edge_threshold`、`fxaa_edge_threshold_min`、`smaa_edge_threshold`），提供 `is_valid()` / `sanitized()` | 纯增量导出 |
| `PbrMaterial` | 新增 `transmission`（默认 `0.0`）、`ior`（默认 `1.5`）、`thickness`（默认 `0.0`）折射字段及 builder/clamp/sanitized 逻辑，补齐 `Serialize` / `Deserialize` 与 `#[serde(default)]` | 旧版 JSON 缺省折射字段自动回退默认值 |

## 2. 正高度视口、Reverse-Z 与跨阶段 Motion Vector 契约（`unbound-3d-render`）

- **正高度 Vulkan 视口**：底座固定使用 `x = 0, y = 0, width = +w, height = +h`，`ndc_to_uv(ndc) = ndc * 0.5 + 0.5`、`uv_to_ndc(uv) = uv * 2.0 - 1.0`（无额外 Y 翻转）。已修正 `math.rs` 中过时的负视口高度注释。
- **CPU / Slang 双侧同构原语**：`math.rs` 与 `shaders/modules/unbound/camera.slang` 同步导出：
  - `ndc_to_uv` / `uv_to_ndc`
  - `reconstruct_world_pos` / `reconstruct_view_pos`（Reverse-Z：`near = 1.0, far = 0.0`）
  - `world_to_view_normal`
  - `compute_motion_vector_from_clip` / `compute_motion_vector`
- **跨阶段硬对齐（#223 TAA）**：`compute_motion_vector` 统一采用 **`mv = curr_uv - prev_uv`**（即 `prev_uv = curr_uv - mv`），均基于未抖动 `unjittered_curr_vp` 与 `unjittered_prev_vp`；无历史矩阵或退化 `w` 安全回退为零速度 `[0.0, 0.0]`。

## 3. 历史帧契约与三队列排序原语（`unbound-3d-render`）

- **`StrategyFrameInput`**：新增 `prev_view_proj: Option<[[f32; 4]; 4]>`、`jitter_ndc: [f32; 2]`、`prev_jitter_ndc: [f32; 2]`（均带 `#[serde(default)]`），首帧安全回退 `None` / `[0.0, 0.0]`。
- **`SceneInstance`**：新增 `prev_model_matrix: Option<[[f32; 4]; 4]>` 与 `pass_bucket: RenderPassBucket`（均带 `#[serde(default)]`），提供 `effective_prev_model_mat4()` 首帧/非有限值安全回退。
- **三队列排序原语**：
  - 保留 `DrawPrimitive::FilteredInstances { layer_mask, material_override }` 100% 源码向后兼容；
  - 新增 `DrawSortMode::{BatchCoherent, FrontToBack, BackToFront}` 与 `DrawPrimitive::FilteredSortedInstances`；
  - 新增 `SortedInstanceMetadata`、`DrawResourceResolver::filtered_instance_metadata`、`SimpleDrawResourceTable::set_scene_instances` 及 `filter_and_sort_instances`（接入 `batching::DrawSortKey`），支持 `Opaque` / `AlphaTest` / `Transparent` 分桶与确定性深度排序。
