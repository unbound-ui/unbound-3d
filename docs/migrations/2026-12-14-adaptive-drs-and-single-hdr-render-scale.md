---
id: 2026-12-14-adaptive-drs-and-single-hdr-render-scale
kind: breaking
crates:
  - unbound-3d-host
  - unbound-3d-ui
adrs:
  - ADR-0002
summary: 确立内部 HDR 单一缩放真相源并移除 Viewport3DState::sync_render_scale_to_context，引入稳帧自适应 DRS 状态机。
verification:
  - cargo check --workspace
  - cargo nextest run -p unbound-3d-host -p unbound-3d-ui
---

## 变更摘要

- `unbound-3d-host`：`Viewport3DHostController::set_render_scale(None)` 默认使用 `1.0`，不再回退读取宿主 `ViewportRenderPassDesc::render_scale`，彻底消除宿主离屏目标与内部 HDR 目标双重降采样导致的拖拽模糊。
- `unbound-3d-ui`：移除 `Viewport3DState::sync_render_scale_to_context(&self, ctx: &mut AppContext)`；新增 `AdaptiveResolutionConfig`、`Viewport3DState::base_render_scale`、`with_base_render_scale`、`set_base_render_scale` 与 `record_frame_timing(frame_ms, budget_ms, is_idle)` 驱动稳帧自适应动态分辨率缩放（DRS）。

## 迁移步骤

### Before

```rust
// 旧用法：把降采样同步到宿主 AppContext，导致宿主与内部 HDR 双重缩放
viewport_state.sync_render_scale_to_context(ctx);
```

### After

```rust
// 新用法：宿主离屏目标保持 1.0，由内部 HDR 作为单一缩放真相源
host_controller.set_render_scale(Some(viewport_state.effective_render_scale()));

// 帧结束时向 DRS 状态机汇报帧耗时以在连续渲染超预算时平滑降档、静止后自动回满
viewport_state.record_frame_timing(frame_ms, budget_ms, !viewport_state.is_animating());
```

## 验证要点

- 全局检索并移除所有 `sync_render_scale_to_context` 调用点。
- 运行 `cargo check --workspace` 与 `cargo nextest run -p unbound-3d-host -p unbound-3d-ui`，确认离屏桥接与 DRS 状态机测试全绿。
