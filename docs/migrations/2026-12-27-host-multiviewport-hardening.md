---
id: 2026-12-27-host-multiviewport-hardening
kind: new-system
crates:
  - unbound-3d-host
summary: 加固 unbound-3d-host 多视口（Primary / Secondary / Preview）单主视口路由与共享世界状态隔离、历史帧与尺寸边界保护，以及 Slang/管线热重载失败时的优雅回退状态机。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-host --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-host
---

## 变更摘要

- **`SharedWorldStatePool` 单主视口与发布者隔离加固**：
  - 强制同一 `(device_raw, scene_domain_id)` 域内至多存在一个 `Primary` 视口：新 `Primary` 注册或旧 `Primary` 主动降级为 `Secondary` / `Preview` 时自动降级旧主视口、清理陈旧外部画布绑定并递增 `invalidation_count`。
  - 新增 `ExternalCanvasBinding::is_valid_handle_set`、`SharedWorldStatePool::replace_publisher_canvases` 与 `SharedWorldStatePool::invalidate_publisher`，在 `resolve_plan_external_bindings` 中校验非空 Vulkan 句柄与 `vk::Format` 一致性，杜绝跨视口悬空句柄或格式错配采样。
- **`Viewport3DHostController` / `Unbound3DViewportPass` 生命周期与历史帧隔离**：
  - 引入 `routing_revision` 与 `scene_reset_revision`，避免 `pre_render` 每帧重复以旧角色覆盖已晋升或降级的有效角色；在尺寸变更、`render_scale` 变更、策略切换、场景域/角色切换及 `reset_scene_state` 时显式失效执行器历史帧并重置每视口 `prev_view_proj`。
  - 为 `pre_render`、`record_pass`、`CustomStrategyRunner::execute_plan` 及 `ViewportTransientCanvases::sync_plan` 补充零尺寸与超上限尺寸（`MAX_HOST_VIEWPORT_DIMENSION`）边界保护，并在主视口失败或切换策略时立即失效共享世界状态绑定。
- **`CustomStrategyRunner` 热重载状态机优雅回退**：
  - 按 `(cache_key, layout_key)` 联合追踪活跃管线，策略切换时重置活跃管线表；当热重载着色器出现 SPIR-V 损坏、反射布局非法、阶段不匹配或冷启动覆写失败时，统一保留上一可用 PSO（或回落基础管线）并汇总诊断告警，避免整帧中断。
  - 新增 `Viewport3DHostController::active_shader_override` 与 `active_shader_override_count` 查询接口，并在重新挂载热重载器时清理旧覆写缓存。
- **回归测试补强**：
  - 强化 `r5_multi_viewport_routing_lavapipe` 杜绝 `UNBOUND_TEST_GPU=cpu` 下的静默跳过，新增三角色隔离与主视口故障切换、尺寸边界保护、热重载失败回退与恢复的 Lavapipe 零 VVL 回归测试。

## 迁移步骤

1. 既有 `Viewport3DHostController`、`SharedWorldStatePool` 与 `CustomStrategyRunner` 调用方完全向后兼容，无需改动既有代码。
2. 如需在多视口中精准失效或替换单个主视口发布的外部画布，可调用新增的 `SharedWorldStatePool::replace_publisher_canvases` 与 `invalidate_publisher`。
3. 如需在宿主 UI 中检查当前生效的热重载着色器覆写，可调用 `Viewport3DHostController::active_shader_override` 或 `active_shader_override_count`。
