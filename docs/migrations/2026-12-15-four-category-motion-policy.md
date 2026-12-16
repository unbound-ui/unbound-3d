---
id: 2026-12-15-four-category-motion-policy
kind: breaking
crates:
  - unbound-3d-ui
adrs:
  - ADR-0002
summary: Viewport3DState 由布尔 reduced_motion 升级为四分类 MotionPolicy，同步更新 set_motion_policy 与 tick 签名。
verification:
  - cargo check --workspace
  - cargo nextest run -p unbound-3d-ui
---

## 变更摘要

- `unbound-3d-ui` 适配 `unbound-ui` 四分类动效策略并重导出 `MotionPolicy`、`MotionCategory` 与 `CategoryMotionPolicy`。
- `Viewport3DState` 移除 `pub reduced_motion: bool` 与 `set_reduced_motion(bool)`，替换为 `pub motion_policy: MotionPolicy` 与 `set_motion_policy(MotionPolicy)`。
- `Viewport3DState::tick(&mut self, dt_secs: f32, policy: MotionPolicy) -> bool` 参数由 `bool` 改为 `MotionPolicy`，按类别分别控制预设视角过渡（`Movement`）、轨道惯性阻尼（`Scrolling`）与自动转台（`Decorative`）。

## 迁移步骤

### Before

```rust
let reduced_motion = ctx.reduced_motion();
viewport_state.set_reduced_motion(reduced_motion);
viewport_state.tick(dt, reduced_motion);
```

### After

```rust
let motion_policy = ctx.motion_policy();
viewport_state.set_motion_policy(motion_policy);
viewport_state.tick(dt, motion_policy);
```

## 验证要点

- 全局替换 `reduced_motion` / `set_reduced_motion` 字段与方法调用为 `motion_policy` / `set_motion_policy`。
- 运行 `cargo check --workspace` 与 `cargo nextest run -p unbound-3d-ui`，确认四分类动效单测与交互回归测试通过。
