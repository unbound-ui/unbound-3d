---
id: 2026-12-16-unbound-ui-c009913b-and-installer-v030
kind: breaking
crates:
  - unbound-3d-core
  - unbound-3d-render
  - unbound-3d-host
  - unbound-3d-ui
adrs: []
summary: 升级工作区 unbound-ui 依赖至 c009913b（含五分类显式 MotionPolicy 重导出与全套上游 API 变更），并升级 Windows 安装器 release-pin 至 unbound-installer v0.3.0。
verification:
  - cargo metadata --locked --format-version 1 >/dev/null
  - cargo check --workspace --all-targets
  - 确认下游消费 unbound_3d_ui::{MotionPolicy, MotionCategory} 时均已适配五分类显式传入（无 Default 实现），且工作区 unbound-ui 锁定版本对齐至 c009913b 或更新提交。
---

## 变更摘要

- `unbound-3d` 工作区将 `unbound-ui` Git 依赖锁定从 `97f406cb40e238bdf5643162678d2146ee512df3` 升级至 `c009913b6950d18b2235b39d89c9a462b79560ec`。
- `unbound-3d-ui` 重导出的 `MotionPolicy` 与 `MotionCategory` 同步升级为上游五分类模型（新增 `MotionCategory::LayoutTransition`，移除 `impl Default for MotionPolicy` 及无分类旧方法）；`Viewport3DState::tick` 与 `Viewport3DState::set_motion_policy` 仍要求调用方显式传入 `MotionPolicy`。
- `packaging/build-windows-installer.ps1` 将预编译 `unbound-installer` 版本与 SHA-256 锚点从 `v0.2.0` 升级至 `v0.3.0`（支持完成页 `ShellExecuteW` 启动与 ADR-0005 维护代理纯 Stub）。

## 迁移步骤

1. 下游工作区若同时依赖 `unbound-3d` 与 `unbound-ui`，将工作区内的 `unbound-ui` Git 依赖统一对齐至 `c009913b6950d18b2235b39d89c9a462b79560ec` 或更新版本，避免 `Cargo.lock` 出现双份 `unbound-ui` 导致类型冲突。
2. 检查使用 `unbound_3d_ui::MotionPolicy` / `unbound_3d_ui::MotionCategory` 的调用点：移除 `MotionPolicy::default()`（改用 `ctx.motion_policy()` 或 `MotionPolicy::normal()`），并对 `MotionCategory` 的穷尽 `match` 补齐 `MotionCategory::LayoutTransition` 分支。

## 验证要点

- 运行 `cargo metadata --locked --format-version 1 >/dev/null` 确认工作区依赖图解析一致且无重复版本冲突。
- 运行 `cargo check --workspace --all-targets` 与 `cargo nextest run --workspace` 确认下游编译与测试全部通过。
