---
id: 2026-12-16-updater-crate-split-and-ui-baseline
kind: breaking
crates:
  - unbound-3d-core
  - unbound-3d-render
  - unbound-3d-host
  - unbound-3d-ui
adrs: []
summary: 同步工作区依赖至 unbound-ui 97f406cb 并拆分更新器核心至独立仓库 unbound-ui/unbound-updater（19b83ae5）。
verification:
  - cargo metadata --locked --format-version 1 >/dev/null
  - cargo check --workspace
---

## 变更摘要

- 对应提交 `77e19feb` 与 `edb48d94`：`unbound-3d` 工作区将 `unbound-ui` 依赖锁定推进至 `97f406cb40e238bdf5643162678d2146ee512df3`，并将更新器核心拆迁至独立仓库 `unbound-ui/unbound-updater`（`unbound-updater-core` 锁定 `19b83ae576640fa7be99b897aaf58cd42ea5c5ca`，UI 层使用 `unbound-ui` 中的 `unbound-updater-ui`）。
- 同步 `unbound-ui` `97f406cb` 后，宿主应用层若使用 `unbound-widgets` 过滤按钮构建器，需将 `ButtonDesc::pill_filter(...)` 迁移为 `ButtonDesc::toggle_button(...)`。

## 迁移步骤

1. 下游工作区若同时依赖 `unbound-3d` 与 `unbound-ui`，需将工作区内的 `unbound-ui` Git 依赖统一对齐至 `97f406cb` 或更新版本，避免 `Cargo.lock` 出现双份 `unbound-ui` 导致类型不兼容。
2. 若下游集成自更新能力，将 `unbound-updater-core` 依赖指向 `https://github.com/unbound-ui/unbound-updater.git`，UI 组件指向 `unbound-updater-ui`。
3. 将宿主应用中的 `ButtonDesc::pill_filter(label, active)` 替换为 `ButtonDesc::toggle_button(label, active)`。

## 验证要点

- 运行 `cargo metadata --locked --format-version 1 >/dev/null` 确认工作区依赖图解析一致且无冲突。
- 运行 `cargo check --workspace` 确认下游调用点全部通过编译。
