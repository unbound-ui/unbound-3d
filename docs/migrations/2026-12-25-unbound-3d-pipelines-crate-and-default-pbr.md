---
id: 2026-12-25-unbound-3d-pipelines-crate-and-default-pbr
kind: breaking
crates:
  - unbound-3d-render
  - unbound-3d-pipelines
  - unbound-3d-host
adrs:
  - ADR-0003
summary: 新增平权 crate `unbound-3d-pipelines` 并迁出 `DefaultPbrStrategy`、`PbrRenderer` 与全部 PBR 着色器，`unbound-3d-render` 演进为画风中立的纯渲染底座。
verification:
  - cargo check --workspace --all-targets
  - cargo nextest run --workspace
---

## 变更摘要

- 工作区演进为 ADR-0003 `5+1` 拓扑：新增独立平权 crate `crates/unbound-3d-pipelines`，严格仅依赖 `unbound-3d-render` 公开 API。
- 将官方 `DefaultPbrStrategy`、`PbrRenderer`、`RenderPassInput`、`FrameUniform`、`MaterialUniform`、`PbrPushConstants`、`TonemapPushConstants`、`PbrPipelineKey`、`PbrPipelineVariant`、`ProceduralIblResources`、`HeadlessPbrRenderer`（别名 `HeadlessRenderer`）以及全部 9 份 PBR/阴影/线框/Tonemap `.slang` 与预编译 `.spv`/`.refl.json` 迁入 `unbound-3d-pipelines`。
- 新增 `PbrMaterialHandle` 作为 `PbrMaterial` 在通用 `MaterialHandle` 与 `VulkanBindlessPool` 之上的强类型封装。
- `unbound-3d-render` 彻底剥离 PBR 专属着色器与硬编码三段式流程，并将无头设备入口重构为画风中立的 `HeadlessDevice`；`unbound-3d-host` 接入 `unbound-3d-pipelines` 并保持 `DefaultPbrStrategy` 重导出兼容。

## 迁移步骤

### Before

```rust
use unbound_3d_render::{HeadlessRenderer, PbrRenderer, RenderPassInput};
```

### After

```rust
// 官方 PBR 策略与无头 PBR 回归渲染器从 unbound-3d-pipelines 引入：
use unbound_3d_pipelines::{
    DefaultPbrStrategy, HeadlessPbrRenderer, PbrMaterialHandle, PbrRenderer, RenderPassInput,
};
// 画风中立无头 Vulkan 1.3 + Bindless 设备从 unbound-3d-render 引入：
use unbound_3d_render::HeadlessDevice;
```

## 验证要点

- 运行 `cargo check --workspace --all-targets` 确认全工作区与测试目标零编译错误。
- 在 `UNBOUND_TEST_GPU=cpu` 环境下运行 `cargo nextest run -p unbound-3d-render -p unbound-3d-pipelines -p unbound-3d-host -p unbound-3d-sandbox` 验证 Lavapipe 像素回归与平权契约 100% 通过。
