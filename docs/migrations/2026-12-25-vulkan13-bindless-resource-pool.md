---
id: 2026-12-25-vulkan13-bindless-resource-pool
kind: new-system
crates:
  - unbound-3d-render
adrs:
  - ADR-0003
summary: 在 unbound-3d-render 落地单轨 Vulkan 1.3 Descriptor Indexing（Bindless）资源池、全局材质 SSBO 与按帧世代安全延迟销毁。
verification:
  - cargo clippy --workspace --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-render --test bindless_lavapipe_e2e
---

## 变更摘要

- `unbound-3d-render` 新增 `bindless` 模块（`VulkanBindlessPool`、`BindlessPoolConfig`、`BindlessDeviceCapabilities`、`BindlessSamplerDesc` 等），实现 `contract::BindlessResourcePool` 契约并统一管理 `set = 0` 全局 Bindless 描述符集（`binding = 0` 贴图数组、`binding = 1` 采样器数组、`binding = 2` 自定义 SSBO 数组、`binding = 3` 全局通用材质 SSBO）。
- `HeadlessRenderer::new()` 与物理设备选择强制校验并启用 9 项 Vulkan 1.2 Descriptor Indexing 必需特性，不再维护任何 Non-Bindless 回退路径；`DeviceContext` 缓存 `bindless_caps`，`GpuBuffer` 新增带溢出/越界校验的 `write_bytes_at`。
- 所有 Bindless 资源销毁均遵循按 `FrameGeneration` 的安全延迟回收机制：退场句柄立即逻辑失效，底层 Vulkan 资源与描述符槽位待 `retire_gen <= completed_generation` 后由 `reclaim` 统一销毁并归还复用。

## 迁移步骤

1. 既有通过 `HeadlessRenderer` 与 `DeviceContext::from_vulkan` / `DeviceContext::from_external` 接入的调用方无需破坏性改动；若自定义外部 Vulkan 设备希望实例化 `VulkanBindlessPool`，需在逻辑设备创建时通过 `required_bindless_vulkan12_features()` 启用完整 Descriptor Indexing 特性集。
2. 新建自定义风格化渲染管线可直接通过 `VulkanBindlessPool` 分配 `BindlessTextureHandle` / `BindlessSamplerHandle` / `BindlessBufferHandle` 与 `MaterialHandle`，并在每帧 GPU Fence 完成后调用 `advance_generation()` 与 `reclaim(completed_generation)` 完成安全延迟销毁。

## 验证要点

- 运行 `cargo clippy --workspace --all-targets -- -D warnings` 确认全工作区零告警。
- 运行 `UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-render --test bindless_lavapipe_e2e` 确认在 Linux Mesa Lavapipe 与 Vulkan Validation Layer 下动态索引多贴图/材质 SSBO 及高频创建销毁零报错、零泄漏。
