---
id: 2026-12-27-r6-w1b-gpu-driven-mdi
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 在 HiZOcclusionCullPart 中扩展 GPU-Driven Multi-Draw-Indirect（MDI）剔除与紧凑输出（Stream Compaction）契约、Compute Shader 与 Lavapipe + VVL 同步校验端到端回归测试。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-pipelines --lib passes::hiz_occlusion_cull::tests
  - UNBOUND_TEST_GPU=cpu cargo nextest run -p unbound-3d-pipelines --test r6_gpu_driven_mdi_lavapipe
  - UNBOUND_TEST_GPU=cpu cargo nextest run -p unbound-3d-pipelines --test hiz_occlusion_cull_lavapipe
---

## 变更摘要

- **`unbound-3d-pipelines::passes::hiz_occlusion_cull` GPU-Driven MDI 契约扩展**：
  - 新增 `#[repr(C)]` 20 字节 `DrawIndexedIndirectCommand`（编译期断言与 `ash::vk::DrawIndexedIndirectCommand` / `VkDrawIndexedIndirectCommand` 字段偏移及大小完全二进制等价），提供与 `GpuMeshDrawTemplate` 及 `ash::vk::DrawIndexedIndirectCommand` 的双向转换辅助。
  - 新增 16 字节对齐的 `GpuMdiVisibleInstanceMeta`（记录紧凑输出槽位对应的 `instance_data_idx`、`cull_instance_idx`、`material_slot`、`bucket_idx`）与 16 字节对齐的 `GpuMdiBatchCounters`（`draw_count` 位于偏移 0，可直接作为 `vkCmdDrawIndexedIndirectCount` 的 `countBuffer` 偏移，同时提供 `overflow_count`、`frustum_passed_count`、`occluded_count` 原子计数）。
  - 新增 `MdiCompactionParamsGpu`（208 字节，16 字节对齐）、`MdiBatchMeta`、`MdiCompactionPlan`、`build_mdi_compaction_plan`、`MdiCompactionBufferSet` 及 CPU 对标函数 `evaluate_mdi_compaction_cpu`。
  - 在 `HiZOcclusionCullPart` 上新增 `mdi_compact_shader_spirv()` 与 `attach_mdi_compaction_pass(...)`，保持既有 `attach_pass1`、`attach_pass2`、`attach_two_pass_prepass_loop` 与所有原结构体布局 100% 向后兼容。
- **Lavapipe 兼容 Compute Shader**：
  - 新增 `crates/unbound-3d-pipelines/shaders/hiz_occlusion_cull_mdi_compact.comp.slang` 并离线编译校验为 SPIR-V 嵌入 `hiz_occlusion_cull_spv.rs`（`HIZ_OCCLUSION_CULL_MDI_COMPACT_COMP_SPV`），仅使用标准 Bindless `RWByteAddressBuffer` 与 `InterlockedAdd`/`InterlockedOr`，100% 兼容 Linux Mesa Lavapipe。
- **Lavapipe + VVL 端到端回归测试**：
  - 新增独立测试 `crates/unbound-3d-pipelines/tests/r6_gpu_driven_mdi_lavapipe.rs`，在启用层级别 `VK_EXT_validation_features`（`SYNCHRONIZATION_VALIDATION`）下验证多批次视锥+Hi-Z 遮挡剔除紧凑输出、CPU/GPU 计数与元数据一致，以及直连 `DepthNormalPrepassPart::attach_instanced_indirect_count` 的零 VVL 报错执行。

## 迁移步骤

1. 既有调用 `HiZOcclusionCullPart::attach_pass1`、`attach_pass2` 与 `attach_two_pass_prepass_loop` 的代码无需任何修改。
2. 需要在下游 Pass 中消费 GPU-Driven MDI 紧凑间接绘制缓冲与可见实例元数据时，使用 `build_mdi_compaction_plan` 构建批次布局，通过 `HiZOcclusionCullPart::attach_mdi_compaction_pass` 挂载剔除紧凑 Pass，并经由 `MdiBatchMeta::to_indirect_bucket` 接入 `vkCmdDrawIndexedIndirectCount`。
3. 策略层（`strategy.rs` / `renderer.rs`）总装串联保留至 R6 Wave-2 独立推进。
