---
id: 2026-12-26-r4-taa-history-mip-gen
kind: new-system
crates:
  - unbound-3d-core
  - unbound-3d-pipelines
adrs:
  - ADR-0003
summary: 交付 R4 线性 HDR 空间 TAA 时序抗锯齿（TaaPart）、Halton(2,3) 确定性相机抖动、ReactiveMask 防拖影、History 失效契约、5–6 级 HistoryColorMipGen 与 AntiAliasingMode::Taa 互斥跳过（#223）。
verification:
  - cargo fmt --all -- --check
  - cargo clippy --workspace --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test taa_lavapipe
  - UNBOUND_TEST_GPU=cpu cargo test --workspace
---

# 迁移台账：R4 线性 HDR 空间 TAA、Halton 抖动、ReactiveMask 与历史颜色 Mip 金字塔（#223）

- **日期**：2026-12-26
- **关联工单**：`unbound-ui/unbound-3d#223`（PR `#261`，父 Spec `#195`，总 Goal `#197`）
- **影响范围**：`unbound-3d-core`、`unbound-3d-pipelines`（零修改 `unbound-3d-render`，零 `unbound-engine` 依赖，零 `ash::` 私有后门）

## 1. 抗锯齿模式扩展与后置互斥（`unbound-3d-core`、`unbound-3d-pipelines`）

| 变更项 | 新增/修改内容 | 向后兼容性 |
| --- | --- | --- |
| `AntiAliasingMode` | 新增 `Taa` 变体；为 `Off` 新增 `#[serde(alias = "None")]` 与 `pub const NONE: Self = Self::Off`；新增 `is_taa()` 与 `uses_ldr_post_aa()` | 纯增量导出，旧配置与序列化完全兼容 |
| `AntiAliasingConfig` | 新增 `uses_taa()` 与 `uses_ldr_post_aa()` 便捷查询 | 纯增量导出 |
| `AntiAliasingPart` | 新增 `AntiAliasingPassConfig::taa()`；选择 `AntiAliasingMode::Taa` 时自动跳过后置 FXAA / SMAA Pass 与中间画布（同画布 0 Pass 直通） | 现有 `Off` / `Fxaa` / `Smaa` 行为零回归 |

## 2. 线性 HDR 空间 TAA 与 `HistoryColorMipGen`（`unbound-3d-pipelines`）

- **Halton(2,3) 确定性相机抖动与时域状态机**（`passes::taa`）：
  - 新增 `TaaJitterPeriod::{Period8, Period16}`、`halton_radical_inverse`、`halton_jitter_pixels`、`halton_jitter_ndc`（严格对齐 Vulkan Y 轴翻转符号）与 `apply_ndc_jitter`（兼容 Reverse-Z 透视与正交投影）。
  - 新增 `TaaTemporalState` 与 `TaaCameraMatrices`，维护 `unjittered_view_proj`、`jittered_view_proj`、`prev_view_proj`、`CAMERA_HISTORY_VALID` 与 `HistoryResetReason`（首帧、`RESIZE`、`CAMERA_CUT` 等），保证静止相机下静止物体 Motion Vector 精确为 `(0, 0)`。
- **线性 HDR 空间 TAA Resolve**：
  - 在 Bloom / Tonemap 之前运行于线性 `Rgba16Float` HDR 空间：Karis / Reinhard 感知加权（`1 / (1 + luma)`）+ YCoCg 3×3 Variance Clipping（`γ ∈ [1.0, 1.25]`）+ 消费全分辨率 `ReactiveMask`（`R8Unorm`，`history_weight *= (1.0 - reactive)`）+ 消费 `CAMERA_HISTORY_VALID`（为 `0` 时直通输出 `curr_hdr`，杜绝首帧黑闪与 `CAMERA_CUT` 残影）。
- **`HistoryColorMipGen`（5–6 级 Mip 金字塔）**：
  - 对解析后的 `curr_taa_hdr` 执行 4-tap Karis 加权 HDR 降采样，生成 5–6 级 `CanvasLifetime::History` 画布链（`curr_taa_hdr` + `curr_taa_hdr_mip1..`），供下一帧 SSR 通过 `HistoryPreviousRead` 直接消费。

## 3. 回归验证

- `crates/unbound-3d-pipelines/tests/taa_lavapipe.rs` 在 Mesa Lavapipe + Vulkan Validation Layers 下定量验证：
  - 16 帧确定性 Halton 收敛（`RMSE(frame_16) < 0.75 * RMSE(frame_1)`、末两帧收敛、静止相机 MV `< 1e-5`、5 级 Mip 金字塔尺寸与 HDR 能量有限、`AntiAliasingMode::Taa` 跳过后置 FXAA/SMAA）；
  - `CAMERA_CUT` 历史失效无黑闪与无残影；
  - `ReactiveMask` 抑制半透明 / Toon 描边拖影。
