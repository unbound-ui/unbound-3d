---
id: 2026-12-27-r6-w2-default-pbr-integration
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 在 DefaultPbrStrategy、PbrRenderer 与 HeadlessPbrRenderer 中首尾串联 R6 Wave-1 四件套（显存别名 + Buffer DAG、Hi-Z GPU-Driven MDI、大气透射率与 2D 云影耦合、DDGI 重定位与体积雾间接 GI 耦合），并完成端到端 Lavapipe + VVL Sync2 回归验证。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-pipelines --test r6_integration_lavapipe --test r5_integration_lavapipe --test pbr_strategy_and_parity
---

## 变更摘要

- **公开类型重导出（`crates/unbound-3d-pipelines/src/lib.rs`）**：
  - 补齐 W1-B（`DrawIndexedIndirectCommand`、`GpuMdiBatchCounters`、`GpuMdiVisibleInstanceMeta`、`MdiBatchMeta`、`MdiCompactionBufferSet`、`MdiCompactionParamsGpu`、`MdiCompactionPlan`、`build_mdi_compaction_plan`、`evaluate_mdi_compaction_cpu` 等）、W1-C（`SkyAtmosphereCouplingParams`、`evaluate_sky_coupling`、`evaluate_sky_transmittance`、`VolumetricCloudShadowConfig` / `Uniform` / `Projection` / `BindlessHandles` / `Outputs` 等）与 W1-D（`DdgiProbeRelocationConfig`、`DdgiProbeStateSummary`、`DdgiIrradianceVolumeBinding`、`GpuDdgiIrradianceBinding`、`VOLUMETRIC_FOG_FLAG_USE_DDGI`、`VolumetricFogDdgiCouplingUniform`、`volumetric_fog_ddgi_inscatter_cpu`）以及 `R5AssemblyConfig` / `R6HiZMdiRuntime` / `R6VolumetricCloudShadowRuntime` 的根模块重导出。
- **渲染器只读透传（`crates/unbound-3d-pipelines/src/renderer.rs`、`headless.rs`）**：
  - 在 `PbrRenderer` 与 `HeadlessPbrRenderer` 补充只读方法 `sky_coupling_params(&self) -> Option<SkyAtmosphereCouplingParams>`，不修改 `PbrRenderer` 主渲染路径。
- **DefaultPbrStrategy R6 Wave-2 串联（`crates/unbound-3d-pipelines/src/strategy.rs`）**：
  - `R5AssemblyConfig` 实现 `Serialize`/`Deserialize` 并以 `#[serde(default)]` 新增默认关闭字段 `hiz_mdi_enabled: bool`、`sky_cloud_coupling_enabled: bool`、`volumetric_cloud_shadow: Option<VolumetricCloudShadowConfig>`，保证 `DefaultPbrConfig::default()` 与旧 R5 JSON 反序列化产出的 `StrategyFramePlan` 零漂移。
  - **W1-B**：通过 `set_r6_hiz_mdi` + `R6HiZMdiRuntime` 启用时，串联 `HiZOcclusionCullPart::attach_mdi_compaction_pass` → `DepthNormalPrepassPart::attach_instanced_indirect_count` → `HiZPyramidPart::attach`，由 `CompiledRenderGraph::from_strategy_plan` 自动生成 `COMPUTE_SHADER -> DRAW_INDIRECT` `PlannedBufferBarrier`。
  - **W1-C**：通过 `set_r6_sky_cloud_coupling_enabled` 与 `set_r6_volumetric_cloud_shadow` + `R6VolumetricCloudShadowRuntime` 启用时，自动以 `SkyAtmosphereConfig::to_coupling_params()` 填充体积云大气输入，在 `main_hdr_pbr` 之前挂载 `VolumetricCloudPart::attach_shadow_map`，并向 `main_hdr_pbr` 与 `volumetric_fog_inject` 追加 `shadow_canvas` `SampledRead` 边。
  - **W1-D**：通过 `set_r6_ddgi_relocation` 与 `set_r6_volumetric_fog_ddgi_coupling_buf` 接入，当 DDGI 开启且 `volumetric_fog.gi_indirect_weight > 0.0` 且耦合缓冲有效时，向 `volumetric_fog_inject` 写入 `.with_ddgi_coupling_buf(buf)` 并置位 `VOLUMETRIC_FOG_FLAG_USE_DDGI`，追加 `ddgi_irradiance` `SampledRead` 与 `ddgi_coupling_buf` `ShaderRead` 边。
- **端到端 Lavapipe + VVL Sync2 验收测试（`crates/unbound-3d-pipelines/tests/r6_integration_lavapipe.rs`）**：
  - 覆盖默认配置向后兼容、全管线 DAG 拓扑/Buffer 屏障/显存别名统计，以及连续 2 帧 Lavapipe + 层级别 `VK_EXT_validation_features` Sync2 联合执行（0 VVL Error）。

## 迁移步骤

1. 既有调用方与 R5 测试无需任何修改；所有 R6 新增开关默认关闭，`DefaultPbrConfig::default()` 保持 100% 向后兼容。
2. 业务层按需调用 `DefaultPbrStrategy::set_r6_hiz_mdi`、`set_r6_sky_cloud_coupling_enabled`、`set_r6_volumetric_cloud_shadow`、`set_r6_ddgi_relocation`、`set_r6_volumetric_fog_ddgi_coupling_buf` 与 `PbrRenderer::sky_coupling_params` 启用 R6 联合特性。
