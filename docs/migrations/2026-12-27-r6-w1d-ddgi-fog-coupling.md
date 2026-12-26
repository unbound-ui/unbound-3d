---
id: 2026-12-27-r6-w1d-ddgi-fog-coupling
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 为 unbound-3d-pipelines 的 DDGI 与 Volumetric Fog 补齐规范化探针重定位/状态校验、Irradiance 体积绑定描述及可选体积雾间接光多散射注入耦合。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu cargo nextest run -p unbound-3d-pipelines --test r6_ddgi_fog_coupling_lavapipe --test volumetric_fog_lavapipe --test ddgi_cornell_lavapipe
---

# R6 Wave-1 W1-D：DDGI 探针状态/重定位元数据与体积雾间接光多散射耦合

## 变更背景

R6 渲染管线需要打通 DDGI 动态漫反射全局光照与体积雾（Volumetric Fog）的间接光耦合链路，使室内外体积雾在无直接光或遮蔽区域也能接收来自 DDGI 探针体积的间接反弹光，同时为 DDGI 级联补齐规范化的探针重定位（Probe Relocation）配置、探针状态摘要校验以及面向下游 Pass 的标准化 Irradiance 体积绑定描述。

## 核心改动

1. **DDGI 标准化体积绑定与探针重定位/状态校验（`passes/ddgi.rs`）**
   - 新增 `DdgiProbeRelocationConfig` 与 `DdgiProbeStateSummary`，支持校验探针重定位参数范围、探针偏移有限性与最大偏移距离上限（`max_offset_fraction * min_spacing`），以及检测 `ACTIVE` / `SLEEPING` 冲突标志与未知状态位。
   - 新增 `DdgiIrradianceVolumeBinding` 与 32 字节 GPU 对齐结构 `GpuDdgiIrradianceBinding`（配套 `DDGI_IRRADIANCE_BINDING_FLAG_*`），并在 `DdgiCascadeResources` 上暴露 `irradiance_volume_binding`、`irradiance_volume_binding_with_relocation` 与 `validate_probe_states`。
   - 为 `DdgiCascadeConfig` 与 `DdgiPassConfig` 补齐 `validate()` 校验方法。

2. **体积雾注入阶段可选接入 DDGI 间接漫反射贡献（`passes/volumetric_fog.rs`、`volumetric_fog_inject.comp.slang`、`volumetric_fog_spv.rs`）**
   - 在 `VolumetricFogConfig` 新增 `gi_indirect_weight: f32`（默认 `0.0`，范围 `[0.0, 4.0]`，带 `#[serde(default)]` 保持 100% 向后兼容）及标志位 `VOLUMETRIC_FOG_FLAG_USE_DDGI = 1 << 4`。
   - 新增 32 字节对齐 `VolumetricFogDdgiCouplingUniform`、`VolumetricFogInjectPushConstants::with_ddgi_coupling_buf`（复用既有 `extra_handles[3]`，不改变 80 字节 Push Constant 布局）与 CPU 参考函数 `volumetric_fog_ddgi_inscatter_cpu`。
   - 更新 `volumetric_fog_inject.comp.slang` 并通过 `slangc` + `spirv-val --target-env vulkan1.3` 重新编译写入 `volumetric_fog_spv.rs`：仅当 `VOLUMETRIC_FOG_FLAG_USE_DDGI` 置位且句柄有效时，沿视射线正反方向采样 `eval_ddgi_indirect_diffuse_detailed` 求各向同性间接辐照度并按 `(avg_irr / PI) * (gi_weight * conf)` 注入体积雾散射能量。

3. **端到端 Lavapipe + VVL（Sync2）回归验证（`tests/r6_ddgi_fog_coupling_lavapipe.rs`）**
   - 在无直接光场景下先执行 DDGI 级联更新与探针状态/重定位校验，再将标准化的 `DdgiIrradianceVolumeBinding` 接入体积雾注入与积分阶段，验证：`gi_indirect_weight = 0.0` 时零能量泄漏，`0.5 / 1.0 / 2.0` 时体积雾能量非零且严格单调递增，全程零 VVL/Sync2 报错。

## 兼容与回滚说明

- 默认 `VolumetricFogConfig::for_tier(...)` 保持 `gi_indirect_weight = 0.0` 且不置位 `VOLUMETRIC_FOG_FLAG_USE_DDGI`，不改变既有 `VolumetricFogUniform`（64B）与 `VolumetricFogInjectPushConstants`（80B）布局，对未启用耦合的现有路径零行为变更。
- 集成串联（`strategy.rs` / `renderer.rs`）留待 R6 Wave-2 统一接入；本工单严格限定在 DDGI 与体积雾 Pass 零件层。
