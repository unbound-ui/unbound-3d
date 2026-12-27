---
id: 2026-12-27-r7-w1c-main-pbr-bindless-mdi
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 新增主 PBR 纯 Set-0 Bindless 材质化与 GPU-Driven MDI 闭环 Pass Part（`MainPbrMdiPart`）、16B 对齐 GPU POD 与 Lavapipe VVL Sync2 端到端回归测试。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --lib main_pbr_mdi
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-pipelines --test main_pbr_bindless_mdi_lavapipe
---

# R7 Wave-1 W1-C：主 PBR 纯 Set-0 Bindless 材质化与 GPU-Driven MDI 闭环 Pass Part

## 变更背景

R6 已打通 Hi-Z 遮挡剔除与 MDI 命令压缩（`hiz_cull_mdi_compact`），但主 PBR 渲染路径尚未具备纯 Set-0 Bindless 材质表索引与单次 `DrawPrimitive::IndirectCount` 跨材质绘制的独立 Pass Part。本工单在 `unbound-3d-pipelines::passes::main_pbr_mdi` 落地风格独立的主 PBR Bindless MDI 零件层，为后续 R7 Wave-2 策略接线提供零 VVL 报错、Lavapipe 100% 兼容的 GPU-Driven 主光照闭环。

## 核心改动

1. **16B 对齐 GPU POD 契约（`passes/main_pbr_mdi.rs`）**
   - 定义 `BindlessPbrMaterialGpu`（80B，含基础色、自发光/Alpha 截断、金属度/粗糙度/AO/法线缩放、四通道 Bindless 贴图句柄与采样器/标志位）与 `BindlessPbrFrameGlobalsGpu`（176B，含 `view_proj`、相机位置/曝光、主方向光、半球环境光与全局缓冲/默认采样器句柄）。
   - 定义 `MainPbrMdiPushConstants`（32B），承载帧全局、材质表、实例数据、可见元数据缓冲句柄及批次 `cmd_offset`。

2. **纯 Set-0 Bindless 主 PBR MDI 着色器（`shaders/pbr_bindless_mdi.{vert,frag}.slang`、`passes/main_pbr_mdi_spv.rs`）**
   - 顶点着色器仅绑定 Set-0 `binding = 2`（`bindless_storage_buffers[]`），通过 `SV_DrawIndex` + `cmd_offset` 从 `visible_meta_buf` 提取跨材质 `instance_data_idx` 与 `material_slot`，直接读取 `GpuInstanceData` 完成世界变换与法线/切线伴随矩阵变换，并以 `nointerpolation` 传递 `v_material_slot`。
   - 片元着色器仅绑定 Set-0 `binding = 0/1/2`（`bindless_textures[]`、`bindless_samplers[]`、`bindless_storage_buffers[]`），跨材质索引与贴图/采样器访问全部包裹 `NonUniformResourceIndex(...)`，兼容 Mesa Lavapipe；实现 GGX Cook-Torrance 直接光照、半球环境光、法线贴图与自发光。
   - 使用 `slangc`（SPIR-V 1.6）编译嵌入 `main_pbr_mdi_spv.rs`。

3. **`MainPbrMdiBindings` 与 `MainPbrMdiPart::attach(...)`（`passes/main_pbr_mdi.rs`、`passes/mod.rs`）**
   - `MainPbrMdiBindings` 复用 `MdiCompactionBufferSet`，叠加 `instance_data_buf`、`frame_globals_buf`、`material_buf` 及材质计数校验。
   - `MainPbrMdiPart::attach(...)` 生成 `DrawPrimitive::IndirectCount` Graphics Pass，显式声明 `indirect_cmds_buf` / `batch_counters_buf` 的 `PassBufferAccess::IndirectCommandRead` 屏障与 `visible_meta_buf` / `instance_data_buf` / `frame_globals_buf` / `material_buf` 的 `PassBufferAccess::ShaderRead` 屏障。

4. **Lavapipe + VVL Sync2 端到端回归测试（`tests/main_pbr_bindless_mdi_lavapipe.rs`）**
   - 基于共享 `vvl_test_support::VvlLavapipeHarness` 串联 `hiz_cull_mdi_compact` -> `main_pbr_mdi`，在单个 `MdiBatchMeta` 内对红/蓝双材质实例与 1 个视锥外实例执行单次 `IndirectCount` 绘制，验证 `draw_count == 2`、左右立方体跨材质贴图着色显著差异及 0 VVL Sync2 Error。

## 兼容与回滚说明

- 本工单严格限定在新增 `main_pbr_mdi` Pass Part、着色器与独立 Lavapipe 测试内，不修改 `pbr.{vert,frag}.slang`、`strategy.rs`、`renderer.rs` 及既有管线，对现有渲染路径零影响。

## 回归验证记录
- PR #318 已通过全量 `ci.yml`（Linux Clippy、Windows Check 与 6 个 Linux 测试分区全绿）与 `gate.yml`。
- `main_pbr_bindless_mdi_lavapipe` 在 Lavapipe + VVL Sync2 下验证 `hiz_cull_mdi_compact -> main_pbr_mdi` 单次 `IndirectCount` 跨材质绘制与 0 VVL Error。
