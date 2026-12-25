---
id: 2026-12-25-multi-viewport-shared-assets-and-render-strategy
kind: new-system
crates:
  - unbound-3d-host
adrs:
  - ADR-0003
summary: 重构 unbound-3d-host 支持同进程多视口共享全局资产显存池（SharedHostAssetPool）以及按视口独立挂载与运行期热切换 RenderStrategy，保持 DefaultPbrStrategy、0-FPS 休眠、单 render_scale 真相源与 DeviceLost 影子状态重放完全兼容。
verification:
  - cargo nextest run --no-tests=fail -p unbound-3d-host
  - cargo clippy -p unbound-3d-host --all-targets -- -D warnings
---

## 变更摘要

- **跨视口共享全局资产显存池（`SharedHostAssetPool`）**：
  - 新增 `unbound_3d_host::SharedHostAssetPool` 与 `SharedAssetDiagnostics`，实现 `unbound_3d_render::BindlessResourcePool` 只读查询契约；
  - 同进程多个 `Viewport3DHostController` 通过 `Viewport3DHostController::with_shared_assets` 或 `SharedHostAssetPool::create_viewport_controller` 绑定到同一资产池后，在同一 `vk::Device` 上共享 `GpuMesh` 网格池、`TextureStore` 贴图池、通用 `MaterialHandle` 材质 SSBO 与 `SkinningPalettePool` 骨骼矩阵池，相同资产仅上传一份显存；
  - 共享 GPU 设备池按已挂载视口集合引用计数管理生命周期：单个视口卸载或调用 `reset_scene_state()` 不影响其余存活视口，变更/剔除的 GPU 网格、材质缓冲与瞬态画布均按 `completed_generation` 延迟回收，仅当同设备最后一个视口卸载或触发 `DeviceLost` 恢复时释放并确定性重建；
  - 说明：在 `#176`（`unbound-3d-pipelines` 拆出独立 PBR 管线）落地前，默认 `DefaultPbrStrategy` 路径仍通过兼容桥接驱动既有 `PbrRenderer` 以保持 100% 回归兼容，待 `#176` 完成后将切换为零拷贝直借共享池 GPU 句柄。
- **按视口独立挂载与热切换 `RenderStrategy`**：
  - 新增 `unbound_3d_host::DefaultPbrStrategy`（`DEFAULT_PBR_STRATEGY_NAME = "default_pbr"`），作为每个视口的默认渲染策略实现 `unbound_3d_render::RenderStrategy`；
  - `Viewport3DHostController` 新增 `set_render_strategy`、`reset_default_render_strategy`、`active_strategy_name`、`output_color_contract`、`last_strategy_plan`、`shared_assets`、`shared_asset_diagnostics`、`set_material_bytes`、`remove_material` 与 `clear_materials`；
  - 每个视口独立维护匹配其物理尺寸与 `render_scale` 的瞬态/历史离屏画布，并在 `pre_render` 阶段校验 `OutputColorContract::SrgbEncodedUnorm8` 出口契约。
- **诊断快照扩展**：
  - `HostDiagnosticsSnapshot` 新增 `shared_vram_bytes` 与 `strategy_swap_count` 字段；
  - `HostSceneSnapshot` 新增 `active_strategy_name`、`strategy_revision` 与 `material_count` 字段。

## 迁移步骤

1. 既有单视口调用方继续使用 `Viewport3DHostController::new(viewport_id)` 即可保持 100% 行为兼容（默认独立资产池 + `DefaultPbrStrategy`）。
2. 需要同进程多视口共享显存资产的宿主应用，改为先创建 `SharedHostAssetPool::new()`，再通过 `pool.create_viewport_controller(id)` 或 `Viewport3DHostController::with_shared_assets(id, pool.clone())` 构造各视口控制器。
3. 如需按视口挂载自定义风格化渲染策略，调用 `controller.set_render_strategy(my_strategy)`，并确保策略遵循 `OutputColorContract::SrgbEncodedUnorm8` 与 `CanvasFormat::Rgba8Unorm` 出口契约。
4. 若下游代码对 `HostDiagnosticsSnapshot` 或 `HostSceneSnapshot` 使用了结构体字面量构造或无 `..` 模式解构，请同步补充新增字段。
