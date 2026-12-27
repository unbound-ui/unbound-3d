---
id: 2026-12-27-r8-w1d-virtual-shadow-maps
kind: new-system
crates:
  - unbound-3d-pipelines
summary: 在 unbound-3d-pipelines 新增 100% 标准 Vulkan 1.3 Compute + Graphics 的 Virtual Shadow Maps（VSM）虚拟页表、物理页池 2D Atlas 与脏页按需光栅化 Pass Part（shadow_cascades::vsm），兼容 Linux Mesa Lavapipe + VVL Sync2 零报错运行。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - cargo test -p unbound-3d-pipelines --lib shadow_cascades::vsm
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-pipelines --test vsm_lavapipe
---

## 变更摘要

- **新增模块**：
  - `crates/unbound-3d-pipelines/src/vsm.rs`（通过 `crates/unbound-3d-pipelines/src/shadow_cascades.rs` 挂载为 `shadow_cascades::vsm`，不改动既有 CSM 逻辑）：
    - `VsmPageTableConfig`：太阳 Clipmap 层数、局部光最大层数、页尺寸（2 的幂校验）、虚拟页表尺寸与物理页池容量校验。
    - `VsmPageEntry`：`R32_UINT` 编码（`allocated` / `requested` / `dirty` / `static_cached` 标志位 + 12-bit 物理页 `(x, y)` 坐标）。
    - `VsmClipmapLevel` 与 `VsmLocalLightView`：页对齐（page-snapped）正交太阳 Clipmap 与透视局部光视图构建。
    - `VsmPhysicalPagePool`：`D32_SFLOAT` 2D 物理页池图集及图块像素矩形辅助方法，支持显式 `destroy`。
    - `VsmPart`：三阶段 GPU 管线（深度标记 → 物理页分配与缓存命中/失效 → Indirect 脏页清除与按需几何光栅化），支持显式 `destroy` 与统计/脏页列表回读。
  - `crates/unbound-3d-pipelines/src/vsm_spv.rs`：由 `slangc` 预编译内嵌的 4 份 SPIR-V 1.6 字节码，避免修改 `build.rs`。
- **新增 Slang 着色器**：
  - `crates/unbound-3d-pipelines/shaders/vsm_mark_pages.comp.slang`：反投影主深度缓冲，对屏幕可见的太阳 Clipmap 与局部光虚拟页原子标记 `REQUESTED`。
  - `crates/unbound-3d-pipelines/shaders/vsm_page_alloc.comp.slang`：执行静态缓存页复用、失效页重用槽位、新页物理槽位分配与环形驱逐，并原子生成脏页任务列表与 Indirect Draw 参数。
  - `crates/unbound-3d-pipelines/shaders/vsm_raster.vert.slang` / `vsm_raster.frag.slang`：使用 Vulkan 1.3 Dynamic Rendering（`LoadOp::LOAD`）仅清除并光栅化脏页对应物理图块，片元级图块边界裁剪保证物理图块零越界污染。
- **回归测试**：
  - `crates/unbound-3d-pipelines/tests/vsm_lavapipe.rs`：基于 `VvlLavapipeHarness`（Sync2 开启）验证首帧冷启动分配与有效深度写入、次帧静止场景 100% 静态页命中（0 脏页重绘且物理图集逐比特一致）、相机移动增量脏页更新以及太阳光旋转局部失效更新，全程 0 VVL Error。
