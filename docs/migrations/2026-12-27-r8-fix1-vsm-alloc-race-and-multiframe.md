---
id: 2026-12-27-r8-fix1-vsm-alloc-race-and-multiframe
kind: new-system
crates:
  - unbound-3d-pipelines
summary: "R8-FIX-1：修复 VSM 页分配器同帧并发数据竞争与淘汰页复活（两阶段 Pass A/B + 空闲槽环形队列）、脏页预算溢出永久缓存污染、多帧在途描述符更新 VVL 违规（3 槽帧环轮转），并补齐构造失败路径资源清理与共享 PipelineCache 入口。"
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-pipelines --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-pipelines --test vsm_lavapipe
---

## 变更摘要

- **P0 · 两阶段页表回收与分配（`vsm_page_alloc.comp.slang`、`vsm_spv.rs`、`vsm.rs`）**：
  - 将 `vsm_page_alloc.comp.slang` 拆分为 `phase = 0`（Pass A：缓存命中统计、清理未请求页并将冷物理槽原子推入 `g_free_slots` 空闲槽环形队列，严禁驱逐本帧 `REQUESTED` 热页）与 `phase = 1`（Pass B：仅为本帧 `REQUESTED` 页通过 CAS 弹出空闲槽并写入新映射）。
  - Pass A 与 Pass B 之间插入 `page_table`、`phys_meta_buf`、`free_slots_buf` Compute→Compute Memory Barrier，并通过 `cmd_copy_buffer`（4 字节非重叠区间）将 `free_tail` 快照为 `free_pop_limit`，彻底消除跨线程非原子 RMW、重复物理槽映射与同帧热页驱逐。
- **P0 · 脏页预算溢出防脏缓存污染（`vsm_page_alloc.comp.slang`）**：
  - `enqueue_dirty_page` 改为 CAS 预留并返回 `bool`；触发 `dirty_pages >= pc.max_dirty_pages` 预算溢出时严禁置位 `VSM_PAGE_FLAG_STATIC_CACHED`，已分配页仅保留 `ALLOCATED` 等待后续帧重试，新分配页回滚清零页表项并将物理槽归还 `g_free_slots`（2x 容量环形区保证与 Pass B 弹出区间零重叠）。
- **P1 · 多帧在途描述符更新隔离（`vsm.rs`）**：
  - 将 `VsmPart` 共享单份描述符集与 `views_buf` 升级为 `VSM_FRAMES_IN_FLIGHT = 3` 帧环槽位（每槽独立 `views_buf` + `mark_set`/`alloc_set`/`raster_set`），保持 `VsmPart::new` 与 `VsmPart::record_commands(&self, ...)` 公开签名向后兼容；同时补齐跨帧复用共享缓冲的 Sync2 Barrier，消除连续录制 2–3 帧在途命令时的 `VUID-vkUpdateDescriptorSets-None-03047` 与读写竞争报错。
- **P2 · 构造错误路径清理与共享 `vk::PipelineCache`（`vsm.rs`）**：
  - 新增 `VsmInitGuard` RAII 守卫，确保 `VsmPart::new` / `with_pipeline_cache` 任意中间步骤失败时按逆序销毁全部已创建的 Vulkan Image/Buffer/DescriptorSetLayout/DescriptorPool/PipelineLayout/Pipeline。
  - 新增公开构造函数 `VsmPart::with_pipeline_cache(ctx, config, pipeline_cache)`，透传至全部 Compute/Graphics Pipeline 创建；`VsmPart::new` 默认委托 `vk::PipelineCache::null()` 保持 100% 向后兼容。
- **定向 Lavapipe + VVL 回归测试（`vsm_lavapipe.rs`）**：
  - 新增 `vsm_dirty_budget_overflow_does_not_pollute_static_cache_and_recovers_next_frame`、`vsm_working_set_pressure_no_duplicate_physical_slots_or_resurrection` 与 `vsm_multiframe_in_flight_recording_zero_vvl_lavapipe`，全程 0 VVL Error。

## 迁移步骤

1. 既有 `VsmPart::new` 与 `VsmPart::record_commands` 调用方无需修改源码。
2. 如需复用全局 `vk::PipelineCache`，可切换至 `VsmPart::with_pipeline_cache(ctx, config, cache)`。
