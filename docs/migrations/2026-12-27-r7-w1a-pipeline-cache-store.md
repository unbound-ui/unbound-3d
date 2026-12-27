---
id: 2026-12-27-r7-w1a-pipeline-cache-store
kind: new-system
crates:
  - unbound-3d-render
summary: 在 unbound-3d-render 实现 VkPipelineCache 持久化与防损坏校验层（pipeline_cache_store，挂载为 shader_pipeline::cache_store），扩展 ShaderPipelineCache::new_with_persisted_bytes 与 export_persisted_bytes，并新增 Lavapipe + VVL 端到端回归测试。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render --all-targets -- -D warnings
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-render --lib shader_pipeline::cache_store
  - UNBOUND_TEST_GPU=cpu UNBOUND_REQUIRE_VVL=1 cargo test -p unbound-3d-render --test pipeline_cache_persistence_lavapipe
---

## 变更摘要

- **新增 `unbound_3d_render::shader_pipeline::cache_store`（`crates/unbound-3d-render/src/pipeline_cache_store.rs`）**：
  - 定义固定 40 字节小端文件头 `PipelineCacheHeader`（`magic`、`format_version`、`vendor_id`、`device_id`、`pipeline_cache_uuid: [u8; 16]`、`payload_crc32`），内置零依赖 IEEE 802.3 `crc32_ieee` 校验。
  - 定义失效原因枚举 `PipelineCacheInvalidateReason`、加载结果枚举 `PipelineCacheLoadOutcome { Loaded, Rebuilt(PipelineCacheInvalidateReason) }` 与结构化结果 `PipelineCacheLoadResult`。
  - 实现 `save_pipeline_cache_atomic(path, bytes)`（同目录唯一临时文件 `create_new` + `write_all` + `sync_all` + 原子 `rename`，失败自动清理残留临时文件）与 `load_pipeline_cache_validated(path, props)`。
- **扩展 `ShaderPipelineCache`（`crates/unbound-3d-render/src/shader_pipeline.rs`）**：
  - 通过 `#[path = "pipeline_cache_store.rs"] pub mod cache_store;` 挂载，不修改 `lib.rs`。
  - 新增 `ShaderPipelineCache::new_with_persisted_bytes(ctx, bytes)`、`ShaderPipelineCache::export_persisted_bytes(&self, ctx) -> RenderResult<Vec<u8>>` 与 `ShaderPipelineCache::load_outcome(&self)`；校验失败或驱动拒绝时自动安全回退至空 `VkPipelineCache`，保持既有 `ShaderPipelineCache::new` 完全向后兼容。
- **新增 Lavapipe + VVL 端到端回归测试（`crates/unbound-3d-render/tests/pipeline_cache_persistence_lavapipe.rs`）**：
  - 基于共享 `vvl_test_support::VvlLavapipeHarness`，覆盖管线编译导出 -> 原子落盘 -> 校验加载复用绘制、CRC32 字节损坏安全回退、UUID 不匹配安全回退以及全生命周期 0 VVL Error 断言。

## 迁移步骤

1. 本次变更为纯增量新系统，既有 `ShaderPipelineCache::new(&device)` 调用方无需修改。
2. 下游宿主或引擎接入磁盘管线缓存时，可在初始化阶段调用 `cache_store::load_pipeline_cache_validated(&path, &ctx.device_properties)` 并将结果传入 `ShaderPipelineCache::new_with_persisted_bytes(ctx, bytes)`；在退出或管线编译完成后调用 `cache.export_persisted_bytes(ctx)` 与 `cache_store::save_pipeline_cache_atomic(&path, &bytes)` 原子落盘。
