---
id: 2026-12-27-rendergraph-barrier-hardening
kind: new-system
crates:
  - unbound-3d-render
summary: 补强 RenderGraph 外部资源初始/终态跟踪、只读共享屏障合并、WAR 同步范围与非法状态/悬空依赖诊断，并补充 Lavapipe Headless 集成回归测试。
verification:
  - cargo fmt --all -- --check
  - cargo clippy -p unbound-3d-render --all-targets -- -D warnings
  - cargo test -p unbound-3d-render
  - UNBOUND_TEST_GPU=cpu cargo test -p unbound-3d-render
---

## 变更摘要

- **外部资源初始/终态跟踪、单写者 WAR 依赖与防误别名**：
  - 修复 `RenderGraphBuilder::compile` 在已初始化外部资源（`initial_state != Undefined`）仅存在单一写者且存在前置只读 Pass 时的依赖边方向：对早于写者声明的只读 Pass 正确建立 WAR（读后写）依赖边，消除误报 `CycleDetected` 环路。
  - `CompiledRenderGraph::from_strategy_plan_with_inspection` 及内部 `from_strategy_plan_with_external_canvases` 将通过 `external_initial_states` 或 `external_bindings` 传入的外部画布标记为 `imported = true`，禁止将其分配到瞬态别名槽（transient alias slot），杜绝外部资源与瞬态资源共享物理图像。
  - 新增 `CompiledRenderGraph::initial_state_of`、`final_state_of_canvas`、`external_final_states`、`is_resource_imported` 以及 `RenderGraphExecutor::last_canvas_final_states` / `last_canvas_final_state`，支持多帧或多图接力直接传递精确终态，避免跨 Pass / 跨帧产生隐式 `UNDEFINED` 转换。
- **只读共享屏障合并与同步范围加固**：
  - `ResourceState` 新增 `StorageRead` 变体及 `is_read_only`、`image_layout`、`is_compatible_with_aspect`、`covers_readonly`、`merge_readonly` 辅助方法。
  - `RenderGraphBuilder::compile` 对同一图像布局下的连续只读 Pass（如 `FragmentShaderRead` + `ComputeShaderRead` 合并为 `ShaderRead`，`ComputeStorageRead` + `GraphicsStorageRead` 合并为 `StorageRead`）在首个只读 Pass 处合并发射单条屏障，消除后续只读 Pass 的冗余屏障并保留完整多阶段 WAR（Write-After-Read）`src_stage` 同步范围。
  - `PlannedBarrier::to_image_barrier_desc_with_subresource` 对只读 `old_state` 将 `src_access` 规范为 `vk::AccessFlags2::NONE`（杜绝只读访问掩码写入 `srcAccessMask`），并为 `Undefined -> AttachmentWrite` 补齐 `VERTEX_SHADER` 阶段覆盖；`TransferSrc` 统一覆盖 `ALL_TRANSFER`。
  - 同一 Pass 内重复声明的完全相同访问不再发射重复自屏障。
- **非法转换与悬空依赖可定位诊断**：
  - 新增 `RenderGraphError::IncompatibleResourceAspectState`、`InvalidAccessMode` 与 `InvalidExternalInitialState`。
  - 在编译期校验资源 aspect 与状态兼容性、读写模式与状态一致性、悬空 `pin_resource_to_end` 资源 ID、越界 `external_initial_states` / `inspected_canvas`；在 `RenderGraphExecutor::execute_plan_with_external_states` 入口校验越界/重复/空句柄 `external_bindings` 以及缺少绑定对象的 `external_initial_states`。
- **测试覆盖**：
  - 新增 `crates/unbound-3d-render/tests/render_graph_barrier_hardening.rs`，覆盖只读采样/存储共享屏障合并、WAR 阶段与 `src_access` 校验、外部资源跨帧状态接力、非法状态/悬空绑定诊断及 Lavapipe Headless 集成回归。

## 迁移步骤

1. 既有通过 `CompiledRenderGraph` / `RenderGraphExecutor` 编译与执行的调用方完全向后兼容，无需调整接口签名。
2. 若调用方传入了 `external_initial_states`，请确保对应 `CanvasId` 在 `plan.canvases` 范围内、与画布 aspect 兼容，且在 `execute_plan_with_external_states` 中存在对应的非空 `external_bindings`。
3. 跨帧或多图复用外部画布时，可直接读取 `executor.last_canvas_final_state(canvas_id)` 作为下一帧 `external_initial_states` 输入。
