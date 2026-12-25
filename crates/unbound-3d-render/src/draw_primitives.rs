//! 画风中立的灵活绘制原语执行与 64 位 [`RenderLayerMask`] 筛选合批。
//!
//! 本模块不写死 `PbrVertex` 或任何固定顶点格式，完整支持 [`DrawPrimitive`] 的 5 类绘制原语：
//! - [`DrawPrimitive::FilteredInstances`]：按 64 位 [`RenderLayerMask`] 筛选并确定性合批绘制；
//! - [`DrawPrimitive::FullscreenTriangle`]：无顶点缓冲全屏三角形（`cmd_draw(3, 1, 0, 0)`）；
//! - [`DrawPrimitive::VertexPulling`]：空顶点输入布局，着色器直接从 Bindless SSBO 拉取顶点；
//! - [`DrawPrimitive::Instanced`]：显式实例化绘制；
//! - [`DrawPrimitive::Indirect`]：GPU 驱动间接绘制（`cmd_draw_indexed_indirect`）。
//!
//! 同时提供 [`record_dispatch_compute`] 统一录制 Compute Pass 调度指令。

use std::collections::BTreeMap;

use ash::vk;
use unbound_3d_core::{MaterialHandle, RenderLayerMask};

use crate::contract::bindless::BindlessBufferHandle;
use crate::contract::pass_desc::{DispatchComputeCommand, DrawCommand, DrawPrimitive};
use crate::error::{RenderError, RenderResult};
use crate::instancing::{MeshId, SceneInstance};
use crate::shader_pipeline::CompiledPipelineInfo;

/// 画风中立的可渲染实例元数据条目（用于 64 位 [`RenderLayerMask`] 筛选与材质覆盖）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderableInstanceEntry {
    /// 稳定实例逻辑标识（用于确定性排序）。
    pub instance_id: u32,
    /// 目标网格标识。
    pub mesh_id: MeshId,
    /// 64 位 CPU/场景级渲染层掩码。
    pub layer_mask: RenderLayerMask,
    /// 实例默认通用材质句柄。
    pub material: MaterialHandle,
    /// 粗粒度可见性开关。
    pub visible: bool,
    /// 实例在关联实例缓冲中的槽位索引（用于 `first_instance` 或重排索引）。
    pub buffer_slot: u32,
}

impl RenderableInstanceEntry {
    /// 从 [`SceneInstance`] 与其在实例缓冲中的槽位构造画风中立筛选条目。
    #[inline]
    #[must_use]
    pub const fn from_scene_instance(instance: &SceneInstance, buffer_slot: u32) -> Self {
        Self {
            instance_id: instance.instance_id,
            mesh_id: instance.mesh_id,
            layer_mask: instance.layer_mask,
            material: instance.material_handle,
            visible: instance.visible,
            buffer_slot,
        }
    }
}

/// 经 [`RenderLayerMask`] 过滤后的单个确定性合批绘制批次。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilteredDrawBatch {
    /// 目标网格标识。
    pub mesh_id: MeshId,
    /// 本批次最终生效的材质句柄（受 `material_override` 覆写影响）。
    pub effective_material: MaterialHandle,
    /// 本批次在重排实例缓冲中的起始索引（`first_instance`）。
    pub first_instance: u32,
    /// 本批次合并绘制的实例数量（`instance_count`）。
    pub instance_count: u32,
}

/// 纯 CPU [`RenderLayerMask`] 过滤与确定性合批结果。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilteredInstancePlan {
    /// 按确定性全序排列、通过层过滤的实例条目（其顺序与 `batches` 的 `first_instance..+instance_count` 严格一致）。
    pub matched_entries: Vec<RenderableInstanceEntry>,
    /// 合并后的同 `(mesh_id, effective_material)` 绘制批次列表。
    pub batches: Vec<FilteredDrawBatch>,
    /// 被可见性开关或 [`RenderLayerMask`] 排除的实例总数。
    pub filtered_out_count: u32,
}

/// 纯 CPU 按 64 位 [`RenderLayerMask`] 筛选实例并执行确定性合批。
///
/// 规则：
/// - 仅保留 `entry.visible && entry.layer_mask.intersects(layer_mask)` 的实例；
/// - 若 `material_override` 为 `Some(mat)`，则所有命中实例的 `effective_material` 统一覆写为 `mat`；
/// - 按 `(mesh_id, effective_material, instance_id, buffer_slot)` 全序排序后合批，确保与输入切片顺序无关。
#[must_use]
pub fn filter_and_batch_by_layer(
    entries: &[RenderableInstanceEntry],
    layer_mask: RenderLayerMask,
    material_override: Option<MaterialHandle>,
) -> FilteredInstancePlan {
    if entries.is_empty() || layer_mask.is_empty() {
        return FilteredInstancePlan {
            matched_entries: Vec::new(),
            batches: Vec::new(),
            filtered_out_count: u32::try_from(entries.len()).unwrap_or(u32::MAX),
        };
    }

    let mut matched: Vec<(RenderableInstanceEntry, MaterialHandle)> = Vec::new();
    let mut filtered_out = 0_u32;

    for &entry in entries {
        if !entry.visible || !entry.layer_mask.intersects(layer_mask) {
            filtered_out = filtered_out.saturating_add(1);
            continue;
        }
        let effective_mat = material_override.unwrap_or(entry.material);
        matched.push((entry, effective_mat));
    }

    matched.sort_unstable_by(|(a, mat_a), (b, mat_b)| {
        a.mesh_id
            .cmp(&b.mesh_id)
            .then_with(|| mat_a.cmp(mat_b))
            .then_with(|| a.instance_id.cmp(&b.instance_id))
            .then_with(|| a.buffer_slot.cmp(&b.buffer_slot))
    });

    let mut batches: Vec<FilteredDrawBatch> = Vec::new();
    let mut matched_entries = Vec::with_capacity(matched.len());

    for (idx, (entry, effective_mat)) in matched.into_iter().enumerate() {
        let slot = u32::try_from(idx).unwrap_or(u32::MAX);
        matched_entries.push(entry);

        if let Some(last) = batches.last_mut()
            && last.mesh_id == entry.mesh_id
            && last.effective_material == effective_mat
        {
            last.instance_count = last.instance_count.saturating_add(1);
            continue;
        }
        batches.push(FilteredDrawBatch {
            mesh_id: entry.mesh_id,
            effective_material: effective_mat,
            first_instance: slot,
            instance_count: 1,
        });
    }

    FilteredInstancePlan {
        matched_entries,
        batches,
        filtered_out_count: filtered_out,
    }
}

/// 纯 CPU 按 64 位 [`RenderLayerMask`] 过滤 [`SceneInstance`] 切片并返回确定性有序副本。
#[must_use]
pub fn filter_scene_instances_by_layer(
    instances: &[SceneInstance],
    layer_mask: RenderLayerMask,
) -> Vec<SceneInstance> {
    if instances.is_empty() || layer_mask.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<SceneInstance> = instances
        .iter()
        .copied()
        .filter(|inst| inst.visible && inst.layer_mask.intersects(layer_mask))
        .collect();
    out.sort_unstable_by(|a, b| {
        a.mesh_id
            .cmp(&b.mesh_id)
            .then_with(|| a.instance_id.cmp(&b.instance_id))
    });
    out
}

/// 单个网格在灵活绘制原语执行时的 GPU 缓冲绑定描述（不绑定死 `PbrVertex`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshDrawBinding {
    /// 可选顶点缓冲（`None` 表示该网格使用无顶点或 Vertex Pulling 模式）。
    pub vertex_buffer: Option<vk::Buffer>,
    /// 顶点缓冲起始字节偏移。
    pub vertex_buffer_offset: vk::DeviceSize,
    /// 可选索引缓冲（`Some` 时使用 `cmd_draw_indexed`，`None` 时按 `vertex_count` 使用 `cmd_draw`）。
    pub index_buffer: Option<vk::Buffer>,
    /// 索引缓冲起始字节偏移。
    pub index_buffer_offset: vk::DeviceSize,
    /// 索引元素类型（默认 `vk::IndexType::UINT32`）。
    pub index_type: vk::IndexType,
    /// 索引数量（当 `index_buffer` 为 `Some` 时使用）。
    pub index_count: u32,
    /// 起始索引偏移。
    pub first_index: u32,
    /// 顶点索引基准偏移。
    pub vertex_offset: i32,
    /// 非索引绘制时的顶点数量（当 `index_buffer` 为 `None` 时使用）。
    pub vertex_count: u32,
}

impl MeshDrawBinding {
    /// 构造标准索引网格绑定（`UINT32` 索引）。
    #[must_use]
    pub const fn indexed(
        vertex_buffer: Option<vk::Buffer>,
        index_buffer: vk::Buffer,
        index_count: u32,
    ) -> Self {
        Self {
            vertex_buffer,
            vertex_buffer_offset: 0,
            index_buffer: Some(index_buffer),
            index_buffer_offset: 0,
            index_type: vk::IndexType::UINT32,
            index_count,
            first_index: 0,
            vertex_offset: 0,
            vertex_count: 0,
        }
    }

    /// 构造非索引网格绑定（仅顶点缓冲或程序化顶点数）。
    #[must_use]
    pub const fn non_indexed(vertex_buffer: Option<vk::Buffer>, vertex_count: u32) -> Self {
        Self {
            vertex_buffer,
            vertex_buffer_offset: 0,
            index_buffer: None,
            index_buffer_offset: 0,
            index_type: vk::IndexType::UINT32,
            index_count: 0,
            first_index: 0,
            vertex_offset: 0,
            vertex_count,
        }
    }
}

/// 供 [`DrawPrimitive::FilteredInstances`] 使用的实例数据源与可选实例缓冲绑定。
#[derive(Debug, Clone, Copy)]
pub struct FilteredInstanceSource<'a> {
    /// 候选实例元数据切片。
    pub entries: &'a [RenderableInstanceEntry],
    /// 可选逐实例顶点缓冲（绑定至 `instance_binding_index`，`None` 时仅按 `buffer_slot` 透传 `first_instance`）。
    pub instance_buffer: Option<vk::Buffer>,
    /// 实例缓冲绑定的顶点流槽位编号（默认 `1`，若网格无 VBO 可设为 `0`）。
    pub instance_binding_index: u32,
}

/// 灵活绘制原语执行期所需的最小资源解析接口（解耦 Bindless 池与网格显存池具体实现）。
pub trait DrawResourceResolver {
    /// 解析网格标识对应的 GPU 缓冲绑定。
    fn resolve_mesh(&self, mesh_id: MeshId) -> Option<MeshDrawBinding>;

    /// 解析 Bindless SSBO/Indirect/Instance 缓冲句柄对应的 `vk::Buffer`。
    fn resolve_buffer(&self, handle: BindlessBufferHandle) -> Option<vk::Buffer>;

    /// 返回当前 Pass 可用的候选实例源（供 [`DrawPrimitive::FilteredInstances`] 筛选）。
    fn filtered_instances(&self) -> Option<FilteredInstanceSource<'_>> {
        None
    }
}

/// 轻量内置资源解析表（供策略执行器与端到端测试直接注册网格、缓冲与候选实例）。
#[derive(Debug, Default)]
pub struct SimpleDrawResourceTable {
    meshes: BTreeMap<MeshId, MeshDrawBinding>,
    buffers: BTreeMap<BindlessBufferHandle, vk::Buffer>,
    instances: Vec<RenderableInstanceEntry>,
    instance_buffer: Option<vk::Buffer>,
    instance_binding_index: u32,
}

impl SimpleDrawResourceTable {
    /// 创建空资源解析表（默认实例缓冲绑定槽位为 `1`）。
    #[must_use]
    pub fn new() -> Self {
        Self {
            meshes: BTreeMap::new(),
            buffers: BTreeMap::new(),
            instances: Vec::new(),
            instance_buffer: None,
            instance_binding_index: 1,
        }
    }

    /// 注册或替换指定 [`MeshId`] 的 GPU 缓冲绑定。
    pub fn insert_mesh(&mut self, mesh_id: MeshId, binding: MeshDrawBinding) {
        self.meshes.insert(mesh_id, binding);
    }

    /// 注册或替换指定 [`BindlessBufferHandle`] 的 `vk::Buffer`。
    pub fn insert_buffer(&mut self, handle: BindlessBufferHandle, buffer: vk::Buffer) {
        self.buffers.insert(handle, buffer);
    }

    /// 配置供 [`DrawPrimitive::FilteredInstances`] 使用的候选实例列表与可选实例缓冲。
    pub fn set_filtered_instances(
        &mut self,
        entries: Vec<RenderableInstanceEntry>,
        instance_buffer: Option<vk::Buffer>,
        instance_binding_index: u32,
    ) {
        self.instances = entries;
        self.instance_buffer = instance_buffer;
        self.instance_binding_index = instance_binding_index;
    }
}

impl DrawResourceResolver for SimpleDrawResourceTable {
    fn resolve_mesh(&self, mesh_id: MeshId) -> Option<MeshDrawBinding> {
        self.meshes.get(&mesh_id).copied()
    }

    fn resolve_buffer(&self, handle: BindlessBufferHandle) -> Option<vk::Buffer> {
        self.buffers.get(&handle).copied()
    }

    fn filtered_instances(&self) -> Option<FilteredInstanceSource<'_>> {
        Some(FilteredInstanceSource {
            entries: &self.instances,
            instance_buffer: self.instance_buffer,
            instance_binding_index: self.instance_binding_index,
        })
    }
}

/// 单条绘制指令录制后的执行统计。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrawExecutionStats {
    /// 实际录制到 CommandBuffer 的绘制调用次数（`cmd_draw*`）。
    pub draw_calls: u32,
    /// 实际参与绘制的实例总数（注：[`DrawPrimitive::Indirect`] 的实例数由 GPU 间接缓冲决定，CPU 侧记为 `0`）。
    pub instances_drawn: u32,
    /// 被 `RenderLayerMask` 或可见性过滤掉的实例总数。
    pub filtered_out_instances: u32,
}

/// 校验 Push Constants 长度与对齐要求（纯 CPU）。
pub fn validate_push_constant_slice(
    push_constants: &[u8],
    pipeline_push_constant_size: u32,
) -> RenderResult<()> {
    if push_constants.len() > pipeline_push_constant_size as usize {
        return Err(RenderError::InvalidInput(format!(
            "push_constants byte length ({}) exceeds pipeline push_constant_size ({pipeline_push_constant_size})",
            push_constants.len()
        )));
    }
    if !push_constants.len().is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "push_constants byte length ({}) must be 4-byte aligned",
            push_constants.len()
        )));
    }
    Ok(())
}

/// 校验 [`DrawPrimitive::Indirect`] 的步长与字节偏移合法性（纯 CPU）。
///
/// `is_indexed` 为 `true` 时按 `vk::DrawIndexedIndirectCommand`（20 字节）校验最小步长，
/// 为 `false` 时按 `vk::DrawIndirectCommand`（16 字节）校验最小步长。
pub fn validate_indirect_draw_params(
    offset_bytes: u64,
    draw_count: u32,
    stride_bytes: u32,
    is_indexed: bool,
) -> RenderResult<()> {
    if !offset_bytes.is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "indirect draw offset_bytes ({offset_bytes}) must be 4-byte aligned"
        )));
    }
    let min_stride_usize = if is_indexed {
        core::mem::size_of::<vk::DrawIndexedIndirectCommand>()
    } else {
        core::mem::size_of::<vk::DrawIndirectCommand>()
    };
    let min_stride = u32::try_from(min_stride_usize).unwrap_or(20);
    if draw_count > 1 && (stride_bytes < min_stride || !stride_bytes.is_multiple_of(4)) {
        return Err(RenderError::InvalidInput(format!(
            "indirect draw stride_bytes ({stride_bytes}) must be 4-byte aligned and >= {min_stride} when draw_count ({draw_count}) > 1"
        )));
    }
    Ok(())
}

/// 录制单条 [`DrawCommand`]：绑定 Graphics PSO、推送 Push Constants 并执行对应的 [`DrawPrimitive`]。
pub fn record_draw_command(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipeline_info: &CompiledPipelineInfo,
    draw: &DrawCommand,
    resolver: &dyn DrawResourceResolver,
) -> RenderResult<DrawExecutionStats> {
    record_draw_primitive(
        device,
        cmd,
        pipeline_info,
        &draw.primitive,
        &draw.push_constants,
        resolver,
    )
}

/// 绑定 Graphics PSO、推送可选 Push Constants 并按 [`DrawPrimitive`] 录制 GPU 绘制指令。
pub fn record_draw_primitive(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipeline_info: &CompiledPipelineInfo,
    primitive: &DrawPrimitive,
    push_constants: &[u8],
    resolver: &dyn DrawResourceResolver,
) -> RenderResult<DrawExecutionStats> {
    if pipeline_info.bind_point != vk::PipelineBindPoint::GRAPHICS {
        return Err(RenderError::InvalidInput(
            "cannot record graphics DrawPrimitive with a non-graphics pipeline".to_owned(),
        ));
    }
    validate_push_constant_slice(push_constants, pipeline_info.push_constant_size)?;

    unsafe {
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline_info.pipeline);
        if !push_constants.is_empty() {
            device.cmd_push_constants(
                cmd,
                pipeline_info.layout,
                pipeline_info.push_constant_stages,
                0,
                push_constants,
            );
        }
    }

    match *primitive {
        DrawPrimitive::FullscreenTriangle => {
            unsafe {
                device.cmd_draw(cmd, 3, 1, 0, 0);
            }
            Ok(DrawExecutionStats {
                draw_calls: 1,
                instances_drawn: 1,
                filtered_out_instances: 0,
            })
        }
        DrawPrimitive::VertexPulling {
            vertex_count,
            instance_count,
            buffer,
        } => {
            if !buffer.is_valid() {
                return Err(RenderError::InvalidInput(
                    "VertexPulling requires a valid BindlessBufferHandle".to_owned(),
                ));
            }
            let vk_buf = resolver.resolve_buffer(buffer).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "VertexPulling buffer handle {buffer} is not bound in resource resolver"
                ))
            })?;
            if vk_buf == vk::Buffer::null() {
                return Err(RenderError::InvalidInput(format!(
                    "VertexPulling buffer handle {buffer} resolved to null vk::Buffer"
                )));
            }
            if vertex_count == 0 || instance_count == 0 {
                return Ok(DrawExecutionStats::default());
            }
            unsafe {
                device.cmd_draw(cmd, vertex_count, instance_count, 0, 0);
            }
            Ok(DrawExecutionStats {
                draw_calls: 1,
                instances_drawn: instance_count,
                filtered_out_instances: 0,
            })
        }
        DrawPrimitive::Instanced {
            mesh_id,
            instance_buffer,
            instance_count,
            first_instance,
        } => {
            if !instance_buffer.is_valid() {
                return Err(RenderError::InvalidInput(
                    "Instanced draw requires a valid instance_buffer handle".to_owned(),
                ));
            }
            let mesh = resolver.resolve_mesh(mesh_id).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "Instanced draw mesh_id {} not found in resource resolver",
                    mesh_id.raw()
                ))
            })?;
            let inst_buf = resolver.resolve_buffer(instance_buffer).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "Instanced draw instance_buffer {instance_buffer} not found in resource resolver"
                ))
            })?;
            if inst_buf == vk::Buffer::null() {
                return Err(RenderError::InvalidInput(format!(
                    "Instanced draw instance_buffer {instance_buffer} resolved to null vk::Buffer"
                )));
            }
            if instance_count == 0 {
                return Ok(DrawExecutionStats::default());
            }

            bind_mesh_and_optional_instance_buffers(device, cmd, mesh, Some((inst_buf, 1)));
            let emitted = emit_mesh_draw(device, cmd, mesh, instance_count, first_instance);
            Ok(DrawExecutionStats {
                draw_calls: u32::from(emitted),
                instances_drawn: if emitted { instance_count } else { 0 },
                filtered_out_instances: 0,
            })
        }
        DrawPrimitive::Indirect {
            mesh_id,
            indirect_buffer,
            offset_bytes,
            draw_count,
            stride_bytes,
        } => {
            if !indirect_buffer.is_valid() {
                return Err(RenderError::InvalidInput(
                    "Indirect draw requires a valid indirect_buffer handle".to_owned(),
                ));
            }
            let mesh = resolver.resolve_mesh(mesh_id).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "Indirect draw mesh_id {} not found in resource resolver",
                    mesh_id.raw()
                ))
            })?;
            validate_indirect_draw_params(
                offset_bytes,
                draw_count,
                stride_bytes,
                mesh.index_buffer.is_some(),
            )?;

            let ind_buf = resolver.resolve_buffer(indirect_buffer).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "Indirect draw indirect_buffer {indirect_buffer} not found in resource resolver"
                ))
            })?;
            if ind_buf == vk::Buffer::null() {
                return Err(RenderError::InvalidInput(format!(
                    "Indirect draw indirect_buffer {indirect_buffer} resolved to null vk::Buffer"
                )));
            }
            if draw_count == 0 {
                return Ok(DrawExecutionStats::default());
            }

            bind_mesh_and_optional_instance_buffers(device, cmd, mesh, None);
            if mesh.index_buffer.is_some() {
                unsafe {
                    device.cmd_draw_indexed_indirect(
                        cmd,
                        ind_buf,
                        offset_bytes,
                        draw_count,
                        stride_bytes,
                    );
                }
            } else {
                unsafe {
                    device.cmd_draw_indirect(cmd, ind_buf, offset_bytes, draw_count, stride_bytes);
                }
            }
            Ok(DrawExecutionStats {
                draw_calls: draw_count,
                instances_drawn: 0,
                filtered_out_instances: 0,
            })
        }
        DrawPrimitive::FilteredInstances {
            layer_mask,
            material_override,
        } => {
            let source = resolver.filtered_instances().ok_or_else(|| {
                RenderError::InvalidInput(
                    "FilteredInstances draw requires a resource resolver with filtered_instances()"
                        .to_owned(),
                )
            })?;
            let plan = filter_and_batch_by_layer(source.entries, layer_mask, material_override);
            if plan.matched_entries.is_empty() {
                return Ok(DrawExecutionStats {
                    draw_calls: 0,
                    instances_drawn: 0,
                    filtered_out_instances: plan.filtered_out_count,
                });
            }

            let mut draw_calls = 0_u32;
            let mut instances_drawn = 0_u32;

            // 为保证原始实例缓冲的 `buffer_slot` 无需重排即可精确命中，将同一批次中 `buffer_slot` 连续的区间合批绘制，
            // 非连续槽位自动切分为最小连续段，确保过滤后的每个实例严格对应其在实例缓冲中的真实槽位。
            for batch in &plan.batches {
                let mesh = resolver.resolve_mesh(batch.mesh_id).ok_or_else(|| {
                    RenderError::InvalidInput(format!(
                        "FilteredInstances mesh_id {} not found in resource resolver",
                        batch.mesh_id.raw()
                    ))
                })?;
                let inst_binding = source
                    .instance_buffer
                    .map(|buf| (buf, source.instance_binding_index));
                bind_mesh_and_optional_instance_buffers(device, cmd, mesh, inst_binding);

                let start = batch.first_instance as usize;
                let Some(end) = start.checked_add(batch.instance_count as usize) else {
                    continue;
                };
                let Some(slice) = plan.matched_entries.get(start..end) else {
                    continue;
                };
                let Some((first, rest)) = slice.split_first() else {
                    continue;
                };

                let mut run_start_slot = first.buffer_slot;
                let mut run_len = 1_u32;

                for entry in rest {
                    if entry.buffer_slot == run_start_slot.saturating_add(run_len) {
                        run_len = run_len.saturating_add(1);
                    } else {
                        if emit_mesh_draw(device, cmd, mesh, run_len, run_start_slot) {
                            draw_calls = draw_calls.saturating_add(1);
                            instances_drawn = instances_drawn.saturating_add(run_len);
                        }
                        run_start_slot = entry.buffer_slot;
                        run_len = 1;
                    }
                }
                if emit_mesh_draw(device, cmd, mesh, run_len, run_start_slot) {
                    draw_calls = draw_calls.saturating_add(1);
                    instances_drawn = instances_drawn.saturating_add(run_len);
                }
            }

            Ok(DrawExecutionStats {
                draw_calls,
                instances_drawn,
                filtered_out_instances: plan.filtered_out_count,
            })
        }
    }
}

/// 绑定网格的可选顶点缓冲、可选实例缓冲与可选索引缓冲。
fn bind_mesh_and_optional_instance_buffers(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    mesh: MeshDrawBinding,
    instance_buffer: Option<(vk::Buffer, u32)>,
) {
    unsafe {
        if let Some(vbo) = mesh.vertex_buffer {
            device.cmd_bind_vertex_buffers(cmd, 0, &[vbo], &[mesh.vertex_buffer_offset]);
        }
        if let Some((inst_buf, binding_idx)) = instance_buffer {
            device.cmd_bind_vertex_buffers(cmd, binding_idx, &[inst_buf], &[0]);
        }
        if let Some(ibo) = mesh.index_buffer {
            device.cmd_bind_index_buffer(cmd, ibo, mesh.index_buffer_offset, mesh.index_type);
        }
    }
}

/// 按网格绑定类型发射 `cmd_draw_indexed` 或 `cmd_draw`，返回是否实际发射了绘制调用。
fn emit_mesh_draw(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    mesh: MeshDrawBinding,
    instance_count: u32,
    first_instance: u32,
) -> bool {
    if instance_count == 0 {
        return false;
    }
    if mesh.index_buffer.is_some() {
        if mesh.index_count == 0 {
            return false;
        }
        unsafe {
            device.cmd_draw_indexed(
                cmd,
                mesh.index_count,
                instance_count,
                mesh.first_index,
                mesh.vertex_offset,
                first_instance,
            );
        }
        true
    } else {
        if mesh.vertex_count == 0 {
            return false;
        }
        unsafe {
            device.cmd_draw(cmd, mesh.vertex_count, instance_count, 0, first_instance);
        }
        true
    }
}

/// 录制单条 [`DispatchComputeCommand`]：绑定 Compute PSO、推送 Push Constants 并执行 `cmd_dispatch`。
pub fn record_dispatch_compute(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipeline_info: &CompiledPipelineInfo,
    dispatch: &DispatchComputeCommand,
) -> RenderResult<()> {
    if pipeline_info.bind_point != vk::PipelineBindPoint::COMPUTE {
        return Err(RenderError::InvalidInput(
            "cannot record DispatchCompute with a non-compute pipeline".to_owned(),
        ));
    }
    validate_push_constant_slice(&dispatch.push_constants, pipeline_info.push_constant_size)?;
    if dispatch.group_count.contains(&0) {
        return Err(RenderError::InvalidInput(format!(
            "DispatchCompute group_count {:?} dimensions must all be >= 1",
            dispatch.group_count
        )));
    }

    unsafe {
        device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline_info.pipeline);
        if !dispatch.push_constants.is_empty() {
            device.cmd_push_constants(
                cmd,
                pipeline_info.layout,
                pipeline_info.push_constant_stages,
                0,
                &dispatch.push_constants,
            );
        }
        device.cmd_dispatch(
            cmd,
            dispatch.group_count[0],
            dispatch.group_count[1],
            dispatch.group_count[2],
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{Mat4, MaterialHandle, RenderLayerMask};

    use super::{
        RenderableInstanceEntry, filter_and_batch_by_layer, filter_scene_instances_by_layer,
        validate_indirect_draw_params, validate_push_constant_slice,
    };
    use crate::instancing::{MeshId, SceneInstance};

    #[test]
    fn layer_mask_filtering_handles_high_bits_overrides_visibility_and_determinism() {
        let entries = vec![
            RenderableInstanceEntry {
                instance_id: 30,
                mesh_id: MeshId::new(2),
                layer_mask: RenderLayerMask::layer(63),
                material: MaterialHandle::new(10),
                visible: true,
                buffer_slot: 0,
            },
            RenderableInstanceEntry {
                instance_id: 10,
                mesh_id: MeshId::new(1),
                layer_mask: RenderLayerMask::DEFAULT,
                material: MaterialHandle::new(5),
                visible: true,
                buffer_slot: 1,
            },
            RenderableInstanceEntry {
                instance_id: 20,
                mesh_id: MeshId::new(1),
                layer_mask: RenderLayerMask::layer(1),
                material: MaterialHandle::new(5),
                visible: true,
                buffer_slot: 2,
            },
            RenderableInstanceEntry {
                instance_id: 40,
                mesh_id: MeshId::new(1),
                layer_mask: RenderLayerMask::layer(63),
                material: MaterialHandle::new(5),
                visible: false,
                buffer_slot: 3,
            },
        ];

        // 仅筛选第 0 层与第 63 层：命中 instance 10 与 30；排除 layer 1 与不可见实例 40。
        let mask = RenderLayerMask::DEFAULT | RenderLayerMask::layer(63);
        let plan = filter_and_batch_by_layer(&entries, mask, None);
        assert_eq!(plan.filtered_out_count, 2);
        assert_eq!(plan.matched_entries.len(), 2);
        assert_eq!(plan.matched_entries[0].instance_id, 10);
        assert_eq!(plan.matched_entries[1].instance_id, 30);
        assert_eq!(plan.batches.len(), 2);
        assert_eq!(plan.batches[0].mesh_id, MeshId::new(1));
        assert_eq!(plan.batches[0].effective_material, MaterialHandle::new(5));
        assert_eq!(plan.batches[1].mesh_id, MeshId::new(2));
        assert_eq!(plan.batches[1].effective_material, MaterialHandle::new(10));

        // 输入反序应产出逐项一致的结果（确定性全序）。
        let reversed: Vec<_> = entries.iter().copied().rev().collect();
        let plan_rev = filter_and_batch_by_layer(&reversed, mask, None);
        assert_eq!(plan_rev, plan);

        // 材质覆盖应统一覆写所有命中批次的 effective_material，并合并同 mesh 批次。
        let override_mat = MaterialHandle::new(99);
        let plan_override =
            filter_and_batch_by_layer(&entries, RenderLayerMask::ALL, Some(override_mat));
        assert_eq!(plan_override.filtered_out_count, 1);
        assert_eq!(plan_override.batches.len(), 2);
        assert_eq!(plan_override.batches[0].mesh_id, MeshId::new(1));
        assert_eq!(plan_override.batches[0].instance_count, 2);
        assert_eq!(plan_override.batches[0].effective_material, override_mat);
        assert_eq!(plan_override.batches[1].effective_material, override_mat);

        // 空掩码应过滤全部实例。
        let empty_plan = filter_and_batch_by_layer(&entries, RenderLayerMask::EMPTY, None);
        assert!(empty_plan.matched_entries.is_empty());
        assert_eq!(empty_plan.filtered_out_count, 4);
    }

    #[test]
    fn scene_instance_layer_filter_and_parameter_validators_behave_as_expected() {
        let instances = vec![
            SceneInstance::new(2, MeshId::new(1), Mat4::IDENTITY)
                .with_layer_mask(RenderLayerMask::layer(5)),
            SceneInstance::new(1, MeshId::new(1), Mat4::IDENTITY)
                .with_layer_mask(RenderLayerMask::DEFAULT | RenderLayerMask::layer(5)),
            SceneInstance::new(3, MeshId::new(1), Mat4::IDENTITY)
                .with_layer_mask(RenderLayerMask::layer(5))
                .with_visible(false),
        ];
        let filtered = filter_scene_instances_by_layer(&instances, RenderLayerMask::layer(5));
        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].instance_id, 1);
        assert_eq!(filtered[1].instance_id, 2);

        assert!(validate_push_constant_slice(&[0_u8; 16], 16).is_ok());
        assert!(validate_push_constant_slice(&[0_u8; 20], 16).is_err());
        assert!(validate_push_constant_slice(&[0_u8; 6], 16).is_err());

        assert!(validate_indirect_draw_params(0, 1, 0, true).is_ok());
        assert!(validate_indirect_draw_params(0, 2, 20, true).is_ok());
        assert!(validate_indirect_draw_params(2, 1, 20, true).is_err());
        assert!(validate_indirect_draw_params(0, 2, 16, true).is_err());
        assert!(validate_indirect_draw_params(0, 2, 16, false).is_ok());
        assert!(validate_indirect_draw_params(0, 2, 12, false).is_err());
    }
}
