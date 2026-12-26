use std::collections::BTreeMap;

use ash::vk;
use unbound_3d_core::{AlphaMode, MaterialHandle, RenderLayerMask};

use crate::batching::{DrawSortKey, RenderPassBucket};
use crate::contract::bindless::BindlessBufferHandle;
use crate::contract::pass_desc::{
    AlphaModeFilter, DispatchComputeCommand, DispatchComputeIndirectCommand, DrawCommand,
    DrawPrimitive, DrawSortMode,
};
use crate::error::{RenderError, RenderResult};
use crate::instancing::{MeshId, SceneInstance};
use crate::shader_pipeline::CompiledPipelineInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortedInstanceMetadata {
    pub pass_bucket: RenderPassBucket,
    pub quantized_depth: u16,
    pub cast_shadow: bool,
    pub alpha_mode: AlphaModeFilter,
}

impl Default for SortedInstanceMetadata {
    #[inline]
    fn default() -> Self {
        Self {
            pass_bucket: RenderPassBucket::Opaque,
            quantized_depth: 0,
            cast_shadow: true,
            alpha_mode: AlphaModeFilter::Opaque,
        }
    }
}

impl SortedInstanceMetadata {
    #[inline]
    #[must_use]
    pub const fn new(pass_bucket: RenderPassBucket, quantized_depth: u16) -> Self {
        Self {
            pass_bucket,
            quantized_depth,
            cast_shadow: true,
            alpha_mode: AlphaModeFilter::from_pass_bucket(pass_bucket),
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_cast_shadow(mut self, cast_shadow: bool) -> Self {
        self.cast_shadow = cast_shadow;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha_mode(mut self, mode: AlphaMode) -> Self {
        self.alpha_mode = AlphaModeFilter::from_alpha_mode(mode);
        self.pass_bucket = RenderPassBucket::from_alpha_mode(mode);
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha_mode_filter(mut self, alpha_mode: AlphaModeFilter) -> Self {
        self.alpha_mode = alpha_mode;
        self
    }

    #[must_use]
    pub fn from_scene_instance(
        instance: &SceneInstance,
        camera_pos: [f32; 3],
        max_distance: f32,
    ) -> Self {
        let tx = instance.model_matrix[3][0];
        let ty = instance.model_matrix[3][1];
        let tz = instance.model_matrix[3][2];
        let dx = tx - camera_pos[0];
        let dy = ty - camera_pos[1];
        let dz = tz - camera_pos[2];
        let distance = (dx * dx + dy * dy + dz * dz).sqrt();
        Self {
            pass_bucket: instance.pass_bucket,
            quantized_depth: DrawSortKey::quantize_depth_u16(distance, max_distance),
            cast_shadow: instance.cast_shadow,
            alpha_mode: AlphaModeFilter::from_pass_bucket(instance.pass_bucket),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InstanceFilterCriteria {
    pub layer_mask: RenderLayerMask,
    pub material_override: Option<MaterialHandle>,
    pub pass_bucket: Option<RenderPassBucket>,
    pub sort_mode: DrawSortMode,
    pub cast_shadow_only: bool,
    pub alpha_filter: Option<AlphaModeFilter>,
}

impl Default for InstanceFilterCriteria {
    #[inline]
    fn default() -> Self {
        Self::new(RenderLayerMask::ALL)
    }
}

impl InstanceFilterCriteria {
    #[inline]
    #[must_use]
    pub const fn new(layer_mask: RenderLayerMask) -> Self {
        Self {
            layer_mask,
            material_override: None,
            pass_bucket: None,
            sort_mode: DrawSortMode::BatchCoherent,
            cast_shadow_only: false,
            alpha_filter: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_material_override(
        mut self,
        material_override: Option<MaterialHandle>,
    ) -> Self {
        self.material_override = material_override;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_pass_bucket(mut self, pass_bucket: Option<RenderPassBucket>) -> Self {
        self.pass_bucket = pass_bucket;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_sort_mode(mut self, sort_mode: DrawSortMode) -> Self {
        self.sort_mode = sort_mode;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_cast_shadow_only(mut self, cast_shadow_only: bool) -> Self {
        self.cast_shadow_only = cast_shadow_only;
        self
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha_filter(mut self, alpha_filter: Option<AlphaModeFilter>) -> Self {
        self.alpha_filter = alpha_filter;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RenderableInstanceEntry {
    pub instance_id: u32,
    pub mesh_id: MeshId,
    pub layer_mask: RenderLayerMask,
    pub material: MaterialHandle,
    pub visible: bool,
    pub buffer_slot: u32,
}

impl RenderableInstanceEntry {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FilteredDrawBatch {
    pub mesh_id: MeshId,
    pub effective_material: MaterialHandle,
    pub first_instance: u32,
    pub instance_count: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FilteredInstancePlan {
    pub matched_entries: Vec<RenderableInstanceEntry>,
    pub batches: Vec<FilteredDrawBatch>,
    pub filtered_out_count: u32,
}

#[must_use]
pub fn filter_and_batch_by_layer(
    entries: &[RenderableInstanceEntry],
    layer_mask: RenderLayerMask,
    material_override: Option<MaterialHandle>,
) -> FilteredInstancePlan {
    filter_and_sort_instances(
        entries,
        None,
        layer_mask,
        material_override,
        None,
        DrawSortMode::BatchCoherent,
    )
}

#[must_use]
pub fn filter_and_sort_instances(
    entries: &[RenderableInstanceEntry],
    metadata: Option<&[SortedInstanceMetadata]>,
    layer_mask: RenderLayerMask,
    material_override: Option<MaterialHandle>,
    pass_bucket: Option<RenderPassBucket>,
    sort_mode: DrawSortMode,
) -> FilteredInstancePlan {
    let criteria = InstanceFilterCriteria::new(layer_mask)
        .with_material_override(material_override)
        .with_pass_bucket(pass_bucket)
        .with_sort_mode(sort_mode);
    filter_and_sort_instances_with_criteria(entries, metadata, &criteria)
}

#[must_use]
pub fn filter_and_sort_instances_with_criteria(
    entries: &[RenderableInstanceEntry],
    metadata: Option<&[SortedInstanceMetadata]>,
    criteria: &InstanceFilterCriteria,
) -> FilteredInstancePlan {
    if entries.is_empty() || criteria.layer_mask.is_empty() {
        return FilteredInstancePlan {
            matched_entries: Vec::new(),
            batches: Vec::new(),
            filtered_out_count: u32::try_from(entries.len()).unwrap_or(u32::MAX),
        };
    }

    let mut matched: Vec<(
        RenderableInstanceEntry,
        MaterialHandle,
        SortedInstanceMetadata,
    )> = Vec::new();
    let mut filtered_out = 0_u32;

    for (idx, &entry) in entries.iter().enumerate() {
        let meta = metadata
            .and_then(|slice| slice.get(idx).copied())
            .unwrap_or_default();
        if !entry.visible
            || !entry.layer_mask.intersects(criteria.layer_mask)
            || (criteria.cast_shadow_only && !meta.cast_shadow)
            || criteria
                .pass_bucket
                .is_some_and(|required| meta.pass_bucket != required)
            || criteria
                .alpha_filter
                .is_some_and(|required| !required.matches_category(meta.alpha_mode))
        {
            filtered_out = filtered_out.saturating_add(1);
            continue;
        }
        let effective_mat = criteria.material_override.unwrap_or(entry.material);
        matched.push((entry, effective_mat, meta));
    }

    matched.sort_unstable_by(|(a, mat_a, meta_a), (b, mat_b, meta_b)| {
        let mat_a_u16 = (mat_a.raw() & 0xFFFF) as u16;
        let mat_b_u16 = (mat_b.raw() & 0xFFFF) as u16;
        match criteria.sort_mode {
            DrawSortMode::BatchCoherent => meta_a
                .pass_bucket
                .cmp(&meta_b.pass_bucket)
                .then_with(|| a.mesh_id.cmp(&b.mesh_id))
                .then_with(|| mat_a.cmp(mat_b))
                .then_with(|| a.instance_id.cmp(&b.instance_id))
                .then_with(|| a.buffer_slot.cmp(&b.buffer_slot)),
            DrawSortMode::FrontToBack => {
                let key_a = DrawSortKey::encode(
                    meta_a.pass_bucket,
                    0,
                    mat_a_u16,
                    a.mesh_id,
                    0,
                    meta_a.quantized_depth,
                );
                let key_b = DrawSortKey::encode(
                    meta_b.pass_bucket,
                    0,
                    mat_b_u16,
                    b.mesh_id,
                    0,
                    meta_b.quantized_depth,
                );
                meta_a
                    .pass_bucket
                    .cmp(&meta_b.pass_bucket)
                    .then_with(|| meta_a.quantized_depth.cmp(&meta_b.quantized_depth))
                    .then_with(|| key_a.cmp(&key_b))
                    .then_with(|| a.instance_id.cmp(&b.instance_id))
                    .then_with(|| a.buffer_slot.cmp(&b.buffer_slot))
            }
            DrawSortMode::BackToFront => {
                let key_a = DrawSortKey::encode(
                    RenderPassBucket::Transparent,
                    0,
                    mat_a_u16,
                    a.mesh_id,
                    0,
                    meta_a.quantized_depth,
                );
                let key_b = DrawSortKey::encode(
                    RenderPassBucket::Transparent,
                    0,
                    mat_b_u16,
                    b.mesh_id,
                    0,
                    meta_b.quantized_depth,
                );
                key_a
                    .cmp(&key_b)
                    .then_with(|| meta_a.pass_bucket.cmp(&meta_b.pass_bucket))
                    .then_with(|| a.instance_id.cmp(&b.instance_id))
                    .then_with(|| a.buffer_slot.cmp(&b.buffer_slot))
            }
        }
    });

    let mut batches: Vec<FilteredDrawBatch> = Vec::new();
    let mut matched_entries = Vec::with_capacity(matched.len());

    for (idx, (entry, effective_mat, _meta)) in matched.into_iter().enumerate() {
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

#[must_use]
pub fn filter_scene_instances_by_layer(
    instances: &[SceneInstance],
    layer_mask: RenderLayerMask,
) -> Vec<SceneInstance> {
    filter_scene_instances_by_layer_and_shadow(instances, layer_mask, false, None)
}

#[must_use]
pub fn filter_scene_instances_by_layer_and_shadow(
    instances: &[SceneInstance],
    layer_mask: RenderLayerMask,
    cast_shadow_only: bool,
    alpha_filter: Option<AlphaModeFilter>,
) -> Vec<SceneInstance> {
    if instances.is_empty() || layer_mask.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<SceneInstance> = instances
        .iter()
        .copied()
        .filter(|inst| {
            inst.visible
                && inst.layer_mask.intersects(layer_mask)
                && (!cast_shadow_only || inst.cast_shadow)
                && alpha_filter
                    .is_none_or(|required| required.matches_pass_bucket(inst.pass_bucket))
        })
        .collect();
    out.sort_unstable_by(|a, b| {
        a.mesh_id
            .cmp(&b.mesh_id)
            .then_with(|| a.instance_id.cmp(&b.instance_id))
    });
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshDrawBinding {
    pub vertex_buffer: Option<vk::Buffer>,
    pub vertex_buffer_offset: vk::DeviceSize,
    pub index_buffer: Option<vk::Buffer>,
    pub index_buffer_offset: vk::DeviceSize,
    pub index_type: vk::IndexType,
    pub index_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub vertex_count: u32,
}

impl MeshDrawBinding {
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

#[derive(Debug, Clone, Copy)]
pub struct FilteredInstanceSource<'a> {
    pub entries: &'a [RenderableInstanceEntry],
    pub instance_buffer: Option<vk::Buffer>,
    pub instance_binding_index: u32,
}

pub trait DrawResourceResolver {
    fn resolve_mesh(&self, mesh_id: MeshId) -> Option<MeshDrawBinding>;

    fn resolve_buffer(&self, handle: BindlessBufferHandle) -> Option<vk::Buffer>;

    fn filtered_instances(&self) -> Option<FilteredInstanceSource<'_>> {
        None
    }

    fn filtered_instance_metadata(&self) -> Option<&[SortedInstanceMetadata]> {
        None
    }
}

#[derive(Debug, Default)]
pub struct SimpleDrawResourceTable {
    meshes: BTreeMap<MeshId, MeshDrawBinding>,
    buffers: BTreeMap<BindlessBufferHandle, vk::Buffer>,
    instances: Vec<RenderableInstanceEntry>,
    instance_metadata: Vec<SortedInstanceMetadata>,
    instance_buffer: Option<vk::Buffer>,
    instance_binding_index: u32,
}

impl SimpleDrawResourceTable {
    #[must_use]
    pub fn new() -> Self {
        Self {
            meshes: BTreeMap::new(),
            buffers: BTreeMap::new(),
            instances: Vec::new(),
            instance_metadata: Vec::new(),
            instance_buffer: None,
            instance_binding_index: 1,
        }
    }

    pub fn insert_mesh(&mut self, mesh_id: MeshId, binding: MeshDrawBinding) {
        self.meshes.insert(mesh_id, binding);
    }

    pub fn insert_buffer(&mut self, handle: BindlessBufferHandle, buffer: vk::Buffer) {
        self.buffers.insert(handle, buffer);
    }

    pub fn set_filtered_instances(
        &mut self,
        entries: Vec<RenderableInstanceEntry>,
        instance_buffer: Option<vk::Buffer>,
        instance_binding_index: u32,
    ) {
        self.instances = entries;
        self.instance_metadata.clear();
        self.instance_buffer = instance_buffer;
        self.instance_binding_index = instance_binding_index;
    }

    pub fn set_filtered_instances_with_metadata(
        &mut self,
        entries: Vec<RenderableInstanceEntry>,
        metadata: Vec<SortedInstanceMetadata>,
        instance_buffer: Option<vk::Buffer>,
        instance_binding_index: u32,
    ) {
        self.instances = entries;
        self.instance_metadata = metadata;
        self.instance_buffer = instance_buffer;
        self.instance_binding_index = instance_binding_index;
    }

    pub fn set_scene_instances(
        &mut self,
        scene_instances: &[SceneInstance],
        camera_pos: [f32; 3],
        max_distance: f32,
        instance_buffer: Option<vk::Buffer>,
        instance_binding_index: u32,
    ) {
        let mut entries = Vec::with_capacity(scene_instances.len());
        let mut metadata = Vec::with_capacity(scene_instances.len());
        for (idx, inst) in scene_instances.iter().enumerate() {
            let slot = u32::try_from(idx).unwrap_or(u32::MAX);
            entries.push(RenderableInstanceEntry::from_scene_instance(inst, slot));
            metadata.push(SortedInstanceMetadata::from_scene_instance(
                inst,
                camera_pos,
                max_distance,
            ));
        }
        self.set_filtered_instances_with_metadata(
            entries,
            metadata,
            instance_buffer,
            instance_binding_index,
        );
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

    fn filtered_instance_metadata(&self) -> Option<&[SortedInstanceMetadata]> {
        if self.instance_metadata.is_empty() {
            None
        } else {
            Some(&self.instance_metadata)
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrawExecutionStats {
    pub draw_calls: u32,
    pub instances_drawn: u32,
    pub filtered_out_instances: u32,
}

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
        DrawPrimitive::IndirectCount {
            mesh_id,
            indirect_buffer,
            indirect_offset_bytes,
            count_buffer,
            count_offset_bytes,
            max_draw_count,
            stride_bytes,
        } => {
            if !indirect_buffer.is_valid() {
                return Err(RenderError::InvalidInput(
                    "IndirectCount draw requires a valid indirect_buffer handle".to_owned(),
                ));
            }
            if !count_buffer.is_valid() {
                return Err(RenderError::InvalidInput(
                    "IndirectCount draw requires a valid count_buffer handle".to_owned(),
                ));
            }
            if !count_offset_bytes.is_multiple_of(4) {
                return Err(RenderError::InvalidInput(format!(
                    "IndirectCount count_offset_bytes ({count_offset_bytes}) must be 4-byte aligned"
                )));
            }
            let mesh = resolver.resolve_mesh(mesh_id).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "IndirectCount draw mesh_id {} not found in resource resolver",
                    mesh_id.raw()
                ))
            })?;
            validate_indirect_draw_params(
                indirect_offset_bytes,
                max_draw_count,
                stride_bytes,
                mesh.index_buffer.is_some(),
            )?;

            let ind_buf = resolver.resolve_buffer(indirect_buffer).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "IndirectCount draw indirect_buffer {indirect_buffer} not found in resource resolver"
                ))
            })?;
            if ind_buf == vk::Buffer::null() {
                return Err(RenderError::InvalidInput(format!(
                    "IndirectCount draw indirect_buffer {indirect_buffer} resolved to null vk::Buffer"
                )));
            }
            let cnt_buf = resolver.resolve_buffer(count_buffer).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "IndirectCount draw count_buffer {count_buffer} not found in resource resolver"
                ))
            })?;
            if cnt_buf == vk::Buffer::null() {
                return Err(RenderError::InvalidInput(format!(
                    "IndirectCount draw count_buffer {count_buffer} resolved to null vk::Buffer"
                )));
            }
            if max_draw_count == 0 {
                return Ok(DrawExecutionStats::default());
            }

            bind_mesh_and_optional_instance_buffers(device, cmd, mesh, None);
            if mesh.index_buffer.is_some() {
                unsafe {
                    device.cmd_draw_indexed_indirect_count(
                        cmd,
                        ind_buf,
                        indirect_offset_bytes,
                        cnt_buf,
                        count_offset_bytes,
                        max_draw_count,
                        stride_bytes,
                    );
                }
            } else {
                unsafe {
                    device.cmd_draw_indirect_count(
                        cmd,
                        ind_buf,
                        indirect_offset_bytes,
                        cnt_buf,
                        count_offset_bytes,
                        max_draw_count,
                        stride_bytes,
                    );
                }
            }
            Ok(DrawExecutionStats {
                draw_calls: max_draw_count,
                instances_drawn: 0,
                filtered_out_instances: 0,
            })
        }
        DrawPrimitive::FilteredInstances {
            layer_mask,
            material_override,
        } => {
            let criteria =
                InstanceFilterCriteria::new(layer_mask).with_material_override(material_override);
            record_filtered_instances_draw(device, cmd, resolver, &criteria)
        }
        DrawPrimitive::FilteredSortedInstances {
            layer_mask,
            material_override,
            pass_bucket,
            sort_mode,
            cast_shadow_only,
            alpha_filter,
        } => {
            let criteria = InstanceFilterCriteria::new(layer_mask)
                .with_material_override(material_override)
                .with_pass_bucket(pass_bucket)
                .with_sort_mode(sort_mode)
                .with_cast_shadow_only(cast_shadow_only)
                .with_alpha_filter(alpha_filter);
            record_filtered_instances_draw(device, cmd, resolver, &criteria)
        }
    }
}

fn record_filtered_instances_draw(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    resolver: &dyn DrawResourceResolver,
    criteria: &InstanceFilterCriteria,
) -> RenderResult<DrawExecutionStats> {
    let source = resolver.filtered_instances().ok_or_else(|| {
        RenderError::InvalidInput(
            "FilteredInstances draw requires a resource resolver with filtered_instances()"
                .to_owned(),
        )
    })?;
    let plan = filter_and_sort_instances_with_criteria(
        source.entries,
        resolver.filtered_instance_metadata(),
        criteria,
    );
    if plan.matched_entries.is_empty() {
        return Ok(DrawExecutionStats {
            draw_calls: 0,
            instances_drawn: 0,
            filtered_out_instances: plan.filtered_out_count,
        });
    }

    let mut draw_calls = 0_u32;
    let mut instances_drawn = 0_u32;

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

pub fn record_dispatch_compute_indirect(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    pipeline_info: &CompiledPipelineInfo,
    dispatch: &DispatchComputeIndirectCommand,
    resolver: &dyn DrawResourceResolver,
) -> RenderResult<()> {
    if pipeline_info.bind_point != vk::PipelineBindPoint::COMPUTE {
        return Err(RenderError::InvalidInput(
            "cannot record DispatchComputeIndirect with a non-compute pipeline".to_owned(),
        ));
    }
    validate_push_constant_slice(&dispatch.push_constants, pipeline_info.push_constant_size)?;
    if !dispatch.indirect_buffer.is_valid() {
        return Err(RenderError::InvalidInput(
            "DispatchComputeIndirect requires a valid indirect_buffer handle".to_owned(),
        ));
    }
    if !dispatch.offset_bytes.is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "DispatchComputeIndirect offset_bytes ({}) must be 4-byte aligned",
            dispatch.offset_bytes
        )));
    }
    let ind_buf = resolver
        .resolve_buffer(dispatch.indirect_buffer)
        .ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "DispatchComputeIndirect indirect_buffer {} not found in resource resolver",
                dispatch.indirect_buffer
            ))
        })?;
    if ind_buf == vk::Buffer::null() {
        return Err(RenderError::InvalidInput(format!(
            "DispatchComputeIndirect indirect_buffer {} resolved to null vk::Buffer",
            dispatch.indirect_buffer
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
        device.cmd_dispatch_indirect(cmd, ind_buf, dispatch.offset_bytes);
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

        let reversed: Vec<_> = entries.iter().copied().rev().collect();
        let plan_rev = filter_and_batch_by_layer(&reversed, mask, None);
        assert_eq!(plan_rev, plan);

        let override_mat = MaterialHandle::new(99);
        let plan_override =
            filter_and_batch_by_layer(&entries, RenderLayerMask::ALL, Some(override_mat));
        assert_eq!(plan_override.filtered_out_count, 1);
        assert_eq!(plan_override.batches.len(), 2);
        assert_eq!(plan_override.batches[0].mesh_id, MeshId::new(1));
        assert_eq!(plan_override.batches[0].instance_count, 2);
        assert_eq!(plan_override.batches[0].effective_material, override_mat);
        assert_eq!(plan_override.batches[1].effective_material, override_mat);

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

    #[test]
    fn three_queue_bucket_filtering_and_sort_modes_are_deterministic() {
        use super::{
            DrawResourceResolver, SimpleDrawResourceTable, SortedInstanceMetadata,
            filter_and_sort_instances,
        };
        use crate::batching::RenderPassBucket;
        use crate::contract::pass_desc::{DrawPrimitive, DrawSortMode};
        use unbound_3d_core::Vec3;

        let instances = vec![
            SceneInstance::new(
                10,
                MeshId::new(1),
                Mat4::from_translation(Vec3::new(0.0, 0.0, -20.0)),
            )
            .with_pass_bucket(RenderPassBucket::Opaque),
            SceneInstance::new(
                11,
                MeshId::new(2),
                Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0)),
            )
            .with_pass_bucket(RenderPassBucket::Opaque),
            SceneInstance::new(
                20,
                MeshId::new(3),
                Mat4::from_translation(Vec3::new(0.0, 0.0, -10.0)),
            )
            .with_pass_bucket(RenderPassBucket::AlphaTest),
            SceneInstance::new(
                30,
                MeshId::new(4),
                Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
            )
            .with_pass_bucket(RenderPassBucket::Transparent),
            SceneInstance::new(
                31,
                MeshId::new(5),
                Mat4::from_translation(Vec3::new(0.0, 0.0, -25.0)),
            )
            .with_pass_bucket(RenderPassBucket::Transparent),
        ];

        let mut table = SimpleDrawResourceTable::new();
        table.set_scene_instances(&instances, [0.0, 0.0, 0.0], 100.0, None, 1);
        let src = table.filtered_instances().expect("source");
        let meta = table.filtered_instance_metadata().expect("metadata");

        let opaque_ftb = filter_and_sort_instances(
            src.entries,
            Some(meta),
            RenderLayerMask::ALL,
            None,
            Some(RenderPassBucket::Opaque),
            DrawSortMode::FrontToBack,
        );
        let opaque_ids: Vec<u32> = opaque_ftb
            .matched_entries
            .iter()
            .map(|e| e.instance_id)
            .collect();
        assert_eq!(opaque_ids, vec![11, 10]);
        assert_eq!(opaque_ftb.filtered_out_count, 3);

        let alpha_plan = filter_and_sort_instances(
            src.entries,
            Some(meta),
            RenderLayerMask::ALL,
            None,
            Some(RenderPassBucket::AlphaTest),
            DrawSortMode::BatchCoherent,
        );
        let alpha_ids: Vec<u32> = alpha_plan
            .matched_entries
            .iter()
            .map(|e| e.instance_id)
            .collect();
        assert_eq!(alpha_ids, vec![20]);

        let trans_btf = filter_and_sort_instances(
            src.entries,
            Some(meta),
            RenderLayerMask::ALL,
            None,
            Some(RenderPassBucket::Transparent),
            DrawSortMode::BackToFront,
        );
        let trans_ids: Vec<u32> = trans_btf
            .matched_entries
            .iter()
            .map(|e| e.instance_id)
            .collect();
        assert_eq!(trans_ids, vec![31, 30]);

        let rev_entries: Vec<RenderableInstanceEntry> = src.entries.iter().copied().rev().collect();
        let rev_meta: Vec<SortedInstanceMetadata> = meta.iter().copied().rev().collect();
        let trans_btf_rev = filter_and_sort_instances(
            &rev_entries,
            Some(&rev_meta),
            RenderLayerMask::ALL,
            None,
            Some(RenderPassBucket::Transparent),
            DrawSortMode::BackToFront,
        );
        assert_eq!(trans_btf_rev, trans_btf);

        let prim = DrawPrimitive::filtered_sorted_instances(
            RenderLayerMask::DEFAULT,
            None,
            Some(RenderPassBucket::Transparent),
            DrawSortMode::BackToFront,
        );
        let json = serde_json::to_string(&prim).expect("serialize primitive");
        let decoded: DrawPrimitive = serde_json::from_str(&json).expect("deserialize primitive");
        assert_eq!(decoded, prim);
    }
}
