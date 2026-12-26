use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use unbound_3d_core::SurfaceShadingFlags;
use unbound_3d_render::{
    BindlessBufferHandle, CanvasId, CanvasLifetime, ComputePipelineDesc, DispatchComputeCommand,
    MeshId, PassBufferAccess, PassBufferBinding, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, RenderError, RenderResult, ShaderBindingDesc,
    ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle,
    ShaderReflectionDesc, ShaderStage, StrategyFramePlan,
};

use crate::passes::depth_normal_prepass::{
    DepthNormalIndirectBucket, DepthNormalPrepassOutputs, DepthNormalPrepassPart,
    DepthNormalPrepassTarget,
};
use crate::passes::hiz_occlusion_cull_spv::{
    HIZ_OCCLUSION_CULL_MDI_COMPACT_COMP_SPV, HIZ_OCCLUSION_CULL_PASS1_COMP_SPV,
    HIZ_OCCLUSION_CULL_PASS2_COMP_SPV,
};
use crate::passes::hiz_pyramid::{HiZPyramidConfig, HiZPyramidOutputs, HiZPyramidPart};

pub const HIZ_CULL_WORKGROUP_SIZE: [u32; 3] = [64, 1, 1];
pub const MDI_BATCH_COUNTER_STRIDE_WORDS: u32 = 4;
pub const HIZ_CULL_MAX_CI_SMOKE_INSTANCES: u32 = 4_096;
pub const INVALID_HIZ_CULL_HANDLE: u32 = u32::MAX;

pub const CULL_FLAG_DISABLE_OCCLUSION: u32 = 1 << 0;
pub const CULL_FLAG_CAST_SHADOW: u32 = 1 << 1;
pub const CULL_FLAG_RECEIVE_DECALS: u32 = 1 << 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuCullInstance {
    pub aabb_min: [f32; 3],
    pub mesh_template_id: u32,
    pub aabb_max: [f32; 3],
    pub instance_data_idx: u32,
    pub lod_distances: [f32; 4],
    pub cull_flags: u32,
    pub layer_mask_low32: u32,
    pub material_slot: u32,
    pub bucket_idx: u32,
}

const _: () = {
    assert!(size_of::<GpuCullInstance>() == 64);
    assert!(size_of::<GpuCullInstance>().is_multiple_of(16));
    assert!(offset_of!(GpuCullInstance, aabb_min) == 0);
    assert!(offset_of!(GpuCullInstance, mesh_template_id) == 12);
    assert!(offset_of!(GpuCullInstance, aabb_max) == 16);
    assert!(offset_of!(GpuCullInstance, instance_data_idx) == 28);
    assert!(offset_of!(GpuCullInstance, lod_distances) == 32);
    assert!(offset_of!(GpuCullInstance, cull_flags) == 48);
    assert!(offset_of!(GpuCullInstance, layer_mask_low32) == 52);
    assert!(offset_of!(GpuCullInstance, material_slot) == 56);
    assert!(offset_of!(GpuCullInstance, bucket_idx) == 60);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuMeshDrawTemplate {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

const _: () = {
    assert!(size_of::<GpuMeshDrawTemplate>() == 20);
    assert!(offset_of!(GpuMeshDrawTemplate, index_count) == 0);
    assert!(offset_of!(GpuMeshDrawTemplate, instance_count) == 4);
    assert!(offset_of!(GpuMeshDrawTemplate, first_index) == 8);
    assert!(offset_of!(GpuMeshDrawTemplate, vertex_offset) == 12);
    assert!(offset_of!(GpuMeshDrawTemplate, first_instance) == 16);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

const _: () = {
    assert!(size_of::<DrawIndexedIndirectCommand>() == 20);
    assert!(
        size_of::<DrawIndexedIndirectCommand>() == size_of::<ash::vk::DrawIndexedIndirectCommand>()
    );
    assert!(offset_of!(DrawIndexedIndirectCommand, index_count) == 0);
    assert!(offset_of!(DrawIndexedIndirectCommand, instance_count) == 4);
    assert!(offset_of!(DrawIndexedIndirectCommand, first_index) == 8);
    assert!(offset_of!(DrawIndexedIndirectCommand, vertex_offset) == 12);
    assert!(offset_of!(DrawIndexedIndirectCommand, first_instance) == 16);
    assert!(
        offset_of!(DrawIndexedIndirectCommand, index_count)
            == offset_of!(ash::vk::DrawIndexedIndirectCommand, index_count)
    );
    assert!(
        offset_of!(DrawIndexedIndirectCommand, instance_count)
            == offset_of!(ash::vk::DrawIndexedIndirectCommand, instance_count)
    );
    assert!(
        offset_of!(DrawIndexedIndirectCommand, first_index)
            == offset_of!(ash::vk::DrawIndexedIndirectCommand, first_index)
    );
    assert!(
        offset_of!(DrawIndexedIndirectCommand, vertex_offset)
            == offset_of!(ash::vk::DrawIndexedIndirectCommand, vertex_offset)
    );
    assert!(
        offset_of!(DrawIndexedIndirectCommand, first_instance)
            == offset_of!(ash::vk::DrawIndexedIndirectCommand, first_instance)
    );
};

impl DrawIndexedIndirectCommand {
    #[must_use]
    pub const fn from_template(template: GpuMeshDrawTemplate, first_instance: u32) -> Self {
        let instance_count = if template.instance_count == 0 {
            1
        } else {
            template.instance_count
        };
        Self {
            index_count: template.index_count,
            instance_count,
            first_index: template.first_index,
            vertex_offset: template.vertex_offset,
            first_instance,
        }
    }

    #[must_use]
    pub const fn to_mesh_template(self) -> GpuMeshDrawTemplate {
        GpuMeshDrawTemplate {
            index_count: self.index_count,
            instance_count: self.instance_count,
            first_index: self.first_index,
            vertex_offset: self.vertex_offset,
            first_instance: self.first_instance,
        }
    }

    pub const fn to_vk(self) -> ash::vk::DrawIndexedIndirectCommand {
        ash::vk::DrawIndexedIndirectCommand {
            index_count: self.index_count,
            instance_count: self.instance_count,
            first_index: self.first_index,
            vertex_offset: self.vertex_offset,
            first_instance: self.first_instance,
        }
    }

    #[must_use]
    pub const fn from_vk(cmd: ash::vk::DrawIndexedIndirectCommand) -> Self {
        Self {
            index_count: cmd.index_count,
            instance_count: cmd.instance_count,
            first_index: cmd.first_index,
            vertex_offset: cmd.vertex_offset,
            first_instance: cmd.first_instance,
        }
    }
}

impl From<GpuMeshDrawTemplate> for DrawIndexedIndirectCommand {
    fn from(template: GpuMeshDrawTemplate) -> Self {
        Self {
            index_count: template.index_count,
            instance_count: template.instance_count,
            first_index: template.first_index,
            vertex_offset: template.vertex_offset,
            first_instance: template.first_instance,
        }
    }
}

impl From<DrawIndexedIndirectCommand> for GpuMeshDrawTemplate {
    fn from(cmd: DrawIndexedIndirectCommand) -> Self {
        cmd.to_mesh_template()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuMdiVisibleInstanceMeta {
    pub instance_data_idx: u32,
    pub cull_instance_idx: u32,
    pub material_slot: u32,
    pub bucket_idx: u32,
}

const _: () = {
    assert!(size_of::<GpuMdiVisibleInstanceMeta>() == 16);
    assert!(size_of::<GpuMdiVisibleInstanceMeta>().is_multiple_of(16));
    assert!(offset_of!(GpuMdiVisibleInstanceMeta, instance_data_idx) == 0);
    assert!(offset_of!(GpuMdiVisibleInstanceMeta, cull_instance_idx) == 4);
    assert!(offset_of!(GpuMdiVisibleInstanceMeta, material_slot) == 8);
    assert!(offset_of!(GpuMdiVisibleInstanceMeta, bucket_idx) == 12);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuMdiBatchCounters {
    pub draw_count: u32,
    pub overflow_count: u32,
    pub frustum_passed_count: u32,
    pub occluded_count: u32,
}

const _: () = {
    assert!(size_of::<GpuMdiBatchCounters>() == 16);
    assert!(size_of::<GpuMdiBatchCounters>().is_multiple_of(16));
    assert!(size_of::<GpuMdiBatchCounters>() == (MDI_BATCH_COUNTER_STRIDE_WORDS as usize) * 4);
    assert!(offset_of!(GpuMdiBatchCounters, draw_count) == 0);
    assert!(offset_of!(GpuMdiBatchCounters, overflow_count) == 4);
    assert!(offset_of!(GpuMdiBatchCounters, frustum_passed_count) == 8);
    assert!(offset_of!(GpuMdiBatchCounters, occluded_count) == 12);
};

impl GpuMdiBatchCounters {
    #[must_use]
    pub const fn effective_draw_count(self, max_draws: u32) -> u32 {
        if self.draw_count > max_draws {
            max_draws
        } else {
            self.draw_count
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MdiCompactionParamsGpu {
    pub hiz_view_proj: [[f32; 4]; 4],
    pub frustum_view_proj: [[f32; 4]; 4],
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub hiz_mip_count: u32,
    pub instance_count: u32,
    pub instances_buf_handle: u32,
    pub templates_buf_handle: u32,
    pub buckets_buf_handle: u32,
    pub indirect_cmds_buf_handle: u32,
    pub batch_counters_buf_handle: u32,
    pub visible_meta_buf_handle: u32,
    pub visibility_bitset_buf_handle: u32,
    pub frustum_bitset_buf_handle: u32,
    pub hiz_tex_handle: u32,
    pub hiz_sampler_handle: u32,
    pub history_valid: u32,
    pub layer_mask_filter: u32,
    pub batch_count: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
}

const _: () = {
    assert!(size_of::<MdiCompactionParamsGpu>() == 208);
    assert!(size_of::<MdiCompactionParamsGpu>().is_multiple_of(16));
    assert!(offset_of!(MdiCompactionParamsGpu, hiz_view_proj) == 0);
    assert!(offset_of!(MdiCompactionParamsGpu, frustum_view_proj) == 64);
    assert!(offset_of!(MdiCompactionParamsGpu, viewport_width) == 128);
    assert!(offset_of!(MdiCompactionParamsGpu, viewport_height) == 132);
    assert!(offset_of!(MdiCompactionParamsGpu, hiz_mip_count) == 136);
    assert!(offset_of!(MdiCompactionParamsGpu, instance_count) == 140);
    assert!(offset_of!(MdiCompactionParamsGpu, instances_buf_handle) == 144);
    assert!(offset_of!(MdiCompactionParamsGpu, templates_buf_handle) == 148);
    assert!(offset_of!(MdiCompactionParamsGpu, buckets_buf_handle) == 152);
    assert!(offset_of!(MdiCompactionParamsGpu, indirect_cmds_buf_handle) == 156);
    assert!(offset_of!(MdiCompactionParamsGpu, batch_counters_buf_handle) == 160);
    assert!(offset_of!(MdiCompactionParamsGpu, visible_meta_buf_handle) == 164);
    assert!(offset_of!(MdiCompactionParamsGpu, visibility_bitset_buf_handle) == 168);
    assert!(offset_of!(MdiCompactionParamsGpu, frustum_bitset_buf_handle) == 172);
    assert!(offset_of!(MdiCompactionParamsGpu, hiz_tex_handle) == 176);
    assert!(offset_of!(MdiCompactionParamsGpu, hiz_sampler_handle) == 180);
    assert!(offset_of!(MdiCompactionParamsGpu, history_valid) == 184);
    assert!(offset_of!(MdiCompactionParamsGpu, layer_mask_filter) == 188);
    assert!(offset_of!(MdiCompactionParamsGpu, batch_count) == 192);
    assert!(offset_of!(MdiCompactionParamsGpu, _pad0) == 196);
    assert!(offset_of!(MdiCompactionParamsGpu, _pad1) == 200);
    assert!(offset_of!(MdiCompactionParamsGpu, _pad2) == 204);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MdiBatchMeta {
    pub mesh_id: MeshId,
    pub pipeline: ShaderPipelineHandle,
    pub cmd_offset: u32,
    pub max_draws: u32,
    pub counter_index: u32,
}

impl MdiBatchMeta {
    #[must_use]
    pub const fn count_word_offset(self) -> u32 {
        self.counter_index
            .saturating_mul(MDI_BATCH_COUNTER_STRIDE_WORDS)
    }

    #[must_use]
    pub const fn to_indirect_bucket(
        self,
        indirect_buffer: BindlessBufferHandle,
        batch_counters_buffer: BindlessBufferHandle,
    ) -> DepthNormalIndirectBucket {
        DepthNormalIndirectBucket {
            mesh_id: self.mesh_id,
            indirect_buffer,
            indirect_offset_bytes: (self.cmd_offset as u64)
                * (size_of::<DrawIndexedIndirectCommand>() as u64),
            count_buffer: batch_counters_buffer,
            count_offset_bytes: (self.counter_index as u64)
                * (size_of::<GpuMdiBatchCounters>() as u64),
            max_draw_count: self.max_draws,
            stride_bytes: size_of::<DrawIndexedIndirectCommand>() as u32,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MdiCompactionPlan {
    pub batches: Vec<MdiBatchMeta>,
    pub gpu_buckets: Vec<GpuHiZCullBucket>,
    pub instances: Vec<GpuCullInstance>,
    pub total_cmd_capacity: u32,
}

#[must_use]
pub fn build_mdi_compaction_plan(inputs: &[HiZCullInstanceInput]) -> MdiCompactionPlan {
    let base = build_hiz_cull_buckets(inputs);
    let mut batches = Vec::with_capacity(base.buckets.len());
    let mut gpu_buckets = Vec::with_capacity(base.buckets.len());

    for (batch_idx, bucket) in base.buckets.iter().enumerate() {
        let counter_index = batch_idx as u32;
        let meta = MdiBatchMeta {
            mesh_id: bucket.mesh_id,
            pipeline: bucket.pipeline,
            cmd_offset: bucket.cmd_offset,
            max_draws: bucket.max_draws,
            counter_index,
        };
        batches.push(meta);
        gpu_buckets.push(GpuHiZCullBucket {
            cmd_offset: meta.cmd_offset,
            max_draws: meta.max_draws,
            count_offset: meta.count_word_offset(),
            _pad: 0,
        });
    }

    MdiCompactionPlan {
        batches,
        gpu_buckets,
        instances: base.instances,
        total_cmd_capacity: base.total_cmd_capacity,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MdiCompactionBufferSet {
    pub params_buf: BindlessBufferHandle,
    pub instances_buf: BindlessBufferHandle,
    pub templates_buf: BindlessBufferHandle,
    pub buckets_buf: BindlessBufferHandle,
    pub indirect_cmds_buf: BindlessBufferHandle,
    pub batch_counters_buf: BindlessBufferHandle,
    pub visible_meta_buf: Option<BindlessBufferHandle>,
    pub visibility_bitset_buf: Option<BindlessBufferHandle>,
    pub frustum_bitset_buf: Option<BindlessBufferHandle>,
}

impl MdiCompactionBufferSet {
    pub fn validate(&self) -> RenderResult<()> {
        let required = [
            ("params_buf", self.params_buf),
            ("instances_buf", self.instances_buf),
            ("templates_buf", self.templates_buf),
            ("buckets_buf", self.buckets_buf),
            ("indirect_cmds_buf", self.indirect_cmds_buf),
            ("batch_counters_buf", self.batch_counters_buf),
        ];
        for (label, handle) in required {
            if !handle.is_valid() {
                return Err(RenderError::InvalidInput(format!(
                    "MdiCompactionBufferSet.{label} must be a valid BindlessBufferHandle"
                )));
            }
        }
        let optional = [
            ("visible_meta_buf", self.visible_meta_buf),
            ("visibility_bitset_buf", self.visibility_bitset_buf),
            ("frustum_bitset_buf", self.frustum_bitset_buf),
        ];
        for (label, maybe_handle) in optional {
            if let Some(handle) = maybe_handle
                && !handle.is_valid()
            {
                return Err(RenderError::InvalidInput(format!(
                    "MdiCompactionBufferSet.{label} must be a valid BindlessBufferHandle when provided"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdiCpuCompactionBatch {
    pub counters: GpuMdiBatchCounters,
    pub commands: Vec<DrawIndexedIndirectCommand>,
    pub visible_meta: Vec<GpuMdiVisibleInstanceMeta>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdiCpuCompactionResult {
    pub batches: Vec<MdiCpuCompactionBatch>,
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_mdi_compaction_cpu(
    instances: &[GpuCullInstance],
    templates: &[GpuMeshDrawTemplate],
    buckets: &[GpuHiZCullBucket],
    frustum_view_proj: [[f32; 4]; 4],
    hiz_view_proj: [[f32; 4]; 4],
    hiz_mips: &[(&[f32], u32, u32)],
    viewport_width: u32,
    viewport_height: u32,
    history_valid: bool,
    layer_mask_filter: u32,
) -> MdiCpuCompactionResult {
    let mut batches: Vec<MdiCpuCompactionBatch> = buckets
        .iter()
        .map(|_| MdiCpuCompactionBatch {
            counters: GpuMdiBatchCounters::default(),
            commands: Vec::new(),
            visible_meta: Vec::new(),
        })
        .collect();

    for (idx, inst) in instances.iter().enumerate() {
        let bidx = inst.bucket_idx as usize;
        if bidx >= buckets.len() {
            continue;
        }
        if layer_mask_filter != u32::MAX && (inst.layer_mask_low32 & layer_mask_filter) == 0 {
            continue;
        }
        let decision = evaluate_hiz_cull_cpu(
            inst,
            frustum_view_proj,
            hiz_view_proj,
            hiz_mips,
            viewport_width,
            viewport_height,
            history_valid,
        );
        if !decision.frustum_visible {
            continue;
        }
        let batch = &mut batches[bidx];
        batch.counters.frustum_passed_count = batch.counters.frustum_passed_count.saturating_add(1);
        if decision.occluded {
            batch.counters.occluded_count = batch.counters.occluded_count.saturating_add(1);
            continue;
        }
        let local_idx = batch.counters.draw_count;
        batch.counters.draw_count = batch.counters.draw_count.saturating_add(1);
        if local_idx < buckets[bidx].max_draws {
            if let Some(&template) = templates.get(inst.mesh_template_id as usize) {
                batch
                    .commands
                    .push(DrawIndexedIndirectCommand::from_template(
                        template,
                        inst.instance_data_idx,
                    ));
                batch.visible_meta.push(GpuMdiVisibleInstanceMeta {
                    instance_data_idx: inst.instance_data_idx,
                    cull_instance_idx: idx as u32,
                    material_slot: inst.material_slot,
                    bucket_idx: inst.bucket_idx,
                });
            }
        } else {
            batch.counters.overflow_count = batch.counters.overflow_count.saturating_add(1);
        }
    }

    MdiCpuCompactionResult { batches }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuHiZCullBucket {
    pub cmd_offset: u32,
    pub max_draws: u32,
    pub count_offset: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<GpuHiZCullBucket>() == 16);
    assert!(offset_of!(GpuHiZCullBucket, cmd_offset) == 0);
    assert!(offset_of!(GpuHiZCullBucket, max_draws) == 4);
    assert!(offset_of!(GpuHiZCullBucket, count_offset) == 8);
    assert!(offset_of!(GpuHiZCullBucket, _pad) == 12);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct HiZCullParamsGpu {
    pub hiz_view_proj: [[f32; 4]; 4],
    pub frustum_view_proj: [[f32; 4]; 4],
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub hiz_mip_count: u32,
    pub instance_count: u32,
    pub instances_buf_handle: u32,
    pub templates_buf_handle: u32,
    pub buckets_buf_handle: u32,
    pub indirect_cmds_buf_handle: u32,
    pub draw_counts_buf_handle: u32,
    pub visibility_bitset_buf_handle: u32,
    pub frustum_bitset_buf_handle: u32,
    pub hiz_tex_handle: u32,
    pub hiz_sampler_handle: u32,
    pub history_valid: u32,
    pub pass_index: u32,
    pub layer_mask_filter: u32,
}

const _: () = {
    assert!(size_of::<HiZCullParamsGpu>() == 192);
    assert!(size_of::<HiZCullParamsGpu>().is_multiple_of(16));
    assert!(offset_of!(HiZCullParamsGpu, hiz_view_proj) == 0);
    assert!(offset_of!(HiZCullParamsGpu, frustum_view_proj) == 64);
    assert!(offset_of!(HiZCullParamsGpu, viewport_width) == 128);
    assert!(offset_of!(HiZCullParamsGpu, viewport_height) == 132);
    assert!(offset_of!(HiZCullParamsGpu, hiz_mip_count) == 136);
    assert!(offset_of!(HiZCullParamsGpu, instance_count) == 140);
    assert!(offset_of!(HiZCullParamsGpu, instances_buf_handle) == 144);
    assert!(offset_of!(HiZCullParamsGpu, templates_buf_handle) == 148);
    assert!(offset_of!(HiZCullParamsGpu, buckets_buf_handle) == 152);
    assert!(offset_of!(HiZCullParamsGpu, indirect_cmds_buf_handle) == 156);
    assert!(offset_of!(HiZCullParamsGpu, draw_counts_buf_handle) == 160);
    assert!(offset_of!(HiZCullParamsGpu, visibility_bitset_buf_handle) == 164);
    assert!(offset_of!(HiZCullParamsGpu, frustum_bitset_buf_handle) == 168);
    assert!(offset_of!(HiZCullParamsGpu, hiz_tex_handle) == 172);
    assert!(offset_of!(HiZCullParamsGpu, hiz_sampler_handle) == 176);
    assert!(offset_of!(HiZCullParamsGpu, history_valid) == 180);
    assert!(offset_of!(HiZCullParamsGpu, pass_index) == 184);
    assert!(offset_of!(HiZCullParamsGpu, layer_mask_filter) == 188);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct HiZCullPushConstants {
    pub params_buf_handle: u32,
    pub pass_index: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = {
    assert!(size_of::<HiZCullPushConstants>() == 16);
    assert!(size_of::<HiZCullPushConstants>() <= 128);
    assert!(offset_of!(HiZCullPushConstants, params_buf_handle) == 0);
    assert!(offset_of!(HiZCullPushConstants, pass_index) == 4);
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HiZCullInstanceInput {
    pub mesh_id: MeshId,
    pub pipeline: ShaderPipelineHandle,
    pub instance: GpuCullInstance,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiZCullBucketMeta {
    pub mesh_id: MeshId,
    pub pipeline: ShaderPipelineHandle,
    pub cmd_offset: u32,
    pub max_draws: u32,
    pub count_offset: u32,
}

impl HiZCullBucketMeta {
    #[must_use]
    pub const fn to_indirect_bucket(
        self,
        indirect_buffer: BindlessBufferHandle,
        count_buffer: BindlessBufferHandle,
    ) -> DepthNormalIndirectBucket {
        DepthNormalIndirectBucket {
            mesh_id: self.mesh_id,
            indirect_buffer,
            indirect_offset_bytes: (self.cmd_offset as u64)
                * (size_of::<GpuMeshDrawTemplate>() as u64),
            count_buffer,
            count_offset_bytes: (self.count_offset as u64) * 4,
            max_draw_count: self.max_draws,
            stride_bytes: size_of::<GpuMeshDrawTemplate>() as u32,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct HiZCullBucketPlan {
    pub buckets: Vec<HiZCullBucketMeta>,
    pub gpu_buckets: Vec<GpuHiZCullBucket>,
    pub instances: Vec<GpuCullInstance>,
    pub total_cmd_capacity: u32,
}

#[must_use]
pub fn build_hiz_cull_buckets(inputs: &[HiZCullInstanceInput]) -> HiZCullBucketPlan {
    if inputs.is_empty() {
        return HiZCullBucketPlan {
            buckets: Vec::new(),
            gpu_buckets: Vec::new(),
            instances: Vec::new(),
            total_cmd_capacity: 0,
        };
    }

    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by_key(|&i| {
        let item = &inputs[i];
        (
            item.mesh_id.raw(),
            item.pipeline.raw(),
            item.instance.instance_data_idx,
            i,
        )
    });

    let mut buckets: Vec<HiZCullBucketMeta> = Vec::new();
    let mut gpu_buckets: Vec<GpuHiZCullBucket> = Vec::new();
    let mut instances: Vec<GpuCullInstance> = Vec::with_capacity(inputs.len());
    let mut cmd_cursor = 0_u32;

    let mut idx = 0;
    while idx < order.len() {
        let first = &inputs[order[idx]];
        let key_mesh = first.mesh_id;
        let key_pipe = first.pipeline;
        let bucket_idx = buckets.len() as u32;

        let mut count = 0_u32;
        while idx < order.len() {
            let item = &inputs[order[idx]];
            if item.mesh_id != key_mesh || item.pipeline != key_pipe {
                break;
            }
            let mut inst = item.instance;
            inst.bucket_idx = bucket_idx;
            instances.push(inst);
            count = count.saturating_add(1);
            idx += 1;
        }

        buckets.push(HiZCullBucketMeta {
            mesh_id: key_mesh,
            pipeline: key_pipe,
            cmd_offset: cmd_cursor,
            max_draws: count,
            count_offset: bucket_idx,
        });
        gpu_buckets.push(GpuHiZCullBucket {
            cmd_offset: cmd_cursor,
            max_draws: count,
            count_offset: bucket_idx,
            _pad: 0,
        });
        cmd_cursor = cmd_cursor.saturating_add(count);
    }

    HiZCullBucketPlan {
        buckets,
        gpu_buckets,
        instances,
        total_cmd_capacity: cmd_cursor,
    }
}

#[inline]
#[must_use]
pub const fn hiz_cull_bitset_u32_words(instance_count: u32) -> u32 {
    if instance_count == 0 {
        1
    } else {
        instance_count.div_ceil(32)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiZCullCpuDecision {
    pub frustum_visible: bool,
    pub occluded: bool,
    pub visible: bool,
}

#[must_use]
pub fn evaluate_frustum_visible_cpu(
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    view_proj: [[f32; 4]; 4],
) -> bool {
    let min_v = Vec3::from_array(aabb_min);
    let max_v = Vec3::from_array(aabb_max);
    if !min_v.is_finite()
        || !max_v.is_finite()
        || max_v.x < min_v.x
        || max_v.y < min_v.y
        || max_v.z < min_v.z
    {
        return true;
    }

    let vp = Mat4::from_cols_array_2d(&view_proj);
    let mut out_left = 0_u32;
    let mut out_right = 0_u32;
    let mut out_bottom = 0_u32;
    let mut out_top = 0_u32;
    let mut out_far = 0_u32;
    let mut out_near = 0_u32;
    let mut behind_w = 0_u32;

    for corner in 0..8_u32 {
        let p = Vec4::new(
            if (corner & 1) != 0 { max_v.x } else { min_v.x },
            if (corner & 2) != 0 { max_v.y } else { min_v.y },
            if (corner & 4) != 0 { max_v.z } else { min_v.z },
            1.0,
        );
        let clip = vp * p;
        if !clip.is_finite() {
            return true;
        }
        if clip.x < -clip.w {
            out_left += 1;
        }
        if clip.x > clip.w {
            out_right += 1;
        }
        if clip.y < -clip.w {
            out_bottom += 1;
        }
        if clip.y > clip.w {
            out_top += 1;
        }
        if clip.z < 0.0 {
            out_far += 1;
        }
        if clip.z > clip.w {
            out_near += 1;
        }
        if clip.w <= 0.0 {
            behind_w += 1;
        }
    }

    !(out_left == 8
        || out_right == 8
        || out_bottom == 8
        || out_top == 8
        || out_far == 8
        || out_near == 8
        || behind_w == 8)
}

#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn evaluate_hiz_cull_cpu(
    instance: &GpuCullInstance,
    frustum_view_proj: [[f32; 4]; 4],
    hiz_view_proj: [[f32; 4]; 4],
    hiz_mips: &[(&[f32], u32, u32)],
    viewport_width: u32,
    viewport_height: u32,
    history_valid: bool,
) -> HiZCullCpuDecision {
    let frustum_visible =
        evaluate_frustum_visible_cpu(instance.aabb_min, instance.aabb_max, frustum_view_proj);
    if !frustum_visible {
        return HiZCullCpuDecision {
            frustum_visible: false,
            occluded: false,
            visible: false,
        };
    }

    if !history_valid
        || (instance.cull_flags & CULL_FLAG_DISABLE_OCCLUSION) != 0
        || hiz_mips.is_empty()
        || viewport_width == 0
        || viewport_height == 0
    {
        return HiZCullCpuDecision {
            frustum_visible: true,
            occluded: false,
            visible: true,
        };
    }

    let min_v = Vec3::from_array(instance.aabb_min);
    let max_v = Vec3::from_array(instance.aabb_max);
    if !min_v.is_finite()
        || !max_v.is_finite()
        || max_v.x < min_v.x
        || max_v.y < min_v.y
        || max_v.z < min_v.z
    {
        return HiZCullCpuDecision {
            frustum_visible: true,
            occluded: false,
            visible: true,
        };
    }

    let vp = Mat4::from_cols_array_2d(&hiz_view_proj);
    let mut min_uv = [f32::INFINITY; 2];
    let mut max_uv = [f32::NEG_INFINITY; 2];
    let mut max_z = f32::NEG_INFINITY;

    for corner in 0..8_u32 {
        let p = Vec4::new(
            if (corner & 1) != 0 { max_v.x } else { min_v.x },
            if (corner & 2) != 0 { max_v.y } else { min_v.y },
            if (corner & 4) != 0 { max_v.z } else { min_v.z },
            1.0,
        );
        let clip = vp * p;
        if !clip.is_finite() || clip.w <= 1e-6 {
            return HiZCullCpuDecision {
                frustum_visible: true,
                occluded: false,
                visible: true,
            };
        }
        let inv_w = 1.0 / clip.w;
        let ndc_x = clip.x * inv_w;
        let ndc_y = clip.y * inv_w;
        let ndc_z = clip.z * inv_w;
        let u = ndc_x * 0.5 + 0.5;
        let v = ndc_y * 0.5 + 0.5;
        min_uv[0] = min_uv[0].min(u);
        min_uv[1] = min_uv[1].min(v);
        max_uv[0] = max_uv[0].max(u);
        max_uv[1] = max_uv[1].max(v);
        max_z = max_z.max(ndc_z);
    }

    if max_uv[0] < 0.0 || min_uv[0] > 1.0 || max_uv[1] < 0.0 || min_uv[1] > 1.0 || max_z >= 1.0 {
        return HiZCullCpuDecision {
            frustum_visible: true,
            occluded: false,
            visible: true,
        };
    }

    let cmin = [min_uv[0].clamp(0.0, 1.0), min_uv[1].clamp(0.0, 1.0)];
    let cmax = [max_uv[0].clamp(0.0, 1.0), max_uv[1].clamp(0.0, 1.0)];
    let aabb_max_z = max_z.clamp(0.0, 1.0);

    let ext_x = (cmax[0] - cmin[0]) * (viewport_width as f32);
    let ext_y = (cmax[1] - cmin[1]) * (viewport_height as f32);
    let max_ext = ext_x.max(ext_y);
    let raw_mip = if max_ext <= 1.0 {
        0.0
    } else {
        max_ext.log2().ceil()
    };
    let mip_idx = (raw_mip.clamp(0.0, (hiz_mips.len() - 1) as f32)) as usize;
    let (mip_data, mw, mh) = hiz_mips[mip_idx];
    let sample_nearest = |u: f32, v: f32| -> f32 {
        let tx = ((u * (mw as f32)).floor() as i64).clamp(0, (mw as i64) - 1) as usize;
        let ty = ((v * (mh as f32)).floor() as i64).clamp(0, (mh as i64) - 1) as usize;
        mip_data[ty * (mw as usize) + tx]
    };

    let d00 = sample_nearest(cmin[0], cmin[1]);
    let d10 = sample_nearest(cmax[0], cmin[1]);
    let d01 = sample_nearest(cmin[0], cmax[1]);
    let d11 = sample_nearest(cmax[0], cmax[1]);
    let hiz_min_z = d00.min(d10).min(d01.min(d11));
    let occluded = hiz_min_z.is_finite() && aabb_max_z < hiz_min_z;

    HiZCullCpuDecision {
        frustum_visible: true,
        occluded,
        visible: !occluded,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HiZCullBufferSet {
    pub params_pass1_buf: BindlessBufferHandle,
    pub params_pass2_buf: BindlessBufferHandle,
    pub instances_buf: BindlessBufferHandle,
    pub templates_buf: BindlessBufferHandle,
    pub buckets_buf: BindlessBufferHandle,
    pub indirect_cmds_pass1_buf: BindlessBufferHandle,
    pub draw_counts_pass1_buf: BindlessBufferHandle,
    pub indirect_cmds_pass2_buf: BindlessBufferHandle,
    pub draw_counts_pass2_buf: BindlessBufferHandle,
    pub visibility_bitset_buf: BindlessBufferHandle,
    pub frustum_bitset_buf: BindlessBufferHandle,
}

impl HiZCullBufferSet {
    pub fn validate(&self) -> RenderResult<()> {
        let handles = [
            ("params_pass1_buf", self.params_pass1_buf),
            ("params_pass2_buf", self.params_pass2_buf),
            ("instances_buf", self.instances_buf),
            ("templates_buf", self.templates_buf),
            ("buckets_buf", self.buckets_buf),
            ("indirect_cmds_pass1_buf", self.indirect_cmds_pass1_buf),
            ("draw_counts_pass1_buf", self.draw_counts_pass1_buf),
            ("indirect_cmds_pass2_buf", self.indirect_cmds_pass2_buf),
            ("draw_counts_pass2_buf", self.draw_counts_pass2_buf),
            ("visibility_bitset_buf", self.visibility_bitset_buf),
            ("frustum_bitset_buf", self.frustum_bitset_buf),
        ];
        for (label, handle) in handles {
            if !handle.is_valid() {
                return Err(RenderError::InvalidInput(format!(
                    "HiZCullBufferSet.{label} must be a valid BindlessBufferHandle"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HiZOcclusionCullConfig {
    pub enabled: bool,
    pub pass1_name: String,
    pub pass2_name: String,
    pub prepass1_name: String,
    pub prepass2_name: String,
    pub mid_hiz_canvas_name: String,
    pub final_hiz_canvas_name: String,
    pub mid_hiz_pass_prefix: String,
    pub final_hiz_pass_prefix: String,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for HiZOcclusionCullConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl HiZOcclusionCullConfig {
    #[must_use]
    pub fn standard() -> Self {
        Self {
            enabled: true,
            pass1_name: "hiz_cull_pass1".to_owned(),
            pass2_name: "hiz_cull_pass2".to_owned(),
            prepass1_name: "prepass_pass1".to_owned(),
            prepass2_name: "prepass_pass2".to_owned(),
            mid_hiz_canvas_name: "hiz_mid".to_owned(),
            final_hiz_canvas_name: "hiz_pyramid".to_owned(),
            mid_hiz_pass_prefix: "hiz_build_mid".to_owned(),
            final_hiz_pass_prefix: "hiz_build_final".to_owned(),
            side_effect: true,
            capture_output: false,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.pass1_name.is_empty()
            || self.pass2_name.is_empty()
            || self.prepass1_name.is_empty()
            || self.prepass2_name.is_empty()
        {
            return Err(RenderError::InvalidInput(
                "HiZOcclusionCullConfig pass names must not be empty".to_owned(),
            ));
        }
        if self.mid_hiz_canvas_name.is_empty() || self.final_hiz_canvas_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "HiZOcclusionCullConfig Hi-Z canvas names must not be empty".to_owned(),
            ));
        }
        if self.mid_hiz_canvas_name == self.final_hiz_canvas_name {
            return Err(RenderError::InvalidInput(
                "mid_hiz_canvas_name and final_hiz_canvas_name must be distinct".to_owned(),
            ));
        }
        if self.mid_hiz_pass_prefix.is_empty()
            || self.final_hiz_pass_prefix.is_empty()
            || self.mid_hiz_pass_prefix == self.final_hiz_pass_prefix
        {
            return Err(RenderError::InvalidInput(
                "mid_hiz_pass_prefix and final_hiz_pass_prefix must be non-empty and distinct"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiZCullPassOutputs {
    pub pass_name: String,
    pub pipeline: ShaderPipelineHandle,
    pub dispatch_groups: [u32; 3],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiZTwoPassPrepassOutputs {
    pub cull_pass1: HiZCullPassOutputs,
    pub prepass_pass1: DepthNormalPrepassOutputs,
    pub hiz_mid: HiZPyramidOutputs,
    pub cull_pass2: HiZCullPassOutputs,
    pub prepass_pass2: DepthNormalPrepassOutputs,
    pub hiz_final: HiZPyramidOutputs,
}

#[derive(Debug, Clone)]
pub struct HiZOcclusionCullPart {
    config: HiZOcclusionCullConfig,
}

impl HiZOcclusionCullPart {
    pub fn new(config: HiZOcclusionCullConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &HiZOcclusionCullConfig {
        &self.config
    }

    #[must_use]
    pub const fn pass1_shader_spirv() -> &'static [u32] {
        HIZ_OCCLUSION_CULL_PASS1_COMP_SPV
    }

    #[must_use]
    pub const fn pass2_shader_spirv() -> &'static [u32] {
        HIZ_OCCLUSION_CULL_PASS2_COMP_SPV
    }

    #[must_use]
    pub const fn mdi_compact_shader_spirv() -> &'static [u32] {
        HIZ_OCCLUSION_CULL_MDI_COMPACT_COMP_SPV
    }

    #[must_use]
    pub const fn dispatch_groups(instance_count: u32) -> [u32; 3] {
        [instance_count.div_ceil(HIZ_CULL_WORKGROUP_SIZE[0]), 1, 1]
    }

    fn bindless_cull_bindings() -> Vec<ShaderBindingDesc> {
        vec![
            ShaderBindingDesc {
                set: 0,
                binding: 0,
                kind: ShaderBindingKind::SampledImage,
                count: 1024,
                stage_mask: 0b100,
            },
            ShaderBindingDesc {
                set: 0,
                binding: 1,
                kind: ShaderBindingKind::Sampler,
                count: 64,
                stage_mask: 0b100,
            },
            ShaderBindingDesc {
                set: 0,
                binding: 2,
                kind: ShaderBindingKind::StorageBuffer,
                count: 1024,
                stage_mask: 0b100,
            },
        ]
    }

    pub fn attach_pass1(
        &self,
        plan: &mut StrategyFramePlan,
        buffers: &HiZCullBufferSet,
        prev_hiz_canvas: Option<CanvasId>,
        instance_count: u32,
    ) -> RenderResult<Option<HiZCullPassOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        buffers.validate()?;

        let push_size = size_of::<HiZCullPushConstants>() as u32;
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: HIZ_OCCLUSION_CULL_PASS1_COMP_SPV.to_vec(),
                source_label: "hiz_occlusion_cull_pass1.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: HIZ_CULL_WORKGROUP_SIZE,
                    bindings: Self::bindless_cull_bindings(),
                },
            },
            push_constant_size: push_size,
            workgroup_size: HIZ_CULL_WORKGROUP_SIZE,
        }));

        let mut accesses = Vec::new();
        if let Some(prev_hiz) = prev_hiz_canvas {
            if !prev_hiz.is_valid() {
                return Err(RenderError::InvalidInput(
                    "prev_hiz_canvas must be a valid CanvasId when provided".to_owned(),
                ));
            }
            accesses.push(PassResourceBinding {
                canvas: prev_hiz,
                access: PassResourceAccess::HistoryPreviousRead,
            });
        }

        let buffer_accesses = vec![
            PassBufferBinding::whole(buffers.params_pass1_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.instances_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.templates_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.buckets_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(
                buffers.indirect_cmds_pass1_buf,
                PassBufferAccess::ShaderWrite,
            ),
            PassBufferBinding::whole(
                buffers.draw_counts_pass1_buf,
                PassBufferAccess::ShaderReadWrite,
            ),
            PassBufferBinding::whole(
                buffers.visibility_bitset_buf,
                PassBufferAccess::ShaderReadWrite,
            ),
            PassBufferBinding::whole(
                buffers.frustum_bitset_buf,
                PassBufferAccess::ShaderReadWrite,
            ),
        ];

        let push = HiZCullPushConstants {
            params_buf_handle: buffers.params_pass1_buf.raw(),
            pass_index: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let dispatch_groups = Self::dispatch_groups(instance_count);
        let commands = if dispatch_groups[0] > 0 {
            vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline,
                push_constants: bytemuck::bytes_of(&push).to_vec(),
                group_count: dispatch_groups,
            })]
        } else {
            Vec::new()
        };

        plan.add_pass(PassDesc {
            name: self.config.pass1_name.clone(),
            kind: PassKind::Compute,
            accesses,
            buffer_accesses,
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands,
        });

        Ok(Some(HiZCullPassOutputs {
            pass_name: self.config.pass1_name.clone(),
            pipeline,
            dispatch_groups,
        }))
    }

    pub fn attach_pass2(
        &self,
        plan: &mut StrategyFramePlan,
        buffers: &HiZCullBufferSet,
        mid_hiz_canvas: CanvasId,
        instance_count: u32,
    ) -> RenderResult<Option<HiZCullPassOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        buffers.validate()?;
        if !mid_hiz_canvas.is_valid() {
            return Err(RenderError::InvalidInput(
                "attach_pass2 requires a valid mid_hiz_canvas CanvasId".to_owned(),
            ));
        }

        let push_size = size_of::<HiZCullPushConstants>() as u32;
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: HIZ_OCCLUSION_CULL_PASS2_COMP_SPV.to_vec(),
                source_label: "hiz_occlusion_cull_pass2.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: HIZ_CULL_WORKGROUP_SIZE,
                    bindings: Self::bindless_cull_bindings(),
                },
            },
            push_constant_size: push_size,
            workgroup_size: HIZ_CULL_WORKGROUP_SIZE,
        }));

        let buffer_accesses = vec![
            PassBufferBinding::whole(buffers.params_pass2_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.instances_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.templates_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.buckets_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.frustum_bitset_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(
                buffers.visibility_bitset_buf,
                PassBufferAccess::ShaderReadWrite,
            ),
            PassBufferBinding::whole(
                buffers.indirect_cmds_pass2_buf,
                PassBufferAccess::ShaderWrite,
            ),
            PassBufferBinding::whole(
                buffers.draw_counts_pass2_buf,
                PassBufferAccess::ShaderReadWrite,
            ),
        ];

        let push = HiZCullPushConstants {
            params_buf_handle: buffers.params_pass2_buf.raw(),
            pass_index: 1,
            _pad0: 0,
            _pad1: 0,
        };
        let dispatch_groups = Self::dispatch_groups(instance_count);
        let commands = if dispatch_groups[0] > 0 {
            vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline,
                push_constants: bytemuck::bytes_of(&push).to_vec(),
                group_count: dispatch_groups,
            })]
        } else {
            Vec::new()
        };

        plan.add_pass(PassDesc {
            name: self.config.pass2_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![PassResourceBinding {
                canvas: mid_hiz_canvas,
                access: PassResourceAccess::SampledRead,
            }],
            buffer_accesses,
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands,
        });

        Ok(Some(HiZCullPassOutputs {
            pass_name: self.config.pass2_name.clone(),
            pipeline,
            dispatch_groups,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_two_pass_prepass_loop(
        &self,
        plan: &mut StrategyFramePlan,
        prepass: &DepthNormalPrepassPart,
        buffers: &HiZCullBufferSet,
        instance_buffer: BindlessBufferHandle,
        buckets: &[HiZCullBucketMeta],
        instance_count: u32,
        view_proj: [[f32; 4]; 4],
        viewport_width: u32,
        viewport_height: u32,
        prev_hiz_canvas: Option<CanvasId>,
        roughness: f32,
        surface_flags: SurfaceShadingFlags,
    ) -> RenderResult<Option<HiZTwoPassPrepassOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }

        let Some(cull_pass1) = self.attach_pass1(plan, buffers, prev_hiz_canvas, instance_count)?
        else {
            return Ok(None);
        };

        let pass1_buckets: Vec<DepthNormalIndirectBucket> = buckets
            .iter()
            .map(|b| {
                b.to_indirect_bucket(
                    buffers.indirect_cmds_pass1_buf,
                    buffers.draw_counts_pass1_buf,
                )
            })
            .collect();
        let prepass_pass1 = prepass.attach_instanced_indirect_count(
            plan,
            self.config.prepass1_name.clone(),
            DepthNormalPrepassTarget::ClearNewCanvases,
            view_proj,
            instance_buffer,
            &pass1_buckets,
            roughness,
            surface_flags,
        )?;

        let mut mid_cfg = HiZPyramidConfig::standard();
        mid_cfg.source_depth_canvas = prepass.config().depth_canvas_name.clone();
        mid_cfg.target_hiz_canvas = self.config.mid_hiz_canvas_name.clone();
        mid_cfg.is_history = false;
        mid_cfg.pass_name_prefix = self.config.mid_hiz_pass_prefix.clone();
        mid_cfg.side_effect = self.config.side_effect;
        mid_cfg.capture_output = self.config.capture_output;
        let hiz_mid_part = HiZPyramidPart::new(mid_cfg)?;
        let hiz_mid = hiz_mid_part
            .attach(
                plan,
                prepass_pass1.depth_canvas,
                viewport_width,
                viewport_height,
            )?
            .ok_or_else(|| {
                RenderError::InvalidInput("hiz_build_mid unexpectedly disabled".to_owned())
            })?;

        let cull_pass2 = self
            .attach_pass2(plan, buffers, hiz_mid.hiz_canvas, instance_count)?
            .ok_or_else(|| {
                RenderError::InvalidInput("hiz_cull_pass2 unexpectedly disabled".to_owned())
            })?;

        let pass2_buckets: Vec<DepthNormalIndirectBucket> = buckets
            .iter()
            .map(|b| {
                b.to_indirect_bucket(
                    buffers.indirect_cmds_pass2_buf,
                    buffers.draw_counts_pass2_buf,
                )
            })
            .collect();
        let prepass_pass2 = prepass.attach_instanced_indirect_count(
            plan,
            self.config.prepass2_name.clone(),
            DepthNormalPrepassTarget::LoadExisting {
                depth_canvas: prepass_pass1.depth_canvas,
                normal_canvas: prepass_pass1.normal_canvas,
            },
            view_proj,
            instance_buffer,
            &pass2_buckets,
            roughness,
            surface_flags,
        )?;

        let mut final_cfg = HiZPyramidConfig::standard();
        final_cfg.source_depth_canvas = prepass.config().depth_canvas_name.clone();
        final_cfg.target_hiz_canvas = self.config.final_hiz_canvas_name.clone();
        final_cfg.is_history = true;
        final_cfg.pass_name_prefix = self.config.final_hiz_pass_prefix.clone();
        final_cfg.side_effect = self.config.side_effect;
        final_cfg.capture_output = self.config.capture_output;
        let hiz_final_part = HiZPyramidPart::new(final_cfg)?;
        let hiz_final = hiz_final_part
            .attach(
                plan,
                prepass_pass2.depth_canvas,
                viewport_width,
                viewport_height,
            )?
            .ok_or_else(|| {
                RenderError::InvalidInput("hiz_build_final unexpectedly disabled".to_owned())
            })?;

        Ok(Some(HiZTwoPassPrepassOutputs {
            cull_pass1,
            prepass_pass1,
            hiz_mid,
            cull_pass2,
            prepass_pass2,
            hiz_final,
        }))
    }

    pub fn attach_mdi_compaction_pass(
        &self,
        plan: &mut StrategyFramePlan,
        pass_name: impl Into<String>,
        buffers: &MdiCompactionBufferSet,
        hiz_canvas: Option<CanvasId>,
        instance_count: u32,
    ) -> RenderResult<Option<HiZCullPassOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        let pass_name = pass_name.into();
        if pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "attach_mdi_compaction_pass requires a non-empty pass_name".to_owned(),
            ));
        }
        buffers.validate()?;

        let mut accesses = Vec::new();
        if let Some(hiz_id) = hiz_canvas {
            if !hiz_id.is_valid() {
                return Err(RenderError::InvalidInput(
                    "hiz_canvas must be a valid CanvasId when provided".to_owned(),
                ));
            }
            let access = match plan.canvases.get(hiz_id.raw() as usize) {
                Some(desc) if desc.lifetime == CanvasLifetime::History => {
                    PassResourceAccess::HistoryPreviousRead
                }
                _ => PassResourceAccess::SampledRead,
            };
            accesses.push(PassResourceBinding {
                canvas: hiz_id,
                access,
            });
        }

        let push_size = size_of::<HiZCullPushConstants>() as u32;
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: HIZ_OCCLUSION_CULL_MDI_COMPACT_COMP_SPV.to_vec(),
                source_label: "hiz_occlusion_cull_mdi_compact.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: HIZ_CULL_WORKGROUP_SIZE,
                    bindings: Self::bindless_cull_bindings(),
                },
            },
            push_constant_size: push_size,
            workgroup_size: HIZ_CULL_WORKGROUP_SIZE,
        }));

        let mut buffer_accesses = vec![
            PassBufferBinding::whole(buffers.params_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.instances_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.templates_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.buckets_buf, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(buffers.indirect_cmds_buf, PassBufferAccess::ShaderWrite),
            PassBufferBinding::whole(
                buffers.batch_counters_buf,
                PassBufferAccess::ShaderReadWrite,
            ),
        ];
        if let Some(visible_meta_buf) = buffers.visible_meta_buf {
            buffer_accesses.push(PassBufferBinding::whole(
                visible_meta_buf,
                PassBufferAccess::ShaderWrite,
            ));
        }
        if let Some(visibility_bitset_buf) = buffers.visibility_bitset_buf {
            buffer_accesses.push(PassBufferBinding::whole(
                visibility_bitset_buf,
                PassBufferAccess::ShaderReadWrite,
            ));
        }
        if let Some(frustum_bitset_buf) = buffers.frustum_bitset_buf {
            buffer_accesses.push(PassBufferBinding::whole(
                frustum_bitset_buf,
                PassBufferAccess::ShaderReadWrite,
            ));
        }

        let push = HiZCullPushConstants {
            params_buf_handle: buffers.params_buf.raw(),
            pass_index: 0,
            _pad0: 0,
            _pad1: 0,
        };
        let dispatch_groups = Self::dispatch_groups(instance_count);
        let commands = if dispatch_groups[0] > 0 {
            vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline,
                push_constants: bytemuck::bytes_of(&push).to_vec(),
                group_count: dispatch_groups,
            })]
        } else {
            Vec::new()
        };

        plan.add_pass(PassDesc {
            name: pass_name.clone(),
            kind: PassKind::Compute,
            accesses,
            buffer_accesses,
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands,
        });

        Ok(Some(HiZCullPassOutputs {
            pass_name,
            pipeline,
            dispatch_groups,
        }))
    }
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use unbound_3d_core::{RenderLayerMask, SurfaceShadingFlags};
    use unbound_3d_render::{
        BindlessBufferHandle, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat,
        CanvasLifetime, CanvasUsage, MeshId, ShaderPipelineHandle, StrategyFramePlan,
    };

    use super::{
        CULL_FLAG_DISABLE_OCCLUSION, DrawIndexedIndirectCommand, GpuCullInstance,
        GpuMeshDrawTemplate, HiZCullBufferSet, HiZCullInstanceInput, HiZOcclusionCullConfig,
        HiZOcclusionCullPart, MDI_BATCH_COUNTER_STRIDE_WORDS, MdiCompactionBufferSet,
        build_hiz_cull_buckets, build_mdi_compaction_plan, evaluate_hiz_cull_cpu,
        evaluate_mdi_compaction_cpu, hiz_cull_bitset_u32_words,
    };
    use crate::passes::depth_normal_prepass::{DepthNormalPrepassConfig, DepthNormalPrepassPart};

    fn sample_instance(idx: u32, aabb_min: [f32; 3], aabb_max: [f32; 3]) -> GpuCullInstance {
        GpuCullInstance {
            aabb_min,
            mesh_template_id: 0,
            aabb_max,
            instance_data_idx: idx,
            lod_distances: [0.0; 4],
            cull_flags: 0,
            layer_mask_low32: 1,
            material_slot: 0,
            bucket_idx: 0,
        }
    }

    #[test]
    fn bucketing_groups_by_mesh_and_pipeline_with_non_overlapping_offsets() {
        let inputs = vec![
            HiZCullInstanceInput {
                mesh_id: MeshId::new(2),
                pipeline: ShaderPipelineHandle::new(1),
                instance: sample_instance(10, [-1.0; 3], [1.0; 3]),
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(0),
                instance: sample_instance(20, [-1.0; 3], [1.0; 3]),
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(2),
                pipeline: ShaderPipelineHandle::new(1),
                instance: sample_instance(30, [-1.0; 3], [1.0; 3]),
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(0),
                instance: sample_instance(40, [-1.0; 3], [1.0; 3]),
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(2),
                instance: sample_instance(50, [-1.0; 3], [1.0; 3]),
            },
        ];

        let plan = build_hiz_cull_buckets(&inputs);
        assert_eq!(plan.buckets.len(), 3);
        assert_eq!(plan.gpu_buckets.len(), 3);
        assert_eq!(plan.total_cmd_capacity, 5);
        assert_eq!(plan.buckets[0].cmd_offset, 0);
        assert_eq!(plan.buckets[0].max_draws, 2);
        assert_eq!(plan.buckets[0].count_offset, 0);
        assert_eq!(plan.buckets[1].cmd_offset, 2);
        assert_eq!(plan.buckets[1].max_draws, 1);
        assert_eq!(plan.buckets[1].count_offset, 1);
        assert_eq!(plan.buckets[2].cmd_offset, 3);
        assert_eq!(plan.buckets[2].max_draws, 2);
        assert_eq!(plan.buckets[2].count_offset, 2);
        assert_eq!(hiz_cull_bitset_u32_words(0), 1);
        assert_eq!(hiz_cull_bitset_u32_words(32), 1);
        assert_eq!(hiz_cull_bitset_u32_words(33), 2);
    }

    #[test]
    fn cpu_hiz_cull_respects_reverse_z_and_edge_guards() {
        let cam = unbound_3d_core::CameraState {
            position: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 100.0,
            projection: unbound_3d_core::CameraProjection::Perspective {
                fov_y_rad: 60.0_f32.to_radians(),
            },
        };
        let vp = unbound_3d_render::math::camera_view_proj(&cam, 1.0);

        let hiz_full = vec![0.5_f32; 16 * 16];
        let mips: Vec<(&[f32], u32, u32)> = vec![(&hiz_full, 16, 16)];

        let behind_wall = sample_instance(0, [-0.5, -0.5, -5.0], [0.5, 0.5, -4.0]);
        let dec = evaluate_hiz_cull_cpu(&behind_wall, vp, vp, &mips, 16, 16, true);
        assert!(dec.frustum_visible);
        assert!(dec.occluded);
        assert!(!dec.visible);

        let dec_no_history = evaluate_hiz_cull_cpu(&behind_wall, vp, vp, &mips, 16, 16, false);
        assert!(dec_no_history.visible);

        let mut disabled = behind_wall;
        disabled.cull_flags = CULL_FLAG_DISABLE_OCCLUSION;
        let dec_disabled = evaluate_hiz_cull_cpu(&disabled, vp, vp, &mips, 16, 16, true);
        assert!(dec_disabled.visible);

        let crossing_near = sample_instance(1, [-1.0, -1.0, 4.5], [1.0, 1.0, 6.0]);
        let dec_near = evaluate_hiz_cull_cpu(&crossing_near, vp, vp, &mips, 16, 16, true);
        assert!(dec_near.visible);

        let nan_box = sample_instance(2, [f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0]);
        let dec_nan = evaluate_hiz_cull_cpu(&nan_box, vp, vp, &mips, 16, 16, true);
        assert!(dec_nan.visible);
    }

    #[test]
    fn two_pass_prepass_loop_builds_valid_frame_plan() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });

        let prepass = DepthNormalPrepassPart::new(DepthNormalPrepassConfig::octahedral(
            RenderLayerMask::DEFAULT,
            0.5,
            SurfaceShadingFlags::DEFAULT_PBR,
        ))
        .expect("valid prepass");
        let cull =
            HiZOcclusionCullPart::new(HiZOcclusionCullConfig::standard()).expect("valid hiz cull");

        let buffers = HiZCullBufferSet {
            params_pass1_buf: BindlessBufferHandle::new(0),
            params_pass2_buf: BindlessBufferHandle::new(1),
            instances_buf: BindlessBufferHandle::new(2),
            templates_buf: BindlessBufferHandle::new(3),
            buckets_buf: BindlessBufferHandle::new(4),
            indirect_cmds_pass1_buf: BindlessBufferHandle::new(5),
            draw_counts_pass1_buf: BindlessBufferHandle::new(6),
            indirect_cmds_pass2_buf: BindlessBufferHandle::new(7),
            draw_counts_pass2_buf: BindlessBufferHandle::new(8),
            visibility_bitset_buf: BindlessBufferHandle::new(9),
            frustum_bitset_buf: BindlessBufferHandle::new(10),
        };
        let bucket_plan = build_hiz_cull_buckets(&[HiZCullInstanceInput {
            mesh_id: MeshId::new(1),
            pipeline: ShaderPipelineHandle::new(0),
            instance: sample_instance(0, [-1.0; 3], [1.0; 3]),
        }]);

        let out = cull
            .attach_two_pass_prepass_loop(
                &mut plan,
                &prepass,
                &buffers,
                BindlessBufferHandle::new(11),
                &bucket_plan.buckets,
                1,
                Mat4::IDENTITY.to_cols_array_2d(),
                64,
                64,
                None,
                0.5,
                SurfaceShadingFlags::DEFAULT_PBR,
            )
            .expect("attach two-pass loop")
            .expect("enabled loop");

        assert_eq!(out.cull_pass1.pass_name, "hiz_cull_pass1");
        assert_eq!(out.prepass_pass1.pass_name, "prepass_pass1");
        assert_eq!(out.cull_pass2.pass_name, "hiz_cull_pass2");
        assert_eq!(out.prepass_pass2.pass_name, "prepass_pass2");
        assert_eq!(
            out.prepass_pass1.depth_canvas,
            out.prepass_pass2.depth_canvas
        );
        assert_ne!(out.hiz_mid.hiz_canvas, out.hiz_final.hiz_canvas);
        assert!(plan.validate().is_ok());
    }

    #[test]
    fn mdi_command_binary_equivalence_and_compaction_plan() {
        let template = GpuMeshDrawTemplate {
            index_count: 36,
            instance_count: 0,
            first_index: 12,
            vertex_offset: -4,
            first_instance: 0,
        };
        let cmd = DrawIndexedIndirectCommand::from_template(template, 7);
        assert_eq!(cmd.index_count, 36);
        assert_eq!(cmd.instance_count, 1);
        assert_eq!(cmd.first_index, 12);
        assert_eq!(cmd.vertex_offset, -4);
        assert_eq!(cmd.first_instance, 7);
        let vk_cmd = cmd.to_vk();
        assert_eq!(DrawIndexedIndirectCommand::from_vk(vk_cmd), cmd);

        let inputs = vec![
            HiZCullInstanceInput {
                mesh_id: MeshId::new(2),
                pipeline: ShaderPipelineHandle::new(0),
                instance: sample_instance(10, [-1.0; 3], [1.0; 3]),
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(0),
                instance: sample_instance(20, [-1.0; 3], [1.0; 3]),
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(2),
                pipeline: ShaderPipelineHandle::new(0),
                instance: sample_instance(30, [-1.0; 3], [1.0; 3]),
            },
        ];
        let mdi_plan = build_mdi_compaction_plan(&inputs);
        assert_eq!(mdi_plan.batches.len(), 2);
        assert_eq!(mdi_plan.gpu_buckets.len(), 2);
        assert_eq!(mdi_plan.total_cmd_capacity, 3);
        assert_eq!(mdi_plan.batches[0].counter_index, 0);
        assert_eq!(mdi_plan.gpu_buckets[0].count_offset, 0);
        assert_eq!(mdi_plan.batches[1].counter_index, 1);
        assert_eq!(
            mdi_plan.gpu_buckets[1].count_offset,
            MDI_BATCH_COUNTER_STRIDE_WORDS
        );

        let indirect_bucket = mdi_plan.batches[1]
            .to_indirect_bucket(BindlessBufferHandle::new(5), BindlessBufferHandle::new(6));
        assert_eq!(indirect_bucket.indirect_offset_bytes, 20);
        assert_eq!(indirect_bucket.count_offset_bytes, 16);
        assert_eq!(indirect_bucket.stride_bytes, 20);
        assert_eq!(indirect_bucket.max_draw_count, 2);
    }

    #[test]
    fn mdi_cpu_compaction_matches_frustum_hiz_and_layer_filter() {
        let cam = unbound_3d_core::CameraState {
            position: [0.0, 0.0, 5.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.1,
            far: 100.0,
            projection: unbound_3d_core::CameraProjection::Perspective {
                fov_y_rad: 60.0_f32.to_radians(),
            },
        };
        let vp = unbound_3d_render::math::camera_view_proj(&cam, 1.0);
        let hiz_full = vec![0.5_f32; 16 * 16];
        let mips: Vec<(&[f32], u32, u32)> = vec![(&hiz_full, 16, 16)];

        let visible_near = sample_instance(100, [-0.5, -0.5, 4.7], [0.5, 0.5, 4.85]);
        let occluded_far = sample_instance(101, [-0.5, -0.5, -5.0], [0.5, 0.5, -4.0]);
        let frustum_out = sample_instance(102, [50.0, 50.0, -2.0], [51.0, 51.0, -1.0]);
        let mut wrong_layer = sample_instance(103, [-0.5, -0.5, 4.7], [0.5, 0.5, 4.85]);
        wrong_layer.layer_mask_low32 = 2;

        let inputs = vec![
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(0),
                instance: visible_near,
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(0),
                instance: occluded_far,
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(0),
                instance: frustum_out,
            },
            HiZCullInstanceInput {
                mesh_id: MeshId::new(1),
                pipeline: ShaderPipelineHandle::new(0),
                instance: wrong_layer,
            },
        ];
        let mdi_plan = build_mdi_compaction_plan(&inputs);
        let templates = [GpuMeshDrawTemplate {
            index_count: 36,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        }];
        let res = evaluate_mdi_compaction_cpu(
            &mdi_plan.instances,
            &templates,
            &mdi_plan.gpu_buckets,
            vp,
            vp,
            &mips,
            16,
            16,
            true,
            1,
        );
        assert_eq!(res.batches.len(), 1);
        let b = &res.batches[0];
        assert_eq!(b.counters.frustum_passed_count, 2);
        assert_eq!(b.counters.occluded_count, 1);
        assert_eq!(b.counters.draw_count, 1);
        assert_eq!(b.counters.overflow_count, 0);
        assert_eq!(b.commands.len(), 1);
        assert_eq!(b.commands[0].first_instance, 100);
        assert_eq!(b.visible_meta.len(), 1);
        assert_eq!(b.visible_meta[0].instance_data_idx, 100);
    }

    #[test]
    fn mdi_compaction_pass_builds_valid_frame_plan() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let cull =
            HiZOcclusionCullPart::new(HiZOcclusionCullConfig::standard()).expect("valid hiz cull");
        assert!(!HiZOcclusionCullPart::mdi_compact_shader_spirv().is_empty());

        let buffers = MdiCompactionBufferSet {
            params_buf: BindlessBufferHandle::new(0),
            instances_buf: BindlessBufferHandle::new(1),
            templates_buf: BindlessBufferHandle::new(2),
            buckets_buf: BindlessBufferHandle::new(3),
            indirect_cmds_buf: BindlessBufferHandle::new(4),
            batch_counters_buf: BindlessBufferHandle::new(5),
            visible_meta_buf: Some(BindlessBufferHandle::new(6)),
            visibility_bitset_buf: Some(BindlessBufferHandle::new(7)),
            frustum_bitset_buf: Some(BindlessBufferHandle::new(8)),
        };
        let out = cull
            .attach_mdi_compaction_pass(&mut plan, "hiz_mdi_compact", &buffers, None, 128)
            .expect("attach mdi compaction pass")
            .expect("enabled mdi pass");
        assert_eq!(out.pass_name, "hiz_mdi_compact");
        assert_eq!(out.dispatch_groups, [2, 1, 1]);
        assert!(plan.validate().is_ok());
    }
}
