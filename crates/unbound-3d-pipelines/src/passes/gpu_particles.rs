use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace, MeshData, PbrMaterial, PbrVertex, Submesh};
use unbound_3d_render::{
    BindlessBufferHandle, BlendFactor, BlendOp, BlendState, CanvasFormat, CanvasId,
    ColorAttachmentDesc, ColorWriteMask, ComputePipelineDesc, DepthState,
    DepthStencilAttachmentDesc, DispatchComputeCommand, DispatchComputeIndirectCommand,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, MeshId, PassBufferAccess,
    PassBufferBinding, PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding,
    PolygonMode, PrimitiveTopology, RenderError, RenderResult, ShaderBindingDesc,
    ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle,
    ShaderReflectionDesc, ShaderStage, StencilState, StoreOp, StrategyFramePlan, VertexInputLayout,
};

use crate::passes::gpu_particles_spv::{
    GPU_PARTICLES_EMIT_COMP_SPV, GPU_PARTICLES_PREP_DRAW_ARGS_COMP_SPV,
    GPU_PARTICLES_PREP_SIM_ARGS_COMP_SPV, GPU_PARTICLES_RENDER_FRAG_SPV,
    GPU_PARTICLES_RENDER_VERT_SPV, GPU_PARTICLES_SIMULATE_COMP_SPV,
};

pub const VFX_WORKGROUP_SIZE: [u32; 3] = [64, 1, 1];
pub const DEFAULT_MAX_VFX_PARTICLES: u32 = 16_384;
pub const MAX_VFX_PARTICLES_HARD_CAP: u32 = 1_048_576;
pub const INVALID_VFX_BINDLESS_HANDLE: u32 = u32::MAX;
pub const VFX_BLEND_ALPHA: u32 = 0;
pub const VFX_BLEND_ADDITIVE: u32 = 1;
pub const VFX_BILLBOARD_INDEX_COUNT: u32 = 6;
pub const VFX_DRAW_INDIRECT_STRIDE_BYTES: u32 = 20;
pub const VFX_RENDER_FLAG_SOFT_PARTICLES: u32 = 1 << 0;

pub const VFX_ADDITIVE_BLEND_STATE: BlendState = BlendState {
    enabled: true,
    src_color: BlendFactor::One,
    dst_color: BlendFactor::One,
    color_op: BlendOp::Add,
    src_alpha: BlendFactor::Zero,
    dst_alpha: BlendFactor::One,
    alpha_op: BlendOp::Add,
    write_mask: ColorWriteMask::ALL,
};

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ParticleBlendMode {
    #[default]
    AlphaBlended = VFX_BLEND_ALPHA,
    Additive = VFX_BLEND_ADDITIVE,
}

impl ParticleBlendMode {
    #[inline]
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

#[inline]
#[must_use]
pub const fn pack_particle_atlas_and_blend(atlas_frame: u32, blend_mode: ParticleBlendMode) -> u32 {
    (atlas_frame << 1) | (blend_mode.as_u32() & 1)
}

#[inline]
#[must_use]
pub const fn unpack_particle_blend_mode(atlas_frame_and_blend: u32) -> ParticleBlendMode {
    if (atlas_frame_and_blend & 1) == 0 {
        ParticleBlendMode::AlphaBlended
    } else {
        ParticleBlendMode::Additive
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuParticle {
    pub pos_age: [f32; 4],
    pub vel_lifetime: [f32; 4],
    pub color_rgba: [f32; 4],
    pub size_rot_atlas_flags: [f32; 4],
}

const _: () = {
    assert!(size_of::<GpuParticle>() == 64);
    assert!(offset_of!(GpuParticle, pos_age) == 0);
    assert!(offset_of!(GpuParticle, vel_lifetime) == 16);
    assert!(offset_of!(GpuParticle, color_rgba) == 32);
    assert!(offset_of!(GpuParticle, size_rot_atlas_flags) == 48);
};

impl Default for GpuParticle {
    fn default() -> Self {
        Self::new(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            1.0,
            [1.0, 1.0, 1.0, 1.0],
            0.25,
            ParticleBlendMode::AlphaBlended,
            0.5,
        )
    }
}

impl GpuParticle {
    #[must_use]
    pub fn new(
        position: [f32; 3],
        velocity: [f32; 3],
        lifetime_seconds: f32,
        color_rgba: [f32; 4],
        size: f32,
        blend_mode: ParticleBlendMode,
        soft_fade_distance: f32,
    ) -> Self {
        let packed = pack_particle_atlas_and_blend(0, blend_mode);
        Self {
            pos_age: [position[0], position[1], position[2], 0.0],
            vel_lifetime: [velocity[0], velocity[1], velocity[2], lifetime_seconds],
            color_rgba,
            size_rot_atlas_flags: [size, 0.0, f32::from_bits(packed), soft_fade_distance],
        }
    }

    #[must_use]
    pub const fn with_age(mut self, age_seconds: f32) -> Self {
        self.pos_age[3] = age_seconds;
        self
    }

    #[must_use]
    pub const fn with_rotation(mut self, rotation_rad: f32) -> Self {
        self.size_rot_atlas_flags[1] = rotation_rad;
        self
    }

    #[must_use]
    pub fn with_atlas_frame(mut self, atlas_frame: u32, blend_mode: ParticleBlendMode) -> Self {
        let packed = pack_particle_atlas_and_blend(atlas_frame, blend_mode);
        self.size_rot_atlas_flags[2] = f32::from_bits(packed);
        self
    }

    #[must_use]
    pub fn blend_mode(&self) -> ParticleBlendMode {
        unpack_particle_blend_mode(self.size_rot_atlas_flags[2].to_bits())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct ParticleCounters {
    pub dead_count: u32,
    pub alive_count_curr: u32,
    pub alive_count_next: u32,
    pub emit_count_clamped: u32,
    pub sim_dispatch_indirect: [u32; 3],
    pub draw_indirect_count: u32,
}

const _: () = {
    assert!(size_of::<ParticleCounters>() == 32);
    assert!(offset_of!(ParticleCounters, dead_count) == 0);
    assert!(offset_of!(ParticleCounters, alive_count_curr) == 4);
    assert!(offset_of!(ParticleCounters, alive_count_next) == 8);
    assert!(offset_of!(ParticleCounters, emit_count_clamped) == 12);
    assert!(offset_of!(ParticleCounters, sim_dispatch_indirect) == 16);
    assert!(offset_of!(ParticleCounters, draw_indirect_count) == 28);
};

impl ParticleCounters {
    #[must_use]
    pub const fn initialized(max_particles: u32) -> Self {
        Self {
            dead_count: max_particles,
            alive_count_curr: 0,
            alive_count_next: 0,
            emit_count_clamped: 0,
            sim_dispatch_indirect: [0, 1, 1],
            draw_indirect_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct ParticleBucketCounters {
    pub alpha_count: u32,
    pub additive_count: u32,
    pub alpha_draw_count: u32,
    pub additive_draw_count: u32,
}

const _: () = {
    assert!(size_of::<ParticleBucketCounters>() == 16);
    assert!(offset_of!(ParticleBucketCounters, alpha_count) == 0);
    assert!(offset_of!(ParticleBucketCounters, additive_count) == 4);
    assert!(offset_of!(ParticleBucketCounters, alpha_draw_count) == 8);
    assert!(offset_of!(ParticleBucketCounters, additive_draw_count) == 12);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct SimDispatchIndirectArgs {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<SimDispatchIndirectArgs>() == 16);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct ParticleDrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

const _: () = {
    assert!(size_of::<ParticleDrawIndexedIndirectCommand>() == 20);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VfxEmitPushConstants {
    pub dead_list_handle: u32,
    pub alive_curr_handle: u32,
    pub particle_state_handle: u32,
    pub counters_handle: u32,
    pub emit_requests_handle: u32,
    pub emit_count: u32,
    pub max_particles: u32,
    pub emit_requests_capacity: u32,
}

const _: () = {
    assert!(size_of::<VfxEmitPushConstants>() == 32);
    assert!(size_of::<VfxEmitPushConstants>() <= 128);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VfxPrepSimArgsPushConstants {
    pub counters_handle: u32,
    pub bucket_counters_handle: u32,
    pub sim_indirect_handle: u32,
    pub max_particles: u32,
}

const _: () = {
    assert!(size_of::<VfxPrepSimArgsPushConstants>() == 16);
    assert!(size_of::<VfxPrepSimArgsPushConstants>() <= 128);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VfxSimulatePushConstants {
    pub dead_list_handle: u32,
    pub alive_curr_handle: u32,
    pub alive_next_handle: u32,
    pub alive_alpha_handle: u32,
    pub alive_additive_handle: u32,
    pub particle_state_handle: u32,
    pub counters_handle: u32,
    pub bucket_counters_handle: u32,
    pub dt: f32,
    pub gravity_x: f32,
    pub gravity_y: f32,
    pub gravity_z: f32,
    pub drag: f32,
    pub max_particles: u32,
    pub depth_collision_enabled: u32,
    pub depth_tex_handle: u32,
    pub camera_buffer_handle: u32,
    pub depth_sampler_handle: u32,
    pub collision_restitution: f32,
    pub collision_thickness: f32,
}

const _: () = {
    assert!(size_of::<VfxSimulatePushConstants>() == 80);
    assert!(size_of::<VfxSimulatePushConstants>() <= 128);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VfxPrepDrawArgsPushConstants {
    pub counters_handle: u32,
    pub bucket_counters_handle: u32,
    pub draw_indirect_handle: u32,
    pub index_count: u32,
    pub max_particles: u32,
    pub _pad0: u32,
}

const _: () = {
    assert!(size_of::<VfxPrepDrawArgsPushConstants>() == 24);
    assert!(size_of::<VfxPrepDrawArgsPushConstants>() <= 128);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VfxRenderPushConstants {
    pub camera_buffer_handle: u32,
    pub alive_bucket_list_handle: u32,
    pub particle_state_handle: u32,
    pub depth_snapshot_tex_handle: u32,
    pub linear_sampler_handle: u32,
    pub froxel_tex3d_handle: u32,
    pub froxel_sampler_handle: u32,
    pub blend_mode: u32,
    pub froxel_near: f32,
    pub froxel_far: f32,
    pub soft_fade_scale: f32,
    pub flags: u32,
}

const _: () = {
    assert!(size_of::<VfxRenderPushConstants>() == 48);
    assert!(size_of::<VfxRenderPushConstants>() <= 128);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeVfxBuffers {
    pub dead_list: BindlessBufferHandle,
    pub alive_list_a: BindlessBufferHandle,
    pub alive_list_b: BindlessBufferHandle,
    pub alive_alpha_list: BindlessBufferHandle,
    pub alive_additive_list: BindlessBufferHandle,
    pub particle_state: BindlessBufferHandle,
    pub counters: BindlessBufferHandle,
    pub bucket_counters: BindlessBufferHandle,
    pub sim_indirect: BindlessBufferHandle,
    pub draw_indirect: BindlessBufferHandle,
    pub emit_requests: BindlessBufferHandle,
    pub camera_uniform: BindlessBufferHandle,
    pub billboard_mesh_id: MeshId,
}

impl ComputeVfxBuffers {
    #[inline]
    #[must_use]
    pub const fn alive_pair(
        &self,
        frame_index: u64,
    ) -> (BindlessBufferHandle, BindlessBufferHandle) {
        if (frame_index & 1) == 0 {
            (self.alive_list_a, self.alive_list_b)
        } else {
            (self.alive_list_b, self.alive_list_a)
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        let required = [
            ("dead_list", self.dead_list),
            ("alive_list_a", self.alive_list_a),
            ("alive_list_b", self.alive_list_b),
            ("alive_alpha_list", self.alive_alpha_list),
            ("alive_additive_list", self.alive_additive_list),
            ("particle_state", self.particle_state),
            ("counters", self.counters),
            ("bucket_counters", self.bucket_counters),
            ("sim_indirect", self.sim_indirect),
            ("draw_indirect", self.draw_indirect),
            ("emit_requests", self.emit_requests),
            ("camera_uniform", self.camera_uniform),
        ];
        for (label, handle) in required {
            if !handle.is_valid() {
                return Err(RenderError::InvalidInput(format!(
                    "ComputeVfxBuffers.{label} must be a valid BindlessBufferHandle"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputeVfxFrameParams {
    pub frame_index: u64,
    pub emit_count: u32,
    pub emit_requests_capacity: u32,
    pub dt: f32,
    pub gravity: [f32; 3],
    pub drag: f32,
    pub depth_collision_enabled: bool,
    pub collision_restitution: f32,
    pub collision_thickness: f32,
    pub soft_particles_enabled: bool,
    pub soft_fade_scale: f32,
    pub depth_snapshot_tex_handle: u32,
    pub linear_sampler_handle: u32,
    pub froxel_tex3d_handle: u32,
    pub froxel_sampler_handle: u32,
    pub froxel_near: f32,
    pub froxel_far: f32,
}

impl Default for ComputeVfxFrameParams {
    fn default() -> Self {
        Self {
            frame_index: 0,
            emit_count: 0,
            emit_requests_capacity: 1,
            dt: 1.0 / 60.0,
            gravity: [0.0, -9.81, 0.0],
            drag: 0.0,
            depth_collision_enabled: false,
            collision_restitution: 0.5,
            collision_thickness: 0.5,
            soft_particles_enabled: true,
            soft_fade_scale: 1.0,
            depth_snapshot_tex_handle: INVALID_VFX_BINDLESS_HANDLE,
            linear_sampler_handle: INVALID_VFX_BINDLESS_HANDLE,
            froxel_tex3d_handle: INVALID_VFX_BINDLESS_HANDLE,
            froxel_sampler_handle: INVALID_VFX_BINDLESS_HANDLE,
            froxel_near: 0.1,
            froxel_far: 128.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComputeVfxConfig {
    pub enabled: bool,
    pub max_particles: u32,
    pub color_format: CanvasFormat,
    pub depth_format: CanvasFormat,
    pub emit_pass_name: String,
    pub prep_sim_pass_name: String,
    pub simulate_pass_name: String,
    pub prep_draw_pass_name: String,
    pub render_pass_name: String,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for ComputeVfxConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl ComputeVfxConfig {
    #[must_use]
    pub fn standard() -> Self {
        Self {
            enabled: true,
            max_particles: DEFAULT_MAX_VFX_PARTICLES,
            color_format: CanvasFormat::Rgba16Float,
            depth_format: CanvasFormat::D32Float,
            emit_pass_name: "vfx_emit".to_owned(),
            prep_sim_pass_name: "vfx_prep_sim_args".to_owned(),
            simulate_pass_name: "vfx_simulate".to_owned(),
            prep_draw_pass_name: "vfx_prep_draw_args".to_owned(),
            render_pass_name: "vfx_render".to_owned(),
            side_effect: true,
            capture_output: false,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.max_particles == 0 || self.max_particles > MAX_VFX_PARTICLES_HARD_CAP {
            return Err(RenderError::InvalidInput(format!(
                "ComputeVfxConfig.max_particles must be in 1..={MAX_VFX_PARTICLES_HARD_CAP}, got {}",
                self.max_particles
            )));
        }
        if !self.depth_format.has_depth() {
            return Err(RenderError::InvalidInput(format!(
                "ComputeVfxConfig.depth_format must have depth, got {:?}",
                self.depth_format
            )));
        }
        if self.color_format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "ComputeVfxConfig.color_format must be a color format, got {:?}",
                self.color_format
            )));
        }
        for (label, name) in [
            ("emit_pass_name", &self.emit_pass_name),
            ("prep_sim_pass_name", &self.prep_sim_pass_name),
            ("simulate_pass_name", &self.simulate_pass_name),
            ("prep_draw_pass_name", &self.prep_draw_pass_name),
            ("render_pass_name", &self.render_pass_name),
        ] {
            if name.is_empty() {
                return Err(RenderError::InvalidInput(format!(
                    "ComputeVfxConfig.{label} must not be empty"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComputeVfxOutputs {
    pub emit_pipeline: Option<ShaderPipelineHandle>,
    pub prep_sim_pipeline: ShaderPipelineHandle,
    pub simulate_pipeline: ShaderPipelineHandle,
    pub prep_draw_pipeline: ShaderPipelineHandle,
    pub render_alpha_pipeline: ShaderPipelineHandle,
    pub render_additive_pipeline: ShaderPipelineHandle,
    pub alive_curr_buffer: BindlessBufferHandle,
    pub alive_next_buffer: BindlessBufferHandle,
}

#[must_use]
pub fn compute_soft_particle_fade_cpu(
    scene_linear_z: f32,
    particle_linear_z: f32,
    soft_fade_distance: f32,
) -> f32 {
    let denom = soft_fade_distance.max(1e-4);
    ((scene_linear_z - particle_linear_z) / denom).clamp(0.0, 1.0)
}

#[must_use]
pub fn composite_vfx_particle_cpu(
    particle_rgba: [f32; 4],
    dst_rgba: [f32; 4],
    soft_fade: f32,
    froxel_fog: [f32; 4],
    blend_mode: ParticleBlendMode,
) -> [f32; 4] {
    let fade = soft_fade.clamp(0.0, 1.0);
    let transmittance = froxel_fog[3];
    match blend_mode {
        ParticleBlendMode::AlphaBlended => {
            let src_a = (particle_rgba[3] * fade).clamp(0.0, 1.0);
            let src_r = particle_rgba[0] * transmittance + froxel_fog[0];
            let src_g = particle_rgba[1] * transmittance + froxel_fog[1];
            let src_b = particle_rgba[2] * transmittance + froxel_fog[2];
            [
                src_r * src_a + dst_rgba[0] * (1.0 - src_a),
                src_g * src_a + dst_rgba[1] * (1.0 - src_a),
                src_b * src_a + dst_rgba[2] * (1.0 - src_a),
                src_a + dst_rgba[3] * (1.0 - src_a),
            ]
        }
        ParticleBlendMode::Additive => {
            let scale = fade * transmittance;
            [
                particle_rgba[0] * scale + dst_rgba[0],
                particle_rgba[1] * scale + dst_rgba[1],
                particle_rgba[2] * scale + dst_rgba[2],
                dst_rgba[3],
            ]
        }
    }
}

#[must_use]
pub fn vfx_billboard_quad_mesh_data() -> MeshData {
    let vertices = vec![
        PbrVertex::new([-0.5, -0.5, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.5, -0.5, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.5, 0.5, 0.0], [0.0, 0.0, 1.0]),
    ];
    let indices = vec![0, 1, 2, 2, 1, 3];
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, VFX_BILLBOARD_INDEX_COUNT, 0)],
        vec![PbrMaterial::default()],
    )
}

fn bindless_storage_only_bindings(stage_mask: u32) -> Vec<ShaderBindingDesc> {
    vec![ShaderBindingDesc {
        set: 0,
        binding: 2,
        kind: ShaderBindingKind::StorageBuffer,
        count: 1024,
        stage_mask,
    }]
}

fn bindless_full_vfx_bindings(stage_mask: u32) -> Vec<ShaderBindingDesc> {
    vec![
        ShaderBindingDesc {
            set: 0,
            binding: 0,
            kind: ShaderBindingKind::SampledImage,
            count: 4480,
            stage_mask,
        },
        ShaderBindingDesc {
            set: 0,
            binding: 1,
            kind: ShaderBindingKind::Sampler,
            count: 64,
            stage_mask,
        },
        ShaderBindingDesc {
            set: 0,
            binding: 2,
            kind: ShaderBindingKind::StorageBuffer,
            count: 1024,
            stage_mask,
        },
        ShaderBindingDesc {
            set: 0,
            binding: 5,
            kind: ShaderBindingKind::SampledImage,
            count: 64,
            stage_mask,
        },
    ]
}

#[derive(Debug, Clone)]
pub struct ComputeVfxPart {
    config: ComputeVfxConfig,
}

impl ComputeVfxPart {
    pub fn new(config: ComputeVfxConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &ComputeVfxConfig {
        &self.config
    }

    #[must_use]
    pub const fn emit_shader_spirv() -> &'static [u32] {
        GPU_PARTICLES_EMIT_COMP_SPV
    }

    #[must_use]
    pub const fn prep_sim_args_shader_spirv() -> &'static [u32] {
        GPU_PARTICLES_PREP_SIM_ARGS_COMP_SPV
    }

    #[must_use]
    pub const fn simulate_shader_spirv() -> &'static [u32] {
        GPU_PARTICLES_SIMULATE_COMP_SPV
    }

    #[must_use]
    pub const fn prep_draw_args_shader_spirv() -> &'static [u32] {
        GPU_PARTICLES_PREP_DRAW_ARGS_COMP_SPV
    }

    #[must_use]
    pub const fn render_vert_shader_spirv() -> &'static [u32] {
        GPU_PARTICLES_RENDER_VERT_SPV
    }

    #[must_use]
    pub const fn render_frag_shader_spirv() -> &'static [u32] {
        GPU_PARTICLES_RENDER_FRAG_SPV
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        target_color_canvas: CanvasId,
        prepass_depth_canvas: CanvasId,
        depth_snapshot_canvas: Option<CanvasId>,
        buffers: &ComputeVfxBuffers,
        params: &ComputeVfxFrameParams,
    ) -> RenderResult<Option<ComputeVfxOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        buffers.validate()?;
        if !target_color_canvas.is_valid() {
            return Err(RenderError::InvalidInput(
                "ComputeVfxPart target_color_canvas must be valid".to_owned(),
            ));
        }
        if !prepass_depth_canvas.is_valid() {
            return Err(RenderError::InvalidInput(
                "ComputeVfxPart prepass_depth_canvas must be valid".to_owned(),
            ));
        }
        if let Some(snapshot_canvas) = depth_snapshot_canvas {
            if !snapshot_canvas.is_valid() {
                return Err(RenderError::InvalidInput(
                    "ComputeVfxPart depth_snapshot_canvas must be valid when provided".to_owned(),
                ));
            }
            if snapshot_canvas == prepass_depth_canvas {
                return Err(RenderError::InvalidInput(
                    "ComputeVfxPart forbids binding the same canvas as both DepthStencilRead and SampledRead; pass a separate depth snapshot canvas".to_owned(),
                ));
            }
        }

        let (alive_curr, alive_next) = buffers.alive_pair(params.frame_index);

        let emit_pipeline = if params.emit_count > 0 {
            let push_size = size_of::<VfxEmitPushConstants>() as u32;
            let pipe = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "main".to_owned(),
                    spirv_words: GPU_PARTICLES_EMIT_COMP_SPV.to_vec(),
                    source_label: "gpu_particles_emit.comp".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: push_size,
                        workgroup_size: VFX_WORKGROUP_SIZE,
                        bindings: bindless_storage_only_bindings(0b100),
                    },
                },
                push_constant_size: push_size,
                workgroup_size: VFX_WORKGROUP_SIZE,
            }));

            let pc = VfxEmitPushConstants {
                dead_list_handle: buffers.dead_list.raw(),
                alive_curr_handle: alive_curr.raw(),
                particle_state_handle: buffers.particle_state.raw(),
                counters_handle: buffers.counters.raw(),
                emit_requests_handle: buffers.emit_requests.raw(),
                emit_count: params.emit_count,
                max_particles: self.config.max_particles,
                emit_requests_capacity: params.emit_requests_capacity.max(1),
            };
            plan.add_pass(PassDesc {
                name: self.config.emit_pass_name.clone(),
                kind: PassKind::Compute,
                accesses: Vec::new(),
                buffer_accesses: vec![
                    PassBufferBinding::whole(buffers.dead_list, PassBufferAccess::ShaderRead),
                    PassBufferBinding::whole(buffers.emit_requests, PassBufferAccess::ShaderRead),
                    PassBufferBinding::whole(alive_curr, PassBufferAccess::ShaderWrite),
                    PassBufferBinding::whole(buffers.particle_state, PassBufferAccess::ShaderWrite),
                    PassBufferBinding::whole(buffers.counters, PassBufferAccess::ShaderReadWrite),
                ],
                color_attachments: Vec::new(),
                depth_stencil_attachment: None,
                side_effect: self.config.side_effect,
                capture_output: false,
                commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                    pipeline: pipe,
                    push_constants: bytemuck::bytes_of(&pc).to_vec(),
                    group_count: [params.emit_count.div_ceil(VFX_WORKGROUP_SIZE[0]), 1, 1],
                })],
            });
            Some(pipe)
        } else {
            None
        };

        let prep_sim_push_size = size_of::<VfxPrepSimArgsPushConstants>() as u32;
        let prep_sim_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "main".to_owned(),
                    spirv_words: GPU_PARTICLES_PREP_SIM_ARGS_COMP_SPV.to_vec(),
                    source_label: "gpu_particles_prep_sim_args.comp".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: prep_sim_push_size,
                        workgroup_size: [1, 1, 1],
                        bindings: bindless_storage_only_bindings(0b100),
                    },
                },
                push_constant_size: prep_sim_push_size,
                workgroup_size: [1, 1, 1],
            }));

        let prep_sim_pc = VfxPrepSimArgsPushConstants {
            counters_handle: buffers.counters.raw(),
            bucket_counters_handle: buffers.bucket_counters.raw(),
            sim_indirect_handle: buffers.sim_indirect.raw(),
            max_particles: self.config.max_particles,
        };
        plan.add_pass(PassDesc {
            name: self.config.prep_sim_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(buffers.counters, PassBufferAccess::ShaderReadWrite),
                PassBufferBinding::whole(buffers.bucket_counters, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(buffers.sim_indirect, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: false,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: prep_sim_pipeline,
                push_constants: bytemuck::bytes_of(&prep_sim_pc).to_vec(),
                group_count: [1, 1, 1],
            })],
        });

        let sim_push_size = size_of::<VfxSimulatePushConstants>() as u32;
        let simulate_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "main".to_owned(),
                    spirv_words: GPU_PARTICLES_SIMULATE_COMP_SPV.to_vec(),
                    source_label: "gpu_particles_simulate.comp".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: sim_push_size,
                        workgroup_size: VFX_WORKGROUP_SIZE,
                        bindings: bindless_full_vfx_bindings(0b100),
                    },
                },
                push_constant_size: sim_push_size,
                workgroup_size: VFX_WORKGROUP_SIZE,
            }));

        let mut sim_accesses = Vec::new();
        if params.depth_collision_enabled
            && let Some(snapshot_canvas) = depth_snapshot_canvas
        {
            sim_accesses.push(PassResourceBinding::new(
                snapshot_canvas,
                PassResourceAccess::SampledRead,
            ));
        }

        let sim_pc = VfxSimulatePushConstants {
            dead_list_handle: buffers.dead_list.raw(),
            alive_curr_handle: alive_curr.raw(),
            alive_next_handle: alive_next.raw(),
            alive_alpha_handle: buffers.alive_alpha_list.raw(),
            alive_additive_handle: buffers.alive_additive_list.raw(),
            particle_state_handle: buffers.particle_state.raw(),
            counters_handle: buffers.counters.raw(),
            bucket_counters_handle: buffers.bucket_counters.raw(),
            dt: params.dt,
            gravity_x: params.gravity[0],
            gravity_y: params.gravity[1],
            gravity_z: params.gravity[2],
            drag: params.drag,
            max_particles: self.config.max_particles,
            depth_collision_enabled: u32::from(params.depth_collision_enabled),
            depth_tex_handle: params.depth_snapshot_tex_handle,
            camera_buffer_handle: buffers.camera_uniform.raw(),
            depth_sampler_handle: params.linear_sampler_handle,
            collision_restitution: params.collision_restitution,
            collision_thickness: params.collision_thickness,
        };
        plan.add_pass(PassDesc {
            name: self.config.simulate_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: sim_accesses,
            buffer_accesses: vec![
                PassBufferBinding::whole(
                    buffers.sim_indirect,
                    PassBufferAccess::IndirectCommandRead,
                ),
                PassBufferBinding::whole(buffers.counters, PassBufferAccess::ShaderReadWrite),
                PassBufferBinding::whole(alive_curr, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(buffers.camera_uniform, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(alive_next, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(buffers.dead_list, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(buffers.alive_alpha_list, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(
                    buffers.alive_additive_list,
                    PassBufferAccess::ShaderWrite,
                ),
                PassBufferBinding::whole(buffers.particle_state, PassBufferAccess::ShaderReadWrite),
                PassBufferBinding::whole(
                    buffers.bucket_counters,
                    PassBufferAccess::ShaderReadWrite,
                ),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: false,
            commands: vec![PassCommand::DispatchComputeIndirect(
                DispatchComputeIndirectCommand {
                    pipeline: simulate_pipeline,
                    push_constants: bytemuck::bytes_of(&sim_pc).to_vec(),
                    indirect_buffer: buffers.sim_indirect,
                    offset_bytes: 0,
                },
            )],
        });

        let prep_draw_push_size = size_of::<VfxPrepDrawArgsPushConstants>() as u32;
        let prep_draw_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "main".to_owned(),
                    spirv_words: GPU_PARTICLES_PREP_DRAW_ARGS_COMP_SPV.to_vec(),
                    source_label: "gpu_particles_prep_draw_args.comp".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: prep_draw_push_size,
                        workgroup_size: [1, 1, 1],
                        bindings: bindless_storage_only_bindings(0b100),
                    },
                },
                push_constant_size: prep_draw_push_size,
                workgroup_size: [1, 1, 1],
            }));

        let prep_draw_pc = VfxPrepDrawArgsPushConstants {
            counters_handle: buffers.counters.raw(),
            bucket_counters_handle: buffers.bucket_counters.raw(),
            draw_indirect_handle: buffers.draw_indirect.raw(),
            index_count: VFX_BILLBOARD_INDEX_COUNT,
            max_particles: self.config.max_particles,
            _pad0: 0,
        };
        plan.add_pass(PassDesc {
            name: self.config.prep_draw_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(buffers.counters, PassBufferAccess::ShaderReadWrite),
                PassBufferBinding::whole(
                    buffers.bucket_counters,
                    PassBufferAccess::ShaderReadWrite,
                ),
                PassBufferBinding::whole(buffers.draw_indirect, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: false,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: prep_draw_pipeline,
                push_constants: bytemuck::bytes_of(&prep_draw_pc).to_vec(),
                group_count: [1, 1, 1],
            })],
        });

        let render_push_size = size_of::<VfxRenderPushConstants>() as u32;
        let make_render_pipeline = |blend_state: BlendState| {
            ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                vertex_shader: ShaderModuleDesc {
                    stage: ShaderStage::Vertex,
                    entry_point: "main".to_owned(),
                    spirv_words: GPU_PARTICLES_RENDER_VERT_SPV.to_vec(),
                    source_label: "gpu_particles_render.vert".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: render_push_size,
                        workgroup_size: [1, 1, 1],
                        bindings: bindless_storage_only_bindings(0b001),
                    },
                },
                fragment_shader: Some(ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: GPU_PARTICLES_RENDER_FRAG_SPV.to_vec(),
                    source_label: "gpu_particles_render.frag".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: render_push_size,
                        workgroup_size: [1, 1, 1],
                        bindings: bindless_full_vfx_bindings(0b010),
                    },
                }),
                vertex_layout: VertexInputLayout::default(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_state: DepthState::REVERSE_Z_READ_ONLY,
                stencil_state: StencilState::default(),
                color_formats: vec![self.config.color_format],
                blend_states: vec![blend_state],
                depth_stencil_format: Some(self.config.depth_format),
                msaa_samples: 1,
                push_constant_size: render_push_size,
            })
        };

        let render_alpha_pipeline =
            plan.add_pipeline(make_render_pipeline(BlendState::ALPHA_BLEND));
        let render_additive_pipeline =
            plan.add_pipeline(make_render_pipeline(VFX_ADDITIVE_BLEND_STATE));

        let render_flags = if params.soft_particles_enabled {
            VFX_RENDER_FLAG_SOFT_PARTICLES
        } else {
            0
        };
        let alpha_pc = VfxRenderPushConstants {
            camera_buffer_handle: buffers.camera_uniform.raw(),
            alive_bucket_list_handle: buffers.alive_alpha_list.raw(),
            particle_state_handle: buffers.particle_state.raw(),
            depth_snapshot_tex_handle: params.depth_snapshot_tex_handle,
            linear_sampler_handle: params.linear_sampler_handle,
            froxel_tex3d_handle: params.froxel_tex3d_handle,
            froxel_sampler_handle: params.froxel_sampler_handle,
            blend_mode: VFX_BLEND_ALPHA,
            froxel_near: params.froxel_near,
            froxel_far: params.froxel_far,
            soft_fade_scale: params.soft_fade_scale,
            flags: render_flags,
        };
        let additive_pc = VfxRenderPushConstants {
            alive_bucket_list_handle: buffers.alive_additive_list.raw(),
            blend_mode: VFX_BLEND_ADDITIVE,
            ..alpha_pc
        };

        let mut render_accesses = vec![
            PassResourceBinding::new(
                target_color_canvas,
                PassResourceAccess::ColorAttachmentWrite,
            ),
            PassResourceBinding::new(prepass_depth_canvas, PassResourceAccess::DepthStencilRead),
        ];
        if let Some(snapshot_canvas) = depth_snapshot_canvas {
            render_accesses.push(PassResourceBinding::new(
                snapshot_canvas,
                PassResourceAccess::SampledRead,
            ));
        }

        plan.add_pass(PassDesc {
            name: self.config.render_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: render_accesses,
            buffer_accesses: vec![
                PassBufferBinding::whole(
                    buffers.draw_indirect,
                    PassBufferAccess::IndirectCommandRead,
                ),
                PassBufferBinding::whole(
                    buffers.bucket_counters,
                    PassBufferAccess::IndirectCommandRead,
                ),
                PassBufferBinding::whole(buffers.alive_alpha_list, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(buffers.alive_additive_list, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(buffers.particle_state, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(buffers.camera_uniform, PassBufferAccess::ShaderRead),
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: target_color_canvas,
                load_op: LoadOp::Load,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: prepass_depth_canvas,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::DontCare,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: true,
            }),
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![
                PassCommand::Draw(DrawCommand {
                    pipeline: render_alpha_pipeline,
                    push_constants: bytemuck::bytes_of(&alpha_pc).to_vec(),
                    primitive: DrawPrimitive::IndirectCount {
                        mesh_id: buffers.billboard_mesh_id,
                        indirect_buffer: buffers.draw_indirect,
                        indirect_offset_bytes: 0,
                        count_buffer: buffers.bucket_counters,
                        count_offset_bytes: offset_of!(ParticleBucketCounters, alpha_draw_count)
                            as u64,
                        max_draw_count: 1,
                        stride_bytes: VFX_DRAW_INDIRECT_STRIDE_BYTES,
                    },
                }),
                PassCommand::Draw(DrawCommand {
                    pipeline: render_additive_pipeline,
                    push_constants: bytemuck::bytes_of(&additive_pc).to_vec(),
                    primitive: DrawPrimitive::IndirectCount {
                        mesh_id: buffers.billboard_mesh_id,
                        indirect_buffer: buffers.draw_indirect,
                        indirect_offset_bytes: size_of::<ParticleDrawIndexedIndirectCommand>()
                            as u64,
                        count_buffer: buffers.bucket_counters,
                        count_offset_bytes: offset_of!(ParticleBucketCounters, additive_draw_count)
                            as u64,
                        max_draw_count: 1,
                        stride_bytes: VFX_DRAW_INDIRECT_STRIDE_BYTES,
                    },
                }),
            ],
        });

        Ok(Some(ComputeVfxOutputs {
            emit_pipeline,
            prep_sim_pipeline,
            simulate_pipeline,
            prep_draw_pipeline,
            render_alpha_pipeline,
            render_additive_pipeline,
            alive_curr_buffer: alive_curr,
            alive_next_buffer: alive_next,
        }))
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_render::{
        BindlessBufferHandle, BlendFactor, BlendState, CanvasDesc, CanvasDimension, CanvasExtent,
        CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage, MeshId, StrategyFramePlan,
    };

    use super::{
        ComputeVfxBuffers, ComputeVfxConfig, ComputeVfxFrameParams, ComputeVfxPart, GpuParticle,
        ParticleBlendMode, ParticleCounters, VFX_ADDITIVE_BLEND_STATE, composite_vfx_particle_cpu,
        compute_soft_particle_fade_cpu, pack_particle_atlas_and_blend, unpack_particle_blend_mode,
        vfx_billboard_quad_mesh_data,
    };

    fn sample_buffers() -> ComputeVfxBuffers {
        ComputeVfxBuffers {
            dead_list: BindlessBufferHandle::new(0),
            alive_list_a: BindlessBufferHandle::new(1),
            alive_list_b: BindlessBufferHandle::new(2),
            alive_alpha_list: BindlessBufferHandle::new(3),
            alive_additive_list: BindlessBufferHandle::new(4),
            particle_state: BindlessBufferHandle::new(5),
            counters: BindlessBufferHandle::new(6),
            bucket_counters: BindlessBufferHandle::new(7),
            sim_indirect: BindlessBufferHandle::new(8),
            draw_indirect: BindlessBufferHandle::new(9),
            emit_requests: BindlessBufferHandle::new(10),
            camera_uniform: BindlessBufferHandle::new(11),
            billboard_mesh_id: MeshId::new(1),
        }
    }

    #[test]
    fn additive_blend_state_uses_one_over_one_not_src_alpha() {
        const {
            assert!(VFX_ADDITIVE_BLEND_STATE.enabled);
        }
        assert_eq!(VFX_ADDITIVE_BLEND_STATE.src_color, BlendFactor::One);
        assert_eq!(VFX_ADDITIVE_BLEND_STATE.dst_color, BlendFactor::One);
        assert_ne!(
            VFX_ADDITIVE_BLEND_STATE.src_color,
            BlendState::ADDITIVE.src_color
        );
    }

    #[test]
    fn particle_packing_and_soft_fade_contract() {
        let alpha_bits = pack_particle_atlas_and_blend(7, ParticleBlendMode::AlphaBlended);
        let add_bits = pack_particle_atlas_and_blend(7, ParticleBlendMode::Additive);
        assert_eq!(
            unpack_particle_blend_mode(alpha_bits),
            ParticleBlendMode::AlphaBlended
        );
        assert_eq!(
            unpack_particle_blend_mode(add_bits),
            ParticleBlendMode::Additive
        );

        let p = GpuParticle::new(
            [1.0, 2.0, 3.0],
            [0.0, 1.0, 0.0],
            2.0,
            [1.0, 0.5, 0.25, 0.8],
            0.5,
            ParticleBlendMode::Additive,
            1.0,
        );
        assert_eq!(p.blend_mode(), ParticleBlendMode::Additive);

        assert!((compute_soft_particle_fade_cpu(5.0, 5.0, 1.0) - 0.0).abs() < 1e-6);
        assert!((compute_soft_particle_fade_cpu(5.5, 5.0, 1.0) - 0.5).abs() < 1e-6);
        assert!((compute_soft_particle_fade_cpu(7.0, 5.0, 1.0) - 1.0).abs() < 1e-6);

        let alpha_out = composite_vfx_particle_cpu(
            [1.0, 0.0, 0.0, 0.8],
            [0.0, 1.0, 0.0, 1.0],
            0.5,
            [0.1, 0.2, 0.3, 0.5],
            ParticleBlendMode::AlphaBlended,
        );
        assert!((alpha_out[0] - (0.6 * 0.4)).abs() < 1e-5);
        assert!((alpha_out[1] - (0.2 * 0.4 + 0.6)).abs() < 1e-5);

        let add_out = composite_vfx_particle_cpu(
            [1.0, 0.5, 0.2, 0.1],
            [0.2, 0.3, 0.4, 1.0],
            0.5,
            [0.9, 0.9, 0.9, 0.5],
            ParticleBlendMode::Additive,
        );
        assert!((add_out[0] - (0.2 + 1.0 * 0.25)).abs() < 1e-5);
        assert!((add_out[1] - (0.3 + 0.5 * 0.25)).abs() < 1e-5);
        assert!((add_out[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn attach_builds_five_passes_and_rejects_same_depth_canvas() {
        let part = ComputeVfxPart::new(ComputeVfxConfig::standard()).expect("valid config");
        let buffers = sample_buffers();
        let make_plan = || {
            let mut plan = StrategyFramePlan::new(CanvasDesc {
                name: "hdr_color".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            });
            let depth = plan.add_canvas(CanvasDesc {
                name: "prepass_depth".to_owned(),
                format: CanvasFormat::D32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
            });
            let snap = plan.add_canvas(CanvasDesc {
                name: "depth_snapshot".to_owned(),
                format: CanvasFormat::R32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::SAMPLED | CanvasUsage::STORAGE,
            });
            (plan, CanvasId::new(0), depth, snap)
        };

        let (mut plan, color, depth, snap) = make_plan();
        let params = ComputeVfxFrameParams {
            emit_count: 128,
            ..ComputeVfxFrameParams::default()
        };
        let outputs = part
            .attach(&mut plan, color, depth, Some(snap), &buffers, &params)
            .expect("attach")
            .expect("enabled");
        assert!(outputs.emit_pipeline.is_some());
        assert_eq!(plan.passes.len(), 5);
        assert_eq!(outputs.alive_curr_buffer, buffers.alive_list_a);
        assert_eq!(outputs.alive_next_buffer, buffers.alive_list_b);

        let (mut plan2, color2, depth2, snap2) = make_plan();
        let err = part.attach(&mut plan2, color2, depth2, Some(depth2), &buffers, &params);
        assert!(err.is_err());

        let zero_params = ComputeVfxFrameParams {
            frame_index: 1,
            emit_count: 0,
            ..ComputeVfxFrameParams::default()
        };
        let outputs2 = part
            .attach(
                &mut plan2,
                color2,
                depth2,
                Some(snap2),
                &buffers,
                &zero_params,
            )
            .expect("attach zero emit")
            .expect("enabled");
        assert!(outputs2.emit_pipeline.is_none());
        assert_eq!(plan2.passes.len(), 4);
        assert_eq!(outputs2.alive_curr_buffer, buffers.alive_list_b);
        assert_eq!(outputs2.alive_next_buffer, buffers.alive_list_a);

        let counters = ParticleCounters::initialized(1024);
        assert_eq!(counters.dead_count, 1024);
        assert_eq!(counters.alive_count_curr, 0);

        let quad = vfx_billboard_quad_mesh_data();
        assert_eq!(quad.vertices.len(), 4);
        assert_eq!(quad.indices.len(), 6);
    }
}
