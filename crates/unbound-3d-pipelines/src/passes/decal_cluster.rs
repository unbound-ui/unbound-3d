use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use serde::{Deserialize, Serialize};
use unbound_3d_render::{
    BindlessBufferHandle, CompareOp, ComputePipelineDesc, DispatchComputeCommand, PassBufferAccess,
    PassBufferBinding, PassCommand, PassDesc, PassKind, RenderError, RenderResult,
    ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilFaceState, StencilOp,
    StencilState, StrategyFramePlan,
};

use crate::passes::decal_shaders_spv::DECAL_CLUSTER_CULL_COMP_SPV;

pub const CLUSTER_DIM: [u32; 3] = [16, 9, 24];
pub const DECAL_CLUSTER_COUNT: u32 = CLUSTER_DIM[0] * CLUSTER_DIM[1] * CLUSTER_DIM[2];
pub const MAX_DECALS_PER_CLUSTER: u32 = 32;
pub const MAX_ACTIVE_DECALS: u32 = 512;
pub const DECAL_CULL_WORKGROUP_SIZE: [u32; 3] = [4, 4, 4];

pub const STENCIL_RECEIVE_DECALS: u8 = 0x01;

pub const DECAL_BLEND_ALPHA: u32 = 0;
pub const DECAL_BLEND_MULTIPLY: u32 = 1;
pub const DECAL_BLEND_NORMAL_ONLY: u32 = 2;
pub const DECAL_BLEND_EMISSIVE: u32 = 3;

pub const DECAL_FLAG_AFFECT_ALBEDO: u32 = 1 << 0;
pub const DECAL_FLAG_AFFECT_NORMAL: u32 = 1 << 1;
pub const DECAL_FLAG_AFFECT_ORM: u32 = 1 << 2;
pub const DECAL_FLAG_TOON_MODULATE: u32 = 1 << 3;
pub const DECAL_FLAGS_DEFAULT: u32 =
    DECAL_FLAG_AFFECT_ALBEDO | DECAL_FLAG_AFFECT_NORMAL | DECAL_FLAG_AFFECT_ORM;

pub const INVALID_DECAL_HANDLE: u32 = u32::MAX;

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DecalBlendMode {
    #[default]
    Alpha = DECAL_BLEND_ALPHA,
    Multiply = DECAL_BLEND_MULTIPLY,
    NormalOnly = DECAL_BLEND_NORMAL_ONLY,
    Emissive = DECAL_BLEND_EMISSIVE,
}

impl DecalBlendMode {
    #[must_use]
    pub const fn as_u32(self) -> u32 {
        self as u32
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuDecalData {
    pub world_to_decal_row0: [f32; 4],
    pub world_to_decal_row1: [f32; 4],
    pub world_to_decal_row2: [f32; 4],
    pub albedo_tint: [f32; 4],
    pub emissive_strength: [f32; 4],
    pub tex_handles: [u32; 4],
    pub surface_params: [f32; 4],
    pub meta: [u32; 4],
}

const _: () = {
    assert!(size_of::<GpuDecalData>() == 128);
    assert!(offset_of!(GpuDecalData, world_to_decal_row0) == 0);
    assert!(offset_of!(GpuDecalData, world_to_decal_row1) == 16);
    assert!(offset_of!(GpuDecalData, world_to_decal_row2) == 32);
    assert!(offset_of!(GpuDecalData, albedo_tint) == 48);
    assert!(offset_of!(GpuDecalData, emissive_strength) == 64);
    assert!(offset_of!(GpuDecalData, tex_handles) == 80);
    assert!(offset_of!(GpuDecalData, surface_params) == 96);
    assert!(offset_of!(GpuDecalData, meta) == 112);
};

impl Default for GpuDecalData {
    fn default() -> Self {
        Self::from_world_to_decal(Mat4::IDENTITY)
    }
}

impl GpuDecalData {
    #[must_use]
    pub fn from_world_to_decal(world_to_decal: Mat4) -> Self {
        let row0 = world_to_decal.row(0).to_array();
        let row1 = world_to_decal.row(1).to_array();
        let row2 = world_to_decal.row(2).to_array();
        Self {
            world_to_decal_row0: row0,
            world_to_decal_row1: row1,
            world_to_decal_row2: row2,
            albedo_tint: [1.0, 1.0, 1.0, 1.0],
            emissive_strength: [0.0, 0.0, 0.0, 0.0],
            tex_handles: [INVALID_DECAL_HANDLE; 4],
            surface_params: [-1.0, 1.0, -1.0, -1.0],
            meta: [u32::MAX, DECAL_BLEND_ALPHA, 0, DECAL_FLAGS_DEFAULT],
        }
    }

    #[must_use]
    pub fn from_decal_to_world(decal_to_world: Mat4) -> Self {
        Self::from_world_to_decal(decal_to_world.inverse())
    }

    #[must_use]
    pub const fn with_albedo_tint(mut self, rgba: [f32; 4]) -> Self {
        self.albedo_tint = rgba;
        self
    }

    #[must_use]
    pub const fn with_emissive(mut self, rgb: [f32; 3], strength: f32) -> Self {
        self.emissive_strength = [rgb[0], rgb[1], rgb[2], strength];
        self
    }

    #[must_use]
    pub const fn with_tex_handles(
        mut self,
        albedo_tex: u32,
        normal_tex: u32,
        orm_tex: u32,
        sampler_idx: u32,
    ) -> Self {
        self.tex_handles = [albedo_tex, normal_tex, orm_tex, sampler_idx];
        self
    }

    #[must_use]
    pub const fn with_fade_angle_cos(mut self, fade_angle_cos: f32) -> Self {
        self.surface_params[0] = fade_angle_cos;
        self
    }

    #[must_use]
    pub const fn with_normal_blend_weight(mut self, weight: f32) -> Self {
        self.surface_params[1] = weight;
        self
    }

    #[must_use]
    pub const fn with_orm_overrides(
        mut self,
        roughness_override: f32,
        metallic_override: f32,
    ) -> Self {
        self.surface_params[2] = roughness_override;
        self.surface_params[3] = metallic_override;
        self
    }

    #[must_use]
    pub const fn with_target_layer_mask(mut self, target_layer_mask: u32) -> Self {
        self.meta[0] = target_layer_mask;
        self
    }

    #[must_use]
    pub const fn with_blend_mode(mut self, mode: DecalBlendMode) -> Self {
        self.meta[1] = mode.as_u32();
        self
    }

    #[must_use]
    pub const fn with_sort_priority(mut self, sort_priority: u32) -> Self {
        self.meta[2] = sort_priority;
        self
    }

    #[must_use]
    pub const fn with_flags(mut self, flags: u32) -> Self {
        self.meta[3] = flags;
        self
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct DecalClusterHeader {
    pub offset: u32,
    pub count: u32,
}

const _: () = {
    assert!(size_of::<DecalClusterHeader>() == 8);
    assert!(offset_of!(DecalClusterHeader, offset) == 0);
    assert!(offset_of!(DecalClusterHeader, count) == 4);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DecalClusterCullPushConstants {
    pub inv_view_proj: [[f32; 4]; 4],
    pub decal_buffer_handle: u32,
    pub cluster_header_buffer_handle: u32,
    pub cluster_index_buffer_handle: u32,
    pub decal_count: u32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub cluster_dim_x: u32,
    pub cluster_dim_y: u32,
    pub cluster_dim_z: u32,
    pub max_decals_per_cluster: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = {
    assert!(size_of::<DecalClusterCullPushConstants>() == 112);
    assert!(size_of::<DecalClusterCullPushConstants>() <= 128);
    assert!(offset_of!(DecalClusterCullPushConstants, inv_view_proj) == 0);
    assert!(offset_of!(DecalClusterCullPushConstants, decal_buffer_handle) == 64);
    assert!(offset_of!(DecalClusterCullPushConstants, cluster_header_buffer_handle) == 68);
    assert!(offset_of!(DecalClusterCullPushConstants, cluster_index_buffer_handle) == 72);
    assert!(offset_of!(DecalClusterCullPushConstants, decal_count) == 76);
    assert!(offset_of!(DecalClusterCullPushConstants, near_plane) == 80);
    assert!(offset_of!(DecalClusterCullPushConstants, far_plane) == 84);
    assert!(offset_of!(DecalClusterCullPushConstants, cluster_dim_x) == 88);
    assert!(offset_of!(DecalClusterCullPushConstants, cluster_dim_y) == 92);
    assert!(offset_of!(DecalClusterCullPushConstants, cluster_dim_z) == 96);
    assert!(offset_of!(DecalClusterCullPushConstants, max_decals_per_cluster) == 100);
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecalClusterConfig {
    pub enabled: bool,
    pub pass_name: String,
    pub cluster_dim: [u32; 3],
    pub max_decals_per_cluster: u32,
    pub max_active_decals: u32,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for DecalClusterConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl DecalClusterConfig {
    #[must_use]
    pub fn standard() -> Self {
        Self {
            enabled: true,
            pass_name: "decal_cluster_cull".to_owned(),
            cluster_dim: CLUSTER_DIM,
            max_decals_per_cluster: MAX_DECALS_PER_CLUSTER,
            max_active_decals: MAX_ACTIVE_DECALS,
            side_effect: true,
            capture_output: false,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "decal cluster pass_name must not be empty".to_owned(),
            ));
        }
        if self.cluster_dim[0] == 0 || self.cluster_dim[1] == 0 || self.cluster_dim[2] == 0 {
            return Err(RenderError::InvalidInput(format!(
                "decal cluster dimensions must be non-zero, got {:?}",
                self.cluster_dim
            )));
        }
        if self.max_decals_per_cluster == 0 || self.max_decals_per_cluster > MAX_DECALS_PER_CLUSTER
        {
            return Err(RenderError::InvalidInput(format!(
                "max_decals_per_cluster must be in 1..={MAX_DECALS_PER_CLUSTER}, got {}",
                self.max_decals_per_cluster
            )));
        }
        if self.max_active_decals == 0 || self.max_active_decals > MAX_ACTIVE_DECALS {
            return Err(RenderError::InvalidInput(format!(
                "max_active_decals must be in 1..={MAX_ACTIVE_DECALS}, got {}",
                self.max_active_decals
            )));
        }
        Ok(())
    }

    #[must_use]
    pub const fn total_clusters(&self) -> u32 {
        self.cluster_dim[0] * self.cluster_dim[1] * self.cluster_dim[2]
    }

    #[must_use]
    pub const fn total_index_capacity(&self) -> u32 {
        self.total_clusters() * self.max_decals_per_cluster
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecalClusterOutputs {
    pub pass_name: String,
    pub cull_pipeline: ShaderPipelineHandle,
    pub cluster_dim: [u32; 3],
    pub total_clusters: u32,
    pub dispatch_groups: [u32; 3],
}

#[must_use]
pub fn compute_decal_cluster_coord_cpu(
    uv: [f32; 2],
    linear_view_z: f32,
    near_plane: f32,
    far_plane: f32,
    cluster_dim: [u32; 3],
) -> [u32; 3] {
    let dim_x = cluster_dim[0].max(1);
    let dim_y = cluster_dim[1].max(1);
    let dim_z = cluster_dim[2].max(1);

    let safe_near = near_plane.max(1e-5);
    let safe_far = far_plane.max(safe_near + 1e-4);
    let clamped_z = linear_view_z.clamp(safe_near, safe_far);

    let u = uv[0].clamp(0.0, 1.0);
    let v = uv[1].clamp(0.0, 1.0);
    let cx = ((u * (dim_x as f32)).floor() as u32).min(dim_x - 1);
    let cy = ((v * (dim_y as f32)).floor() as u32).min(dim_y - 1);

    let log_ratio = (clamped_z / safe_near).ln() / (safe_far / safe_near).ln().max(1e-5);
    let cz = ((log_ratio.clamp(0.0, 1.0) * (dim_z as f32)).floor() as u32).min(dim_z - 1);

    [cx, cy, cz]
}

#[must_use]
pub const fn flatten_decal_cluster_coord_cpu(coord: [u32; 3], cluster_dim: [u32; 3]) -> u32 {
    coord[0] + coord[1] * cluster_dim[0] + coord[2] * (cluster_dim[0] * cluster_dim[1])
}

#[must_use]
pub fn compute_decal_cluster_index_cpu(
    uv: [f32; 2],
    linear_view_z: f32,
    near_plane: f32,
    far_plane: f32,
    cluster_dim: [u32; 3],
) -> u32 {
    let coord =
        compute_decal_cluster_coord_cpu(uv, linear_view_z, near_plane, far_plane, cluster_dim);
    flatten_decal_cluster_coord_cpu(coord, cluster_dim)
}

#[must_use]
pub const fn decal_stencil_write_state(receive_decals: bool) -> StencilState {
    let face = StencilFaceState {
        fail_op: StencilOp::Keep,
        pass_op: StencilOp::Replace,
        depth_fail_op: StencilOp::Keep,
        compare_op: CompareOp::Always,
        compare_mask: 0xFF,
        write_mask: STENCIL_RECEIVE_DECALS,
        reference: if receive_decals {
            STENCIL_RECEIVE_DECALS
        } else {
            0x00
        },
    };
    StencilState {
        enabled: true,
        front: face,
        back: face,
    }
}

#[derive(Debug, Clone)]
pub struct DecalClusterPart {
    config: DecalClusterConfig,
}

impl DecalClusterPart {
    pub fn new(config: DecalClusterConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &DecalClusterConfig {
        &self.config
    }

    #[must_use]
    pub const fn cull_shader_spirv() -> &'static [u32] {
        DECAL_CLUSTER_CULL_COMP_SPV
    }

    #[must_use]
    pub const fn stencil_receive_state() -> StencilState {
        decal_stencil_write_state(true)
    }

    #[must_use]
    pub const fn stencil_exclude_state() -> StencilState {
        decal_stencil_write_state(false)
    }

    #[must_use]
    pub const fn dispatch_groups(&self) -> [u32; 3] {
        [
            self.config.cluster_dim[0].div_ceil(DECAL_CULL_WORKGROUP_SIZE[0]),
            self.config.cluster_dim[1].div_ceil(DECAL_CULL_WORKGROUP_SIZE[1]),
            self.config.cluster_dim[2].div_ceil(DECAL_CULL_WORKGROUP_SIZE[2]),
        ]
    }

    #[must_use]
    pub const fn fragment_read_buffer_accesses(
        decal_buffer: BindlessBufferHandle,
        cluster_header_buffer: BindlessBufferHandle,
        cluster_index_buffer: BindlessBufferHandle,
    ) -> [PassBufferBinding; 3] {
        [
            PassBufferBinding::whole(decal_buffer, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(cluster_header_buffer, PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(cluster_index_buffer, PassBufferAccess::ShaderRead),
        ]
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        push_constants: DecalClusterCullPushConstants,
    ) -> RenderResult<Option<DecalClusterOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }

        let decal_buffer = BindlessBufferHandle::new(push_constants.decal_buffer_handle);
        let cluster_header_buffer =
            BindlessBufferHandle::new(push_constants.cluster_header_buffer_handle);
        let cluster_index_buffer =
            BindlessBufferHandle::new(push_constants.cluster_index_buffer_handle);
        if !decal_buffer.is_valid()
            || !cluster_header_buffer.is_valid()
            || !cluster_index_buffer.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "DecalClusterPart::attach requires valid bindless buffer handles for decal, cluster_header, and cluster_index SSBOs"
                    .to_owned(),
            ));
        }

        let push_size = size_of::<DecalClusterCullPushConstants>() as u32;
        let cull_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: DECAL_CLUSTER_CULL_COMP_SPV.to_vec(),
                source_label: "decal_cluster_cull.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: DECAL_CULL_WORKGROUP_SIZE,
                    bindings: vec![ShaderBindingDesc {
                        set: 0,
                        binding: 2,
                        kind: ShaderBindingKind::StorageBuffer,
                        count: 1024,
                        stage_mask: 0b100,
                    }],
                },
            },
            push_constant_size: push_size,
            workgroup_size: DECAL_CULL_WORKGROUP_SIZE,
        }));

        let dispatch_groups = self.dispatch_groups();
        plan.add_pass(PassDesc {
            name: self.config.pass_name.clone(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(decal_buffer, PassBufferAccess::ShaderRead),
                PassBufferBinding::whole(cluster_header_buffer, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(cluster_index_buffer, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: cull_pipeline,
                push_constants: bytemuck::bytes_of(&push_constants).to_vec(),
                group_count: dispatch_groups,
            })],
        });

        Ok(Some(DecalClusterOutputs {
            pass_name: self.config.pass_name.clone(),
            cull_pipeline,
            cluster_dim: self.config.cluster_dim,
            total_clusters: self.config.total_clusters(),
            dispatch_groups,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    };

    fn dummy_plan() -> StrategyFramePlan {
        StrategyFramePlan::new(CanvasDesc {
            name: "output".to_owned(),
            format: CanvasFormat::Rgba8Srgb,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        })
    }

    #[test]
    fn attach_declares_exact_buffer_accesses_and_rejects_invalid_handles() {
        let part = DecalClusterPart::new(DecalClusterConfig::standard()).expect("valid config");
        let mut plan = dummy_plan();
        let mut pc = DecalClusterCullPushConstants {
            inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            decal_buffer_handle: 10,
            cluster_header_buffer_handle: 11,
            cluster_index_buffer_handle: 12,
            decal_count: 4,
            near_plane: 0.1,
            far_plane: 100.0,
            cluster_dim_x: CLUSTER_DIM[0],
            cluster_dim_y: CLUSTER_DIM[1],
            cluster_dim_z: CLUSTER_DIM[2],
            max_decals_per_cluster: MAX_DECALS_PER_CLUSTER,
            _pad0: 0,
            _pad1: 0,
        };

        let out = part
            .attach(&mut plan, pc)
            .expect("attach succeeds")
            .expect("pass enabled");
        assert_eq!(out.pass_name, "decal_cluster_cull");
        assert_eq!(
            plan.passes[0].buffer_accesses,
            vec![
                PassBufferBinding::whole(
                    BindlessBufferHandle::new(10),
                    PassBufferAccess::ShaderRead,
                ),
                PassBufferBinding::whole(
                    BindlessBufferHandle::new(11),
                    PassBufferAccess::ShaderWrite,
                ),
                PassBufferBinding::whole(
                    BindlessBufferHandle::new(12),
                    PassBufferAccess::ShaderWrite,
                ),
            ]
        );

        let frag_reads = DecalClusterPart::fragment_read_buffer_accesses(
            BindlessBufferHandle::new(10),
            BindlessBufferHandle::new(11),
            BindlessBufferHandle::new(12),
        );
        assert_eq!(
            frag_reads,
            [
                PassBufferBinding::whole(
                    BindlessBufferHandle::new(10),
                    PassBufferAccess::ShaderRead,
                ),
                PassBufferBinding::whole(
                    BindlessBufferHandle::new(11),
                    PassBufferAccess::ShaderRead,
                ),
                PassBufferBinding::whole(
                    BindlessBufferHandle::new(12),
                    PassBufferAccess::ShaderRead,
                ),
            ]
        );

        pc.cluster_index_buffer_handle = BindlessBufferHandle::INVALID.raw();
        let err = part
            .attach(&mut plan, pc)
            .expect_err("invalid handle fails");
        assert!(matches!(err, RenderError::InvalidInput(_)));
    }
}
