use core::mem::{offset_of, size_of};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{CullMode, FrontFace, MeshletBuildOutput};
use unbound_3d_render::vk_helpers::{GpuImage, ImageDesc};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessStorageImage2dHandle, BindlessTextureHandle, CanvasDesc,
    CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, DeviceContext, LoadOp, PassDesc, PassKind,
    PassQueueHint, PassResourceAccess, PassResourceBinding, RenderError, RenderResult, StoreOp,
    StrategyFramePlan, VulkanBindlessPool,
};

use super::hiz_occlusion_cull::DrawIndexedIndirectCommand;
use super::visibility_buffer_spv::{
    CLUSTER_CULL_COMP_SPV, VISBUF_SHADE_COMP_SPV, VISBUF_WRITE_FRAG_SPV, VISBUF_WRITE_VERT_SPV,
};

pub const PASS_NAME_CLUSTER_CULL: &str = "cluster_cull";
pub const PASS_NAME_VISBUF_WRITE: &str = "visbuf_write";
pub const PASS_NAME_VISBUF_SHADE: &str = "visbuf_shade";
pub const CLUSTER_CULL_WORKGROUP_SIZE: u32 = 64;
pub const VISBUF_SHADE_WORKGROUP_SIZE: u32 = 8;
pub const INVALID_VISBUF_HANDLE: u32 = u32::MAX;
pub const CLUSTER_TASK_FLAG_DISABLE_BACKFACE_CULL: u32 = 1 << 0;
pub const VISBUF_VALID_BIT: u32 = 1;
pub const VISBUF_PRIMITIVE_ID_MASK: u32 = 0x7FF;
pub const VISBUF_CLUSTER_ID_MASK: u32 = 0xF_FFFF;
pub const VISBUF_INSTANCE_ID_MASK: u32 = 0xFFFF;
pub const VISBUF_MATERIAL_SLOT_MASK: u32 = 0xFFFF;
pub const VISBUF_INDEX_VERTEX_MASK: u32 = 0x01FF_FFFF;
pub const VISBUF_INDEX_TRI_SHIFT: u32 = 25;
pub const VISBUF_INDEX_TRI_MASK: u32 = 0x7F;
pub const VISBUF_MAX_TRIANGLES_PER_MESHLET: u32 = VISBUF_INDEX_TRI_MASK + 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedVisbufId {
    pub instance_id: u32,
    pub cluster_id: u32,
    pub primitive_id: u32,
    pub material_slot: u32,
}

#[must_use]
pub const fn pack_visbuf_id(
    instance_id: u32,
    cluster_id: u32,
    primitive_id: u32,
    material_slot: u32,
) -> [u32; 2] {
    let word0 = ((cluster_id & VISBUF_CLUSTER_ID_MASK) << 12)
        | ((primitive_id & VISBUF_PRIMITIVE_ID_MASK) << 1)
        | VISBUF_VALID_BIT;
    let word1 = ((material_slot & VISBUF_MATERIAL_SLOT_MASK) << 16)
        | (instance_id & VISBUF_INSTANCE_ID_MASK);
    [word0, word1]
}

#[must_use]
pub const fn unpack_visbuf_id(packed: [u32; 2]) -> Option<DecodedVisbufId> {
    if (packed[0] & VISBUF_VALID_BIT) == 0 {
        return None;
    }
    Some(DecodedVisbufId {
        instance_id: packed[1] & VISBUF_INSTANCE_ID_MASK,
        cluster_id: (packed[0] >> 12) & VISBUF_CLUSTER_ID_MASK,
        primitive_id: (packed[0] >> 1) & VISBUF_PRIMITIVE_ID_MASK,
        material_slot: (packed[1] >> 16) & VISBUF_MATERIAL_SLOT_MASK,
    })
}

pub fn pack_meshlet_draw_indices(output: &MeshletBuildOutput) -> RenderResult<Vec<u32>> {
    let mut flat = Vec::with_capacity(output.primitive_indices.len());
    for (meshlet_idx, desc) in output.meshlets.iter().enumerate() {
        if desc.triangle_count > VISBUF_MAX_TRIANGLES_PER_MESHLET {
            return Err(RenderError::InvalidInput(format!(
                "meshlet {meshlet_idx} triangle_count ({}) exceeds max supported ({VISBUF_MAX_TRIANGLES_PER_MESHLET})",
                desc.triangle_count
            )));
        }
        let v_start = desc.vertex_offset as usize;
        let v_end = v_start
            .checked_add(desc.vertex_count as usize)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "meshlet {meshlet_idx} vertex range overflows usize (offset={}, count={})",
                    desc.vertex_offset, desc.vertex_count
                ))
            })?;
        let meshlet_vertices = output.vertex_indices.get(v_start..v_end).ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "meshlet {meshlet_idx} vertex range {v_start}..{v_end} out of bounds for vertex_indices (len={})",
                output.vertex_indices.len()
            ))
        })?;

        let t_start = desc.triangle_offset as usize;
        let idx_count = (desc.triangle_count as usize)
            .checked_mul(3)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "meshlet {meshlet_idx} triangle index count overflows usize (triangle_count={})",
                    desc.triangle_count
                ))
            })?;
        let t_end = t_start.checked_add(idx_count).ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "meshlet {meshlet_idx} primitive index range overflows usize (offset={}, idx_count={idx_count})",
                desc.triangle_offset
            ))
        })?;
        let local_indices = output.primitive_indices.get(t_start..t_end).ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "meshlet {meshlet_idx} primitive index range {t_start}..{t_end} out of bounds for primitive_indices (len={})",
                output.primitive_indices.len()
            ))
        })?;

        for (corner_idx, &local_idx) in local_indices.iter().enumerate() {
            let local_slot = usize::from(local_idx);
            let &global_v = meshlet_vertices.get(local_slot).ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "meshlet {meshlet_idx} corner {corner_idx} local vertex index {local_idx} out of bounds for vertex_count ({})",
                    desc.vertex_count
                ))
            })?;
            if global_v > VISBUF_INDEX_VERTEX_MASK {
                return Err(RenderError::InvalidInput(format!(
                    "meshlet {meshlet_idx} corner {corner_idx} global vertex index {global_v} exceeds 25-bit mask ({VISBUF_INDEX_VERTEX_MASK:#x})"
                )));
            }
            let local_tri = (corner_idx / 3) as u32;
            let packed = (local_tri << VISBUF_INDEX_TRI_SHIFT) | global_v;
            flat.push(packed);
        }
    }
    Ok(flat)
}

#[must_use]
pub fn extract_frustum_planes_from_view_proj(view_proj: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let row = |r: usize| -> [f32; 4] {
        [
            view_proj[0][r],
            view_proj[1][r],
            view_proj[2][r],
            view_proj[3][r],
        ]
    };
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);

    let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
    let normalize = |p: [f32; 4]| -> [f32; 4] {
        let len_sq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            [0.0, 0.0, 0.0, 0.0]
        } else {
            let inv = len_sq.sqrt().recip();
            [p[0] * inv, p[1] * inv, p[2] * inv, p[3] * inv]
        }
    };

    [
        normalize(add(r3, r0)),
        normalize(sub(r3, r0)),
        normalize(add(r3, r1)),
        normalize(sub(r3, r1)),
        normalize(r2),
        normalize(sub(r3, r2)),
    ]
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct GpuClusterCullTask {
    pub instance_id: u32,
    pub cluster_id: u32,
    pub material_slot: u32,
    pub flags: u32,
}

const _: () = {
    assert!(size_of::<GpuClusterCullTask>() == 16);
    assert!(offset_of!(GpuClusterCullTask, instance_id) == 0);
    assert!(offset_of!(GpuClusterCullTask, cluster_id) == 4);
    assert!(offset_of!(GpuClusterCullTask, material_slot) == 8);
    assert!(offset_of!(GpuClusterCullTask, flags) == 12);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuClusterCullParams {
    pub frustum_planes: [[f32; 4]; 6],
    pub camera_position_and_pad: [f32; 4],
    pub task_count: u32,
    pub max_draw_commands: u32,
    pub enable_frustum_cull: u32,
    pub enable_backface_cull: u32,
    pub meshlet_vertex_offset: i32,
    pub meshlet_index_offset: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = {
    assert!(size_of::<GpuClusterCullParams>() == 144);
    assert!(size_of::<GpuClusterCullParams>().is_multiple_of(16));
    assert!(offset_of!(GpuClusterCullParams, frustum_planes) == 0);
    assert!(offset_of!(GpuClusterCullParams, camera_position_and_pad) == 96);
    assert!(offset_of!(GpuClusterCullParams, task_count) == 112);
    assert!(offset_of!(GpuClusterCullParams, max_draw_commands) == 116);
    assert!(offset_of!(GpuClusterCullParams, enable_frustum_cull) == 120);
    assert!(offset_of!(GpuClusterCullParams, enable_backface_cull) == 124);
    assert!(offset_of!(GpuClusterCullParams, meshlet_vertex_offset) == 128);
    assert!(offset_of!(GpuClusterCullParams, meshlet_index_offset) == 132);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct GpuClusterCullCounters {
    pub draw_count: u32,
    pub frustum_culled_count: u32,
    pub backface_culled_count: u32,
    pub overflow_count: u32,
}

const _: () = {
    assert!(size_of::<GpuClusterCullCounters>() == 16);
    assert!(offset_of!(GpuClusterCullCounters, draw_count) == 0);
    assert!(offset_of!(GpuClusterCullCounters, frustum_culled_count) == 4);
    assert!(offset_of!(GpuClusterCullCounters, backface_culled_count) == 8);
    assert!(offset_of!(GpuClusterCullCounters, overflow_count) == 12);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct GpuVisibleClusterMeta {
    pub instance_id: u32,
    pub cluster_id: u32,
    pub material_slot: u32,
    pub triangle_offset: u32,
}

const _: () = {
    assert!(size_of::<GpuVisibleClusterMeta>() == 16);
    assert!(offset_of!(GpuVisibleClusterMeta, instance_id) == 0);
    assert!(offset_of!(GpuVisibleClusterMeta, cluster_id) == 4);
    assert!(offset_of!(GpuVisibleClusterMeta, material_slot) == 8);
    assert!(offset_of!(GpuVisibleClusterMeta, triangle_offset) == 12);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct ClusterCullPushConstants {
    pub params_buf_handle: u32,
    pub meshlets_buf_handle: u32,
    pub bounds_buf_handle: u32,
    pub tasks_buf_handle: u32,
    pub instance_data_buf_handle: u32,
    pub indirect_cmds_buf_handle: u32,
    pub counters_buf_handle: u32,
    pub visible_clusters_buf_handle: u32,
}

const _: () = {
    assert!(size_of::<ClusterCullPushConstants>() == 32);
    assert!(size_of::<ClusterCullPushConstants>().is_multiple_of(16));
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VisbufWritePushConstants {
    pub frame_globals_buf_handle: u32,
    pub instance_data_buf_handle: u32,
    pub visible_clusters_buf_handle: u32,
    pub vertices_buf_handle: u32,
}

const _: () = {
    assert!(size_of::<VisbufWritePushConstants>() == 16);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VisbufShadePushConstants {
    pub visbuf_tex_handle: u32,
    pub hdr_out_storage_handle: u32,
    pub frame_globals_buf_handle: u32,
    pub material_buf_handle: u32,
    pub instance_data_buf_handle: u32,
    pub meshlets_buf_handle: u32,
    pub vertices_buf_handle: u32,
    pub cluster_indices_buf_handle: u32,
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub material_count: u32,
    pub default_material_slot: u32,
    pub clear_color: [f32; 4],
}

const _: () = {
    assert!(size_of::<VisbufShadePushConstants>() == 64);
    assert!(size_of::<VisbufShadePushConstants>().is_multiple_of(16));
};

#[derive(Debug, Clone, PartialEq)]
pub struct VisibilityBufferConfig {
    pub width: u32,
    pub height: u32,
    pub hdr_format: vk::Format,
    pub depth_format: vk::Format,
    pub reverse_z: bool,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub enable_frustum_cull: bool,
    pub enable_backface_cull: bool,
    pub clear_color: [f32; 4],
}

impl VisibilityBufferConfig {
    #[must_use]
    pub const fn standard(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            hdr_format: vk::Format::R16G16B16A16_SFLOAT,
            depth_format: vk::Format::D32_SFLOAT,
            reverse_z: true,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            enable_frustum_cull: true,
            enable_backface_cull: true,
            clear_color: [0.0, 0.0, 0.0, 1.0],
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.width == 0 || self.height == 0 {
            return Err(RenderError::InvalidInput(format!(
                "VisibilityBufferConfig dimensions must be non-zero, got {}x{}",
                self.width, self.height
            )));
        }
        if self.hdr_format == vk::Format::UNDEFINED {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferConfig.hdr_format must not be UNDEFINED".to_owned(),
            ));
        }
        if self.depth_format == vk::Format::UNDEFINED {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferConfig.depth_format must not be UNDEFINED".to_owned(),
            ));
        }
        if !self.clear_color.iter().all(|c| c.is_finite()) {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferConfig.clear_color components must be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibilityBufferBindings {
    pub meshlets_buf: BindlessBufferHandle,
    pub bounds_buf: BindlessBufferHandle,
    pub tasks_buf: BindlessBufferHandle,
    pub cull_params_buf: BindlessBufferHandle,
    pub indirect_cmds_buf: BindlessBufferHandle,
    pub counters_buf: BindlessBufferHandle,
    pub visible_clusters_buf: BindlessBufferHandle,
    pub vertices_buf: BindlessBufferHandle,
    pub cluster_indices_buf: BindlessBufferHandle,
    pub instance_data_buf: BindlessBufferHandle,
    pub frame_globals_buf: BindlessBufferHandle,
    pub material_buf: BindlessBufferHandle,
    pub task_count: u32,
    pub max_draw_commands: u32,
    pub material_count: u32,
    pub default_material_slot: u32,
}

impl VisibilityBufferBindings {
    pub fn validate(&self) -> RenderResult<()> {
        let required = [
            ("meshlets_buf", self.meshlets_buf),
            ("bounds_buf", self.bounds_buf),
            ("tasks_buf", self.tasks_buf),
            ("cull_params_buf", self.cull_params_buf),
            ("indirect_cmds_buf", self.indirect_cmds_buf),
            ("counters_buf", self.counters_buf),
            ("visible_clusters_buf", self.visible_clusters_buf),
            ("vertices_buf", self.vertices_buf),
            ("cluster_indices_buf", self.cluster_indices_buf),
            ("instance_data_buf", self.instance_data_buf),
            ("frame_globals_buf", self.frame_globals_buf),
            ("material_buf", self.material_buf),
        ];
        for (label, handle) in required {
            if !handle.is_valid() {
                return Err(RenderError::InvalidInput(format!(
                    "VisibilityBufferBindings.{label} must be a valid BindlessBufferHandle"
                )));
            }
        }
        if self.max_draw_commands == 0 {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferBindings.max_draw_commands must be greater than 0".to_owned(),
            ));
        }
        if self.material_count == 0 {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferBindings.material_count must be greater than 0".to_owned(),
            ));
        }
        if self.default_material_slot >= self.material_count {
            return Err(RenderError::InvalidInput(format!(
                "VisibilityBufferBindings.default_material_slot ({}) must be less than material_count ({})",
                self.default_material_slot, self.material_count
            )));
        }
        Ok(())
    }
}

pub struct VisibilityBufferOutputs {
    pub visbuf_image: GpuImage,
    pub visbuf_bindless_handle: BindlessTextureHandle,
    pub depth_image: GpuImage,
    pub hdr_image: GpuImage,
    pub hdr_bindless_handle: BindlessStorageImage2dHandle,
    pub width: u32,
    pub height: u32,
    destroyed: bool,
}

impl VisibilityBufferOutputs {
    fn create(
        ctx: &DeviceContext,
        pool: &mut VulkanBindlessPool,
        config: &VisibilityBufferConfig,
    ) -> RenderResult<Self> {
        let mut visbuf_image = GpuImage::new(
            ctx,
            ImageDesc {
                width: config.width,
                height: config.height,
                flags: vk::ImageCreateFlags::empty(),
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R32G32_UINT,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
            },
        )?;

        let mut depth_image = match GpuImage::new(
            ctx,
            ImageDesc {
                width: config.width,
                height: config.height,
                flags: vk::ImageCreateFlags::empty(),
                view_type: vk::ImageViewType::TYPE_2D,
                format: config.depth_format,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                aspect: vk::ImageAspectFlags::DEPTH,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
            },
        ) {
            Ok(img) => img,
            Err(err) => {
                visbuf_image.destroy(&ctx.device);
                return Err(err);
            }
        };

        let mut hdr_image = match GpuImage::new(
            ctx,
            ImageDesc {
                width: config.width,
                height: config.height,
                flags: vk::ImageCreateFlags::empty(),
                view_type: vk::ImageViewType::TYPE_2D,
                format: config.hdr_format,
                usage: vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
            },
        ) {
            Ok(img) => img,
            Err(err) => {
                depth_image.destroy(&ctx.device);
                visbuf_image.destroy(&ctx.device);
                return Err(err);
            }
        };

        let visbuf_bindless_handle = match pool.register_external_texture_2d(visbuf_image.view) {
            Ok(h) => h,
            Err(err) => {
                hdr_image.destroy(&ctx.device);
                depth_image.destroy(&ctx.device);
                visbuf_image.destroy(&ctx.device);
                return Err(err);
            }
        };

        let hdr_bindless_handle = match pool.register_external_storage_image_2d(hdr_image.view) {
            Ok(h) => h,
            Err(err) => {
                let _ = pool.unregister_texture_2d(visbuf_bindless_handle);
                hdr_image.destroy(&ctx.device);
                depth_image.destroy(&ctx.device);
                visbuf_image.destroy(&ctx.device);
                return Err(err);
            }
        };

        Ok(Self {
            visbuf_image,
            visbuf_bindless_handle,
            depth_image,
            hdr_image,
            hdr_bindless_handle,
            width: config.width,
            height: config.height,
            destroyed: false,
        })
    }

    pub fn destroy(&mut self, device: &ash::Device, pool: &mut VulkanBindlessPool) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        if self.hdr_bindless_handle.is_valid() {
            let _ = pool.unregister_storage_image_2d(self.hdr_bindless_handle);
            self.hdr_bindless_handle = BindlessStorageImage2dHandle::INVALID;
        }
        if self.visbuf_bindless_handle.is_valid() {
            let _ = pool.unregister_texture_2d(self.visbuf_bindless_handle);
            self.visbuf_bindless_handle = BindlessTextureHandle::INVALID;
        }
        self.hdr_image.destroy(device);
        self.depth_image.destroy(device);
        self.visbuf_image.destroy(device);
    }
}

pub struct ClusterCullPart {
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    destroyed: bool,
}

impl ClusterCullPart {
    pub fn create(
        ctx: &DeviceContext,
        bindless_set_layout: vk::DescriptorSetLayout,
    ) -> RenderResult<Self> {
        Self::with_pipeline_cache(ctx, bindless_set_layout, vk::PipelineCache::null())
    }

    pub fn with_pipeline_cache(
        ctx: &DeviceContext,
        bindless_set_layout: vk::DescriptorSetLayout,
        pipeline_cache: vk::PipelineCache,
    ) -> RenderResult<Self> {
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<ClusterCullPushConstants>() as u32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&bindless_set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_range));
        // SAFETY: Device and pipeline layout create info are valid.
        let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None)? };

        let shader_module = match create_shader_module(&ctx.device, CLUSTER_CULL_COMP_SPV) {
            Ok(module) => module,
            Err(err) => {
                // SAFETY: pipeline_layout was just created and is unused.
                unsafe { ctx.device.destroy_pipeline_layout(pipeline_layout, None) };
                return Err(err);
            }
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        // SAFETY: shader_module and pipeline_layout remain valid during pipeline creation.
        let pipeline_res = unsafe {
            ctx.device
                .create_compute_pipelines(pipeline_cache, &[pipe_info], None)
        };
        // SAFETY: shader_module is no longer needed after pipeline creation.
        unsafe { ctx.device.destroy_shader_module(shader_module, None) };

        let pipeline = match pipeline_res {
            Ok(pipes) => pipes[0],
            Err((_, err)) => {
                // SAFETY: pipeline_layout is unused after failed pipeline creation.
                unsafe { ctx.device.destroy_pipeline_layout(pipeline_layout, None) };
                return Err(err.into());
            }
        };

        Ok(Self {
            pipeline_layout,
            pipeline,
            destroyed: false,
        })
    }

    pub fn record_cull(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        pool: &VulkanBindlessPool,
        bindings: &VisibilityBufferBindings,
    ) -> RenderResult<()> {
        if self.destroyed {
            return Err(RenderError::InvalidInput(
                "ClusterCullPart has already been destroyed".to_owned(),
            ));
        }
        bindings.validate()?;

        let indirect_vk = pool
            .storage_buffer_vk(bindings.indirect_cmds_buf)
            .ok_or_else(|| {
                RenderError::InvalidInput(
                    "indirect_cmds_buf not found in VulkanBindlessPool".to_owned(),
                )
            })?;
        let counters_vk = pool
            .storage_buffer_vk(bindings.counters_buf)
            .ok_or_else(|| {
                RenderError::InvalidInput("counters_buf not found in VulkanBindlessPool".to_owned())
            })?;
        let visible_vk = pool
            .storage_buffer_vk(bindings.visible_clusters_buf)
            .ok_or_else(|| {
                RenderError::InvalidInput(
                    "visible_clusters_buf not found in VulkanBindlessPool".to_owned(),
                )
            })?;

        let push = ClusterCullPushConstants {
            params_buf_handle: bindings.cull_params_buf.raw(),
            meshlets_buf_handle: bindings.meshlets_buf.raw(),
            bounds_buf_handle: bindings.bounds_buf.raw(),
            tasks_buf_handle: bindings.tasks_buf.raw(),
            instance_data_buf_handle: bindings.instance_data_buf.raw(),
            indirect_cmds_buf_handle: bindings.indirect_cmds_buf.raw(),
            counters_buf_handle: bindings.counters_buf.raw(),
            visible_clusters_buf_handle: bindings.visible_clusters_buf.raw(),
        };
        let group_x = bindings.task_count.div_ceil(CLUSTER_CULL_WORKGROUP_SIZE);
        let bindless_set = pool.descriptor_set();

        if group_x > 0 {
            // SAFETY: Valid command buffer, compute pipeline, bindless set, and push constants.
            unsafe {
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipeline_layout,
                    0,
                    std::slice::from_ref(&bindless_set),
                    &[],
                );
                device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&push),
                );
                device.cmd_dispatch(cmd, group_x, 1, 1);
            }
        }

        let barriers = [
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .buffer(indirect_vk)
                .offset(0)
                .size(vk::WHOLE_SIZE),
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::DRAW_INDIRECT | vk::PipelineStageFlags2::TRANSFER,
                )
                .dst_access_mask(
                    vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::TRANSFER_READ,
                )
                .buffer(counters_vk)
                .offset(0)
                .size(vk::WHOLE_SIZE),
            vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)
                .buffer(visible_vk)
                .offset(0)
                .size(vk::WHOLE_SIZE),
        ];
        let dep = vk::DependencyInfo::default().buffer_memory_barriers(&barriers);
        // SAFETY: Synchronizing cluster cull compute writes before indirect graphics draw.
        unsafe { device.cmd_pipeline_barrier2(cmd, &dep) };

        Ok(())
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        // SAFETY: Caller ensures GPU work referencing this pipeline has completed.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
        }
        self.pipeline = vk::Pipeline::null();
        self.pipeline_layout = vk::PipelineLayout::null();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibilityBufferPlanIds {
    pub visbuf_canvas: CanvasId,
    pub cluster_cull_pass: usize,
    pub visbuf_write_pass: usize,
    pub visbuf_shade_pass: usize,
}

pub struct VisibilityBufferPart {
    config: VisibilityBufferConfig,
    cull_part: ClusterCullPart,
    visbuf_write_layout: vk::PipelineLayout,
    visbuf_write_pipeline: vk::Pipeline,
    visbuf_shade_layout: vk::PipelineLayout,
    visbuf_shade_pipeline: vk::Pipeline,
    outputs: VisibilityBufferOutputs,
    destroyed: bool,
}

impl VisibilityBufferPart {
    pub fn attach_to_plan(
        plan: &mut StrategyFramePlan,
        hdr_color_id: CanvasId,
        hdr_depth_id: CanvasId,
        shadow_canvases: &[CanvasId],
        config: &VisibilityBufferConfig,
    ) -> RenderResult<VisibilityBufferPlanIds> {
        config.validate()?;
        let visbuf_canvas = plan.add_canvas(CanvasDesc {
            name: "visbuf_id".to_owned(),
            format: CanvasFormat::Rg32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::STORAGE,
        });

        let cluster_cull_pass = plan.passes.len();
        plan.add_pass(PassDesc {
            name: PASS_NAME_CLUSTER_CULL.to_owned(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });
        plan.set_pass_queue_hint(PASS_NAME_CLUSTER_CULL, PassQueueHint::AsyncCompute);

        let visbuf_write_pass = plan.passes.len();
        plan.add_pass(PassDesc {
            name: PASS_NAME_VISBUF_WRITE.to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: visbuf_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: hdr_depth_id,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: visbuf_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: hdr_depth_id,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let mut shade_accesses = vec![
            PassResourceBinding {
                canvas: visbuf_canvas,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: hdr_depth_id,
                access: PassResourceAccess::SampledRead,
            },
        ];
        for &shadow_id in shadow_canvases {
            shade_accesses.push(PassResourceBinding {
                canvas: shadow_id,
                access: PassResourceAccess::SampledRead,
            });
        }
        shade_accesses.push(PassResourceBinding {
            canvas: hdr_color_id,
            access: PassResourceAccess::StorageWrite,
        });

        let visbuf_shade_pass = plan.passes.len();
        plan.add_pass(PassDesc {
            name: PASS_NAME_VISBUF_SHADE.to_owned(),
            kind: PassKind::Compute,
            accesses: shade_accesses,
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        Ok(VisibilityBufferPlanIds {
            visbuf_canvas,
            cluster_cull_pass,
            visbuf_write_pass,
            visbuf_shade_pass,
        })
    }

    pub fn create(
        ctx: &DeviceContext,
        pool: &mut VulkanBindlessPool,
        config: VisibilityBufferConfig,
    ) -> RenderResult<Self> {
        Self::with_pipeline_cache(ctx, pool, config, vk::PipelineCache::null())
    }

    pub fn with_pipeline_cache(
        ctx: &DeviceContext,
        pool: &mut VulkanBindlessPool,
        config: VisibilityBufferConfig,
        pipeline_cache: vk::PipelineCache,
    ) -> RenderResult<Self> {
        config.validate()?;
        let bindless_set_layout = pool.descriptor_set_layout();

        let mut cull_part =
            ClusterCullPart::with_pipeline_cache(ctx, bindless_set_layout, pipeline_cache)?;
        let (visbuf_write_layout, visbuf_write_pipeline) =
            match create_visbuf_write_pipeline(ctx, bindless_set_layout, &config, pipeline_cache) {
                Ok(pair) => pair,
                Err(err) => {
                    cull_part.destroy(&ctx.device);
                    return Err(err);
                }
            };

        let (visbuf_shade_layout, visbuf_shade_pipeline) =
            match create_visbuf_shade_pipeline(ctx, bindless_set_layout, pipeline_cache) {
                Ok(pair) => pair,
                Err(err) => {
                    // SAFETY: Newly created graphics pipeline and layout are unused.
                    unsafe {
                        ctx.device.destroy_pipeline(visbuf_write_pipeline, None);
                        ctx.device
                            .destroy_pipeline_layout(visbuf_write_layout, None);
                    }
                    cull_part.destroy(&ctx.device);
                    return Err(err);
                }
            };

        let outputs = match VisibilityBufferOutputs::create(ctx, pool, &config) {
            Ok(out) => out,
            Err(err) => {
                // SAFETY: Newly created pipelines and layouts are unused.
                unsafe {
                    ctx.device.destroy_pipeline(visbuf_shade_pipeline, None);
                    ctx.device
                        .destroy_pipeline_layout(visbuf_shade_layout, None);
                    ctx.device.destroy_pipeline(visbuf_write_pipeline, None);
                    ctx.device
                        .destroy_pipeline_layout(visbuf_write_layout, None);
                }
                cull_part.destroy(&ctx.device);
                return Err(err);
            }
        };

        Ok(Self {
            config,
            cull_part,
            visbuf_write_layout,
            visbuf_write_pipeline,
            visbuf_shade_layout,
            visbuf_shade_pipeline,
            outputs,
            destroyed: false,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &VisibilityBufferConfig {
        &self.config
    }

    #[must_use]
    pub const fn outputs(&self) -> &VisibilityBufferOutputs {
        &self.outputs
    }

    #[must_use]
    pub const fn cull_part(&self) -> &ClusterCullPart {
        &self.cull_part
    }

    pub fn record_cluster_cull(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        pool: &VulkanBindlessPool,
        bindings: &VisibilityBufferBindings,
    ) -> RenderResult<()> {
        if self.destroyed {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferPart has already been destroyed".to_owned(),
            ));
        }
        self.cull_part.record_cull(device, cmd, pool, bindings)
    }

    pub fn record_visbuf_write(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        pool: &VulkanBindlessPool,
        bindings: &VisibilityBufferBindings,
        index_buffer: vk::Buffer,
    ) -> RenderResult<()> {
        if self.destroyed {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferPart has already been destroyed".to_owned(),
            ));
        }
        bindings.validate()?;
        if index_buffer == vk::Buffer::null() {
            return Err(RenderError::InvalidInput(
                "record_visbuf_write requires non-null index_buffer".to_owned(),
            ));
        }

        let indirect_vk = pool
            .storage_buffer_vk(bindings.indirect_cmds_buf)
            .ok_or_else(|| {
                RenderError::InvalidInput(
                    "indirect_cmds_buf not found in VulkanBindlessPool".to_owned(),
                )
            })?;
        let counters_vk = pool
            .storage_buffer_vk(bindings.counters_buf)
            .ok_or_else(|| {
                RenderError::InvalidInput("counters_buf not found in VulkanBindlessPool".to_owned())
            })?;

        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let depth_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };

        let pre_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(self.outputs.visbuf_image.image)
                .subresource_range(color_range),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(self.outputs.depth_image.image)
                .subresource_range(depth_range),
        ];
        let pre_dep = vk::DependencyInfo::default().image_memory_barriers(&pre_barriers);
        // SAFETY: Transitioning visbuf R32G32_UINT and depth attachments before dynamic rendering.
        unsafe { device.cmd_pipeline_barrier2(cmd, &pre_dep) };

        let color_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.outputs.visbuf_image.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue { uint32: [0; 4] },
            });
        let clear_depth = if self.config.reverse_z { 0.0 } else { 1.0 };
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.outputs.depth_image.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: clear_depth,
                    stencil: 0,
                },
            });

        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: self.config.width,
                height: self.config.height,
            },
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_attachment))
            .depth_attachment(&depth_attachment);

        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.config.width as f32,
            height: self.config.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let push = VisbufWritePushConstants {
            frame_globals_buf_handle: bindings.frame_globals_buf.raw(),
            instance_data_buf_handle: bindings.instance_data_buf.raw(),
            visible_clusters_buf_handle: bindings.visible_clusters_buf.raw(),
            vertices_buf_handle: bindings.vertices_buf.raw(),
        };
        let bindless_set = pool.descriptor_set();
        let stride = size_of::<DrawIndexedIndirectCommand>() as u32;

        // SAFETY: Valid dynamic rendering targets, pipeline, buffers, and indirect count draw.
        unsafe {
            device.cmd_begin_rendering(cmd, &rendering_info);
            device.cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            device.cmd_set_scissor(cmd, 0, std::slice::from_ref(&render_area));
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.visbuf_write_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.visbuf_write_layout,
                0,
                std::slice::from_ref(&bindless_set),
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.visbuf_write_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_bind_index_buffer(cmd, index_buffer, 0, vk::IndexType::UINT32);
            device.cmd_draw_indexed_indirect_count(
                cmd,
                indirect_vk,
                0,
                counters_vk,
                0,
                bindings.max_draw_commands,
                stride,
            );
            device.cmd_end_rendering(cmd);
        }

        let post_barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
            )
            .dst_access_mask(
                vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::TRANSFER_READ,
            )
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(self.outputs.visbuf_image.image)
            .subresource_range(color_range);
        let post_dep = vk::DependencyInfo::default()
            .image_memory_barriers(std::slice::from_ref(&post_barrier));
        // SAFETY: Transitioning visbuf R32G32_UINT to SHADER_READ_ONLY_OPTIMAL for compute shade.
        unsafe { device.cmd_pipeline_barrier2(cmd, &post_dep) };

        Ok(())
    }

    pub fn record_visbuf_shade(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        pool: &VulkanBindlessPool,
        bindings: &VisibilityBufferBindings,
    ) -> RenderResult<()> {
        if self.destroyed {
            return Err(RenderError::InvalidInput(
                "VisibilityBufferPart has already been destroyed".to_owned(),
            ));
        }
        bindings.validate()?;

        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_general = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(self.outputs.hdr_image.image)
            .subresource_range(color_range);
        let pre_dep =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_general));
        // SAFETY: Transitioning HDR storage target to GENERAL before visbuf_shade compute write.
        unsafe { device.cmd_pipeline_barrier2(cmd, &pre_dep) };

        let push = VisbufShadePushConstants {
            visbuf_tex_handle: self.outputs.visbuf_bindless_handle.raw(),
            hdr_out_storage_handle: self.outputs.hdr_bindless_handle.raw(),
            frame_globals_buf_handle: bindings.frame_globals_buf.raw(),
            material_buf_handle: bindings.material_buf.raw(),
            instance_data_buf_handle: bindings.instance_data_buf.raw(),
            meshlets_buf_handle: bindings.meshlets_buf.raw(),
            vertices_buf_handle: bindings.vertices_buf.raw(),
            cluster_indices_buf_handle: bindings.cluster_indices_buf.raw(),
            viewport_width: self.config.width,
            viewport_height: self.config.height,
            material_count: bindings.material_count,
            default_material_slot: bindings.default_material_slot,
            clear_color: self.config.clear_color,
        };
        let groups_x = self.config.width.div_ceil(VISBUF_SHADE_WORKGROUP_SIZE);
        let groups_y = self.config.height.div_ceil(VISBUF_SHADE_WORKGROUP_SIZE);
        let bindless_set = pool.descriptor_set();

        // SAFETY: Dispatching visbuf_shade compute pass with valid Set-0 bindless resources.
        unsafe {
            device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.visbuf_shade_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.visbuf_shade_layout,
                0,
                std::slice::from_ref(&bindless_set),
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.visbuf_shade_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&push),
            );
            device.cmd_dispatch(cmd, groups_x, groups_y, 1);
        }

        let to_read = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(
                vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
            )
            .dst_access_mask(
                vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::TRANSFER_READ,
            )
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(self.outputs.hdr_image.image)
            .subresource_range(color_range);
        let post_dep =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_read));
        // SAFETY: Synchronizing HDR compute storage writes for downstream sampling or readback.
        unsafe { device.cmd_pipeline_barrier2(cmd, &post_dep) };

        Ok(())
    }

    pub fn record_full_pipeline(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        pool: &VulkanBindlessPool,
        bindings: &VisibilityBufferBindings,
        index_buffer: vk::Buffer,
    ) -> RenderResult<()> {
        self.record_cluster_cull(device, cmd, pool, bindings)?;
        self.record_visbuf_write(device, cmd, pool, bindings, index_buffer)?;
        self.record_visbuf_shade(device, cmd, pool, bindings)?;
        Ok(())
    }

    pub fn destroy(&mut self, device: &ash::Device, pool: &mut VulkanBindlessPool) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        self.outputs.destroy(device, pool);
        // SAFETY: Caller ensures GPU work referencing these pipelines has completed.
        unsafe {
            device.destroy_pipeline(self.visbuf_shade_pipeline, None);
            device.destroy_pipeline_layout(self.visbuf_shade_layout, None);
            device.destroy_pipeline(self.visbuf_write_pipeline, None);
            device.destroy_pipeline_layout(self.visbuf_write_layout, None);
        }
        self.visbuf_shade_pipeline = vk::Pipeline::null();
        self.visbuf_shade_layout = vk::PipelineLayout::null();
        self.visbuf_write_pipeline = vk::Pipeline::null();
        self.visbuf_write_layout = vk::PipelineLayout::null();
        self.cull_part.destroy(device);
    }
}

fn create_shader_module(device: &ash::Device, words: &[u32]) -> RenderResult<vk::ShaderModule> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: words contains validated SPIR-V u32 code.
    let module = unsafe { device.create_shader_module(&info, None)? };
    Ok(module)
}

const fn cull_mode_to_vk(mode: CullMode) -> vk::CullModeFlags {
    match mode {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

const fn front_face_to_vk(face: FrontFace) -> vk::FrontFace {
    match face {
        FrontFace::CounterClockwise => vk::FrontFace::COUNTER_CLOCKWISE,
        FrontFace::Clockwise => vk::FrontFace::CLOCKWISE,
    }
}

fn create_visbuf_write_pipeline(
    ctx: &DeviceContext,
    bindless_set_layout: vk::DescriptorSetLayout,
    config: &VisibilityBufferConfig,
    pipeline_cache: vk::PipelineCache,
) -> RenderResult<(vk::PipelineLayout, vk::Pipeline)> {
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(size_of::<VisbufWritePushConstants>() as u32);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_range));
    // SAFETY: Device and graphics pipeline layout create info are valid.
    let layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None)? };

    let vert_mod = match create_shader_module(&ctx.device, VISBUF_WRITE_VERT_SPV) {
        Ok(m) => m,
        Err(err) => {
            // SAFETY: layout is unused.
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            return Err(err);
        }
    };
    let frag_mod = match create_shader_module(&ctx.device, VISBUF_WRITE_FRAG_SPV) {
        Ok(m) => m,
        Err(err) => {
            // SAFETY: vert_mod and layout are unused.
            unsafe {
                ctx.device.destroy_shader_module(vert_mod, None);
                ctx.device.destroy_pipeline_layout(layout, None);
            }
            return Err(err);
        }
    };

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(c"main"),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(cull_mode_to_vk(config.cull_mode))
        .front_face(front_face_to_vk(config.front_face))
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_compare = if config.reverse_z {
        vk::CompareOp::GREATER_OR_EQUAL
    } else {
        vk::CompareOp::LESS_OR_EQUAL
    };
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(depth_compare);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(vk::ColorComponentFlags::R | vk::ColorComponentFlags::G);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [vk::Format::R32G32_UINT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(config.depth_format);

    let pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    // SAFETY: All shader modules and pipeline create info structs remain valid for the call.
    let pipe_res = unsafe {
        ctx.device
            .create_graphics_pipelines(pipeline_cache, &[pipe_info], None)
    };
    // SAFETY: Shader modules are no longer required after graphics pipeline creation.
    unsafe {
        ctx.device.destroy_shader_module(frag_mod, None);
        ctx.device.destroy_shader_module(vert_mod, None);
    }

    let pipeline = match pipe_res {
        Ok(pipes) => pipes[0],
        Err((_, err)) => {
            // SAFETY: layout is unused after failed pipeline creation.
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            return Err(err.into());
        }
    };

    Ok((layout, pipeline))
}

fn create_visbuf_shade_pipeline(
    ctx: &DeviceContext,
    bindless_set_layout: vk::DescriptorSetLayout,
    pipeline_cache: vk::PipelineCache,
) -> RenderResult<(vk::PipelineLayout, vk::Pipeline)> {
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(size_of::<VisbufShadePushConstants>() as u32);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_range));
    // SAFETY: Device and compute pipeline layout create info are valid.
    let layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None)? };

    let shader_module = match create_shader_module(&ctx.device, VISBUF_SHADE_COMP_SPV) {
        Ok(m) => m,
        Err(err) => {
            // SAFETY: layout is unused.
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            return Err(err);
        }
    };

    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(c"main");
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: shader_module and layout remain valid during compute pipeline creation.
    let pipe_res = unsafe {
        ctx.device
            .create_compute_pipelines(pipeline_cache, &[pipe_info], None)
    };
    // SAFETY: shader_module is no longer needed after pipeline creation.
    unsafe { ctx.device.destroy_shader_module(shader_module, None) };

    let pipeline = match pipe_res {
        Ok(pipes) => pipes[0],
        Err((_, err)) => {
            // SAFETY: layout is unused after failed pipeline creation.
            unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
            return Err(err.into());
        }
    };

    Ok((layout, pipeline))
}

#[must_use]
pub fn cluster_cull_comp_spv() -> &'static [u32] {
    CLUSTER_CULL_COMP_SPV
}

#[must_use]
pub fn visbuf_write_vert_spv() -> &'static [u32] {
    VISBUF_WRITE_VERT_SPV
}

#[must_use]
pub fn visbuf_write_frag_spv() -> &'static [u32] {
    VISBUF_WRITE_FRAG_SPV
}

#[must_use]
pub fn visbuf_shade_comp_spv() -> &'static [u32] {
    VISBUF_SHADE_COMP_SPV
}

#[cfg(test)]
mod tests {
    use super::{
        ClusterCullPushConstants, DecodedVisbufId, GpuClusterCullCounters, GpuClusterCullParams,
        GpuClusterCullTask, GpuVisibleClusterMeta, VISBUF_INDEX_TRI_MASK, VISBUF_INDEX_TRI_SHIFT,
        VISBUF_INDEX_VERTEX_MASK, VISBUF_MAX_TRIANGLES_PER_MESHLET, VisbufShadePushConstants,
        VisbufWritePushConstants, VisibilityBufferBindings, VisibilityBufferConfig,
        cluster_cull_comp_spv, pack_meshlet_draw_indices, pack_visbuf_id, unpack_visbuf_id,
        visbuf_shade_comp_spv, visbuf_write_frag_spv, visbuf_write_vert_spv,
    };
    use unbound_3d_core::{GpuMeshletBounds, GpuMeshletDesc, MeshletBuildOutput};
    use unbound_3d_render::{BindlessBufferHandle, RenderError};

    #[test]
    fn pod_sizes_and_spv_magic_valid() {
        assert_eq!(core::mem::size_of::<GpuClusterCullTask>(), 16);
        assert_eq!(core::mem::size_of::<GpuClusterCullParams>(), 144);
        assert_eq!(core::mem::size_of::<GpuClusterCullCounters>(), 16);
        assert_eq!(core::mem::size_of::<GpuVisibleClusterMeta>(), 16);
        assert_eq!(core::mem::size_of::<ClusterCullPushConstants>(), 32);
        assert_eq!(core::mem::size_of::<VisbufWritePushConstants>(), 16);
        assert_eq!(core::mem::size_of::<VisbufShadePushConstants>(), 64);

        assert_eq!(cluster_cull_comp_spv()[0], 0x0723_0203);
        assert_eq!(visbuf_write_vert_spv()[0], 0x0723_0203);
        assert_eq!(visbuf_write_frag_spv()[0], 0x0723_0203);
        assert_eq!(visbuf_shade_comp_spv()[0], 0x0723_0203);
    }

    #[test]
    fn visbuf_id_pack_unpack_roundtrip() {
        assert_eq!(unpack_visbuf_id([0, 0]), None);
        let packed = pack_visbuf_id(17, 42_000, 123, 5);
        assert_ne!(packed[0], 0);
        assert_eq!(
            unpack_visbuf_id(packed),
            Some(DecodedVisbufId {
                instance_id: 17,
                cluster_id: 42_000,
                primitive_id: 123,
                material_slot: 5,
            })
        );
    }

    #[test]
    fn config_and_bindings_validation_rejects_invalid_inputs() {
        assert!(VisibilityBufferConfig::standard(0, 64).validate().is_err());
        assert!(VisibilityBufferConfig::standard(64, 0).validate().is_err());
        assert!(VisibilityBufferConfig::standard(64, 64).validate().is_ok());

        let valid = VisibilityBufferBindings {
            meshlets_buf: BindlessBufferHandle::new(1),
            bounds_buf: BindlessBufferHandle::new(2),
            tasks_buf: BindlessBufferHandle::new(3),
            cull_params_buf: BindlessBufferHandle::new(4),
            indirect_cmds_buf: BindlessBufferHandle::new(5),
            counters_buf: BindlessBufferHandle::new(6),
            visible_clusters_buf: BindlessBufferHandle::new(7),
            vertices_buf: BindlessBufferHandle::new(8),
            cluster_indices_buf: BindlessBufferHandle::new(9),
            instance_data_buf: BindlessBufferHandle::new(10),
            frame_globals_buf: BindlessBufferHandle::new(11),
            material_buf: BindlessBufferHandle::new(12),
            task_count: 8,
            max_draw_commands: 8,
            material_count: 2,
            default_material_slot: 0,
        };
        assert!(valid.validate().is_ok());

        let mut bad_handle = valid;
        bad_handle.meshlets_buf = BindlessBufferHandle::INVALID;
        assert!(bad_handle.validate().is_err());

        let mut bad_mat = valid;
        bad_mat.default_material_slot = 2;
        assert!(bad_mat.validate().is_err());
    }

    #[test]
    fn pack_meshlet_draw_indices_accepts_exact_128_triangle_boundary() {
        let tri_count = VISBUF_MAX_TRIANGLES_PER_MESHLET;
        assert_eq!(tri_count, 128);
        let mut primitive_indices = Vec::with_capacity((tri_count as usize) * 3);
        for _ in 0..tri_count {
            primitive_indices.extend_from_slice(&[0_u8, 1_u8, 2_u8]);
        }
        let output = MeshletBuildOutput {
            meshlets: vec![GpuMeshletDesc {
                vertex_offset: 0,
                triangle_offset: 0,
                vertex_count: 3,
                triangle_count: tri_count,
            }],
            bounds: vec![GpuMeshletBounds::degenerate([0.0, 0.0, 0.0], 1.0)],
            vertex_indices: vec![10, 20, VISBUF_INDEX_VERTEX_MASK],
            primitive_indices,
            deterministic_hash: 0,
        };

        let packed = pack_meshlet_draw_indices(&output)
            .expect("exact 128-triangle meshlet must pack without error");
        assert_eq!(packed.len(), (tri_count as usize) * 3);
        assert_eq!(packed[0] >> VISBUF_INDEX_TRI_SHIFT, 0);
        assert_eq!(packed[0] & VISBUF_INDEX_VERTEX_MASK, 10);
        let last_base = ((tri_count - 1) as usize) * 3;
        assert_eq!(
            (packed[last_base] >> VISBUF_INDEX_TRI_SHIFT) & VISBUF_INDEX_TRI_MASK,
            127
        );
        assert_eq!(packed[last_base] & VISBUF_INDEX_VERTEX_MASK, 10);
        assert_eq!(packed[last_base + 1] >> VISBUF_INDEX_TRI_SHIFT, 127);
        assert_eq!(packed[last_base + 1] & VISBUF_INDEX_VERTEX_MASK, 20);
        assert_eq!(packed[last_base + 2] >> VISBUF_INDEX_TRI_SHIFT, 127);
        assert_eq!(
            packed[last_base + 2] & VISBUF_INDEX_VERTEX_MASK,
            VISBUF_INDEX_VERTEX_MASK
        );
    }

    #[test]
    fn pack_meshlet_draw_indices_rejects_triangle_count_over_128() {
        let tri_count = VISBUF_MAX_TRIANGLES_PER_MESHLET + 1;
        let output = MeshletBuildOutput {
            meshlets: vec![GpuMeshletDesc {
                vertex_offset: 0,
                triangle_offset: 0,
                vertex_count: 3,
                triangle_count: tri_count,
            }],
            bounds: vec![GpuMeshletBounds::degenerate([0.0, 0.0, 0.0], 1.0)],
            vertex_indices: vec![0, 1, 2],
            primitive_indices: vec![0_u8; (tri_count as usize) * 3],
            deterministic_hash: 0,
        };

        let err = pack_meshlet_draw_indices(&output)
            .expect_err("triangle_count > 128 must fail fast");
        assert!(matches!(err, RenderError::InvalidInput(_)));
    }

    #[test]
    fn pack_meshlet_draw_indices_rejects_out_of_bounds_and_invalid_indices() {
        let truncated_primitives = MeshletBuildOutput {
            meshlets: vec![GpuMeshletDesc {
                vertex_offset: 0,
                triangle_offset: 0,
                vertex_count: 3,
                triangle_count: 2,
            }],
            bounds: vec![GpuMeshletBounds::degenerate([0.0, 0.0, 0.0], 1.0)],
            vertex_indices: vec![0, 1, 2],
            primitive_indices: vec![0, 1, 2],
            deterministic_hash: 0,
        };
        assert!(matches!(
            pack_meshlet_draw_indices(&truncated_primitives),
            Err(RenderError::InvalidInput(_))
        ));

        let oob_vertex_range = MeshletBuildOutput {
            meshlets: vec![GpuMeshletDesc {
                vertex_offset: 2,
                triangle_offset: 0,
                vertex_count: 3,
                triangle_count: 1,
            }],
            bounds: vec![GpuMeshletBounds::degenerate([0.0, 0.0, 0.0], 1.0)],
            vertex_indices: vec![0, 1, 2],
            primitive_indices: vec![0, 1, 2],
            deterministic_hash: 0,
        };
        assert!(matches!(
            pack_meshlet_draw_indices(&oob_vertex_range),
            Err(RenderError::InvalidInput(_))
        ));

        let oob_local_vertex = MeshletBuildOutput {
            meshlets: vec![GpuMeshletDesc {
                vertex_offset: 0,
                triangle_offset: 0,
                vertex_count: 3,
                triangle_count: 1,
            }],
            bounds: vec![GpuMeshletBounds::degenerate([0.0, 0.0, 0.0], 1.0)],
            vertex_indices: vec![0, 1, 2, 3],
            primitive_indices: vec![0, 1, 3],
            deterministic_hash: 0,
        };
        assert!(matches!(
            pack_meshlet_draw_indices(&oob_local_vertex),
            Err(RenderError::InvalidInput(_))
        ));

        let vertex_bit_overflow = MeshletBuildOutput {
            meshlets: vec![GpuMeshletDesc {
                vertex_offset: 0,
                triangle_offset: 0,
                vertex_count: 3,
                triangle_count: 1,
            }],
            bounds: vec![GpuMeshletBounds::degenerate([0.0, 0.0, 0.0], 1.0)],
            vertex_indices: vec![0, 1, VISBUF_INDEX_VERTEX_MASK + 1],
            primitive_indices: vec![0, 1, 2],
            deterministic_hash: 0,
        };
        assert!(matches!(
            pack_meshlet_draw_indices(&vertex_bit_overflow),
            Err(RenderError::InvalidInput(_))
        ));
    }
}
