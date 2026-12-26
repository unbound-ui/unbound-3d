use core::mem::size_of;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_render::vk_helpers::{GpuBuffer, create_shader_module};
use unbound_3d_render::{
    DdgiBackendDiagnostics, DdgiTraceBackend, DeviceContext, RenderError, RenderResult,
};

use crate::passes::ddgi_ray_query_spv::DDGI_TRACE_RAY_QUERY_COMP_SPV;

pub const DDGI_RAY_QUERY_WORKGROUP_SIZE: [u32; 3] = [32, 1, 1];

pub const DDGI_RAY_QUERY_INVALID_HANDLE: u32 = u32::MAX;

#[must_use]
pub const fn ddgi_trace_ray_query_comp_spv() -> &'static [u8] {
    DDGI_TRACE_RAY_QUERY_COMP_SPV
}

#[must_use]
pub const fn align_as_scratch_offset(size: vk::DeviceSize, alignment: u32) -> vk::DeviceSize {
    let align = if alignment == 0 {
        1_u64
    } else {
        alignment as u64
    };
    let rem = size % align;
    if rem == 0 { size } else { size + (align - rem) }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct DdgiRayQueryPushConstants {
    pub volume_params_buf_handle: u32,
    pub shade_params_buf_handle: u32,
    pub probe_meta_buf_handle: u32,
    pub active_list_buf_handle: u32,
    pub ray_payload_buf_handle: u32,
    pub instance_meta_buf_handle: u32,
    pub tri_normals_buf_handle: u32,
    pub irr_prev_tex_handle: u32,
    pub vis_prev_tex_handle: u32,
    pub linear_sampler_handle: u32,
    pub sky_cube_tex_handle: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub _pad2: u32,
    pub _pad3: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct GpuRayQueryInstanceMeta {
    pub material_id: u32,
    pub tri_offset: u32,
    pub flags: u32,
    pub _pad0: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DdgiRayQueryConfig {
    pub requested_backend: DdgiTraceBackend,
    pub enable_as_build: bool,
    pub allow_tlas_update: bool,
}

impl Default for DdgiRayQueryConfig {
    fn default() -> Self {
        Self {
            requested_backend: DdgiTraceBackend::Auto,
            enable_as_build: true,
            allow_tlas_update: true,
        }
    }
}

pub struct DdgiRayQueryAccelerationResources {
    blas_storage: Option<GpuBuffer>,
    tlas_storage: Option<GpuBuffer>,
    scratch_buffer: Option<GpuBuffer>,
    instance_buffer: Option<GpuBuffer>,
    tlas_handle: Option<vk::AccelerationStructureKHR>,
}

impl Default for DdgiRayQueryAccelerationResources {
    fn default() -> Self {
        Self::new_inactive()
    }
}

impl DdgiRayQueryAccelerationResources {
    #[must_use]
    pub const fn new_inactive() -> Self {
        Self {
            blas_storage: None,
            tlas_storage: None,
            scratch_buffer: None,
            instance_buffer: None,
            tlas_handle: None,
        }
    }

    #[must_use]
    pub const fn is_allocated(&self) -> bool {
        self.blas_storage.is_some()
            || self.tlas_storage.is_some()
            || self.scratch_buffer.is_some()
            || self.instance_buffer.is_some()
            || self.tlas_handle.is_some()
    }

    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        let mut total = 0_u64;
        if let Some(buf) = &self.blas_storage {
            total = total.saturating_add(buf.size);
        }
        if let Some(buf) = &self.tlas_storage {
            total = total.saturating_add(buf.size);
        }
        if let Some(buf) = &self.scratch_buffer {
            total = total.saturating_add(buf.size);
        }
        if let Some(buf) = &self.instance_buffer {
            total = total.saturating_add(buf.size);
        }
        total
    }

    #[must_use]
    pub const fn tlas(&self) -> Option<vk::AccelerationStructureKHR> {
        self.tlas_handle
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        if let Some(mut buf) = self.blas_storage.take() {
            buf.destroy(device);
        }
        if let Some(mut buf) = self.tlas_storage.take() {
            buf.destroy(device);
        }
        if let Some(mut buf) = self.scratch_buffer.take() {
            buf.destroy(device);
        }
        if let Some(mut buf) = self.instance_buffer.take() {
            buf.destroy(device);
        }
        self.tlas_handle = None;
    }
}

pub struct DdgiRayQueryPipeline {
    diagnostics: DdgiBackendDiagnostics,
    tlas_set_layout: Option<vk::DescriptorSetLayout>,
    pipeline_layout: Option<vk::PipelineLayout>,
    pipeline: Option<vk::Pipeline>,
    pub resources: DdgiRayQueryAccelerationResources,
}

impl DdgiRayQueryPipeline {
    pub fn create(
        ctx: &DeviceContext,
        bindless_set_layout: vk::DescriptorSetLayout,
        config: &DdgiRayQueryConfig,
    ) -> RenderResult<Self> {
        let mut diagnostics =
            ctx.resolve_ddgi_trace_backend(config.requested_backend, config.enable_as_build);
        if diagnostics.active != DdgiTraceBackend::HardwareRayQuery {
            diagnostics.as_allocated = false;
            return Ok(Self {
                diagnostics,
                tlas_set_layout: None,
                pipeline_layout: None,
                pipeline: None,
                resources: DdgiRayQueryAccelerationResources::new_inactive(),
            });
        }

        let tlas_binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE);
        let tlas_layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(std::slice::from_ref(&tlas_binding));
        // SAFETY: Device and descriptor set layout create info are valid.
        let tlas_set_layout = unsafe {
            ctx.device
                .create_descriptor_set_layout(&tlas_layout_info, None)?
        };

        let set_layouts = [bindless_set_layout, tlas_set_layout];
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<DdgiRayQueryPushConstants>() as u32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let pipeline_layout = match unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
        {
            Ok(layout) => layout,
            Err(err) => {
                // SAFETY: tlas_set_layout was just created and is not in use.
                unsafe {
                    ctx.device
                        .destroy_descriptor_set_layout(tlas_set_layout, None)
                };
                return Err(err.into());
            }
        };

        let shader_module = match create_shader_module(&ctx.device, DDGI_TRACE_RAY_QUERY_COMP_SPV) {
            Ok(module) => module,
            Err(err) => {
                // SAFETY: pipeline_layout and tlas_set_layout are not in use.
                unsafe {
                    ctx.device.destroy_pipeline_layout(pipeline_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(tlas_set_layout, None);
                }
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
        let pipe_res = unsafe {
            ctx.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&pipe_info),
                None,
            )
        };
        // SAFETY: shader_module is no longer needed after create_compute_pipelines returns.
        unsafe { ctx.device.destroy_shader_module(shader_module, None) };

        let pipeline = match pipe_res {
            Ok(pipes) if !pipes.is_empty() => pipes[0],
            Ok(_) => {
                // SAFETY: pipeline_layout and tlas_set_layout are not in use.
                unsafe {
                    ctx.device.destroy_pipeline_layout(pipeline_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(tlas_set_layout, None);
                }
                return Err(RenderError::InvalidInput(
                    "Vulkan returned empty compute pipeline list for ddgi_ray_query".to_owned(),
                ));
            }
            Err((_, err)) => {
                // SAFETY: pipeline_layout and tlas_set_layout are not in use.
                unsafe {
                    ctx.device.destroy_pipeline_layout(pipeline_layout, None);
                    ctx.device
                        .destroy_descriptor_set_layout(tlas_set_layout, None);
                }
                return Err(err.into());
            }
        };

        diagnostics.as_allocated = false;
        Ok(Self {
            diagnostics,
            tlas_set_layout: Some(tlas_set_layout),
            pipeline_layout: Some(pipeline_layout),
            pipeline: Some(pipeline),
            resources: DdgiRayQueryAccelerationResources::new_inactive(),
        })
    }

    #[must_use]
    pub const fn is_hardware_active(&self) -> bool {
        self.pipeline.is_some()
            && matches!(self.diagnostics.active, DdgiTraceBackend::HardwareRayQuery)
    }

    #[must_use]
    pub const fn diagnostics(&self) -> DdgiBackendDiagnostics {
        self.diagnostics
    }

    #[must_use]
    pub const fn pipeline(&self) -> Option<vk::Pipeline> {
        self.pipeline
    }

    #[must_use]
    pub const fn pipeline_layout(&self) -> Option<vk::PipelineLayout> {
        self.pipeline_layout
    }

    #[must_use]
    pub const fn tlas_set_layout(&self) -> Option<vk::DescriptorSetLayout> {
        self.tlas_set_layout
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.resources.destroy(device);
        // SAFETY: Caller ensures GPU work using these handles has completed.
        unsafe {
            if let Some(pipe) = self.pipeline.take() {
                device.destroy_pipeline(pipe, None);
            }
            if let Some(layout) = self.pipeline_layout.take() {
                device.destroy_pipeline_layout(layout, None);
            }
            if let Some(set_layout) = self.tlas_set_layout.take() {
                device.destroy_descriptor_set_layout(set_layout, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_query_structs_and_spv_header_are_valid() {
        assert_eq!(size_of::<DdgiRayQueryPushConstants>(), 64);
        assert_eq!(size_of::<GpuRayQueryInstanceMeta>(), 16);

        let spv = ddgi_trace_ray_query_comp_spv();
        assert!(spv.len() >= 20);
        assert_eq!(spv.len() % 4, 0);
        let magic = u32::from_le_bytes([spv[0], spv[1], spv[2], spv[3]]);
        assert_eq!(magic, 0x0723_0203);
    }

    #[test]
    fn scratch_offset_alignment_rounds_up_properly() {
        assert_eq!(align_as_scratch_offset(0, 256), 0);
        assert_eq!(align_as_scratch_offset(1, 256), 256);
        assert_eq!(align_as_scratch_offset(256, 256), 256);
        assert_eq!(align_as_scratch_offset(257, 256), 512);
        assert_eq!(align_as_scratch_offset(100, 0), 100);
    }

    #[test]
    fn inactive_acceleration_resources_allocate_zero_bytes() {
        let res = DdgiRayQueryAccelerationResources::new_inactive();
        assert!(!res.is_allocated());
        assert_eq!(res.allocated_bytes(), 0);
        assert!(res.tlas().is_none());
    }
}
