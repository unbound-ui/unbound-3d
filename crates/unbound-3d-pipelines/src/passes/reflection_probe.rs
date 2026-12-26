//! Reflection Probe offscreen capture helpers, GGX prefilter backend, and
//! GPU compute evaluation pass backed by `unbound/gi_reflection_probe.slang`.

#[path = "reflection_probe_spv.rs"]
mod reflection_probe_spv;

use std::mem::size_of;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, ImageSubresourceBarrierDesc,
    cmd_transition_image, cmd_transition_image_subresource, create_shader_module, submit_one_time,
};
use unbound_3d_render::{RenderError, RenderResult, VulkanBindlessPool};

use crate::ibl::f32_to_f16;
use crate::reflection_probe::ReflectionProbePool;

const IBL_PREFILTER_SPECULAR_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ibl_prefilter_specular.comp.spv"));

/// Configuration for offscreen 6-face capture and GGX specular prefiltering of a reflection probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReflectionProbeBakeConfig {
    /// Resolution (width = height) of each captured HDR cubemap face (power of two >= 8).
    pub capture_face_size: u32,
    /// Base mip-0 resolution of the output prefiltered cubemap (power of two >= 8).
    pub prefilter_face_size: u32,
    /// Number of mip levels in the prefiltered cubemap (`max_lod = prefilter_mip_levels - 1`).
    pub prefilter_mip_levels: u32,
    /// Number of GGX importance samples per texel during prefiltering.
    pub prefilter_sample_count: u32,
}

impl Default for ReflectionProbeBakeConfig {
    fn default() -> Self {
        Self {
            capture_face_size: 64,
            prefilter_face_size: 64,
            prefilter_mip_levels: 6,
            prefilter_sample_count: 64,
        }
    }
}

impl ReflectionProbeBakeConfig {
    /// Validates bake dimensions and sample counts before touching Vulkan resources.
    pub fn validate(&self) -> RenderResult<()> {
        if self.capture_face_size < 8 || !self.capture_face_size.is_power_of_two() {
            return Err(RenderError::InvalidInput(format!(
                "capture_face_size must be a power of two >= 8, got {}",
                self.capture_face_size
            )));
        }
        if self.prefilter_face_size < 8 || !self.prefilter_face_size.is_power_of_two() {
            return Err(RenderError::InvalidInput(format!(
                "prefilter_face_size must be a power of two >= 8, got {}",
                self.prefilter_face_size
            )));
        }
        let max_mips = self.prefilter_face_size.ilog2() + 1;
        if self.prefilter_mip_levels == 0 || self.prefilter_mip_levels > max_mips {
            return Err(RenderError::InvalidInput(format!(
                "prefilter_mip_levels ({}) must be in 1..={max_mips}",
                self.prefilter_mip_levels
            )));
        }
        if self.prefilter_sample_count == 0 {
            return Err(RenderError::InvalidInput(
                "prefilter_sample_count must be > 0".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Returns the normalized world-space sampling direction for a Vulkan cubemap face and
/// normalized face coordinates `u, v in [-1, 1]`.
///
/// Strictly aligned with `crate::ibl::cubemap_face_dir` and `ibl_prefilter_specular.comp.slang`:
/// `+X: [1,-v,-u]`, `-X: [-1,-v,u]`, `+Y: [u,1,v]`, `-Y: [u,-1,-v]`, `+Z: [u,-v,1]`, `-Z: [-u,-v,-1]`.
#[must_use]
pub fn probe_cubemap_face_dir(face: u32, u: f32, v: f32) -> Vec3 {
    let raw = match face {
        0 => Vec3::new(1.0, -v, -u),
        1 => Vec3::new(-1.0, -v, u),
        2 => Vec3::new(u, 1.0, v),
        3 => Vec3::new(u, -1.0, -v),
        4 => Vec3::new(u, -v, 1.0),
        _ => Vec3::new(-u, -v, -1.0),
    };
    raw.normalize_or(Vec3::Y)
}

/// Builds the right-handed view matrix for capturing cubemap `face` (`0..6`) from `origin`.
#[must_use]
pub fn probe_face_view_matrix(origin: Vec3, face: u32) -> Mat4 {
    let (forward, up) = match face {
        0 => (Vec3::X, Vec3::NEG_Y),
        1 => (Vec3::NEG_X, Vec3::NEG_Y),
        2 => (Vec3::Y, Vec3::Z),
        3 => (Vec3::NEG_Y, Vec3::NEG_Z),
        4 => (Vec3::Z, Vec3::NEG_Y),
        _ => (Vec3::NEG_Z, Vec3::NEG_Y),
    };
    glam::camera::rh::view::look_to_mat4(origin, forward, up)
}

/// 6-face linear HDR cubemap capture payload ready for GGX prefiltering.
#[derive(Clone, Debug)]
pub struct ProbeCaptureFaces {
    face_size: u32,
    faces_rgba_f32: Vec<[f32; 4]>,
}

impl ProbeCaptureFaces {
    /// Creates a 6-face cubemap filled with a uniform linear RGB radiance.
    pub fn uniform(face_size: u32, rgb: [f32; 3]) -> RenderResult<Self> {
        if face_size < 8 || !face_size.is_power_of_two() {
            return Err(RenderError::InvalidInput(format!(
                "face_size must be a power of two >= 8, got {face_size}"
            )));
        }
        if !rgb.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(RenderError::InvalidInput(format!(
                "uniform probe radiance must be finite and >= 0, got {rgb:?}"
            )));
        }
        let texel_count = (face_size as usize) * (face_size as usize) * 6;
        Ok(Self {
            face_size,
            faces_rgba_f32: vec![[rgb[0], rgb[1], rgb[2], 1.0]; texel_count],
        })
    }

    /// Evaluates a directional radiance function over all 6 cubemap faces.
    pub fn from_fn<F>(face_size: u32, eval: F) -> RenderResult<Self>
    where
        F: Fn(Vec3) -> [f32; 3],
    {
        if face_size < 8 || !face_size.is_power_of_two() {
            return Err(RenderError::InvalidInput(format!(
                "face_size must be a power of two >= 8, got {face_size}"
            )));
        }
        let side = face_size as usize;
        let mut faces_rgba_f32 = Vec::with_capacity(side * side * 6);
        for face in 0..6u32 {
            for y in 0..face_size {
                let v = ((y as f32 + 0.5) / face_size as f32) * 2.0 - 1.0;
                for x in 0..face_size {
                    let u = ((x as f32 + 0.5) / face_size as f32) * 2.0 - 1.0;
                    let dir = probe_cubemap_face_dir(face, u, v);
                    let rgb = eval(dir);
                    let r = if rgb[0].is_finite() && rgb[0] > 0.0 {
                        rgb[0]
                    } else {
                        0.0
                    };
                    let g = if rgb[1].is_finite() && rgb[1] > 0.0 {
                        rgb[1]
                    } else {
                        0.0
                    };
                    let b = if rgb[2].is_finite() && rgb[2] > 0.0 {
                        rgb[2]
                    } else {
                        0.0
                    };
                    faces_rgba_f32.push([r, g, b, 1.0]);
                }
            }
        }
        Ok(Self {
            face_size,
            faces_rgba_f32,
        })
    }

    /// Face width and height in texels.
    #[must_use]
    pub const fn face_size(&self) -> u32 {
        self.face_size
    }

    /// Raw linear RGBA32F texels laid out face-by-face (`+X, -X, +Y, -Y, +Z, -Z`).
    #[must_use]
    pub fn faces_rgba_f32(&self) -> &[[f32; 4]] {
        &self.faces_rgba_f32
    }
}

/// Abstraction over reflection probe specular GGX prefiltering backends.
///
/// Allows Phase A standalone compute baking and future integration with shared
/// scene capture / IBL runtime pipelines without tight coupling.
pub trait ProbePrefilterBackend {
    /// Prefilters a 6-face HDR capture into a mipmapped Vulkan cubemap image in
    /// `SHADER_READ_ONLY_OPTIMAL` layout, returning `(image, max_lod)`.
    fn prefilter_faces(
        &mut self,
        ctx: &DeviceContext,
        faces: &ProbeCaptureFaces,
        config: &ReflectionProbeBakeConfig,
    ) -> RenderResult<(GpuImage, f32)>;
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrefilterPushConstants {
    mip_size: u32,
    roughness: f32,
    sample_count: u32,
    src_face_size: f32,
}

/// GPU Compute GGX prefilter backend reusing the workspace `ibl_prefilter_specular.comp.spv`.
pub struct ComputeProbePrefilterBackend {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    sampler: vk::Sampler,
    descriptor_pool: vk::DescriptorPool,
    command_pool: vk::CommandPool,
    destroyed: bool,
}

impl ComputeProbePrefilterBackend {
    /// Creates the compute pipeline and descriptor resources for GGX cubemap prefiltering.
    pub fn new(ctx: &DeviceContext) -> RenderResult<Self> {
        let dev = &ctx.device;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?
        };

        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<PrefilterPushConstants>() as u32);
        let layouts = [set_layout];
        let pipeline_layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(std::slice::from_ref(&pc_range)),
                None,
            )?
        };

        let shader = create_shader_module(dev, IBL_PREFILTER_SPECULAR_COMP_SPV)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        let pipeline_res =
            unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None) };
        unsafe {
            dev.destroy_shader_module(shader, None);
        }
        let pipeline = match pipeline_res {
            Ok(mut pipes) => pipes.remove(0),
            Err((_, err)) => {
                unsafe {
                    dev.destroy_pipeline_layout(pipeline_layout, None);
                    dev.destroy_descriptor_set_layout(set_layout, None);
                }
                return Err(RenderError::Vulkan(err));
            }
        };

        let sampler = unsafe {
            dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .min_lod(0.0)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )?
        };

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 16,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 16,
            },
        ];
        let descriptor_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(16)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let command_pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.graphics_queue_family)
                    .flags(
                        vk::CommandPoolCreateFlags::TRANSIENT
                            | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ),
                None,
            )?
        };

        Ok(Self {
            set_layout,
            pipeline_layout,
            pipeline,
            sampler,
            descriptor_pool,
            command_pool,
            destroyed: false,
        })
    }

    /// Destroys all Vulkan pipeline, sampler, and descriptor resources owned by this backend.
    pub fn destroy(&mut self, device: &ash::Device) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        unsafe {
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_sampler(self.sampler, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl ProbePrefilterBackend for ComputeProbePrefilterBackend {
    fn prefilter_faces(
        &mut self,
        ctx: &DeviceContext,
        faces: &ProbeCaptureFaces,
        config: &ReflectionProbeBakeConfig,
    ) -> RenderResult<(GpuImage, f32)> {
        if self.destroyed {
            return Err(RenderError::InvalidInput(
                "ComputeProbePrefilterBackend has already been destroyed".to_owned(),
            ));
        }
        config.validate()?;

        let dev = &ctx.device;
        let src_size = faces.face_size();
        let src_mips = src_size.ilog2() + 1;

        // Convert RGBA32F face payload into RGBA16F staging buffer.
        let mut f16_words: Vec<u16> = Vec::with_capacity(faces.faces_rgba_f32().len() * 4);
        for px in faces.faces_rgba_f32() {
            f16_words.push(f32_to_f16(px[0]));
            f16_words.push(f32_to_f16(px[1]));
            f16_words.push(f32_to_f16(px[2]));
            f16_words.push(f32_to_f16(px[3]));
        }
        let staging_bytes = bytemuck::cast_slice(&f16_words);
        let mut staging_buf = GpuBuffer::new(
            ctx,
            staging_bytes.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        staging_buf.write_bytes(dev, staging_bytes)?;

        let mut env_cube = GpuImage::new(
            ctx,
            ImageDesc {
                width: src_size,
                height: src_size,
                mip_levels: src_mips,
                array_layers: 6,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R16G16B16A16_SFLOAT,
                usage: vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::CUBE,
                flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;

        let mut prefilter_cube = GpuImage::new(
            ctx,
            ImageDesc {
                width: config.prefilter_face_size,
                height: config.prefilter_face_size,
                mip_levels: config.prefilter_mip_levels,
                array_layers: 6,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R16G16B16A16_SFLOAT,
                usage: vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
                view_type: vk::ImageViewType::CUBE,
                flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;

        let mut mip_views = Vec::with_capacity(config.prefilter_mip_levels as usize);
        for mip in 0..config.prefilter_mip_levels {
            let view = unsafe {
                dev.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(prefilter_cube.image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(vk::Format::R16G16B16A16_SFLOAT)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: mip,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 6,
                        }),
                    None,
                )?
            };
            mip_views.push(view);
        }

        unsafe {
            dev.reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty())?;
        }
        let set_layouts = vec![self.set_layout; config.prefilter_mip_levels as usize];
        let sets = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&set_layouts),
            )?
        };

        for (mip, &set) in sets.iter().enumerate() {
            let env_info = vk::DescriptorImageInfo::default()
                .image_view(env_cube.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let sampler_info = vk::DescriptorImageInfo::default().sampler(self.sampler);
            let dst_info = vk::DescriptorImageInfo::default()
                .image_view(mip_views[mip])
                .image_layout(vk::ImageLayout::GENERAL);

            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(std::slice::from_ref(&env_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(std::slice::from_ref(&sampler_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(std::slice::from_ref(&dst_info)),
            ];
            unsafe {
                dev.update_descriptor_sets(&writes, &[]);
            }
        }

        let max_lod = config.prefilter_mip_levels.saturating_sub(1) as f32;
        let submit_res = submit_one_time(ctx, self.command_pool, |cmd| {
            // 1. Copy 6-face staging buffer into env_cube mip 0.
            cmd_transition_image_subresource(
                dev,
                cmd,
                ImageSubresourceBarrierDesc {
                    image: env_cube.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                },
            );
            let face_bytes = (src_size as u64) * (src_size as u64) * 8;
            let mut copy_regions = Vec::with_capacity(6);
            for face in 0..6u32 {
                copy_regions.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(u64::from(face) * face_bytes)
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: face,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D {
                            width: src_size,
                            height: src_size,
                            depth: 1,
                        }),
                );
            }
            unsafe {
                dev.cmd_copy_buffer_to_image(
                    cmd,
                    staging_buf.buffer,
                    env_cube.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &copy_regions,
                );
            }

            // 2. Generate env_cube mip chain via linear blit.
            cmd_transition_image_subresource(
                dev,
                cmd,
                ImageSubresourceBarrierDesc {
                    image: env_cube.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::BLIT,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                },
            );
            if src_mips > 1 {
                cmd_transition_image_subresource(
                    dev,
                    cmd,
                    ImageSubresourceBarrierDesc {
                        image: env_cube.image,
                        aspect: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 1,
                        level_count: src_mips - 1,
                        base_array_layer: 0,
                        layer_count: 6,
                        old_layout: vk::ImageLayout::UNDEFINED,
                        new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                        src_access: vk::AccessFlags2::NONE,
                        dst_stage: vk::PipelineStageFlags2::BLIT,
                        dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    },
                );
                let mut mip_w = src_size as i32;
                let mut mip_h = src_size as i32;
                for mip in 1..src_mips {
                    let next_w = (mip_w / 2).max(1);
                    let next_h = (mip_h / 2).max(1);
                    let blit = vk::ImageBlit::default()
                        .src_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: mip - 1,
                            base_array_layer: 0,
                            layer_count: 6,
                        })
                        .src_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D {
                                x: mip_w,
                                y: mip_h,
                                z: 1,
                            },
                        ])
                        .dst_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: mip,
                            base_array_layer: 0,
                            layer_count: 6,
                        })
                        .dst_offsets([
                            vk::Offset3D { x: 0, y: 0, z: 0 },
                            vk::Offset3D {
                                x: next_w,
                                y: next_h,
                                z: 1,
                            },
                        ]);
                    unsafe {
                        dev.cmd_blit_image(
                            cmd,
                            env_cube.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            env_cube.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[blit],
                            vk::Filter::LINEAR,
                        );
                    }
                    cmd_transition_image_subresource(
                        dev,
                        cmd,
                        ImageSubresourceBarrierDesc {
                            image: env_cube.image,
                            aspect: vk::ImageAspectFlags::COLOR,
                            base_mip_level: mip,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 6,
                            old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            src_stage: vk::PipelineStageFlags2::BLIT,
                            src_access: vk::AccessFlags2::TRANSFER_WRITE,
                            dst_stage: vk::PipelineStageFlags2::BLIT,
                            dst_access: vk::AccessFlags2::TRANSFER_READ,
                        },
                    );
                    mip_w = next_w;
                    mip_h = next_h;
                }
            }
            cmd_transition_image(
                dev,
                cmd,
                ImageBarrierDesc {
                    image: env_cube.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: src_mips,
                    array_layers: 6,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::BLIT,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                },
            );

            // 3. Prefilter all mip levels via GGX compute shader.
            cmd_transition_image(
                dev,
                cmd,
                ImageBarrierDesc {
                    image: prefilter_cube.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: config.prefilter_mip_levels,
                    array_layers: 6,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                },
            );
            unsafe {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            }
            for (mip, &set) in sets.iter().enumerate() {
                let mip_size = (config.prefilter_face_size >> mip).max(1);
                let roughness = if max_lod > 0.0 {
                    (mip as f32) / max_lod
                } else {
                    0.0
                };
                let pc = PrefilterPushConstants {
                    mip_size,
                    roughness,
                    sample_count: config.prefilter_sample_count,
                    src_face_size: src_size as f32,
                };
                let groups = mip_size.div_ceil(8);
                unsafe {
                    dev.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipeline_layout,
                        0,
                        &[set],
                        &[],
                    );
                    dev.cmd_push_constants(
                        cmd,
                        self.pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    dev.cmd_dispatch(cmd, groups, groups, 6);
                }
            }

            // 4. Transition prefilter_cube to SHADER_READ_ONLY_OPTIMAL for Bindless sampling.
            cmd_transition_image(
                dev,
                cmd,
                ImageBarrierDesc {
                    image: prefilter_cube.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: config.prefilter_mip_levels,
                    array_layers: 6,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                },
            );
            Ok(())
        });

        for view in mip_views {
            unsafe {
                dev.destroy_image_view(view, None);
            }
        }
        env_cube.destroy(dev);
        staging_buf.destroy(dev);

        if let Err(err) = submit_res {
            prefilter_cube.destroy(dev);
            return Err(err);
        }

        Ok((prefilter_cube, max_lod))
    }
}

/// Evaluation mode for [`ReflectionProbeEvaluatorPass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ProbeEvalMode {
    /// Full Top-2 selection, OBB box projection, Bindless cubemap sampling, and sky IBL fallback.
    FullTop2Blend = 0,
    /// Single-probe OBB box projection and spatial weight parity mode on `probe_index`.
    SingleProbeObbParity = 1,
}

/// 48-byte GPU compute query record for [`ReflectionProbeEvaluatorPass`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ProbeEvalQueryGpu {
    /// `xyz = world_pos`, `w = roughness`.
    pub world_pos_roughness: [f32; 4],
    /// `xyz = world_R`, `w = f32::from_bits(probe_index)` (used in `SingleProbeObbParity` mode).
    pub world_r_probe_idx: [f32; 4],
    /// `xyz = sky_ibl`, `w = 0.0`.
    pub sky_ibl_pad: [f32; 4],
}

impl ProbeEvalQueryGpu {
    /// Constructs a full Top-2 reflection probe evaluation query.
    #[must_use]
    pub const fn new_full(
        world_pos: [f32; 3],
        world_r: [f32; 3],
        roughness: f32,
        sky_ibl: [f32; 3],
    ) -> Self {
        Self {
            world_pos_roughness: [world_pos[0], world_pos[1], world_pos[2], roughness],
            world_r_probe_idx: [world_r[0], world_r[1], world_r[2], 0.0],
            sky_ibl_pad: [sky_ibl[0], sky_ibl[1], sky_ibl[2], 0.0],
        }
    }

    /// Constructs a single-probe OBB projection & weight parity query.
    #[must_use]
    pub fn new_single_obb(world_pos: [f32; 3], world_r: [f32; 3], probe_index: u32) -> Self {
        Self {
            world_pos_roughness: [world_pos[0], world_pos[1], world_pos[2], 0.0],
            world_r_probe_idx: [
                world_r[0],
                world_r[1],
                world_r[2],
                f32::from_bits(probe_index),
            ],
            sky_ibl_pad: [0.0; 4],
        }
    }
}

/// 64-byte GPU compute output record from [`ReflectionProbeEvaluatorPass`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct ProbeEvalOutputGpu {
    /// `xyz = final_ibl`, `w = w_probe`.
    pub final_ibl_w_probe: [f32; 4],
    /// `xyz = probe_ibl`, `w = single_or_first_weight`.
    pub probe_ibl_weight: [f32; 4],
    /// `xyz = projected_dir`, `w = total_weight`.
    pub projected_dir_pad: [f32; 4],
    /// `x = first.index`, `y = second.index`, `z = first.priority`, `w = second.priority`.
    pub selection_info: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EvalPushConstants {
    probe_buffer_index: u32,
    probe_count: u32,
    query_count: u32,
    mode: u32,
}

/// Standalone Vulkan 1.3 Compute pass that executes `unbound/gi_reflection_probe.slang`
/// directly against [`VulkanBindlessPool`] (Set 0) and reads back evaluated results.
pub struct ReflectionProbeEvaluatorPass {
    io_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptor_pool: vk::DescriptorPool,
    command_pool: vk::CommandPool,
    destroyed: bool,
}

impl ReflectionProbeEvaluatorPass {
    /// Creates the compute evaluation pipeline bound to `bindless_pool`'s Set 0 layout.
    pub fn new(ctx: &DeviceContext, bindless_pool: &VulkanBindlessPool) -> RenderResult<Self> {
        let dev = &ctx.device;
        let io_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let io_set_layout = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&io_bindings),
                None,
            )?
        };

        let set_layouts = [bindless_pool.descriptor_set_layout(), io_set_layout];
        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<EvalPushConstants>() as u32);
        let pipeline_layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&set_layouts)
                    .push_constant_ranges(std::slice::from_ref(&pc_range)),
                None,
            )?
        };

        let spv_bytes = bytemuck::cast_slice(reflection_probe_spv::REFLECTION_PROBE_EVAL_COMP_SPV);
        let shader = create_shader_module(dev, spv_bytes)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        let pipe_res =
            unsafe { dev.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None) };
        unsafe {
            dev.destroy_shader_module(shader, None);
        }
        let pipeline = match pipe_res {
            Ok(mut pipes) => pipes.remove(0),
            Err((_, err)) => {
                unsafe {
                    dev.destroy_pipeline_layout(pipeline_layout, None);
                    dev.destroy_descriptor_set_layout(io_set_layout, None);
                }
                return Err(RenderError::Vulkan(err));
            }
        };

        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 8,
        }];
        let descriptor_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(4)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let command_pool = unsafe {
            dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.graphics_queue_family)
                    .flags(
                        vk::CommandPoolCreateFlags::TRANSIENT
                            | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    ),
                None,
            )?
        };

        Ok(Self {
            io_set_layout,
            pipeline_layout,
            pipeline,
            descriptor_pool,
            command_pool,
            destroyed: false,
        })
    }

    /// Dispatches `unbound/gi_reflection_probe.slang` on the GPU for `queries` and reads back results.
    pub fn evaluate_probes(
        &mut self,
        ctx: &DeviceContext,
        bindless_pool: &VulkanBindlessPool,
        probe_pool: &ReflectionProbePool,
        queries: &[ProbeEvalQueryGpu],
        mode: ProbeEvalMode,
    ) -> RenderResult<Vec<ProbeEvalOutputGpu>> {
        if self.destroyed {
            return Err(RenderError::InvalidInput(
                "ReflectionProbeEvaluatorPass has already been destroyed".to_owned(),
            ));
        }
        if queries.is_empty() {
            return Ok(Vec::new());
        }

        let dev = &ctx.device;
        let query_bytes = bytemuck::cast_slice(queries);
        let out_byte_len = queries.len() * size_of::<ProbeEvalOutputGpu>();

        let mut query_buf = GpuBuffer::new(
            ctx,
            query_bytes.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        query_buf.write_bytes(dev, query_bytes)?;

        let mut output_buf = GpuBuffer::new(
            ctx,
            out_byte_len as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        unsafe {
            dev.reset_descriptor_pool(self.descriptor_pool, vk::DescriptorPoolResetFlags::empty())?;
        }
        let io_set = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(std::slice::from_ref(&self.io_set_layout)),
            )?[0]
        };

        let query_info = vk::DescriptorBufferInfo::default()
            .buffer(query_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let output_info = vk::DescriptorBufferInfo::default()
            .buffer(output_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(io_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&query_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(io_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&output_info)),
        ];
        unsafe {
            dev.update_descriptor_sets(&writes, &[]);
        }

        let pc = EvalPushConstants {
            probe_buffer_index: probe_pool.active_ssbo_handle().raw(),
            probe_count: probe_pool.active_gpu_probe_count(),
            query_count: queries.len() as u32,
            mode: mode as u32,
        };
        let groups = (queries.len() as u32).div_ceil(64);
        let bindless_set = bindless_pool.descriptor_set();

        let submit_res = submit_one_time(ctx, self.command_pool, |cmd| unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[bindless_set, io_set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            dev.cmd_dispatch(cmd, groups, 1, 1);

            let barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep = vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
            dev.cmd_pipeline_barrier2(cmd, &dep);
            Ok(())
        });

        let read_res = match submit_res {
            Ok(()) => output_buf
                .read_bytes(dev, out_byte_len)
                .map(|raw| bytemuck::cast_slice::<u8, ProbeEvalOutputGpu>(&raw).to_vec()),
            Err(err) => Err(err),
        };

        output_buf.destroy(dev);
        query_buf.destroy(dev);
        read_res
    }

    /// Destroys all Vulkan resources owned by this evaluation pass.
    pub fn destroy(&mut self, device: &ash::Device) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        unsafe {
            device.destroy_command_pool(self.command_pool, None);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.io_set_layout, None);
        }
    }
}
