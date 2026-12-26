use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessPoolConfig, BindlessResourcePool,
    BindlessSamplerDesc, BindlessSamplerHandle, BindlessTextureHandle, BindlessTextureUploadDesc,
    DeviceContext, FrameGeneration, HeadlessDevice, MaterialHandle, TextureRgba8,
    VulkanBindlessPool,
};

const BINDLESS_E2E_COMP_SPV: &[u8] = include_bytes!("shaders/bindless_e2e.comp.spv");
const BINDLESS_CUBE_E2E_COMP_SPV: &[u8] = include_bytes!("shaders/bindless_cube_e2e.comp.spv");

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CubeSamplePushConstants {
    cubemap_handle: BindlessCubemapHandle,
    texture2d_handle: BindlessTextureHandle,
    sampler_handle: BindlessSamplerHandle,
    output_buffer_handle: BindlessBufferHandle,
    dir: [f32; 3],
    lod: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CustomStylizedMaterial {
    tex_a: BindlessTextureHandle,
    tex_b: BindlessTextureHandle,
    sampler: BindlessSamplerHandle,
    blend_factor: f32,
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BindlessPushConstants {
    material_handle: MaterialHandle,
    material_stride_words: u32,
    weights_buffer_handle: BindlessBufferHandle,
    output_buffer_handle: BindlessBufferHandle,
}

struct BindlessValidationHarness {
    harness: Option<VvlLavapipeHarness>,
    pipeline_layout: vk::PipelineLayout,
    compute_pipeline: vk::Pipeline,
    shader_module: vk::ShaderModule,
    destroyed_pipeline: bool,
}

impl BindlessValidationHarness {
    fn new(
        bindless_set_layout_fn: impl FnOnce(&DeviceContext) -> VulkanBindlessPool,
    ) -> (Self, VulkanBindlessPool) {
        Self::new_with_shader(
            BINDLESS_E2E_COMP_SPV,
            std::mem::size_of::<BindlessPushConstants>() as u32,
            bindless_set_layout_fn,
        )
    }

    fn new_with_shader(
        spv_bytes: &[u8],
        push_constant_size: u32,
        bindless_set_layout_fn: impl FnOnce(&DeviceContext) -> VulkanBindlessPool,
    ) -> (Self, VulkanBindlessPool) {
        let harness = VvlLavapipeHarness::try_new(VvlHarnessConfig::new("unbound-3d-bindless-e2e"))
            .expect("create Vulkan 1.3 Bindless VVL Lavapipe harness");
        let ctx = harness.device_context();
        assert!(
            ctx.bindless_caps.supported,
            "physical device must support Vulkan 1.3 Bindless"
        );

        let pool = bindless_set_layout_fn(ctx);

        let words: Vec<u32> = spv_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let shader_module = unsafe { ctx.device.create_shader_module(&shader_info, None) }
            .expect("create compute shader module");

        let push_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: push_constant_size,
        };
        let set_layouts = [pool.descriptor_set_layout()];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
            .expect("create compute pipeline layout");

        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout);
        let compute_pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        }
        .expect("create compute pipeline")[0];

        (
            Self {
                harness: Some(harness),
                pipeline_layout,
                compute_pipeline,
                shader_module,
                destroyed_pipeline: false,
            },
            pool,
        )
    }

    fn ctx(&self) -> &DeviceContext {
        self.harness
            .as_ref()
            .expect("VvlLavapipeHarness must be active")
            .device_context()
    }

    fn command_pool(&self) -> vk::CommandPool {
        self.harness
            .as_ref()
            .expect("VvlLavapipeHarness must be active")
            .command_pool()
    }

    fn dispatch_and_wait(&self, pool: &VulkanBindlessPool, pc: BindlessPushConstants, count: u32) {
        self.dispatch_bytes_and_wait(pool, bytemuck::bytes_of(&pc), count);
    }

    fn dispatch_bytes_and_wait(&self, pool: &VulkanBindlessPool, pc_bytes: &[u8], count: u32) {
        let ctx = self.ctx();
        let command_pool = self.command_pool();
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd =
            unsafe { ctx.device.allocate_command_buffers(&alloc_info) }.expect("allocate cmd")[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            ctx.device
                .begin_command_buffer(cmd, &begin_info)
                .expect("begin cmd");
            ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.compute_pipeline,
            );
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[pool.descriptor_set()],
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                pc_bytes,
            );
            ctx.device.cmd_dispatch(cmd, count, 1, 1);

            let mem_barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep =
                vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mem_barrier));
            ctx.device.cmd_pipeline_barrier2(cmd, &dep);
            ctx.device.end_command_buffer(cmd).expect("end cmd");
        }

        let fence = unsafe {
            ctx.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .expect("create fence");
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let submit_info =
            vk::SubmitInfo2::default().command_buffer_infos(std::slice::from_ref(&cmd_info));
        unsafe {
            ctx.device
                .queue_submit2(ctx.graphics_queue, &[submit_info], fence)
                .expect("submit compute");
            ctx.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .expect("wait fence");
            ctx.device.destroy_fence(fence, None);
            ctx.device.free_command_buffers(command_pool, &[cmd]);
        }
    }

    fn destroy_pipeline_objects(&mut self) {
        if self.destroyed_pipeline {
            return;
        }
        self.destroyed_pipeline = true;
        if let Some(ref harness) = self.harness {
            let device = &harness.device_context().device;
            unsafe {
                let _ = device.device_wait_idle();
                device.destroy_pipeline(self.compute_pipeline, None);
                device.destroy_pipeline_layout(self.pipeline_layout, None);
                device.destroy_shader_module(self.shader_module, None);
            }
        }
    }

    fn destroy_device_and_assert_clean(mut self) {
        self.destroy_pipeline_objects();
        let harness = self
            .harness
            .take()
            .expect("VvlLavapipeHarness must be active");
        let validation_enabled = harness.validation_enabled();
        let sync_validation_enabled = harness.sync_validation_enabled();
        let (errors, _warnings) = harness.destroy_device_and_assert_clean();
        assert_eq!(errors, 0);
        eprintln!(
            "bindless e2e finished cleanly including vkDestroyDevice leak check (validation_enabled={validation_enabled}, sync_validation_enabled={sync_validation_enabled})"
        );
    }
}

impl Drop for BindlessValidationHarness {
    fn drop(&mut self) {
        self.destroy_pipeline_objects();
    }
}

fn solid_rgba8(r: u8, g: u8, b: u8, a: u8) -> TextureRgba8 {
    TextureRgba8::new(2, 2, [r, g, b, a].repeat(4)).expect("solid 2x2 texture")
}

#[test]
fn headless_renderer_enables_vulkan13_bindless_on_lavapipe() {
    let renderer = HeadlessDevice::new().expect("create HeadlessDevice with Bindless");
    let ctx = renderer.device_context();
    assert!(
        ctx.bindless_caps.supported,
        "HeadlessDevice must enforce Vulkan 1.3 Bindless Descriptor Indexing"
    );
    assert!(ctx.bindless_caps.effective_max_textures() >= 1024);
    assert!(ctx.bindless_caps.effective_max_storage_buffers() >= 64);

    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool from HeadlessDevice context");
    let tex = pool
        .upload_texture_rgba8(renderer.command_pool(), &solid_rgba8(255, 64, 32, 255))
        .expect("upload bindless texture");
    assert!(pool.is_texture_valid(tex));
    pool.destroy();
    assert!(!pool.is_texture_valid(tex));
}

#[test]
fn bindless_e2e_multi_texture_material_and_custom_ssbo_with_validation_layer() {
    let config = BindlessPoolConfig {
        max_textures: 64,
        max_textures_3d: 16,
        max_storage_images_2d: 16,
        max_storage_images_3d: 8,
        max_cubemaps: 16,
        max_samplers: 16,
        max_storage_buffers: 32,
        max_materials: 64,
        material_slot_bytes: 256,
    };
    let (harness, mut pool) = BindlessValidationHarness::new(|ctx| {
        VulkanBindlessPool::new(ctx.clone(), config).expect("create VulkanBindlessPool")
    });

    let check_trait: &dyn BindlessResourcePool = &pool;
    assert_eq!(check_trait.current_generation(), FrameGeneration::ZERO);

    let red_tex = pool
        .upload_texture_rgba8(harness.command_pool(), &solid_rgba8(255, 0, 0, 255))
        .expect("upload red texture");
    let green_tex = pool
        .upload_texture_rgba8(harness.command_pool(), &solid_rgba8(0, 255, 0, 255))
        .expect("upload green texture");
    let blue_tex = pool
        .upload_texture_rgba8(harness.command_pool(), &solid_rgba8(0, 0, 255, 255))
        .expect("upload blue texture");
    let sampler = pool
        .create_sampler(BindlessSamplerDesc::nearest_clamp())
        .expect("create nearest sampler");

    let weights: [[f32; 4]; 2] = [[1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0]];
    let weights_buf = pool
        .create_storage_buffer_from_slice(&weights)
        .expect("create weights SSBO");
    let output_buf = pool
        .create_storage_buffer((std::mem::size_of::<[f32; 4]>() * 2) as u64, None)
        .expect("create output SSBO");

    let mat_rg = pool
        .upload_material(&CustomStylizedMaterial {
            tex_a: red_tex,
            tex_b: green_tex,
            sampler,
            blend_factor: 0.5,
            tint: [1.0, 1.0, 1.0, 1.0],
        })
        .expect("upload mat_rg");
    let mat_gb = pool
        .upload_material(&CustomStylizedMaterial {
            tex_a: green_tex,
            tex_b: blue_tex,
            sampler,
            blend_factor: 0.75,
            tint: [1.0, 0.8, 0.5, 1.0],
        })
        .expect("upload mat_gb");

    assert!(pool.is_texture_valid(red_tex));
    assert!(pool.is_texture_valid(green_tex));
    assert!(pool.is_texture_valid(blue_tex));
    assert!(pool.is_sampler_valid(sampler));
    assert!(pool.is_buffer_valid(weights_buf));
    assert!(pool.is_buffer_valid(output_buf));
    assert!(pool.is_material_valid(mat_rg));
    assert!(pool.is_material_valid(mat_gb));

    harness.dispatch_and_wait(
        &pool,
        BindlessPushConstants {
            material_handle: mat_rg,
            material_stride_words: pool.material_slot_bytes() / 4,
            weights_buffer_handle: weights_buf,
            output_buffer_handle: output_buf,
        },
        2,
    );

    let out_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO");
    let out_vec: &[[f32; 4]] = bytemuck::cast_slice(&out_bytes);
    assert!((out_vec[0][0] - 0.5).abs() < 0.02, "got {:?}", out_vec[0]);
    assert!((out_vec[0][1] - 0.5).abs() < 0.02, "got {:?}", out_vec[0]);
    assert!(out_vec[0][2].abs() < 0.02, "got {:?}", out_vec[0]);
    assert!((out_vec[1][0] - 0.25).abs() < 0.02, "got {:?}", out_vec[1]);
    assert!((out_vec[1][1] - 0.25).abs() < 0.02, "got {:?}", out_vec[1]);

    harness.dispatch_and_wait(
        &pool,
        BindlessPushConstants {
            material_handle: mat_gb,
            material_stride_words: pool.material_slot_bytes() / 4,
            weights_buffer_handle: weights_buf,
            output_buffer_handle: output_buf,
        },
        2,
    );
    let out_bytes_2 = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO for mat_gb");
    let out_vec_2: &[[f32; 4]] = bytemuck::cast_slice(&out_bytes_2);
    assert!(out_vec_2[0][0].abs() < 0.02, "got {:?}", out_vec_2[0]);
    assert!(
        (out_vec_2[0][1] - 0.2).abs() < 0.02,
        "got {:?}",
        out_vec_2[0]
    );
    assert!(
        (out_vec_2[0][2] - 0.375).abs() < 0.02,
        "got {:?}",
        out_vec_2[0]
    );

    pool.destroy_texture(red_tex).expect("retire red_tex");
    pool.destroy_texture(green_tex).expect("retire green_tex");
    pool.destroy_texture(blue_tex).expect("retire blue_tex");
    pool.destroy_sampler(sampler).expect("retire sampler");
    pool.destroy_storage_buffer(weights_buf)
        .expect("retire weights_buf");
    pool.destroy_storage_buffer(output_buf)
        .expect("retire output_buf");
    pool.destroy_material(mat_rg).expect("retire mat_rg");
    pool.destroy_material(mat_gb).expect("retire mat_gb");

    assert!(!pool.is_texture_valid(red_tex));
    assert!(!pool.is_material_valid(mat_rg));
    assert_eq!(pool.stats().total_live(), 0);
    assert_eq!(pool.stats().total_pending_retire(), 8);

    let initial_done = pool.current_generation();
    assert!(pool.reclaim(initial_done.next()).is_err());
    let _ = pool.advance_generation();
    let reclaimed_init = pool.reclaim(initial_done).expect("reclaim initial gen");
    assert_eq!(reclaimed_init.total(), 8);
    assert_eq!(pool.stats().total_pending_retire(), 0);

    let mut prev_submitted_gen: Option<FrameGeneration> = None;
    for round in 0_u32..24 {
        let frame_gen = pool.current_generation();
        let val = ((round * 11) % 255) as u8;
        let t0 = pool
            .upload_texture_rgba8(
                harness.command_pool(),
                &solid_rgba8(val, 255 - val, 128, 255),
            )
            .expect("round upload t0");
        let t1 = pool
            .upload_texture_rgba8(
                harness.command_pool(),
                &solid_rgba8(255 - val, val, 64, 255),
            )
            .expect("round upload t1");
        let s = pool
            .create_sampler(BindlessSamplerDesc::nearest_clamp())
            .expect("round sampler");
        let w = pool
            .create_storage_buffer_from_slice(&[[1.0_f32, 1.0, 1.0, 1.0]])
            .expect("round weights");
        let o = pool
            .create_storage_buffer(std::mem::size_of::<[f32; 4]>() as u64, None)
            .expect("round output");
        let m = pool
            .upload_material(&CustomStylizedMaterial {
                tex_a: t0,
                tex_b: t1,
                sampler: s,
                blend_factor: 0.5,
                tint: [1.0, 1.0, 1.0, 1.0],
            })
            .expect("round material");

        assert!(t0.raw() < 8, "texture slot not reused: {}", t0.raw());
        assert!(t1.raw() < 8, "texture slot not reused: {}", t1.raw());
        assert!(s.raw() < 4, "sampler slot not reused: {}", s.raw());
        assert!(w.raw() < 8, "buffer slot not reused: {}", w.raw());
        assert!(m.raw() < 4, "material slot not reused: {}", m.raw());

        harness.dispatch_and_wait(
            &pool,
            BindlessPushConstants {
                material_handle: m,
                material_stride_words: pool.material_slot_bytes() / 4,
                weights_buffer_handle: w,
                output_buffer_handle: o,
            },
            1,
        );

        let res_bytes = pool
            .read_storage_buffer(o, std::mem::size_of::<[f32; 4]>())
            .expect("read round output");
        let res: &[f32; 4] = bytemuck::from_bytes(&res_bytes);
        assert!((res[0] - 0.5).abs() < 0.02, "round {round} got {res:?}");
        assert!((res[1] - 0.5).abs() < 0.02, "round {round} got {res:?}");

        pool.destroy_texture(t0).expect("retire round t0");
        pool.destroy_texture(t1).expect("retire round t1");
        pool.destroy_sampler(s).expect("retire round s");
        pool.destroy_storage_buffer(w).expect("retire round w");
        pool.destroy_storage_buffer(o).expect("retire round o");
        pool.destroy_material(m).expect("retire round m");

        let _ = pool.advance_generation();
        if let Some(done_gen) = prev_submitted_gen {
            let reclaimed = pool.reclaim(done_gen).expect("reclaim round gen");
            assert_eq!(reclaimed.total(), 6);
        }
        prev_submitted_gen = Some(frame_gen);
    }

    if let Some(last_gen) = prev_submitted_gen {
        let reclaimed = pool.reclaim(last_gen).expect("reclaim final gen");
        assert_eq!(reclaimed.total(), 6);
    }
    assert_eq!(pool.stats().total_live(), 0);
    assert_eq!(pool.stats().total_pending_retire(), 0);

    pool.destroy();
    let final_stats = pool.stats();
    assert_eq!(final_stats.total_live(), 0);
    assert_eq!(final_stats.total_pending_retire(), 0);
    assert_eq!(final_stats.vram_bytes, 0);
    drop(pool);

    harness.destroy_device_and_assert_clean();
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn create_test_cubemap_rgba16f(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    mip0_rgba: [f32; 4],
    mip1_rgba: [f32; 4],
) -> GpuImage {
    let gpu_img = GpuImage::new(
        ctx,
        ImageDesc {
            width: 2,
            height: 2,
            mip_levels: 2,
            array_layers: 6,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            view_type: vk::ImageViewType::CUBE,
            flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create test cubemap GpuImage");

    let px_bytes = |rgba: [f32; 4]| -> [u8; 8] {
        let mut out = [0_u8; 8];
        for (i, c) in rgba.iter().enumerate() {
            out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16_bits(*c).to_le_bytes());
        }
        out
    };
    let p0 = px_bytes(mip0_rgba);
    let p1 = px_bytes(mip1_rgba);
    let mut staging_bytes = Vec::with_capacity(192 + 48);
    for _ in 0..(6 * 4) {
        staging_bytes.extend_from_slice(&p0);
    }
    let mip1_offset = staging_bytes.len() as u64;
    for _ in 0..6 {
        staging_bytes.extend_from_slice(&p1);
    }

    let mut staging = GpuBuffer::new(
        ctx,
        staging_bytes.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create cubemap staging buffer");
    staging
        .write_bytes(&ctx.device, &staging_bytes)
        .expect("write cubemap staging bytes");

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: gpu_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::NONE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                mip_levels: 2,
                array_layers: 6,
            },
        );
        let regions = [
            vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 6,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: 2,
                    height: 2,
                    depth: 1,
                },
            },
            vk::BufferImageCopy {
                buffer_offset: mip1_offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            },
        ];
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                gpu_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: gpu_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                mip_levels: 2,
                array_layers: 6,
            },
        );
        Ok(())
    })
    .expect("upload test cubemap");

    staging.destroy(&ctx.device);
    gpu_img
}

#[test]
fn bindless_e2e_cubemap_sampling_replace_and_two_phase_reclaim_with_validation_layer() {
    let config = BindlessPoolConfig {
        max_textures: 64,
        max_textures_3d: 16,
        max_storage_images_2d: 16,
        max_storage_images_3d: 8,
        max_cubemaps: 16,
        max_samplers: 16,
        max_storage_buffers: 32,
        max_materials: 64,
        material_slot_bytes: 256,
    };
    let (harness, mut pool) = BindlessValidationHarness::new_with_shader(
        BINDLESS_CUBE_E2E_COMP_SPV,
        std::mem::size_of::<CubeSamplePushConstants>() as u32,
        |ctx| VulkanBindlessPool::new(ctx.clone(), config).expect("create VulkanBindlessPool"),
    );

    let mut rg16f_mip0 = Vec::with_capacity(2 * 2 * 4);
    for _ in 0..4 {
        rg16f_mip0.extend_from_slice(&f32_to_f16_bits(0.75).to_le_bytes());
        rg16f_mip0.extend_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
    }
    let mut rg16f_mip1 = Vec::with_capacity(4);
    rg16f_mip1.extend_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
    rg16f_mip1.extend_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
    let rg16f_tex = pool
        .upload_texture_2d(
            harness.command_pool(),
            &BindlessTextureUploadDesc {
                width: 2,
                height: 2,
                format: vk::Format::R16G16_SFLOAT,
                mip_data: &[&rg16f_mip0, &rg16f_mip1],
            },
        )
        .expect("upload multi-mip R16G16_SFLOAT texture");
    assert!(pool.is_texture_valid(rg16f_tex));

    let mut rgba16f_mip0 = Vec::with_capacity(2 * 2 * 8);
    for _ in 0..4 {
        for c in [0.25_f32, 0.5, 0.75, 1.0] {
            rgba16f_mip0.extend_from_slice(&f32_to_f16_bits(c).to_le_bytes());
        }
    }
    let rgba16f_tex = pool
        .upload_texture_2d(
            harness.command_pool(),
            &BindlessTextureUploadDesc {
                width: 2,
                height: 2,
                format: vk::Format::R16G16B16A16_SFLOAT,
                mip_data: &[&rgba16f_mip0],
            },
        )
        .expect("upload R16G16B16A16_SFLOAT texture");
    assert!(pool.is_texture_valid(rgba16f_tex));

    let sampler = pool
        .create_sampler(BindlessSamplerDesc {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            min_lod: 0.0,
            max_lod: 8.0,
            max_anisotropy: Some(8.0),
        })
        .expect("create mipmapped sampler");

    let output_buf = pool
        .create_storage_buffer((std::mem::size_of::<[f32; 4]>() * 2) as u64, None)
        .expect("create output SSBO");

    let cube_a_img = create_test_cubemap_rgba16f(
        harness.ctx(),
        harness.command_pool(),
        [1.0, 0.25, 0.0, 1.0],
        [0.0, 0.5, 1.0, 1.0],
    );
    let cube_b_img = create_test_cubemap_rgba16f(
        harness.ctx(),
        harness.command_pool(),
        [0.25, 1.0, 0.5, 1.0],
        [0.75, 0.0, 0.75, 1.0],
    );

    let cube_a_handle = pool
        .register_external_cubemap(cube_a_img.view)
        .expect("register external cubemap A");
    assert!(pool.is_cubemap_valid(cube_a_handle));

    let check_trait: &dyn BindlessResourcePool = &pool;
    assert!(check_trait.is_cubemap_valid(cube_a_handle));

    harness.dispatch_bytes_and_wait(
        &pool,
        bytemuck::bytes_of(&CubeSamplePushConstants {
            cubemap_handle: cube_a_handle,
            texture2d_handle: rg16f_tex,
            sampler_handle: sampler,
            output_buffer_handle: output_buf,
            dir: [1.0, 0.0, 0.0],
            lod: 0.0,
        }),
        2,
    );
    let out0_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO mip0");
    let out0: &[[f32; 4]] = bytemuck::cast_slice(&out0_bytes);
    assert!(
        (out0[0][0] - 1.0).abs() < 0.02,
        "cube A mip0 got {:?}",
        out0[0]
    );
    assert!(
        (out0[0][1] - 0.25).abs() < 0.02,
        "cube A mip0 got {:?}",
        out0[0]
    );
    assert!(out0[0][2].abs() < 0.02, "cube A mip0 got {:?}", out0[0]);
    assert!(
        (out0[1][0] - 0.75).abs() < 0.02,
        "rg16f mip0 got {:?}",
        out0[1]
    );
    assert!(
        (out0[1][1] - 0.25).abs() < 0.02,
        "rg16f mip0 got {:?}",
        out0[1]
    );

    harness.dispatch_bytes_and_wait(
        &pool,
        bytemuck::bytes_of(&CubeSamplePushConstants {
            cubemap_handle: cube_a_handle,
            texture2d_handle: rg16f_tex,
            sampler_handle: sampler,
            output_buffer_handle: output_buf,
            dir: [0.0, 1.0, 0.0],
            lod: 1.0,
        }),
        2,
    );
    let out1_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO mip1");
    let out1: &[[f32; 4]] = bytemuck::cast_slice(&out1_bytes);
    assert!(out1[0][0].abs() < 0.02, "cube A mip1 got {:?}", out1[0]);
    assert!(
        (out1[0][1] - 0.5).abs() < 0.02,
        "cube A mip1 got {:?}",
        out1[0]
    );
    assert!(
        (out1[0][2] - 1.0).abs() < 0.02,
        "cube A mip1 got {:?}",
        out1[0]
    );
    assert!(
        (out1[1][0] - 0.5).abs() < 0.02,
        "rg16f mip1 got {:?}",
        out1[1]
    );
    assert!(
        (out1[1][1] - 1.0).abs() < 0.02,
        "rg16f mip1 got {:?}",
        out1[1]
    );

    let gen0 = pool.current_generation();
    let cube_b_handle = pool
        .replace_cubemap(cube_a_handle, cube_b_img.view)
        .expect("replace cubemap A with B");
    assert!(!pool.is_cubemap_valid(cube_a_handle));
    assert!(pool.is_cubemap_valid(cube_b_handle));
    assert_ne!(
        cube_a_handle, cube_b_handle,
        "replace_cubemap must allocate a fresh slot while old slot cools down"
    );
    pool.defer_destroy_image(cube_a_img)
        .expect("defer destroy cube A image");

    harness.dispatch_bytes_and_wait(
        &pool,
        bytemuck::bytes_of(&CubeSamplePushConstants {
            cubemap_handle: cube_b_handle,
            texture2d_handle: rgba16f_tex,
            sampler_handle: sampler,
            output_buffer_handle: output_buf,
            dir: [0.0, 0.0, -1.0],
            lod: 0.0,
        }),
        2,
    );
    let out_b_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO cube B");
    let out_b: &[[f32; 4]] = bytemuck::cast_slice(&out_b_bytes);
    assert!(
        (out_b[0][0] - 0.25).abs() < 0.02,
        "cube B got {:?}",
        out_b[0]
    );
    assert!(
        (out_b[0][1] - 1.0).abs() < 0.02,
        "cube B got {:?}",
        out_b[0]
    );
    assert!(
        (out_b[0][2] - 0.5).abs() < 0.02,
        "cube B got {:?}",
        out_b[0]
    );
    assert!(
        (out_b[1][0] - 0.25).abs() < 0.02,
        "rgba16f got {:?}",
        out_b[1]
    );
    assert!(
        (out_b[1][1] - 0.5).abs() < 0.02,
        "rgba16f got {:?}",
        out_b[1]
    );
    assert!(
        (out_b[1][2] - 0.75).abs() < 0.02,
        "rgba16f got {:?}",
        out_b[1]
    );

    let _ = pool.advance_generation();
    let reclaimed0 = pool.reclaim(gen0).expect("reclaim gen0");
    assert_eq!(reclaimed0.cubemaps_reclaimed, 1);
    assert_eq!(reclaimed0.deferred_resources_reclaimed, 1);

    let ext_2d_img = GpuImage::new(
        harness.ctx(),
        ImageDesc {
            width: 2,
            height: 2,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create external 2D image");
    let ext_2d_handle = pool
        .register_external_texture_2d(ext_2d_img.view)
        .expect("register external 2D texture");
    assert!(pool.is_texture_valid(ext_2d_handle));

    let gen1 = pool.current_generation();
    pool.unregister_texture_2d(ext_2d_handle)
        .expect("unregister external 2D texture");
    pool.defer_destroy_image(ext_2d_img)
        .expect("defer destroy external 2D image");
    pool.unregister_cubemap(cube_b_handle)
        .expect("unregister cubemap B");
    pool.defer_destroy_image(cube_b_img)
        .expect("defer destroy cube B image");
    pool.destroy_texture(rg16f_tex).expect("retire rg16f_tex");
    pool.destroy_texture(rgba16f_tex)
        .expect("retire rgba16f_tex");
    pool.destroy_sampler(sampler).expect("retire sampler");
    pool.destroy_storage_buffer(output_buf)
        .expect("retire output_buf");

    let _ = pool.advance_generation();
    let reclaimed1 = pool.reclaim(gen1).expect("reclaim gen1");
    assert_eq!(reclaimed1.textures_reclaimed, 3);
    assert_eq!(reclaimed1.cubemaps_reclaimed, 1);
    assert_eq!(reclaimed1.samplers_reclaimed, 1);
    assert_eq!(reclaimed1.storage_buffers_reclaimed, 1);
    assert_eq!(reclaimed1.deferred_resources_reclaimed, 2);

    assert_eq!(pool.stats().total_live(), 0);
    assert_eq!(pool.stats().total_pending_retire(), 0);

    pool.destroy();
    drop(pool);
    harness.destroy_device_and_assert_clean();
}
