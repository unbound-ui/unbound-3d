use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::{CameraProjection, CameraState, MeshData, PbrMaterial, PbrVertex, Submesh};
use unbound_3d_pipelines::passes::hiz_occlusion_cull::{
    DrawIndexedIndirectCommand, GpuCullInstance, GpuHiZCullBucket, GpuMdiBatchCounters,
    GpuMdiVisibleInstanceMeta, GpuMeshDrawTemplate, HiZCullInstanceInput, HiZOcclusionCullConfig,
    HiZOcclusionCullPart, INVALID_HIZ_CULL_HANDLE, MdiCompactionBufferSet, MdiCompactionParamsGpu,
    build_mdi_compaction_plan,
};
use unbound_3d_pipelines::passes::main_pbr_mdi::{
    BindlessPbrFrameGlobalsGpu, BindlessPbrMaterialGpu, INVALID_MAIN_PBR_MDI_HANDLE,
    MainPbrMdiBindings, MainPbrMdiConfig, MainPbrMdiPart, MainPbrMdiTarget,
};
use unbound_3d_render::math::camera_view_proj;
use unbound_3d_render::vk_helpers::{GpuBuffer, GpuImage, ImageDesc, submit_one_time};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessSamplerDesc, BindlessTextureHandle, CanvasDesc, CanvasDimension,
    CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage, DeviceContext, GpuInstanceData,
    GpuMesh, MeshDrawBinding, MeshId, PassCommand, PassExecutionStats, RenderGraphExecutor,
    ShaderPipelineCache, ShaderPipelineDesc, ShaderPipelineHandle, SimpleDrawResourceTable,
    StrategyFramePlan, VulkanBindlessPool, record_draw_primitive,
};

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            (sign << 31) | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

fn make_unit_cube_mesh() -> MeshData {
    type CubeFace = ([f32; 3], [f32; 4], [[f32; 3]; 4]);
    let faces: [CubeFace; 6] = [
        (
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [-1.0, 0.0, 0.0, 1.0],
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, tangent, corners) in faces {
        let base = vertices.len() as u32;
        for (i, pos) in corners.into_iter().enumerate() {
            vertices.push(PbrVertex {
                position: pos,
                normal,
                tangent,
                uv0: uvs[i],
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, 36, 0)],
        vec![PbrMaterial::default()],
    )
}

fn make_cull_instance(
    center: Vec3,
    half_extents: Vec3,
    mesh_template_id: u32,
    instance_data_idx: u32,
    material_slot: u32,
) -> (GpuInstanceData, GpuCullInstance) {
    let model = Mat4::from_translation(center) * Mat4::from_scale(half_extents * 2.0);
    let cols = model.to_cols_array_2d();
    let gpu_inst = GpuInstanceData {
        model_col0: cols[0],
        model_col1: cols[1],
        model_col2: cols[2],
        model_col3: cols[3],
        color_tint: [1.0, 1.0, 1.0, 1.0],
        material_params: [0.0, 0.5, 0.0, 1.0],
    };
    let aabb_min = center - half_extents;
    let aabb_max = center + half_extents;
    let cull_inst = GpuCullInstance {
        aabb_min: aabb_min.to_array(),
        mesh_template_id,
        aabb_max: aabb_max.to_array(),
        instance_data_idx,
        lod_distances: [0.0; 4],
        cull_flags: 0,
        layer_mask_low32: 1,
        material_slot,
        bucket_idx: 0,
    };
    (gpu_inst, cull_inst)
}

fn create_solid_texture_2d(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    pool: &mut VulkanBindlessPool,
    rgba: [u8; 4],
) -> (GpuImage, BindlessTextureHandle) {
    let width = 2_u32;
    let height = 2_u32;
    let gpu_image = GpuImage::new(
        ctx,
        ImageDesc {
            width,
            height,
            flags: vk::ImageCreateFlags::empty(),
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
        },
    )
    .expect("create solid 2x2 texture");

    let pixels = [
        rgba[0], rgba[1], rgba[2], rgba[3], rgba[0], rgba[1], rgba[2], rgba[3], rgba[0], rgba[1],
        rgba[2], rgba[3], rgba[0], rgba[1], rgba[2], rgba[3],
    ];
    let mut staging = GpuBuffer::new(
        ctx,
        pixels.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create texture staging");
    staging
        .write_bytes(&ctx.device, &pixels)
        .expect("write texture pixels");

    let subresource = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    submit_one_time(ctx, command_pool, |cmd| {
        let to_dst = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(gpu_image.image)
            .subresource_range(subresource);
        let dep_dst =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst));
        // SAFETY: transitioning texture to TRANSFER_DST_OPTIMAL on valid command buffer.
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep_dst) };

        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        };
        // SAFETY: copying 2x2 RGBA8 staging buffer into texture image.
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                gpu_image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&region),
            );
        }

        let to_read = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(gpu_image.image)
            .subresource_range(subresource);
        let dep_read =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_read));
        // SAFETY: transitioning texture to SHADER_READ_ONLY_OPTIMAL for fragment sampling.
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep_read) };
        Ok(())
    })
    .expect("upload solid texture");
    staging.destroy(&ctx.device);

    let handle = pool
        .register_external_texture_2d(gpu_image.view)
        .expect("register external bindless texture");
    (gpu_image, handle)
}

fn readback_storage_buffer(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    src_buf: vk::Buffer,
    size: u64,
) -> Vec<u8> {
    let mut dst = GpuBuffer::new(
        ctx,
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback buffer");
    submit_one_time(ctx, command_pool, |cmd| {
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size,
        };
        // SAFETY: copying GPU storage buffer to host-visible staging buffer.
        unsafe {
            ctx.device
                .cmd_copy_buffer(cmd, src_buf, dst.buffer, std::slice::from_ref(&region));
        }
        Ok(())
    })
    .expect("readback storage buffer");
    let bytes = dst
        .read_bytes(&ctx.device, size as usize)
        .expect("readback bytes");
    dst.destroy(&ctx.device);
    bytes
}

#[test]
fn main_pbr_bindless_mdi_cross_material_single_indirect_count_zero_vvl_lavapipe() {
    let config = VvlHarnessConfig::new("unbound-3d-r7-w1c-main-pbr-mdi")
        .with_draw_indirect_count(true)
        .with_multi_draw_indirect(true)
        .with_shader_draw_parameters(true);
    let Some(harness) = VvlLavapipeHarness::try_new(config) else {
        return;
    };
    let ctx = harness.device_context().clone();
    let command_pool = harness.command_pool();
    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool");

    let sampler = pool
        .create_sampler(BindlessSamplerDesc {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            address_mode_u: vk::SamplerAddressMode::REPEAT,
            address_mode_v: vk::SamplerAddressMode::REPEAT,
            address_mode_w: vk::SamplerAddressMode::REPEAT,
            max_anisotropy: None,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
        })
        .expect("create linear sampler");

    let (mut red_img, red_tex) =
        create_solid_texture_2d(&ctx, command_pool, &mut pool, [240, 24, 24, 255]);
    let (mut blue_img, blue_tex) =
        create_solid_texture_2d(&ctx, command_pool, &mut pool, [24, 48, 240, 255]);

    let width = 128_u32;
    let height = 64_u32;
    let mut gpu_mesh = GpuMesh::upload(&ctx, make_unit_cube_mesh()).expect("upload cube mesh");
    let mesh_id = MeshId::new(1);

    let cam = CameraState {
        position: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 50.0_f32.to_radians(),
        },
    };
    let mut vp = camera_view_proj(&cam, (width as f32) / (height as f32));
    for col in &mut vp {
        col[1] = -col[1];
    }

    let (left_inst, left_cull) =
        make_cull_instance(Vec3::new(-1.35, 0.0, 0.0), Vec3::splat(0.65), 0, 0, 0);
    let (right_inst, right_cull) =
        make_cull_instance(Vec3::new(1.35, 0.0, 0.0), Vec3::splat(0.65), 0, 1, 1);
    let (culled_inst, culled_cull) =
        make_cull_instance(Vec3::new(120.0, 80.0, 0.0), Vec3::splat(0.5), 0, 2, 0);

    let gpu_instances = [left_inst, right_inst, culled_inst];
    let cull_inputs = [
        HiZCullInstanceInput {
            mesh_id,
            pipeline: ShaderPipelineHandle::new(0),
            instance: left_cull,
        },
        HiZCullInstanceInput {
            mesh_id,
            pipeline: ShaderPipelineHandle::new(0),
            instance: right_cull,
        },
        HiZCullInstanceInput {
            mesh_id,
            pipeline: ShaderPipelineHandle::new(0),
            instance: culled_cull,
        },
    ];
    let mdi_plan = build_mdi_compaction_plan(&cull_inputs);
    assert_eq!(
        mdi_plan.batches.len(),
        1,
        "all cross-material instances sharing one mesh must compact into a single MDI batch"
    );

    let instance_count = mdi_plan.instances.len() as u32;
    let batch_count = mdi_plan.batches.len() as u32;
    let templates = [GpuMeshDrawTemplate {
        index_count: 36,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    }];

    let params_buf = pool
        .create_storage_buffer(core::mem::size_of::<MdiCompactionParamsGpu>() as u64, None)
        .expect("params_buf");
    let instances_buf = pool
        .create_storage_buffer(
            (instance_count as u64) * (core::mem::size_of::<GpuCullInstance>() as u64),
            None,
        )
        .expect("instances_buf");
    let templates_buf = pool
        .create_storage_buffer(core::mem::size_of::<GpuMeshDrawTemplate>() as u64, None)
        .expect("templates_buf");
    let buckets_buf = pool
        .create_storage_buffer(
            (batch_count as u64) * (core::mem::size_of::<GpuHiZCullBucket>() as u64),
            None,
        )
        .expect("buckets_buf");
    let indirect_cmds_size = (mdi_plan.total_cmd_capacity as u64)
        * (core::mem::size_of::<DrawIndexedIndirectCommand>() as u64);
    let indirect_cmds_buf = pool
        .create_storage_buffer(indirect_cmds_size, None)
        .expect("indirect_cmds_buf");
    let batch_counters_size =
        (batch_count as u64) * (core::mem::size_of::<GpuMdiBatchCounters>() as u64);
    let batch_counters_buf = pool
        .create_storage_buffer(batch_counters_size, None)
        .expect("batch_counters_buf");
    let visible_meta_size = (mdi_plan.total_cmd_capacity as u64)
        * (core::mem::size_of::<GpuMdiVisibleInstanceMeta>() as u64);
    let visible_meta_buf = pool
        .create_storage_buffer(visible_meta_size, None)
        .expect("visible_meta_buf");
    let instance_data_buf = pool
        .create_storage_buffer_from_slice(&gpu_instances)
        .expect("instance_data_buf");

    let materials = [
        BindlessPbrMaterialGpu::solid([1.0, 1.0, 1.0, 1.0], 0.0, 0.85)
            .with_albedo_texture(red_tex.raw(), sampler.raw()),
        BindlessPbrMaterialGpu::solid([1.0, 1.0, 1.0, 1.0], 0.75, 0.25)
            .with_albedo_texture(blue_tex.raw(), sampler.raw())
            .with_emissive([0.0, 0.12, 0.35], INVALID_MAIN_PBR_MDI_HANDLE),
    ];
    let material_buf = pool
        .create_storage_buffer_from_slice(&materials)
        .expect("material_buf");

    let frame_globals = BindlessPbrFrameGlobalsGpu {
        view_proj: vp,
        camera_pos_exposure: [cam.position[0], cam.position[1], cam.position[2], 1.0],
        sun_dir_intensity: [0.0, 0.25, 0.968, 3.2],
        sun_color_ambient_intensity: [1.0, 1.0, 1.0, 0.35],
        ambient_sky_color: [0.4, 0.45, 0.55, 1.0],
        ambient_ground_color: [0.2, 0.2, 0.2, 0.0],
        buffer_handles: [
            instance_data_buf.raw(),
            material_buf.raw(),
            visible_meta_buf.raw(),
            sampler.raw(),
        ],
        counts_and_flags: [materials.len() as u32, instance_count, 0, 0],
    };
    let frame_globals_buf = pool
        .create_storage_buffer_from_slice(&[frame_globals])
        .expect("frame_globals_buf");

    pool.update_storage_buffer(instances_buf, bytemuck::cast_slice(&mdi_plan.instances))
        .expect("upload instances");
    pool.update_storage_buffer(templates_buf, bytemuck::cast_slice(&templates))
        .expect("upload templates");
    pool.update_storage_buffer(buckets_buf, bytemuck::cast_slice(&mdi_plan.gpu_buckets))
        .expect("upload buckets");
    pool.update_storage_buffer(indirect_cmds_buf, &vec![0_u8; indirect_cmds_size as usize])
        .expect("zero indirect_cmds_buf");
    pool.update_storage_buffer(
        batch_counters_buf,
        &vec![0_u8; batch_counters_size as usize],
    )
    .expect("zero batch_counters_buf");
    pool.update_storage_buffer(visible_meta_buf, &vec![0_u8; visible_meta_size as usize])
        .expect("zero visible_meta_buf");

    let cull_params = MdiCompactionParamsGpu {
        hiz_view_proj: vp,
        frustum_view_proj: vp,
        viewport_width: width,
        viewport_height: height,
        hiz_mip_count: 1,
        instance_count,
        instances_buf_handle: instances_buf.raw(),
        templates_buf_handle: templates_buf.raw(),
        buckets_buf_handle: buckets_buf.raw(),
        indirect_cmds_buf_handle: indirect_cmds_buf.raw(),
        batch_counters_buf_handle: batch_counters_buf.raw(),
        visible_meta_buf_handle: visible_meta_buf.raw(),
        visibility_bitset_buf_handle: INVALID_HIZ_CULL_HANDLE,
        frustum_bitset_buf_handle: INVALID_HIZ_CULL_HANDLE,
        hiz_tex_handle: INVALID_HIZ_CULL_HANDLE,
        hiz_sampler_handle: sampler.raw(),
        history_valid: 0,
        layer_mask_filter: u32::MAX,
        batch_count,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    pool.update_storage_buffer(params_buf, bytemuck::bytes_of(&cull_params))
        .expect("upload cull params");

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

    let mdi_buffers = MdiCompactionBufferSet {
        params_buf,
        instances_buf,
        templates_buf,
        buckets_buf,
        indirect_cmds_buf,
        batch_counters_buf,
        visible_meta_buf: Some(visible_meta_buf),
        visibility_bitset_buf: None,
        frustum_bitset_buf: None,
    };

    let cull_part =
        HiZOcclusionCullPart::new(HiZOcclusionCullConfig::standard()).expect("cull part");
    cull_part
        .attach_mdi_compaction_pass(
            &mut plan,
            "hiz_cull_mdi_compact",
            &mdi_buffers,
            None,
            instance_count,
        )
        .expect("attach mdi cull")
        .expect("enabled mdi cull");

    let mut pbr_cfg = MainPbrMdiConfig::standard();
    pbr_cfg.side_effect = true;
    let pbr_part = MainPbrMdiPart::new(pbr_cfg).expect("pbr mdi part");
    let pbr_bindings = MainPbrMdiBindings {
        mdi: mdi_buffers,
        instance_data_buf,
        frame_globals_buf,
        material_buf,
        material_count: materials.len() as u32,
        default_material_slot: 0,
    };
    let pbr_out = pbr_part
        .attach(
            &mut plan,
            "main_pbr_mdi",
            MainPbrMdiTarget::ClearNewCanvases,
            &pbr_bindings,
            &mdi_plan.batches,
        )
        .expect("attach main_pbr_mdi")
        .expect("enabled main_pbr_mdi");
    plan.validate().expect("validate combined plan");

    let bindless_set_layout = pool.descriptor_set_layout();
    let bindless_set = pool.descriptor_set();
    let mut pipeline_cache = ShaderPipelineCache::new(&ctx.device).expect("ShaderPipelineCache");
    let mut compiled_pipes = Vec::with_capacity(plan.pipelines.len());
    let mut temp_layouts = Vec::with_capacity(plan.pipelines.len());

    for pdesc in &plan.pipelines {
        match pdesc {
            ShaderPipelineDesc::Compute(c) => {
                let pc_range = vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    offset: 0,
                    size: c.push_constant_size,
                };
                let layout_info = vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&bindless_set_layout))
                    .push_constant_ranges(std::slice::from_ref(&pc_range));
                // SAFETY: creating Set-0 Bindless compute pipeline layout on valid device.
                let layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
                    .expect("compute pipeline layout");
                temp_layouts.push(layout);
                compiled_pipes.push(
                    pipeline_cache
                        .get_or_create(&ctx, pdesc, layout)
                        .expect("compute pipeline"),
                );
            }
            ShaderPipelineDesc::Graphics(g) => {
                let pc_range = vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    offset: 0,
                    size: g.push_constant_size,
                };
                let layout_info = vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&bindless_set_layout))
                    .push_constant_ranges(std::slice::from_ref(&pc_range));
                // SAFETY: creating pure Set-0 Bindless graphics pipeline layout on valid device.
                let layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
                    .expect("graphics pipeline layout");
                temp_layouts.push(layout);
                compiled_pipes.push(
                    pipeline_cache
                        .get_or_create(&ctx, pdesc, layout)
                        .expect("graphics pipeline"),
                );
            }
        }
    }

    let all_handles = [
        params_buf,
        instances_buf,
        templates_buf,
        buckets_buf,
        indirect_cmds_buf,
        batch_counters_buf,
        visible_meta_buf,
        instance_data_buf,
        frame_globals_buf,
        material_buf,
    ];
    let mut buffer_bindings = Vec::with_capacity(all_handles.len());
    let mut resolver = SimpleDrawResourceTable::new();
    for h in all_handles {
        let vk_buf = pool.storage_buffer_vk(h).expect("storage buffer vk");
        buffer_bindings.push((h, vk_buf));
        resolver.insert_buffer(h, vk_buf);
    }
    resolver.insert_mesh(
        mesh_id,
        MeshDrawBinding {
            vertex_buffer: Some(gpu_mesh.active_vbo()),
            vertex_buffer_offset: 0,
            index_buffer: Some(gpu_mesh.ibo()),
            index_buffer_offset: 0,
            index_type: vk::IndexType::UINT32,
            index_count: 36,
            first_index: 0,
            vertex_offset: 0,
            vertex_count: 24,
        },
    );

    let color_bytes_len = u64::from(width) * u64::from(height) * 8;
    let mut color_readback = GpuBuffer::new(
        &ctx,
        color_bytes_len,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("color_readback");

    let mut color_image = vk::Image::null();
    let color_canvas_id = pbr_out.color_canvas;
    let mut executor = RenderGraphExecutor::new(ctx.clone());

    submit_one_time(&ctx, command_pool, |cmd| {
        executor.execute_plan_with_buffers(
            cmd,
            &plan,
            width,
            height,
            &[],
            &buffer_bindings,
            |pass_ctx| {
                let pass_desc = plan
                    .passes
                    .iter()
                    .find(|p| p.name == pass_ctx.pass_name)
                    .expect("pass desc");
                if pass_ctx.pass_name == "hiz_cull_mdi_compact" {
                    for pcmd in &pass_desc.commands {
                        if let PassCommand::DispatchCompute(disp) = pcmd {
                            let info = compiled_pipes[disp.pipeline.raw() as usize];
                            // SAFETY: dispatching MDI compaction compute pass.
                            unsafe {
                                pass_ctx.device.cmd_bind_pipeline(
                                    pass_ctx.cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    info.pipeline,
                                );
                                pass_ctx.device.cmd_bind_descriptor_sets(
                                    pass_ctx.cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    info.layout,
                                    0,
                                    &[bindless_set],
                                    &[],
                                );
                                pass_ctx.device.cmd_push_constants(
                                    pass_ctx.cmd,
                                    info.layout,
                                    info.push_constant_stages,
                                    0,
                                    &disp.push_constants,
                                );
                                pass_ctx.device.cmd_dispatch(
                                    pass_ctx.cmd,
                                    disp.group_count[0],
                                    disp.group_count[1],
                                    disp.group_count[2],
                                );
                            }
                        }
                    }
                } else if pass_ctx.pass_name == "main_pbr_mdi" {
                    if let Some(cc) = pass_ctx.canvas(color_canvas_id) {
                        color_image = cc.image;
                    }
                    for pcmd in &pass_desc.commands {
                        if let PassCommand::Draw(dc) = pcmd {
                            let info = compiled_pipes[dc.pipeline.raw() as usize];
                            // SAFETY: binding pure Set-0 Bindless descriptor set for graphics MDI draw.
                            unsafe {
                                pass_ctx.device.cmd_bind_descriptor_sets(
                                    pass_ctx.cmd,
                                    vk::PipelineBindPoint::GRAPHICS,
                                    info.layout,
                                    0,
                                    &[bindless_set],
                                    &[],
                                );
                            }
                            record_draw_primitive(
                                pass_ctx.device,
                                pass_ctx.cmd,
                                &info,
                                &dc.primitive,
                                &dc.push_constants,
                                &resolver,
                            )?;
                        }
                    }
                }
                Ok(PassExecutionStats::default())
            },
        )?;

        assert_ne!(color_image, vk::Image::null());
        let to_src = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(color_image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let dep =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src));
        // SAFETY: transitioning HDR color attachment to TRANSFER_SRC_OPTIMAL for readback.
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep) };

        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        };
        // SAFETY: copying rendered HDR color image to host-visible readback buffer.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                color_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                color_readback.buffer,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    })
    .expect("execute hiz_cull_mdi_compact -> main_pbr_mdi on Lavapipe");

    let raw_bytes = color_readback
        .read_bytes(&ctx.device, color_bytes_len as usize)
        .expect("readback color bytes");
    let raw_u16: &[u16] = bytemuck::cast_slice(&raw_bytes);
    let sample_rgba = |x: u32, y: u32| -> [f32; 4] {
        let idx = ((y * width + x) as usize) * 4;
        [
            f16_to_f32(raw_u16[idx]),
            f16_to_f32(raw_u16[idx + 1]),
            f16_to_f32(raw_u16[idx + 2]),
            f16_to_f32(raw_u16[idx + 3]),
        ]
    };

    let mid_y = height / 2;
    let left_px = sample_rgba(width / 4 + 10, mid_y);
    let center_px = sample_rgba(width / 2, mid_y);
    let right_px = sample_rgba(width * 3 / 4 - 10, mid_y);

    for px in [left_px, center_px, right_px] {
        assert!(
            px.iter().all(|v| v.is_finite()),
            "rendered HDR pixel must be finite: {px:?}"
        );
    }

    assert!(
        center_px[0] < 0.01 && center_px[1] < 0.01 && center_px[2] < 0.01,
        "center gap between cubes should remain background clear color, got {center_px:?}"
    );
    assert!(
        left_px[0] > 0.25 && left_px[0] > left_px[2] * 2.5,
        "left cube (material 0, red bindless texture) must be red-dominant, got {left_px:?}"
    );
    assert!(
        right_px[2] > 0.25 && right_px[2] > right_px[0] * 2.5,
        "right cube (material 1, blue bindless texture + emissive) must be blue-dominant, got {right_px:?}"
    );
    let l1_diff = (left_px[0] - right_px[0]).abs()
        + (left_px[1] - right_px[1]).abs()
        + (left_px[2] - right_px[2]).abs();
    assert!(
        l1_diff > 0.5,
        "cross-material single IndirectCount draw must produce distinct material shading (l1_diff={l1_diff:.4}, left={left_px:?}, right={right_px:?})"
    );

    let counters_bytes = readback_storage_buffer(
        &ctx,
        command_pool,
        pool.storage_buffer_vk(batch_counters_buf)
            .expect("counters vk"),
        batch_counters_size,
    );
    let gpu_counters: &[GpuMdiBatchCounters] = bytemuck::cast_slice(&counters_bytes);
    assert_eq!(gpu_counters[0].draw_count, 2);
    assert_eq!(gpu_counters[0].frustum_passed_count, 2);
    assert_eq!(gpu_counters[0].occluded_count, 0);

    // SAFETY: waiting for device idle before releasing Vulkan resources.
    unsafe {
        let _ = ctx.device.device_wait_idle();
    }
    color_readback.destroy(&ctx.device);
    pipeline_cache.destroy(&ctx.device);
    for layout in temp_layouts {
        // SAFETY: all pipelines referencing layout have been destroyed.
        unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
    }
    executor.destroy();
    let _ = pool.unregister_texture_2d(red_tex);
    let _ = pool.unregister_texture_2d(blue_tex);
    red_img.destroy(&ctx.device);
    blue_img.destroy(&ctx.device);
    let _ = pool.destroy_sampler(sampler);
    for h in all_handles {
        let _ = pool.destroy_storage_buffer(h);
    }
    gpu_mesh.destroy(&ctx.device);
    pool.destroy();

    harness.assert_zero_vvl_errors(
        "main_pbr_bindless_mdi_cross_material_single_indirect_count_zero_vvl_lavapipe",
    );
    let _ = harness.destroy_device_and_assert_clean();
}
