use ash::vk;
use glam::{Mat4, Quat, Vec3};
use unbound_3d_core::{
    CameraProjection, CameraState, MeshData, MeshletBuildConfig, PbrMaterial, PbrVertex, Submesh,
    build_meshlets,
};
use unbound_3d_pipelines::passes::hiz_occlusion_cull::DrawIndexedIndirectCommand;
use unbound_3d_pipelines::passes::main_pbr_mdi::{
    BindlessPbrFrameGlobalsGpu, BindlessPbrMaterialGpu, INVALID_MAIN_PBR_MDI_HANDLE,
};
use unbound_3d_pipelines::passes::visibility_buffer::{
    ClusterCullPart, GpuClusterCullCounters, GpuClusterCullParams, GpuClusterCullTask,
    GpuVisibleClusterMeta, VisibilityBufferBindings, VisibilityBufferConfig, VisibilityBufferPart,
    extract_frustum_planes_from_view_proj, pack_meshlet_draw_indices, unpack_visbuf_id,
};
use unbound_3d_render::math::camera_view_proj;
use unbound_3d_render::vk_helpers::{GpuBuffer, GpuImage, ImageDesc, submit_one_time};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessSamplerDesc, BindlessTextureHandle, DeviceContext, GpuInstanceData,
    VulkanBindlessPool,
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

fn make_subdivided_quad_mesh(grid: u32, half_size: f32) -> MeshData {
    let stride = grid + 1;
    let mut vertices = Vec::with_capacity((stride * stride) as usize);
    for y in 0..=grid {
        let fy = (y as f32) / (grid as f32);
        let py = -half_size + fy * (2.0 * half_size);
        for x in 0..=grid {
            let fx = (x as f32) / (grid as f32);
            let px = -half_size + fx * (2.0 * half_size);
            vertices.push(PbrVertex {
                position: [px, py, 0.0],
                normal: [0.0, 0.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: [fx, 1.0 - fy],
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            });
        }
    }
    let mut indices = Vec::with_capacity((grid * grid * 6) as usize);
    for y in 0..grid {
        for x in 0..grid {
            let i0 = y * stride + x;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i3, i0, i3, i2]);
        }
    }
    let idx_len = indices.len() as u32;
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, idx_len, 0)],
        vec![PbrMaterial::default()],
    )
}

fn make_instance(translation: Vec3, rotation: Quat, scale: Vec3) -> GpuInstanceData {
    let model = Mat4::from_scale_rotation_translation(scale, rotation, translation);
    let cols = model.to_cols_array_2d();
    GpuInstanceData {
        model_col0: cols[0],
        model_col1: cols[1],
        model_col2: cols[2],
        model_col3: cols[3],
        color_tint: [1.0, 1.0, 1.0, 1.0],
        material_params: [0.0, 0.5, 0.0, 1.0],
    }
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
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(gpu_image.image)
            .subresource_range(subresource);
        let dep_read =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_read));
        // SAFETY: transitioning texture to SHADER_READ_ONLY_OPTIMAL for compute sampling.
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

#[test]
fn visibility_buffer_cluster_cull_and_bindless_deferred_shade_zero_vvl_lavapipe() {
    let config = VvlHarnessConfig::new("unbound-3d-r8-w1c-visibility-buffer")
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

    let mesh = make_subdivided_quad_mesh(4, 0.75);
    let meshlet_cfg = MeshletBuildConfig::new(16, 8).expect("valid meshlet config");
    let meshlet_out = build_meshlets(&mesh, meshlet_cfg).expect("build_meshlets");
    let cluster_count = meshlet_out.meshlet_count() as u32;
    assert!(
        cluster_count >= 4,
        "expected subdivided quad to split into multiple meshlets, got {cluster_count}"
    );
    let cluster_indices =
        pack_meshlet_draw_indices(&meshlet_out).expect("pack_meshlet_draw_indices");
    assert_eq!(cluster_indices.len(), meshlet_out.triangle_count() * 3);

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

    let instances = [
        make_instance(Vec3::new(-1.35, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        make_instance(Vec3::new(1.35, 0.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        make_instance(Vec3::new(200.0, 150.0, 0.0), Quat::IDENTITY, Vec3::ONE),
        make_instance(
            Vec3::new(0.0, 0.0, 0.0),
            Quat::from_rotation_y(core::f32::consts::PI),
            Vec3::ONE,
        ),
    ];

    let mut tasks = Vec::with_capacity((cluster_count as usize) * instances.len());
    for (inst_id, mat_slot) in [(0_u32, 0_u32), (1, 1), (2, 0), (3, 0)] {
        for cluster_id in 0..cluster_count {
            tasks.push(GpuClusterCullTask {
                instance_id: inst_id,
                cluster_id,
                material_slot: mat_slot,
                flags: 0,
            });
        }
    }
    let task_count = tasks.len() as u32;

    let meshlets_buf = pool
        .create_storage_buffer_from_slice(&meshlet_out.meshlets)
        .expect("meshlets_buf");
    let bounds_buf = pool
        .create_storage_buffer_from_slice(&meshlet_out.bounds)
        .expect("bounds_buf");
    let tasks_buf = pool
        .create_storage_buffer_from_slice(&tasks)
        .expect("tasks_buf");

    let cull_params = GpuClusterCullParams {
        frustum_planes: extract_frustum_planes_from_view_proj(vp),
        camera_position_and_pad: [cam.position[0], cam.position[1], cam.position[2], 0.0],
        task_count,
        max_draw_commands: task_count,
        enable_frustum_cull: 1,
        enable_backface_cull: 1,
        meshlet_vertex_offset: 0,
        meshlet_index_offset: 0,
        _pad0: 0,
        _pad1: 0,
    };
    let cull_params_buf = pool
        .create_storage_buffer_from_slice(&[cull_params])
        .expect("cull_params_buf");

    let indirect_cmds_size =
        u64::from(task_count) * (core::mem::size_of::<DrawIndexedIndirectCommand>() as u64);
    let indirect_cmds_buf = pool
        .create_storage_buffer(indirect_cmds_size, None)
        .expect("indirect_cmds_buf");
    pool.update_storage_buffer(indirect_cmds_buf, &vec![0_u8; indirect_cmds_size as usize])
        .expect("zero indirect_cmds_buf");

    let counters_buf = pool
        .create_storage_buffer_from_slice(&[GpuClusterCullCounters::default()])
        .expect("counters_buf");

    let visible_clusters_size =
        u64::from(task_count) * (core::mem::size_of::<GpuVisibleClusterMeta>() as u64);
    let visible_clusters_buf = pool
        .create_storage_buffer(visible_clusters_size, None)
        .expect("visible_clusters_buf");
    pool.update_storage_buffer(
        visible_clusters_buf,
        &vec![0_u8; visible_clusters_size as usize],
    )
    .expect("zero visible_clusters_buf");

    let vertices_buf = pool
        .create_storage_buffer_from_slice(&mesh.vertices)
        .expect("vertices_buf");
    let cluster_indices_buf = pool
        .create_storage_buffer_from_slice(&cluster_indices)
        .expect("cluster_indices_buf");
    let instance_data_buf = pool
        .create_storage_buffer_from_slice(&instances)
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
            visible_clusters_buf.raw(),
            sampler.raw(),
        ],
        counts_and_flags: [materials.len() as u32, instances.len() as u32, 0, 0],
    };
    let frame_globals_buf = pool
        .create_storage_buffer_from_slice(&[frame_globals])
        .expect("frame_globals_buf");

    let vertex_bytes = bytemuck::cast_slice(&mesh.vertices);
    let mut vbo = GpuBuffer::new(
        &ctx,
        vertex_bytes.len() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create vbo");
    vbo.write_bytes(&ctx.device, vertex_bytes)
        .expect("write vbo");

    let index_bytes = bytemuck::cast_slice(&cluster_indices);
    let mut ibo = GpuBuffer::new(
        &ctx,
        index_bytes.len() as u64,
        vk::BufferUsageFlags::INDEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create ibo");
    ibo.write_bytes(&ctx.device, index_bytes)
        .expect("write ibo");

    let visbuf_cfg = VisibilityBufferConfig::standard(width, height);
    let mut visbuf_part =
        VisibilityBufferPart::create(&ctx, &mut pool, visbuf_cfg).expect("VisibilityBufferPart");

    let bindings = VisibilityBufferBindings {
        meshlets_buf,
        bounds_buf,
        tasks_buf,
        cull_params_buf,
        indirect_cmds_buf,
        counters_buf,
        visible_clusters_buf,
        vertices_buf,
        cluster_indices_buf,
        instance_data_buf,
        frame_globals_buf,
        material_buf,
        task_count,
        max_draw_commands: task_count,
        material_count: materials.len() as u32,
        default_material_slot: 0,
    };

    let visbuf_readback_bytes = u64::from(width) * u64::from(height) * 8;
    let mut visbuf_readback = GpuBuffer::new(
        &ctx,
        visbuf_readback_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("visbuf_readback");

    let hdr_readback_bytes = u64::from(width) * u64::from(height) * 8;
    let mut hdr_readback = GpuBuffer::new(
        &ctx,
        hdr_readback_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("hdr_readback");

    let counters_readback_bytes = core::mem::size_of::<GpuClusterCullCounters>() as u64;
    let mut counters_readback = GpuBuffer::new(
        &ctx,
        counters_readback_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("counters_readback");

    let counters_vk = pool.storage_buffer_vk(counters_buf).expect("counters vk");

    submit_one_time(&ctx, command_pool, |cmd| {
        visbuf_part.record_full_pipeline(&ctx.device, cmd, &pool, &bindings, ibo.buffer)?;

        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_src = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(visbuf_part.outputs().visbuf_image.image)
                .subresource_range(color_range),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(visbuf_part.outputs().hdr_image.image)
                .subresource_range(color_range),
        ];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&to_src);
        // SAFETY: transitioning visbuf and HDR images to TRANSFER_SRC_OPTIMAL for readback.
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep) };

        let img_region = vk::BufferImageCopy {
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
        let buf_region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: counters_readback_bytes,
        };
        // SAFETY: copying visbuf, HDR, and counters to host-visible readback buffers.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                visbuf_part.outputs().visbuf_image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                visbuf_readback.buffer,
                std::slice::from_ref(&img_region),
            );
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                visbuf_part.outputs().hdr_image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                hdr_readback.buffer,
                std::slice::from_ref(&img_region),
            );
            ctx.device.cmd_copy_buffer(
                cmd,
                counters_vk,
                counters_readback.buffer,
                std::slice::from_ref(&buf_region),
            );
        }
        Ok(())
    })
    .expect("execute cluster_cull -> visbuf_write -> visbuf_shade on Lavapipe");

    let counters_bytes = counters_readback
        .read_bytes(&ctx.device, counters_readback_bytes as usize)
        .expect("readback counters");
    let gpu_counters: GpuClusterCullCounters = *bytemuck::from_bytes(&counters_bytes);
    assert_eq!(
        gpu_counters.draw_count,
        cluster_count * 2,
        "only the 2 visible front-facing instances should survive culling: {gpu_counters:?}"
    );
    assert_eq!(
        gpu_counters.frustum_culled_count, cluster_count,
        "out-of-frustum instance clusters must be frustum-culled: {gpu_counters:?}"
    );
    assert_eq!(
        gpu_counters.backface_culled_count, cluster_count,
        "back-facing instance clusters must be normal-cone culled: {gpu_counters:?}"
    );
    assert_eq!(gpu_counters.overflow_count, 0);

    let visbuf_bytes = visbuf_readback
        .read_bytes(&ctx.device, visbuf_readback_bytes as usize)
        .expect("readback visbuf");
    let visbuf_u32: &[u32] = bytemuck::cast_slice(&visbuf_bytes);
    let sample_visbuf = |x: u32, y: u32| -> [u32; 2] {
        let idx = ((y * width + x) as usize) * 2;
        [visbuf_u32[idx], visbuf_u32[idx + 1]]
    };

    let mid_y = height / 2;
    let left_x = width / 4 + 10;
    let center_x = width / 2;
    let right_x = width * 3 / 4 - 10;

    let left_raw = sample_visbuf(left_x, mid_y);
    let center_raw = sample_visbuf(center_x, mid_y);
    let right_raw = sample_visbuf(right_x, mid_y);

    assert_ne!(
        left_raw[0], 0,
        "left visible pixel must have non-zero R32G32_UINT visbuf ID"
    );
    assert_ne!(
        right_raw[0], 0,
        "right visible pixel must have non-zero R32G32_UINT visbuf ID"
    );
    assert_eq!(
        center_raw,
        [0, 0],
        "center pixel (where back-facing instance was culled) must remain empty"
    );

    let left_id = unpack_visbuf_id(left_raw).expect("decode left visbuf ID");
    let right_id = unpack_visbuf_id(right_raw).expect("decode right visbuf ID");
    assert_eq!(left_id.instance_id, 0);
    assert_eq!(left_id.material_slot, 0);
    assert!(left_id.cluster_id < cluster_count);
    assert_eq!(right_id.instance_id, 1);
    assert_eq!(right_id.material_slot, 1);
    assert!(right_id.cluster_id < cluster_count);

    let hdr_bytes = hdr_readback
        .read_bytes(&ctx.device, hdr_readback_bytes as usize)
        .expect("readback hdr");
    let hdr_u16: &[u16] = bytemuck::cast_slice(&hdr_bytes);
    let sample_hdr = |x: u32, y: u32| -> [f32; 4] {
        let idx = ((y * width + x) as usize) * 4;
        [
            f16_to_f32(hdr_u16[idx]),
            f16_to_f32(hdr_u16[idx + 1]),
            f16_to_f32(hdr_u16[idx + 2]),
            f16_to_f32(hdr_u16[idx + 3]),
        ]
    };

    let left_px = sample_hdr(left_x, mid_y);
    let center_px = sample_hdr(center_x, mid_y);
    let right_px = sample_hdr(right_x, mid_y);

    for px in [left_px, center_px, right_px] {
        assert!(
            px.iter().all(|v| v.is_finite()),
            "shaded HDR pixel must be finite: {px:?}"
        );
    }
    assert!(
        center_px[0] < 0.01 && center_px[1] < 0.01 && center_px[2] < 0.01,
        "empty center pixel must stay clear color, got {center_px:?}"
    );
    assert!(
        left_px[0] > 0.25 && left_px[0] > left_px[2] * 2.5,
        "left instance (material 0, red bindless texture) must be red-dominant, got {left_px:?}"
    );
    assert!(
        right_px[2] > 0.25 && right_px[2] > right_px[0] * 2.5,
        "right instance (material 1, blue bindless texture + emissive) must be blue-dominant, got {right_px:?}"
    );
    let l1_diff = (left_px[0] - right_px[0]).abs()
        + (left_px[1] - right_px[1]).abs()
        + (left_px[2] - right_px[2]).abs();
    assert!(
        l1_diff > 0.5,
        "bindless deferred visbuf shading must distinguish materials (l1_diff={l1_diff:.4}, left={left_px:?}, right={right_px:?})"
    );

    // SAFETY: waiting for device idle before destroying Vulkan resources.
    unsafe {
        let _ = ctx.device.device_wait_idle();
    }
    visbuf_part.destroy(&ctx.device, &mut pool);
    counters_readback.destroy(&ctx.device);
    hdr_readback.destroy(&ctx.device);
    visbuf_readback.destroy(&ctx.device);
    ibo.destroy(&ctx.device);
    vbo.destroy(&ctx.device);
    let _ = pool.unregister_texture_2d(red_tex);
    let _ = pool.unregister_texture_2d(blue_tex);
    red_img.destroy(&ctx.device);
    blue_img.destroy(&ctx.device);
    let _ = pool.destroy_sampler(sampler);
    for h in [
        meshlets_buf,
        bounds_buf,
        tasks_buf,
        cull_params_buf,
        indirect_cmds_buf,
        counters_buf,
        visible_clusters_buf,
        vertices_buf,
        cluster_indices_buf,
        instance_data_buf,
        frame_globals_buf,
        material_buf,
    ] {
        let _ = pool.destroy_storage_buffer(h);
    }
    pool.destroy();

    harness.assert_zero_vvl_errors(
        "visibility_buffer_cluster_cull_and_bindless_deferred_shade_zero_vvl_lavapipe",
    );
    let _ = harness.destroy_device_and_assert_clean();
}

#[test]
fn visibility_buffer_with_shared_pipeline_cache_zero_vvl_lavapipe() {
    let config = VvlHarnessConfig::new("unbound-3d-r8-fix3-visbuf-pipeline-cache")
        .with_draw_indirect_count(true)
        .with_multi_draw_indirect(true)
        .with_shader_draw_parameters(true);
    let Some(harness) = VvlLavapipeHarness::try_new(config) else {
        return;
    };
    let ctx = harness.device_context().clone();
    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool");

    let cache_info = vk::PipelineCacheCreateInfo::default();
    // SAFETY: cache_info is a valid empty PipelineCacheCreateInfo on ctx.device.
    let pipeline_cache = unsafe {
        ctx.device
            .create_pipeline_cache(&cache_info, None)
            .expect("create shared pipeline cache")
    };

    let mut cull_part =
        ClusterCullPart::with_pipeline_cache(&ctx, pool.descriptor_set_layout(), pipeline_cache)
            .expect("create ClusterCullPart with shared pipeline cache");
    let mut visbuf_part = VisibilityBufferPart::with_pipeline_cache(
        &ctx,
        &mut pool,
        VisibilityBufferConfig::standard(32, 32),
        pipeline_cache,
    )
    .expect("create VisibilityBufferPart with shared pipeline cache");

    // SAFETY: pipeline_cache is a valid VkPipelineCache created on ctx.device.
    let cache_data = unsafe {
        ctx.device
            .get_pipeline_cache_data(pipeline_cache)
            .expect("query shared pipeline cache data")
    };
    assert!(
        !cache_data.is_empty(),
        "shared pipeline cache should contain serialized header/entries"
    );

    visbuf_part.destroy(&ctx.device, &mut pool);
    cull_part.destroy(&ctx.device);
    // SAFETY: all pipelines created with pipeline_cache have been destroyed.
    unsafe {
        ctx.device.destroy_pipeline_cache(pipeline_cache, None);
    }
    pool.destroy();

    harness.assert_zero_vvl_errors(
        "visibility_buffer_with_shared_pipeline_cache_zero_vvl_lavapipe",
    );
    let _ = harness.destroy_device_and_assert_clean();
}
