use ash::vk;
use glam::{Mat4, Vec3, Vec4};
use unbound_3d_pipelines::shadow_cascades::vsm::{
    VsmFrameInput, VsmGeometryInput, VsmLocalLightView, VsmPageEntry, VsmPageTableConfig, VsmPart,
};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};

fn build_camera_view_proj(eye: Vec3, target: Vec3, aspect: f32) -> Mat4 {
    let view = glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);
    let mut proj =
        glam::camera::rh::proj::directx::perspective(55.0_f32.to_radians(), aspect, 0.2, 60.0);
    proj.y_axis.y *= -1.0;
    proj * view
}

fn synthesize_ground_depth_f32(
    width: u32,
    height: u32,
    view_proj: Mat4,
    inv_view_proj: Mat4,
    ground_half_extent: f32,
) -> Vec<f32> {
    let mut depth = vec![1.0_f32; (width * height) as usize];
    for y in 0..height {
        let uv_y = (y as f32 + 0.5) / height as f32;
        let ndc_y = uv_y * 2.0 - 1.0;
        for x in 0..width {
            let uv_x = (x as f32 + 0.5) / width as f32;
            let ndc_x = uv_x * 2.0 - 1.0;
            let near_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
            let far_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
            let near_p = near_h.truncate() / near_h.w;
            let far_p = far_h.truncate() / far_h.w;
            let dir = far_p - near_p;
            if dir.y.abs() < 1e-6 {
                continue;
            }
            let t = -near_p.y / dir.y;
            if !(0.0..=1.0).contains(&t) {
                continue;
            }
            let hit = near_p + dir * t;
            if hit.x.abs() <= ground_half_extent && hit.z.abs() <= ground_half_extent {
                let clip = view_proj * Vec4::new(hit.x, hit.y, hit.z, 1.0);
                if clip.w > 1e-6 {
                    let z = clip.z / clip.w;
                    if (0.0..1.0).contains(&z) {
                        depth[(y * width + x) as usize] = z;
                    }
                }
            }
        }
    }
    depth
}

fn upload_depth_image(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    depth_image: &GpuImage,
    first_upload: bool,
    pixels: &[f32],
) {
    let staging = GpuBuffer::new(
        ctx,
        std::mem::size_of_val(pixels) as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create depth staging buffer");
    staging
        .write_bytes(&ctx.device, bytemuck::cast_slice(pixels))
        .expect("write depth staging bytes");

    submit_one_time(ctx, command_pool, |cmd| {
        let (old_layout, src_stage, src_access) = if first_upload {
            (
                vk::ImageLayout::UNDEFINED,
                vk::PipelineStageFlags2::TOP_OF_PIPE,
                vk::AccessFlags2::NONE,
            )
        } else {
            (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::PipelineStageFlags2::COMPUTE_SHADER,
                vk::AccessFlags2::SHADER_SAMPLED_READ,
            )
        };
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: depth_image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage,
                src_access,
                dst_stage: vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                old_layout,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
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
                width: depth_image.width,
                height: depth_image.height,
                depth: 1,
            },
        };
        // SAFETY: depth_image is in TRANSFER_DST_OPTIMAL and staging holds exact pixel data.
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                depth_image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: depth_image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("upload depth image");

    let mut staging = staging;
    staging.destroy(&ctx.device);
}

fn readback_atlas_depth(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    atlas: &GpuImage,
) -> Vec<f32> {
    let pixel_count = (atlas.width as usize) * (atlas.height as usize);
    let byte_len = (pixel_count * std::mem::size_of::<f32>()) as u64;
    let mut readback = GpuBuffer::new(
        ctx,
        byte_len,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create atlas readback buffer");

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: atlas.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width: atlas.width,
                height: atlas.height,
                depth: 1,
            },
        };
        // SAFETY: atlas is in TRANSFER_SRC_OPTIMAL and readback buffer fits all D32_SFLOAT pixels.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                atlas.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: atlas.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("readback atlas depth");

    let bytes = readback
        .read_bytes(&ctx.device, byte_len as usize)
        .expect("read atlas bytes");
    let depths: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
    readback.destroy(&ctx.device);
    depths
}

fn readback_page_table(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    page_table: &GpuImage,
) -> Vec<VsmPageEntry> {
    let elem_count = (page_table.width as usize)
        * (page_table.height as usize)
        * (page_table.array_layers as usize);
    let byte_len = (elem_count * std::mem::size_of::<u32>()) as u64;
    let mut readback = GpuBuffer::new(
        ctx,
        byte_len,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create page table readback buffer");

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: page_table.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE
                    | vk::AccessFlags2::SHADER_STORAGE_READ,
                dst_stage: vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: page_table.array_layers,
            },
        );
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: page_table.array_layers,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width: page_table.width,
                height: page_table.height,
                depth: 1,
            },
        };
        // SAFETY: page_table is in TRANSFER_SRC_OPTIMAL and readback fits all R32_UINT layers.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                page_table.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: page_table.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: page_table.array_layers,
            },
        );
        Ok(())
    })
    .expect("readback page table");

    let bytes = readback
        .read_bytes(&ctx.device, byte_len as usize)
        .expect("read page table bytes");
    let raw: &[u32] = bytemuck::cast_slice(&bytes);
    let entries = raw.iter().copied().map(VsmPageEntry::from_raw).collect();
    readback.destroy(&ctx.device);
    entries
}

#[test]
fn vsm_virtual_page_table_caching_and_dirty_raster_zero_vvl_lavapipe() {
    let harness_cfg = VvlHarnessConfig::new("unbound-3d-r8-w1d-vsm");
    let Some(harness) = VvlLavapipeHarness::try_new(harness_cfg) else {
        return;
    };
    let ctx = harness.device_context().clone();
    let command_pool = harness.command_pool();

    let vsm_cfg = VsmPageTableConfig {
        page_size: 32,
        page_table_dim: 8,
        sun_clipmap_levels: 2,
        max_local_lights: 1,
        physical_pool_pages_x: 8,
        physical_pool_pages_y: 8,
        max_dirty_pages_per_frame: 64,
        clipmap_base_world_extent: 8.0,
        clipmap_depth_range: 64.0,
        reverse_z: false,
    };
    let mut vsm = VsmPart::new(&ctx, vsm_cfg).expect("create VsmPart");

    let depth_w = 64_u32;
    let depth_h = 64_u32;
    let mut depth_image = GpuImage::new(
        &ctx,
        ImageDesc {
            width: depth_w,
            height: depth_h,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R32_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create synthetic main depth image");

    let positions: [[f32; 4]; 8] = [
        [-6.0, 0.0, -6.0, 1.0],
        [6.0, 0.0, -6.0, 1.0],
        [6.0, 0.0, 6.0, 1.0],
        [-6.0, 0.0, 6.0, 1.0],
        [-2.0, 2.0, -2.0, 1.0],
        [2.0, 2.0, -2.0, 1.0],
        [2.0, 2.0, 2.0, 1.0],
        [-2.0, 2.0, 2.0, 1.0],
    ];
    let indices: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
    let models: [[[f32; 4]; 4]; 1] = [Mat4::IDENTITY.to_cols_array_2d()];

    let host_props = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut pos_buf = GpuBuffer::new(
        &ctx,
        std::mem::size_of_val(&positions) as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        host_props,
    )
    .expect("create positions buffer");
    pos_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&positions))
        .expect("upload positions");

    let mut model_buf = GpuBuffer::new(
        &ctx,
        std::mem::size_of_val(&models) as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        host_props,
    )
    .expect("create models buffer");
    model_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&models))
        .expect("upload models");

    let mut idx_buf = GpuBuffer::new(
        &ctx,
        std::mem::size_of_val(&indices) as u64,
        vk::BufferUsageFlags::INDEX_BUFFER,
        host_props,
    )
    .expect("create index buffer");
    idx_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&indices))
        .expect("upload indices");

    let geometry = VsmGeometryInput {
        positions_buffer: pos_buf.buffer,
        positions_size: std::mem::size_of_val(&positions) as u64,
        models_buffer: model_buf.buffer,
        models_size: std::mem::size_of_val(&models) as u64,
        index_buffer: idx_buf.buffer,
        index_count: indices.len() as u32,
        index_type: vk::IndexType::UINT32,
        mesh_instance_count: 1,
    };

    let sun_dir_initial = Vec3::new(0.25, -1.0, 0.2).normalize();
    let sun_focus = Vec3::ZERO;
    let local_spot = VsmLocalLightView::spot_light(
        1,
        2,
        Vec3::new(2.5, 6.0, 2.5),
        Vec3::ZERO,
        75.0_f32.to_radians(),
        (0.5, 30.0),
        false,
    );
    let local_lights = [local_spot];

    let cam1_vp = build_camera_view_proj(Vec3::new(-1.5, 5.0, 5.5), Vec3::new(-1.5, 0.0, 0.0), 1.0);
    let cam1_inv_vp = cam1_vp.inverse();
    let depth1 = synthesize_ground_depth_f32(depth_w, depth_h, cam1_vp, cam1_inv_vp, 3.5);
    upload_depth_image(&ctx, command_pool, &depth_image, true, &depth1);

    let frame1_input = VsmFrameInput {
        camera_inv_view_proj: cam1_inv_vp,
        depth_image_view: depth_image.view,
        depth_width: depth_w,
        depth_height: depth_h,
        sun_direction: sun_dir_initial,
        sun_focus_center: sun_focus,
        local_lights: &local_lights,
        geometry,
        force_invalidate_all: false,
    };
    let clipmaps1 = vsm
        .prepare_frame(&ctx.device, &frame1_input)
        .expect("prepare frame 1");
    assert_eq!(clipmaps1.len(), 2);
    submit_one_time(&ctx, command_pool, |cmd| {
        vsm.record_commands(&ctx.device, cmd, &frame1_input);
        Ok(())
    })
    .expect("execute frame 1");

    let stats1 = vsm.read_stats(&ctx.device).expect("read frame 1 stats");
    assert!(
        stats1.requested_pages > 0,
        "frame 1 must request visible virtual pages, got {stats1:?}"
    );
    assert_eq!(
        stats1.dirty_pages, stats1.requested_pages,
        "cold start frame 1 must mark all requested pages dirty: {stats1:?}"
    );
    assert_eq!(
        stats1.cached_hit_pages, 0,
        "cold start frame 1 must have 0 static cache hits: {stats1:?}"
    );
    assert_eq!(stats1.dropped_pages, 0);

    let tasks1 = vsm
        .read_dirty_tasks(&ctx.device, stats1.dirty_pages)
        .expect("read frame 1 dirty tasks");
    assert_eq!(tasks1.len(), stats1.dirty_pages as usize);

    let atlas1 = readback_atlas_depth(&ctx, command_pool, vsm.physical_pool().atlas_image());
    let atlas_w = vsm.physical_pool().atlas_width();
    let mut tiles_with_valid_depth = 0_u32;
    for task in &tasks1 {
        let (rx, ry, rw, rh) = vsm
            .physical_pool()
            .tile_pixel_rect(task.phys_x, task.phys_y);
        let mut has_geometry_depth = false;
        for py in ry..(ry + rh) {
            for px in rx..(rx + rw) {
                let d = atlas1[(py * atlas_w + px) as usize];
                if d > 0.01 && d < 0.99 {
                    has_geometry_depth = true;
                    break;
                }
            }
            if has_geometry_depth {
                break;
            }
        }
        if has_geometry_depth {
            tiles_with_valid_depth += 1;
        }
    }
    assert!(
        tiles_with_valid_depth > 0,
        "frame 1 dirty page rasterization must write valid depth into physical atlas tiles (tasks={})",
        tasks1.len()
    );

    let pt1 = readback_page_table(&ctx, command_pool, vsm.page_table_image());
    let allocated_pt_count = pt1
        .iter()
        .filter(|e| e.is_allocated() && e.is_static_cached())
        .count();
    assert_eq!(
        allocated_pt_count as u32, stats1.dirty_pages,
        "page table allocated+static_cached entries must match frame 1 allocations"
    );

    vsm.prepare_frame(&ctx.device, &frame1_input)
        .expect("prepare frame 2");
    submit_one_time(&ctx, command_pool, |cmd| {
        vsm.record_commands(&ctx.device, cmd, &frame1_input);
        Ok(())
    })
    .expect("execute frame 2");

    let stats2 = vsm.read_stats(&ctx.device).expect("read frame 2 stats");
    assert_eq!(
        stats2.requested_pages, stats1.requested_pages,
        "stationary frame 2 must request the same virtual pages"
    );
    assert_eq!(
        stats2.dirty_pages, 0,
        "stationary frame 2 must have 0 dirty pages redrawn, got {stats2:?}"
    );
    assert_eq!(
        stats2.cached_hit_pages, stats2.requested_pages,
        "stationary frame 2 must achieve 100% static cache hit: {stats2:?}"
    );
    let atlas2 = readback_atlas_depth(&ctx, command_pool, vsm.physical_pool().atlas_image());
    assert_eq!(
        atlas1, atlas2,
        "stationary frame 2 must preserve physical atlas depth bit-for-bit"
    );

    let cam3_vp = build_camera_view_proj(Vec3::new(1.5, 5.0, 5.5), Vec3::new(1.5, 0.0, 0.0), 1.0);
    let cam3_inv_vp = cam3_vp.inverse();
    let depth3 = synthesize_ground_depth_f32(depth_w, depth_h, cam3_vp, cam3_inv_vp, 5.5);
    upload_depth_image(&ctx, command_pool, &depth_image, false, &depth3);

    let frame3_input = VsmFrameInput {
        camera_inv_view_proj: cam3_inv_vp,
        depth_image_view: depth_image.view,
        depth_width: depth_w,
        depth_height: depth_h,
        sun_direction: sun_dir_initial,
        sun_focus_center: sun_focus,
        local_lights: &local_lights,
        geometry,
        force_invalidate_all: false,
    };
    vsm.prepare_frame(&ctx.device, &frame3_input)
        .expect("prepare frame 3");
    submit_one_time(&ctx, command_pool, |cmd| {
        vsm.record_commands(&ctx.device, cmd, &frame3_input);
        Ok(())
    })
    .expect("execute frame 3");

    let stats3 = vsm.read_stats(&ctx.device).expect("read frame 3 stats");
    assert!(
        stats3.cached_hit_pages > 0,
        "camera pan frame 3 must reuse overlapping static cached pages: {stats3:?}"
    );
    assert!(
        stats3.dirty_pages > 0,
        "camera pan frame 3 must allocate and rasterize newly visible virtual pages: {stats3:?}"
    );
    assert!(
        stats3.dirty_pages < stats3.requested_pages,
        "camera pan frame 3 must perform incremental (partial) dirty updates: {stats3:?}"
    );

    let sun_dir_moved = Vec3::new(-0.35, -1.0, 0.25).normalize();
    let frame4_input = VsmFrameInput {
        sun_direction: sun_dir_moved,
        ..frame3_input
    };
    vsm.prepare_frame(&ctx.device, &frame4_input)
        .expect("prepare frame 4");
    submit_one_time(&ctx, command_pool, |cmd| {
        vsm.record_commands(&ctx.device, cmd, &frame4_input);
        Ok(())
    })
    .expect("execute frame 4");

    let stats4 = vsm.read_stats(&ctx.device).expect("read frame 4 stats");
    assert!(
        stats4.dirty_pages > 0,
        "sun direction rotation frame 4 must invalidate and re-rasterize sun clipmap pages: {stats4:?}"
    );
    assert!(
        stats4.cached_hit_pages > 0,
        "stationary local light pages must remain cached hits when only sun moves: {stats4:?}"
    );

    // SAFETY: wait for all submitted work before destroying Vulkan resources.
    unsafe {
        let _ = ctx.device.device_wait_idle();
    }
    vsm.destroy(&ctx.device);
    idx_buf.destroy(&ctx.device);
    model_buf.destroy(&ctx.device);
    pos_buf.destroy(&ctx.device);
    depth_image.destroy(&ctx.device);

    harness.assert_zero_vvl_errors(
        "vsm_virtual_page_table_caching_and_dirty_raster_zero_vvl_lavapipe",
    );
    let _ = harness.destroy_device_and_assert_clean();
}
