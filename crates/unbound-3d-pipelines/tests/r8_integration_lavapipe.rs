use std::collections::BTreeMap;

use ash::vk;
use glam::{Mat4, Quat, Vec3, Vec4};
use unbound_3d_core::{
    CameraProjection, CameraState, MeshData, MeshletBuildConfig, PbrMaterial, PbrVertex, Submesh,
    build_meshlets,
};
use unbound_3d_pipelines::{
    BindlessPbrFrameGlobalsGpu, BindlessPbrMaterialGpu, DefaultPbrStrategy,
    DrawIndexedIndirectCommand, GpuClusterCullCounters, GpuClusterCullParams, GpuClusterCullTask,
    GpuVisibleClusterMeta, INVALID_MAIN_PBR_MDI_HANDLE, PASS_NAME_CLUSTER_CULL,
    PASS_NAME_VSM_MARK_PAGES, PbrExecutionBackend, PbrGeometryPath, PbrRenderer, PbrShadowPath,
    VisibilityBufferBindings, VisibilityBufferConfig, VisibilityBufferPart, VsmFrameInput,
    VsmGeometryInput, VsmPageTableConfig, VsmPart, extract_frustum_planes_from_view_proj,
    pack_meshlet_draw_indices,
};
use unbound_3d_render::math::camera_view_proj;
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessSamplerDesc, CanvasFormat, DeferredResourceRetireQueue,
    FrameGeneration, FrameInFlightConfig, GpuInstanceData, PassQueueHint, PipelineCacheLoadOutcome,
    RenderGraphExecutor, RenderStrategy, SegmentedSubmitConfig, StrategyFrameInput, TextureRgba8,
    TextureStore, VulkanBindlessPool,
};

fn make_test_quad_mesh(grid: u32, half_size: f32) -> MeshData {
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

fn make_instance(translation: Vec3) -> GpuInstanceData {
    let model = Mat4::from_scale_rotation_translation(Vec3::ONE, Quat::IDENTITY, translation);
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

fn submit_timeline_cmd<F>(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    semaphore: vk::Semaphore,
    signal_value: u64,
    record: F,
) where
    F: FnOnce(vk::CommandBuffer),
{
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info) }.expect("alloc cmd")[0];
    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe {
        ctx.device
            .begin_command_buffer(cmd, &begin_info)
            .expect("begin cmd");
    }
    record(cmd);
    unsafe {
        ctx.device.end_command_buffer(cmd).expect("end cmd");
    }
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
    let sig_info = vk::SemaphoreSubmitInfo::default()
        .semaphore(semaphore)
        .value(signal_value)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let submit_info = vk::SubmitInfo2::default()
        .command_buffer_infos(std::slice::from_ref(&cmd_info))
        .signal_semaphore_infos(std::slice::from_ref(&sig_info));
    unsafe {
        ctx.device
            .queue_submit2(
                ctx.graphics_queue,
                std::slice::from_ref(&submit_info),
                vk::Fence::null(),
            )
            .expect("queue_submit2");
        ctx.device
            .wait_semaphores(
                &vk::SemaphoreWaitInfo::default()
                    .semaphores(std::slice::from_ref(&semaphore))
                    .values(std::slice::from_ref(&signal_value)),
                u64::MAX,
            )
            .expect("wait timeline semaphore");
        ctx.device
            .free_command_buffers(command_pool, std::slice::from_ref(&cmd));
    }
}

#[test]
fn r8_w2_unified_convergence_full_pipeline_lavapipe_zero_vvl() {
    let config = VvlHarnessConfig::new("unbound-3d-r8-w2-unified-convergence")
        .with_draw_indirect_count(true)
        .with_multi_draw_indirect(true)
        .with_shader_draw_parameters(true);
    let Some(harness) = VvlLavapipeHarness::try_new(config) else {
        return;
    };
    let ctx = harness.device_context().clone();
    let command_pool = harness.command_pool();

    let mut executor = RenderGraphExecutor::new(ctx.clone());
    executor
        .init_frame_ring(FrameInFlightConfig::new(2))
        .expect("init FrameInFlightRing");
    executor
        .init_staging_ring(256 * 1024)
        .expect("init StagingRingAllocator");

    let mut texture_store = TextureStore::create(&ctx, command_pool).expect("create TextureStore");
    let mut bindless_pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool");
    let mut retire_queue: DeferredResourceRetireQueue<GpuImage> =
        DeferredResourceRetireQueue::new();

    let tex_a = TextureRgba8::new(16, 16, vec![220_u8; 16 * 16 * 4]).expect("tex_a");
    let tex_b = TextureRgba8::new(16, 16, vec![96_u8; 16 * 16 * 4]).expect("tex_b");

    let ticket0 = executor
        .begin_frame_in_flight(u64::MAX)
        .expect("begin frame 0");
    let ring_sem = executor.frame_ring().expect("frame ring").semaphore();
    let mut bindless_tex_handle = None;
    {
        let staging_ring = executor.staging_ring_mut().expect("staging ring");
        submit_timeline_cmd(&ctx, command_pool, ring_sem, ticket0.signal_value, |cmd| {
            let (_alloc_store, old_img) = texture_store
                .upload_rgba8_with_staging_ring(
                    &ctx,
                    cmd,
                    staging_ring,
                    ticket0.signal_value,
                    100,
                    &tex_a,
                )
                .expect("TextureStore upload via staging ring");
            assert!(old_img.is_none());
            let (handle, _alloc_bindless) = bindless_pool
                .upload_texture_rgba8_with_staging_ring(
                    cmd,
                    staging_ring,
                    ticket0.signal_value,
                    &tex_a,
                )
                .expect("VulkanBindlessPool upload via staging ring");
            bindless_tex_handle = Some(handle);
        });
    }
    let bindless_tex_handle = bindless_tex_handle.expect("bindless texture handle");

    let ticket1 = executor
        .begin_frame_in_flight(u64::MAX)
        .expect("begin frame 1");
    {
        let staging_ring = executor.staging_ring_mut().expect("staging ring");
        submit_timeline_cmd(&ctx, command_pool, ring_sem, ticket1.signal_value, |cmd| {
            let (_alloc, old_img) = texture_store
                .upload_rgba8_with_staging_ring(
                    &ctx,
                    cmd,
                    staging_ring,
                    ticket1.signal_value,
                    100,
                    &tex_b,
                )
                .expect("replace TextureStore texture via staging ring");
            if let Some(img) = old_img {
                retire_queue.push(ticket1.signal_value, img);
            }
        });
    }

    let completed = executor
        .wait_frame_ring_idle(u64::MAX)
        .expect("wait frame ring idle");
    assert!(completed >= ticket1.signal_value);
    let reclaimed_bytes = executor.reclaim_staging_up_to(completed);
    assert!(reclaimed_bytes > 0);
    let retired_count = retire_queue.drain_completed_with(completed, |mut img| {
        img.destroy(&ctx.device);
    });
    assert_eq!(retired_count, 1);

    let mesh = make_test_quad_mesh(4, 0.85);
    let meshlet_cfg = MeshletBuildConfig::new(16, 8).expect("valid meshlet config");
    let meshlets = build_meshlets(&mesh, meshlet_cfg).expect("build deterministic meshlets");
    let cluster_count = meshlets.meshlet_count() as u32;
    assert!(cluster_count >= 1);

    let cluster_indices = pack_meshlet_draw_indices(&meshlets).expect("pack_meshlet_draw_indices");
    let instance = make_instance(Vec3::new(0.0, 0.0, 0.0));
    let camera = CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 55.0_f32.to_radians(),
        },
    };
    let mut vp = camera_view_proj(&camera, 1.0);
    for col in &mut vp {
        col[1] = -col[1];
    }

    let cluster_tasks: Vec<GpuClusterCullTask> = (0..cluster_count)
        .map(|cluster_id| GpuClusterCullTask {
            instance_id: 0,
            cluster_id,
            material_slot: 0,
            flags: 0,
        })
        .collect();
    let task_count = cluster_tasks.len() as u32;

    let meshlets_buf = bindless_pool
        .create_storage_buffer_from_slice(&meshlets.meshlets)
        .expect("meshlets_buf");
    let bounds_buf = bindless_pool
        .create_storage_buffer_from_slice(&meshlets.bounds)
        .expect("bounds_buf");
    let tasks_buf = bindless_pool
        .create_storage_buffer_from_slice(&cluster_tasks)
        .expect("tasks_buf");
    let cull_params = GpuClusterCullParams {
        frustum_planes: extract_frustum_planes_from_view_proj(vp),
        camera_position_and_pad: [
            camera.position[0],
            camera.position[1],
            camera.position[2],
            0.0,
        ],
        task_count,
        max_draw_commands: task_count,
        enable_frustum_cull: 1,
        enable_backface_cull: 0,
        meshlet_vertex_offset: 0,
        meshlet_index_offset: 0,
        _pad0: 0,
        _pad1: 0,
    };
    let cull_params_buf = bindless_pool
        .create_storage_buffer_from_slice(&[cull_params])
        .expect("cull_params_buf");

    let indirect_cmds_size =
        u64::from(task_count) * (core::mem::size_of::<DrawIndexedIndirectCommand>() as u64);
    let indirect_cmds_buf = bindless_pool
        .create_storage_buffer(indirect_cmds_size, None)
        .expect("indirect_cmds_buf");
    bindless_pool
        .update_storage_buffer(indirect_cmds_buf, &vec![0_u8; indirect_cmds_size as usize])
        .expect("zero indirect_cmds_buf");

    let counters_buf = bindless_pool
        .create_storage_buffer_from_slice(&[GpuClusterCullCounters::default()])
        .expect("counters_buf");

    let visible_clusters_size =
        u64::from(task_count) * (core::mem::size_of::<GpuVisibleClusterMeta>() as u64);
    let visible_clusters_buf = bindless_pool
        .create_storage_buffer(visible_clusters_size, None)
        .expect("visible_clusters_buf");
    bindless_pool
        .update_storage_buffer(
            visible_clusters_buf,
            &vec![0_u8; visible_clusters_size as usize],
        )
        .expect("zero visible_clusters_buf");

    let vertices_buf = bindless_pool
        .create_storage_buffer_from_slice(&mesh.vertices)
        .expect("vertices_buf");
    let cluster_indices_buf = bindless_pool
        .create_storage_buffer_from_slice(&cluster_indices)
        .expect("cluster_indices_buf");
    let instance_data_buf = bindless_pool
        .create_storage_buffer_from_slice(&[instance])
        .expect("instance_data_buf");

    let sampler_handle = bindless_pool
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

    let materials = [
        BindlessPbrMaterialGpu::solid([0.85, 0.35, 0.2, 1.0], 0.0, 0.5)
            .with_albedo_texture(bindless_tex_handle.raw(), sampler_handle.raw())
            .with_emissive([0.0, 0.0, 0.0], INVALID_MAIN_PBR_MDI_HANDLE),
    ];
    let material_buf = bindless_pool
        .create_storage_buffer_from_slice(&materials)
        .expect("material_buf");

    let frame_globals = BindlessPbrFrameGlobalsGpu {
        view_proj: vp,
        camera_pos_exposure: [
            camera.position[0],
            camera.position[1],
            camera.position[2],
            1.0,
        ],
        sun_dir_intensity: [0.0, 0.25, 0.968, 3.0],
        sun_color_ambient_intensity: [1.0, 1.0, 1.0, 0.3],
        ambient_sky_color: [0.4, 0.45, 0.55, 1.0],
        ambient_ground_color: [0.2, 0.2, 0.2, 0.0],
        buffer_handles: [
            instance_data_buf.raw(),
            material_buf.raw(),
            visible_clusters_buf.raw(),
            sampler_handle.raw(),
        ],
        counts_and_flags: [materials.len() as u32, 1, 0, 0],
    };
    let frame_globals_buf = bindless_pool
        .create_storage_buffer_from_slice(&[frame_globals])
        .expect("frame_globals_buf");

    let create_host_buf = |bytes: &[u8], usage: vk::BufferUsageFlags| -> GpuBuffer {
        let buf = GpuBuffer::new(
            &ctx,
            bytes.len().max(16) as vk::DeviceSize,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create host buffer");
        if !bytes.is_empty() {
            buf.write_bytes(&ctx.device, bytes)
                .expect("write host buffer");
        }
        buf
    };

    let mut ibo = create_host_buf(
        bytemuck::cast_slice(&cluster_indices),
        vk::BufferUsageFlags::INDEX_BUFFER,
    );
    let counters_readback_bytes = core::mem::size_of::<GpuClusterCullCounters>() as u64;
    let mut counters_readback = GpuBuffer::new(
        &ctx,
        counters_readback_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("counters_readback");
    let counters_vk = bindless_pool
        .storage_buffer_vk(counters_buf)
        .expect("counters vk");

    let vb_cfg = VisibilityBufferConfig::standard(64, 64);
    let mut vb_part = VisibilityBufferPart::create(&ctx, &mut bindless_pool, vb_cfg)
        .expect("create VisibilityBufferPart");
    let vb_bindings = VisibilityBufferBindings {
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

    submit_one_time(&ctx, command_pool, |cmd| {
        vb_part.record_full_pipeline(&ctx.device, cmd, &bindless_pool, &vb_bindings, ibo.buffer)?;
        let buf_barrier = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .buffer(counters_vk)
            .offset(0)
            .size(counters_readback_bytes);
        let dep = vk::DependencyInfo::default()
            .buffer_memory_barriers(std::slice::from_ref(&buf_barrier));
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep) };
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: counters_readback_bytes,
        };
        unsafe {
            ctx.device.cmd_copy_buffer(
                cmd,
                counters_vk,
                counters_readback.buffer,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    })
    .expect("execute VisibilityBufferPart full pipeline");

    let counters_bytes = counters_readback
        .read_bytes(&ctx.device, counters_readback_bytes as usize)
        .expect("read cull counters");
    let counters_out: GpuClusterCullCounters = *bytemuck::from_bytes(&counters_bytes);
    assert!(
        counters_out.draw_count > 0,
        "expected visible draw_count > 0"
    );

    let vsm_cfg = VsmPageTableConfig {
        page_size: 32,
        page_table_dim: 8,
        sun_clipmap_levels: 2,
        max_local_lights: 2,
        physical_pool_pages_x: 8,
        physical_pool_pages_y: 8,
        max_dirty_pages_per_frame: 32,
        clipmap_base_world_extent: 8.0,
        clipmap_depth_range: 64.0,
        reverse_z: false,
    };
    let mut vsm_part = VsmPart::new(&ctx, vsm_cfg).expect("create VsmPart");
    let depth_w = 64_u32;
    let depth_h = 64_u32;
    let vsm_eye = Vec3::new(0.0, 4.0, 6.0);
    let vsm_target = Vec3::new(0.0, 0.0, 0.0);
    let vsm_view = glam::camera::rh::view::look_at_mat4(vsm_eye, vsm_target, Vec3::Y);
    let mut vsm_proj =
        glam::camera::rh::proj::directx::perspective(55.0_f32.to_radians(), 1.0, 0.2, 60.0);
    vsm_proj.y_axis.y *= -1.0;
    let vsm_vp = vsm_proj * vsm_view;
    let vsm_inv_vp = vsm_vp.inverse();
    let depth_pixels = synthesize_ground_depth_f32(depth_w, depth_h, vsm_vp, vsm_inv_vp, 4.0);
    let mut depth_img = GpuImage::new(
        &ctx,
        ImageDesc {
            width: depth_w,
            height: depth_h,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R32_SFLOAT,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create VSM depth image");
    let mut depth_staging = create_host_buf(
        bytemuck::cast_slice(&depth_pixels),
        vk::BufferUsageFlags::TRANSFER_SRC,
    );
    submit_one_time(&ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: depth_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: depth_w,
                height: depth_h,
                depth: 1,
            });
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                depth_staging.buffer,
                depth_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: depth_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COPY,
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
    .expect("upload VSM depth image");

    let caster_verts: [[f32; 4]; 3] = [
        [-1.0, 0.5, -1.0, 1.0],
        [1.0, 0.5, -1.0, 1.0],
        [0.0, 0.5, 1.0, 1.0],
    ];
    let caster_models: [[[f32; 4]; 4]; 1] = [Mat4::IDENTITY.to_cols_array_2d()];
    let caster_indices: [u32; 3] = [0, 1, 2];
    let mut caster_vb = create_host_buf(
        bytemuck::cast_slice(&caster_verts),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    );
    let mut caster_models_buf = create_host_buf(
        bytemuck::cast_slice(&caster_models),
        vk::BufferUsageFlags::STORAGE_BUFFER,
    );
    let mut caster_ib = create_host_buf(
        bytemuck::cast_slice(&caster_indices),
        vk::BufferUsageFlags::INDEX_BUFFER,
    );

    let vsm_input = VsmFrameInput {
        camera_inv_view_proj: vsm_inv_vp,
        depth_image_view: depth_img.view,
        depth_width: depth_w,
        depth_height: depth_h,
        sun_direction: Vec3::new(-0.3, -0.9, -0.3).normalize(),
        sun_focus_center: Vec3::ZERO,
        local_lights: &[],
        geometry: VsmGeometryInput {
            positions_buffer: caster_vb.buffer,
            positions_size: caster_vb.size,
            models_buffer: caster_models_buf.buffer,
            models_size: caster_models_buf.size,
            index_buffer: caster_ib.buffer,
            index_count: 3,
            index_type: vk::IndexType::UINT32,
            mesh_instance_count: 1,
        },
        force_invalidate_all: false,
    };
    vsm_part
        .prepare_frame(&ctx.device, &vsm_input)
        .expect("prepare VSM frame");
    submit_one_time(&ctx, command_pool, |cmd| {
        vsm_part.record_commands(&ctx.device, cmd, &vsm_input);
        Ok(())
    })
    .expect("execute VsmPart");
    let vsm_stats = vsm_part.read_stats(&ctx.device).expect("read VSM stats");
    assert!(vsm_stats.requested_pages > 0);
    assert!(vsm_stats.dirty_pages > 0);

    let mut strategy = DefaultPbrStrategy::new();
    strategy
        .set_r8_visibility_buffer(Some(VisibilityBufferConfig::standard(64, 64)))
        .expect("enable R8 VisibilityBuffer");
    strategy.set_r8_vsm(Some(vsm_cfg)).expect("enable R8 VSM");
    assert_eq!(strategy.geometry_path(), PbrGeometryPath::VisibilityBuffer);
    assert_eq!(strategy.shadow_path(), PbrShadowPath::Vsm);

    let strategy_input = StrategyFrameInput {
        viewport_width: 64,
        viewport_height: 64,
        render_scale: 1.0,
        frame_index: 0,
        frame_generation: FrameGeneration::new(0),
        delta_seconds: 0.016,
        camera,
        output_canvas_name: "output_color".to_owned(),
        output_format: CanvasFormat::Rgba8Unorm,
        prev_view_proj: None,
        jitter_ndc: [0.0, 0.0],
        prev_jitter_ndc: [0.0, 0.0],
        history_valid: false,
        viewport_role: Default::default(),
        scene_domain_id: 0,
    };
    let plan = strategy
        .build_frame_plan(&strategy_input)
        .expect("build R8 strategy frame plan");
    assert_eq!(
        plan.pass_queue_hints.get(PASS_NAME_CLUSTER_CULL).copied(),
        Some(PassQueueHint::AsyncCompute)
    );
    assert_eq!(
        plan.pass_queue_hints.get(PASS_NAME_VSM_MARK_PAGES).copied(),
        Some(PassQueueHint::AsyncCompute)
    );

    let seg_report = executor
        .execute_plan_segmented(
            command_pool,
            None,
            &plan,
            64,
            64,
            &[],
            &BTreeMap::new(),
            &[],
            SegmentedSubmitConfig::default(),
            |_pass_ctx| Ok(Default::default()),
        )
        .expect("execute R8 AsyncCompute plan on Lavapipe");
    assert!(seg_report.submitted_segment_count >= 1);

    let cache_path =
        std::env::temp_dir().join(format!("unbound3d_r8_w2_cache_{}.bin", std::process::id()));
    let _ = std::fs::remove_file(&cache_path);
    {
        let mut renderer = PbrRenderer::new_with_pipeline_cache_path(
            ctx.clone(),
            vk::Format::R8G8B8A8_UNORM,
            &cache_path,
        )
        .expect("create PbrRenderer cold cache");
        assert_eq!(
            renderer.execution_backend(),
            PbrExecutionBackend::RenderGraphUnified
        );
        renderer.set_execution_backend(PbrExecutionBackend::DirectLegacy);
        assert_eq!(
            renderer.execution_backend(),
            PbrExecutionBackend::DirectLegacy
        );
        renderer.set_execution_backend(PbrExecutionBackend::RenderGraphUnified);
        let async_diag = renderer.async_compute_diagnostics();
        assert!(!async_diag.async_compute_active);
        assert!(matches!(
            renderer.pipeline_cache_load_outcome(),
            PipelineCacheLoadOutcome::Rebuilt(_)
        ));
        renderer
            .save_pipeline_cache_to_path(&cache_path)
            .expect("atomic flush pipeline cache");
        renderer.destroy();
    }
    {
        let mut renderer = PbrRenderer::new_with_pipeline_cache_path(
            ctx.clone(),
            vk::Format::R8G8B8A8_UNORM,
            &cache_path,
        )
        .expect("reload PbrRenderer warm cache");
        assert_eq!(
            renderer.pipeline_cache_load_outcome(),
            PipelineCacheLoadOutcome::Loaded
        );
        renderer.destroy();
    }
    let _ = std::fs::remove_file(&cache_path);

    vsm_part.destroy(&ctx.device);
    caster_ib.destroy(&ctx.device);
    caster_models_buf.destroy(&ctx.device);
    caster_vb.destroy(&ctx.device);
    depth_staging.destroy(&ctx.device);
    depth_img.destroy(&ctx.device);
    vb_part.destroy(&ctx.device, &mut bindless_pool);
    counters_readback.destroy(&ctx.device);
    ibo.destroy(&ctx.device);
    bindless_pool.destroy();
    texture_store.destroy(&ctx.device);
    executor.destroy();

    harness.assert_zero_vvl_errors("r8_w2_unified_convergence_full_pipeline_lavapipe_zero_vvl");
}
