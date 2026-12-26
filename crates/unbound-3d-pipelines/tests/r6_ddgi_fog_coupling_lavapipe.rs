use core::mem::size_of;

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::{
    CameraProjection, CameraState, GpuLightBuffer, HeightFogConfig, MeshData, PbrMaterial,
    PbrVertex, Submesh,
};
use unbound_3d_pipelines::passes::ddgi::{
    DDGI_INVALID_HANDLE, DdgiCascadeConfig, DdgiCascadeResources, DdgiComputePipelines, DdgiPart,
    DdgiProbeRelocationConfig, GpuDdgiShadeParams,
};
use unbound_3d_pipelines::passes::ddgi_bvh::{DdgiBvhInstanceInput, DdgiGpuBvh};
use unbound_3d_pipelines::passes::height_fog::HeightFogUniform;
use unbound_3d_pipelines::passes::volumetric_fog::{
    FogMode, VOLUMETRIC_FOG_FLAG_USE_DDGI, VOLUMETRIC_FOG_INVALID_HANDLE, VolumetricFogConfig,
    VolumetricFogDdgiCouplingUniform, VolumetricFogDispatchPC, VolumetricFogInjectPushConstants,
    VolumetricFogIntegratePushConstants, VolumetricFogPart, VolumetricFogTier,
};
use unbound_3d_render::math::{camera_view_and_proj, viewport_aspect};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageBarrierDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::vvl_test_support::{
    VvlHarnessConfig, VvlLavapipeHarness, gpu_test_is_explicitly_requested,
};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessSamplerDesc, CameraUniform, DeviceContext, GpuMesh,
    HistoryResetReason, PbrMaterialSlot, VulkanBindlessPool,
};

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn create_compute_pipeline(
    device: &ash::Device,
    set0_layout: vk::DescriptorSetLayout,
    spirv_words: &[u32],
    push_constant_size: u32,
) -> (vk::ShaderModule, vk::PipelineLayout, vk::Pipeline) {
    let mod_info = vk::ShaderModuleCreateInfo::default().code(spirv_words);
    // SAFETY: spirv_words contains valid SPIR-V words.
    let module = unsafe { device.create_shader_module(&mod_info, None) }
        .expect("create compute shader module");
    let pc_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size)];
    let layouts = [set0_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&layouts)
        .push_constant_ranges(&pc_ranges);
    // SAFETY: set0_layout and pc_ranges are valid.
    let pipe_layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .expect("create compute pipeline layout");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipe_layout);
    // SAFETY: pipe_info references valid shader module and pipeline layout.
    let pipelines =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None) }
            .expect("create compute pipeline");
    (module, pipe_layout, pipelines[0])
}

fn make_quad_mesh(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    normal: Vec3,
    material: PbrMaterial,
) -> MeshData {
    let n = normal.normalize().to_array();
    let vertices = vec![
        PbrVertex::new(p0.to_array(), n),
        PbrVertex::new(p1.to_array(), n),
        PbrVertex::new(p2.to_array(), n),
        PbrVertex::new(p3.to_array(), n),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    let submeshes = vec![Submesh::new(0, 6, 0)];
    MeshData::new(vertices, indices, submeshes, vec![material])
}

fn upload_mesh_and_register(
    ctx: &DeviceContext,
    pool: &mut VulkanBindlessPool,
    bvh: &mut DdgiGpuBvh,
    instance_id: u32,
    mesh_data: &MeshData,
    material: PbrMaterial,
) -> (GpuMesh, DdgiBvhInstanceInput) {
    let mut gpu_mesh = GpuMesh::upload(ctx, mesh_data.clone()).expect("upload mesh");
    gpu_mesh
        .register_bindless_ssbos(pool)
        .expect("register mesh SSBOs");
    let vbo_h = gpu_mesh.active_vbo_ssbo_handle();
    let ibo_h = gpu_mesh.ibo_ssbo_handle();
    let slot_data = PbrMaterialSlot::from_pbr_material(&material, false, false, false, false);
    let mat_slot = pool
        .upload_material(&slot_data)
        .expect("register material")
        .raw();

    let blas_id = bvh
        .blas_pool_mut()
        .build_submesh_blas(
            &mesh_data.vertices,
            &mesh_data.indices,
            0,
            mesh_data.indices.len() as u32,
            0,
        )
        .expect("build BLAS");
    bvh.upload_blas(pool).expect("upload BLAS");

    let inst = DdgiBvhInstanceInput {
        id: instance_id,
        blas_id,
        local_to_world: Mat4::IDENTITY,
        vbo_ssbo_handle: vbo_h,
        ibo_ssbo_handle: ibo_h,
        index_offset: 0,
        vertex_offset: 0,
        material_slot: mat_slot,
        two_sided: false,
        opaque: true,
    };
    (gpu_mesh, inst)
}

fn build_camera_uniform(camera: &CameraState, width: u32, height: u32) -> CameraUniform {
    let aspect = viewport_aspect(width as f32, height as f32);
    let (view_arr, view_proj_arr) = camera_view_and_proj(camera, aspect);
    let view_proj = Mat4::from_cols_array_2d(&view_proj_arr);
    let inv_view_proj = view_proj.inverse();
    CameraUniform {
        view_proj: view_proj_arr,
        view: view_arr,
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        camera_pos_exposure: [
            camera.position[0],
            camera.position[1],
            camera.position[2],
            1.0,
        ],
        clip_and_viewport: [
            camera.near.max(1e-4),
            camera.far.max(camera.near + 1e-3),
            width as f32,
            height as f32,
        ],
        unjittered_view_proj: view_proj_arr,
        prev_view_proj: view_proj_arr,
        jitter_offset: [0.0, 0.0],
        prev_jitter_offset: [0.0, 0.0],
        frame_index: 0,
        history_flags: 0,
        _pad_history: [0, 0],
    }
}

fn readback_volume_3d(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    image: &GpuImage,
    dims: [u32; 3],
) -> Vec<[f32; 4]> {
    let voxel_count = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
    let byte_len = (voxel_count * 8) as vk::DeviceSize;
    let mut staging = GpuBuffer::new(
        ctx,
        byte_len,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback staging buffer");

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: dims[0],
                height: dims[1],
                depth: dims[2],
            });
        // SAFETY: image is in TRANSFER_SRC_OPTIMAL and staging buffer has sufficient capacity.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging.buffer,
                &[region],
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("readback 3d volume");

    let raw = staging
        .read_bytes(&ctx.device, byte_len as usize)
        .expect("read staging bytes");
    staging.destroy(&ctx.device);

    let mut out = Vec::with_capacity(voxel_count);
    for chunk in raw.as_chunks::<8>().0 {
        let r = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let g = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
        let b = f16_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
        let a = f16_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
        out.push([r, g, b, a]);
    }
    out
}

#[test]
fn r6_w1d_ddgi_volumetric_fog_coupling_monotonic_and_vvl_clean() {
    let config = VvlHarnessConfig::new("unbound-3d-r6-ddgi-fog-coupling");
    let Some(harness) = VvlLavapipeHarness::try_new(config) else {
        return;
    };

    if gpu_test_is_explicitly_requested() {
        assert!(
            harness.sync_validation_enabled(),
            "CI/Lavapipe regression requires VK_LAYER_KHRONOS_validation + Sync2 validation"
        );
    }

    let ctx = harness.device_context().clone();
    let command_pool = harness.command_pool();

    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");
    let linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("register linear sampler");

    let neutral_mat = PbrMaterial {
        base_color: [0.8, 0.78, 0.72, 1.0],
        metallic: 0.0,
        roughness: 0.9,
        ..PbrMaterial::default()
    };
    let warm_red_mat = PbrMaterial {
        base_color: [0.9, 0.25, 0.15, 1.0],
        metallic: 0.0,
        roughness: 0.9,
        ..PbrMaterial::default()
    };
    let cool_teal_mat = PbrMaterial {
        base_color: [0.2, 0.65, 0.75, 1.0],
        metallic: 0.0,
        roughness: 0.9,
        ..PbrMaterial::default()
    };

    let floor_mesh = make_quad_mesh(
        Vec3::new(-2.2, 0.0, -2.2),
        Vec3::new(2.2, 0.0, -2.2),
        Vec3::new(2.2, 0.0, 2.2),
        Vec3::new(-2.2, 0.0, 2.2),
        Vec3::Y,
        neutral_mat,
    );
    let back_wall_mesh = make_quad_mesh(
        Vec3::new(-2.2, 0.0, -2.2),
        Vec3::new(2.2, 0.0, -2.2),
        Vec3::new(2.2, 2.6, -2.2),
        Vec3::new(-2.2, 2.6, -2.2),
        Vec3::Z,
        neutral_mat,
    );
    let left_wall_mesh = make_quad_mesh(
        Vec3::new(-2.2, 0.0, 2.2),
        Vec3::new(-2.2, 0.0, -2.2),
        Vec3::new(-2.2, 2.6, -2.2),
        Vec3::new(-2.2, 2.6, 2.2),
        Vec3::X,
        warm_red_mat,
    );
    let right_wall_mesh = make_quad_mesh(
        Vec3::new(2.2, 0.0, -2.2),
        Vec3::new(2.2, 0.0, 2.2),
        Vec3::new(2.2, 2.6, 2.2),
        Vec3::new(2.2, 2.6, -2.2),
        -Vec3::X,
        cool_teal_mat,
    );

    let mut bvh = DdgiGpuBvh::new();
    let mut gpu_meshes = Vec::new();
    let mut instances = Vec::new();
    for (idx, (mesh_data, mat)) in [
        (floor_mesh, neutral_mat),
        (back_wall_mesh, neutral_mat),
        (left_wall_mesh, warm_red_mat),
        (right_wall_mesh, cool_teal_mat),
    ]
    .into_iter()
    .enumerate()
    {
        let (gm, inst) =
            upload_mesh_and_register(&ctx, &mut pool, &mut bvh, idx as u32, &mesh_data, mat);
        gpu_meshes.push(gm);
        instances.push(inst);
    }
    let bvh_handles = bvh
        .build_and_upload_tlas(&mut pool, &instances)
        .expect("build and upload TLAS");

    let ddgi_cfg = DdgiCascadeConfig::lavapipe_ci_preset();
    ddgi_cfg.validate().expect("valid DDGI cascade config");
    let mut cascade = DdgiCascadeResources::new(&ctx, &mut pool, ddgi_cfg, 0)
        .expect("create DDGI cascade resources");
    let ddgi_pipelines = DdgiComputePipelines::new(&ctx, pool.descriptor_set_layout())
        .expect("create DDGI compute pipelines");

    let shade_params = GpuDdgiShadeParams {
        sun_dir: Vec3::new(0.25, 0.92, 0.30).normalize().to_array(),
        sun_intensity: 6.0,
        sun_color: [1.0, 0.92, 0.78],
        sky_intensity: 2.2,
        sky_zenith: [0.35, 0.55, 0.95],
        _pad0: 0.0,
        sky_horizon: [0.75, 0.80, 0.90],
        back_face_weight: 1.0,
    };

    for frame in 0..3_u32 {
        submit_one_time(&ctx, command_pool, |cmd| {
            DdgiPart::record_cascade_update(
                &ctx,
                &ddgi_pipelines,
                pool.descriptor_set(),
                cmd,
                &mut cascade,
                &bvh_handles,
                &shade_params,
                linear_sampler.raw(),
                DDGI_INVALID_HANDLE,
                frame == 0,
            );
            Ok(())
        })
        .expect("record DDGI cascade update");
    }

    let relocation_cfg = DdgiProbeRelocationConfig::default();
    let probe_summary = cascade
        .validate_probe_states(&relocation_cfg)
        .expect("DDGI probe states and relocation offsets must be valid");
    assert_eq!(probe_summary.total_probes, cascade.config.total_probes());
    assert!(
        probe_summary.active_probes > 0,
        "expected active DDGI probes after cascade update, got {probe_summary:?}"
    );

    let ddgi_binding =
        cascade.irradiance_volume_binding_with_relocation(linear_sampler.raw(), relocation_cfg);
    ddgi_binding
        .validate()
        .expect("normalized DDGI irradiance volume binding must be valid");

    let tier = VolumetricFogTier::LavapipeCi;
    let dims = tier.grid_dims();
    let (inject_mod, inject_layout, inject_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        VolumetricFogPart::inject_shader_spirv(),
        size_of::<VolumetricFogInjectPushConstants>() as u32,
    );
    let (integrate_mod, integrate_layout, integrate_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        VolumetricFogPart::integrate_shader_spirv(),
        size_of::<VolumetricFogIntegratePushConstants>() as u32,
    );

    let img_usage = vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let mut history_vol = GpuImage::new_3d(
        &ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        img_usage,
    )
    .expect("create history 3d volume");
    let mut scatter_vol = GpuImage::new_3d(
        &ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        img_usage,
    )
    .expect("create scatter 3d volume");
    let history_rw = pool
        .register_external_storage_image_3d(history_vol.view)
        .expect("register history rw3d");
    let scatter_rw = pool
        .register_external_storage_image_3d(scatter_vol.view)
        .expect("register scatter rw3d");

    submit_one_time(&ctx, command_pool, |cmd| {
        for img in [history_vol.image, scatter_vol.image] {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
        }
        Ok(())
    })
    .expect("transition 3d fog volumes");

    let camera = CameraState {
        position: [0.0, 1.0, 1.8],
        target: [0.0, 1.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.2,
        far: 20.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };
    let cam_ubo = build_camera_uniform(&camera, 256, 144);
    let mut cam_buf = GpuBuffer::new(
        &ctx,
        size_of::<CameraUniform>() as vk::DeviceSize,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create camera buffer");
    cam_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&cam_ubo))
        .expect("upload camera buffer");
    let cam_handle = pool
        .register_external_storage_buffer(cam_buf.buffer, size_of::<CameraUniform>() as u64)
        .expect("register camera buffer");

    let hf_cfg = HeightFogConfig {
        enabled: true,
        fog_color: [1.0, 1.0, 1.0],
        density: 0.30,
        height_falloff: 0.0,
        base_height: 0.0,
        start_distance: 0.0,
        max_opacity: 1.0,
        ..HeightFogConfig::default()
    };
    let hf_ubo = HeightFogUniform::from_config(&hf_cfg, [0.0, 1.0, 0.0]);
    let mut hf_buf = GpuBuffer::new(
        &ctx,
        size_of::<HeightFogUniform>() as vk::DeviceSize,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create height fog buffer");
    hf_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&hf_ubo))
        .expect("upload height fog buffer");
    let hf_handle = pool
        .register_external_storage_buffer(hf_buf.buffer, size_of::<HeightFogUniform>() as u64)
        .expect("register height fog buffer");

    let zero_lights = GpuLightBuffer::empty();
    let mut light_buf = GpuBuffer::new(
        &ctx,
        size_of::<GpuLightBuffer>() as vk::DeviceSize,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create light buffer");
    light_buf
        .write_bytes(&ctx.device, bytemuck::bytes_of(&zero_lights))
        .expect("upload light buffer");
    let light_handle = pool
        .register_external_storage_buffer(light_buf.buffer, size_of::<GpuLightBuffer>() as u64)
        .expect("register light buffer");

    let mut fog_ubo_buf = GpuBuffer::new(
        &ctx,
        64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create fog ubo buffer");
    let fog_ubo_handle = pool
        .register_external_storage_buffer(fog_ubo_buf.buffer, 64)
        .expect("register fog ubo buffer");

    let mut ddgi_coupling_buf = GpuBuffer::new(
        &ctx,
        size_of::<VolumetricFogDdgiCouplingUniform>() as vk::DeviceSize,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create ddgi coupling buffer");
    let ddgi_coupling_handle = pool
        .register_external_storage_buffer(
            ddgi_coupling_buf.buffer,
            size_of::<VolumetricFogDdgiCouplingUniform>() as u64,
        )
        .expect("register ddgi coupling buffer");

    let weights = [0.0_f32, 0.5, 1.0, 2.0];
    let mut mean_energies = Vec::with_capacity(weights.len());

    for (step, &weight) in weights.iter().enumerate() {
        let mut fog_cfg = VolumetricFogConfig::for_tier(tier);
        fog_cfg.fog_mode = FogMode::VolumetricOnly;
        fog_cfg.fog_near = 0.2;
        fog_cfg.fog_far = 3.6;
        fog_cfg.use_csm = false;
        fog_cfg.use_noise = false;
        fog_cfg.gi_indirect_weight = weight;
        fog_cfg.validate().expect("valid fog config");
        if weight > 0.0 {
            assert_ne!(fog_cfg.flags_bits() & VOLUMETRIC_FOG_FLAG_USE_DDGI, 0);
        } else {
            assert_eq!(fog_cfg.flags_bits() & VOLUMETRIC_FOG_FLAG_USE_DDGI, 0);
        }

        let fog_ubo = fog_cfg.build_uniform(
            camera.near,
            VOLUMETRIC_FOG_INVALID_HANDLE,
            VOLUMETRIC_FOG_INVALID_HANDLE,
            VOLUMETRIC_FOG_INVALID_HANDLE,
        );
        fog_ubo_buf
            .write_bytes(&ctx.device, bytemuck::bytes_of(&fog_ubo))
            .expect("upload fog ubo");

        let coupling_ubo =
            VolumetricFogDdgiCouplingUniform::from_ddgi_binding(&ddgi_binding, weight)
                .expect("build ddgi coupling uniform");
        ddgi_coupling_buf
            .write_bytes(&ctx.device, bytemuck::bytes_of(&coupling_ubo))
            .expect("upload ddgi coupling uniform");

        let inject_pc = VolumetricFogInjectPushConstants {
            dispatch: VolumetricFogDispatchPC::build(
                tier,
                step as u32,
                HistoryResetReason::FIRST_FRAME,
                0.016,
            ),
            buf_handles: [
                cam_handle.raw(),
                fog_ubo_handle.raw(),
                hf_handle.raw(),
                light_handle.raw(),
            ],
            aux_handles: [
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                linear_sampler.raw(),
                history_rw.raw(),
            ],
            extra_handles: [
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
            ],
        }
        .with_ddgi_coupling_buf(ddgi_coupling_handle.raw());

        let integrate_pc = VolumetricFogIntegratePushConstants {
            fog_ubo_buf: fog_ubo_handle.raw(),
            src_rw3d_handle: history_rw.raw(),
            dst_rw3d_handle: scatter_rw.raw(),
            flags: fog_cfg.flags_bits(),
            grid_w: dims[0],
            grid_h: dims[1],
            grid_d: dims[2],
            _pad0: 0,
        };

        let inject_groups = tier.inject_dispatch_groups();
        let integrate_groups = tier.integrate_dispatch_groups();
        submit_one_time(&ctx, command_pool, |cmd| {
            let device = &ctx.device;
            // SAFETY: pipelines, descriptor set, and push constants are valid.
            unsafe {
                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    inject_layout,
                    0,
                    &[pool.descriptor_set()],
                    &[],
                );
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, inject_pipe);
                device.cmd_push_constants(
                    cmd,
                    inject_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&inject_pc),
                );
                device.cmd_dispatch(cmd, inject_groups[0], inject_groups[1], inject_groups[2]);

                let mem_barrier = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
                let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
                device.cmd_pipeline_barrier2(cmd, &dep);

                device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    integrate_layout,
                    0,
                    &[pool.descriptor_set()],
                    &[],
                );
                device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, integrate_pipe);
                device.cmd_push_constants(
                    cmd,
                    integrate_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&integrate_pc),
                );
                device.cmd_dispatch(
                    cmd,
                    integrate_groups[0],
                    integrate_groups[1],
                    integrate_groups[2],
                );
            }
            Ok(())
        })
        .expect("dispatch volumetric fog inject + integrate");

        let voxels = readback_volume_3d(&ctx, command_pool, &scatter_vol, dims);
        let mut sum_rgb = 0.0_f64;
        let mut valid_count = 0usize;
        for v in &voxels {
            assert!(
                v.iter().all(|c| c.is_finite()),
                "non-finite volumetric fog voxel encountered at weight={weight}: {v:?}"
            );
            assert!(
                (0.0..=1.0001).contains(&v[3]),
                "transmittance out of [0,1] at weight={weight}: {}",
                v[3]
            );
            sum_rgb += f64::from(v[0] + v[1] + v[2]);
            valid_count += 1;
        }
        let mean_energy = sum_rgb / (valid_count as f64);
        mean_energies.push(mean_energy);
    }

    assert!(
        mean_energies[0] <= 1e-7,
        "gi_indirect_weight=0.0 with zero direct lights must yield zero fog energy, got {}",
        mean_energies[0]
    );
    assert!(
        mean_energies[1] > 1e-4,
        "gi_indirect_weight=0.5 must produce non-zero DDGI fog energy, got {}",
        mean_energies[1]
    );
    assert!(
        mean_energies[2] > mean_energies[1] * 1.5,
        "gi_indirect_weight=1.0 energy ({}) must strictly exceed weight=0.5 energy ({})",
        mean_energies[2],
        mean_energies[1]
    );
    assert!(
        mean_energies[3] > mean_energies[2] * 1.5,
        "gi_indirect_weight=2.0 energy ({}) must strictly exceed weight=1.0 energy ({})",
        mean_energies[3],
        mean_energies[2]
    );

    harness.assert_zero_vvl_errors("r6_w1d_ddgi_volumetric_fog_coupling_monotonic_and_vvl_clean");

    // SAFETY: Wait idle before destroying GPU resources.
    unsafe {
        let _ = ctx.device.device_wait_idle();
        ctx.device.destroy_pipeline(inject_pipe, None);
        ctx.device.destroy_pipeline_layout(inject_layout, None);
        ctx.device.destroy_shader_module(inject_mod, None);
        ctx.device.destroy_pipeline(integrate_pipe, None);
        ctx.device.destroy_pipeline_layout(integrate_layout, None);
        ctx.device.destroy_shader_module(integrate_mod, None);
    }
    ddgi_coupling_buf.destroy(&ctx.device);
    fog_ubo_buf.destroy(&ctx.device);
    light_buf.destroy(&ctx.device);
    hf_buf.destroy(&ctx.device);
    cam_buf.destroy(&ctx.device);
    scatter_vol.destroy(&ctx.device);
    history_vol.destroy(&ctx.device);
    ddgi_pipelines.destroy(&ctx);
    cascade.destroy(&ctx);
    for mut gm in gpu_meshes {
        gm.destroy(&ctx.device);
    }
    pool.destroy();
    let _ = harness.destroy_device_and_assert_clean();
}
