use ash::vk;
use unbound_3d_core::{MeshData, PbrMaterial, PbrVertex, Submesh};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageDesc, cmd_transition_image, create_shader_module,
};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessResourcePool, BindlessSamplerDesc,
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DispatchComputeIndirectCommand, DrawPrimitive, FrameGeneration,
    GpuInstanceData, GpuMesh, ImageBarrierDesc, LoadOp, MeshDrawBinding, PassBufferAccess,
    PassBufferBinding, PassDesc, PassExecutionStats, PassKind, PassResourceAccess,
    PassResourceBinding, RenderGraphExecutor, ShaderPipelineHandle, SimpleDrawResourceTable,
    StoreOp, StrategyFramePlan, VulkanBindlessPool, record_dispatch_compute_indirect,
    record_draw_primitive,
};

const SHADER_RW3D_WRITE: &[u8] = include_bytes!("shaders/r5_rw3d_write.spv");
const SHADER_TEX3D_SAMPLE: &[u8] = include_bytes!("shaders/r5_tex3d_sample.spv");
const SHADER_MESH_SSBO_READ: &[u8] = include_bytes!("shaders/r5_mesh_ssbo_read.spv");
const SHADER_INDIRECT_PRODUCER: &[u8] = include_bytes!("shaders/r5_indirect_producer.spv");
const SHADER_INDIRECT_CONSUMER: &[u8] = include_bytes!("shaders/r5_indirect_consumer.spv");
const SHADER_INDIRECT_VERT: &[u8] = include_bytes!("shaders/r5_indirect_draw.vert.spv");
const SHADER_INDIRECT_FRAG: &[u8] = include_bytes!("shaders/r5_indirect_draw.frag.spv");

fn new_vvl_harness(enable_draw_indirect_count: bool) -> Option<VvlLavapipeHarness> {
    VvlLavapipeHarness::try_new(
        VvlHarnessConfig::new("unbound-3d-r5-infra-vvl")
            .with_draw_indirect_count(enable_draw_indirect_count)
            .with_fail_on_warnings(true),
    )
}

fn create_compute_pipeline(
    device: &ash::Device,
    set0_layout: vk::DescriptorSetLayout,
    push_constant_size: u32,
    spv: &[u8],
) -> (vk::PipelineLayout, vk::Pipeline) {
    let pc_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&set0_layout))
        .push_constant_ranges(std::slice::from_ref(&pc_range));
    let layout =
        unsafe { device.create_pipeline_layout(&layout_info, None) }.expect("pipeline layout");
    let module = create_shader_module(device, spv).expect("shader module");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) }
            .expect("compute pipeline")[0];
    unsafe { device.destroy_shader_module(module, None) };
    (layout, pipeline)
}

#[test]
fn r5_bindless_3d_and_rw_images_cross_pass_roundtrip() {
    let Some(dev) = new_vvl_harness(false) else {
        return;
    };
    let ctx = dev.device_context();
    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");

    let mut img_2d = GpuImage::new(
        ctx,
        ImageDesc {
            width: 4,
            height: 4,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create 2D storage image");

    let mut img_3d = GpuImage::new_3d(
        ctx,
        4,
        4,
        4,
        1,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
    )
    .expect("create 3D storage+sampled image");

    let rw2d_handle = pool
        .register_external_storage_image_2d(img_2d.view)
        .expect("register RW2D");
    let rw3d_handle = pool
        .register_external_storage_image_3d(img_3d.view)
        .expect("register RW3D");
    let tex3d_handle = pool
        .register_external_texture_3d(img_3d.view)
        .expect("register Texture3D");
    let sampler_handle = pool
        .create_sampler(BindlessSamplerDesc::nearest_clamp())
        .expect("create sampler");
    let out_buf_handle = pool
        .create_storage_buffer(32, Some(&[0_u8; 32]))
        .expect("create output SSBO");

    assert!(pool.is_storage_image_2d_valid(rw2d_handle));
    assert!(pool.is_storage_image_3d_valid(rw3d_handle));
    assert!(pool.is_texture_3d_valid(tex3d_handle));

    let (write_layout, write_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        16,
        SHADER_RW3D_WRITE,
    );
    let (sample_layout, sample_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        16,
        SHADER_TEX3D_SAMPLE,
    );

    let set0 = pool.descriptor_set();
    dev.submit_one_time(|cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_2d.image,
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
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_3d.image,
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

        let write_pc: [u32; 4] = [rw2d_handle.raw(), rw3d_handle.raw(), 0, 0];
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, write_pipe);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                write_layout,
                0,
                &[set0],
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd,
                write_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&write_pc),
            );
            ctx.device.cmd_dispatch(cmd, 4, 4, 4);
        }

        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_3d.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_2d.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        let sample_pc: [u32; 4] = [
            tex3d_handle.raw(),
            sampler_handle.raw(),
            rw2d_handle.raw(),
            out_buf_handle.raw(),
        ];
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, sample_pipe);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                sample_layout,
                0,
                &[set0],
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd,
                sample_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&sample_pc),
            );
            ctx.device.cmd_dispatch(cmd, 1, 1, 1);
        }
        Ok(())
    })
    .expect("submit 3D/RW cross-pass test");

    let raw = pool
        .read_storage_buffer(out_buf_handle, 32)
        .expect("readback output SSBO");
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    assert!((floats[0] - 2.0 / 3.0).abs() < 0.01, "3D R={}", floats[0]);
    assert!((floats[1] - 1.0 / 3.0).abs() < 0.01, "3D G={}", floats[1]);
    assert!((floats[2] - 1.0).abs() < 0.01, "3D B={}", floats[2]);
    assert!((floats[3] - 1.0).abs() < 0.01, "3D A={}", floats[3]);
    assert!((floats[4] - 0.25).abs() < 0.01, "2D R={}", floats[4]);
    assert!((floats[5] - 0.50).abs() < 0.01, "2D G={}", floats[5]);
    assert!((floats[6] - 0.75).abs() < 0.01, "2D B={}", floats[6]);
    assert!((floats[7] - 1.00).abs() < 0.01, "2D A={}", floats[7]);

    pool.unregister_texture_3d(tex3d_handle)
        .expect("unregister tex3d");
    pool.unregister_storage_image_2d(rw2d_handle)
        .expect("unregister rw2d");
    pool.unregister_storage_image_3d(rw3d_handle)
        .expect("unregister rw3d");
    assert!(!pool.is_texture_3d_valid(tex3d_handle));
    assert!(!pool.is_storage_image_2d_valid(rw2d_handle));
    assert!(!pool.is_storage_image_3d_valid(rw3d_handle));
    let reclaimed = pool.reclaim(FrameGeneration::ZERO).expect("reclaim");
    assert_eq!(reclaimed.textures_3d_reclaimed, 1);
    assert_eq!(reclaimed.storage_images_2d_reclaimed, 1);
    assert_eq!(reclaimed.storage_images_3d_reclaimed, 1);

    unsafe {
        ctx.device.destroy_pipeline(write_pipe, None);
        ctx.device.destroy_pipeline_layout(write_layout, None);
        ctx.device.destroy_pipeline(sample_pipe, None);
        ctx.device.destroy_pipeline_layout(sample_layout, None);
    }
    pool.destroy();
    img_2d.destroy(&ctx.device);
    img_3d.destroy(&ctx.device);
    let _ = dev.destroy_device_and_assert_clean();
}

#[test]
fn r5_gpu_mesh_storage_buffer_byte_exact_readback() {
    let Some(dev) = new_vvl_harness(false) else {
        return;
    };
    let ctx = dev.device_context();
    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");

    let vertices = vec![
        PbrVertex::new([-0.75, -0.5, 0.25], [0.0, 1.0, 0.0])
            .with_uv0([0.125, 0.875])
            .with_color([0.9, 0.2, 0.1]),
        PbrVertex::new([0.75, -0.25, 0.5], [1.0, 0.0, 0.0])
            .with_uv0([0.5, 0.25])
            .with_color([0.1, 0.8, 0.3]),
        PbrVertex::new([0.0, 0.85, 0.75], [0.0, 0.0, 1.0])
            .with_uv0([0.95, 0.05])
            .with_color([0.2, 0.4, 0.95]),
    ];
    let indices: Vec<u32> = vec![0, 1, 2];
    let mesh_data = MeshData::new(
        vertices.clone(),
        indices.clone(),
        vec![Submesh::new(0, 3, 0)],
        vec![PbrMaterial::default()],
    );

    let mut gpu_mesh = GpuMesh::upload(ctx, mesh_data).expect("upload GpuMesh");
    gpu_mesh
        .register_bindless_ssbos(&mut pool)
        .expect("register GpuMesh bindless SSBOs");

    let vbo_handle = gpu_mesh.active_vbo_ssbo_handle();
    let ibo_handle = gpu_mesh.ibo_ssbo_handle();
    assert!(vbo_handle.is_valid());
    assert!(ibo_handle.is_valid());

    let expected_vbo_bytes: &[u8] = bytemuck::cast_slice(&vertices);
    let expected_ibo_bytes: &[u8] = bytemuck::cast_slice(&indices);
    let total_bytes = expected_vbo_bytes.len() + expected_ibo_bytes.len();
    let vbo_words = (expected_vbo_bytes.len() / 4) as u32;
    let ibo_words = (expected_ibo_bytes.len() / 4) as u32;

    let out_handle = pool
        .create_storage_buffer(total_bytes as u64, Some(&vec![0_u8; total_bytes]))
        .expect("create readback SSBO");

    let (layout, pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        20,
        SHADER_MESH_SSBO_READ,
    );
    let pc: [u32; 5] = [
        vbo_handle.raw(),
        ibo_handle.raw(),
        out_handle.raw(),
        vbo_words,
        ibo_words,
    ];
    let set0 = pool.descriptor_set();

    dev.submit_one_time(|cmd| {
        unsafe {
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set0],
                &[],
            );
            ctx.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            ctx.device
                .cmd_dispatch(cmd, vbo_words.max(ibo_words), 1, 1);
        }
        Ok(())
    })
    .expect("submit GpuMesh SSBO readback");

    let actual = pool
        .read_storage_buffer(out_handle, total_bytes)
        .expect("readback GpuMesh bytes");
    assert_eq!(
        &actual[..expected_vbo_bytes.len()],
        expected_vbo_bytes,
        "VBO SSBO readback must match CPU PbrVertex bytes identically"
    );
    assert_eq!(
        &actual[expected_vbo_bytes.len()..],
        expected_ibo_bytes,
        "IBO SSBO readback must match CPU index bytes identically"
    );

    gpu_mesh
        .unregister_bindless_ssbos(&mut pool)
        .expect("unregister GpuMesh SSBOs");
    let _ = pool.reclaim(FrameGeneration::ZERO).expect("reclaim");

    unsafe {
        ctx.device.destroy_pipeline(pipe, None);
        ctx.device.destroy_pipeline_layout(layout, None);
    }
    pool.destroy();
    gpu_mesh.destroy(&ctx.device);
    let _ = dev.destroy_device_and_assert_clean();
}

#[test]
fn r5_render_graph_buffer_barriers_and_indirect_count_and_dispatch() {
    let legacy_pass_json = r#"{
        "name": "legacy_pass",
        "kind": "Compute",
        "accesses": [],
        "color_attachments": [],
        "depth_stencil_attachment": null,
        "side_effect": true,
        "capture_output": false,
        "commands": []
    }"#;
    let legacy_pass: PassDesc =
        serde_json::from_str(legacy_pass_json).expect("legacy PassDesc JSON must deserialize");
    assert!(legacy_pass.buffer_accesses.is_empty());

    let Some(dev) = new_vvl_harness(true) else {
        return;
    };
    let ctx = dev.device_context();
    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");
    let mut executor = RenderGraphExecutor::new(ctx.clone());

    let tri_mesh_data = MeshData::new(
        vec![
            PbrVertex::new([-1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([3.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([-1.0, 3.0, 0.0], [0.0, 0.0, 1.0]),
        ],
        vec![0, 1, 2],
        vec![Submesh::new(0, 3, 0)],
        vec![PbrMaterial::default()],
    );
    let mut gpu_mesh = GpuMesh::upload(ctx, tri_mesh_data).expect("upload tri mesh");

    assert_eq!(core::mem::size_of::<GpuInstanceData>(), 96);
    let mut inst_raw = [0_u8; 96];
    let green_rgba: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    inst_raw[..16].copy_from_slice(bytemuck::bytes_of(&green_rgba));
    let mut inst_buf = GpuBuffer::new(
        ctx,
        96,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create Binding 1 instance buffer");
    inst_buf
        .write_bytes(&ctx.device, &inst_raw)
        .expect("write Binding 1 instance data");

    let draw_indirect_handle = pool
        .create_storage_buffer(32, Some(&[0_u8; 32]))
        .expect("draw indirect SSBO");
    let count_handle = pool
        .create_storage_buffer(16, Some(&[0_u8; 16]))
        .expect("count SSBO");
    let dispatch_indirect_handle = pool
        .create_storage_buffer(16, Some(&[0_u8; 16]))
        .expect("dispatch indirect SSBO");
    let dispatch_out_handle = pool
        .create_storage_buffer(16, Some(&[0_u8; 16]))
        .expect("dispatch out SSBO");

    let (prod_layout, prod_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        16,
        SHADER_INDIRECT_PRODUCER,
    );
    let (cons_layout, cons_pipe) = create_compute_pipeline(
        &ctx.device,
        pool.descriptor_set_layout(),
        8,
        SHADER_INDIRECT_CONSUMER,
    );

    let gfx_layout_info = vk::PipelineLayoutCreateInfo::default();
    let gfx_layout = unsafe {
        ctx.device
            .create_pipeline_layout(&gfx_layout_info, None)
    }
    .expect("gfx layout");
    let vert_mod = create_shader_module(&ctx.device, SHADER_INDIRECT_VERT).expect("vert mod");
    let frag_mod = create_shader_module(&ctx.device, SHADER_INDIRECT_FRAG).expect("frag mod");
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
    let bindings = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(core::mem::size_of::<PbrVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(core::mem::size_of::<GpuInstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let cb_att = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let cb =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(std::slice::from_ref(&cb_att));
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_formats = [vk::Format::R8G8B8A8_UNORM];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    let gp_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .dynamic_state(&ds)
        .layout(gfx_layout);
    let gfx_pipe = unsafe {
        ctx.device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
    }
    .expect("gfx pipeline")[0];
    unsafe {
        ctx.device.destroy_shader_module(vert_mod, None);
        ctx.device.destroy_shader_module(frag_mod, None);
    }

    let mut readback_buf = GpuBuffer::new(
        ctx,
        16 * 16 * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("readback buffer");

    let buffer_bindings: Vec<(BindlessBufferHandle, vk::Buffer)> = vec![
        (
            draw_indirect_handle,
            pool.storage_buffer_vk(draw_indirect_handle).unwrap(),
        ),
        (count_handle, pool.storage_buffer_vk(count_handle).unwrap()),
        (
            dispatch_indirect_handle,
            pool.storage_buffer_vk(dispatch_indirect_handle).unwrap(),
        ),
        (
            dispatch_out_handle,
            pool.storage_buffer_vk(dispatch_out_handle).unwrap(),
        ),
    ];

    let mut resolver = SimpleDrawResourceTable::default();
    let mesh_id = unbound_3d_render::MeshId::new(1);
    resolver.insert_mesh(
        mesh_id,
        MeshDrawBinding {
            vertex_buffer: Some(gpu_mesh.active_vbo()),
            vertex_buffer_offset: 0,
            index_buffer: Some(gpu_mesh.ibo()),
            index_buffer_offset: 0,
            index_type: vk::IndexType::UINT32,
            vertex_count: 3,
            index_count: 3,
            first_index: 0,
            vertex_offset: 0,
        },
    );
    for &(h, b) in &buffer_bindings {
        resolver.insert_buffer(h, b);
    }

    let cons_info = unbound_3d_render::CompiledPipelineInfo {
        pipeline: cons_pipe,
        layout: cons_layout,
        bind_point: vk::PipelineBindPoint::COMPUTE,
        push_constant_size: 8,
        push_constant_stages: vk::ShaderStageFlags::COMPUTE,
        cache_key: unbound_3d_render::ShaderPipelineCacheKey(0),
    };
    let gfx_info = unbound_3d_render::CompiledPipelineInfo {
        pipeline: gfx_pipe,
        layout: gfx_layout,
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        push_constant_size: 0,
        push_constant_stages: vk::ShaderStageFlags::empty(),
        cache_key: unbound_3d_render::ShaderPipelineCacheKey(1),
    };
    let set0 = pool.descriptor_set();

    for (draw_count_val, marker, expected_rgba) in [
        (0_u32, 0x1122_3344_u32, [0_u8, 0, 0, 255]),
        (1_u32, 0x5566_7788_u32, [0_u8, 255, 0, 255]),
    ] {
        pool.update_storage_buffer(dispatch_out_handle, &[0_u8; 16])
            .expect("zero dispatch_out");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "out_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::Absolute {
                width: 16,
                height: 16,
            },
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let out_canvas = plan.output_canvas;

        plan.add_pass(PassDesc {
            name: "compute_producer".to_owned(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(draw_indirect_handle, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(count_handle, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(dispatch_indirect_handle, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "compute_indirect_consumer".to_owned(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(
                    dispatch_indirect_handle,
                    PassBufferAccess::IndirectCommandRead,
                ),
                PassBufferBinding::whole(dispatch_out_handle, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "graphics_indirect_count".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: out_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: vec![
                PassBufferBinding::whole(
                    draw_indirect_handle,
                    PassBufferAccess::IndirectCommandRead,
                ),
                PassBufferBinding::whole(count_handle, PassBufferAccess::IndirectCommandRead),
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: out_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        let mut out_image = vk::Image::null();
        dev.submit_one_time(|cmd| {
            executor.execute_plan_with_buffers(
                cmd,
                &plan,
                16,
                16,
                &[],
                &buffer_bindings,
                |pass_ctx| match pass_ctx.pass_name {
                    "compute_producer" => {
                        let pc: [u32; 4] = [
                            draw_indirect_handle.raw(),
                            count_handle.raw(),
                            dispatch_indirect_handle.raw(),
                            draw_count_val,
                        ];
                        unsafe {
                            pass_ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                prod_pipe,
                            );
                            pass_ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                prod_layout,
                                0,
                                &[set0],
                                &[],
                            );
                            pass_ctx.device.cmd_push_constants(
                                pass_ctx.cmd,
                                prod_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&pc),
                            );
                            pass_ctx.device.cmd_dispatch(pass_ctx.cmd, 1, 1, 1);
                        }
                        Ok(PassExecutionStats::default())
                    }
                    "compute_indirect_consumer" => {
                        let pc: [u32; 2] = [dispatch_out_handle.raw(), marker];
                        let dispatch_cmd = DispatchComputeIndirectCommand {
                            pipeline: ShaderPipelineHandle::new(0),
                            push_constants: bytemuck::bytes_of(&pc).to_vec(),
                            indirect_buffer: dispatch_indirect_handle,
                            offset_bytes: 0,
                        };
                        unsafe {
                            pass_ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                cons_layout,
                                0,
                                &[set0],
                                &[],
                            );
                        }
                        record_dispatch_compute_indirect(
                            pass_ctx.device,
                            pass_ctx.cmd,
                            &cons_info,
                            &dispatch_cmd,
                            &resolver,
                        )?;
                        Ok(PassExecutionStats::default())
                    }
                    "graphics_indirect_count" => {
                        out_image = pass_ctx.canvas(out_canvas).expect("resolved canvas").image;
                        unsafe {
                            pass_ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                gfx_pipe,
                            );
                            pass_ctx.device.cmd_bind_vertex_buffers(
                                pass_ctx.cmd,
                                1,
                                &[inst_buf.buffer],
                                &[0],
                            );
                        }
                        let prim = DrawPrimitive::IndirectCount {
                            mesh_id,
                            indirect_buffer: draw_indirect_handle,
                            indirect_offset_bytes: 0,
                            count_buffer: count_handle,
                            count_offset_bytes: 0,
                            max_draw_count: 1,
                            stride_bytes: core::mem::size_of::<vk::DrawIndexedIndirectCommand>()
                                as u32,
                        };
                        record_draw_primitive(
                            pass_ctx.device,
                            pass_ctx.cmd,
                            &gfx_info,
                            &prim,
                            &[],
                            &resolver,
                        )?;
                        Ok(PassExecutionStats::default())
                    }
                    other => panic!("unexpected pass {other}"),
                },
            )?;

            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: out_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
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
                    width: 16,
                    height: 16,
                    depth: 1,
                });
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    out_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf.buffer,
                    &[region],
                );
            }
            Ok(())
        })
        .expect("submit indirect count + dispatch graph");

        let out_bytes = pool
            .read_storage_buffer(dispatch_out_handle, 4)
            .expect("read dispatch_out");
        let got_marker = u32::from_le_bytes(out_bytes[..4].try_into().unwrap());
        assert_eq!(
            got_marker, marker,
            "DispatchComputeIndirect must execute GPU-written workgroup count"
        );

        let pixels = readback_buf
            .read_bytes(&ctx.device, 16 * 16 * 4)
            .expect("readback pixels");
        let center_idx = (8 * 16 + 8) * 4;
        assert_eq!(
            &pixels[center_idx..center_idx + 4],
            &expected_rgba,
            "IndirectCount draw_count={draw_count_val} center pixel mismatch"
        );
    }

    unsafe {
        ctx.device.destroy_pipeline(prod_pipe, None);
        ctx.device.destroy_pipeline_layout(prod_layout, None);
        ctx.device.destroy_pipeline(cons_pipe, None);
        ctx.device.destroy_pipeline_layout(cons_layout, None);
        ctx.device.destroy_pipeline(gfx_pipe, None);
        ctx.device.destroy_pipeline_layout(gfx_layout, None);
    }
    readback_buf.destroy(&ctx.device);
    inst_buf.destroy(&ctx.device);
    executor.destroy();
    pool.destroy();
    gpu_mesh.destroy(&ctx.device);
    let _ = dev.destroy_device_and_assert_clean();
}
