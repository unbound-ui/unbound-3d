use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_render::contract::pass_desc::CanvasFormat;
use unbound_3d_render::contract::shader_pipeline::{
    DepthState, GraphicsPipelineDesc, PolygonMode, PrimitiveTopology, ShaderModuleDesc,
    ShaderPipelineDesc, ShaderReflectionDesc, ShaderStage, StencilState, VertexInputLayout,
};
use unbound_3d_render::shader_pipeline::cache_store::{
    PIPELINE_CACHE_FORMAT_VERSION, PIPELINE_CACHE_HEADER_SIZE, PIPELINE_CACHE_MAGIC,
    PipelineCacheInvalidateReason, PipelineCacheLoadOutcome, load_pipeline_cache_validated,
    save_pipeline_cache_atomic,
};
use unbound_3d_render::shader_pipeline::{
    ShaderPipelineCache, build_pipeline_layout, default_push_constant_stages,
};
use unbound_3d_render::vk_helpers::{GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

#[rustfmt::skip]
const VERT_ONLY_BASE_INSTANCE_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x0000002b, 0x00000000, 0x00020011, 0x0000114b, 0x00020011,
    0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0009000f, 0x00000000, 0x00000001, 0x6e69616d,
    0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00000005, 0x00030003, 0x0000000b, 0x00000001,
    0x00030005, 0x00000006, 0x00736f70, 0x00090005, 0x00000007, 0x74726556, 0x68737550, 0x736e6f43,
    0x746e6174, 0x74735f73, 0x30333464, 0x00000000, 0x00070006, 0x00000007, 0x00000000, 0x7366666f,
    0x735f7465, 0x656c6163, 0x00000000, 0x00030005, 0x00000002, 0x00006370, 0x00040005, 0x00000001,
    0x6e69616d, 0x00000000, 0x00040047, 0x00000005, 0x0000000b, 0x00001148, 0x00040047, 0x00000004,
    0x0000000b, 0x0000002a, 0x00030047, 0x00000007, 0x00000002, 0x00050048, 0x00000007, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x00000003, 0x0000000b, 0x00000000, 0x00020013, 0x00000008,
    0x00030021, 0x00000009, 0x00000008, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x00040020,
    0x0000000b, 0x00000001, 0x0000000a, 0x00040015, 0x0000000c, 0x00000020, 0x00000000, 0x00020014,
    0x0000000d, 0x0004002b, 0x0000000c, 0x0000000e, 0x00000001, 0x00030016, 0x0000000f, 0x00000020,
    0x0004002b, 0x0000000f, 0x00000010, 0xbf800000, 0x0004002b, 0x0000000f, 0x00000011, 0x40400000,
    0x0004002b, 0x0000000c, 0x00000012, 0x00000002, 0x00040017, 0x00000013, 0x0000000f, 0x00000002,
    0x00040017, 0x00000014, 0x0000000f, 0x00000004, 0x0003001e, 0x00000007, 0x00000014, 0x00040020,
    0x00000015, 0x00000009, 0x00000007, 0x0004002b, 0x0000000a, 0x00000016, 0x00000000, 0x00040020,
    0x00000017, 0x00000009, 0x00000014, 0x0004002b, 0x0000000f, 0x00000018, 0x3f000000, 0x0004002b,
    0x0000000f, 0x00000019, 0x3f800000, 0x00040020, 0x0000001a, 0x00000003, 0x00000014, 0x0004003b,
    0x0000000b, 0x00000005, 0x00000001, 0x0004003b, 0x0000000b, 0x00000004, 0x00000001, 0x0004003b,
    0x00000015, 0x00000002, 0x00000009, 0x0004003b, 0x0000001a, 0x00000003, 0x00000003, 0x00050036,
    0x00000008, 0x00000001, 0x00000000, 0x00000009, 0x000200f8, 0x0000001b, 0x0004003d, 0x0000000a,
    0x0000001c, 0x00000005, 0x0004003d, 0x0000000a, 0x0000001d, 0x00000004, 0x00050082, 0x0000000a,
    0x0000001e, 0x0000001d, 0x0000001c, 0x0004007c, 0x0000000c, 0x0000001f, 0x0000001e, 0x000500aa,
    0x0000000d, 0x00000020, 0x0000001f, 0x0000000e, 0x000600a9, 0x0000000f, 0x00000021, 0x00000020,
    0x00000011, 0x00000010, 0x000500aa, 0x0000000d, 0x00000022, 0x0000001f, 0x00000012, 0x000600a9,
    0x0000000f, 0x00000023, 0x00000022, 0x00000011, 0x00000010, 0x00050050, 0x00000013, 0x00000006,
    0x00000021, 0x00000023, 0x00050041, 0x00000017, 0x00000024, 0x00000002, 0x00000016, 0x0004003d,
    0x00000014, 0x00000025, 0x00000024, 0x00050051, 0x0000000f, 0x00000026, 0x00000025, 0x00000002,
    0x0005008e, 0x00000013, 0x00000027, 0x00000006, 0x00000026, 0x0007004f, 0x00000013, 0x00000028,
    0x00000025, 0x00000025, 0x00000000, 0x00000001, 0x00050081, 0x00000013, 0x00000029, 0x00000027,
    0x00000028, 0x00060050, 0x00000014, 0x0000002a, 0x00000029, 0x00000018, 0x00000019, 0x0003003e,
    0x00000003, 0x0000002a, 0x000100fd, 0x00010038,
];

fn unique_temp_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "u3d_pipeline_cache_{label}_{}_{seq}",
        std::process::id()
    ))
}

fn sample_graphics_pipeline_desc() -> ShaderPipelineDesc {
    let vert_mod = ShaderModuleDesc {
        stage: ShaderStage::Vertex,
        entry_point: "main".to_owned(),
        spirv_words: VERT_ONLY_BASE_INSTANCE_SPV.to_vec(),
        source_label: "pipeline_cache_vert_only".to_owned(),
        reflection: ShaderReflectionDesc::default(),
    };
    ShaderPipelineDesc::Graphics(Box::new(GraphicsPipelineDesc {
        vertex_shader: vert_mod,
        fragment_shader: None,
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_states: Vec::new(),
        color_formats: Vec::new(),
        depth_stencil_format: Some(CanvasFormat::D32Float),
        msaa_samples: 1,
        push_constant_size: 16,
    }))
}

#[test]
fn pipeline_cache_export_atomic_save_and_validated_reload_zero_vvl() {
    let Some(dev) =
        VvlLavapipeHarness::try_new(VvlHarnessConfig::new("pipeline-cache-persist-e2e"))
    else {
        return;
    };
    let ctx = dev.device_context();
    let desc = sample_graphics_pipeline_desc();
    let stages = default_push_constant_stages(&desc);
    let layout =
        build_pipeline_layout(&ctx.device, &[], 16, stages).expect("build pipeline layout");

    let mut producer_cache = ShaderPipelineCache::new(&ctx.device).expect("create producer cache");
    let first = producer_cache
        .get_or_create(ctx, &desc, layout)
        .expect("compile pipeline in producer cache");
    assert_ne!(first.pipeline, vk::Pipeline::null());

    let exported = producer_cache
        .export_persisted_bytes(ctx)
        .expect("export persisted pipeline cache bytes");
    assert!(exported.len() > PIPELINE_CACHE_HEADER_SIZE);

    let dir = unique_temp_dir("roundtrip");
    let cache_path = dir.join("vk_pipeline_cache.u3d");
    save_pipeline_cache_atomic(&cache_path, &exported).expect("atomic save pipeline cache");

    let loaded = load_pipeline_cache_validated(&cache_path, &ctx.device_properties);
    assert_eq!(loaded.outcome, PipelineCacheLoadOutcome::Loaded);
    let header = loaded.header.expect("header present on loaded cache");
    assert_eq!(header.magic, PIPELINE_CACHE_MAGIC);
    assert_eq!(header.format_version, PIPELINE_CACHE_FORMAT_VERSION);
    assert_eq!(header.vendor_id, ctx.device_properties.vendor_id);
    assert_eq!(header.device_id, ctx.device_properties.device_id);
    assert_eq!(
        header.pipeline_cache_uuid,
        ctx.device_properties.pipeline_cache_uuid
    );
    let persisted_bytes = loaded
        .persisted_bytes
        .as_deref()
        .expect("persisted bytes present");

    let mut consumer_cache = ShaderPipelineCache::new_with_persisted_bytes(ctx, persisted_bytes)
        .expect("create consumer cache from persisted bytes");
    assert_eq!(
        consumer_cache.load_outcome(),
        PipelineCacheLoadOutcome::Loaded
    );
    let second = consumer_cache
        .get_or_create(ctx, &desc, layout)
        .expect("compile pipeline from persisted cache");
    assert_ne!(second.pipeline, vk::Pipeline::null());

    let mut depth_img = GpuImage::new(
        ctx,
        ImageDesc {
            width: 16,
            height: 16,
            format: vk::Format::D32_SFLOAT,
            usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            aspect: vk::ImageAspectFlags::DEPTH,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create depth image");

    let pc_data: [f32; 4] = [0.0, 0.0, 1.0, 0.0];
    dev.submit_one_time(|cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: depth_img.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let depth_att = vk::RenderingAttachmentInfo::default()
            .image_view(depth_img.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0,
                },
            });
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 16,
                height: 16,
            },
        };
        let rendering_info = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .depth_attachment(&depth_att);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        // SAFETY: Valid recording command buffer, dynamic rendering attachments, and bound pipeline.
        unsafe {
            ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            ctx.device
                .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            ctx.device
                .cmd_set_scissor(cmd, 0, std::slice::from_ref(&render_area));
            ctx.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, second.pipeline);
            ctx.device.cmd_push_constants(
                cmd,
                layout,
                second.push_constant_stages,
                0,
                bytemuck::bytes_of(&pc_data),
            );
            ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
            ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("execute draw with persisted pipeline cache");

    depth_img.destroy(&ctx.device);
    consumer_cache.destroy(&ctx.device);
    producer_cache.destroy(&ctx.device);
    // SAFETY: All pipelines using layout have been destroyed above.
    unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
    let _ = std::fs::remove_dir_all(&dir);

    dev.assert_zero_vvl_errors("pipeline cache export, atomic save, reload, and draw");
    let (errors, _warnings) = dev.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}

#[test]
fn pipeline_cache_crc_corruption_and_uuid_mismatch_fallback_zero_vvl() {
    let Some(dev) =
        VvlLavapipeHarness::try_new(VvlHarnessConfig::new("pipeline-cache-fallback-e2e"))
    else {
        return;
    };
    let ctx = dev.device_context();
    let desc = sample_graphics_pipeline_desc();
    let stages = default_push_constant_stages(&desc);
    let layout =
        build_pipeline_layout(&ctx.device, &[], 16, stages).expect("build pipeline layout");

    let mut producer_cache = ShaderPipelineCache::new(&ctx.device).expect("create producer cache");
    let _ = producer_cache
        .get_or_create(ctx, &desc, layout)
        .expect("compile baseline pipeline");
    let exported = producer_cache
        .export_persisted_bytes(ctx)
        .expect("export persisted bytes");
    assert!(exported.len() > PIPELINE_CACHE_HEADER_SIZE);

    let dir = unique_temp_dir("fallback");
    let crc_path = dir.join("corrupted_crc.u3d");
    let mut corrupted_crc = exported.clone();
    let last_idx = corrupted_crc.len() - 1;
    corrupted_crc[last_idx] ^= 0xA5;
    save_pipeline_cache_atomic(&crc_path, &corrupted_crc).expect("save corrupted crc file");

    let crc_load = load_pipeline_cache_validated(&crc_path, &ctx.device_properties);
    assert!(matches!(
        crc_load.outcome,
        PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::CrcMismatch { .. })
    ));
    assert!(crc_load.persisted_bytes.is_none());

    let mut crc_fallback_cache = ShaderPipelineCache::new_with_persisted_bytes(ctx, &corrupted_crc)
        .expect("fallback cache creation on CRC corruption");
    assert!(matches!(
        crc_fallback_cache.load_outcome(),
        PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::CrcMismatch { .. })
    ));
    let compiled_after_crc = crc_fallback_cache
        .get_or_create(ctx, &desc, layout)
        .expect("compile pipeline after CRC fallback");
    assert_ne!(compiled_after_crc.pipeline, vk::Pipeline::null());

    let uuid_path = dir.join("mismatched_uuid.u3d");
    let mut mutated_uuid = exported;
    mutated_uuid[20] ^= 0xFF;
    save_pipeline_cache_atomic(&uuid_path, &mutated_uuid).expect("save mismatched uuid file");

    let uuid_load = load_pipeline_cache_validated(&uuid_path, &ctx.device_properties);
    assert_eq!(
        uuid_load.outcome,
        PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::PipelineCacheUuidMismatch)
    );
    assert!(uuid_load.persisted_bytes.is_none());

    let mut uuid_fallback_cache = ShaderPipelineCache::new_with_persisted_bytes(ctx, &mutated_uuid)
        .expect("fallback cache creation on UUID mismatch");
    assert_eq!(
        uuid_fallback_cache.load_outcome(),
        PipelineCacheLoadOutcome::Rebuilt(PipelineCacheInvalidateReason::PipelineCacheUuidMismatch)
    );
    let compiled_after_uuid = uuid_fallback_cache
        .get_or_create(ctx, &desc, layout)
        .expect("compile pipeline after UUID mismatch fallback");
    assert_ne!(compiled_after_uuid.pipeline, vk::Pipeline::null());

    uuid_fallback_cache.destroy(&ctx.device);
    crc_fallback_cache.destroy(&ctx.device);
    producer_cache.destroy(&ctx.device);
    // SAFETY: All pipelines using layout have been destroyed above.
    unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
    let _ = std::fs::remove_dir_all(&dir);

    dev.assert_zero_vvl_errors("pipeline cache CRC corruption and UUID mismatch fallbacks");
    let (errors, _warnings) = dev.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}
