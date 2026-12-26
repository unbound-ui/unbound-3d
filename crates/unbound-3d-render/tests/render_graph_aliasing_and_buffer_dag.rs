use std::collections::BTreeMap;

use ash::vk;
use unbound_3d_render::contract::bindless::BindlessBufferHandle;
use unbound_3d_render::contract::pass_desc::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, LoadOp, PassBufferAccess, PassBufferBinding, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, StoreOp,
};
use unbound_3d_render::contract::strategy::StrategyFramePlan;
use unbound_3d_render::render_graph::aliasing::{
    MemoryAliasingInput, TransientResourceKind, plan_transient_memory_aliasing,
};
use unbound_3d_render::render_graph::{
    BufferResourceState, CompiledRenderGraph, PassExecutionStats, RenderGraphBuilder,
    RenderGraphExecutor, ResourceId, ResourceState,
};
use unbound_3d_render::vk_helpers::{GpuBuffer, ImageBarrierDesc, cmd_transition_image};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};

fn read_host_visible_buffer(device: &ash::Device, buf: &GpuBuffer, byte_len: usize) -> Vec<u8> {
    buf.read_bytes(device, byte_len)
        .expect("read host visible buffer")
}

#[test]
fn planner_determinism_and_mixed_image_buffer_pool_separation() {
    let inputs = vec![
        MemoryAliasingInput {
            resource: ResourceId(0),
            name: "hdr_a".to_owned(),
            kind: TransientResourceKind::Image,
            first_pass: 0,
            last_pass: 1,
            size_bytes: 8 * 1024 * 1024,
            alignment_bytes: 65_536,
            memory_type_bits: 0x3,
            memory_pool_key: 0,
        },
        MemoryAliasingInput {
            resource: ResourceId(1),
            name: "ldr_b".to_owned(),
            kind: TransientResourceKind::Image,
            first_pass: 2,
            last_pass: 3,
            size_bytes: 4 * 1024 * 1024,
            alignment_bytes: 65_536,
            memory_type_bits: 0x3,
            memory_pool_key: 0,
        },
        MemoryAliasingInput {
            resource: ResourceId(2),
            name: "ldr_c".to_owned(),
            kind: TransientResourceKind::Image,
            first_pass: 2,
            last_pass: 4,
            size_bytes: 4 * 1024 * 1024,
            alignment_bytes: 65_536,
            memory_type_bits: 0x3,
            memory_pool_key: 0,
        },
        MemoryAliasingInput {
            resource: ResourceId(3),
            name: "buf_early".to_owned(),
            kind: TransientResourceKind::Buffer,
            first_pass: 0,
            last_pass: 1,
            size_bytes: 2 * 1024 * 1024,
            alignment_bytes: 256,
            memory_type_bits: 0x3,
            memory_pool_key: 1,
        },
        MemoryAliasingInput {
            resource: ResourceId(4),
            name: "buf_late".to_owned(),
            kind: TransientResourceKind::Buffer,
            first_pass: 3,
            last_pass: 4,
            size_bytes: 2 * 1024 * 1024,
            alignment_bytes: 256,
            memory_type_bits: 0x3,
            memory_pool_key: 1,
        },
    ];

    let plan_a = plan_transient_memory_aliasing(&inputs);
    let mut reversed = inputs.clone();
    reversed.reverse();
    let plan_b = plan_transient_memory_aliasing(&reversed);
    assert_eq!(
        plan_a, plan_b,
        "aliasing plan must be deterministic regardless of input order"
    );

    assert_eq!(
        plan_a.heaps.len(),
        2,
        "image pool and buffer pool must use separate heaps"
    );
    assert_eq!(plan_a.stats.unaliased_total_bytes, 20 * 1024 * 1024);
    assert_eq!(plan_a.stats.aliased_peak_bytes, 10 * 1024 * 1024);
    assert_eq!(plan_a.stats.saved_bytes, 10 * 1024 * 1024);
    assert_eq!(plan_a.stats.savings_permille, 500);

    let alloc_b = plan_a.allocation_of(ResourceId(1)).expect("ldr_b");
    let alloc_c = plan_a.allocation_of(ResourceId(2)).expect("ldr_c");
    assert_eq!(alloc_b.offset_bytes, 0);
    assert_eq!(alloc_c.offset_bytes, 4 * 1024 * 1024);
    assert_eq!(alloc_b.aliased_predecessors, vec![ResourceId(0)]);
    assert_eq!(alloc_c.aliased_predecessors, vec![ResourceId(0)]);
    assert_eq!(plan_a.predecessors_of(ResourceId(4)), &[ResourceId(3)]);
}

#[test]
fn render_graph_builder_transient_buffer_aliasing_and_war_barriers() {
    let mut builder = RenderGraphBuilder::new();
    let buf_a = builder.create_transient_buffer("buf_a", 65_536, 256);
    let buf_b = builder.create_transient_buffer("buf_b", 65_536, 256);
    let out = builder.import_image("out", vk::ImageAspectFlags::COLOR, ResourceState::Undefined);

    let p0 = builder
        .add_pass("fill_a")
        .write_buffer(buf_a, BufferResourceState::TransferDst)
        .build();
    let p1 = builder
        .add_pass("read_a_1")
        .read_buffer(buf_a, BufferResourceState::ComputeShaderRead)
        .side_effect()
        .build();
    let p2 = builder
        .add_pass("read_a_2")
        .read_buffer(buf_a, BufferResourceState::GraphicsShaderRead)
        .side_effect()
        .build();
    let p3 = builder
        .add_pass("fill_b")
        .write_buffer(buf_b, BufferResourceState::ComputeShaderWrite)
        .build();
    let p4 = builder
        .add_pass("consume_b")
        .read_buffer(buf_b, BufferResourceState::GraphicsShaderRead)
        .write(out, ResourceState::ColorAttachmentWrite)
        .side_effect()
        .build();

    let compiled = builder.compile().expect("mixed buffer graph must compile");
    assert_eq!(compiled.execution_order().len(), 5);
    assert!(compiled.is_pass_executed(p0));
    assert!(compiled.is_pass_executed(p1));
    assert!(compiled.is_pass_executed(p2));
    assert!(compiled.is_pass_executed(p3));
    assert!(compiled.is_pass_executed(p4));

    let raw_barriers = compiled.buffer_barriers_for_pass(p4);
    assert_eq!(raw_barriers.len(), 1);
    assert_eq!(raw_barriers[0].resource, buf_b);
    assert_eq!(
        raw_barriers[0].old_state,
        BufferResourceState::ComputeShaderWrite
    );
    assert_eq!(
        raw_barriers[0].new_state,
        BufferResourceState::GraphicsShaderRead
    );
}

#[test]
fn lavapipe_vvl_same_format_transient_aliasing_saves_vram_with_zero_vvl_errors() {
    let Some(vdev) =
        VvlLavapipeHarness::try_new(VvlHarnessConfig::new("unbound-3d-aliasing-vvl"))
    else {
        return;
    };
    let ctx = vdev.device_context();

    let width = 128_u32;
    let height = 128_u32;

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST | CanvasUsage::TRANSFER_SRC,
    });
    let output_id = plan.output_canvas;
    let stage_a = plan.add_canvas(CanvasDesc {
        name: "stage_a".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });
    let mid_keep = plan.add_canvas(CanvasDesc {
        name: "mid_keep".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST | CanvasUsage::TRANSFER_SRC,
    });
    let stage_c = plan.add_canvas(CanvasDesc {
        name: "stage_c".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });

    plan.add_pass(PassDesc {
        name: "clear_stage_a".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: stage_a,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: stage_a,
            load_op: LoadOp::Clear([1.0, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "copy_a_to_mid".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: stage_a,
                access: PassResourceAccess::TransferSrc,
            },
            PassResourceBinding {
                canvas: mid_keep,
                access: PassResourceAccess::TransferDst,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "clear_stage_c".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: mid_keep,
                access: PassResourceAccess::TransferSrc,
            },
            PassResourceBinding {
                canvas: stage_c,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: stage_c,
            load_op: LoadOp::Clear([0.0, 1.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "copy_c_to_out".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: stage_c,
                access: PassResourceAccess::TransferSrc,
            },
            PassResourceBinding {
                canvas: output_id,
                access: PassResourceAccess::TransferDst,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let compiled = CompiledRenderGraph::from_strategy_plan(&plan, width, height, &BTreeMap::new())
        .expect("plan must compile");
    let res_a = compiled.canvas_resource_id(stage_a).expect("res_a");
    let res_c = compiled.canvas_resource_id(stage_c).expect("res_c");
    assert_eq!(
        compiled.alias_slot_of(res_a),
        compiled.alias_slot_of(res_c),
        "non-overlapping same-format stage_a and stage_c must share transient alias slot"
    );
    assert!(
        compiled.memory_aliasing_plan().stats.saved_bytes > 0,
        "compiled aliasing plan must report VRAM savings"
    );

    let mut executor = RenderGraphExecutor::new(ctx.clone());
    let byte_len = (width as usize) * (height as usize) * 4;
    let mut readback = GpuBuffer::new(
        ctx,
        byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback buffer");

    for _frame in 0..3 {
        let mut out_image = vk::Image::null();
        vdev.submit_one_time(|cmd| {
            executor.execute_plan(cmd, &plan, width, height, &[], |pass_ctx| {
                let copy_region = vk::ImageCopy {
                    src_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    },
                };
                match pass_ctx.pass_name {
                    "copy_a_to_mid" => {
                        let a = pass_ctx.canvas(stage_a).expect("stage_a");
                        let m = pass_ctx.canvas(mid_keep).expect("mid_keep");
                        unsafe {
                            pass_ctx.device.cmd_copy_image(
                                pass_ctx.cmd,
                                a.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                m.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                std::slice::from_ref(&copy_region),
                            );
                        }
                    }
                    "copy_c_to_out" => {
                        let c = pass_ctx.canvas(stage_c).expect("stage_c");
                        let o = pass_ctx.canvas(output_id).expect("output");
                        out_image = o.image;
                        unsafe {
                            pass_ctx.device.cmd_copy_image(
                                pass_ctx.cmd,
                                c.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                o.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                std::slice::from_ref(&copy_region),
                            );
                        }
                    }
                    _ => {}
                }
                Ok(PassExecutionStats::default())
            })?;

            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: out_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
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
                    width,
                    height,
                    depth: 1,
                });
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    out_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback.buffer,
                    std::slice::from_ref(&region),
                );
            }
            Ok(())
        })
        .expect("submit aliased frame");

        let pixels = read_host_visible_buffer(&ctx.device, &readback, byte_len);
        assert_eq!(
            &pixels[0..4],
            &[0, 255, 0, 255],
            "output pixel must match stage_c green"
        );
    }

    assert!(
        executor.vram_bytes() < executor.unaliased_transient_vram_bytes(),
        "aliased vram {} must be strictly less than unaliased {}",
        executor.vram_bytes(),
        executor.unaliased_transient_vram_bytes()
    );

    readback.destroy(&ctx.device);
    executor.destroy();
    vdev.assert_zero_vvl_errors("same-format transient aliasing");
    let _ = vdev.destroy_device_and_assert_clean();
}

#[test]
fn lavapipe_vvl_cross_format_heap_aliasing_and_buffer_dag_zero_vvl_errors() {
    let Some(vdev) =
        VvlLavapipeHarness::try_new(VvlHarnessConfig::new("unbound-3d-aliasing-vvl"))
    else {
        return;
    };
    let ctx = vdev.device_context();

    let width = 128_u32;
    let height = 128_u32;
    let sync_handle = BindlessBufferHandle(42);
    let verify_handle = BindlessBufferHandle(43);

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST | CanvasUsage::TRANSFER_SRC,
    });
    let output_id = plan.output_canvas;
    let hdr_temp = plan.add_canvas(CanvasDesc {
        name: "hdr_temp".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });
    let ldr_temp = plan.add_canvas(CanvasDesc {
        name: "ldr_temp".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });

    plan.add_pass(PassDesc {
        name: "clear_hdr".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: hdr_temp,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: hdr_temp,
            load_op: LoadOp::Clear([0.5, 0.25, 0.75, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "read_hdr_and_fill_buf".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![PassResourceBinding {
            canvas: hdr_temp,
            access: PassResourceAccess::TransferSrc,
        }],
        buffer_accesses: vec![PassBufferBinding {
            buffer: sync_handle,
            access: PassBufferAccess::TransferDst,
            offset_bytes: 0,
            size_bytes: 0,
        }],
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "clear_ldr_after_buf".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: ldr_temp,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: vec![PassBufferBinding {
            buffer: sync_handle,
            access: PassBufferAccess::TransferSrc,
            offset_bytes: 0,
            size_bytes: 0,
        }],
        color_attachments: vec![ColorAttachmentDesc {
            canvas: ldr_temp,
            load_op: LoadOp::Clear([0.0, 0.0, 1.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "copy_ldr_to_out".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: ldr_temp,
                access: PassResourceAccess::TransferSrc,
            },
            PassResourceBinding {
                canvas: output_id,
                access: PassResourceAccess::TransferDst,
            },
        ],
        buffer_accesses: vec![
            PassBufferBinding {
                buffer: sync_handle,
                access: PassBufferAccess::TransferSrc,
                offset_bytes: 0,
                size_bytes: 0,
            },
            PassBufferBinding {
                buffer: verify_handle,
                access: PassBufferAccess::TransferDst,
                offset_bytes: 0,
                size_bytes: 0,
            },
        ],
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let compiled = CompiledRenderGraph::from_strategy_plan(&plan, width, height, &BTreeMap::new())
        .expect("cross-format buffer DAG plan must compile");
    assert_eq!(
        compiled.executed_pass_names(),
        vec![
            "clear_hdr",
            "read_hdr_and_fill_buf",
            "clear_ldr_after_buf",
            "copy_ldr_to_out",
        ],
        "buffer DAG must preserve producer-to-consumer execution order"
    );

    let mut sync_buf = GpuBuffer::new(
        ctx,
        256,
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .expect("create sync_buf");
    let mut verify_buf = GpuBuffer::new(
        ctx,
        256,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create verify_buf");
    let mut hdr_scratch = GpuBuffer::new(
        ctx,
        (width as vk::DeviceSize) * (height as vk::DeviceSize) * 8,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .expect("create hdr_scratch");
    let out_byte_len = (width as usize) * (height as usize) * 4;
    let mut out_readback = GpuBuffer::new(
        ctx,
        out_byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create out_readback");

    let mut executor = RenderGraphExecutor::new(ctx.clone());
    let mut out_image = vk::Image::null();

    vdev.submit_one_time(|cmd| {
        executor.execute_plan_with_buffers(
            cmd,
            &plan,
            width,
            height,
            &[],
            &[
                (sync_handle, sync_buf.buffer),
                (verify_handle, verify_buf.buffer),
            ],
            |pass_ctx| {
                match pass_ctx.pass_name {
                    "read_hdr_and_fill_buf" => {
                        let hdr = pass_ctx.canvas(hdr_temp).expect("hdr_temp");
                        let region = vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width,
                                height,
                                depth: 1,
                            });
                        unsafe {
                            pass_ctx.device.cmd_copy_image_to_buffer(
                                pass_ctx.cmd,
                                hdr.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                hdr_scratch.buffer,
                                std::slice::from_ref(&region),
                            );
                            pass_ctx.device.cmd_fill_buffer(
                                pass_ctx.cmd,
                                sync_buf.buffer,
                                0,
                                256,
                                0x1122_3344,
                            );
                        }
                    }
                    "clear_ldr_after_buf" => {}
                    "copy_ldr_to_out" => {
                        let copy_buf = vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: 0,
                            size: 256,
                        };
                        let ldr = pass_ctx.canvas(ldr_temp).expect("ldr_temp");
                        let out = pass_ctx.canvas(output_id).expect("output");
                        out_image = out.image;
                        let copy_img = vk::ImageCopy {
                            src_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            src_offset: vk::Offset3D::default(),
                            dst_subresource: vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            },
                            dst_offset: vk::Offset3D::default(),
                            extent: vk::Extent3D {
                                width,
                                height,
                                depth: 1,
                            },
                        };
                        unsafe {
                            pass_ctx.device.cmd_copy_buffer(
                                pass_ctx.cmd,
                                sync_buf.buffer,
                                verify_buf.buffer,
                                std::slice::from_ref(&copy_buf),
                            );
                            pass_ctx.device.cmd_copy_image(
                                pass_ctx.cmd,
                                ldr.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                out.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                std::slice::from_ref(&copy_img),
                            );
                        }
                    }
                    _ => {}
                }
                Ok(PassExecutionStats::default())
            },
        )?;

        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: out_image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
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
                width,
                height,
                depth: 1,
            });
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                out_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                out_readback.buffer,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    })
    .expect("submit cross-format aliased frame");

    let verify_bytes = read_host_visible_buffer(&ctx.device, &verify_buf, 16);
    let first_word = u32::from_le_bytes([
        verify_bytes[0],
        verify_bytes[1],
        verify_bytes[2],
        verify_bytes[3],
    ]);
    assert_eq!(
        first_word, 0x1122_3344,
        "buffer DAG fill/copy must propagate"
    );

    let out_pixels = read_host_visible_buffer(&ctx.device, &out_readback, out_byte_len);
    assert_eq!(
        &out_pixels[0..4],
        &[0, 0, 255, 255],
        "aliased ldr_temp output pixel must be solid blue"
    );

    assert!(
        executor.vram_bytes() < executor.unaliased_transient_vram_bytes(),
        "cross-format physical heap aliasing must save VRAM: actual={} vs unaliased={}",
        executor.vram_bytes(),
        executor.unaliased_transient_vram_bytes()
    );
    assert!(
        executor.last_memory_aliasing_plan().stats.saved_bytes > 0,
        "physical memory aliasing plan must record non-zero saved bytes"
    );

    out_readback.destroy(&ctx.device);
    hdr_scratch.destroy(&ctx.device);
    verify_buf.destroy(&ctx.device);
    sync_buf.destroy(&ctx.device);
    executor.destroy();
    vdev.assert_zero_vvl_errors("cross-format heap aliasing and buffer DAG");
    let _ = vdev.destroy_device_and_assert_clean();
}
