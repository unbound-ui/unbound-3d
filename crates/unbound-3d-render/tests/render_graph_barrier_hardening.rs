use std::collections::BTreeMap;

use ash::vk::{self, Handle};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, CompiledRenderGraph, HeadlessDevice, LoadOp, PassDesc, PassExecutionStats,
    PassKind, PassResourceAccess, PassResourceBinding, PlannedBarrier, RenderError,
    RenderGraphBuilder, RenderGraphError, RenderGraphExecutor, ResolvedCanvas, ResourceId,
    ResourceState, StoreOp, StrategyFramePlan,
};

fn make_rgba8_canvas(name: &str, usage: CanvasUsage) -> CanvasDesc {
    CanvasDesc {
        name: name.to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage,
    }
}

fn assert_rgba_approx(actual: [u8; 4], expected: [u8; 4], tol: u8, label: &str) {
    for c in 0..4 {
        let diff = actual[c].abs_diff(expected[c]);
        assert!(
            diff <= tol,
            "{label}: channel {c} mismatch actual={actual:?} expected={expected:?} (tol={tol})"
        );
    }
}

#[test]
fn readonly_shared_sampled_barrier_merges_fragment_and_compute_readers_and_preserves_war_stages() {
    let mut builder = RenderGraphBuilder::new();
    let shared = builder.create_transient_image("shared_hdr", vk::ImageAspectFlags::COLOR);
    let tmp_a = builder.create_transient_image("tmp_a", vk::ImageAspectFlags::COLOR);
    let tmp_b = builder.create_transient_image("tmp_b", vk::ImageAspectFlags::COLOR);
    let out = builder.import_image("out", vk::ImageAspectFlags::COLOR, ResourceState::Undefined);

    let producer = builder
        .add_pass("producer")
        .write(shared, ResourceState::ColorAttachmentWrite)
        .build();
    let frag_reader = builder
        .add_pass("frag_reader")
        .read(shared, ResourceState::FragmentShaderRead)
        .write(tmp_a, ResourceState::ColorAttachmentWrite)
        .build();
    let comp_reader = builder
        .add_compute_pass("comp_reader")
        .read(shared, ResourceState::ComputeShaderRead)
        .read(tmp_a, ResourceState::ComputeShaderRead)
        .write(tmp_b, ResourceState::ComputeStorageWrite)
        .build();
    let rewriter = builder
        .add_pass("rewriter")
        .read(tmp_b, ResourceState::FragmentShaderRead)
        .write(shared, ResourceState::ColorAttachmentWrite)
        .write(out, ResourceState::ColorAttachmentWrite)
        .side_effect()
        .build();

    let compiled = builder
        .compile()
        .expect("read-only merge graph must compile");
    assert_eq!(
        compiled.execution_order(),
        &[producer, frag_reader, comp_reader, rewriter]
    );

    let frag_barriers = compiled.barriers_for_pass(frag_reader);
    let shared_frag = frag_barriers
        .iter()
        .find(|b| b.resource == shared)
        .expect("first reader must emit merged read-only barrier");
    assert_eq!(
        *shared_frag,
        PlannedBarrier {
            resource: shared,
            aspect: vk::ImageAspectFlags::COLOR,
            old_state: ResourceState::ColorAttachmentWrite,
            new_state: ResourceState::ShaderRead,
        }
    );
    let shared_frag_desc = shared_frag.to_image_barrier_desc(vk::Image::from_raw(1));
    assert!(
        shared_frag_desc.dst_stage.contains(
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER
        ),
        "merged sampled barrier must cover both FRAGMENT_SHADER and COMPUTE_SHADER"
    );
    assert_eq!(
        shared_frag_desc.src_access,
        vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
    );

    assert!(
        !compiled
            .barriers_for_pass(comp_reader)
            .iter()
            .any(|b| b.resource == shared),
        "second reader in same SHADER_READ_ONLY_OPTIMAL run must not emit redundant barrier"
    );

    let war_barrier = compiled
        .barriers_for_pass(rewriter)
        .iter()
        .find(|b| b.resource == shared)
        .expect("subsequent writer must emit WAR barrier");
    assert_eq!(war_barrier.old_state, ResourceState::ShaderRead);
    assert_eq!(war_barrier.new_state, ResourceState::ColorAttachmentWrite);
    let war_desc = war_barrier.to_image_barrier_desc(vk::Image::from_raw(1));
    assert!(
        war_desc.src_stage.contains(
            vk::PipelineStageFlags2::FRAGMENT_SHADER | vk::PipelineStageFlags2::COMPUTE_SHADER
        ),
        "WAR barrier after merged read-only run must synchronize all prior read stages"
    );
    assert_eq!(
        war_desc.src_access,
        vk::AccessFlags2::NONE,
        "WAR barrier from read-only state must not flush read access in src_access"
    );
}

#[test]
fn readonly_shared_storage_barrier_merges_compute_and_graphics_readers() {
    let mut builder = RenderGraphBuilder::new();
    let shared = builder.create_transient_image("shared_storage", vk::ImageAspectFlags::COLOR);
    let out = builder.import_image("out", vk::ImageAspectFlags::COLOR, ResourceState::Undefined);

    let producer = builder
        .add_compute_pass("storage_producer")
        .write(shared, ResourceState::ComputeStorageWrite)
        .build();
    let comp_reader = builder
        .add_compute_pass("storage_comp_reader")
        .read(shared, ResourceState::ComputeStorageRead)
        .build();
    let gfx_reader = builder
        .add_pass("storage_gfx_reader")
        .read(shared, ResourceState::GraphicsStorageRead)
        .build();
    let rewriter = builder
        .add_compute_pass("storage_rewriter")
        .write(shared, ResourceState::ComputeStorageWrite)
        .write(out, ResourceState::ComputeStorageWrite)
        .side_effect()
        .build();

    let compiled = builder
        .compile()
        .expect("storage read-only merge must compile");
    assert_eq!(
        compiled.execution_order(),
        &[producer, comp_reader, gfx_reader, rewriter]
    );

    let first_read = compiled
        .barriers_for_pass(comp_reader)
        .iter()
        .find(|b| b.resource == shared)
        .expect("first storage reader must emit merged StorageRead barrier");
    assert_eq!(first_read.old_state, ResourceState::ComputeStorageWrite);
    assert_eq!(first_read.new_state, ResourceState::StorageRead);

    assert!(
        !compiled
            .barriers_for_pass(gfx_reader)
            .iter()
            .any(|b| b.resource == shared),
        "second storage reader must share merged GENERAL StorageRead barrier"
    );

    let war = compiled
        .barriers_for_pass(rewriter)
        .iter()
        .find(|b| b.resource == shared)
        .expect("storage rewriter must emit WAR barrier");
    assert_eq!(war.old_state, ResourceState::StorageRead);
    let war_desc = war.to_image_barrier_desc(vk::Image::from_raw(1));
    assert!(war_desc.src_stage.contains(
        vk::PipelineStageFlags2::VERTEX_SHADER
            | vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::COMPUTE_SHADER
    ));
    assert_eq!(war_desc.src_access, vk::AccessFlags2::NONE);
}

#[test]
fn external_shader_read_initial_state_avoids_aliasing_and_preserves_stage_scope() {
    let mut plan = StrategyFramePlan::new(make_rgba8_canvas(
        "output_color",
        CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    ));
    let output_id = plan.output_canvas;
    let ext_id = plan.add_canvas(make_rgba8_canvas("external_lut", CanvasUsage::SAMPLED));
    let tmp_id = plan.add_canvas(make_rgba8_canvas(
        "tmp_color",
        CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::STORAGE,
    ));

    plan.add_pass(PassDesc {
        name: "pass_frag_read".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: ext_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: tmp_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: tmp_id,
            load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "pass_comp_read".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: ext_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: tmp_id,
                access: PassResourceAccess::StorageReadWrite,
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
        name: "pass_output".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: tmp_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: output_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: output_id,
            load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let mut ext_states = BTreeMap::new();
    ext_states.insert(ext_id, ResourceState::ShaderRead);

    let compiled = CompiledRenderGraph::from_strategy_plan_with_inspection(
        &plan,
        64,
        64,
        &BTreeMap::new(),
        &ext_states,
        None,
    )
    .expect("plan with external ShaderRead canvas must compile");

    let ext_res = compiled
        .canvas_resource_id(ext_id)
        .expect("external resource id");
    assert!(
        compiled.is_resource_imported(ext_res),
        "external canvas declared via external_initial_states must be marked imported"
    );
    assert_eq!(
        compiled.alias_slot_of(ext_res),
        None,
        "external canvas must never receive a transient alias slot"
    );
    assert!(!compiled.is_resource_aliased(ext_res));
    assert_eq!(
        compiled.initial_state_of(ext_res),
        ResourceState::ShaderRead
    );
    assert_eq!(
        compiled.final_state_of_canvas(ext_id),
        Some(ResourceState::ShaderRead),
        "external ShaderRead state must not narrow to FragmentShaderRead or ComputeShaderRead"
    );
    assert_eq!(
        compiled.external_final_states().get(&ext_id),
        Some(&ResourceState::ShaderRead)
    );

    for &pass_id in compiled.execution_order() {
        assert!(
            !compiled
                .barriers_for_pass(pass_id)
                .iter()
                .any(|b| b.resource == ext_res),
            "no redundant barrier should be emitted for external resource already in ShaderRead"
        );
    }
}

#[test]
fn duplicate_identical_pass_access_does_not_emit_duplicate_self_barrier() {
    let mut builder = RenderGraphBuilder::new();
    let out = builder.import_image("out", vk::ImageAspectFlags::COLOR, ResourceState::Undefined);

    let pass = builder
        .add_pass("dup_write")
        .write(out, ResourceState::ColorAttachmentWrite)
        .write(out, ResourceState::ColorAttachmentWrite)
        .side_effect()
        .build();

    let compiled = builder
        .compile()
        .expect("identical duplicate access must compile cleanly");
    assert_eq!(
        compiled.barriers_for_pass(pass),
        &[PlannedBarrier {
            resource: out,
            aspect: vk::ImageAspectFlags::COLOR,
            old_state: ResourceState::Undefined,
            new_state: ResourceState::ColorAttachmentWrite,
        }]
    );
}

#[test]
fn illegal_aspect_state_access_mode_and_dangling_external_states_return_locatable_errors() {
    let mut bad_depth_builder = RenderGraphBuilder::new();
    let depth = bad_depth_builder.create_transient_image("depth", vk::ImageAspectFlags::DEPTH);
    bad_depth_builder
        .add_pass("wrong_color_on_depth")
        .write(depth, ResourceState::ColorAttachmentWrite)
        .side_effect()
        .build();
    let err = bad_depth_builder
        .compile()
        .expect_err("ColorAttachmentWrite on DEPTH resource must fail");
    assert_eq!(
        err,
        RenderGraphError::IncompatibleResourceAspectState {
            pass: "wrong_color_on_depth".to_owned(),
            resource: "depth".to_owned(),
            aspect: vk::ImageAspectFlags::DEPTH,
            state: ResourceState::ColorAttachmentWrite,
        }
    );

    let mut bad_color_builder = RenderGraphBuilder::new();
    let color = bad_color_builder.create_transient_image("color", vk::ImageAspectFlags::COLOR);
    bad_color_builder
        .add_pass("wrong_depth_on_color")
        .write(color, ResourceState::DepthAttachmentWrite)
        .side_effect()
        .build();
    let err = bad_color_builder
        .compile()
        .expect_err("DepthAttachmentWrite on COLOR resource must fail");
    assert_eq!(
        err,
        RenderGraphError::IncompatibleResourceAspectState {
            pass: "wrong_depth_on_color".to_owned(),
            resource: "color".to_owned(),
            aspect: vk::ImageAspectFlags::COLOR,
            state: ResourceState::DepthAttachmentWrite,
        }
    );

    let mut bad_mode_builder = RenderGraphBuilder::new();
    let img = bad_mode_builder.import_image(
        "img",
        vk::ImageAspectFlags::COLOR,
        ResourceState::FragmentShaderRead,
    );
    bad_mode_builder
        .add_pass("write_with_read_state")
        .write(img, ResourceState::FragmentShaderRead)
        .side_effect()
        .build();
    let err = bad_mode_builder
        .compile()
        .expect_err("write() with read-only state must fail");
    assert_eq!(
        err,
        RenderGraphError::InvalidAccessMode {
            pass: "write_with_read_state".to_owned(),
            resource: "img".to_owned(),
            state: ResourceState::FragmentShaderRead,
            declared_write: true,
        }
    );

    let mut bad_pin_builder = RenderGraphBuilder::new();
    let valid = bad_pin_builder.create_transient_image("valid", vk::ImageAspectFlags::COLOR);
    bad_pin_builder
        .add_pass("writer")
        .write(valid, ResourceState::ColorAttachmentWrite)
        .side_effect()
        .build();
    bad_pin_builder.pin_resource_to_end(ResourceId(99));
    let err = bad_pin_builder
        .compile()
        .expect_err("dangling pin_resource_to_end id must fail");
    assert_eq!(
        err,
        RenderGraphError::InvalidResourceId {
            pass: "<pin_resource_to_end>".to_owned(),
            resource: ResourceId(99),
        }
    );

    let mut plan = StrategyFramePlan::new(make_rgba8_canvas(
        "out",
        CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    ));
    let out_id = plan.output_canvas;
    plan.add_pass(PassDesc {
        name: "clear_out".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: out_id,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: out_id,
            load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let mut oob_ext = BTreeMap::new();
    oob_ext.insert(CanvasId::new(99), ResourceState::FragmentShaderRead);
    let err = CompiledRenderGraph::from_strategy_plan_with_inspection(
        &plan,
        32,
        32,
        &BTreeMap::new(),
        &oob_ext,
        None,
    )
    .expect_err("out-of-bounds external_initial_states key must fail");
    assert!(matches!(
        err,
        RenderGraphError::InvalidExternalInitialState {
            canvas,
            resource: None,
            state: ResourceState::FragmentShaderRead,
            ..
        } if canvas == CanvasId::new(99)
    ));

    let mut bad_aspect_ext = BTreeMap::new();
    bad_aspect_ext.insert(out_id, ResourceState::DepthAttachmentWrite);
    let err = CompiledRenderGraph::from_strategy_plan_with_inspection(
        &plan,
        32,
        32,
        &BTreeMap::new(),
        &bad_aspect_ext,
        None,
    )
    .expect_err("depth initial state on color canvas must fail");
    assert!(matches!(
        err,
        RenderGraphError::InvalidExternalInitialState {
            canvas,
            resource: Some(ref name),
            state: ResourceState::DepthAttachmentWrite,
            ..
        } if canvas == out_id && name == "out"
    ));

    let err = CompiledRenderGraph::from_strategy_plan_with_inspection(
        &plan,
        32,
        32,
        &BTreeMap::new(),
        &BTreeMap::new(),
        Some(CanvasId::new(42)),
    )
    .expect_err("out-of-bounds inspected_canvas must fail");
    assert!(matches!(err, RenderGraphError::InvalidStrategyPlan(_)));
}

#[test]
fn lavapipe_external_resource_multi_pass_read_write_chain_and_final_state_handoff() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let mut executor = RenderGraphExecutor::new(ctx.clone());

    let width = 16_u32;
    let height = 16_u32;
    let mut ext_img = GpuImage::new(
        &ctx,
        ImageDesc {
            width,
            height,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create external image");

    let ext_resolved = ResolvedCanvas {
        image: ext_img.image,
        view: ext_img.view,
        sampled_view: ext_img.view,
        format: ext_img.format,
        extent: (width, height, 1),
        mip_levels: 1,
        array_layers: 1,
        aspect: vk::ImageAspectFlags::COLOR,
    };

    headless
        .submit_one_time(|cmd| {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: ext_img.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::CLEAR,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let clear = vk::ClearColorValue {
                float32: [0.25, 0.5, 0.75, 1.0],
            };
            let range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            unsafe {
                ctx.device.cmd_clear_color_image(
                    cmd,
                    ext_img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear,
                    std::slice::from_ref(&range),
                );
            }
            Ok(())
        })
        .expect("initialize external image in TRANSFER_DST_OPTIMAL");

    let mut frame1_plan = StrategyFramePlan::new(make_rgba8_canvas(
        "output_color",
        CanvasUsage::TRANSFER_DST | CanvasUsage::TRANSFER_SRC,
    ));
    let out_id = frame1_plan.output_canvas;
    let ext_id = frame1_plan.add_canvas(make_rgba8_canvas(
        "external_shared",
        CanvasUsage::COLOR_ATTACHMENT
            | CanvasUsage::SAMPLED
            | CanvasUsage::TRANSFER_SRC
            | CanvasUsage::TRANSFER_DST,
    ));
    let scratch_a = frame1_plan.add_canvas(make_rgba8_canvas(
        "scratch_a",
        CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    ));
    let scratch_b = frame1_plan.add_canvas(make_rgba8_canvas(
        "scratch_b",
        CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
    ));

    frame1_plan.add_pass(PassDesc {
        name: "frag_read_ext".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: ext_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: scratch_a,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: scratch_a,
            load_op: LoadOp::Clear([0.1, 0.1, 0.1, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    frame1_plan.add_pass(PassDesc {
        name: "comp_read_ext".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: ext_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: scratch_a,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: scratch_b,
                access: PassResourceAccess::StorageWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    frame1_plan.add_pass(PassDesc {
        name: "rewrite_ext".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: scratch_b,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: ext_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: ext_id,
            load_op: LoadOp::Clear([0.8, 0.2, 0.1, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    frame1_plan.add_pass(PassDesc {
        name: "copy_ext_to_out".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: ext_id,
                access: PassResourceAccess::TransferSrc,
            },
            PassResourceBinding {
                canvas: out_id,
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

    let mut frame1_ext_states = BTreeMap::new();
    frame1_ext_states.insert(ext_id, ResourceState::TransferDst);

    let mut readback1 = GpuBuffer::new(
        &ctx,
        u64::from(width * height * 4),
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback buffer 1");

    headless
        .submit_one_time(|cmd| {
            let mut out_image = vk::Image::null();
            executor.execute_plan_with_external_states(
                cmd,
                &frame1_plan,
                width,
                height,
                &[(ext_id, ext_resolved)],
                &frame1_ext_states,
                &[],
                &[],
                |pass_ctx| {
                    if pass_ctx.pass_name == "copy_ext_to_out" {
                        let src = pass_ctx.canvas(ext_id).expect("ext canvas");
                        let dst = pass_ctx.canvas(out_id).expect("out canvas");
                        out_image = dst.image;
                        let copy = vk::ImageCopy {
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
                            pass_ctx.device.cmd_copy_image(
                                pass_ctx.cmd,
                                src.image,
                                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                dst.image,
                                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                std::slice::from_ref(&copy),
                            );
                        }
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
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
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
                    readback1.buffer,
                    std::slice::from_ref(&region),
                );
            }
            Ok(())
        })
        .expect("frame 1 external multi-pass chain must execute cleanly");

    let px1 = readback1
        .read_bytes(&ctx.device, 4)
        .expect("read frame 1 pixel");
    assert_rgba_approx(
        [px1[0], px1[1], px1[2], px1[3]],
        [204, 51, 26, 255],
        2,
        "frame 1 rewritten external canvas",
    );

    let handoff_state = executor
        .last_canvas_final_state(ext_id)
        .expect("executor must track external canvas final state");
    assert_eq!(handoff_state, ResourceState::TransferSrc);

    let mut frame2_plan = StrategyFramePlan::new(make_rgba8_canvas(
        "output_color",
        CanvasUsage::TRANSFER_DST | CanvasUsage::TRANSFER_SRC,
    ));
    let out2_id = frame2_plan.output_canvas;
    let ext2_id = frame2_plan.add_canvas(make_rgba8_canvas(
        "external_shared",
        CanvasUsage::TRANSFER_SRC,
    ));
    frame2_plan.add_pass(PassDesc {
        name: "copy_preserved_ext".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: ext2_id,
                access: PassResourceAccess::TransferSrc,
            },
            PassResourceBinding {
                canvas: out2_id,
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

    let mut frame2_ext_states = BTreeMap::new();
    frame2_ext_states.insert(ext2_id, handoff_state);

    let mut readback2 = GpuBuffer::new(
        &ctx,
        u64::from(width * height * 4),
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback buffer 2");

    headless
        .submit_one_time(|cmd| {
            let mut out_image = vk::Image::null();
            executor.execute_plan_with_external_states(
                cmd,
                &frame2_plan,
                width,
                height,
                &[(ext2_id, ext_resolved)],
                &frame2_ext_states,
                &[],
                &[],
                |pass_ctx| {
                    let src = pass_ctx.canvas(ext2_id).expect("ext2 canvas");
                    let dst = pass_ctx.canvas(out2_id).expect("out2 canvas");
                    out_image = dst.image;
                    let copy = vk::ImageCopy {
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
                        pass_ctx.device.cmd_copy_image(
                            pass_ctx.cmd,
                            src.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            dst.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            std::slice::from_ref(&copy),
                        );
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
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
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
                    readback2.buffer,
                    std::slice::from_ref(&region),
                );
            }
            Ok(())
        })
        .expect("frame 2 external state handoff must preserve pixels without Undefined transition");

    let px2 = readback2
        .read_bytes(&ctx.device, 4)
        .expect("read frame 2 pixel");
    assert_rgba_approx(
        [px2[0], px2[1], px2[2], px2[3]],
        [204, 51, 26, 255],
        2,
        "frame 2 preserved external canvas",
    );

    readback1.destroy(&ctx.device);
    readback2.destroy(&ctx.device);
    ext_img.destroy(&ctx.device);
}

#[test]
fn lavapipe_executor_rejects_dangling_external_bindings_and_unmatched_initial_states() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let mut executor = RenderGraphExecutor::new(ctx.clone());

    let mut plan = StrategyFramePlan::new(make_rgba8_canvas(
        "out",
        CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    ));
    let out_id = plan.output_canvas;
    plan.add_pass(PassDesc {
        name: "clear_out".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: out_id,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: out_id,
            load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let mut unmatched_states = BTreeMap::new();
    unmatched_states.insert(out_id, ResourceState::ColorAttachmentWrite);
    let err = executor
        .execute_plan_with_external_states(
            vk::CommandBuffer::null(),
            &plan,
            16,
            16,
            &[],
            &unmatched_states,
            &[],
            &[],
            |_| Ok(PassExecutionStats::default()),
        )
        .err()
        .expect("external_initial_states without external_bindings must fail");
    assert!(matches!(
        err,
        RenderError::RenderGraph(RenderGraphError::InvalidExternalInitialState {
            canvas,
            resource: Some(ref name),
            ..
        }) if canvas == out_id && name == "out"
    ));

    let null_resolved = ResolvedCanvas {
        image: vk::Image::null(),
        view: vk::ImageView::null(),
        sampled_view: vk::ImageView::null(),
        format: vk::Format::R8G8B8A8_UNORM,
        extent: (16, 16, 1),
        mip_levels: 1,
        array_layers: 1,
        aspect: vk::ImageAspectFlags::COLOR,
    };
    let err = executor
        .execute_plan_with_external_states(
            vk::CommandBuffer::null(),
            &plan,
            16,
            16,
            &[(out_id, null_resolved)],
            &BTreeMap::new(),
            &[],
            &[],
            |_| Ok(PassExecutionStats::default()),
        )
        .err()
        .expect("null external image binding must fail");
    assert!(matches!(err, RenderError::InvalidInput(_)));

    let fake_resolved = ResolvedCanvas {
        image: vk::Image::from_raw(1),
        view: vk::ImageView::from_raw(1),
        sampled_view: vk::ImageView::from_raw(1),
        format: vk::Format::R8G8B8A8_UNORM,
        extent: (16, 16, 1),
        mip_levels: 1,
        array_layers: 1,
        aspect: vk::ImageAspectFlags::COLOR,
    };
    let err = executor
        .execute_plan_with_external_states(
            vk::CommandBuffer::null(),
            &plan,
            16,
            16,
            &[(out_id, fake_resolved), (out_id, fake_resolved)],
            &BTreeMap::new(),
            &[],
            &[],
            |_| Ok(PassExecutionStats::default()),
        )
        .err()
        .expect("duplicate external binding must fail");
    assert!(matches!(err, RenderError::InvalidInput(_)));

    let err = executor
        .execute_plan_with_external_states(
            vk::CommandBuffer::null(),
            &plan,
            16,
            16,
            &[(CanvasId::new(99), fake_resolved)],
            &BTreeMap::new(),
            &[],
            &[],
            |_| Ok(PassExecutionStats::default()),
        )
        .err()
        .expect("out-of-bounds external binding must fail");
    assert!(matches!(err, RenderError::InvalidInput(_)));
}
