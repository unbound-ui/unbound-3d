use ash::vk;
use unbound_3d_render::vk_helpers::{
    GpuBuffer, ImageBarrierDesc, ImageSubresourceBarrierDesc, cmd_transition_image,
    cmd_transition_image_subresource,
};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, HeadlessDevice, HistoryResetReason, LoadOp,
    PassDesc, PassExecutionStats, PassKind, PassResourceAccess, PassResourceBinding,
    RenderGraphExecutor, RenderPassStatus, StoreOp, StrategyFramePlan,
};

#[rustfmt::skip]
const ACCUMULATE_COMP_SPV: &[u32] = &[
    0x0723_0203, 0x0001_0600, 0x000d_000b, 0x0000_0054, 0x0000_0000, 0x0002_0011, 0x0000_0001, 0x0002_0011,
    0x0000_0032, 0x0006_000b, 0x0000_0001, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0x0000_0000, 0x0003_000e,
    0x0000_0000, 0x0000_0001, 0x0009_000f, 0x0000_0005, 0x0000_0004, 0x6e69_616d, 0x0000_0000, 0x0000_000d,
    0x0000_0016, 0x0000_0031, 0x0000_0036, 0x0006_0010, 0x0000_0004, 0x0000_0011, 0x0000_0008, 0x0000_0008,
    0x0000_0001, 0x0004_0047, 0x0000_000d, 0x0000_000b, 0x0000_001c, 0x0004_0047, 0x0000_0016, 0x0000_0022,
    0x0000_0000, 0x0004_0047, 0x0000_0016, 0x0000_0021, 0x0000_0002, 0x0003_0047, 0x0000_0016, 0x0000_0019,
    0x0004_0047, 0x0000_0031, 0x0000_0022, 0x0000_0000, 0x0004_0047, 0x0000_0031, 0x0000_0021, 0x0000_0000,
    0x0003_0047, 0x0000_0031, 0x0000_0018, 0x0004_0047, 0x0000_0036, 0x0000_0022, 0x0000_0000, 0x0004_0047,
    0x0000_0036, 0x0000_0021, 0x0000_0001, 0x0003_0047, 0x0000_0036, 0x0000_0018, 0x0002_0013, 0x0000_0002,
    0x0003_0021, 0x0000_0003, 0x0000_0002, 0x0004_0015, 0x0000_0006, 0x0000_0020, 0x0000_0001, 0x0004_0017,
    0x0000_0007, 0x0000_0006, 0x0000_0002, 0x0004_0015, 0x0000_000a, 0x0000_0020, 0x0000_0000, 0x0004_0017,
    0x0000_000b, 0x0000_000a, 0x0000_0003, 0x0004_0020, 0x0000_000c, 0x0000_0001, 0x0000_000b, 0x0004_003b,
    0x0000_000c, 0x0000_000d, 0x0000_0001, 0x0004_0017, 0x0000_000e, 0x0000_000a, 0x0000_0002, 0x0003_0016,
    0x0000_0013, 0x0000_0020, 0x0009_0019, 0x0000_0014, 0x0000_0013, 0x0000_0001, 0x0000_0000, 0x0000_0000,
    0x0000_0000, 0x0000_0002, 0x0000_0004, 0x0004_0020, 0x0000_0015, 0x0000_0000, 0x0000_0014, 0x0004_003b,
    0x0000_0015, 0x0000_0016, 0x0000_0000, 0x0002_0014, 0x0000_0019, 0x0004_002b, 0x0000_000a, 0x0000_001a,
    0x0000_0000, 0x0004_0017, 0x0000_002e, 0x0000_0013, 0x0000_0004, 0x0004_003b, 0x0000_0015, 0x0000_0031,
    0x0000_0000, 0x0004_003b, 0x0000_0015, 0x0000_0036, 0x0000_0000, 0x0004_002b, 0x0000_0013, 0x0000_003e,
    0x0000_0000, 0x0004_002b, 0x0000_0013, 0x0000_003f, 0x3f80_0000, 0x0007_002c, 0x0000_002e, 0x0000_0052,
    0x0000_003e, 0x0000_003e, 0x0000_003e, 0x0000_003e, 0x0007_002c, 0x0000_002e, 0x0000_0053, 0x0000_003f,
    0x0000_003f, 0x0000_003f, 0x0000_003f, 0x0005_0036, 0x0000_0002, 0x0000_0004, 0x0000_0000, 0x0000_0003,
    0x0002_00f8, 0x0000_0005, 0x0003_00f7, 0x0000_0048, 0x0000_0000, 0x0003_00fb, 0x0000_001a, 0x0000_0049,
    0x0002_00f8, 0x0000_0049, 0x0004_003d, 0x0000_000b, 0x0000_000f, 0x0000_000d, 0x0007_004f, 0x0000_000e,
    0x0000_0010, 0x0000_000f, 0x0000_000f, 0x0000_0000, 0x0000_0001, 0x0004_007c, 0x0000_0007, 0x0000_0011,
    0x0000_0010, 0x0004_003d, 0x0000_0014, 0x0000_0017, 0x0000_0016, 0x0004_0068, 0x0000_0007, 0x0000_0018,
    0x0000_0017, 0x0005_0051, 0x0000_0006, 0x0000_001d, 0x0000_0011, 0x0000_0000, 0x0005_0051, 0x0000_0006,
    0x0000_001f, 0x0000_0018, 0x0000_0000, 0x0005_00af, 0x0000_0019, 0x0000_0020, 0x0000_001d, 0x0000_001f,
    0x0004_00a8, 0x0000_0019, 0x0000_0021, 0x0000_0020, 0x0003_00f7, 0x0000_0023, 0x0000_0000, 0x0004_00fa,
    0x0000_0021, 0x0000_0022, 0x0000_0023, 0x0002_00f8, 0x0000_0022, 0x0005_0051, 0x0000_0006, 0x0000_0026,
    0x0000_0011, 0x0000_0001, 0x0005_0051, 0x0000_0006, 0x0000_0028, 0x0000_0018, 0x0000_0001, 0x0005_00af,
    0x0000_0019, 0x0000_0029, 0x0000_0026, 0x0000_0028, 0x0002_00f9, 0x0000_0023, 0x0002_00f8, 0x0000_0023,
    0x0007_00f5, 0x0000_0019, 0x0000_002a, 0x0000_0020, 0x0000_0049, 0x0000_0029, 0x0000_0022, 0x0003_00f7,
    0x0000_002c, 0x0000_0000, 0x0004_00fa, 0x0000_002a, 0x0000_002b, 0x0000_002c, 0x0002_00f8, 0x0000_002b,
    0x0002_00f9, 0x0000_0048, 0x0002_00f8, 0x0000_002c, 0x0004_003d, 0x0000_0014, 0x0000_0032, 0x0000_0031,
    0x0005_0062, 0x0000_002e, 0x0000_0034, 0x0000_0032, 0x0000_0011, 0x0004_003d, 0x0000_0014, 0x0000_0037,
    0x0000_0036, 0x0005_0062, 0x0000_002e, 0x0000_0039, 0x0000_0037, 0x0000_0011, 0x0005_0081, 0x0000_002e,
    0x0000_003d, 0x0000_0039, 0x0000_0034, 0x0008_000c, 0x0000_002e, 0x0000_0042, 0x0000_0001, 0x0000_002b,
    0x0000_003d, 0x0000_0052, 0x0000_0053, 0x0004_003d, 0x0000_0014, 0x0000_0043, 0x0000_0016, 0x0004_0063,
    0x0000_0043, 0x0000_0011, 0x0000_0042, 0x0002_00f9, 0x0000_0048, 0x0002_00f8, 0x0000_0048, 0x0001_00fd,
    0x0001_0038,
];

struct AccumulateComputeHelper {
    device: ash::Device,
    shader: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl AccumulateComputeHelper {
    fn new(device: &ash::Device) -> Self {
        let shader_info = vk::ShaderModuleCreateInfo::default().code(ACCUMULATE_COMP_SPV);
        let shader = unsafe {
            device
                .create_shader_module(&shader_info, None)
                .expect("create compute shader module")
        };

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe {
            device
                .create_descriptor_set_layout(&set_layout_info, None)
                .expect("create descriptor set layout")
        };

        let layout_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&set_layout));
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&layout_info, None)
                .expect("create compute pipeline layout")
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        let pipeline = unsafe {
            device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&pipe_info),
                    None,
                )
                .expect("create compute pipeline")[0]
        };

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 3,
        };
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(std::slice::from_ref(&pool_size));
        let pool = unsafe {
            device
                .create_descriptor_pool(&pool_info, None)
                .expect("create descriptor pool")
        };
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&set_layout));
        let set = unsafe {
            device
                .allocate_descriptor_sets(&alloc_info)
                .expect("allocate descriptor set")[0]
        };

        Self {
            device: device.clone(),
            shader,
            set_layout,
            pipeline_layout,
            pipeline,
            pool,
            set,
        }
    }

    fn update_and_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        src_view: vk::ImageView,
        prev_view: vk::ImageView,
        curr_view: vk::ImageView,
        width: u32,
        height: u32,
    ) {
        let img0 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: src_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let img1 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: prev_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let img2 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: curr_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img2)),
        ];
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                std::slice::from_ref(&self.set),
                &[],
            );
            self.device
                .cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        }
    }
}

impl Drop for AccumulateComputeHelper {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_shader_module(self.shader, None);
        }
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
fn lavapipe_graphics_compute_history_and_resize_roundtrip() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let compute = AccumulateComputeHelper::new(&ctx.device);
    let mut executor = RenderGraphExecutor::new(ctx.clone());

    let build_plan = |clear_rgba: [f32; 4]| {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::TRANSFER_DST | CanvasUsage::TRANSFER_SRC,
        });
        let output_id = plan.output_canvas;

        let mrt0 = plan.add_canvas(CanvasDesc {
            name: "gbuffer_albedo".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE,
        });
        let mrt1 = plan.add_canvas(CanvasDesc {
            name: "gbuffer_normal".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let depth_stencil = plan.add_canvas(CanvasDesc {
            name: "gbuffer_depth_stencil".to_owned(),
            format: CanvasFormat::D32FloatS8Uint,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
        });
        let history_id = plan.add_canvas(CanvasDesc {
            name: "temporal_history".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::STORAGE | CanvasUsage::TRANSFER_SRC,
        });
        let dead_rt = plan.add_canvas(CanvasDesc {
            name: "unused_debug_rt".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT,
        });

        plan.add_pass(PassDesc {
            name: "gbuffer_mrt".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: mrt0,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: mrt1,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth_stencil,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![
                ColorAttachmentDesc {
                    canvas: mrt0,
                    load_op: LoadOp::Clear(clear_rgba),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                },
                ColorAttachmentDesc {
                    canvas: mrt1,
                    load_op: LoadOp::Clear([0.0, 0.0, 1.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                },
            ],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_stencil,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::Clear(5),
                stencil_store_op: StoreOp::Store,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "temporal_accumulate".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: mrt0,
                    access: PassResourceAccess::StorageRead,
                },
                PassResourceBinding {
                    canvas: history_id,
                    access: PassResourceAccess::HistoryPreviousRead,
                },
                PassResourceBinding {
                    canvas: history_id,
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

        plan.add_pass(PassDesc {
            name: "copy_history_to_output".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: history_id,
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

        plan.add_pass(PassDesc {
            name: "dead_debug_pass".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: dead_rt,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: dead_rt,
                load_op: LoadOp::Clear([1.0, 0.0, 1.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        (plan, mrt0, history_id, output_id)
    };

    let run_frame =
        |executor: &mut RenderGraphExecutor, width: u32, height: u32, clear_rgba: [f32; 4]| {
            let (plan, mrt0, history_id, output_id) = build_plan(clear_rgba);
            let byte_len = (width as usize) * (height as usize) * 4;
            let mut readback = GpuBuffer::new(
                &ctx,
                byte_len as vk::DeviceSize,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("create readback buffer");

            let mut out_image = vk::Image::null();
            let mut snapshot = None;

            headless
                .submit_one_time(|cmd| {
                    let snap =
                        executor.execute_plan(cmd, &plan, width, height, &[], |pass_ctx| {
                            match pass_ctx.pass_name {
                                "gbuffer_mrt" => Ok(PassExecutionStats {
                                    draw_calls: 1,
                                    triangles: 2,
                                    cpu_record_time_us: 0,
                                }),
                                "temporal_accumulate" => {
                                    let src = pass_ctx.canvas(mrt0).expect("mrt0 resolved");
                                    let prev = pass_ctx
                                        .history_previous(history_id)
                                        .expect("history prev resolved");
                                    let curr =
                                        pass_ctx.canvas(history_id).expect("history curr resolved");
                                    compute.update_and_dispatch(
                                        pass_ctx.cmd,
                                        src.view,
                                        prev.view,
                                        curr.view,
                                        width,
                                        height,
                                    );
                                    Ok(PassExecutionStats {
                                        draw_calls: 1,
                                        triangles: 0,
                                        cpu_record_time_us: 0,
                                    })
                                }
                                "copy_history_to_output" => {
                                    let hist =
                                        pass_ctx.canvas(history_id).expect("history resolved");
                                    let out = pass_ctx.canvas(output_id).expect("output resolved");
                                    out_image = out.image;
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
                                    unsafe {
                                        pass_ctx.device.cmd_copy_image(
                                            pass_ctx.cmd,
                                            hist.image,
                                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                            out.image,
                                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                            std::slice::from_ref(&copy_region),
                                        );
                                    }
                                    Ok(PassExecutionStats::default())
                                }
                                other => panic!("unexpected executed pass: {other}"),
                            }
                        })?;

                    cmd_transition_image(
                        &ctx.device,
                        cmd,
                        ImageBarrierDesc {
                            image: out_image,
                            aspect: vk::ImageAspectFlags::COLOR,
                            src_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
                            src_access: vk::AccessFlags2::TRANSFER_WRITE,
                            dst_stage: vk::PipelineStageFlags2::COPY,
                            dst_access: vk::AccessFlags2::TRANSFER_READ,
                            old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            mip_levels: 1,
                            array_layers: 1,
                        },
                    );
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(0)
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

                    snapshot = Some(snap);
                    Ok(())
                })
                .expect("frame execution on Lavapipe must succeed");

            let pixels = readback
                .read_bytes(&ctx.device, byte_len)
                .expect("readback pixels");
            readback.destroy(&ctx.device);
            (pixels, snapshot.expect("snapshot populated"))
        };

    let (frame0_px, snap0) = run_frame(&mut executor, 32, 32, [0.25, 0.25, 0.0, 1.0]);
    assert_rgba_approx(
        [frame0_px[0], frame0_px[1], frame0_px[2], frame0_px[3]],
        [64, 64, 0, 255],
        2,
        "frame0",
    );
    assert_eq!(snap0.executed_pass_count, 3);
    assert_eq!(snap0.culled_pass_count, 1);
    assert_eq!(
        snap0.find_pass("dead_debug_pass").map(|p| p.status),
        Some(RenderPassStatus::Culled)
    );
    assert!(snap0.vram_bytes > 0);

    let (frame1_px, snap1) = run_frame(&mut executor, 32, 32, [0.25, 0.0, 0.50, 1.0]);
    assert_rgba_approx(
        [frame1_px[0], frame1_px[1], frame1_px[2], frame1_px[3]],
        [128, 64, 128, 255],
        2,
        "frame1_accumulated_history",
    );
    assert!(
        snap0.eq_deterministic(&snap1),
        "identical topology frames must emit deterministic RenderDiagnosticsSnapshot"
    );
    let json = serde_json::to_string(&snap1.without_timings()).expect("serialize diagnostics");
    let decoded: unbound_3d_render::RenderDiagnosticsSnapshot =
        serde_json::from_str(&json).expect("deserialize diagnostics");
    assert!(decoded.eq_deterministic(&snap1));

    let (frame2_px, snap2) = run_frame(&mut executor, 48, 24, [0.0, 0.50, 0.25, 1.0]);
    let last_px_offset = ((23 * 48 + 47) * 4) as usize;
    assert_rgba_approx(
        [
            frame2_px[last_px_offset],
            frame2_px[last_px_offset + 1],
            frame2_px[last_px_offset + 2],
            frame2_px[last_px_offset + 3],
        ],
        [0, 128, 64, 255],
        2,
        "frame2_resized_corner",
    );
    assert_eq!(snap2.target_extent, Some((48, 24)));
    assert_eq!(executor.frame_count(), 3);
    assert_eq!(executor.history_pair_count(), 1);
}

#[test]
fn lavapipe_transient_canvas_aliasing_reuses_physical_vram() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();

    let mut aliased_plan = StrategyFramePlan::new(CanvasDesc {
        name: "tmp_b".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT,
    });
    let tmp_b = aliased_plan.output_canvas;
    let tmp_a = aliased_plan.add_canvas(CanvasDesc {
        name: "tmp_a".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let bridge = aliased_plan.add_canvas(CanvasDesc {
        name: "bridge_history".to_owned(),
        format: CanvasFormat::R8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::Absolute {
            width: 8,
            height: 8,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::History,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    aliased_plan.add_pass(PassDesc {
        name: "p1_write_a".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: tmp_a,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: tmp_a,
            load_op: LoadOp::Clear([1.0, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    aliased_plan.add_pass(PassDesc {
        name: "p2_a_to_bridge".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: tmp_a,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: bridge,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: bridge,
            load_op: LoadOp::Clear([0.5, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    aliased_plan.add_pass(PassDesc {
        name: "p3_bridge_to_b".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: bridge,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: tmp_b,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: tmp_b,
            load_op: LoadOp::Clear([0.0, 1.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    });

    let mut aliased_exec = RenderGraphExecutor::new(ctx.clone());
    let mut snap_aliased = None;
    let mut img_a = vk::Image::null();
    let mut img_b = vk::Image::null();
    headless
        .submit_one_time(|cmd| {
            let snap = aliased_exec.execute_plan(cmd, &aliased_plan, 128, 128, &[], |p| {
                if p.pass_name == "p1_write_a" {
                    img_a = p.canvas(tmp_a).expect("tmp_a").image;
                } else if p.pass_name == "p3_bridge_to_b" {
                    img_b = p.canvas(tmp_b).expect("tmp_b").image;
                }
                Ok(PassExecutionStats::default())
            })?;
            snap_aliased = Some(snap);
            Ok(())
        })
        .expect("aliased plan must execute on Lavapipe");
    let snap_aliased = snap_aliased.expect("aliased snapshot");
    assert_eq!(aliased_exec.transient_slot_count(), 1);
    assert_eq!(
        img_a, img_b,
        "disjoint compatible transient canvases must share physical vk::Image"
    );
    assert_eq!(
        snap_aliased.find_resource("tmp_a").map(|r| r.aliased),
        Some(true)
    );
    assert_eq!(
        snap_aliased.find_resource("tmp_b").map(|r| r.aliased),
        Some(true)
    );

    let mut overlap_plan = StrategyFramePlan::new(CanvasDesc {
        name: "tmp_b".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT,
    });
    let ov_b = overlap_plan.output_canvas;
    let ov_a = overlap_plan.add_canvas(CanvasDesc {
        name: "tmp_a".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT,
    });
    overlap_plan.add_pass(PassDesc {
        name: "mrt_both".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: ov_a,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: ov_b,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![
            ColorAttachmentDesc {
                canvas: ov_a,
                load_op: LoadOp::Clear([1.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
            ColorAttachmentDesc {
                canvas: ov_b,
                load_op: LoadOp::Clear([0.0, 1.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
        ],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    });

    let mut overlap_exec = RenderGraphExecutor::new(ctx);
    headless
        .submit_one_time(|cmd| {
            let snap = overlap_exec.execute_plan(cmd, &overlap_plan, 128, 128, &[], |_| {
                Ok(PassExecutionStats::default())
            })?;
            assert_eq!(snap.find_resource("tmp_a").map(|r| r.aliased), Some(false));
            assert_eq!(snap.find_resource("tmp_b").map(|r| r.aliased), Some(false));
            Ok(())
        })
        .expect("overlap plan must execute on Lavapipe");
    assert_eq!(overlap_exec.transient_slot_count(), 2);
    assert!(
        overlap_exec.vram_bytes() > aliased_exec.vram_bytes(),
        "overlapping canvases ({}B) must consume more VRAM than aliased canvases ({}B)",
        overlap_exec.vram_bytes(),
        aliased_exec.vram_bytes()
    );
}

#[test]
fn lavapipe_allocates_3d_d2array_and_cubemap_canvases() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let mut executor = RenderGraphExecutor::new(ctx);

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "volume_3d".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D3 { depth: 4 },
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
    });
    let vol_id = plan.output_canvas;
    let array_id = plan.add_canvas(CanvasDesc {
        name: "csm_array".to_owned(),
        format: CanvasFormat::D32Float,
        dimension: CanvasDimension::D2Array { layers: 4 },
        extent: CanvasExtent::Absolute {
            width: 32,
            height: 32,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let cube_id = plan.add_canvas(CanvasDesc {
        name: "env_cube".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::Cube,
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
    });

    plan.add_pass(PassDesc {
        name: "csm_pass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: array_id,
            access: PassResourceAccess::DepthStencilWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "volume_and_cube_compute".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: array_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: vol_id,
                access: PassResourceAccess::StorageWrite,
            },
            PassResourceBinding {
                canvas: cube_id,
                access: PassResourceAccess::StorageWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    });

    headless
        .submit_one_time(|cmd| {
            let snap = executor.execute_plan(cmd, &plan, 32, 32, &[], |p| {
                if p.pass_name == "volume_and_cube_compute" {
                    let vol = p.canvas(vol_id).expect("3D volume resolved");
                    let arr = p.canvas(array_id).expect("2D array resolved");
                    let cube = p.canvas(cube_id).expect("cubemap resolved");
                    assert_ne!(vol.image, vk::Image::null());
                    assert_ne!(vol.view, vk::ImageView::null());
                    assert_eq!(vol.extent, (16, 16, 4));
                    assert_eq!(vol.array_layers, 1);

                    assert_ne!(arr.image, vk::Image::null());
                    assert_eq!(arr.extent, (32, 32, 1));
                    assert_eq!(arr.array_layers, 4);

                    assert_ne!(cube.image, vk::Image::null());
                    assert_eq!(cube.extent, (16, 16, 1));
                    assert_eq!(cube.array_layers, 6);
                }
                Ok(PassExecutionStats::default())
            })?;
            assert_eq!(snap.executed_pass_count, 2);
            assert!(snap.vram_bytes > 0);
            Ok(())
        })
        .expect("3D/D2Array/Cubemap canvases must allocate and transition cleanly on Lavapipe");
}

#[test]
fn lavapipe_multi_mip_canvas_per_mip_views_and_barriers() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let mut executor = RenderGraphExecutor::new(ctx.clone());

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "hiz_pyramid".to_owned(),
        format: CanvasFormat::R32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        msaa_samples: 1,
        mip_levels: 0,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
    });
    let pyramid_id = plan.output_canvas;
    let prefilter_cube = plan.add_canvas(CanvasDesc {
        name: "prefilter_env".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::Cube,
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        msaa_samples: 1,
        mip_levels: 3,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
    });

    plan.add_pass(PassDesc {
        name: "mip_chain_pass".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding {
                canvas: pyramid_id,
                access: PassResourceAccess::StorageWrite,
            },
            PassResourceBinding {
                canvas: prefilter_cube,
                access: PassResourceAccess::StorageWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    });

    let mut verified_pyramid_image = vk::Image::null();
    headless
        .submit_one_time(|cmd| {
            let snap = executor.execute_plan(cmd, &plan, 16, 16, &[], |p| {
                let pyr = p.canvas(pyramid_id).expect("pyramid resolved");
                let cube = p.canvas(prefilter_cube).expect("prefilter cube resolved");
                assert_eq!(pyr.mip_levels, 5);
                assert_eq!(cube.mip_levels, 3);
                assert_eq!(cube.array_layers, 6);
                verified_pyramid_image = pyr.image;

                cmd_transition_image_subresource(
                    &ctx.device,
                    p.cmd,
                    ImageSubresourceBarrierDesc::single_mip(
                        pyr.image,
                        vk::ImageAspectFlags::COLOR,
                        0,
                        1,
                        vk::ImageLayout::GENERAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                    ),
                );
                cmd_transition_image_subresource(
                    &ctx.device,
                    p.cmd,
                    ImageSubresourceBarrierDesc::single_mip(
                        pyr.image,
                        vk::ImageAspectFlags::COLOR,
                        0,
                        1,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        vk::ImageLayout::GENERAL,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_SAMPLED_READ,
                        vk::PipelineStageFlags2::COMPUTE_SHADER,
                        vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    ),
                );
                Ok(PassExecutionStats::default())
            })?;
            assert_eq!(snap.executed_pass_count, 1);
            Ok(())
        })
        .expect("multi-mip canvas allocation and per-mip barriers must succeed on Lavapipe");

    assert_ne!(verified_pyramid_image, vk::Image::null());
    let mut seen_views = std::collections::HashSet::new();
    for mip in 0..5 {
        let view = executor
            .canvas_pool()
            .transient_mip_view(0, mip)
            .expect("per-mip view must exist for slot 0");
        assert_ne!(view, vk::ImageView::null());
        assert!(seen_views.insert(view), "mip {mip} view must be unique");
    }
    assert!(
        executor.canvas_pool().transient_mip_view(0, 5).is_none(),
        "out-of-range mip must return None"
    );
    for mip in 0..3 {
        let cube_mip_view = executor
            .canvas_pool()
            .transient_mip_view(1, mip)
            .expect("cubemap per-mip view must exist for slot 1");
        assert_ne!(cube_mip_view, vk::ImageView::null());
    }
    assert!(
        executor.canvas_pool().transient_mip_view(1, 3).is_none(),
        "out-of-range cubemap mip must return None"
    );
}

#[test]
fn lavapipe_history_invalidation_state_machine() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let mut executor = RenderGraphExecutor::new(ctx);

    assert!(!executor.is_history_valid());
    assert!(
        executor
            .pending_history_reset_reason()
            .contains(HistoryResetReason::FIRST_FRAME)
    );

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "history_color".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::ViewportRelative {
            scale_x_milli: 1000,
            scale_y_milli: 1000,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::History,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let hist_id = plan.output_canvas;
    plan.add_pass(PassDesc {
        name: "write_history".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: hist_id,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: hist_id,
            load_op: LoadOp::Clear([0.2, 0.4, 0.6, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    });

    headless
        .submit_one_time(|cmd| {
            let _ = executor.execute_plan(cmd, &plan, 16, 16, &[], |_| {
                Ok(PassExecutionStats::default())
            })?;
            Ok(())
        })
        .expect("frame 1 execute");
    assert!(executor.is_history_valid());
    assert_eq!(
        executor.pending_history_reset_reason(),
        HistoryResetReason::NONE
    );

    executor.invalidate_history(HistoryResetReason::CAMERA_CUT | HistoryResetReason::ENV_CHANGE);
    assert!(!executor.is_history_valid());
    assert!(
        executor
            .pending_history_reset_reason()
            .contains(HistoryResetReason::CAMERA_CUT)
    );
    assert!(
        executor
            .pending_history_reset_reason()
            .contains(HistoryResetReason::ENV_CHANGE)
    );

    headless
        .submit_one_time(|cmd| {
            let _ = executor.execute_plan(cmd, &plan, 16, 16, &[], |_| {
                Ok(PassExecutionStats::default())
            })?;
            Ok(())
        })
        .expect("frame 2 execute");
    assert!(executor.is_history_valid());
    assert_eq!(
        executor.pending_history_reset_reason(),
        HistoryResetReason::NONE
    );

    headless
        .submit_one_time(|cmd| {
            let _ = executor.execute_plan(cmd, &plan, 32, 24, &[], |_| {
                Ok(PassExecutionStats::default())
            })?;
            Ok(())
        })
        .expect("frame 3 resize execute");
    executor.invalidate_history(HistoryResetReason::MANUAL_RESET);
    let saw_manual_invalid = !executor.is_history_valid()
        && executor
            .pending_history_reset_reason()
            .contains(HistoryResetReason::MANUAL_RESET);
    assert!(saw_manual_invalid);
}
