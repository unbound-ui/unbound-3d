//! Mesa Lavapipe（`UNBOUND_TEST_GPU=cpu`）`RenderGraph` 零回读中间 Pass 实时检视与生命周期保护集成测试。
//!
//! 覆盖工单 #212 全部验收项：
//! - 任意 `RenderStrategy` 的 `StrategyFramePlan` 画风中立自动枚举可检视中间画布（无 PBR 硬编码）；
//! - 启用实时检视时瞬态画布生命周期强制延长至帧尾，防止内存别名槽位覆写；
//! - 纯 GPU `debug_inspect_blit` 零 CPU 回读输出 `OutputColorContract::SrgbEncodedUnorm8`；
//! - `D32Float` / `D32FloatS8Uint`（含 `StoreOp::DontCare` 自动升级）深度线性化、世界法线解码、
//!   `D2Array` CSM 级联切片、单通道 AO 灰度与 HDR 伪彩色可视化；
//! - 关闭实时检视后主输出零像素漂移，且既有 `execute_plan_and_capture` 回归兼容。

use ash::vk;
use unbound_3d_render::render_graph::{
    CompiledRenderGraph, PassChannelRemap, PassInspectionTarget, ResolvedCanvas,
};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, ImageBarrierDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, HeadlessDevice, LoadOp, PassCaptureTarget,
    PassDesc, PassExecutionStats, PassKind, PassResourceAccess, PassResourceBinding,
    RenderGraphExecutor, StoreOp, StrategyFramePlan,
};

/// 测试专用的外部托管 `Rgba8Unorm` 输出画布（支持 ColorAttachment + TransferSrc 回读校验）。
struct TestExternalOutput {
    device: ash::Device,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    width: u32,
    height: u32,
}

impl TestExternalOutput {
    fn new(ctx: &DeviceContext, width: u32, height: u32) -> Self {
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe {
            ctx.device
                .create_image(&image_info, None)
                .expect("create external output image")
        };
        let req = unsafe { ctx.device.get_image_memory_requirements(image) };
        let mem_type = ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .expect("find device local memory");
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = unsafe {
            ctx.device
                .allocate_memory(&alloc_info, None)
                .expect("allocate external output memory")
        };
        unsafe {
            ctx.device
                .bind_image_memory(image, memory, 0)
                .expect("bind external output memory");
        }
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe {
            ctx.device
                .create_image_view(&view_info, None)
                .expect("create external output view")
        };
        Self {
            device: ctx.device.clone(),
            image,
            memory,
            view,
            width,
            height,
        }
    }

    fn as_resolved(&self) -> ResolvedCanvas {
        ResolvedCanvas {
            image: self.image,
            view: self.view,
            sampled_view: self.view,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: (self.width, self.height, 1),
            array_layers: 1,
            mip_levels: 1,
            aspect: vk::ImageAspectFlags::COLOR,
        }
    }

    /// 将当前处于 `COLOR_ATTACHMENT_OPTIMAL` 的外部输出画布回读为 RGBA8 字节数组用于测试断言。
    fn readback_rgba8(&self, ctx: &DeviceContext, pool: vk::CommandPool) -> Vec<u8> {
        let byte_len = u64::from(self.width) * u64::from(self.height) * 4;
        let mut staging = GpuBuffer::new(
            ctx,
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create readback staging buffer");

        submit_one_time(ctx, pool, |cmd| {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: self.image,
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
                    width: self.width,
                    height: self.height,
                    depth: 1,
                });
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    self.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    std::slice::from_ref(&region),
                );
            }
            Ok(())
        })
        .expect("submit readback copy");

        let pixels = staging
            .read_bytes(&ctx.device, byte_len as usize)
            .expect("read staging bytes");
        staging.destroy(&ctx.device);
        pixels
    }
}

impl Drop for TestExternalOutput {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_image_view(self.view, None);
            self.device.destroy_image(self.image, None);
            self.device.free_memory(self.memory, None);
        }
    }
}

fn center_pixel(rgba: &[u8], width: u32, height: u32) -> [u8; 4] {
    let idx = ((height / 2) * width + (width / 2)) as usize * 4;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2], rgba[idx + 3]]
}

fn linear_to_srgb_u8(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

#[test]
fn strategy_agnostic_enumeration_lists_all_intermediate_canvases_without_pbr_hardcoding() {
    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "paper_canvas_out".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });
    let out_id = plan.output_canvas;

    let ink_depth = plan.add_canvas(CanvasDesc {
        name: "ink_silhouette_z".to_owned(),
        format: CanvasFormat::D32FloatS8Uint,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let cascade_atlas = plan.add_canvas(CanvasDesc {
        name: "watercolor_sun_cascades".to_owned(),
        format: CanvasFormat::D32Float,
        dimension: CanvasDimension::D2Array { layers: 4 },
        extent: CanvasExtent::Absolute {
            width: 64,
            height: 64,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let halftone_ao = plan.add_canvas(CanvasDesc {
        name: "halftone_ao_mask".to_owned(),
        format: CanvasFormat::R8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let brush_normal = plan.add_canvas(CanvasDesc {
        name: "brush_world_normal".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let dead_canvas = plan.add_canvas(CanvasDesc {
        name: "unused_draft_rt".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT,
    });

    // 逆序注册自定义非 PBR 风格化 Pass，验证自动枚举按拓扑顺序输出且不依赖任何 PBR Pass 命名。
    plan.add_pass(PassDesc {
        name: "final_paper_composite".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: halftone_ao,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: brush_normal,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: cascade_atlas,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: out_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        color_attachments: vec![ColorAttachmentDesc {
            canvas: out_id,
            load_op: LoadOp::Clear([0.9, 0.85, 0.75, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "halftone_ao_pass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: ink_depth,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: halftone_ao,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        color_attachments: vec![ColorAttachmentDesc {
            canvas: halftone_ao,
            load_op: LoadOp::Clear([0.5, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "watercolor_shadow_atlas".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: cascade_atlas,
            access: PassResourceAccess::DepthStencilWrite,
        }],
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "cel_ink_sketch".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: brush_normal,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: ink_depth,
                access: PassResourceAccess::DepthStencilWrite,
            },
        ],
        color_attachments: vec![ColorAttachmentDesc {
            canvas: brush_normal,
            load_op: LoadOp::Clear([0.0, 1.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
            canvas: ink_depth,
            depth_load_op: LoadOp::Clear(0.5),
            depth_store_op: StoreOp::Store,
            stencil_load_op: LoadOp::Clear(0),
            stencil_store_op: StoreOp::DontCare,
            read_only: false,
        }),
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "dead_unused_pass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: dead_canvas,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });

    let compiled = CompiledRenderGraph::compile_strategy_plan(&plan, 64, 64)
        .expect("custom NPR strategy plan must compile");
    let entries = compiled.enumerate_inspectable_passes(&plan);

    assert!(
        !entries.iter().any(|e| e.pass_name == "dead_unused_pass"),
        "culled pass must not appear in inspectable pass list"
    );

    let find = |canvas_name: &str| {
        entries
            .iter()
            .find(|e| e.canvas_name == canvas_name)
            .unwrap_or_else(|| panic!("missing inspectable canvas '{canvas_name}'"))
    };

    let depth_entry = find("ink_silhouette_z");
    assert!(depth_entry.inspectable);
    assert_eq!(depth_entry.default_remap, PassChannelRemap::LinearDepth);

    let csm_entry = find("watercolor_sun_cascades");
    assert!(csm_entry.inspectable);
    assert_eq!(csm_entry.array_layers, 4);
    assert_eq!(
        csm_entry.default_remap,
        PassChannelRemap::ShadowCascade { layer: 0 }
    );

    let ao_entry = find("halftone_ao_mask");
    assert!(ao_entry.inspectable);
    assert_eq!(ao_entry.default_remap, PassChannelRemap::AoGrayscale);

    let normal_entry = find("brush_world_normal");
    assert!(normal_entry.inspectable);
    assert_eq!(normal_entry.default_remap, PassChannelRemap::WorldNormal);

    let out_entry = find("paper_canvas_out");
    assert!(out_entry.inspectable);
    assert_eq!(out_entry.default_remap, PassChannelRemap::Rgb);
}

#[test]
fn transient_lifetime_extension_prevents_aliasing_overwrite_and_zero_drift_when_disabled() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let pool = headless.command_pool();
    let mut executor = RenderGraphExecutor::new(ctx.clone());
    let ext_out = TestExternalOutput::new(&ctx, 32, 32);

    // 构造 3 阶段图：early_color (Rgba8Unorm) 在 stage_a 写入、stage_b 读取后死亡；
    // late_scratch (同尺寸同格式 Rgba8Unorm) 在 stage_c 写入红底 [1, 0, 0, 1]。
    // 未检视时 early_color 与 late_scratch 必然共享同一物理别名槽位；
    // 检视 early_color 时其生命周期被延长至帧尾，禁止与 late_scratch 共享槽位，内容免遭覆写。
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
    let out_id = plan.output_canvas;
    let early_color = plan.add_canvas(CanvasDesc {
        name: "early_color".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let mid_hdr = plan.add_canvas(CanvasDesc {
        name: "mid_hdr".to_owned(),
        format: CanvasFormat::Rgba32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let late_scratch = plan.add_canvas(CanvasDesc {
        name: "late_scratch".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT,
    });

    plan.add_pass(PassDesc {
        name: "stage_a".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: early_color,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        color_attachments: vec![ColorAttachmentDesc {
            canvas: early_color,
            load_op: LoadOp::Clear([0.25, 0.75, 0.5, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "stage_b".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: early_color,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: mid_hdr,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        color_attachments: vec![ColorAttachmentDesc {
            canvas: mid_hdr,
            load_op: LoadOp::Clear([0.5, 0.5, 0.5, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "stage_c".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: mid_hdr,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: late_scratch,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: out_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        color_attachments: vec![
            ColorAttachmentDesc {
                canvas: late_scratch,
                load_op: LoadOp::Clear([1.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
            ColorAttachmentDesc {
                canvas: out_id,
                load_op: LoadOp::Clear([0.1, 0.2, 0.8, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
        ],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    // 1. 纯 CPU 编译期验证：关闭检视时 early_color 与 late_scratch 共享别名槽位；
    //    开启检视时 early_color 生命周期延至帧尾并分配独立物理槽位。
    let compiled_normal = executor
        .compile_plan(&plan, 32, 32)
        .expect("normal plan must compile");
    let early_res = compiled_normal
        .canvas_resource_id(early_color)
        .expect("early res");
    let late_res = compiled_normal
        .canvas_resource_id(late_scratch)
        .expect("late res");
    assert_eq!(
        compiled_normal.alias_slot_of(early_res),
        compiled_normal.alias_slot_of(late_res),
        "disjoint early_color and late_scratch must alias when inspection is off"
    );
    assert!(compiled_normal.is_resource_aliased(early_res));

    let compiled_inspected = executor
        .compile_plan_with_inspection(&plan, 32, 32, Some(early_color))
        .expect("inspected plan must compile");
    assert_ne!(
        compiled_inspected.alias_slot_of(early_res),
        compiled_inspected.alias_slot_of(late_res),
        "inspected early_color must NOT alias with late_scratch"
    );
    assert!(!compiled_inspected.is_resource_aliased(early_res));
    assert_eq!(
        compiled_inspected.resource_lifetime(early_res),
        Some((0, compiled_inspected.execution_order().len() as u32))
    );

    // 2. GPU 实测基线帧（关闭检视）。
    let ext_binding = [(out_id, ext_out.as_resolved())];
    submit_one_time(&ctx, pool, |cmd| {
        executor.execute_plan(cmd, &plan, 32, 32, &ext_binding, |_ctx| {
            Ok(PassExecutionStats::default())
        })?;
        Ok(())
    })
    .expect("execute baseline frame");
    let baseline_pixels = ext_out.readback_rgba8(&ctx, pool);
    let base_px = center_pixel(&baseline_pixels, 32, 32);
    assert!(
        base_px[2] > 190 && base_px[0] < 40,
        "baseline output should be blue-ish clear, got {base_px:?}"
    );

    // 3. 启用零回读实时检视 early_color（RGB 模式），验证未被 late_scratch 的纯红覆写且按 sRGB 输出。
    executor
        .set_active_inspection(Some(PassInspectionTarget::pass_canvas(
            "stage_a",
            "early_color",
            PassChannelRemap::Rgb,
        )))
        .expect("set inspection target");
    submit_one_time(&ctx, pool, |cmd| {
        executor.execute_plan(cmd, &plan, 32, 32, &ext_binding, |_ctx| {
            Ok(PassExecutionStats::default())
        })?;
        Ok(())
    })
    .expect("execute live-inspected frame");
    let inspected_pixels = ext_out.readback_rgba8(&ctx, pool);
    let insp_px = center_pixel(&inspected_pixels, 32, 32);
    let expected_rgb = [
        linear_to_srgb_u8(0.25),
        linear_to_srgb_u8(0.75),
        linear_to_srgb_u8(0.5),
        255,
    ];
    for c in 0..4 {
        assert!(
            insp_px[c].abs_diff(expected_rgb[c]) <= 3,
            "inspected early_color channel {c} mismatch: actual={insp_px:?} expected={expected_rgb:?}"
        );
    }

    // 4. 关闭实时检视后再次执行，主输出必须与基线帧逐字节零漂移。
    executor.clear_active_inspection();
    submit_one_time(&ctx, pool, |cmd| {
        executor.execute_plan(cmd, &plan, 32, 32, &ext_binding, |_ctx| {
            Ok(PassExecutionStats::default())
        })?;
        Ok(())
    })
    .expect("execute post-clear frame");
    let restored_pixels = ext_out.readback_rgba8(&ctx, pool);
    assert_eq!(
        restored_pixels, baseline_pixels,
        "disabling live inspection must produce zero pixel drift against baseline"
    );

    executor.destroy();
}

#[test]
fn lavapipe_depth_linearization_for_d32_and_d32s8_with_dont_care_store_upgrade() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let pool = headless.command_pool();
    let mut executor = RenderGraphExecutor::new(ctx.clone());
    let ext_out = TestExternalOutput::new(&ctx, 16, 16);

    for format in [CanvasFormat::D32Float, CanvasFormat::D32FloatS8Uint] {
        let run_with_depth = |executor: &mut RenderGraphExecutor, clear_depth: f32| -> [u8; 4] {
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
            let out_id = plan.output_canvas;
            let depth_id = plan.add_canvas(CanvasDesc {
                name: "scene_depth".to_owned(),
                format,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                // 故意省略 CanvasUsage::SAMPLED，验证执行器自动补齐采样用途。
                usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
            });
            plan.add_pass(PassDesc {
                name: "depth_prepass".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: depth_id,
                        access: PassResourceAccess::DepthStencilWrite,
                    },
                    PassResourceBinding {
                        canvas: out_id,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: out_id,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                    canvas: depth_id,
                    depth_load_op: LoadOp::Clear(clear_depth),
                    // 故意声明 DontCare，验证实时检视期间自动升级为 Store。
                    depth_store_op: StoreOp::DontCare,
                    stencil_load_op: LoadOp::Clear(0),
                    stencil_store_op: StoreOp::DontCare,
                    read_only: false,
                }),
                side_effect: true,
                capture_output: true,
                commands: Vec::new(),
            });

            executor
                .set_active_inspection(Some(
                    PassInspectionTarget::pass_canvas(
                        "depth_prepass",
                        "scene_depth",
                        PassChannelRemap::LinearDepth,
                    )
                    .with_depth_range(0.1, 100.0)
                    .with_reverse_z(true),
                ))
                .expect("set depth inspection");
            let ext_binding = [(out_id, ext_out.as_resolved())];
            submit_one_time(&ctx, pool, |cmd| {
                executor.execute_plan(cmd, &plan, 16, 16, &ext_binding, |_ctx| {
                    Ok(PassExecutionStats::default())
                })?;
                Ok(())
            })
            .expect("execute depth inspection frame");

            let pixels = ext_out.readback_rgba8(&ctx, pool);
            center_pixel(&pixels, 16, 16)
        };

        let near_px = run_with_depth(&mut executor, 0.5);
        let far_px = run_with_depth(&mut executor, 0.01);
        assert_eq!(near_px[0], near_px[1], "{format:?} depth must be grayscale");
        assert_eq!(near_px[1], near_px[2], "{format:?} depth must be grayscale");
        assert_eq!(near_px[3], 255);
        assert!(
            near_px[0] > far_px[0] && near_px[0] > 180,
            "{format:?} Reverse-Z near depth ({near_px:?}) must be brighter than far depth ({far_px:?})"
        );
    }

    executor.destroy();
}

#[test]
fn lavapipe_world_normal_ao_grayscale_hdr_false_color_and_csm_d2array_slices() {
    let headless = HeadlessDevice::new().expect("headless Vulkan 1.3 Lavapipe device must init");
    let ctx = headless.device_context().clone();
    let pool = headless.command_pool();
    let mut executor = RenderGraphExecutor::new(ctx.clone());
    let ext_out = TestExternalOutput::new(&ctx, 16, 16);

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
    let out_id = plan.output_canvas;

    let normal_id = plan.add_canvas(CanvasDesc {
        name: "gbuffer_normal".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let ao_id = plan.add_canvas(CanvasDesc {
        name: "ssao_occlusion".to_owned(),
        format: CanvasFormat::R8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let hdr_low_id = plan.add_canvas(CanvasDesc {
        name: "hdr_low".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let hdr_high_id = plan.add_canvas(CanvasDesc {
        name: "hdr_high".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let csm_id = plan.add_canvas(CanvasDesc {
        name: "csm_cascades".to_owned(),
        format: CanvasFormat::D32Float,
        dimension: CanvasDimension::D2Array { layers: 4 },
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::TRANSFER_DST | CanvasUsage::SAMPLED,
    });

    plan.add_pass(PassDesc {
        name: "csm_fill".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![PassResourceBinding {
            canvas: csm_id,
            access: PassResourceAccess::TransferDst,
        }],
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "multi_intermediate_pass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: csm_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: normal_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: ao_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: hdr_low_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: hdr_high_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
            PassResourceBinding {
                canvas: out_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        color_attachments: vec![
            ColorAttachmentDesc {
                canvas: normal_id,
                load_op: LoadOp::Clear([-1.0, 0.0, 1.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
            ColorAttachmentDesc {
                canvas: ao_id,
                load_op: LoadOp::Clear([0.5, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
            ColorAttachmentDesc {
                canvas: hdr_low_id,
                load_op: LoadOp::Clear([0.1, 0.1, 0.1, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
            ColorAttachmentDesc {
                canvas: hdr_high_id,
                load_op: LoadOp::Clear([3.5, 3.5, 3.5, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
            ColorAttachmentDesc {
                canvas: out_id,
                load_op: LoadOp::Clear([0.05, 0.05, 0.05, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
        ],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let ext_binding = [(out_id, ext_out.as_resolved())];
    let run_inspect =
        |executor: &mut RenderGraphExecutor, target: PassInspectionTarget| -> [u8; 4] {
            executor
                .set_active_inspection(Some(target))
                .expect("set inspection target");
            submit_one_time(&ctx, pool, |cmd| {
                executor.execute_plan(cmd, &plan, 16, 16, &ext_binding, |pass_ctx| {
                    if pass_ctx.pass_name == "csm_fill" {
                        let csm = pass_ctx.canvas(csm_id).expect("csm canvas");
                        let depths = [0.1_f32, 0.35, 0.65, 0.9];
                        for (layer, &depth_val) in depths.iter().enumerate() {
                            let range = vk::ImageSubresourceRange {
                                aspect_mask: vk::ImageAspectFlags::DEPTH,
                                base_mip_level: 0,
                                level_count: 1,
                                base_array_layer: layer as u32,
                                layer_count: 1,
                            };
                            let clear = vk::ClearDepthStencilValue {
                                depth: depth_val,
                                stencil: 0,
                            };
                            unsafe {
                                pass_ctx.device.cmd_clear_depth_stencil_image(
                                    pass_ctx.cmd,
                                    csm.image,
                                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                                    &clear,
                                    std::slice::from_ref(&range),
                                );
                            }
                        }
                    }
                    Ok(PassExecutionStats::default())
                })?;
                Ok(())
            })
            .expect("execute inspection frame");
            let pixels = ext_out.readback_rgba8(&ctx, pool);
            center_pixel(&pixels, 16, 16)
        };

    // 1. 世界空间法线解码：(-1, 0, 1) 归一化后映射至 [0, 1] -> R < G < B。
    let normal_px = run_inspect(
        &mut executor,
        PassInspectionTarget::pass_canvas(
            "multi_intermediate_pass",
            "gbuffer_normal",
            PassChannelRemap::WorldNormal,
        ),
    );
    assert!(
        normal_px[0] < normal_px[1] && normal_px[1] < normal_px[2] && normal_px[3] == 255,
        "decoded world normal (-1,0,1) should satisfy R < G < B, got {normal_px:?}"
    );

    // 2. 单通道 AO 灰度：R=0.5 经 sRGB 编码后三通道相等且约等于 188。
    let ao_px = run_inspect(
        &mut executor,
        PassInspectionTarget::pass_canvas(
            "multi_intermediate_pass",
            "ssao_occlusion",
            PassChannelRemap::AoGrayscale,
        ),
    );
    let expected_ao = linear_to_srgb_u8(0.5);
    assert_eq!(ao_px[0], ao_px[1]);
    assert_eq!(ao_px[1], ao_px[2]);
    assert!(
        ao_px[0].abs_diff(expected_ao) <= 4,
        "AO grayscale mismatch: actual={ao_px:?} expected~={expected_ao}"
    );

    // 3. HDR 伪彩色热力图：低亮度偏冷色（B > R），高亮度偏暖色（R > B）。
    let hdr_low_px = run_inspect(
        &mut executor,
        PassInspectionTarget::pass_canvas(
            "multi_intermediate_pass",
            "hdr_low",
            PassChannelRemap::HdrFalseColor,
        )
        .with_hdr_max_luminance(4.0),
    );
    let hdr_high_px = run_inspect(
        &mut executor,
        PassInspectionTarget::pass_canvas(
            "multi_intermediate_pass",
            "hdr_high",
            PassChannelRemap::HdrFalseColor,
        )
        .with_hdr_max_luminance(4.0),
    );
    assert!(
        hdr_low_px[2] > hdr_low_px[0],
        "low HDR luminance should map to cool color (B > R), got {hdr_low_px:?}"
    );
    assert!(
        hdr_high_px[0] > hdr_high_px[2],
        "high HDR luminance should map to warm color (R > B), got {hdr_high_px:?}"
    );

    // 4. D2Array 4 层 CSM 级联切片可视化：layer 3 (0.9) 必须显著亮于 layer 0 (0.1)。
    let csm_l0 = run_inspect(
        &mut executor,
        PassInspectionTarget::pass_canvas(
            "csm_fill",
            "csm_cascades",
            PassChannelRemap::ShadowCascade { layer: 0 },
        ),
    );
    let csm_l3 = run_inspect(
        &mut executor,
        PassInspectionTarget::pass_canvas(
            "csm_fill",
            "csm_cascades",
            PassChannelRemap::ShadowCascade { layer: 3 },
        ),
    );
    assert_eq!(csm_l0[0], csm_l0[1]);
    assert_eq!(csm_l3[0], csm_l3[1]);
    assert!(
        csm_l3[0] > csm_l0[0].saturating_add(80),
        "CSM layer 3 ({csm_l3:?}) must be clearly brighter than layer 0 ({csm_l0:?})"
    );

    // 5. 关闭实时检视后，既有 `execute_plan_and_capture` 回归保持 100% 兼容。
    executor.clear_active_inspection();
    let report = executor
        .execute_plan_and_capture(
            pool,
            &plan,
            16,
            16,
            &ext_binding,
            &[PassCaptureTarget::pass_canvas(
                "multi_intermediate_pass",
                "ssao_occlusion",
            )],
            |pass_ctx| {
                if pass_ctx.pass_name == "csm_fill" {
                    let csm = pass_ctx.canvas(csm_id).expect("csm canvas");
                    let range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::DEPTH,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 4,
                    };
                    let clear = vk::ClearDepthStencilValue {
                        depth: 0.5,
                        stencil: 0,
                    };
                    unsafe {
                        pass_ctx.device.cmd_clear_depth_stencil_image(
                            pass_ctx.cmd,
                            csm.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear,
                            std::slice::from_ref(&range),
                        );
                    }
                }
                Ok(PassExecutionStats::default())
            },
        )
        .expect("execute_plan_and_capture regression must succeed");
    assert_eq!(report.captures.len(), 1);
    assert_eq!(report.captures[0].canvas_name, "ssao_occlusion");

    executor.destroy();
}
