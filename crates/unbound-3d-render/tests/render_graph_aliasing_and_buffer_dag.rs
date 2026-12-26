use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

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
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, ImageBarrierDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::{required_bindless_vulkan12_features, validate_bindless_vulkan12_features};

fn gpu_test_is_explicitly_requested() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

#[derive(Default)]
struct VvlLog {
    errors: Vec<String>,
    warnings: Vec<String>,
}

unsafe extern "system" fn vvl_debug_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    if callback_data.is_null() || user_data.is_null() {
        return vk::FALSE;
    }
    let msg = unsafe {
        let data = &*callback_data;
        if data.p_message.is_null() {
            String::new()
        } else {
            CStr::from_ptr(data.p_message)
                .to_string_lossy()
                .into_owned()
        }
    };
    let log = unsafe { &*(user_data as *const Mutex<VvlLog>) };
    if let Ok(mut guard) = log.lock() {
        if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            guard.errors.push(msg);
        } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            guard.warnings.push(msg);
        }
    }
    vk::FALSE
}

struct ValidatedLavapipeDevice {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
}

impl ValidatedLavapipeDevice {
    #[track_caller]
    fn try_new() -> Option<Self> {
        let explicit = gpu_test_is_explicitly_requested();
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(err) if !explicit => {
                eprintln!("skipping VVL Lavapipe test (Vulkan load failed): {err}");
                return None;
            }
            Err(err) => panic!("load Vulkan entry: {err}"),
        };

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let layer_props =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = layer_props.iter().any(|l| {
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation_layer
        });
        let ext_props =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let vvl_ext_props = if has_vvl {
            unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                .expect("enumerate validation layer extensions")
        } else {
            Vec::new()
        };
        let has_debug_utils = ext_props.iter().chain(vvl_ext_props.iter()).any(|e| {
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = ext_props.iter().chain(vvl_ext_props.iter()).any(|e| {
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::validation_features::NAME
        });
        if has_vvl {
            assert!(
                has_val_features,
                "VK_EXT_validation_features must be available when VK_LAYER_KHRONOS_validation is present"
            );
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-aliasing-vvl")
            .api_version(vk::API_VERSION_1_3);

        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        if has_vvl {
            layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
        }
        if has_vvl && has_debug_utils {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        if has_vvl && has_val_features {
            extensions.push(ash::ext::validation_features::NAME.as_ptr());
        }

        let sync_only_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut val_features_ext =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_only_features);

        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if has_vvl && has_val_features {
            instance_info = instance_info.push_next(&mut val_features_ext);
        }

        let instance = match unsafe { entry.create_instance(&instance_info, None) } {
            Ok(inst) => inst,
            Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) if !explicit => {
                eprintln!("skipping VVL Lavapipe test (ERROR_INCOMPATIBLE_DRIVER)");
                return None;
            }
            Err(err) => panic!("create Vulkan instance: {err}"),
        };

        let vvl_log = Arc::new(Mutex::new(VvlLog::default()));
        let (debug_utils, debug_messenger) = if has_vvl && has_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vvl_debug_callback))
                .user_data(Arc::as_ptr(&vvl_log) as *mut c_void);
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .expect("create debug utils messenger");
            (Some(loader), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) => devs,
            Err(err) if !explicit => {
                unsafe {
                    if let Some(ref du) = debug_utils {
                        du.destroy_debug_utils_messenger(debug_messenger, None);
                    }
                    instance.destroy_instance(None);
                }
                eprintln!("skipping VVL Lavapipe test (enumerate_physical_devices failed): {err}");
                return None;
            }
            Err(err) => panic!("enumerate physical devices: {err}"),
        };

        let force_cpu = std::env::var("UNBOUND_TEST_GPU")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(true);
        let mut chosen = None;
        for pdev in physical_devices {
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            if props.api_version < vk::API_VERSION_1_3 {
                continue;
            }
            let mut vk11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut vk11)
                .push_next(&mut vk12)
                .push_next(&mut vk13);
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            if vk11.shader_draw_parameters == vk::FALSE
                || vk13.dynamic_rendering == vk::FALSE
                || vk13.synchronization2 == vk::FALSE
                || validate_bindless_vulkan12_features(&vk12).is_err()
            {
                continue;
            }
            let qfamilies = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            let Some((q_idx, _)) = qfamilies.iter().enumerate().find(|(_, q)| {
                q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
            if !force_cpu || is_cpu {
                chosen = Some((pdev, q_idx as u32));
                if is_cpu {
                    break;
                }
            }
        }
        let Some((physical_device, queue_family)) = chosen else {
            unsafe {
                if let Some(ref du) = debug_utils {
                    du.destroy_debug_utils_messenger(debug_messenger, None);
                }
                instance.destroy_instance(None);
            }
            if !explicit {
                eprintln!("skipping VVL Lavapipe test (no suitable Vulkan 1.3 device)");
                return None;
            }
            panic!("no suitable Vulkan 1.3 device found");
        };

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let mut vk11_features =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut vk12_features = required_bindless_vulkan12_features();
        let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let device_info = vk::DeviceCreateInfo::default()
            .push_next(&mut vk11_features)
            .push_next(&mut vk12_features)
            .push_next(&mut vk13_features)
            .queue_create_infos(std::slice::from_ref(&queue_info));
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .expect("create logical device");
        let graphics_queue = unsafe { device.get_device_queue(queue_family, 0) };
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device,
                graphics_queue,
                queue_family,
            )
        };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
            .expect("create command pool");

        Some(Self {
            _entry: entry,
            instance,
            debug_utils,
            debug_messenger,
            vvl_log,
            ctx,
            command_pool,
        })
    }

    fn assert_zero_vvl_errors(&self, context: &str) {
        let guard = self.vvl_log.lock().expect("lock vvl log");
        assert!(
            guard.errors.is_empty(),
            "expected 0 VVL errors during {context}, got {}:\n{}",
            guard.errors.len(),
            guard.errors.join("\n---\n")
        );
    }
}

impl Drop for ValidatedLavapipeDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some(ref du) = self.debug_utils {
                du.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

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
    let Some(vdev) = ValidatedLavapipeDevice::try_new() else {
        return;
    };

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

    let mut executor = RenderGraphExecutor::new(vdev.ctx.clone());
    let byte_len = (width as usize) * (height as usize) * 4;
    let mut readback = GpuBuffer::new(
        &vdev.ctx,
        byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback buffer");

    for _frame in 0..3 {
        let mut out_image = vk::Image::null();
        submit_one_time(&vdev.ctx, vdev.command_pool, |cmd| {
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
                &vdev.ctx.device,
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
                vdev.ctx.device.cmd_copy_image_to_buffer(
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

        let pixels = read_host_visible_buffer(&vdev.ctx.device, &readback, byte_len);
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

    readback.destroy(&vdev.ctx.device);
    executor.destroy();
    vdev.assert_zero_vvl_errors("same-format transient aliasing");
}

#[test]
fn lavapipe_vvl_cross_format_heap_aliasing_and_buffer_dag_zero_vvl_errors() {
    let Some(vdev) = ValidatedLavapipeDevice::try_new() else {
        return;
    };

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
        &vdev.ctx,
        256,
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .expect("create sync_buf");
    let mut verify_buf = GpuBuffer::new(
        &vdev.ctx,
        256,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create verify_buf");
    let mut hdr_scratch = GpuBuffer::new(
        &vdev.ctx,
        (width as vk::DeviceSize) * (height as vk::DeviceSize) * 8,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
    .expect("create hdr_scratch");
    let out_byte_len = (width as usize) * (height as usize) * 4;
    let mut out_readback = GpuBuffer::new(
        &vdev.ctx,
        out_byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create out_readback");

    let mut executor = RenderGraphExecutor::new(vdev.ctx.clone());
    let mut out_image = vk::Image::null();

    submit_one_time(&vdev.ctx, vdev.command_pool, |cmd| {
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
            &vdev.ctx.device,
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
            vdev.ctx.device.cmd_copy_image_to_buffer(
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

    let verify_bytes = read_host_visible_buffer(&vdev.ctx.device, &verify_buf, 16);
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

    let out_pixels = read_host_visible_buffer(&vdev.ctx.device, &out_readback, out_byte_len);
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

    out_readback.destroy(&vdev.ctx.device);
    hdr_scratch.destroy(&vdev.ctx.device);
    verify_buf.destroy(&vdev.ctx.device);
    sync_buf.destroy(&vdev.ctx.device);
    executor.destroy();
    vdev.assert_zero_vvl_errors("cross-format heap aliasing and buffer DAG");
}
