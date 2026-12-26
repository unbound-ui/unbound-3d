use std::collections::BTreeMap;
use std::ffi::{CStr, CString, c_void};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ash::ext::debug_utils;
use ash::vk;
use ash::vk::Handle;
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_host::strategy::{CustomStrategyRunner, ViewportTransientCanvases};
use unbound_3d_host::{
    OutputColorContract, RenderStrategy, SharedHostAssetPool, SharedWorldStatePool,
    StrategyExecutionRouting, StrategyFrameInput, StrategyFramePlan, Viewport3DHostController,
    ViewportRole,
};
use unbound_3d_render::vk_helpers::{ImageBarrierDesc, cmd_transition_image, submit_one_time};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, ComputePipelineDesc, DepthState, DeviceContext,
    DispatchComputeCommand, DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp,
    PassCaptureTarget, PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding,
    PolygonMode, PrimitiveTopology, RenderResult, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderStage, SimpleDrawResourceTable, StencilState, StoreOp, VertexInputLayout,
    load_spirv_module_from_files,
};
use unbound_gpu::ViewportId;

fn should_run_gpu_tests() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

struct VvlHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_loader: Option<debug_utils::Instance>,
    debug_messenger: Option<vk::DebugUtilsMessengerEXT>,
    vvl_errors: Arc<Mutex<Vec<String>>>,
    user_data_ptr: *mut Mutex<Vec<String>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
}

unsafe extern "system" fn vvl_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    if !message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        return vk::FALSE;
    }
    if p_callback_data.is_null() || p_user_data.is_null() {
        return vk::FALSE;
    }
    // SAFETY: Vulkan guarantees valid callback data pointer and we pass a live Arc raw pointer.
    let msg = unsafe {
        let data = &*p_callback_data;
        if data.p_message.is_null() {
            "<null vvl message>".to_owned()
        } else {
            CStr::from_ptr(data.p_message)
                .to_string_lossy()
                .into_owned()
        }
    };
    // SAFETY: p_user_data was created via Arc::into_raw and stays alive until VvlHarness::drop.
    let errors = unsafe { &*(p_user_data as *const Mutex<Vec<String>>) };
    if let Ok(mut guard) = errors.lock() {
        guard.push(msg);
    }
    vk::FALSE
}

impl VvlHarness {
    fn try_new() -> Option<Self> {
        if !should_run_gpu_tests() {
            return None;
        }
        // SAFETY: Loading libvulkan dynamically via ash::Entry.
        let entry = unsafe { ash::Entry::load().ok()? };
        let app_name = CString::new("r5_multi_viewport_routing_lavapipe").ok()?;
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .api_version(vk::API_VERSION_1_3);

        // SAFETY: Querying supported instance extensions and layers from valid entry.
        let available_exts = unsafe { entry.enumerate_instance_extension_properties(None).ok()? };
        let has_debug_utils = available_exts.iter().any(|ext| {
            // SAFETY: extension_name is a NUL-terminated Vulkan C string.
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == debug_utils::NAME
        });
        let mut ext_ptrs = Vec::new();
        if has_debug_utils {
            ext_ptrs.push(debug_utils::NAME.as_ptr());
        }

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs);
        // SAFETY: Valid InstanceCreateInfo with supported extensions.
        let instance = unsafe { entry.create_instance(&create_info, None).ok()? };

        let vvl_errors = Arc::new(Mutex::new(Vec::new()));
        let user_data_ptr = Arc::into_raw(Arc::clone(&vvl_errors)) as *mut Mutex<Vec<String>>;

        let (debug_loader, debug_messenger) = if has_debug_utils {
            let loader = debug_utils::Instance::new(&entry, &instance);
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
                .user_data(user_data_ptr.cast());
            // SAFETY: Debug utils extension is enabled and user_data_ptr outlives messenger.
            let messenger = unsafe {
                loader
                    .create_debug_utils_messenger(&messenger_info, None)
                    .ok()
            };
            (Some(loader), messenger)
        } else {
            (None, None)
        };

        // SAFETY: Enumerating physical devices on a valid instance.
        let physical_devices = unsafe { instance.enumerate_physical_devices().ok()? };
        if physical_devices.is_empty() {
            // SAFETY: Cleaning up instance resources on early exit.
            unsafe {
                if let (Some(loader), Some(messenger)) = (&debug_loader, debug_messenger) {
                    loader.destroy_debug_utils_messenger(messenger, None);
                }
                let _ = Arc::from_raw(user_data_ptr);
                instance.destroy_instance(None);
            }
            return None;
        }

        let prefer_cpu = std::env::var("UNBOUND_TEST_GPU")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);
        let physical = physical_devices
            .iter()
            .copied()
            .find(|&pd| {
                // SAFETY: Valid physical device handle.
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if prefer_cpu {
                    props.device_type == vk::PhysicalDeviceType::CPU
                } else {
                    true
                }
            })
            .unwrap_or(physical_devices[0]);

        // SAFETY: Querying queue family properties on a valid physical device.
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let queue_family_index = queue_families
            .iter()
            .enumerate()
            .find(|(_, props)| {
                props
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .map(|(idx, _)| idx as u32)?;

        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);

        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .descriptor_indexing(true)
            .runtime_descriptor_array(true);
        let mut features11 =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let features = vk::PhysicalDeviceFeatures::default().image_cube_array(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_features(&features)
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13);

        // SAFETY: Creating logical device with Vulkan 1.3 dynamic rendering + sync2 features.
        let device = unsafe { instance.create_device(physical, &device_info, None).ok()? };
        // SAFETY: Querying queue 0 from valid logical device and queue family.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: Creating command pool on valid logical device.
        let command_pool = unsafe { device.create_command_pool(&pool_info, None).ok()? };
        // SAFETY: Wrapping valid Vulkan handles into DeviceContext.
        let ctx = unsafe {
            DeviceContext::from_vulkan(&instance, physical, device, queue, queue_family_index)
        };

        Some(Self {
            _entry: entry,
            instance,
            debug_loader,
            debug_messenger,
            vvl_errors,
            user_data_ptr,
            ctx,
            command_pool,
        })
    }

    fn take_vvl_errors(&self) -> Vec<String> {
        self.vvl_errors
            .lock()
            .map(|mut guard| core::mem::take(&mut *guard))
            .unwrap_or_default()
    }
}

impl Drop for VvlHarness {
    fn drop(&mut self) {
        // SAFETY: Waiting for device idle and destroying owned Vulkan handles in reverse order.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let (Some(loader), Some(messenger)) = (&self.debug_loader, self.debug_messenger) {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            let _ = Arc::from_raw(self.user_data_ptr);
            self.instance.destroy_instance(None);
        }
    }
}

fn shader_spv_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("shaders")
        .join("spv")
}

fn load_prebuilt_shader(name: &str, stage: ShaderStage) -> ShaderModuleDesc {
    let dir = shader_spv_dir();
    load_spirv_module_from_files(
        stage,
        "main",
        name,
        &dir.join(format!("{name}.spv")),
        &dir.join(format!("{name}.refl.json")),
    )
    .unwrap_or_else(|err| panic!("failed to load shader {name}: {err}"))
}

struct MultiViewportProbeStrategy {
    fullscreen_vert: ShaderModuleDesc,
    tint_frag: ShaderModuleDesc,
    post_comp: ShaderModuleDesc,
    fill_rgba: [f32; 4],
}

impl MultiViewportProbeStrategy {
    fn new(fill_rgba: [f32; 4]) -> Self {
        Self {
            fullscreen_vert: load_prebuilt_shader("stylized_fullscreen.vert", ShaderStage::Vertex),
            tint_frag: load_prebuilt_shader("stylized_tint.frag", ShaderStage::Fragment),
            post_comp: load_prebuilt_shader("stylized_post.comp", ShaderStage::Compute),
            fill_rgba,
        }
    }
}

impl RenderStrategy for MultiViewportProbeStrategy {
    fn name(&self) -> &'static str {
        "r5_multi_viewport_probe"
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: CanvasFormat::Rgba8Unorm,
            extent: CanvasExtent::FULL_VIEWPORT,
            dimension: CanvasDimension::D2,
            mip_levels: 1,
            msaa_samples: 1,
            usage: CanvasUsage::COLOR_ATTACHMENT
                | CanvasUsage::STORAGE
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_SRC,
            lifetime: CanvasLifetime::Transient,
        });

        let ddgi_atlas = plan.add_canvas(CanvasDesc {
            name: "ddgi_atlas".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            extent: CanvasExtent::Absolute {
                width: input.viewport_width.max(1),
                height: input.viewport_height.max(1),
            },
            dimension: CanvasDimension::D2,
            mip_levels: 1,
            msaa_samples: 1,
            usage: CanvasUsage::COLOR_ATTACHMENT
                | CanvasUsage::STORAGE
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_DST,
            lifetime: CanvasLifetime::History,
        });

        let p_fill = plan.add_pipeline(ShaderPipelineDesc::Graphics(Box::new(
            GraphicsPipelineDesc {
                vertex_shader: self.fullscreen_vert.clone(),
                fragment_shader: Some(self.tint_frag.clone()),
                vertex_layout: VertexInputLayout::default(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_state: DepthState::DISABLED,
                stencil_state: StencilState::default(),
                blend_states: vec![BlendState::OPAQUE],
                color_formats: vec![CanvasFormat::Rgba8Unorm],
                depth_stencil_format: None,
                msaa_samples: 1,
                push_constant_size: 16,
            },
        )));
        let mut tint_bytes = Vec::with_capacity(16);
        for c in self.fill_rgba {
            tint_bytes.extend_from_slice(&c.to_le_bytes());
        }

        if input.viewport_role.is_secondary() {
            plan.add_pass(PassDesc {
                name: "compose_secondary".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: ddgi_atlas,
                        access: PassResourceAccess::HistoryPreviousRead,
                    },
                    PassResourceBinding {
                        canvas: plan.output_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: plan.output_canvas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: true,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: p_fill,
                    primitive: DrawPrimitive::FullscreenTriangle,
                    push_constants: tint_bytes,
                })],
            });
        } else {
            let p_compute = plan.add_pipeline(ShaderPipelineDesc::Compute(ComputePipelineDesc {
                compute_shader: self.post_comp.clone(),
                workgroup_size: [8, 8, 1],
                push_constant_size: 16,
            }));

            plan.add_pass(PassDesc {
                name: "ddgi_recompute".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: ddgi_atlas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: ddgi_atlas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: false,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: p_fill,
                    primitive: DrawPrimitive::FullscreenTriangle,
                    push_constants: tint_bytes,
                })],
            });

            let mut post_bytes = Vec::with_capacity(16);
            post_bytes.extend_from_slice(&input.viewport_width.max(1).to_le_bytes());
            post_bytes.extend_from_slice(&input.viewport_height.max(1).to_le_bytes());
            post_bytes.extend_from_slice(&10.0f32.to_le_bytes());
            post_bytes.extend_from_slice(&0.0f32.to_le_bytes());

            plan.add_pass(PassDesc {
                name: "compose_output".to_owned(),
                kind: PassKind::Compute,
                accesses: vec![
                    PassResourceBinding {
                        canvas: ddgi_atlas,
                        access: PassResourceAccess::StorageRead,
                    },
                    PassResourceBinding {
                        canvas: plan.output_canvas,
                        access: PassResourceAccess::StorageWrite,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: Vec::new(),
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: true,
                commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                    pipeline: p_compute,
                    group_count: [
                        input.viewport_width.max(1).div_ceil(8),
                        input.viewport_height.max(1).div_ceil(8),
                        1,
                    ],
                    push_constants: post_bytes,
                })],
            });
        }

        plan.validate()?;
        Ok(plan)
    }
}

#[test]
fn d3_and_cube_array_transient_canvas_allocation_zero_vvl() {
    let Some(harness) = VvlHarness::try_new() else {
        eprintln!(
            "skipping d3_and_cube_array_transient_canvas_allocation_zero_vvl (no UNBOUND_TEST_GPU / Vulkan ICD)"
        );
        return;
    };

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output_color".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        extent: CanvasExtent::FULL_VIEWPORT,
        dimension: CanvasDimension::D2,
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        lifetime: CanvasLifetime::Transient,
    });
    let _froxel = plan.add_canvas(CanvasDesc {
        name: "froxel_volume".to_owned(),
        format: CanvasFormat::Rgba16Float,
        extent: CanvasExtent::Absolute {
            width: 32,
            height: 18,
        },
        dimension: CanvasDimension::D3 { depth: 8 },
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
        lifetime: CanvasLifetime::Transient,
    });
    let _probes = plan.add_canvas(CanvasDesc {
        name: "probe_cube_array".to_owned(),
        format: CanvasFormat::Rgba16Float,
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        dimension: CanvasDimension::CubeArray { layers: 2 },
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
        lifetime: CanvasLifetime::Transient,
    });

    let mut canvases = ViewportTransientCanvases::default();
    canvases
        .sync_plan(&harness.ctx, &plan, (64, 64), 1.0, 1, 0)
        .expect("D3 and CubeArray transient allocation must succeed");
    assert_eq!(canvases.len(), 2);
    assert!(canvases.vram_bytes() > 0);
    canvases.destroy(&harness.ctx.device);

    let vvl_errors = harness.take_vvl_errors();
    assert!(
        vvl_errors.is_empty(),
        "expected 0 VVL errors for D3 + CubeArray allocation, got: {vvl_errors:#?}"
    );
}

#[test]
fn primary_and_secondary_share_external_bindings_and_skip_recompute_pass_zero_vvl() {
    let Some(harness) = VvlHarness::try_new() else {
        eprintln!(
            "skipping primary_and_secondary_share_external_bindings_and_skip_recompute_pass_zero_vvl (no UNBOUND_TEST_GPU / Vulkan ICD)"
        );
        return;
    };

    let extent = (32u32, 32u32);
    let scene_domain_id = 77u64;
    let vp_primary = ViewportId::new(101);
    let vp_secondary = ViewportId::new(202);
    let device_raw = harness.ctx.device.handle().as_raw();

    let world_state = SharedWorldStatePool::new();
    assert_eq!(
        world_state.register_viewport(
            device_raw,
            scene_domain_id,
            vp_primary,
            ViewportRole::Primary
        ),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.register_viewport(
            device_raw,
            scene_domain_id,
            vp_secondary,
            ViewportRole::Secondary
        ),
        ViewportRole::Secondary
    );

    let mut strategy = MultiViewportProbeStrategy::new([0.25, 0.75, 0.50, 1.0]);
    let primary_input = StrategyFrameInput::new(extent.0, extent.1)
        .with_viewport_role(ViewportRole::Primary)
        .with_scene_domain_id(scene_domain_id);
    let secondary_input = StrategyFrameInput::new(extent.0, extent.1)
        .with_viewport_role(ViewportRole::Secondary)
        .with_scene_domain_id(scene_domain_id);

    let primary_plan = strategy
        .build_frame_plan(&primary_input)
        .expect("primary plan");
    let secondary_plan = strategy
        .build_frame_plan(&secondary_input)
        .expect("secondary plan");

    assert_eq!(primary_plan.passes.len(), 2);
    assert_eq!(secondary_plan.passes.len(), 1);
    assert_eq!(secondary_plan.passes[0].name, "compose_secondary");

    let mut runner_primary =
        CustomStrategyRunner::new(harness.ctx.clone()).expect("primary runner");
    let mut runner_secondary =
        CustomStrategyRunner::new(harness.ctx.clone()).expect("secondary runner");
    let resource_table = SimpleDrawResourceTable::default();
    let empty_overrides = BTreeMap::new();

    let mut primary_diag = None;
    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        let (diag, _) = runner_primary.execute_plan(
            cmd,
            &primary_plan,
            extent,
            &resource_table,
            &[],
            &empty_overrides,
            1,
            0,
            Some(StrategyExecutionRouting::primary(
                vp_primary,
                scene_domain_id,
                Some(&world_state),
            )),
        )?;
        primary_diag = Some(diag);
        Ok(())
    })
    .expect("primary submit");
    let primary_diag = primary_diag.expect("primary diagnostics");

    assert_eq!(primary_diag.passes.len(), 2);
    let published = world_state.lookup_bindings(device_raw, scene_domain_id);
    let published_ddgi = published
        .iter()
        .find(|b| b.canvas_name == "ddgi_atlas")
        .expect("primary must publish ddgi_atlas to SharedWorldStatePool");
    assert_eq!(published_ddgi.publisher_viewport_id, Some(vp_primary));
    let published_ddgi_image = published_ddgi.image;

    let secondary_captures = vec![(
        1u64,
        PassCaptureTarget::pass_canvas("compose_secondary", "output_color"),
    )];
    let mut secondary_diag = None;
    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: published_ddgi_image,
                aspect: vk::ImageAspectFlags::COLOR,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_READ,
                dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let (diag, _) = runner_secondary.execute_plan(
            cmd,
            &secondary_plan,
            extent,
            &resource_table,
            &secondary_captures,
            &empty_overrides,
            1,
            0,
            Some(StrategyExecutionRouting::secondary(
                vp_secondary,
                scene_domain_id,
                Some(&world_state),
            )),
        )?;
        secondary_diag = Some(diag);
        Ok(())
    })
    .expect("secondary submit");
    let secondary_diag = secondary_diag.expect("secondary diagnostics");

    assert_eq!(secondary_diag.passes.len(), 1);
    assert_eq!(secondary_diag.passes[0].name, "compose_secondary");
    assert!(
        runner_secondary.vram_bytes() < runner_primary.vram_bytes(),
        "secondary must skip local ddgi_atlas allocation (secondary={} vs primary={})",
        runner_secondary.vram_bytes(),
        runner_primary.vram_bytes()
    );

    let captures = runner_secondary.drain_all_captures_idle();
    assert_eq!(captures.len(), 1);
    let captured = captures
        .into_iter()
        .next()
        .expect("capture")
        .2
        .expect("capture readback");
    assert_eq!(captured.width, extent.0);
    assert_eq!(captured.height, extent.1);
    let center_idx = (((extent.1 / 2) * extent.0 + (extent.0 / 2)) * 4) as usize;
    let px = &captured.raw_bytes[center_idx..center_idx + 4];
    assert!(
        px[0].abs_diff(64) <= 2 && px[1].abs_diff(191) <= 2 && px[2].abs_diff(128) <= 2,
        "secondary output pixel must match primary ddgi_atlas value (expected ~(64,191,128), got {px:?})"
    );

    runner_secondary.destroy();
    runner_primary.destroy();

    let vvl_errors = harness.take_vvl_errors();
    assert!(
        vvl_errors.is_empty(),
        "expected 0 VVL errors for multi-viewport routing, got: {vvl_errors:#?}"
    );
}

#[test]
fn controller_and_pool_route_roles_domains_and_promotion() {
    let assets = SharedHostAssetPool::new();
    let world_state = SharedWorldStatePool::new();
    let vp1 = ViewportId::new(1);
    let vp2 = ViewportId::new(2);
    let vp3 = ViewportId::new(3);

    let c1 = Viewport3DHostController::with_shared_pools(vp1, assets.clone(), world_state.clone());
    let c2 = Viewport3DHostController::with_shared_pools(vp2, assets.clone(), world_state.clone());
    let c3 = Viewport3DHostController::with_shared_pools(vp3, assets, world_state.clone());

    c1.set_viewport_role(ViewportRole::Primary);
    c1.set_scene_domain_id(5);
    c2.set_viewport_role(ViewportRole::Secondary);
    c2.set_scene_domain_id(5);
    c3.set_viewport_role(ViewportRole::Preview);
    c3.set_scene_domain_id(5);

    assert_eq!(c1.viewport_role(), ViewportRole::Primary);
    assert_eq!(c2.viewport_role(), ViewportRole::Secondary);
    assert_eq!(c3.viewport_role(), ViewportRole::Preview);
    assert_eq!(c1.scene_domain_id(), 5);

    assert_eq!(
        world_state.register_viewport(99, 5, vp1, c1.viewport_role()),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.register_viewport(99, 5, vp2, c2.viewport_role()),
        ViewportRole::Secondary
    );
    assert_eq!(
        world_state.register_viewport(99, 5, vp3, c3.viewport_role()),
        ViewportRole::Preview
    );

    let promoted = world_state.unregister_viewport(99, vp1);
    assert_eq!(promoted, Some(vp2));
    assert_eq!(
        world_state.effective_role(99, 5, vp2, ViewportRole::Secondary),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.effective_role(99, 5, vp3, ViewportRole::Preview),
        ViewportRole::Preview
    );
}
