use std::ffi::{CStr, c_void};
use std::sync::Mutex;

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_pipelines::passes::gpu_particles::{
    ComputeVfxBuffers, ComputeVfxConfig, ComputeVfxFrameParams, ComputeVfxPart, GpuParticle,
    INVALID_VFX_BINDLESS_HANDLE, ParticleBlendMode, ParticleBucketCounters, ParticleCounters,
    ParticleDrawIndexedIndirectCommand, SimDispatchIndirectArgs, VFX_ADDITIVE_BLEND_STATE,
    VfxEmitPushConstants, VfxPrepDrawArgsPushConstants, VfxPrepSimArgsPushConstants,
    VfxRenderPushConstants, VfxSimulatePushConstants, vfx_billboard_quad_mesh_data,
};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageDesc, cmd_transition_image, create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessSamplerDesc, BlendFactor, BlendOp,
    BlendState, CameraUniform, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId,
    CanvasLifetime, CanvasUsage, ColorAttachmentDesc, ColorWriteMask, CompiledPipelineInfo,
    DepthStencilAttachmentDesc, DeviceContext, GpuMesh, ImageBarrierDesc, LoadOp, MeshDrawBinding,
    MeshId, PassCommand, PassDesc, PassExecutionStats, PassKind, PassResourceAccess,
    PassResourceBinding, RenderGraphExecutor, ShaderPipelineCacheKey, ShaderPipelineHandle,
    SimpleDrawResourceTable, StoreOp, StrategyFramePlan, VulkanBindlessPool, look_at_rh_glam,
    perspective_rh_zo_reverse_z_glam, record_dispatch_compute, record_dispatch_compute_indirect,
    record_draw_primitive, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};

struct ValidationCapture {
    errors: Mutex<Vec<String>>,
}

unsafe extern "system" fn debug_utils_callback(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _ty: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user_data: *mut c_void,
) -> vk::Bool32 {
    if callback_data.is_null() || user_data.is_null() {
        return vk::FALSE;
    }
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        // SAFETY: Vulkan guarantees callback_data and user_data remain valid during the callback.
        let data = unsafe { &*callback_data };
        let msg = if data.p_message.is_null() {
            "<null validation message>".to_owned()
        } else {
            // SAFETY: Vulkan guarantees p_message is a valid NUL-terminated C string.
            unsafe { CStr::from_ptr(data.p_message) }
                .to_string_lossy()
                .into_owned()
        };
        // SAFETY: user_data points to the pinned ValidationCapture owned by VfxVulkanHarness.
        let capture = unsafe { &*(user_data.cast::<ValidationCapture>()) };
        if let Ok(mut guard) = capture.errors.lock() {
            guard.push(msg);
        }
    }
    vk::FALSE
}

fn gpu_test_env_requested() -> Option<String> {
    std::env::var("UNBOUND_TEST_GPU")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

fn words_to_bytes(words: &[u32]) -> &[u8] {
    bytemuck::cast_slice(words)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn map_blend_factor(factor: BlendFactor) -> vk::BlendFactor {
    match factor {
        BlendFactor::Zero => vk::BlendFactor::ZERO,
        BlendFactor::One => vk::BlendFactor::ONE,
        BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        BlendFactor::DstAlpha => vk::BlendFactor::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
    }
}

fn map_blend_op(op: BlendOp) -> vk::BlendOp {
    match op {
        BlendOp::Add => vk::BlendOp::ADD,
        BlendOp::Subtract => vk::BlendOp::SUBTRACT,
        BlendOp::ReverseSubtract => vk::BlendOp::REVERSE_SUBTRACT,
        BlendOp::Min => vk::BlendOp::MIN,
        BlendOp::Max => vk::BlendOp::MAX,
    }
}

fn make_camera_uniform(width: u32, height: u32) -> (CameraUniform, f32, f32) {
    let near = 0.1_f32;
    let far = 100.0_f32;
    let eye = Vec3::new(0.0, 0.0, 5.0);
    let target = Vec3::ZERO;
    let up = Vec3::Y;
    let view = look_at_rh_glam(eye, target, up);
    let aspect = (width as f32) / (height.max(1) as f32);
    let proj = perspective_rh_zo_reverse_z_glam(60.0_f32.to_radians(), aspect, near, far);
    let view_proj = proj * view;
    let inv_view_proj = view_proj.inverse();
    let cam = CameraUniform {
        view_proj: view_proj.to_cols_array_2d(),
        view: view.to_cols_array_2d(),
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        camera_pos_exposure: [eye.x, eye.y, eye.z, 1.0],
        clip_and_viewport: [near, far, width as f32, height as f32],
        unjittered_view_proj: view_proj.to_cols_array_2d(),
        prev_view_proj: view_proj.to_cols_array_2d(),
        jitter_offset: [0.0, 0.0],
        prev_jitter_offset: [0.0, 0.0],
        frame_index: 0,
        history_flags: 0,
        _pad_history: [0, 0],
    };
    (cam, near, far)
}

fn linear_z_to_reverse_z(linear_z: f32, near: f32, far: f32) -> f32 {
    let clamped = linear_z.clamp(near, far);
    ((near * far) / clamped - near) / (far - near)
}

struct CompiledPipelinePair {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    push_constant_size: u32,
}

struct VfxVulkanHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    validation_capture: Box<ValidationCapture>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    destroyed: bool,
}

impl VfxVulkanHarness {
    fn try_new() -> Option<(Self, VulkanBindlessPool)> {
        let env_gpu = gpu_test_env_requested();
        let force_cpu = env_gpu
            .as_deref()
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);

        // SAFETY: Loading the Vulkan loader shared library is safe when handled on error.
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(err) => {
                if env_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set, failed to load Vulkan loader: {err}");
                }
                eprintln!("[skip] Vulkan loader unavailable without UNBOUND_TEST_GPU: {err}");
                return None;
            }
        };

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        // SAFETY: Entry is validly loaded.
        let available_layers =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_validation_layer = available_layers.iter().any(|layer| {
            // SAFETY: layer_name is a NUL-terminated fixed-size C array from Vulkan.
            let name = unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) };
            name == validation_layer
        });

        // SAFETY: Entry is validly loaded.
        let available_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_debug_utils = available_exts.iter().any(|ext| {
            // SAFETY: extension_name is a NUL-terminated fixed-size C array from Vulkan.
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });

        let enable_validation = has_validation_layer && has_debug_utils;
        let enabled_layers: Vec<*const std::ffi::c_char> = if enable_validation {
            vec![validation_layer.as_ptr()]
        } else {
            Vec::new()
        };
        let enabled_exts: Vec<*const std::ffi::c_char> = if enable_validation {
            vec![ash::ext::debug_utils::NAME.as_ptr()]
        } else {
            Vec::new()
        };

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-gpu-particles-lavapipe")
            .api_version(vk::API_VERSION_1_3);
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&enabled_layers)
            .enabled_extension_names(&enabled_exts);

        // SAFETY: InstanceCreateInfo pointers remain valid for the duration of create_instance.
        let instance = match unsafe { entry.create_instance(&instance_info, None) } {
            Ok(inst) => inst,
            Err(err) => {
                if env_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set, failed to create Vulkan instance: {err}");
                }
                eprintln!("[skip] Vulkan instance creation failed without UNBOUND_TEST_GPU: {err}");
                return None;
            }
        };

        let mut validation_capture = Box::new(ValidationCapture {
            errors: Mutex::new(Vec::new()),
        });
        let debug_utils = if enable_validation {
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
                .pfn_user_callback(Some(debug_utils_callback))
                .user_data((&mut *validation_capture as *mut ValidationCapture).cast::<c_void>());
            // SAFETY: messenger_info and user_data remain valid until messenger destruction.
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .expect("create debug utils messenger");
            Some((loader, messenger))
        } else {
            None
        };

        // SAFETY: instance is valid.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) if !devs.is_empty() => devs,
            Ok(_) => {
                if let Some((ref loader, messenger)) = debug_utils {
                    // SAFETY: messenger was created from instance.
                    unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
                }
                // SAFETY: instance is valid.
                unsafe { instance.destroy_instance(None) };
                if env_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set, but no Vulkan physical devices were found");
                }
                eprintln!("[skip] No Vulkan physical devices found without UNBOUND_TEST_GPU");
                return None;
            }
            Err(err) => {
                if let Some((ref loader, messenger)) = debug_utils {
                    // SAFETY: messenger was created from instance.
                    unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
                }
                // SAFETY: instance is valid.
                unsafe { instance.destroy_instance(None) };
                if env_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set, enumerate_physical_devices failed: {err}");
                }
                eprintln!(
                    "[skip] enumerate_physical_devices failed without UNBOUND_TEST_GPU: {err}"
                );
                return None;
            }
        };

        let chosen_pd = physical_devices
            .iter()
            .copied()
            .find(|&pd| {
                // SAFETY: pd is a valid physical device.
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if force_cpu {
                    props.device_type == vk::PhysicalDeviceType::CPU
                } else {
                    true
                }
            })
            .or_else(|| physical_devices.first().copied())
            .expect("at least one physical device");

        // SAFETY: chosen_pd is a valid physical device.
        let qf_props = unsafe { instance.get_physical_device_queue_family_properties(chosen_pd) };
        let queue_family_index = qf_props
            .iter()
            .enumerate()
            .find_map(|(idx, prop)| {
                let needed =
                    vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
                if prop.queue_flags.contains(needed) {
                    Some(idx as u32)
                } else {
                    None
                }
            })
            .expect("graphics+compute+transfer queue family");

        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feat2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut feat12)
            .push_next(&mut feat13);
        // SAFETY: chosen_pd is valid and feature structs are properly chained.
        unsafe { instance.get_physical_device_features2(chosen_pd, &mut feat2) };
        validate_bindless_vulkan12_features(&feat12).expect("bindless Vulkan 1.2 features");
        assert_eq!(
            feat12.draw_indirect_count,
            vk::TRUE,
            "drawIndirectCount feature is required"
        );
        assert_eq!(
            feat13.synchronization2,
            vk::TRUE,
            "synchronization2 feature is required"
        );
        assert_eq!(
            feat13.dynamic_rendering,
            vk::TRUE,
            "dynamicRendering feature is required"
        );

        let mut enabled_vk12 = required_bindless_vulkan12_features();
        enabled_vk12.draw_indirect_count = vk::TRUE;
        let mut enabled_vk13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true);
        let priorities = [1.0_f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .push_next(&mut enabled_vk12)
            .push_next(&mut enabled_vk13);

        // SAFETY: device_info references valid local structs for the call duration.
        let device = unsafe { instance.create_device(chosen_pd, &device_info, None) }
            .expect("create Vulkan 1.3 device");
        // SAFETY: queue_family_index was selected from chosen_pd.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        // SAFETY: instance, chosen_pd, device, and queue are valid and consistent.
        let ctx = unsafe {
            DeviceContext::from_vulkan(&instance, chosen_pd, device, queue, queue_family_index)
        };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: ctx.device is valid.
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
            .expect("create command pool");

        let pool_cfg = BindlessPoolConfig {
            max_textures: 256,
            max_samplers: 32,
            max_storage_buffers: 128,
            max_materials: 64,
            material_slot_bytes: 64,
            max_cubemaps: 16,
            max_textures_3d: 16,
            max_storage_images_2d: 16,
            max_storage_images_3d: 16,
        };
        let bindless_pool =
            VulkanBindlessPool::new(ctx.clone(), pool_cfg).expect("create VulkanBindlessPool");

        let harness = Self {
            _entry: entry,
            instance,
            debug_utils,
            validation_capture,
            ctx,
            command_pool,
            destroyed: false,
        };
        Some((harness, bindless_pool))
    }

    fn create_compute_pipeline(
        &self,
        set0_layout: vk::DescriptorSetLayout,
        spirv_words: &[u32],
        push_constant_size: u32,
    ) -> CompiledPipelinePair {
        let module =
            create_shader_module(&self.ctx.device, words_to_bytes(spirv_words)).expect("shader");
        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_size);
        let set_layouts = [set0_layout];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        // SAFETY: layout_info pointers are valid for the call duration.
        let layout = unsafe { self.ctx.device.create_pipeline_layout(&layout_info, None) }
            .expect("compute pipeline layout");
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        // SAFETY: pipe_info and module are valid.
        let pipeline = unsafe {
            self.ctx
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        }
        .expect("compute pipeline")[0];
        // SAFETY: module is no longer needed after pipeline creation.
        unsafe { self.ctx.device.destroy_shader_module(module, None) };
        CompiledPipelinePair {
            pipeline,
            layout,
            push_constant_size,
        }
    }

    fn create_vfx_graphics_pipeline(
        &self,
        set0_layout: vk::DescriptorSetLayout,
        vert_words: &[u32],
        frag_words: &[u32],
        push_constant_size: u32,
        blend: BlendState,
    ) -> CompiledPipelinePair {
        let vert_mod =
            create_shader_module(&self.ctx.device, words_to_bytes(vert_words)).expect("vert");
        let frag_mod =
            create_shader_module(&self.ctx.device, words_to_bytes(frag_words)).expect("frag");
        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(push_constant_size);
        let set_layouts = [set0_layout];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        // SAFETY: layout_info pointers are valid for the call duration.
        let layout = unsafe { self.ctx.device.create_pipeline_layout(&layout_info, None) }
            .expect("graphics pipeline layout");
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
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(false)
            .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
        let color_write_mask = if blend.write_mask == ColorWriteMask::ALL {
            vk::ColorComponentFlags::RGBA
        } else {
            vk::ColorComponentFlags::from_raw(u32::from(blend.write_mask.bits()))
        };
        let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(blend.enabled)
            .src_color_blend_factor(map_blend_factor(blend.src_color))
            .dst_color_blend_factor(map_blend_factor(blend.dst_color))
            .color_blend_op(map_blend_op(blend.color_op))
            .src_alpha_blend_factor(map_blend_factor(blend.src_alpha))
            .dst_alpha_blend_factor(map_blend_factor(blend.dst_alpha))
            .alpha_blend_op(map_blend_op(blend.alpha_op))
            .color_write_mask(color_write_mask);
        let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&color_blend_attachment));
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let color_formats = [vk::Format::R16G16B16A16_SFLOAT];
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(vk::Format::D32_SFLOAT);

        let gp_info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterizer)
            .multisample_state(&multisampling)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blending)
            .dynamic_state(&dynamic_state)
            .layout(layout)
            .push_next(&mut rendering_info);
        // SAFETY: gp_info references valid modules and local structs.
        let pipeline = unsafe {
            self.ctx
                .device
                .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
        }
        .expect("vfx graphics pipeline")[0];
        // SAFETY: shader modules are no longer needed after pipeline creation.
        unsafe {
            self.ctx.device.destroy_shader_module(vert_mod, None);
            self.ctx.device.destroy_shader_module(frag_mod, None);
        }
        CompiledPipelinePair {
            pipeline,
            layout,
            push_constant_size,
        }
    }

    fn destroy_pipeline_pair(&self, pair: CompiledPipelinePair) {
        // SAFETY: pipeline and layout belong to self.ctx.device and GPU work has completed.
        unsafe {
            self.ctx.device.destroy_pipeline(pair.pipeline, None);
            self.ctx.device.destroy_pipeline_layout(pair.layout, None);
        }
    }

    fn assert_no_validation_errors(&self, context: &str) {
        let errs = self
            .validation_capture
            .errors
            .lock()
            .expect("lock validation errors")
            .clone();
        assert!(
            errs.is_empty(),
            "[{context}] Vulkan Validation Layer reported {} error(s):\n{}",
            errs.len(),
            errs.join("\n")
        );
    }

    fn destroy(mut self, mut bindless_pool: VulkanBindlessPool) {
        // SAFETY: Waiting for idle before destroying Vulkan resources.
        let _ = unsafe { self.ctx.device.device_wait_idle() };
        bindless_pool.destroy();
        // SAFETY: command_pool belongs to self.ctx.device.
        unsafe {
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
        }
        if let Some((ref loader, messenger)) = self.debug_utils {
            // SAFETY: messenger was created from self.instance.
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        // SAFETY: self.instance is valid.
        unsafe { self.instance.destroy_instance(None) };
        self.destroyed = true;
    }
}

struct VfxRuntimeRig {
    max_particles: u32,
    buffers: ComputeVfxBuffers,
    quad_mesh: GpuMesh,
    emit_pipe: CompiledPipelinePair,
    prep_sim_pipe: CompiledPipelinePair,
    simulate_pipe: CompiledPipelinePair,
    prep_draw_pipe: CompiledPipelinePair,
    render_alpha_pipe: CompiledPipelinePair,
    render_additive_pipe: CompiledPipelinePair,
    linear_sampler: u32,
    depth_snapshot_image: GpuImage,
    depth_snapshot_tex_handle: u32,
    width: u32,
    height: u32,
}

impl VfxRuntimeRig {
    fn new(
        harness: &VfxVulkanHarness,
        pool: &mut VulkanBindlessPool,
        max_particles: u32,
        width: u32,
        height: u32,
        initial_depth_raw: f32,
    ) -> Self {
        let dead_init: Vec<u32> = (0..max_particles).collect();
        let zero_u32 = vec![0_u32; max_particles as usize];
        let zero_particles = vec![GpuParticle::default(); max_particles as usize];
        let init_counters = ParticleCounters::initialized(max_particles);
        let init_buckets = ParticleBucketCounters::default();
        let init_sim_indirect = SimDispatchIndirectArgs {
            group_count_x: 0,
            group_count_y: 1,
            group_count_z: 1,
            _pad: 0,
        };
        let init_draw_indirect = [ParticleDrawIndexedIndirectCommand::default(); 2];
        let (cam, _, _) = make_camera_uniform(width, height);

        let dead_list = pool
            .create_storage_buffer_from_slice(&dead_init)
            .expect("dead_list");
        let alive_list_a = pool
            .create_storage_buffer_from_slice(&zero_u32)
            .expect("alive_list_a");
        let alive_list_b = pool
            .create_storage_buffer_from_slice(&zero_u32)
            .expect("alive_list_b");
        let alive_alpha_list = pool
            .create_storage_buffer_from_slice(&zero_u32)
            .expect("alive_alpha_list");
        let alive_additive_list = pool
            .create_storage_buffer_from_slice(&zero_u32)
            .expect("alive_additive_list");
        let particle_state = pool
            .create_storage_buffer_from_slice(&zero_particles)
            .expect("particle_state");
        let counters = pool
            .create_storage_buffer_from_slice(&[init_counters])
            .expect("counters");
        let bucket_counters = pool
            .create_storage_buffer_from_slice(&[init_buckets])
            .expect("bucket_counters");
        let sim_indirect = pool
            .create_storage_buffer_from_slice(&[init_sim_indirect])
            .expect("sim_indirect");
        let draw_indirect = pool
            .create_storage_buffer_from_slice(&init_draw_indirect)
            .expect("draw_indirect");
        let emit_requests = pool
            .create_storage_buffer_from_slice(&zero_particles)
            .expect("emit_requests");
        let camera_uniform = pool
            .create_storage_buffer_from_slice(&[cam])
            .expect("camera_uniform");

        let quad_mesh = GpuMesh::upload(&harness.ctx, vfx_billboard_quad_mesh_data())
            .expect("upload billboard quad");

        let set0_layout = pool.descriptor_set_layout();
        let emit_pipe = harness.create_compute_pipeline(
            set0_layout,
            ComputeVfxPart::emit_shader_spirv(),
            core::mem::size_of::<VfxEmitPushConstants>() as u32,
        );
        let prep_sim_pipe = harness.create_compute_pipeline(
            set0_layout,
            ComputeVfxPart::prep_sim_args_shader_spirv(),
            core::mem::size_of::<VfxPrepSimArgsPushConstants>() as u32,
        );
        let simulate_pipe = harness.create_compute_pipeline(
            set0_layout,
            ComputeVfxPart::simulate_shader_spirv(),
            core::mem::size_of::<VfxSimulatePushConstants>() as u32,
        );
        let prep_draw_pipe = harness.create_compute_pipeline(
            set0_layout,
            ComputeVfxPart::prep_draw_args_shader_spirv(),
            core::mem::size_of::<VfxPrepDrawArgsPushConstants>() as u32,
        );
        let render_pc_size = core::mem::size_of::<VfxRenderPushConstants>() as u32;
        let render_alpha_pipe = harness.create_vfx_graphics_pipeline(
            set0_layout,
            ComputeVfxPart::render_vert_shader_spirv(),
            ComputeVfxPart::render_frag_shader_spirv(),
            render_pc_size,
            BlendState::ALPHA_BLEND,
        );
        let render_additive_pipe = harness.create_vfx_graphics_pipeline(
            set0_layout,
            ComputeVfxPart::render_vert_shader_spirv(),
            ComputeVfxPart::render_frag_shader_spirv(),
            render_pc_size,
            VFX_ADDITIVE_BLEND_STATE,
        );

        let linear_sampler = pool
            .create_sampler(BindlessSamplerDesc::linear_clamp())
            .expect("create linear sampler")
            .raw();

        let depth_snapshot_image = GpuImage::new(
            &harness.ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R32_SFLOAT,
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )
        .expect("create depth snapshot image");

        let depth_pixels = vec![initial_depth_raw; (width * height) as usize];
        let mut depth_staging = GpuBuffer::new(
            &harness.ctx,
            (depth_pixels.len() * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("depth staging");
        depth_staging
            .write_bytes(&harness.ctx.device, bytemuck::cast_slice(&depth_pixels))
            .expect("write depth staging");

        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: depth_snapshot_image.image,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            // SAFETY: staging buffer and image are valid and in transfer layouts.
            unsafe {
                harness.ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    depth_staging.buffer,
                    depth_snapshot_image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: depth_snapshot_image.image,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access: vk::AccessFlags2::SHADER_READ,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            Ok(())
        })
        .expect("upload depth snapshot");
        depth_staging.destroy(&harness.ctx.device);

        let depth_snapshot_tex_handle = pool
            .register_external_texture_2d(depth_snapshot_image.view)
            .expect("register depth snapshot texture")
            .raw();

        let buffers = ComputeVfxBuffers {
            dead_list,
            alive_list_a,
            alive_list_b,
            alive_alpha_list,
            alive_additive_list,
            particle_state,
            counters,
            bucket_counters,
            sim_indirect,
            draw_indirect,
            emit_requests,
            camera_uniform,
            billboard_mesh_id: MeshId::new(1),
        };

        Self {
            max_particles,
            buffers,
            quad_mesh,
            emit_pipe,
            prep_sim_pipe,
            simulate_pipe,
            prep_draw_pipe,
            render_alpha_pipe,
            render_additive_pipe,
            linear_sampler,
            depth_snapshot_image,
            depth_snapshot_tex_handle,
            width,
            height,
        }
    }

    fn upload_emit_requests(&self, pool: &VulkanBindlessPool, particles: &[GpuParticle]) {
        if !particles.is_empty() {
            pool.update_storage_buffer(self.buffers.emit_requests, bytemuck::cast_slice(particles))
                .expect("upload emit requests");
        }
    }

    fn execute_frame(
        &self,
        harness: &VfxVulkanHarness,
        pool: &VulkanBindlessPool,
        executor: &mut RenderGraphExecutor,
        clear_color: [f32; 4],
        params: &ComputeVfxFrameParams,
    ) -> Vec<[f32; 4]> {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "hdr_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let color_canvas = CanvasId::new(0);
        let depth_canvas = plan.add_canvas(CanvasDesc {
            name: "prepass_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
        });

        plan.add_pass(PassDesc {
            name: "clear_hdr_and_depth".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding::new(color_canvas, PassResourceAccess::ColorAttachmentWrite),
                PassResourceBinding::new(depth_canvas, PassResourceAccess::DepthStencilWrite),
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: color_canvas,
                load_op: LoadOp::Clear(clear_color),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_canvas,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        let cfg = ComputeVfxConfig {
            max_particles: self.max_particles,
            ..ComputeVfxConfig::standard()
        };
        let part = ComputeVfxPart::new(cfg).expect("ComputeVfxPart");
        let outputs = part
            .attach(
                &mut plan,
                color_canvas,
                depth_canvas,
                None,
                &self.buffers,
                params,
            )
            .expect("attach")
            .expect("enabled");

        let buffer_handles = [
            self.buffers.dead_list,
            self.buffers.alive_list_a,
            self.buffers.alive_list_b,
            self.buffers.alive_alpha_list,
            self.buffers.alive_additive_list,
            self.buffers.particle_state,
            self.buffers.counters,
            self.buffers.bucket_counters,
            self.buffers.sim_indirect,
            self.buffers.draw_indirect,
            self.buffers.emit_requests,
            self.buffers.camera_uniform,
        ];
        let mut buffer_bindings: Vec<(BindlessBufferHandle, vk::Buffer)> =
            Vec::with_capacity(buffer_handles.len());
        let mut resolver = SimpleDrawResourceTable::default();
        for handle in buffer_handles {
            let vk_buf = pool.storage_buffer_vk(handle).expect("vk buffer");
            buffer_bindings.push((handle, vk_buf));
            resolver.insert_buffer(handle, vk_buf);
        }
        resolver.insert_mesh(
            self.buffers.billboard_mesh_id,
            MeshDrawBinding {
                vertex_buffer: Some(self.quad_mesh.active_vbo()),
                vertex_buffer_offset: 0,
                index_buffer: Some(self.quad_mesh.ibo()),
                index_buffer_offset: 0,
                index_type: vk::IndexType::UINT32,
                vertex_count: 4,
                index_count: 6,
                first_index: 0,
                vertex_offset: 0,
            },
        );

        let set0 = pool.descriptor_set();
        let make_info = |pair: &CompiledPipelinePair,
                         bind_point: vk::PipelineBindPoint,
                         stage_flags: vk::ShaderStageFlags,
                         key: u64| {
            CompiledPipelineInfo {
                pipeline: pair.pipeline,
                layout: pair.layout,
                bind_point,
                push_constant_size: pair.push_constant_size,
                push_constant_stages: stage_flags,
                cache_key: ShaderPipelineCacheKey(key),
            }
        };
        let emit_info = make_info(
            &self.emit_pipe,
            vk::PipelineBindPoint::COMPUTE,
            vk::ShaderStageFlags::COMPUTE,
            0,
        );
        let prep_sim_info = make_info(
            &self.prep_sim_pipe,
            vk::PipelineBindPoint::COMPUTE,
            vk::ShaderStageFlags::COMPUTE,
            1,
        );
        let sim_info = make_info(
            &self.simulate_pipe,
            vk::PipelineBindPoint::COMPUTE,
            vk::ShaderStageFlags::COMPUTE,
            2,
        );
        let prep_draw_info = make_info(
            &self.prep_draw_pipe,
            vk::PipelineBindPoint::COMPUTE,
            vk::ShaderStageFlags::COMPUTE,
            3,
        );
        let alpha_info = make_info(
            &self.render_alpha_pipe,
            vk::PipelineBindPoint::GRAPHICS,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            4,
        );
        let additive_info = make_info(
            &self.render_additive_pipe,
            vk::PipelineBindPoint::GRAPHICS,
            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            5,
        );

        let mut hdr_image = vk::Image::null();
        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            let _report = executor
                .execute_plan_with_buffers(
                    cmd,
                    &plan,
                    self.width,
                    self.height,
                    &[],
                    &buffer_bindings,
                    |pass_ctx| {
                        let Some(desc) = pass_ctx.pass_desc else {
                            return Ok(PassExecutionStats::default());
                        };
                        if desc.name == "clear_hdr_and_depth" {
                            hdr_image = pass_ctx.canvas(color_canvas).expect("hdr canvas").image;
                            return Ok(PassExecutionStats::default());
                        }
                        let resolve_pipe = |handle: ShaderPipelineHandle| {
                            if Some(handle) == outputs.emit_pipeline {
                                (&self.emit_pipe, &emit_info, vk::PipelineBindPoint::COMPUTE)
                            } else if handle == outputs.prep_sim_pipeline {
                                (
                                    &self.prep_sim_pipe,
                                    &prep_sim_info,
                                    vk::PipelineBindPoint::COMPUTE,
                                )
                            } else if handle == outputs.simulate_pipeline {
                                (
                                    &self.simulate_pipe,
                                    &sim_info,
                                    vk::PipelineBindPoint::COMPUTE,
                                )
                            } else if handle == outputs.prep_draw_pipeline {
                                (
                                    &self.prep_draw_pipe,
                                    &prep_draw_info,
                                    vk::PipelineBindPoint::COMPUTE,
                                )
                            } else if handle == outputs.render_alpha_pipeline {
                                (
                                    &self.render_alpha_pipe,
                                    &alpha_info,
                                    vk::PipelineBindPoint::GRAPHICS,
                                )
                            } else {
                                (
                                    &self.render_additive_pipe,
                                    &additive_info,
                                    vk::PipelineBindPoint::GRAPHICS,
                                )
                            }
                        };

                        for cmd_item in &desc.commands {
                            match cmd_item {
                                PassCommand::DispatchCompute(dispatch) => {
                                    let (pair, info, bind_point) = resolve_pipe(dispatch.pipeline);
                                    // SAFETY: descriptor set 0 and layout are valid for this command buffer.
                                    unsafe {
                                        pass_ctx.device.cmd_bind_descriptor_sets(
                                            pass_ctx.cmd,
                                            bind_point,
                                            pair.layout,
                                            0,
                                            &[set0],
                                            &[],
                                        );
                                    }
                                    record_dispatch_compute(
                                        pass_ctx.device,
                                        pass_ctx.cmd,
                                        info,
                                        dispatch,
                                    )?;
                                }
                                PassCommand::DispatchComputeIndirect(dispatch) => {
                                    let (pair, info, bind_point) = resolve_pipe(dispatch.pipeline);
                                    // SAFETY: descriptor set 0 and layout are valid for this command buffer.
                                    unsafe {
                                        pass_ctx.device.cmd_bind_descriptor_sets(
                                            pass_ctx.cmd,
                                            bind_point,
                                            pair.layout,
                                            0,
                                            &[set0],
                                            &[],
                                        );
                                    }
                                    record_dispatch_compute_indirect(
                                        pass_ctx.device,
                                        pass_ctx.cmd,
                                        info,
                                        dispatch,
                                        &resolver,
                                    )?;
                                }
                                PassCommand::Draw(draw) => {
                                    let (pair, info, bind_point) = resolve_pipe(draw.pipeline);
                                    // SAFETY: viewport, scissor, pipeline, and descriptor set are valid.
                                    unsafe {
                                        let vp = vk::Viewport {
                                            x: 0.0,
                                            y: 0.0,
                                            width: self.width as f32,
                                            height: self.height as f32,
                                            min_depth: 0.0,
                                            max_depth: 1.0,
                                        };
                                        let sc = vk::Rect2D {
                                            offset: vk::Offset2D { x: 0, y: 0 },
                                            extent: vk::Extent2D {
                                                width: self.width,
                                                height: self.height,
                                            },
                                        };
                                        pass_ctx.device.cmd_set_viewport(pass_ctx.cmd, 0, &[vp]);
                                        pass_ctx.device.cmd_set_scissor(pass_ctx.cmd, 0, &[sc]);
                                        pass_ctx.device.cmd_bind_pipeline(
                                            pass_ctx.cmd,
                                            bind_point,
                                            pair.pipeline,
                                        );
                                        pass_ctx.device.cmd_bind_descriptor_sets(
                                            pass_ctx.cmd,
                                            bind_point,
                                            pair.layout,
                                            0,
                                            &[set0],
                                            &[],
                                        );
                                    }
                                    record_draw_primitive(
                                        pass_ctx.device,
                                        pass_ctx.cmd,
                                        info,
                                        &draw.primitive,
                                        &draw.push_constants,
                                        &resolver,
                                    )?;
                                }
                            }
                        }
                        Ok(PassExecutionStats::default())
                    },
                )
                .expect("execute VFX frame");
            Ok(())
        })
        .expect("submit VFX frame");

        assert_ne!(hdr_image, vk::Image::null());
        let pixel_count = (self.width * self.height) as usize;
        let readback_bytes = (pixel_count * 8) as u64;
        let mut readback = GpuBuffer::new(
            &harness.ctx,
            readback_bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("hdr readback buffer");
        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: hdr_image,
                    old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                });
            // SAFETY: hdr_image and readback buffer are valid for copy.
            unsafe {
                harness.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    hdr_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback.buffer,
                    &[region],
                );
            }
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: hdr_image,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            Ok(())
        })
        .expect("readback hdr image");

        let raw = readback
            .read_bytes(&harness.ctx.device, readback_bytes as usize)
            .expect("read hdr bytes");
        readback.destroy(&harness.ctx.device);

        let halves: &[u16] = bytemuck::cast_slice(&raw);
        let mut pixels = Vec::with_capacity(pixel_count);
        for chunk in halves.as_chunks::<4>().0 {
            let rgba = [
                f16_to_f32(chunk[0]),
                f16_to_f32(chunk[1]),
                f16_to_f32(chunk[2]),
                f16_to_f32(chunk[3]),
            ];
            for ch in rgba {
                assert!(ch.is_finite(), "non-finite HDR output detected: {rgba:?}");
            }
            pixels.push(rgba);
        }
        pixels
    }

    fn read_counters(&self, pool: &VulkanBindlessPool) -> ParticleCounters {
        let bytes = pool
            .read_storage_buffer(
                self.buffers.counters,
                core::mem::size_of::<ParticleCounters>(),
            )
            .expect("read ParticleCounters");
        *bytemuck::from_bytes(&bytes)
    }

    fn read_bucket_counters(&self, pool: &VulkanBindlessPool) -> ParticleBucketCounters {
        let bytes = pool
            .read_storage_buffer(
                self.buffers.bucket_counters,
                core::mem::size_of::<ParticleBucketCounters>(),
            )
            .expect("read ParticleBucketCounters");
        *bytemuck::from_bytes(&bytes)
    }

    fn read_particle(&self, pool: &VulkanBindlessPool, idx: usize) -> GpuParticle {
        let all = pool
            .read_storage_buffer(
                self.buffers.particle_state,
                (self.max_particles as usize) * core::mem::size_of::<GpuParticle>(),
            )
            .expect("read particle_state");
        let particles: &[GpuParticle] = bytemuck::cast_slice(&all);
        particles[idx]
    }

    fn destroy(mut self, harness: &VfxVulkanHarness) {
        self.quad_mesh.destroy(&harness.ctx.device);
        self.depth_snapshot_image.destroy(&harness.ctx.device);
        harness.destroy_pipeline_pair(self.emit_pipe);
        harness.destroy_pipeline_pair(self.prep_sim_pipe);
        harness.destroy_pipeline_pair(self.simulate_pipe);
        harness.destroy_pipeline_pair(self.prep_draw_pipe);
        harness.destroy_pipeline_pair(self.render_alpha_pipe);
        harness.destroy_pipeline_pair(self.render_additive_pipe);
    }
}

#[test]
fn vfx_conservation_and_over_emit() {
    let Some((harness, mut pool)) = VfxVulkanHarness::try_new() else {
        return;
    };
    let max_particles = 1024_u32;
    let rig = VfxRuntimeRig::new(&harness, &mut pool, max_particles, 32, 32, 0.0);
    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());

    let short_lived = GpuParticle::new(
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        0.15,
        [1.0, 0.5, 0.25, 1.0],
        0.2,
        ParticleBlendMode::AlphaBlended,
        0.5,
    );
    rig.upload_emit_requests(&pool, &[short_lived]);

    let schedule: &[(u32, f32)] = &[
        (256, 0.05),
        (512, 0.05),
        (2048, 0.05),
        (0, 0.06),
        (0, 0.06),
        (0, 0.06),
        (300, 0.04),
    ];

    for (frame_idx, &(emit_count, dt)) in schedule.iter().enumerate() {
        let params = ComputeVfxFrameParams {
            frame_index: frame_idx as u64,
            emit_count,
            emit_requests_capacity: 1,
            dt,
            gravity: [0.0, -2.0, 0.0],
            depth_snapshot_tex_handle: rig.depth_snapshot_tex_handle,
            linear_sampler_handle: rig.linear_sampler,
            ..ComputeVfxFrameParams::default()
        };
        let _ = rig.execute_frame(&harness, &pool, &mut executor, [0.0; 4], &params);
        let c = rig.read_counters(&pool);
        assert_eq!(
            c.dead_count + c.alive_count_curr,
            max_particles,
            "CAS conservation violated on frame {frame_idx}: {c:?}"
        );
        if frame_idx == 2 {
            assert_eq!(c.dead_count, 256);
            assert_eq!(c.alive_count_curr, max_particles - 256);
        }
        if frame_idx == 5 {
            assert_eq!(c.alive_count_curr, 0);
            assert_eq!(c.dead_count, max_particles);
        }
        if frame_idx == 6 {
            assert_eq!(c.alive_count_curr, 300);
            assert_eq!(c.dead_count, max_particles - 300);
        }
    }

    harness.assert_no_validation_errors("vfx_conservation_and_over_emit");
    executor.destroy();
    rig.destroy(&harness);
    harness.destroy(pool);
}

#[test]
fn vfx_zero_alive_empty_run() {
    let Some((harness, mut pool)) = VfxVulkanHarness::try_new() else {
        return;
    };
    let max_particles = 256_u32;
    let rig = VfxRuntimeRig::new(&harness, &mut pool, max_particles, 32, 32, 0.0);
    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());

    let params = ComputeVfxFrameParams {
        frame_index: 0,
        emit_count: 0,
        dt: 0.016,
        depth_snapshot_tex_handle: rig.depth_snapshot_tex_handle,
        linear_sampler_handle: rig.linear_sampler,
        ..ComputeVfxFrameParams::default()
    };
    let pixels = rig.execute_frame(
        &harness,
        &pool,
        &mut executor,
        [0.1, 0.2, 0.3, 1.0],
        &params,
    );
    let c = rig.read_counters(&pool);
    let b = rig.read_bucket_counters(&pool);

    assert_eq!(c.dead_count, max_particles);
    assert_eq!(c.alive_count_curr, 0);
    assert_eq!(c.draw_indirect_count, 0);
    assert_eq!(b.alpha_count, 0);
    assert_eq!(b.additive_count, 0);
    assert_eq!(b.alpha_draw_count, 0);
    assert_eq!(b.additive_draw_count, 0);
    assert!((pixels[0][0] - 0.1).abs() < 1e-2);
    assert!((pixels[0][1] - 0.2).abs() < 1e-2);
    assert!((pixels[0][2] - 0.3).abs() < 1e-2);

    harness.assert_no_validation_errors("vfx_zero_alive_empty_run");
    executor.destroy();
    rig.destroy(&harness);
    harness.destroy(pool);
}

#[test]
fn vfx_depth_collision_bounces_particle() {
    let Some((harness, mut pool)) = VfxVulkanHarness::try_new() else {
        return;
    };
    let (_, near, far) = make_camera_uniform(64, 64);
    let wall_reverse_z = linear_z_to_reverse_z(5.0, near, far);
    let rig = VfxRuntimeRig::new(&harness, &mut pool, 64, 64, 64, wall_reverse_z);
    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());

    let incoming = GpuParticle::new(
        [0.0, 0.0, 0.08],
        [0.0, 0.0, -4.0],
        2.0,
        [1.0, 1.0, 1.0, 1.0],
        0.25,
        ParticleBlendMode::AlphaBlended,
        0.5,
    );
    rig.upload_emit_requests(&pool, &[incoming]);

    let params = ComputeVfxFrameParams {
        frame_index: 0,
        emit_count: 1,
        emit_requests_capacity: 1,
        dt: 0.05,
        gravity: [0.0, 0.0, 0.0],
        drag: 0.0,
        depth_collision_enabled: true,
        collision_restitution: 0.8,
        collision_thickness: 1.0,
        depth_snapshot_tex_handle: rig.depth_snapshot_tex_handle,
        linear_sampler_handle: rig.linear_sampler,
        ..ComputeVfxFrameParams::default()
    };
    let _ = rig.execute_frame(&harness, &pool, &mut executor, [0.0; 4], &params);

    let c = rig.read_counters(&pool);
    assert_eq!(c.alive_count_curr, 1);
    assert_eq!(c.dead_count, 63);

    let bounced = rig.read_particle(&pool, 63);
    assert!(
        bounced.vel_lifetime[2] > 2.5,
        "expected particle to bounce back (+Z velocity), got {:?}",
        bounced.vel_lifetime
    );
    assert!(
        bounced.pos_age[2] >= 0.0,
        "expected collided particle to remain in front of wall, got {:?}",
        bounced.pos_age
    );
    for v in bounced.pos_age.iter().chain(bounced.vel_lifetime.iter()) {
        assert!(v.is_finite());
    }

    harness.assert_no_validation_errors("vfx_depth_collision_bounces_particle");
    executor.destroy();
    rig.destroy(&harness);
    harness.destroy(pool);
}

#[test]
fn vfx_soft_particle_depth_fade() {
    let Some((harness, mut pool)) = VfxVulkanHarness::try_new() else {
        return;
    };
    let width = 64_u32;
    let height = 64_u32;
    let (_, near, far) = make_camera_uniform(width, height);
    let wall_reverse_z = linear_z_to_reverse_z(5.0, near, far);
    let rig = VfxRuntimeRig::new(&harness, &mut pool, 64, width, height, wall_reverse_z);
    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());

    let near_wall_particle = GpuParticle::new(
        [-1.2, 0.0, 0.1],
        [0.0, 0.0, 0.0],
        2.0,
        [1.0, 0.0, 0.0, 1.0],
        1.4,
        ParticleBlendMode::AlphaBlended,
        1.0,
    );
    let far_from_wall_particle = GpuParticle::new(
        [1.2, 0.0, 1.5],
        [0.0, 0.0, 0.0],
        2.0,
        [1.0, 0.0, 0.0, 1.0],
        1.4,
        ParticleBlendMode::AlphaBlended,
        1.0,
    );
    rig.upload_emit_requests(&pool, &[near_wall_particle, far_from_wall_particle]);

    let params = ComputeVfxFrameParams {
        frame_index: 0,
        emit_count: 2,
        emit_requests_capacity: 2,
        dt: 0.01,
        gravity: [0.0, 0.0, 0.0],
        soft_particles_enabled: true,
        soft_fade_scale: 1.0,
        depth_snapshot_tex_handle: rig.depth_snapshot_tex_handle,
        linear_sampler_handle: rig.linear_sampler,
        ..ComputeVfxFrameParams::default()
    };
    let pixels = rig.execute_frame(
        &harness,
        &pool,
        &mut executor,
        [0.0, 0.0, 0.0, 1.0],
        &params,
    );

    let sample_at = |world_pos: Vec3| -> [f32; 4] {
        let (cam, _, _) = make_camera_uniform(width, height);
        let vp = Mat4::from_cols_array_2d(&cam.view_proj);
        let clip = vp * world_pos.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        let u = (ndc.x * 0.5 + 0.5).clamp(0.0, 0.999);
        let v = (ndc.y * 0.5 + 0.5).clamp(0.0, 0.999);
        let px = (u * width as f32) as usize;
        let py = (v * height as f32) as usize;
        pixels[py * width as usize + px]
    };

    let near_px = sample_at(Vec3::new(-1.2, 0.0, 0.1));
    let far_px = sample_at(Vec3::new(1.2, 0.0, 1.5));

    assert!(
        far_px[0] > 0.85,
        "expected unattenuated far particle red > 0.85, got {far_px:?}"
    );
    assert!(
        near_px[0] > 0.03 && near_px[0] < 0.30,
        "expected soft-faded near-wall particle red in (0.03, 0.30), got {near_px:?}"
    );
    assert!(near_px[0] < far_px[0] * 0.35);

    harness.assert_no_validation_errors("vfx_soft_particle_depth_fade");
    executor.destroy();
    rig.destroy(&harness);
    harness.destroy(pool);
}

#[test]
fn vfx_alpha_and_additive_buckets() {
    let Some((harness, mut pool)) = VfxVulkanHarness::try_new() else {
        return;
    };
    let width = 64_u32;
    let height = 64_u32;
    let rig = VfxRuntimeRig::new(&harness, &mut pool, 64, width, height, 0.0);
    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());

    let alpha_particle = GpuParticle::new(
        [-1.2, 0.0, 0.5],
        [0.0, 0.0, 0.0],
        2.0,
        [1.0, 0.0, 0.0, 0.5],
        1.4,
        ParticleBlendMode::AlphaBlended,
        1.0,
    );
    let additive_particle = GpuParticle::new(
        [1.2, 0.0, 0.5],
        [0.0, 0.0, 0.0],
        2.0,
        [0.4, 0.6, 0.0, 0.1],
        1.4,
        ParticleBlendMode::Additive,
        1.0,
    );
    rig.upload_emit_requests(&pool, &[alpha_particle, additive_particle]);

    let params = ComputeVfxFrameParams {
        frame_index: 0,
        emit_count: 2,
        emit_requests_capacity: 2,
        dt: 0.01,
        gravity: [0.0, 0.0, 0.0],
        soft_particles_enabled: false,
        depth_snapshot_tex_handle: INVALID_VFX_BINDLESS_HANDLE,
        linear_sampler_handle: rig.linear_sampler,
        froxel_tex3d_handle: INVALID_VFX_BINDLESS_HANDLE,
        froxel_sampler_handle: INVALID_VFX_BINDLESS_HANDLE,
        ..ComputeVfxFrameParams::default()
    };
    let pixels = rig.execute_frame(
        &harness,
        &pool,
        &mut executor,
        [0.2, 0.2, 0.2, 1.0],
        &params,
    );
    let b = rig.read_bucket_counters(&pool);
    assert_eq!(b.alpha_count, 1);
    assert_eq!(b.additive_count, 1);
    assert_eq!(b.alpha_draw_count, 1);
    assert_eq!(b.additive_draw_count, 1);

    let sample_at = |world_pos: Vec3| -> [f32; 4] {
        let (cam, _, _) = make_camera_uniform(width, height);
        let vp = Mat4::from_cols_array_2d(&cam.view_proj);
        let clip = vp * world_pos.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        let u = (ndc.x * 0.5 + 0.5).clamp(0.0, 0.999);
        let v = (ndc.y * 0.5 + 0.5).clamp(0.0, 0.999);
        let px = (u * width as f32) as usize;
        let py = (v * height as f32) as usize;
        pixels[py * width as usize + px]
    };

    let alpha_px = sample_at(Vec3::new(-1.2, 0.0, 0.5));
    let add_px = sample_at(Vec3::new(1.2, 0.0, 0.5));

    assert!(
        (alpha_px[0] - 0.6).abs() < 0.03
            && (alpha_px[1] - 0.1).abs() < 0.03
            && (alpha_px[2] - 0.1).abs() < 0.03,
        "unexpected AlphaBlended pixel: {alpha_px:?}"
    );
    assert!(
        (add_px[0] - 0.6).abs() < 0.03
            && (add_px[1] - 0.8).abs() < 0.03
            && (add_px[2] - 0.2).abs() < 0.03,
        "unexpected custom One/One Additive pixel (must not premultiply by alpha=0.1): {add_px:?}"
    );

    harness.assert_no_validation_errors("vfx_alpha_and_additive_buckets");
    executor.destroy();
    rig.destroy(&harness);
    harness.destroy(pool);
}
