use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_render::contract::pass_desc::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, LoadOp, PassDesc, PassKind, PassResourceAccess, PassResourceBinding,
    StoreOp,
};
use unbound_3d_render::contract::shader_pipeline::{
    ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PolygonMode, PrimitiveTopology,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderReflectionDesc, ShaderStage, StencilState,
    VertexInputLayout,
};
use unbound_3d_render::contract::strategy::StrategyFramePlan;
use unbound_3d_render::error::RenderError;
use unbound_3d_render::headless::HeadlessDevice;
use unbound_3d_render::render_graph::{
    PassChannelRemap, PassExecutionStats, PassInspectionTarget, RenderGraphExecutor, ResolvedCanvas,
};
use unbound_3d_render::shader_pipeline::{
    ShaderPipelineCache, build_pipeline_layout, default_push_constant_stages,
};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};
use unbound_3d_render::{required_bindless_vulkan12_features, validate_bindless_vulkan12_features};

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

fn gpu_test_is_explicitly_requested() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

#[track_caller]
fn try_headless_device() -> Option<HeadlessDevice> {
    match HeadlessDevice::new() {
        Ok(dev) => Some(dev),
        Err(
            err @ (RenderError::VulkanLoad(_)
            | RenderError::NoSuitableDevice(_)
            | RenderError::Vulkan(vk::Result::ERROR_INCOMPATIBLE_DRIVER)),
        ) if !gpu_test_is_explicitly_requested() => {
            eprintln!("skipping Lavapipe test without UNBOUND_TEST_GPU: {err}");
            None
        }
        Err(err) => panic!("HeadlessDevice::new failed: {err}"),
    }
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
            .application_name(c"unbound-3d-vvl-chassis")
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

fn make_shader_module(stage: ShaderStage, words: &[u32], label: &str) -> ShaderModuleDesc {
    ShaderModuleDesc {
        stage,
        entry_point: "main".to_owned(),
        spirv_words: words.to_vec(),
        source_label: label.to_owned(),
        reflection: ShaderReflectionDesc::default(),
    }
}

fn make_graphics_desc(
    vertex_shader: ShaderModuleDesc,
    fragment_shader: Option<ShaderModuleDesc>,
    depth_stencil_format: Option<CanvasFormat>,
    push_constant_size: u32,
) -> GraphicsPipelineDesc {
    GraphicsPipelineDesc {
        vertex_shader,
        fragment_shader,
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::default(),
        stencil_state: StencilState::default(),
        blend_states: Vec::new(),
        color_formats: Vec::new(),
        depth_stencil_format,
        msaa_samples: 1,
        push_constant_size,
    }
}

fn as_resolved_rgba8(img: &GpuImage) -> ResolvedCanvas {
    ResolvedCanvas {
        image: img.image,
        view: img.view,
        sampled_view: img.view,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: (img.width, img.height, 1),
        mip_levels: 1,
        array_layers: 1,
        aspect: vk::ImageAspectFlags::COLOR,
    }
}

fn readback_rgba8(ctx: &DeviceContext, pool: vk::CommandPool, img: &GpuImage) -> Vec<u8> {
    let w = img.width;
    let h = img.height;
    let size = u64::from(w * h * 4);
    let mut staging = GpuBuffer::new(
        ctx,
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback staging buffer");

    submit_one_time(ctx, pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                src_access: vk::AccessFlags2::MEMORY_WRITE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            },
        };
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging.buffer,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("readback submit");

    let out = staging
        .read_bytes(&ctx.device, size as usize)
        .expect("read bytes");
    staging.destroy(&ctx.device);
    out
}

fn linear_to_srgb_u8(linear: f32) -> u8 {
    let c = linear.clamp(0.0, 1.0);
    let srgb = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.040_45 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn encode_oct_normal(n: [f32; 3]) -> [f32; 2] {
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let nx = n[0] / len;
    let ny = n[1] / len;
    let nz = n[2] / len;
    let l1 = nx.abs() + ny.abs() + nz.abs();
    let mut ox = nx / l1;
    let mut oy = ny / l1;
    if nz < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let wrapped_x = (1.0 - oy.abs()) * sx;
        let wrapped_y = (1.0 - ox.abs()) * sy;
        ox = wrapped_x;
        oy = wrapped_y;
    }
    [ox * 0.5 + 0.5, oy * 0.5 + 0.5]
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | u16::from(mant != 0);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - new_exp);
        return sign | ((m + 0x0000_1000) >> 13) as u16;
    }
    sign | ((new_exp as u16) << 10) | ((mant + 0x0000_1000) >> 13) as u16
}

#[test]
fn default_push_constant_stages_and_inspection_contract() {
    let vs = make_shader_module(ShaderStage::Vertex, VERT_ONLY_BASE_INSTANCE_SPV, "vs");
    let fs = make_shader_module(ShaderStage::Fragment, VERT_ONLY_BASE_INSTANCE_SPV, "fs");
    let cs = make_shader_module(ShaderStage::Compute, VERT_ONLY_BASE_INSTANCE_SPV, "cs");

    let gfx_vs_fs =
        ShaderPipelineDesc::Graphics(Box::new(make_graphics_desc(vs.clone(), Some(fs), None, 16)));
    let gfx_vs_only =
        ShaderPipelineDesc::Graphics(Box::new(make_graphics_desc(vs, None, None, 16)));
    let compute = ShaderPipelineDesc::Compute(ComputePipelineDesc {
        compute_shader: cs,
        workgroup_size: [8, 8, 1],
        push_constant_size: 16,
    });

    assert_eq!(
        default_push_constant_stages(&gfx_vs_fs),
        vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT
    );
    assert_eq!(
        default_push_constant_stages(&gfx_vs_only),
        vk::ShaderStageFlags::VERTEX
    );
    assert_eq!(
        default_push_constant_stages(&compute),
        vk::ShaderStageFlags::COMPUTE
    );

    assert_eq!(PassChannelRemap::OctahedralNormal.as_shader_mode(), 7);
    let target =
        PassInspectionTarget::pass_canvas("hiz_pass", "hiz_depth", PassChannelRemap::AoGrayscale)
            .with_mip_level(2);
    assert_eq!(target.mip_level, 2);

    let json = r#"{
        "capture": {"pass_name": "p", "canvas_name": "c", "array_layer": 0},
        "remap": "OctahedralNormal",
        "depth_near": 0.1,
        "depth_far": 100.0,
        "reverse_z": true,
        "hdr_max_luminance": 4.0
    }"#;
    let decoded: PassInspectionTarget =
        serde_json::from_str(json).expect("deserialize default mip");
    assert_eq!(decoded.mip_level, 0);
    assert_eq!(decoded.remap, PassChannelRemap::OctahedralNormal);
}

#[test]
fn vertex_only_pipeline_push_constants_and_draw_parameters_zero_vvl() {
    let Some(dev) = ValidatedLavapipeDevice::try_new() else {
        return;
    };

    let vert_mod = make_shader_module(
        ShaderStage::Vertex,
        VERT_ONLY_BASE_INSTANCE_SPV,
        "vvl_vert_only",
    );
    let desc = ShaderPipelineDesc::Graphics(Box::new(make_graphics_desc(
        vert_mod,
        None,
        Some(CanvasFormat::D32Float),
        16,
    )));

    let stages = default_push_constant_stages(&desc);
    assert_eq!(stages, vk::ShaderStageFlags::VERTEX);

    let layout = build_pipeline_layout(&dev.ctx.device, &[], 16, stages)
        .expect("build vertex-only pipeline layout");
    let mut cache = ShaderPipelineCache::new(&dev.ctx.device).expect("create pipeline cache");
    let compiled = cache
        .get_or_create(&dev.ctx, &desc, layout)
        .expect("compile vertex-only pipeline");
    assert_eq!(compiled.push_constant_stages, vk::ShaderStageFlags::VERTEX);

    let mut depth_img = GpuImage::new(
        &dev.ctx,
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
    submit_one_time(&dev.ctx, dev.command_pool, |cmd| {
        cmd_transition_image(
            &dev.ctx.device,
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
        unsafe {
            dev.ctx.device.cmd_begin_rendering(cmd, &rendering_info);
            dev.ctx
                .device
                .cmd_set_viewport(cmd, 0, std::slice::from_ref(&viewport));
            dev.ctx
                .device
                .cmd_set_scissor(cmd, 0, std::slice::from_ref(&render_area));
            dev.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                compiled.pipeline,
            );
            dev.ctx.device.cmd_push_constants(
                cmd,
                layout,
                compiled.push_constant_stages,
                0,
                bytemuck::bytes_of(&pc_data),
            );
            dev.ctx.device.cmd_draw(cmd, 3, 1, 0, 2);
            dev.ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("execute vertex-only depth draw");

    depth_img.destroy(&dev.ctx.device);
    cache.destroy(&dev.ctx.device);
    unsafe { dev.ctx.device.destroy_pipeline_layout(layout, None) };

    dev.assert_zero_vvl_errors("vertex-only push constants + DrawParameters");
}

#[test]
fn headless_device_enables_shader_draw_parameters() {
    let Some(headless) = try_headless_device() else {
        return;
    };
    let ctx = headless.device_context();

    let vert_mod = make_shader_module(
        ShaderStage::Vertex,
        VERT_ONLY_BASE_INSTANCE_SPV,
        "headless_draw_params",
    );
    let desc = ShaderPipelineDesc::Graphics(Box::new(make_graphics_desc(
        vert_mod,
        None,
        Some(CanvasFormat::D32Float),
        16,
    )));
    let stages = default_push_constant_stages(&desc);

    let layout = build_pipeline_layout(&ctx.device, &[], 16, stages)
        .expect("build pipeline layout on HeadlessDevice");
    let mut cache = ShaderPipelineCache::new(&ctx.device).expect("create pipeline cache");
    let compiled = cache
        .get_or_create(ctx, &desc, layout)
        .expect("compile DrawParameters pipeline on HeadlessDevice");
    assert_eq!(compiled.push_constant_stages, vk::ShaderStageFlags::VERTEX);

    cache.destroy(&ctx.device);
    unsafe { ctx.device.destroy_pipeline_layout(layout, None) };
}

#[test]
fn multi_mip_r32float_inspection_mip0_and_mip2_zero_vvl() {
    let Some(dev) = ValidatedLavapipeDevice::try_new() else {
        return;
    };

    let mut ext_out = GpuImage::new(
        &dev.ctx,
        ImageDesc {
            width: 16,
            height: 16,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create external output image");

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output_color".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC | CanvasUsage::SAMPLED,
    });
    let out_id = plan.output_canvas;
    let hiz_id = plan.add_canvas(CanvasDesc {
        name: "hiz_depth".to_owned(),
        format: CanvasFormat::R32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        msaa_samples: 1,
        mip_levels: 4,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
    });

    plan.add_pass(PassDesc {
        name: "hiz_build_pass".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![PassResourceBinding {
            canvas: hiz_id,
            access: PassResourceAccess::TransferDst,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "present_pass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: hiz_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: out_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: out_id,
            load_op: LoadOp::Clear([0.1, 0.2, 0.3, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: true,
        commands: Vec::new(),
    });

    let mut executor = RenderGraphExecutor::new(dev.ctx.clone());
    let ext_binding = [(out_id, as_resolved_rgba8(&ext_out))];

    let mut run_inspect = |target: PassInspectionTarget| -> [u8; 4] {
        executor
            .set_active_inspection(Some(target))
            .expect("set inspection target");
        submit_one_time(&dev.ctx, dev.command_pool, |cmd| {
            let _ = executor.execute_plan(cmd, &plan, 16, 16, &ext_binding, |ctx| {
                if ctx.pass_name == "hiz_build_pass" {
                    let hiz = ctx.canvas(hiz_id).expect("hiz canvas");
                    for (mip, val) in [(0_u32, 0.2_f32), (1, 0.4), (2, 0.8), (3, 1.0)] {
                        let range = vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: mip,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        };
                        let clear = vk::ClearColorValue {
                            float32: [val, 0.0, 0.0, 1.0],
                        };
                        unsafe {
                            dev.ctx.device.cmd_clear_color_image(
                                ctx.cmd,
                                hiz.image,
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
        .expect("execute multi-mip inspection");

        let pixels = readback_rgba8(&dev.ctx, dev.command_pool, &ext_out);
        let idx = (8 * 16 + 8) * 4;
        [
            pixels[idx],
            pixels[idx + 1],
            pixels[idx + 2],
            pixels[idx + 3],
        ]
    };

    let mip0_px = run_inspect(
        PassInspectionTarget::pass_canvas(
            "hiz_build_pass",
            "hiz_depth",
            PassChannelRemap::AoGrayscale,
        )
        .with_mip_level(0),
    );
    let mip2_px = run_inspect(
        PassInspectionTarget::pass_canvas(
            "hiz_build_pass",
            "hiz_depth",
            PassChannelRemap::AoGrayscale,
        )
        .with_mip_level(2),
    );

    let expected_mip0 = linear_to_srgb_u8(0.2);
    let expected_mip2 = linear_to_srgb_u8(0.8);
    assert!(
        mip0_px[0].abs_diff(expected_mip0) <= 4,
        "mip 0 mismatch: got {mip0_px:?}, expected ~{expected_mip0}"
    );
    assert!(
        mip2_px[0].abs_diff(expected_mip2) <= 4,
        "mip 2 mismatch: got {mip2_px:?}, expected ~{expected_mip2}"
    );
    assert!(
        mip2_px[0] > mip0_px[0] + 80,
        "mip 2 ({mip2_px:?}) should be significantly brighter than mip 0 ({mip0_px:?})"
    );

    let _same_img_px = run_inspect(
        PassInspectionTarget::pass_canvas("present_pass", "output_color", PassChannelRemap::Rgb)
            .with_mip_level(0),
    );

    executor.destroy();
    ext_out.destroy(&dev.ctx.device);
    dev.assert_zero_vvl_errors("multi-mip R32Float inspection");
}

#[test]
fn octahedral_normal_mode7_decoding_accuracy_and_zero_vvl() {
    let Some(dev) = ValidatedLavapipeDevice::try_new() else {
        return;
    };

    let mut ext_out = GpuImage::new(
        &dev.ctx,
        ImageDesc {
            width: 16,
            height: 16,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::SAMPLED,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create external output image");

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output_color".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC | CanvasUsage::SAMPLED,
    });
    let out_id = plan.output_canvas;
    let normal_id = plan.add_canvas(CanvasDesc {
        name: "prepass_normal".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
    });

    plan.add_pass(PassDesc {
        name: "prepass_oct".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![PassResourceBinding {
            canvas: normal_id,
            access: PassResourceAccess::TransferDst,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    });
    plan.add_pass(PassDesc {
        name: "present_pass".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding {
                canvas: normal_id,
                access: PassResourceAccess::SampledRead,
            },
            PassResourceBinding {
                canvas: out_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            },
        ],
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

    let test_normals: [[f32; 3]; 3] = [[0.0, 1.0, 0.0], [0.6, 0.8, 0.0], [-0.4, 0.7, -0.591_608]];

    let mut executor = RenderGraphExecutor::new(dev.ctx.clone());
    let ext_binding = [(out_id, as_resolved_rgba8(&ext_out))];

    for &raw_n in &test_normals {
        let len = (raw_n[0] * raw_n[0] + raw_n[1] * raw_n[1] + raw_n[2] * raw_n[2]).sqrt();
        let unit_n = [raw_n[0] / len, raw_n[1] / len, raw_n[2] / len];
        let oct = encode_oct_normal(unit_n);

        let pixel_f16: [u16; 4] = [
            f32_to_f16_bits(oct[0]),
            f32_to_f16_bits(oct[1]),
            f32_to_f16_bits(0.5),
            f32_to_f16_bits(31.0),
        ];
        let mut upload_data = Vec::with_capacity(16 * 16 * 8);
        for _ in 0..(16 * 16) {
            upload_data.extend_from_slice(bytemuck::bytes_of(&pixel_f16));
        }
        let mut staging = GpuBuffer::new(
            &dev.ctx,
            upload_data.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create oct staging buffer");
        staging
            .write_bytes(&dev.ctx.device, &upload_data)
            .expect("upload oct normal data");

        executor
            .set_active_inspection(Some(PassInspectionTarget::pass_canvas(
                "prepass_oct",
                "prepass_normal",
                PassChannelRemap::OctahedralNormal,
            )))
            .expect("set octahedral inspection");

        submit_one_time(&dev.ctx, dev.command_pool, |cmd| {
            let _ = executor.execute_plan(cmd, &plan, 16, 16, &ext_binding, |ctx| {
                if ctx.pass_name == "prepass_oct" {
                    let nrm = ctx.canvas(normal_id).expect("normal canvas");
                    let region = vk::BufferImageCopy {
                        buffer_offset: 0,
                        buffer_row_length: 0,
                        buffer_image_height: 0,
                        image_subresource: vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        },
                        image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                        image_extent: vk::Extent3D {
                            width: 16,
                            height: 16,
                            depth: 1,
                        },
                    };
                    unsafe {
                        dev.ctx.device.cmd_copy_buffer_to_image(
                            ctx.cmd,
                            staging.buffer,
                            nrm.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            std::slice::from_ref(&region),
                        );
                    }
                }
                Ok(PassExecutionStats::default())
            })?;
            Ok(())
        })
        .expect("execute octahedral inspection");

        staging.destroy(&dev.ctx.device);

        let pixels = readback_rgba8(&dev.ctx, dev.command_pool, &ext_out);
        let center = (8 * 16 + 8) * 4;
        let actual_rgb = [
            srgb_u8_to_linear(pixels[center]),
            srgb_u8_to_linear(pixels[center + 1]),
            srgb_u8_to_linear(pixels[center + 2]),
        ];
        let expected_rgb = [
            unit_n[0] * 0.5 + 0.5,
            unit_n[1] * 0.5 + 0.5,
            unit_n[2] * 0.5 + 0.5,
        ];
        for c in 0..3 {
            let err = (actual_rgb[c] - expected_rgb[c]).abs();
            assert!(
                err < 1e-2,
                "octahedral normal {unit_n:?} channel {c} error {err} >= 1e-2 (actual={}, expected={})",
                actual_rgb[c],
                expected_rgb[c]
            );
        }
        assert_eq!(pixels[center + 3], 255);
    }

    executor.destroy();
    ext_out.destroy(&dev.ctx.device);
    dev.assert_zero_vvl_errors("OctahedralNormal mode 7 decoding");
}
