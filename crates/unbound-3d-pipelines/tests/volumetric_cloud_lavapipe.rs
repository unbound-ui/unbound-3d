use std::ffi::{CStr, c_void};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use ash::vk;
use bytemuck::Zeroable;
use unbound_3d_core::{CameraProjection, CameraState};
use unbound_3d_pipelines::passes::{
    CLOUD_DETAIL_NOISE_BYTES, CLOUD_DETAIL_NOISE_DIM, CLOUD_SHAPE_NOISE_BYTES,
    CLOUD_SHAPE_NOISE_DIM, CLOUD_TOTAL_NOISE_BYTES, CLOUD_WEATHER_MAP_BYTES, CLOUD_WEATHER_MAP_DIM,
    SkyAtmosphereConfig, VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE, VolumetricCloudAtmosphereInput,
    VolumetricCloudBindlessHandles, VolumetricCloudCompositePushConstants, VolumetricCloudConfig,
    VolumetricCloudFrameInput, VolumetricCloudInputs, VolumetricCloudNoiseResources,
    VolumetricCloudPart, VolumetricCloudQuality, VolumetricCloudTracePushConstants,
    VolumetricCloudUniform,
};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageDesc, cmd_transition_image, create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessTextureHandle, CanvasDesc, CanvasDimension, CanvasExtent,
    CanvasFormat, CanvasLifetime, CanvasUsage, DeviceContext, HistoryResetReason, ImageBarrierDesc,
    RenderError, StrategyFramePlan, VulkanBindlessPool, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};

#[derive(Default)]
struct VvlLog {
    errors: Vec<String>,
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
    // SAFETY: Vulkan loader guarantees callback_data and user_data match registered messenger.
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
    // SAFETY: user_data points to Arc-backed Mutex<VvlLog> alive for the lifetime of the messenger.
    let log = unsafe { &*(user_data as *const Mutex<VvlLog>) };
    if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        && let Ok(mut guard) = log.lock()
    {
        guard.errors.push(msg);
    }
    vk::FALSE
}

fn gpu_test_env_requested() -> Option<String> {
    std::env::var("UNBOUND_TEST_GPU")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14_i32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | ((frac != 0) as u16);
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7c00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (m as u16);
    }
    sign | ((new_exp as u16) << 10) | ((frac >> 13) as u16)
}

fn decode_rgba16f(raw: &[u8]) -> Vec<[f32; 4]> {
    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|c| {
            [
                f16_to_f32(u16::from_le_bytes([c[0], c[1]])),
                f16_to_f32(u16::from_le_bytes([c[2], c[3]])),
                f16_to_f32(u16::from_le_bytes([c[4], c[5]])),
                f16_to_f32(u16::from_le_bytes([c[6], c[7]])),
            ]
        })
        .collect()
}

struct CloudVulkanHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    trace_pipeline: vk::Pipeline,
    trace_layout: vk::PipelineLayout,
    trace_shader: vk::ShaderModule,
    destroyed: bool,
}

impl CloudVulkanHarness {
    fn try_new() -> Option<(Self, VulkanBindlessPool)> {
        let env_gpu = gpu_test_env_requested();
        let force_cpu = env_gpu
            .as_deref()
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);

        // SAFETY: Loading Vulkan loader shared library.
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
        let has_vvl = available_layers.iter().any(|l| {
            // SAFETY: Layer name is null-terminated C string.
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation_layer
        });
        // SAFETY: Entry is validly loaded.
        let available_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let vvl_exts = if has_vvl {
            // SAFETY: Enumerating layer-level instance extensions for VK_LAYER_KHRONOS_validation.
            unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                .expect("enumerate validation layer extensions")
        } else {
            Vec::new()
        };
        let has_debug_utils = available_exts.iter().chain(vvl_exts.iter()).any(|e| {
            // SAFETY: Extension name is null-terminated C string.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = available_exts.iter().chain(vvl_exts.iter()).any(|e| {
            // SAFETY: Extension name is null-terminated C string.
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
            .application_name(c"unbound-3d-volumetric-cloud-lavapipe")
            .api_version(vk::API_VERSION_1_3);

        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        if has_vvl {
            layers.push(validation_layer.as_ptr());
        }
        if has_debug_utils {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        if has_vvl && has_val_features {
            extensions.push(ash::ext::validation_features::NAME.as_ptr());
        }

        let enabled_val_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut val_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&enabled_val_features);

        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if has_vvl && has_val_features {
            create_info = create_info.push_next(&mut val_features);
        }

        // SAFETY: Instance create info and pointers are valid for the call.
        let instance = match unsafe { entry.create_instance(&create_info, None) } {
            Ok(inst) => inst,
            Err(err) => {
                if env_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set, failed to create Vulkan instance: {err}");
                }
                eprintln!("[skip] Vulkan instance creation failed without UNBOUND_TEST_GPU: {err}");
                return None;
            }
        };

        let vvl_log = Arc::new(Mutex::new(VvlLog::default()));
        let (debug_utils, debug_messenger) = if has_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let msg_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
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
            // SAFETY: Debug utils instance and callback user_data are valid.
            let messenger = unsafe { loader.create_debug_utils_messenger(&msg_info, None) }
                .expect("create debug utils messenger");
            (Some(loader), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        // SAFETY: Instance is valid.
        let physical_devices = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
        let selected = physical_devices
            .into_iter()
            .filter_map(|pd| {
                // SAFETY: Physical device handle is valid.
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if props.api_version < vk::API_VERSION_1_3 {
                    return None;
                }
                // SAFETY: Physical device handle is valid.
                let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
                let family = queues.iter().position(|q| {
                    q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })?;
                let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
                if force_cpu && !is_cpu {
                    return None;
                }
                let score = if is_cpu { 100 } else { 10 };
                Some((score, pd, family as u32))
            })
            .max_by_key(|(score, _, _)| *score);

        let Some((_, physical_device, queue_family)) = selected else {
            if env_gpu.is_some() {
                panic!("UNBOUND_TEST_GPU is set, no Vulkan 1.3 graphics+compute device found");
            }
            eprintln!("[skip] No Vulkan 1.3 device available without UNBOUND_TEST_GPU");
            if let Some(ref du) = debug_utils {
                // SAFETY: Destroying messenger before instance.
                unsafe { du.destroy_debug_utils_messenger(debug_messenger, None) };
            }
            // SAFETY: Destroying instance on early skip.
            unsafe { instance.destroy_instance(None) };
            return None;
        };

        let mut avail_v12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut avail_v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut avail_feats2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut avail_v12)
            .push_next(&mut avail_v13);
        // SAFETY: Physical device handle and feature chain are valid.
        unsafe { instance.get_physical_device_features2(physical_device, &mut avail_feats2) };
        validate_bindless_vulkan12_features(&avail_v12).expect("bindless Vulkan 1.2 support");
        assert_eq!(avail_v13.synchronization2, vk::TRUE);
        assert_eq!(avail_v13.dynamic_rendering, vk::TRUE);

        let mut req_v12 = required_bindless_vulkan12_features();
        let mut req_v13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true);
        let mut req_feats2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut req_v12)
            .push_next(&mut req_v13);

        let priority = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priority);
        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(core::slice::from_ref(&queue_info))
            .push_next(&mut req_feats2);

        // SAFETY: Physical device and create info are valid.
        let device = unsafe { instance.create_device(physical_device, &dev_info, None) }
            .expect("create Vulkan 1.3 device");
        // SAFETY: Queue family index 0 was requested.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        // SAFETY: instance, physical_device, device, and queue are valid and belong together.
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device.clone(),
                queue,
                queue_family,
            )
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: Device and queue family are valid.
        let command_pool =
            unsafe { device.create_command_pool(&pool_info, None) }.expect("create command pool");

        let bindless = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
            .expect("create VulkanBindlessPool");

        let trace_shader = create_shader_module(
            &ctx.device,
            bytemuck::cast_slice(VolumetricCloudPart::trace_shader_spirv()),
        )
        .expect("create trace shader module");
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<VolumetricCloudTracePushConstants>() as u32);
        let set_layout = bindless.descriptor_set_layout();
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(core::slice::from_ref(&set_layout))
            .push_constant_ranges(core::slice::from_ref(&push_range));
        // SAFETY: Device, descriptor set layout, and push constant range are valid.
        let trace_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
            .expect("create trace pipeline layout");
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(trace_shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(trace_layout);
        // SAFETY: Compute pipeline create info is valid.
        let trace_pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        }
        .expect("create trace compute pipeline")[0];

        Some((
            Self {
                _entry: entry,
                instance,
                debug_utils,
                debug_messenger,
                vvl_log,
                ctx,
                command_pool,
                trace_pipeline,
                trace_layout,
                trace_shader,
                destroyed: false,
            },
            bindless,
        ))
    }

    fn readback_image_bytes(
        &self,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        extent: vk::Extent3D,
        bytes_per_pixel: usize,
    ) -> Vec<u8> {
        let total_bytes = (extent.width as usize)
            * (extent.height as usize)
            * (extent.depth as usize)
            * bytes_per_pixel;
        let mut staging = GpuBuffer::new(
            &self.ctx,
            total_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create readback staging buffer");

        submit_one_time(&self.ctx, self.command_pool, |cmd| {
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    src_access: vk::AccessFlags2::MEMORY_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                },
            );
            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                .image_extent(extent);
            // SAFETY: Image is in TRANSFER_SRC_OPTIMAL and staging buffer is large enough.
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    core::slice::from_ref(&region),
                );
            }
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: old_layout,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access: vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
                },
            );
            Ok(())
        })
        .expect("submit image readback");

        let bytes = staging
            .read_bytes(&self.ctx.device, total_bytes)
            .expect("read staging bytes");
        staging.destroy(&self.ctx.device);
        bytes
    }

    fn upload_image_2d(
        &self,
        image: vk::Image,
        width: u32,
        height: u32,
        data: &[u8],
        final_layout: vk::ImageLayout,
    ) {
        let mut staging = GpuBuffer::new(
            &self.ctx,
            data.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create upload staging buffer");
        staging
            .write_bytes(&self.ctx.device, data)
            .expect("write staging bytes");

        submit_one_time(&self.ctx, self.command_pool, |cmd| {
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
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
            // SAFETY: Image is in TRANSFER_DST_OPTIMAL and staging buffer holds exact payload.
            unsafe {
                self.ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    core::slice::from_ref(&region),
                );
            }
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: final_layout,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access: vk::AccessFlags2::SHADER_READ
                        | vk::AccessFlags2::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                },
            );
            Ok(())
        })
        .expect("submit image upload");
        staging.destroy(&self.ctx.device);
    }

    fn dispatch_trace(
        &self,
        pool: &VulkanBindlessPool,
        out_image: vk::Image,
        out_old_layout: vk::ImageLayout,
        pc: &VolumetricCloudTracePushConstants,
    ) {
        let descriptor_set = pool.descriptor_set();
        submit_one_time(&self.ctx, self.command_pool, |cmd| {
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: out_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: out_old_layout,
                    new_layout: vk::ImageLayout::GENERAL,
                    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    src_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                },
            );
            // SAFETY: Command buffer is recording and pipeline/descriptor set/push constants are valid.
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.trace_pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.trace_layout,
                    0,
                    core::slice::from_ref(&descriptor_set),
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.trace_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(pc),
                );
                self.ctx.device.cmd_dispatch(
                    cmd,
                    pc.cloud_width
                        .div_ceil(VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE[0]),
                    pc.cloud_height
                        .div_ceil(VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE[1]),
                    1,
                );
            }
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: out_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                },
            );
            Ok(())
        })
        .expect("submit volumetric cloud trace");
    }

    fn assert_zero_vvl_errors(&self) {
        let errors = self.vvl_log.lock().expect("lock vvl log").errors.clone();
        assert!(
            errors.is_empty(),
            "expected 0 VVL errors, got {}:\n{}",
            errors.len(),
            errors.join("\n---\n")
        );
    }

    fn destroy(mut self, mut bindless: VulkanBindlessPool) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        // SAFETY: Waiting for GPU idle before destroying all Vulkan resources.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx.device.destroy_pipeline(self.trace_pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.trace_layout, None);
            self.ctx
                .device
                .destroy_shader_module(self.trace_shader, None);
        }
        bindless.destroy();
        // SAFETY: Destroying command pool, device, debug messenger, and instance in reverse creation order.
        unsafe {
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

fn byte_variance(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let n = bytes.len() as f64;
    let mean = bytes.iter().map(|&b| f64::from(b)).sum::<f64>() / n;
    bytes
        .iter()
        .map(|&b| {
            let d = f64::from(b) - mean;
            d * d
        })
        .sum::<f64>()
        / n
}

fn upward_camera(target: [f32; 3]) -> CameraState {
    CameraState {
        position: [0.0, 20.0, 0.0],
        target,
        up: [0.0, 1.0, 0.0],
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
        near: 0.1,
        far: 100_000.0,
    }
}

#[test]
fn atmosphere_adapter_preserves_all_8_fields() {
    let mut sky = SkyAtmosphereConfig::noon();
    sky.sun_direction = [0.25, 0.65, -0.717_635];
    sky.sun_intensity = 3.2;
    sky.rayleigh_strength = 1.25;
    sky.mie_strength = 0.48;
    sky.mie_anisotropy = 0.82;
    sky.zenith_tint = [0.8, 0.9, 1.1];
    sky.horizon_tint = [1.15, 0.95, 0.8];
    sky.sky_luminance_scale = 1.4;

    let adapted = VolumetricCloudAtmosphereInput::from_sky_config(&sky);
    assert_eq!(adapted.sun_direction, sky.normalized_sun_direction());
    assert_eq!(adapted.sun_intensity, sky.sun_intensity);
    assert_eq!(adapted.rayleigh_strength, sky.rayleigh_strength);
    assert_eq!(adapted.mie_strength, sky.mie_strength);
    assert_eq!(adapted.mie_anisotropy, sky.mie_anisotropy);
    assert_eq!(adapted.zenith_tint, sky.zenith_tint);
    assert_eq!(adapted.horizon_tint, sky.horizon_tint);
    assert_eq!(adapted.sky_luminance_scale, sky.sky_luminance_scale);
    assert!(adapted.validate().is_ok());

    let default_atmo = VolumetricCloudAtmosphereInput::default();
    assert!(default_atmo.validate().is_ok());
}

#[test]
fn config_validation_rejects_invalid_shell() {
    let mut cfg = VolumetricCloudConfig::lavapipe_ci();
    cfg.shell_min_altitude_m = 4_000.0;
    cfg.shell_max_altitude_m = 1_500.0;
    assert!(matches!(
        VolumetricCloudPart::new(cfg),
        Err(RenderError::InvalidInput(_))
    ));

    let mut bad_planet = VolumetricCloudConfig::studio();
    bad_planet.planet_radius_m = -10.0;
    assert!(matches!(
        VolumetricCloudPart::new(bad_planet),
        Err(RenderError::InvalidInput(_))
    ));
}

#[test]
fn procedural_noise_budget_and_variance() {
    let Some((harness, mut pool)) = CloudVulkanHarness::try_new() else {
        return;
    };

    assert_eq!(
        VolumetricCloudNoiseResources::total_byte_budget(),
        1_441_792
    );
    assert_eq!(CLOUD_TOTAL_NOISE_BYTES, 1_441_792);

    let mut noise = VolumetricCloudNoiseResources::generate_on_gpu(
        &harness.ctx,
        harness.command_pool,
        &mut pool,
        42,
    )
    .expect("generate procedural cloud noise on GPU");

    let shape_bytes = harness.readback_image_bytes(
        noise.shape_image.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::Extent3D {
            width: CLOUD_SHAPE_NOISE_DIM,
            height: CLOUD_SHAPE_NOISE_DIM,
            depth: CLOUD_SHAPE_NOISE_DIM,
        },
        4,
    );
    let detail_bytes = harness.readback_image_bytes(
        noise.detail_image.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::Extent3D {
            width: CLOUD_DETAIL_NOISE_DIM,
            height: CLOUD_DETAIL_NOISE_DIM,
            depth: CLOUD_DETAIL_NOISE_DIM,
        },
        4,
    );
    let weather_bytes = harness.readback_image_bytes(
        noise.weather_image.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::Extent3D {
            width: CLOUD_WEATHER_MAP_DIM,
            height: CLOUD_WEATHER_MAP_DIM,
            depth: 1,
        },
        4,
    );

    assert_eq!(shape_bytes.len(), CLOUD_SHAPE_NOISE_BYTES);
    assert_eq!(detail_bytes.len(), CLOUD_DETAIL_NOISE_BYTES);
    assert_eq!(weather_bytes.len(), CLOUD_WEATHER_MAP_BYTES);
    assert_eq!(
        shape_bytes.len() + detail_bytes.len() + weather_bytes.len(),
        CLOUD_TOTAL_NOISE_BYTES
    );

    assert!(shape_bytes.iter().any(|&b| b != 0));
    assert!(detail_bytes.iter().any(|&b| b != 0));
    assert!(weather_bytes.iter().any(|&b| b != 0));
    assert!(byte_variance(&shape_bytes) > 1.0);
    assert!(byte_variance(&detail_bytes) > 1.0);
    assert!(byte_variance(&weather_bytes) > 1.0);

    noise.destroy(&harness.ctx, &mut pool);
    harness.assert_zero_vvl_errors();
    harness.destroy(pool);
}

#[test]
fn history_reset_first_frame_full_write_and_scattering() {
    let Some((harness, mut pool)) = CloudVulkanHarness::try_new() else {
        return;
    };

    let mut noise = VolumetricCloudNoiseResources::generate_on_gpu(
        &harness.ctx,
        harness.command_pool,
        &mut pool,
        7,
    )
    .expect("generate noise");

    let mut cfg = VolumetricCloudConfig::lavapipe_ci();
    cfg.global_coverage = 0.85;
    cfg.global_density = 0.90;
    let part = VolumetricCloudPart::new(cfg).expect("valid lavapipe config");
    let (cloud_w, cloud_h) = VolumetricCloudQuality::LavapipeCi.resolve_extent(1920, 1080);
    assert_eq!((cloud_w, cloud_h), (480, 270));
    assert_eq!(cloud_h % 4, 2);

    let mut hist_a = GpuImage::new(
        &harness.ctx,
        ImageDesc {
            width: cloud_w,
            height: cloud_h,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create cloud history image");
    let out_rw = pool
        .register_external_storage_image_2d(hist_a.view)
        .expect("register history rw");

    let mut sky = SkyAtmosphereConfig::from_sun_direction([0.0, 0.45, -0.893]);
    sky.sun_intensity = 2.2;
    sky.mie_anisotropy = 0.80;
    let atmo = VolumetricCloudAtmosphereInput::from_sky_config(&sky);

    let cam_toward_sun = upward_camera([0.0, 20.0 + 0.45, -0.893]);
    let frame_sun = VolumetricCloudFrameInput::from_camera(
        &cam_toward_sun,
        None,
        1920,
        1080,
        0.0,
        0,
        HistoryResetReason::FIRST_FRAME,
        atmo,
    );
    assert!(frame_sun.should_force_full_frame());
    let uniform_sun = part.build_uniform(&frame_sun).expect("build sun uniform");
    let uniform_buf = pool
        .create_storage_buffer_from_slice(&[uniform_sun])
        .expect("create uniform buffer");

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "scene_hdr".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let depth_id = plan.add_canvas(CanvasDesc {
        name: "scene_depth".to_owned(),
        format: CanvasFormat::D32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let target_hdr = plan.output_canvas;
    let attached = part
        .attach(
            &mut plan,
            1920,
            1080,
            VolumetricCloudInputs {
                target_hdr,
                scene_depth: depth_id,
            },
            &frame_sun,
            VolumetricCloudBindlessHandles {
                uniform_buffer: uniform_buf,
                noise: noise.handles,
                prev_history_tex: BindlessTextureHandle::INVALID,
                out_history_rw: out_rw,
                depth_tex: BindlessTextureHandle::INVALID,
            },
        )
        .expect("attach cloud part")
        .expect("enabled cloud outputs");
    assert_eq!(attached.cloud_extent, [480, 270]);

    let pc_sun = VolumetricCloudTracePushConstants {
        uniform_buf_handle: uniform_buf.raw(),
        shape_noise_handle: noise.handles.shape_noise_3d.raw(),
        detail_noise_handle: noise.handles.detail_noise_3d.raw(),
        weather_map_handle: noise.handles.weather_map_2d.raw(),
        prev_history_handle: BindlessTextureHandle::INVALID.raw(),
        out_history_handle: out_rw.raw(),
        depth_tex_handle: BindlessTextureHandle::INVALID.raw(),
        repeat_sampler_handle: noise.handles.repeat_sampler.raw(),
        clamp_sampler_handle: noise.handles.clamp_sampler.raw(),
        cloud_width: cloud_w,
        cloud_height: cloud_h,
        frame_index: 0,
        near_plane: frame_sun.near_plane,
        far_plane: frame_sun.far_plane,
        history_blend_weight: part.config().history_blend_weight,
        reserved: 0,
    };
    harness.dispatch_trace(&pool, hist_a.image, vk::ImageLayout::UNDEFINED, &pc_sun);

    let sun_pixels = decode_rgba16f(&harness.readback_image_bytes(
        hist_a.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::Extent3D {
            width: cloud_w,
            height: cloud_h,
            depth: 1,
        },
        8,
    ));
    assert_eq!(sun_pixels.len(), (cloud_w * cloud_h) as usize);
    let mut covered_count = 0usize;
    let mut sun_rad_sum = 0.0_f64;
    for p in &sun_pixels {
        assert!(p.iter().all(|v| v.is_finite()), "non-finite pixel: {p:?}");
        assert!(
            p[3] >= 0.0 && p[3] <= 1.0,
            "transmittance out of range: {}",
            p[3]
        );
        if p[3] < 0.98 {
            covered_count += 1;
            sun_rad_sum += f64::from(p[0] + p[1] + p[2]);
        }
    }
    assert!(
        covered_count > 1000,
        "expected cloud coverage, got {covered_count}"
    );
    let sun_mean_rad = sun_rad_sum / (covered_count as f64);

    let cam_away_sun = upward_camera([0.0, 20.0 + 0.45, 0.893]);
    let frame_away = VolumetricCloudFrameInput::from_camera(
        &cam_away_sun,
        None,
        1920,
        1080,
        0.016,
        1,
        HistoryResetReason::CAMERA_CUT,
        atmo,
    );
    assert!(frame_away.should_force_full_frame());
    let uniform_away = part.build_uniform(&frame_away).expect("build away uniform");
    pool.update_storage_buffer(uniform_buf, bytemuck::bytes_of(&uniform_away))
        .expect("update uniform buffer");

    let mut pc_away = pc_sun;
    pc_away.frame_index = 1;
    harness.dispatch_trace(
        &pool,
        hist_a.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        &pc_away,
    );
    let away_pixels = decode_rgba16f(&harness.readback_image_bytes(
        hist_a.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::Extent3D {
            width: cloud_w,
            height: cloud_h,
            depth: 1,
        },
        8,
    ));
    let mut away_covered = 0usize;
    let mut away_rad_sum = 0.0_f64;
    for p in &away_pixels {
        assert!(
            p.iter().all(|v| v.is_finite()),
            "non-finite pixel after cut: {p:?}"
        );
        assert!(p[3] >= 0.0 && p[3] <= 1.0);
        if p[3] < 0.98 {
            away_covered += 1;
            away_rad_sum += f64::from(p[0] + p[1] + p[2]);
        }
    }
    assert!(away_covered > 1000, "expected cloud coverage looking away");
    let away_mean_rad = away_rad_sum / (away_covered as f64);
    assert!(
        sun_mean_rad > away_mean_rad * 1.15,
        "forward silver-lining ({sun_mean_rad:.4}) should exceed anti-solar side ({away_mean_rad:.4})"
    );

    let _ = pool.unregister_storage_image_2d(out_rw);
    let _ = pool.destroy_storage_buffer(uniform_buf);
    hist_a.destroy(&harness.ctx.device);
    noise.destroy(&harness.ctx, &mut pool);
    harness.assert_zero_vvl_errors();
    harness.destroy(pool);
}

#[test]
fn bayer_2x2_and_4x4_convergence() {
    let Some((harness, mut pool)) = CloudVulkanHarness::try_new() else {
        return;
    };

    let mut noise = VolumetricCloudNoiseResources::generate_on_gpu(
        &harness.ctx,
        harness.command_pool,
        &mut pool,
        19,
    )
    .expect("generate noise");

    for (quality, frames, vp_w, vp_h) in [
        (VolumetricCloudQuality::Studio, 4u32, 320u32, 180u32),
        (VolumetricCloudQuality::Preview, 16u32, 640u32, 360u32),
    ] {
        let mut cfg = VolumetricCloudConfig::with_quality(quality);
        cfg.global_coverage = 0.85;
        cfg.global_density = 0.85;
        let part = VolumetricCloudPart::new(cfg).expect("valid config");
        let (w, h) = quality.resolve_extent(vp_w, vp_h);

        let mut imgs = [
            GpuImage::new(
                &harness.ctx,
                ImageDesc {
                    width: w,
                    height: h,
                    format: vk::Format::R16G16B16A16_SFLOAT,
                    usage: vk::ImageUsageFlags::STORAGE
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    view_type: vk::ImageViewType::TYPE_2D,
                    flags: vk::ImageCreateFlags::empty(),
                },
            )
            .expect("history img 0"),
            GpuImage::new(
                &harness.ctx,
                ImageDesc {
                    width: w,
                    height: h,
                    format: vk::Format::R16G16B16A16_SFLOAT,
                    usage: vk::ImageUsageFlags::STORAGE
                        | vk::ImageUsageFlags::SAMPLED
                        | vk::ImageUsageFlags::TRANSFER_SRC,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    view_type: vk::ImageViewType::TYPE_2D,
                    flags: vk::ImageCreateFlags::empty(),
                },
            )
            .expect("history img 1"),
        ];
        let tex_handles = [
            pool.register_external_texture_2d(imgs[0].view)
                .expect("reg tex 0"),
            pool.register_external_texture_2d(imgs[1].view)
                .expect("reg tex 1"),
        ];
        let rw_handles = [
            pool.register_external_storage_image_2d(imgs[0].view)
                .expect("reg rw 0"),
            pool.register_external_storage_image_2d(imgs[1].view)
                .expect("reg rw 1"),
        ];

        let cam = upward_camera([0.0, 20.6, -0.8]);
        let atmo = VolumetricCloudAtmosphereInput::default();
        let initial_uniform = VolumetricCloudUniform::zeroed();
        let uniform_buf = pool
            .create_storage_buffer_from_slice(&[initial_uniform])
            .expect("uniform buf");

        let mut prev_vp: Option<[[f32; 4]; 4]> = None;
        let mut layouts = [vk::ImageLayout::UNDEFINED, vk::ImageLayout::UNDEFINED];

        for f in 0..frames {
            let cur_idx = (f % 2) as usize;
            let prev_idx = 1 - cur_idx;
            let reset = if f == 0 {
                HistoryResetReason::FIRST_FRAME
            } else {
                HistoryResetReason::NONE
            };
            let frame = VolumetricCloudFrameInput::from_camera(
                &cam,
                prev_vp,
                vp_w,
                vp_h,
                f as f32 * 0.016,
                f,
                reset,
                atmo,
            );
            prev_vp = Some(frame.prev_view_proj);
            let uniform = part.build_uniform(&frame).expect("build uniform");
            pool.update_storage_buffer(uniform_buf, bytemuck::bytes_of(&uniform))
                .expect("update uniform");

            let pc = VolumetricCloudTracePushConstants {
                uniform_buf_handle: uniform_buf.raw(),
                shape_noise_handle: noise.handles.shape_noise_3d.raw(),
                detail_noise_handle: noise.handles.detail_noise_3d.raw(),
                weather_map_handle: noise.handles.weather_map_2d.raw(),
                prev_history_handle: if f == 0 {
                    BindlessTextureHandle::INVALID.raw()
                } else {
                    tex_handles[prev_idx].raw()
                },
                out_history_handle: rw_handles[cur_idx].raw(),
                depth_tex_handle: BindlessTextureHandle::INVALID.raw(),
                repeat_sampler_handle: noise.handles.repeat_sampler.raw(),
                clamp_sampler_handle: noise.handles.clamp_sampler.raw(),
                cloud_width: w,
                cloud_height: h,
                frame_index: f,
                near_plane: frame.near_plane,
                far_plane: frame.far_plane,
                history_blend_weight: part.config().history_blend_weight,
                reserved: 0,
            };
            harness.dispatch_trace(&pool, imgs[cur_idx].image, layouts[cur_idx], &pc);
            layouts[cur_idx] = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        }

        let final_idx = ((frames - 1) % 2) as usize;
        let pixels = decode_rgba16f(&harness.readback_image_bytes(
            imgs[final_idx].image,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            },
            8,
        ));
        let mut lit_pixels = 0usize;
        for p in &pixels {
            assert!(p.iter().all(|v| v.is_finite()), "non-finite pixel: {p:?}");
            assert!(p[3] >= 0.0 && p[3] <= 1.0);
            if p[0] > 1e-4 || p[1] > 1e-4 || p[2] > 1e-4 {
                lit_pixels += 1;
            }
        }
        assert!(
            lit_pixels > pixels.len() / 4,
            "quality {quality:?} should converge with clouds visible, lit={lit_pixels}/{}",
            pixels.len()
        );

        let _ = pool.destroy_storage_buffer(uniform_buf);
        for i in 0..2 {
            let _ = pool.unregister_texture_2d(tex_handles[i]);
            let _ = pool.unregister_storage_image_2d(rw_handles[i]);
            imgs[i].destroy(&harness.ctx.device);
        }
    }

    noise.destroy(&harness.ctx, &mut pool);
    harness.assert_zero_vvl_errors();
    harness.destroy(pool);
}

#[test]
fn reverse_z_foreground_occlusion() {
    let Some((harness, mut pool)) = CloudVulkanHarness::try_new() else {
        return;
    };

    let mut noise = VolumetricCloudNoiseResources::generate_on_gpu(
        &harness.ctx,
        harness.command_pool,
        &mut pool,
        31,
    )
    .expect("generate noise");

    let full_w = 160u32;
    let full_h = 96u32;
    let mut cfg = VolumetricCloudConfig::lavapipe_ci();
    cfg.global_coverage = 0.92;
    cfg.global_density = 1.0;
    let part = VolumetricCloudPart::new(cfg).expect("valid config");
    let (cloud_w, cloud_h) = VolumetricCloudQuality::LavapipeCi.resolve_extent(full_w, full_h);

    let mut depth_img = GpuImage::new(
        &harness.ctx,
        ImageDesc {
            width: full_w,
            height: full_h,
            format: vk::Format::R32_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create depth image");
    let mut depth_data = vec![0.0_f32; (full_w * full_h) as usize];
    for y in 24..72 {
        for x in 40..120 {
            depth_data[(y * full_w + x) as usize] = 0.5_f32;
        }
    }
    harness.upload_image_2d(
        depth_img.image,
        full_w,
        full_h,
        bytemuck::cast_slice(&depth_data),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let depth_tex = pool
        .register_external_texture_2d(depth_img.view)
        .expect("reg depth tex");

    let mut cloud_img = GpuImage::new(
        &harness.ctx,
        ImageDesc {
            width: cloud_w,
            height: cloud_h,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create cloud image");
    let cloud_rw = pool
        .register_external_storage_image_2d(cloud_img.view)
        .expect("reg cloud rw");

    let cam = upward_camera([0.0, 20.6, -0.8]);
    let atmo = VolumetricCloudAtmosphereInput::default();
    let frame = VolumetricCloudFrameInput::from_camera(
        &cam,
        None,
        full_w,
        full_h,
        0.0,
        0,
        HistoryResetReason::FIRST_FRAME,
        atmo,
    );
    let uniform = part.build_uniform(&frame).expect("build uniform");
    let uniform_buf = pool
        .create_storage_buffer_from_slice(&[uniform])
        .expect("uniform buf");

    let pc = VolumetricCloudTracePushConstants {
        uniform_buf_handle: uniform_buf.raw(),
        shape_noise_handle: noise.handles.shape_noise_3d.raw(),
        detail_noise_handle: noise.handles.detail_noise_3d.raw(),
        weather_map_handle: noise.handles.weather_map_2d.raw(),
        prev_history_handle: BindlessTextureHandle::INVALID.raw(),
        out_history_handle: cloud_rw.raw(),
        depth_tex_handle: depth_tex.raw(),
        repeat_sampler_handle: noise.handles.repeat_sampler.raw(),
        clamp_sampler_handle: noise.handles.clamp_sampler.raw(),
        cloud_width: cloud_w,
        cloud_height: cloud_h,
        frame_index: 0,
        near_plane: frame.near_plane,
        far_plane: frame.far_plane,
        history_blend_weight: part.config().history_blend_weight,
        reserved: 0,
    };
    harness.dispatch_trace(&pool, cloud_img.image, vk::ImageLayout::UNDEFINED, &pc);

    let mut hdr_img = GpuImage::new(
        &harness.ctx,
        ImageDesc {
            width: full_w,
            height: full_h,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            aspect: vk::ImageAspectFlags::COLOR,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("create hdr target");
    let fg_color = [0.2_f32, 0.4_f32, 0.8_f32, 1.0_f32];
    let sky_color = [0.1_f32, 0.2_f32, 0.5_f32, 1.0_f32];
    let mut hdr_init = Vec::with_capacity((full_w * full_h * 8) as usize);
    for y in 0..full_h {
        for x in 0..full_w {
            let c = if (40..120).contains(&x) && (24..72).contains(&y) {
                fg_color
            } else {
                sky_color
            };
            for ch in c {
                hdr_init.extend_from_slice(&f32_to_f16(ch).to_le_bytes());
            }
        }
    }
    harness.upload_image_2d(
        hdr_img.image,
        full_w,
        full_h,
        &hdr_init,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
    );

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "scene_hdr".to_owned(),
        format: CanvasFormat::Rgba16Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let depth_canvas = plan.add_canvas(CanvasDesc {
        name: "scene_depth".to_owned(),
        format: CanvasFormat::D32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
    });
    let target_hdr = plan.output_canvas;
    let outputs = part
        .attach(
            &mut plan,
            full_w,
            full_h,
            VolumetricCloudInputs {
                target_hdr,
                scene_depth: depth_canvas,
            },
            &frame,
            VolumetricCloudBindlessHandles {
                uniform_buffer: uniform_buf,
                noise: noise.handles,
                prev_history_tex: BindlessTextureHandle::INVALID,
                out_history_rw: cloud_rw,
                depth_tex,
            },
        )
        .expect("attach")
        .expect("outputs");

    let comp_desc = match &plan.pipelines[outputs.composite_pipeline.0 as usize] {
        unbound_3d_render::ShaderPipelineDesc::Graphics(g) => g,
        unbound_3d_render::ShaderPipelineDesc::Compute(_) => panic!("expected graphics pipeline"),
    };
    let vs_mod = create_shader_module(
        &harness.ctx.device,
        bytemuck::cast_slice(&comp_desc.vertex_shader.spirv_words),
    )
    .expect("vs mod");
    let fs_mod = create_shader_module(
        &harness.ctx.device,
        bytemuck::cast_slice(&comp_desc.fragment_shader.as_ref().expect("fs").spirv_words),
    )
    .expect("fs mod");

    let ds_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let ds_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&ds_bindings);
    // SAFETY: Device and bindings are valid.
    let ds_layout = unsafe {
        harness
            .ctx
            .device
            .create_descriptor_set_layout(&ds_layout_info, None)
    }
    .expect("ds layout");
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    // SAFETY: Device and sampler create info are valid.
    let linear_sampler =
        unsafe { harness.ctx.device.create_sampler(&sampler_info, None) }.expect("linear sampler");

    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count: 2,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLER,
            descriptor_count: 1,
        },
    ];
    let dp_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    // SAFETY: Device and descriptor pool create info are valid.
    let desc_pool =
        unsafe { harness.ctx.device.create_descriptor_pool(&dp_info, None) }.expect("desc pool");
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(desc_pool)
        .set_layouts(core::slice::from_ref(&ds_layout));
    // SAFETY: Descriptor pool and layout are valid.
    let desc_set = unsafe { harness.ctx.device.allocate_descriptor_sets(&alloc_info) }
        .expect("alloc desc set")[0];

    let cloud_info = vk::DescriptorImageInfo::default()
        .image_view(cloud_img.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let depth_info = vk::DescriptorImageInfo::default()
        .image_view(depth_img.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let samp_info = vk::DescriptorImageInfo::default().sampler(linear_sampler);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(core::slice::from_ref(&cloud_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(core::slice::from_ref(&depth_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(core::slice::from_ref(&samp_info)),
    ];
    // SAFETY: Descriptor set and image/sampler handles are valid.
    unsafe { harness.ctx.device.update_descriptor_sets(&writes, &[]) };

    let comp_push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(size_of::<VolumetricCloudCompositePushConstants>() as u32);
    let comp_pl_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(core::slice::from_ref(&ds_layout))
        .push_constant_ranges(core::slice::from_ref(&comp_push_range));
    // SAFETY: Device, descriptor set layout, and push constant range are valid.
    let comp_layout = unsafe {
        harness
            .ctx
            .device
            .create_pipeline_layout(&comp_pl_info, None)
    }
    .expect("comp layout");

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs_mod)
            .name(c"main"),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: full_w as f32,
        height: full_h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: full_w,
            height: full_h,
        },
    };
    let vp_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(core::slice::from_ref(&viewport))
        .scissors(core::slice::from_ref(&scissor));
    let rast = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ZERO)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE)
        .alpha_blend_op(vk::BlendOp::ADD)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let cb = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(core::slice::from_ref(&blend_att));
    let color_fmt = [vk::Format::R16G16B16A16_SFLOAT];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmt);
    let gp_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp_state)
        .rasterization_state(&rast)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .layout(comp_layout)
        .push_next(&mut rendering_info);
    // SAFETY: Graphics pipeline create info is valid for dynamic rendering.
    let comp_pipeline = unsafe {
        harness
            .ctx
            .device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
    }
    .expect("create composite pipeline")[0];

    let comp_pc = VolumetricCloudCompositePushConstants {
        cloud_inv_size: [1.0 / (cloud_w as f32), 1.0 / (cloud_h as f32)],
        sky_depth_threshold: part.config().sky_depth_threshold,
        bilateral_depth_sigma: part.config().bilateral_depth_sigma,
    };

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(hdr_img.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let begin = vk::RenderingInfo::default()
            .render_area(scissor)
            .layer_count(1)
            .color_attachments(core::slice::from_ref(&color_att));
        // SAFETY: Dynamic rendering begin/draw/end with valid bound pipeline and descriptors.
        unsafe {
            harness.ctx.device.cmd_begin_rendering(cmd, &begin);
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                comp_pipeline,
            );
            harness.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                comp_layout,
                0,
                core::slice::from_ref(&desc_set),
                &[],
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                comp_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&comp_pc),
            );
            harness.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
            harness.ctx.device.cmd_end_rendering(cmd);
        }
        Ok(())
    })
    .expect("submit composite pass");

    let composited = decode_rgba16f(&harness.readback_image_bytes(
        hdr_img.image,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::Extent3D {
            width: full_w,
            height: full_h,
            depth: 1,
        },
        8,
    ));

    for y in 26..70 {
        for x in 42..118 {
            let p = composited[(y * full_w + x) as usize];
            assert!(p.iter().all(|v| v.is_finite()));
            assert!(
                (p[0] - fg_color[0]).abs() < 2e-3
                    && (p[1] - fg_color[1]).abs() < 2e-3
                    && (p[2] - fg_color[2]).abs() < 2e-3,
                "foreground pixel ({x},{y}) was penetrated by clouds: {p:?} vs {fg_color:?}"
            );
        }
    }

    let mut sky_changed = 0usize;
    for y in 0..20 {
        for x in 0..full_w {
            let p = composited[(y * full_w + x) as usize];
            assert!(p.iter().all(|v| v.is_finite()));
            let diff = (p[0] - sky_color[0]).abs()
                + (p[1] - sky_color[1]).abs()
                + (p[2] - sky_color[2]).abs();
            if diff > 1e-2 {
                sky_changed += 1;
            }
        }
    }
    assert!(
        sky_changed > 200,
        "expected visible clouds in unoccluded sky, changed={sky_changed}"
    );

    // SAFETY: Waiting idle before cleaning up composite Vulkan objects.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
        harness.ctx.device.destroy_pipeline(comp_pipeline, None);
        harness
            .ctx
            .device
            .destroy_pipeline_layout(comp_layout, None);
        harness.ctx.device.destroy_descriptor_pool(desc_pool, None);
        harness
            .ctx
            .device
            .destroy_descriptor_set_layout(ds_layout, None);
        harness.ctx.device.destroy_sampler(linear_sampler, None);
        harness.ctx.device.destroy_shader_module(vs_mod, None);
        harness.ctx.device.destroy_shader_module(fs_mod, None);
    }
    let _ = pool.destroy_storage_buffer(uniform_buf);
    let _ = pool.unregister_texture_2d(depth_tex);
    let _ = pool.unregister_storage_image_2d(cloud_rw);
    hdr_img.destroy(&harness.ctx.device);
    cloud_img.destroy(&harness.ctx.device);
    depth_img.destroy(&harness.ctx.device);
    noise.destroy(&harness.ctx, &mut pool);
    harness.assert_zero_vvl_errors();
    harness.destroy(pool);
}
