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
            .dynamic_rendering(true)
            .shader_demote_to_helper_invocation(
                avail_v13.shader_demote_to_helper_invocation == vk::TRUE,
            );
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

fn build_nonuniform_cloud_shadow_rgba16f_bytes(
    width: u32,
    height: u32,
    left_t: f32,
    right_t: f32,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity((width * height * 8) as usize);
    let half = width / 2;
    for _y in 0..height {
        for x in 0..width {
            let t = if x < half { left_t } else { right_t };
            let px = [t, if x < half { 1.6 } else { 0.0 }, 1.0, 1.0];
            for v in px {
                bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
    }
    bytes
}

fn make_2d_image_desc(
    width: u32,
    height: u32,
    format: vk::Format,
    usage: vk::ImageUsageFlags,
) -> ImageDesc {
    ImageDesc {
        width,
        height,
        format,
        usage,
        aspect: vk::ImageAspectFlags::COLOR,
        mip_levels: 1,
        array_layers: 1,
        samples: vk::SampleCountFlags::TYPE_1,
        view_type: vk::ImageViewType::TYPE_2D,
        flags: vk::ImageCreateFlags::empty(),
    }
}

fn build_fog_camera_uniform(
    camera: &CameraState,
    width: u32,
    height: u32,
) -> unbound_3d_render::CameraUniform {
    use glam::Mat4;
    use unbound_3d_render::math::{camera_view_and_proj, viewport_aspect};

    let aspect = viewport_aspect(width as f32, height as f32);
    let (view_arr, view_proj_arr) = camera_view_and_proj(camera, aspect);
    let view_proj = Mat4::from_cols_array_2d(&view_proj_arr);
    let inv_view_proj = view_proj.inverse();
    unbound_3d_render::CameraUniform {
        view_proj: view_proj_arr,
        view: view_arr,
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        camera_pos_exposure: [
            camera.position[0],
            camera.position[1],
            camera.position[2],
            1.0,
        ],
        clip_and_viewport: [
            camera.near.max(1e-4),
            camera.far.max(camera.near + 1e-3),
            width as f32,
            height as f32,
        ],
        unjittered_view_proj: view_proj_arr,
        prev_view_proj: view_proj_arr,
        jitter_offset: [0.0, 0.0],
        prev_jitter_offset: [0.0, 0.0],
        frame_index: 0,
        history_flags: 0,
        _pad_history: [0, 0],
    }
}

#[test]
fn volumetric_fog_inject_cloud_shadow_consumption_modulates_direct_sun_and_zero_vvl() {
    use unbound_3d_core::HeightFogConfig;
    use unbound_3d_pipelines::passes::HeightFogUniform;
    use unbound_3d_pipelines::passes::volumetric_cloud::{
        VolumetricCloudShadowConfig, VolumetricCloudShadowConsumerUniform,
        VolumetricCloudShadowProjection,
    };
    use unbound_3d_pipelines::passes::volumetric_fog::{
        FogMode, VOLUMETRIC_FOG_INVALID_HANDLE, VolumetricFogConfig, VolumetricFogDispatchPC,
        VolumetricFogInjectPushConstants, VolumetricFogPart, VolumetricFogTier,
    };
    use unbound_3d_pipelines::{GpuDirectionalLight, GpuLightBuffer};
    use unbound_3d_render::BindlessSamplerDesc;

    let Some((harness, mut pool)) = CloudVulkanHarness::try_new() else {
        return;
    };

    let shadow_w = 32u32;
    let shadow_h = 32u32;
    let mut shadow_img = GpuImage::new(
        &harness.ctx,
        make_2d_image_desc(
            shadow_w,
            shadow_h,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        ),
    )
    .expect("create cloud shadow 2D image");
    let shadow_bytes = build_nonuniform_cloud_shadow_rgba16f_bytes(shadow_w, shadow_h, 0.2, 1.0);
    harness.upload_image_2d(
        shadow_img.image,
        shadow_w,
        shadow_h,
        &shadow_bytes,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let shadow_tex = pool
        .register_external_texture_2d(shadow_img.view)
        .expect("register cloud shadow texture");
    let linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("create linear clamp sampler");

    let mut shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
    shadow_cfg.coverage_extent_m = 40.0;
    shadow_cfg.edge_fade_fraction = 0.05;
    shadow_cfg.min_transmittance = 0.05;
    let projection = VolumetricCloudShadowProjection::from_anchor_and_sun(
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        &shadow_cfg,
    )
    .expect("build cloud shadow projection");
    let consumer_ubo = VolumetricCloudShadowConsumerUniform::new(
        projection,
        shadow_tex.raw(),
        linear_sampler.raw(),
        1.0,
    )
    .expect("build cloud shadow consumer uniform");
    let cloud_shadow_buf = pool
        .create_storage_buffer_from_slice(&[consumer_ubo])
        .expect("create cloud shadow consumer buffer");

    let tier = VolumetricFogTier::LavapipeCi;
    let dims = tier.grid_dims();
    let mut froxel_img = GpuImage::new_3d(
        &harness.ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
    )
    .expect("create froxel 3D image");
    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: froxel_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: 1,
                array_layers: 1,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::GENERAL,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
            },
        );
        Ok(())
    })
    .expect("transition froxel 3D image");
    let froxel_rw = pool
        .register_external_storage_image_3d(froxel_img.view)
        .expect("register froxel 3D storage image");

    let camera = CameraState {
        position: [0.0, 2.0, 12.0],
        target: [0.0, 2.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 64.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };
    let cam_ubo = build_fog_camera_uniform(&camera, 320, 180);
    let cam_buf = pool
        .create_storage_buffer_from_slice(&[cam_ubo])
        .expect("create camera uniform buffer");

    let hf_cfg = HeightFogConfig {
        enabled: true,
        fog_color: [1.0, 1.0, 1.0],
        density: 0.08,
        height_falloff: 0.0,
        base_height: 0.0,
        start_distance: 0.0,
        max_opacity: 1.0,
        inscattering_color: [1.0, 1.0, 1.0],
        inscattering_exponent: 4.0,
        sky_horizon_blend: 0.0,
        ..HeightFogConfig::default()
    };
    let hf_ubo = HeightFogUniform::from_config(&hf_cfg, [0.0, 1.0, 0.0]);
    let hf_buf = pool
        .create_storage_buffer_from_slice(&[hf_ubo])
        .expect("create height fog buffer");

    let mut lights = GpuLightBuffer::empty();
    lights.header.directional_count = 1;
    lights.directional_lights[0] = GpuDirectionalLight {
        dir_intensity: [0.0, 1.0, 0.0, 6.0],
        color_ambient: [1.0, 1.0, 1.0, 0.0],
    };
    let light_buf = pool
        .create_storage_buffer_from_slice(&[lights])
        .expect("create light buffer");

    let mut fog_cfg = VolumetricFogConfig::for_tier(tier);
    fog_cfg.use_csm = false;
    fog_cfg.use_noise = false;
    fog_cfg.fog_far = 24.0;
    fog_cfg.fog_mode = FogMode::VolumetricOnly;
    fog_cfg.history_weight = 0.0;

    let fog_ubo_disabled = fog_cfg.build_uniform(
        camera.near,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
    );
    let fog_ubo_enabled = fog_cfg.build_uniform_with_cloud_shadow(
        camera.near,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
        cloud_shadow_buf.raw(),
    );
    let fog_buf_disabled = pool
        .create_storage_buffer_from_slice(&[fog_ubo_disabled])
        .expect("create disabled fog ubo");
    let fog_buf_enabled = pool
        .create_storage_buffer_from_slice(&[fog_ubo_enabled])
        .expect("create enabled fog ubo");

    let inject_spv = VolumetricFogPart::inject_shader_spirv();
    let inject_mod = create_shader_module(&harness.ctx.device, bytemuck::cast_slice(inject_spv))
        .expect("create fog inject shader module");
    let pc_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::COMPUTE,
        offset: 0,
        size: size_of::<VolumetricFogInjectPushConstants>() as u32,
    };
    let set_layout = pool.descriptor_set_layout();
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(core::slice::from_ref(&set_layout))
        .push_constant_ranges(core::slice::from_ref(&pc_range));
    // SAFETY: Pipeline layout create info references valid descriptor set layout and push range.
    let inject_layout = unsafe {
        harness
            .ctx
            .device
            .create_pipeline_layout(&layout_info, None)
    }
    .expect("create fog inject pipeline layout");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(inject_mod)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(inject_layout);
    // SAFETY: Compute pipeline create info is valid.
    let inject_pipeline = unsafe {
        harness
            .ctx
            .device
            .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
    }
    .expect("create fog inject pipeline")[0];

    let dispatch_inject = |fog_buf_handle: u32| -> Vec<[f32; 4]> {
        let inject_pc = VolumetricFogInjectPushConstants {
            dispatch: VolumetricFogDispatchPC::build(
                tier,
                0,
                HistoryResetReason::FIRST_FRAME,
                1.0 / 60.0,
            ),
            buf_handles: [cam_buf.raw(), fog_buf_handle, hf_buf.raw(), light_buf.raw()],
            aux_handles: [
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                linear_sampler.raw(),
                froxel_rw.raw(),
            ],
            extra_handles: [
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
            ],
        };
        let groups = tier.inject_dispatch_groups();
        let set0 = pool.descriptor_set();
        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            // SAFETY: Valid compute pipeline, bindless descriptor set, and push constants.
            unsafe {
                harness.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    inject_pipeline,
                );
                harness.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    inject_layout,
                    0,
                    core::slice::from_ref(&set0),
                    &[],
                );
                harness.ctx.device.cmd_push_constants(
                    cmd,
                    inject_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&inject_pc),
                );
                harness
                    .ctx
                    .device
                    .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
            }
            Ok(())
        })
        .expect("submit fog inject");

        decode_rgba16f(&harness.readback_image_bytes(
            froxel_img.image,
            vk::ImageLayout::GENERAL,
            vk::Extent3D {
                width: dims[0],
                height: dims[1],
                depth: dims[2],
            },
            8,
        ))
    };

    let base_voxels = dispatch_inject(fog_buf_disabled.raw());
    let shadowed_voxels = dispatch_inject(fog_buf_enabled.raw());

    let sample_avg_luma = |voxels: &[[f32; 4]], x_range: std::ops::Range<u32>| -> f32 {
        let z_slice = dims[2] / 2;
        let y_mid = dims[1] / 2;
        let mut sum = 0.0_f32;
        let mut count = 0u32;
        for x in x_range {
            let idx = ((z_slice * dims[1] + y_mid) * dims[0] + x) as usize;
            let v = voxels[idx];
            assert!(
                v.iter().all(|c| c.is_finite()),
                "non-finite fog voxel {v:?}"
            );
            sum += (v[0] + v[1] + v[2]) / 3.0;
            count += 1;
        }
        sum / (count as f32)
    };

    let left_range = (dims[0] / 8)..(dims[0] * 3 / 8);
    let right_range = (dims[0] * 5 / 8)..(dims[0] * 7 / 8);

    let base_left = sample_avg_luma(&base_voxels, left_range.clone());
    let base_right = sample_avg_luma(&base_voxels, right_range.clone());
    assert!(
        base_left > 0.01 && base_right > 0.01,
        "baseline fog inscatter must be positive: left={base_left}, right={base_right}"
    );
    assert!(
        (base_left - base_right).abs() < 1e-3,
        "disabled cloud shadow must preserve symmetric fog baseline: left={base_left}, right={base_right}"
    );

    let cs_left = sample_avg_luma(&shadowed_voxels, left_range);
    let cs_right = sample_avg_luma(&shadowed_voxels, right_range);
    assert!(
        (cs_right - base_right).abs() < 2e-3,
        "clear-sky fog region should match baseline: cs_right={cs_right}, base_right={base_right}"
    );
    assert!(
        cs_left < cs_right * 0.35,
        "cloud-shadowed fog region must be strictly darker than clear-sky region: cs_left={cs_left}, cs_right={cs_right}"
    );

    // SAFETY: Waiting idle before destroying fog inject Vulkan resources.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
        harness.ctx.device.destroy_pipeline(inject_pipeline, None);
        harness
            .ctx
            .device
            .destroy_pipeline_layout(inject_layout, None);
        harness.ctx.device.destroy_shader_module(inject_mod, None);
    }
    let _ = pool.destroy_storage_buffer(fog_buf_enabled);
    let _ = pool.destroy_storage_buffer(fog_buf_disabled);
    let _ = pool.destroy_storage_buffer(light_buf);
    let _ = pool.destroy_storage_buffer(hf_buf);
    let _ = pool.destroy_storage_buffer(cam_buf);
    let _ = pool.destroy_storage_buffer(cloud_shadow_buf);
    let _ = pool.unregister_storage_image_3d(froxel_rw);
    let _ = pool.unregister_texture_2d(shadow_tex);
    froxel_img.destroy(&harness.ctx.device);
    shadow_img.destroy(&harness.ctx.device);
    harness.assert_zero_vvl_errors();
    harness.destroy(pool);
}

#[test]
fn pbr_fragment_cloud_shadow_consumption_modulates_direct_sun_and_zero_vvl() {
    use bytemuck::{Pod, Zeroable};
    use glam::Mat4;
    use unbound_3d_pipelines::passes::volumetric_cloud::{
        VolumetricCloudShadowConfig, VolumetricCloudShadowConsumerUniform,
        VolumetricCloudShadowProjection,
    };
    use unbound_3d_pipelines::{
        CsmShadowUniform, EnvironmentConstants, FrameUniform, GpuLightBuffer, MaterialUniform,
        PbrPushConstants,
    };
    use unbound_3d_render::BindlessSamplerDesc;
    use unbound_3d_render::math::camera_view_and_proj;

    const PBR_VERT_SPV: &[u8] = include_bytes!("../shaders/spv/pbr.vert.spv");
    const PBR_FRAG_SPV: &[u8] = include_bytes!("../shaders/spv/pbr.frag.spv");

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct TestVertex {
        pos: [f32; 3],
        normal: [f32; 3],
        tangent: [f32; 4],
        uv0: [f32; 2],
        color: [f32; 3],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct TestInstance {
        model: [[f32; 4]; 4],
        color_tint: [f32; 4],
        mat_params: [f32; 4],
    }

    let Some((harness, mut pool)) = CloudVulkanHarness::try_new() else {
        return;
    };

    let shadow_w = 32u32;
    let shadow_h = 32u32;
    let mut shadow_img = GpuImage::new(
        &harness.ctx,
        make_2d_image_desc(
            shadow_w,
            shadow_h,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        ),
    )
    .expect("create PBR cloud shadow image");
    let shadow_bytes = build_nonuniform_cloud_shadow_rgba16f_bytes(shadow_w, shadow_h, 0.2, 1.0);
    harness.upload_image_2d(
        shadow_img.image,
        shadow_w,
        shadow_h,
        &shadow_bytes,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );
    let shadow_tex = pool
        .register_external_texture_2d(shadow_img.view)
        .expect("register PBR cloud shadow texture");
    let linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("create PBR linear clamp sampler");

    let mut shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
    shadow_cfg.coverage_extent_m = 40.0;
    shadow_cfg.edge_fade_fraction = 0.05;
    shadow_cfg.min_transmittance = 0.05;
    let projection = VolumetricCloudShadowProjection::from_anchor_and_sun(
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        &shadow_cfg,
    )
    .expect("build PBR cloud shadow projection");
    let consumer_ubo = VolumetricCloudShadowConsumerUniform::new(
        projection,
        shadow_tex.raw(),
        linear_sampler.raw(),
        1.0,
    )
    .expect("build PBR cloud shadow consumer uniform");
    let cloud_shadow_buf = pool
        .create_storage_buffer_from_slice(&[consumer_ubo])
        .expect("create PBR cloud shadow consumer buffer");

    let mut dummy_img = GpuImage::new(
        &harness.ctx,
        make_2d_image_desc(
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
        ),
    )
    .expect("create dummy 1x1 white image");
    harness.upload_image_2d(
        dummy_img.image,
        1,
        1,
        &[255, 255, 255, 255],
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    );

    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    // SAFETY: Valid sampler create info.
    let combined_sampler = unsafe { harness.ctx.device.create_sampler(&sampler_info, None) }
        .expect("create combined sampler");

    let target_w = 64u32;
    let target_h = 64u32;
    let mut color_img = GpuImage::new(
        &harness.ctx,
        make_2d_image_desc(
            target_w,
            target_h,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        ),
    )
    .expect("create PBR color target");
    let mut spec_img = GpuImage::new(
        &harness.ctx,
        make_2d_image_desc(
            target_w,
            target_h,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT,
        ),
    )
    .expect("create PBR spec_ibl target");

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        for img in [color_img.image, spec_img.image] {
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                },
            );
        }
        Ok(())
    })
    .expect("transition PBR color targets");

    let ortho_cam = CameraState {
        position: [0.0, 15.0, 0.01],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 0.0, -1.0],
        near: 0.1,
        far: 40.0,
        projection: CameraProjection::Orthographic { half_height: 12.0 },
    };
    let (view_arr, view_proj_arr) = camera_view_and_proj(&ortho_cam, 1.0);

    let frame_ubo = FrameUniform {
        view_proj: view_proj_arr,
        view: view_arr,
        light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        camera_pos_exposure: [0.0, 15.0, 0.01, 1.0],
        light_dir_intensity: [0.0, 1.0, 0.0, 5.0],
        light_color_env_intensity: [1.0, 1.0, 1.0, 0.0],
        env_params: [0.0, 0.0, 0.0, 0.0],
        shadow_params: [0.0, 0.0, 0.0, 0.0],
        debug_params: [1.0, 0.0, 0.0, 0.0],
        wireframe_color_opacity: [0.0, 0.0, 0.0, 0.0],
        material_override_params: [-1.0, -1.0, 0.0, 0.0],
    };
    let csm_ubo = CsmShadowUniform::zeroed();
    let light_ubo = GpuLightBuffer::empty();
    let mat_ubo = MaterialUniform {
        base_color: [0.8, 0.8, 0.8, 1.0],
        emissive_strength: [0.0, 0.0, 0.0, 0.0],
        pbr_params: [0.0, 0.8, 1.0, 1.0],
        alpha_flags: [-1.0, 0.0, 0.0, 0.0],
        extra_flags: [0.0, 0.0, 0.0, 0.0],
    };
    let base_env = EnvironmentConstants {
        env_id_a: u32::MAX,
        env_id_b: u32::MAX,
        sh9_id_a: u32::MAX,
        sh9_id_b: u32::MAX,
        brdf_lut_id: u32::MAX,
        brdf_sampler_id: u32::MAX,
        env_sampler_id: u32::MAX,
        flags: 0,
        env_blend: 0.0,
        max_prefilter_lod: 0.0,
        probe_buffer_handle: u32::MAX,
        probe_count: 0,
        sh9_volume_buffer_handle: u32::MAX,
        sh9_volume_count: 0,
        _pad0: 0,
        _pad1: 0,
    };
    let bound_env = VolumetricCloudShadowConsumerUniform::apply_to_environment(
        base_env,
        cloud_shadow_buf.raw(),
    );

    let make_ubo = |bytes: &[u8]| {
        let buf = GpuBuffer::new(
            &harness.ctx,
            bytes.len() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create UBO");
        buf.write_bytes(&harness.ctx.device, bytes)
            .expect("write UBO");
        buf
    };
    let mut frame_buf = make_ubo(bytemuck::bytes_of(&frame_ubo));
    let mut csm_buf = make_ubo(bytemuck::bytes_of(&csm_ubo));
    let mut light_buf = make_ubo(bytemuck::bytes_of(&light_ubo));
    let mut mat_buf = make_ubo(bytemuck::bytes_of(&mat_ubo));
    let mut env_buf = make_ubo(bytemuck::bytes_of(&base_env));

    let vertices = [
        TestVertex {
            pos: [-12.0, 0.0, -12.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
        },
        TestVertex {
            pos: [12.0, 0.0, -12.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            color: [1.0, 1.0, 1.0],
        },
        TestVertex {
            pos: [12.0, 0.0, 12.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
        },
        TestVertex {
            pos: [-12.0, 0.0, -12.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
        },
        TestVertex {
            pos: [12.0, 0.0, 12.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
        },
        TestVertex {
            pos: [-12.0, 0.0, 12.0],
            normal: [0.0, 1.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            color: [1.0, 1.0, 1.0],
        },
    ];
    let instance = TestInstance {
        model: Mat4::IDENTITY.to_cols_array_2d(),
        color_tint: [1.0, 1.0, 1.0, 1.0],
        mat_params: [1.0, 1.0, 1.0, 1.0],
    };
    let mut vb = GpuBuffer::new(
        &harness.ctx,
        core::mem::size_of_val(&vertices) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create vertex buffer");
    vb.write_bytes(&harness.ctx.device, bytemuck::cast_slice(&vertices))
        .expect("write vertex buffer");
    let mut ib = GpuBuffer::new(
        &harness.ctx,
        size_of::<TestInstance>() as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create instance buffer");
    ib.write_bytes(&harness.ctx.device, bytemuck::bytes_of(&instance))
        .expect("write instance buffer");

    let set0_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(6)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(7)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(8)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    let set1_bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT),
    ];
    // SAFETY: Descriptor set layout create infos are valid.
    let set0_layout = unsafe {
        harness.ctx.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set0_bindings),
            None,
        )
    }
    .expect("create PBR set 0 layout");
    // SAFETY: Descriptor set layout create infos are valid.
    let set1_layout = unsafe {
        harness.ctx.device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&set1_bindings),
            None,
        )
    }
    .expect("create PBR set 1 layout");

    let pool_sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: 8,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: 8,
        },
    ];
    // SAFETY: Descriptor pool create info is valid.
    let desc_pool = unsafe {
        harness.ctx.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(2)
                .pool_sizes(&pool_sizes),
            None,
        )
    }
    .expect("create PBR descriptor pool");
    let alloc_layouts = [set0_layout, set1_layout];
    // SAFETY: Allocating descriptor sets from valid pool and layouts.
    let desc_sets = unsafe {
        harness.ctx.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(desc_pool)
                .set_layouts(&alloc_layouts),
        )
    }
    .expect("allocate PBR descriptor sets");
    let set0 = desc_sets[0];
    let set1 = desc_sets[1];

    let frame_info = vk::DescriptorBufferInfo::default()
        .buffer(frame_buf.buffer)
        .offset(0)
        .range(size_of::<FrameUniform>() as u64);
    let csm_info = vk::DescriptorBufferInfo::default()
        .buffer(csm_buf.buffer)
        .offset(0)
        .range(size_of::<CsmShadowUniform>() as u64);
    let light_info = vk::DescriptorBufferInfo::default()
        .buffer(light_buf.buffer)
        .offset(0)
        .range(size_of::<GpuLightBuffer>() as u64);
    let env_info = vk::DescriptorBufferInfo::default()
        .buffer(env_buf.buffer)
        .offset(0)
        .range(size_of::<EnvironmentConstants>() as u64);
    let mat_info = vk::DescriptorBufferInfo::default()
        .buffer(mat_buf.buffer)
        .offset(0)
        .range(size_of::<MaterialUniform>() as u64);
    let dummy_img_info = vk::DescriptorImageInfo::default()
        .sampler(combined_sampler)
        .image_view(dummy_img.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(core::slice::from_ref(&frame_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(core::slice::from_ref(&dummy_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(core::slice::from_ref(&dummy_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(6)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(core::slice::from_ref(&csm_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(7)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(core::slice::from_ref(&light_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set0)
            .dst_binding(8)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(core::slice::from_ref(&env_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(core::slice::from_ref(&mat_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(core::slice::from_ref(&dummy_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(core::slice::from_ref(&dummy_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(core::slice::from_ref(&dummy_img_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set1)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(core::slice::from_ref(&dummy_img_info)),
    ];
    // SAFETY: All descriptor write targets and infos are valid.
    unsafe { harness.ctx.device.update_descriptor_sets(&writes, &[]) };

    let vs_mod = create_shader_module(&harness.ctx.device, PBR_VERT_SPV)
        .expect("create PBR vertex shader module");
    let fs_mod = create_shader_module(&harness.ctx.device, PBR_FRAG_SPV)
        .expect("create PBR fragment shader module");

    let all_set_layouts = [set0_layout, set1_layout, pool.descriptor_set_layout()];
    let pc_range = vk::PushConstantRange {
        stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
        offset: 0,
        size: size_of::<PbrPushConstants>() as u32,
    };
    // SAFETY: Pipeline layout create info is valid.
    let pipe_layout = unsafe {
        harness.ctx.device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&all_set_layouts)
                .push_constant_ranges(core::slice::from_ref(&pc_range)),
            None,
        )
    }
    .expect("create PBR pipeline layout");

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
    let bindings = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(size_of::<TestVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(size_of::<TestInstance>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .location(0)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(1)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(12),
        vk::VertexInputAttributeDescription::default()
            .location(2)
            .binding(0)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(24),
        vk::VertexInputAttributeDescription::default()
            .location(3)
            .binding(0)
            .format(vk::Format::R32G32_SFLOAT)
            .offset(40),
        vk::VertexInputAttributeDescription::default()
            .location(4)
            .binding(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(48),
        vk::VertexInputAttributeDescription::default()
            .location(5)
            .binding(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .location(6)
            .binding(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(16),
        vk::VertexInputAttributeDescription::default()
            .location(7)
            .binding(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(32),
        vk::VertexInputAttributeDescription::default()
            .location(8)
            .binding(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(48),
        vk::VertexInputAttributeDescription::default()
            .location(9)
            .binding(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(64),
        vk::VertexInputAttributeDescription::default()
            .location(10)
            .binding(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(80),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: target_w as f32,
        height: target_h as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: target_w,
            height: target_h,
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
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend_atts = [blend_att, blend_att];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
    let color_formats = [
        vk::Format::R16G16B16A16_SFLOAT,
        vk::Format::R16G16B16A16_SFLOAT,
    ];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    let gp_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp_state)
        .rasterization_state(&rast)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .layout(pipe_layout)
        .push_next(&mut rendering_info);
    // SAFETY: Graphics pipeline create info is valid for dynamic rendering.
    let pbr_pipeline = unsafe {
        harness
            .ctx
            .device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
    }
    .expect("create PBR graphics pipeline")[0];

    let render_with_env = |env_val: &EnvironmentConstants| -> Vec<[f32; 4]> {
        env_buf
            .write_bytes(&harness.ctx.device, bytemuck::bytes_of(env_val))
            .expect("update env UBO");
        let bindless_set = pool.descriptor_set();
        let all_sets = [set0, set1, bindless_set];
        let pbr_pc = PbrPushConstants::new(0);
        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            let color_att0 = vk::RenderingAttachmentInfo::default()
                .image_view(color_img.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                });
            let color_att1 = vk::RenderingAttachmentInfo::default()
                .image_view(spec_img.view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                });
            let atts = [color_att0, color_att1];
            let begin = vk::RenderingInfo::default()
                .render_area(scissor)
                .layer_count(1)
                .color_attachments(&atts);
            // SAFETY: Valid dynamic rendering pass, pipeline, descriptor sets, and vertex buffers.
            unsafe {
                harness.ctx.device.cmd_begin_rendering(cmd, &begin);
                harness.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pbr_pipeline,
                );
                harness.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    pipe_layout,
                    0,
                    &all_sets,
                    &[],
                );
                harness.ctx.device.cmd_push_constants(
                    cmd,
                    pipe_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&pbr_pc),
                );
                harness.ctx.device.cmd_bind_vertex_buffers(
                    cmd,
                    0,
                    &[vb.buffer, ib.buffer],
                    &[0, 0],
                );
                harness.ctx.device.cmd_draw(cmd, 6, 1, 0, 0);
                harness.ctx.device.cmd_end_rendering(cmd);
            }
            Ok(())
        })
        .expect("submit PBR draw");

        decode_rgba16f(&harness.readback_image_bytes(
            color_img.image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::Extent3D {
                width: target_w,
                height: target_h,
                depth: 1,
            },
            8,
        ))
    };

    let base_pixels = render_with_env(&base_env);
    let shadowed_pixels = render_with_env(&bound_env);

    let avg_luma = |pixels: &[[f32; 4]], x_range: std::ops::Range<u32>| -> f32 {
        let mut sum = 0.0_f32;
        let mut count = 0u32;
        for y in 20..44 {
            for x in x_range.clone() {
                let p = pixels[(y * target_w + x) as usize];
                assert!(
                    p.iter().all(|v| v.is_finite()),
                    "non-finite PBR pixel {p:?}"
                );
                sum += (p[0] + p[1] + p[2]) / 3.0;
                count += 1;
            }
        }
        sum / (count as f32)
    };

    let base_left = avg_luma(&base_pixels, 10..24);
    let base_right = avg_luma(&base_pixels, 40..54);
    assert!(
        base_left > 0.5 && base_right > 0.5,
        "PBR direct sun baseline must be brightly lit: left={base_left}, right={base_right}"
    );
    assert!(
        (base_left - base_right).abs() < 2e-3,
        "PBR disabled cloud shadow must preserve uniform direct lighting: left={base_left}, right={base_right}"
    );

    let cs_left = avg_luma(&shadowed_pixels, 10..24);
    let cs_right = avg_luma(&shadowed_pixels, 40..54);
    assert!(
        (cs_right - base_right).abs() < 2e-3,
        "PBR clear-sky region should match baseline: cs_right={cs_right}, base_right={base_right}"
    );
    assert!(
        cs_left < cs_right * 0.35,
        "PBR cloud-shadowed region must be strictly darker than clear-sky region: cs_left={cs_left}, cs_right={cs_right}"
    );

    // SAFETY: Waiting idle before cleaning up PBR Vulkan objects.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
        harness.ctx.device.destroy_pipeline(pbr_pipeline, None);
        harness
            .ctx
            .device
            .destroy_pipeline_layout(pipe_layout, None);
        harness.ctx.device.destroy_descriptor_pool(desc_pool, None);
        harness
            .ctx
            .device
            .destroy_descriptor_set_layout(set1_layout, None);
        harness
            .ctx
            .device
            .destroy_descriptor_set_layout(set0_layout, None);
        harness.ctx.device.destroy_sampler(combined_sampler, None);
        harness.ctx.device.destroy_shader_module(vs_mod, None);
        harness.ctx.device.destroy_shader_module(fs_mod, None);
    }
    vb.destroy(&harness.ctx.device);
    ib.destroy(&harness.ctx.device);
    env_buf.destroy(&harness.ctx.device);
    mat_buf.destroy(&harness.ctx.device);
    light_buf.destroy(&harness.ctx.device);
    csm_buf.destroy(&harness.ctx.device);
    frame_buf.destroy(&harness.ctx.device);
    color_img.destroy(&harness.ctx.device);
    spec_img.destroy(&harness.ctx.device);
    dummy_img.destroy(&harness.ctx.device);
    let _ = pool.destroy_storage_buffer(cloud_shadow_buf);
    let _ = pool.unregister_texture_2d(shadow_tex);
    shadow_img.destroy(&harness.ctx.device);
    harness.assert_zero_vvl_errors();
    harness.destroy(pool);
}
