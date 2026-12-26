use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use unbound_3d_render::error::RenderError;
use unbound_3d_render::render_graph::ResolvedCanvas;
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::{required_bindless_vulkan12_features, validate_bindless_vulkan12_features};

#[derive(Default)]
pub struct VvlLog {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

pub fn gpu_test_is_explicitly_requested() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

pub fn vvl_is_strictly_required() -> bool {
    let env_req = std::env::var("UNBOUND_REQUIRE_VVL")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false);
    let layer_env = std::env::var("VK_INSTANCE_LAYERS")
        .map(|v| v.contains("VK_LAYER_KHRONOS_validation"))
        .unwrap_or(false);
    env_req || layer_env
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

/// Shared Vulkan 1.3 Lavapipe device with Khronos Validation Layer and
/// Synchronization Validation enabled via `VK_EXT_validation_features`.
pub struct ValidatedLavapipeDevice {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    vvl_log: Arc<Mutex<VvlLog>>,
    pub ctx: DeviceContext,
    pub command_pool: vk::CommandPool,
    device_name: String,
    validation_enabled: bool,
    sync_validation_enabled: bool,
    destroyed: bool,
}

impl ValidatedLavapipeDevice {
    /// Creates a validated Lavapipe device, or returns `None` when no Vulkan ICD
    /// is available and `UNBOUND_TEST_GPU` is unset (graceful skip per PR #260).
    #[track_caller]
    pub fn try_new() -> Option<Self> {
        let explicit = gpu_test_is_explicitly_requested();
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(err) if !explicit => {
                eprintln!("skipping R4 Lavapipe gate (Vulkan loader unavailable): {err}");
                return None;
            }
            Err(err) => panic!("failed to load Vulkan entry: {err}"),
        };

        let layer_props =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = layer_props.iter().any(|l| {
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == c"VK_LAYER_KHRONOS_validation"
        });
        if !has_vvl && vvl_is_strictly_required() && explicit {
            panic!(
                "VK_LAYER_KHRONOS_validation requested (UNBOUND_REQUIRE_VVL or VK_INSTANCE_LAYERS) but not installed"
            );
        }

        let mut ext_props =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        if has_vvl
            && let Ok(vvl_exts) = unsafe {
                entry.enumerate_instance_extension_properties(Some(c"VK_LAYER_KHRONOS_validation"))
            }
        {
            ext_props.extend(vvl_exts);
        }
        let has_debug_utils = ext_props.iter().any(|e| {
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = ext_props.iter().any(|e| {
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::validation_features::NAME
        });

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-r4-lavapipe-gate")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"unbound-3d")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        if has_vvl {
            layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
        }
        if has_vvl && has_debug_utils {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let sync_validation_enabled = has_vvl && has_val_features;
        if sync_validation_enabled {
            extensions.push(ash::ext::validation_features::NAME.as_ptr());
        }

        let sync_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut val_features_ext =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_features);

        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if sync_validation_enabled {
            instance_info = instance_info.push_next(&mut val_features_ext);
        }

        let instance = match unsafe { entry.create_instance(&instance_info, None) } {
            Ok(inst) => inst,
            Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) if !explicit => {
                eprintln!("skipping R4 Lavapipe gate (ERROR_INCOMPATIBLE_DRIVER)");
                return None;
            }
            Err(err) => panic!("failed to create Vulkan instance: {err}"),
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
            Ok(devs) if !devs.is_empty() => devs,
            Ok(_) if !explicit => {
                unsafe {
                    if let Some(ref du) = debug_utils {
                        du.destroy_debug_utils_messenger(debug_messenger, None);
                    }
                    instance.destroy_instance(None);
                }
                eprintln!("skipping R4 Lavapipe gate (no Vulkan physical devices found)");
                return None;
            }
            Ok(_) => panic!("no Vulkan physical devices found"),
            Err(err) if !explicit => {
                unsafe {
                    if let Some(ref du) = debug_utils {
                        du.destroy_debug_utils_messenger(debug_messenger, None);
                    }
                    instance.destroy_instance(None);
                }
                eprintln!("skipping R4 Lavapipe gate (enumerate_physical_devices failed): {err}");
                return None;
            }
            Err(err) => panic!("enumerate physical devices failed: {err}"),
        };

        let force_cpu = std::env::var("UNBOUND_TEST_GPU")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);
        let mut best: Option<(i32, vk::PhysicalDevice, u32, String)> = None;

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
            if force_cpu && props.device_type != vk::PhysicalDeviceType::CPU {
                continue;
            }
            let score = match props.device_type {
                vk::PhysicalDeviceType::CPU if force_cpu => 100,
                vk::PhysicalDeviceType::DISCRETE_GPU => 90,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 70,
                vk::PhysicalDeviceType::CPU => 50,
                _ => 20,
            };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if best.as_ref().is_none_or(|(s, ..)| score > *s) {
                best = Some((score, pdev, q_idx as u32, name));
            }
        }

        let Some((_, physical_device, queue_family, device_name)) = best else {
            unsafe {
                if let Some(ref du) = debug_utils {
                    du.destroy_debug_utils_messenger(debug_messenger, None);
                }
                instance.destroy_instance(None);
            }
            if !explicit {
                eprintln!("skipping R4 Lavapipe gate (no suitable Vulkan 1.3 Bindless device)");
                return None;
            }
            panic!("no suitable Vulkan 1.3 Bindless device found");
        };

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);

        let mut supported_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported_f2 =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut supported_vk13);
        unsafe {
            instance.get_physical_device_features2(physical_device, &mut supported_f2);
        }
        let supported = supported_f2.features;
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .fill_mode_non_solid(supported.fill_mode_non_solid == vk::TRUE)
            .large_points(supported.large_points == vk::TRUE)
            .sampler_anisotropy(supported.sampler_anisotropy == vk::TRUE);

        let mut vk11_features =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut vk12_features = required_bindless_vulkan12_features();
        let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(
                supported_vk13.shader_demote_to_helper_invocation == vk::TRUE,
            );
        let device_info = vk::DeviceCreateInfo::default()
            .push_next(&mut vk11_features)
            .push_next(&mut vk12_features)
            .push_next(&mut vk13_features)
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_features(&enabled_features);

        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .expect("create logical Vulkan device");
        let graphics_queue = unsafe { device.get_device_queue(queue_family, 0) };
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device,
                graphics_queue,
                queue_family,
            )
        }
        .with_sampler_anisotropy_enabled(supported.sampler_anisotropy == vk::TRUE);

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
            device_name,
            validation_enabled: has_vvl,
            sync_validation_enabled,
            destroyed: false,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub const fn validation_enabled(&self) -> bool {
        self.validation_enabled
    }

    pub const fn sync_validation_enabled(&self) -> bool {
        self.sync_validation_enabled
    }

    pub fn vvl_counts(&self) -> (usize, usize) {
        let guard = self.vvl_log.lock().expect("lock vvl log");
        (guard.errors.len(), guard.warnings.len())
    }

    pub fn submit_one_time<F>(&self, record: F) -> Result<(), RenderError>
    where
        F: FnOnce(vk::CommandBuffer) -> Result<(), RenderError>,
    {
        submit_one_time(&self.ctx, self.command_pool, record)
    }

    #[track_caller]
    pub fn assert_zero_vvl_errors(&self, context: &str) {
        let guard = self.vvl_log.lock().expect("lock vvl log");
        assert!(
            guard.errors.is_empty(),
            "VVL reported {} error(s) during {context}:\n{}",
            guard.errors.len(),
            guard.errors.join("\n---\n")
        );
    }

    /// Reads back an RGBA8 `GpuImage` (currently in `COLOR_ATTACHMENT_OPTIMAL` or `SHADER_READ_ONLY_OPTIMAL`).
    pub fn readback_rgba8(
        &self,
        image: &GpuImage,
        old_layout: vk::ImageLayout,
    ) -> Result<Vec<u8>, RenderError> {
        let byte_len = (image.width as usize) * (image.height as usize) * 4;
        let mut buf = GpuBuffer::new(
            &self.ctx,
            byte_len as vk::DeviceSize,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let dst_buf = buf.buffer;
        let img = image.image;
        let w = image.width;
        let h = image.height;

        self.submit_one_time(|cmd| {
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    src_access: vk::AccessFlags2::MEMORY_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout,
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
                    width: w,
                    height: h,
                    depth: 1,
                });
            unsafe {
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buf,
                    std::slice::from_ref(&region),
                );
            }
            cmd_transition_image(
                &self.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: old_layout,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            Ok(())
        })?;

        let bytes = buf.read_bytes(&self.ctx.device, byte_len)?;
        buf.destroy(&self.ctx.device);
        Ok(bytes)
    }

    /// Destroys the logical device and command pool before tearing down the
    /// debug messenger, then asserts zero VVL errors across the full lifecycle.
    #[track_caller]
    pub fn destroy_device_and_assert_clean(mut self) -> (usize, usize) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
        }
        self.destroyed = true;
        self.assert_zero_vvl_errors("full R4 5-Gate lifecycle including device teardown");
        self.vvl_counts()
    }
}

impl Drop for ValidatedLavapipeDevice {
    fn drop(&mut self) {
        unsafe {
            if !self.destroyed {
                let _ = self.ctx.device.device_wait_idle();
                self.ctx
                    .device
                    .destroy_command_pool(self.command_pool, None);
                self.ctx.device.destroy_device(None);
                self.destroyed = true;
            }
            if let Some(ref du) = self.debug_utils {
                du.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

pub fn as_resolved_rgba8(img: &GpuImage) -> ResolvedCanvas {
    ResolvedCanvas {
        image: img.image,
        view: img.view,
        sampled_view: img.view,
        format: vk::Format::R8G8B8A8_UNORM,
        extent: (img.width, img.height, 1),
        mip_levels: img.mip_levels,
        array_layers: img.array_layers,
        aspect: vk::ImageAspectFlags::COLOR,
    }
}
