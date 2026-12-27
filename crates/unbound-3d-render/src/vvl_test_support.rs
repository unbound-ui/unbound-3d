use std::ffi::{CStr, CString, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;

use crate::bindless::{required_bindless_vulkan12_features, validate_bindless_vulkan12_features};
use crate::error::RenderResult;
use crate::vk_helpers::{DeviceContext, submit_one_time};

const VALIDATION_LAYER_NAME: &CStr = c"VK_LAYER_KHRONOS_validation";

#[derive(Debug, Default, Clone)]
pub struct VvlLog {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl VvlLog {
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.errors.is_empty()
    }

    #[must_use]
    pub fn is_strictly_clean(&self) -> bool {
        self.errors.is_empty() && self.warnings.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VvlHarnessConfig {
    pub app_name: String,
    pub enable_shader_draw_parameters: bool,
    pub enable_image_cube_array: bool,
    pub enable_sampler_anisotropy: bool,
    pub enable_draw_indirect_count: bool,
    pub enable_multi_draw_indirect: bool,
    pub enable_fill_mode_non_solid: bool,
    pub enable_large_points: bool,
    pub fail_on_warnings: bool,
    pub require_bindless_vulkan12: bool,
    pub enable_sync_validation: bool,
    pub enable_timeline_semaphore: bool,
}

impl Default for VvlHarnessConfig {
    fn default() -> Self {
        Self {
            app_name: "unbound-3d-vvl-test".to_owned(),
            enable_shader_draw_parameters: true,
            enable_image_cube_array: false,
            enable_sampler_anisotropy: true,
            enable_draw_indirect_count: false,
            enable_multi_draw_indirect: false,
            enable_fill_mode_non_solid: true,
            enable_large_points: true,
            fail_on_warnings: false,
            require_bindless_vulkan12: true,
            enable_sync_validation: true,
            enable_timeline_semaphore: true,
        }
    }
}

impl VvlHarnessConfig {
    #[must_use]
    pub fn new(app_name: impl Into<String>) -> Self {
        Self {
            app_name: app_name.into(),
            ..Self::default()
        }
    }

    #[must_use]
    pub const fn with_shader_draw_parameters(mut self, enabled: bool) -> Self {
        self.enable_shader_draw_parameters = enabled;
        self
    }

    #[must_use]
    pub const fn with_image_cube_array(mut self, enabled: bool) -> Self {
        self.enable_image_cube_array = enabled;
        self
    }

    #[must_use]
    pub const fn with_sampler_anisotropy(mut self, enabled: bool) -> Self {
        self.enable_sampler_anisotropy = enabled;
        self
    }

    #[must_use]
    pub const fn with_draw_indirect_count(mut self, enabled: bool) -> Self {
        self.enable_draw_indirect_count = enabled;
        self
    }

    #[must_use]
    pub const fn with_multi_draw_indirect(mut self, enabled: bool) -> Self {
        self.enable_multi_draw_indirect = enabled;
        self
    }

    #[must_use]
    pub const fn with_fail_on_warnings(mut self, enabled: bool) -> Self {
        self.fail_on_warnings = enabled;
        self
    }

    #[must_use]
    pub const fn with_timeline_semaphore(mut self, enabled: bool) -> Self {
        self.enable_timeline_semaphore = enabled;
        self
    }
}

#[must_use]
pub fn gpu_test_is_explicitly_requested() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

#[must_use]
pub fn gpu_test_prefers_cpu() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .map(|v| v.trim().eq_ignore_ascii_case("cpu"))
        .unwrap_or(false)
}

#[must_use]
fn parse_require_vvl_value(value: &str) -> bool {
    matches!(value.trim(), "1" | "true" | "TRUE" | "yes" | "YES")
}

#[must_use]
fn parse_vk_instance_layers_has_vvl(value: &str) -> bool {
    value.contains("VK_LAYER_KHRONOS_validation")
}

#[must_use]
pub fn vvl_is_strictly_required() -> bool {
    let env_req = std::env::var("UNBOUND_REQUIRE_VVL")
        .map(|v| parse_require_vvl_value(&v))
        .unwrap_or(false);
    let layer_env = std::env::var("VK_INSTANCE_LAYERS")
        .map(|v| parse_vk_instance_layers_has_vvl(&v))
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
    // SAFETY: Vulkan guarantees callback_data and p_message remain valid for the callback duration.
    let msg = unsafe {
        let data = &*callback_data;
        if data.p_message.is_null() {
            "<null vvl message>".to_owned()
        } else {
            CStr::from_ptr(data.p_message)
                .to_string_lossy()
                .into_owned()
        }
    };
    // SAFETY: user_data is created via Arc::into_raw and stays alive until after messenger destruction.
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

struct SelectedPhysicalDevice {
    physical_device: vk::PhysicalDevice,
    queue_family: u32,
    compute_queue_family: Option<u32>,
    device_name: String,
    supported_features: vk::PhysicalDeviceFeatures,
    supported_vk12: vk::PhysicalDeviceVulkan12Features<'static>,
    supported_vk13: vk::PhysicalDeviceVulkan13Features<'static>,
}

fn sanitize_c_string(input: &str) -> CString {
    let cleaned: String = input.chars().filter(|&ch| ch != '\0').collect();
    let non_empty = if cleaned.is_empty() {
        "unbound-3d-vvl-test".to_owned()
    } else {
        cleaned
    };
    CString::new(non_empty).unwrap_or_else(|_| c"unbound-3d-vvl-test".to_owned())
}

fn cleanup_instance_and_messenger(
    instance: &ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    user_data_ptr: Option<*const Mutex<VvlLog>>,
) {
    // SAFETY: Destroying messenger, releasing callback Arc, and destroying instance in reverse order.
    unsafe {
        if let Some((loader, messenger)) = debug_utils {
            loader.destroy_debug_utils_messenger(messenger, None);
        }
        if let Some(ptr) = user_data_ptr {
            let _ = Arc::from_raw(ptr);
        }
        instance.destroy_instance(None);
    }
}

fn select_physical_device(
    instance: &ash::Instance,
    physical_devices: &[vk::PhysicalDevice],
    config: &VvlHarnessConfig,
    force_cpu: bool,
) -> Option<SelectedPhysicalDevice> {
    let mut best: Option<(i32, SelectedPhysicalDevice)> = None;

    for &pdev in physical_devices {
        // SAFETY: Valid physical device handle enumerated from instance.
        let props = unsafe { instance.get_physical_device_properties(pdev) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        if force_cpu && props.device_type != vk::PhysicalDeviceType::CPU {
            continue;
        }

        let mut vk11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk11)
            .push_next(&mut vk12)
            .push_next(&mut vk13);
        // SAFETY: Querying supported Vulkan 1.1/1.2/1.3 features from valid physical device.
        unsafe { instance.get_physical_device_features2(pdev, &mut features2) };
        let supported_features = features2.features;

        if vk13.dynamic_rendering == vk::FALSE || vk13.synchronization2 == vk::FALSE {
            continue;
        }
        if config.require_bindless_vulkan12 && validate_bindless_vulkan12_features(&vk12).is_err() {
            continue;
        }
        if config.enable_shader_draw_parameters && vk11.shader_draw_parameters == vk::FALSE {
            continue;
        }
        if config.enable_image_cube_array && supported_features.image_cube_array == vk::FALSE {
            continue;
        }
        if config.enable_draw_indirect_count && vk12.draw_indirect_count == vk::FALSE {
            continue;
        }
        if config.enable_multi_draw_indirect && supported_features.multi_draw_indirect == vk::FALSE
        {
            continue;
        }
        if config.enable_timeline_semaphore && vk12.timeline_semaphore == vk::FALSE {
            continue;
        }

        // SAFETY: Querying queue family properties from valid physical device.
        let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let Some((q_idx, _)) = queue_families.iter().enumerate().find(|(_, q)| {
            q.queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
        }) else {
            continue;
        };
        let compute_queue_family = queue_families
            .iter()
            .enumerate()
            .find(|&(idx, q)| {
                idx != q_idx
                    && q.queue_count > 0
                    && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .map(|(idx, _)| idx as u32);

        let score = match props.device_type {
            vk::PhysicalDeviceType::CPU if force_cpu => 100,
            vk::PhysicalDeviceType::DISCRETE_GPU => 90,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 70,
            vk::PhysicalDeviceType::CPU => 50,
            _ => 20,
        };
        // SAFETY: Vulkan guarantees device_name is a NUL-terminated C string.
        let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let candidate = SelectedPhysicalDevice {
            physical_device: pdev,
            queue_family: q_idx as u32,
            compute_queue_family,
            device_name,
            supported_features,
            supported_vk12: vk::PhysicalDeviceVulkan12Features {
                p_next: std::ptr::null_mut(),
                ..vk12
            },
            supported_vk13: vk::PhysicalDeviceVulkan13Features {
                p_next: std::ptr::null_mut(),
                ..vk13
            },
        };

        if best.as_ref().is_none_or(|(s, _)| score > *s) {
            best = Some((score, candidate));
        }
    }

    best.map(|(_, selected)| selected)
}

pub struct VvlLavapipeHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    user_data_ptr: Option<*const Mutex<VvlLog>>,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    device_name: String,
    validation_enabled: bool,
    sync_validation_enabled: bool,
    fail_on_warnings: bool,
    destroyed: bool,
}

impl VvlLavapipeHarness {
    #[track_caller]
    #[must_use]
    pub fn require_or_skip(config: VvlHarnessConfig) -> Option<Self> {
        let explicit = gpu_test_is_explicitly_requested();
        let require_vvl = vvl_is_strictly_required();
        if !explicit && !require_vvl {
            return None;
        }
        Some(Self::try_new(config).expect(
            "UNBOUND_TEST_GPU or UNBOUND_REQUIRE_VVL is set but Vulkan/Lavapipe harness failed to initialize",
        ))
    }

    #[track_caller]
    #[must_use]
    pub fn try_new(config: VvlHarnessConfig) -> Option<Self> {
        let explicit = gpu_test_is_explicitly_requested();
        let require_vvl = vvl_is_strictly_required();
        let strict_env = explicit || require_vvl;

        // SAFETY: Dynamically loading libvulkan via ash::Entry.
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(err) if !strict_env => {
                eprintln!("skipping VVL Lavapipe test (Vulkan loader unavailable): {err}");
                return None;
            }
            Err(err) => panic!("failed to load Vulkan entry: {err}"),
        };

        // SAFETY: Querying instance layers from valid Entry.
        let layer_props =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = layer_props.iter().any(|l| {
            // SAFETY: Vulkan guarantees layer_name is a NUL-terminated C string.
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == VALIDATION_LAYER_NAME
        });
        if require_vvl {
            assert!(
                has_vvl,
                "VK_LAYER_KHRONOS_validation requested (UNBOUND_REQUIRE_VVL or VK_INSTANCE_LAYERS) but not installed"
            );
        }

        // SAFETY: Querying global instance extensions from valid Entry.
        let global_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let layer_exts = if has_vvl {
            // SAFETY: Querying layer-level instance extensions for VK_LAYER_KHRONOS_validation.
            unsafe { entry.enumerate_instance_extension_properties(Some(VALIDATION_LAYER_NAME)) }
                .expect("enumerate VK_LAYER_KHRONOS_validation instance extensions")
        } else {
            Vec::new()
        };

        let has_debug_utils = global_exts.iter().chain(layer_exts.iter()).any(|e| {
            // SAFETY: Vulkan guarantees extension_name is a NUL-terminated C string.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = global_exts.iter().chain(layer_exts.iter()).any(|e| {
            // SAFETY: Vulkan guarantees extension_name is a NUL-terminated C string.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::validation_features::NAME
        });

        if require_vvl {
            assert!(
                has_debug_utils,
                "UNBOUND_REQUIRE_VVL/VK_INSTANCE_LAYERS is set but VK_EXT_debug_utils is not available"
            );
        }
        if has_vvl && config.enable_sync_validation {
            assert!(
                has_val_features,
                "VK_EXT_validation_features must be available when VK_LAYER_KHRONOS_validation is present"
            );
        }

        let app_name_c = sanitize_c_string(&config.app_name);
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name_c)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"unbound-3d")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        if has_vvl {
            layers.push(VALIDATION_LAYER_NAME.as_ptr());
        }
        let enable_debug_utils = has_vvl && has_debug_utils;
        if enable_debug_utils {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let sync_validation_enabled = has_vvl && config.enable_sync_validation && has_val_features;
        if sync_validation_enabled {
            extensions.push(ash::ext::validation_features::NAME.as_ptr());
        }
        if require_vvl && config.enable_sync_validation {
            assert!(
                sync_validation_enabled,
                "UNBOUND_REQUIRE_VVL/VK_INSTANCE_LAYERS is set but SYNCHRONIZATION_VALIDATION could not be enabled"
            );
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

        // SAFETY: Valid InstanceCreateInfo with enumerated layers and extensions.
        let instance = match unsafe { entry.create_instance(&instance_info, None) } {
            Ok(inst) => inst,
            Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) if !strict_env => {
                eprintln!("skipping VVL Lavapipe test (ERROR_INCOMPATIBLE_DRIVER)");
                return None;
            }
            Err(err) if !strict_env => {
                eprintln!("skipping VVL Lavapipe test (create_instance failed): {err}");
                return None;
            }
            Err(err) => panic!("failed to create Vulkan instance: {err}"),
        };

        let vvl_log = Arc::new(Mutex::new(VvlLog::default()));
        let (debug_utils, user_data_ptr) = if enable_debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let raw_ptr = Arc::into_raw(Arc::clone(&vvl_log));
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
                .user_data(raw_ptr.cast_mut().cast());
            // SAFETY: Debug utils extension is enabled and raw_ptr stays valid until after messenger destruction.
            match unsafe { loader.create_debug_utils_messenger(&messenger_info, None) } {
                Ok(messenger) => (Some((loader, messenger)), Some(raw_ptr)),
                Err(err) => {
                    cleanup_instance_and_messenger(&instance, None, Some(raw_ptr));
                    panic!("create debug utils messenger failed: {err}");
                }
            }
        } else {
            (None, None)
        };

        // SAFETY: Enumerating physical devices on valid instance.
        let physical_devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devs) if !devs.is_empty() => devs,
            Ok(_) if !strict_env => {
                cleanup_instance_and_messenger(&instance, debug_utils, user_data_ptr);
                eprintln!("skipping VVL Lavapipe test (no Vulkan physical devices found)");
                return None;
            }
            Ok(_) => {
                cleanup_instance_and_messenger(&instance, debug_utils, user_data_ptr);
                panic!("no Vulkan physical devices found");
            }
            Err(err) if !strict_env => {
                cleanup_instance_and_messenger(&instance, debug_utils, user_data_ptr);
                eprintln!("skipping VVL Lavapipe test (enumerate_physical_devices failed): {err}");
                return None;
            }
            Err(err) => {
                cleanup_instance_and_messenger(&instance, debug_utils, user_data_ptr);
                panic!("enumerate physical devices failed: {err}");
            }
        };

        let force_cpu = gpu_test_prefers_cpu();
        let Some(selected) =
            select_physical_device(&instance, &physical_devices, &config, force_cpu)
        else {
            cleanup_instance_and_messenger(&instance, debug_utils, user_data_ptr);
            if !strict_env {
                eprintln!("skipping VVL Lavapipe test (no suitable Vulkan 1.3 device)");
                return None;
            }
            panic!("no suitable Vulkan 1.3 device found matching VvlHarnessConfig");
        };

        let priorities = [1.0_f32];
        let mut queue_infos = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(selected.queue_family)
                .queue_priorities(&priorities),
        ];
        if let Some(compute_family) = selected.compute_queue_family {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(compute_family)
                    .queue_priorities(&priorities),
            );
        }

        let supported = selected.supported_features;
        let anisotropy_enabled =
            config.enable_sampler_anisotropy && supported.sampler_anisotropy == vk::TRUE;
        let multi_draw_indirect_enabled = config.enable_multi_draw_indirect
            || (config.enable_draw_indirect_count && supported.multi_draw_indirect == vk::TRUE);
        let timeline_semaphore_enabled = config.enable_timeline_semaphore
            && selected.supported_vk12.timeline_semaphore == vk::TRUE;

        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .fill_mode_non_solid(
                config.enable_fill_mode_non_solid && supported.fill_mode_non_solid == vk::TRUE,
            )
            .large_points(config.enable_large_points && supported.large_points == vk::TRUE)
            .sampler_anisotropy(anisotropy_enabled)
            .image_cube_array(config.enable_image_cube_array)
            .multi_draw_indirect(multi_draw_indirect_enabled);

        let mut vk11_features = vk::PhysicalDeviceVulkan11Features::default()
            .shader_draw_parameters(config.enable_shader_draw_parameters);
        let mut vk12_features = if config.require_bindless_vulkan12 {
            required_bindless_vulkan12_features()
        } else {
            vk::PhysicalDeviceVulkan12Features::default()
        }
        .draw_indirect_count(config.enable_draw_indirect_count)
        .timeline_semaphore(timeline_semaphore_enabled);
        let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .shader_demote_to_helper_invocation(
                selected.supported_vk13.shader_demote_to_helper_invocation == vk::TRUE,
            );

        let device_info = vk::DeviceCreateInfo::default()
            .push_next(&mut vk11_features)
            .push_next(&mut vk12_features)
            .push_next(&mut vk13_features)
            .queue_create_infos(&queue_infos)
            .enabled_features(&enabled_features);

        // SAFETY: Creating logical device with verified Vulkan 1.1/1.2/1.3 features.
        let device =
            match unsafe { instance.create_device(selected.physical_device, &device_info, None) } {
                Ok(dev) => dev,
                Err(err) => {
                    cleanup_instance_and_messenger(&instance, debug_utils, user_data_ptr);
                    panic!("create logical Vulkan device failed: {err}");
                }
            };

        // SAFETY: Retrieving queue 0 from valid queue family.
        let graphics_queue = unsafe { device.get_device_queue(selected.queue_family, 0) };
        let compute_queue = selected.compute_queue_family.map(|compute_family| {
            // SAFETY: Retrieving queue 0 from dedicated compute queue family requested in DeviceCreateInfo.
            (
                unsafe { device.get_device_queue(compute_family, 0) },
                compute_family,
            )
        });
        // SAFETY: Wrapping valid Vulkan device handles into DeviceContext.
        let mut ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                selected.physical_device,
                device,
                graphics_queue,
                selected.queue_family,
            )
        }
        .with_sampler_anisotropy_enabled(anisotropy_enabled)
        .with_timeline_semaphore_enabled(timeline_semaphore_enabled);
        if let Some((queue, family)) = compute_queue {
            ctx = ctx.with_compute_queue(queue, family);
        }

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(selected.queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        // SAFETY: Creating command pool on valid logical device.
        let command_pool = match unsafe { ctx.device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                // SAFETY: Destroying logical device before cleaning up instance on failure.
                unsafe { ctx.device.destroy_device(None) };
                cleanup_instance_and_messenger(&instance, debug_utils, user_data_ptr);
                panic!("create command pool failed: {err}");
            }
        };

        Some(Self {
            _entry: entry,
            instance,
            debug_utils,
            user_data_ptr,
            vvl_log,
            ctx,
            command_pool,
            device_name: selected.device_name,
            validation_enabled: has_vvl,
            sync_validation_enabled,
            fail_on_warnings: config.fail_on_warnings,
            destroyed: false,
        })
    }

    #[must_use]
    pub const fn device_context(&self) -> &DeviceContext {
        &self.ctx
    }

    #[must_use]
    pub const fn command_pool(&self) -> vk::CommandPool {
        self.command_pool
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub const fn validation_enabled(&self) -> bool {
        self.validation_enabled
    }

    #[must_use]
    pub const fn sync_validation_enabled(&self) -> bool {
        self.sync_validation_enabled
    }

    #[must_use]
    pub const fn fail_on_warnings(&self) -> bool {
        self.fail_on_warnings
    }

    #[must_use]
    pub fn vvl_counts(&self) -> (usize, usize) {
        let guard = self.vvl_log.lock().expect("lock vvl log");
        (guard.errors.len(), guard.warnings.len())
    }

    #[must_use]
    pub fn take_errors(&self) -> Vec<String> {
        let mut guard = self.vvl_log.lock().expect("lock vvl log");
        std::mem::take(&mut guard.errors)
    }

    #[must_use]
    pub fn take_warnings(&self) -> Vec<String> {
        let mut guard = self.vvl_log.lock().expect("lock vvl log");
        std::mem::take(&mut guard.warnings)
    }

    pub fn submit_one_time<F>(&self, record: F) -> RenderResult<()>
    where
        F: FnOnce(vk::CommandBuffer) -> RenderResult<()>,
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
        if self.fail_on_warnings {
            assert!(
                guard.warnings.is_empty(),
                "VVL reported {} warning(s) with fail_on_warnings=true during {context}:\n{}",
                guard.warnings.len(),
                guard.warnings.join("\n---\n")
            );
        }
    }

    #[track_caller]
    pub fn destroy_device_and_assert_clean(mut self) -> (usize, usize) {
        // SAFETY: Waiting for device idle and destroying command pool and logical device before debug messenger teardown.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
        }
        self.destroyed = true;
        self.assert_zero_vvl_errors("full lifecycle including device teardown");
        self.vvl_counts()
    }
}

impl Drop for VvlLavapipeHarness {
    fn drop(&mut self) {
        // SAFETY: Destroying Vulkan handles in reverse creation order and releasing callback Arc after messenger teardown.
        unsafe {
            if !self.destroyed {
                let _ = self.ctx.device.device_wait_idle();
                self.ctx
                    .device
                    .destroy_command_pool(self.command_pool, None);
                self.ctx.device.destroy_device(None);
                self.destroyed = true;
            }
            if let Some((loader, messenger)) = self.debug_utils.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            if let Some(ptr) = self.user_data_ptr.take() {
                let _ = Arc::from_raw(ptr);
            }
            self.instance.destroy_instance(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        VvlHarnessConfig, VvlLavapipeHarness, VvlLog, parse_require_vvl_value,
        parse_vk_instance_layers_has_vvl, vvl_is_strictly_required,
    };

    #[test]
    fn config_defaults_and_builders_cover_all_feature_switches() {
        let default_cfg = VvlHarnessConfig::default();
        assert_eq!(default_cfg.app_name, "unbound-3d-vvl-test");
        assert!(default_cfg.enable_shader_draw_parameters);
        assert!(!default_cfg.enable_image_cube_array);
        assert!(default_cfg.enable_sampler_anisotropy);
        assert!(!default_cfg.enable_draw_indirect_count);
        assert!(!default_cfg.enable_multi_draw_indirect);
        assert!(!default_cfg.fail_on_warnings);
        assert!(default_cfg.require_bindless_vulkan12);
        assert!(default_cfg.enable_sync_validation);
        assert!(default_cfg.enable_timeline_semaphore);

        let custom = VvlHarnessConfig::new("custom-vvl")
            .with_shader_draw_parameters(false)
            .with_image_cube_array(true)
            .with_sampler_anisotropy(false)
            .with_draw_indirect_count(true)
            .with_multi_draw_indirect(true)
            .with_fail_on_warnings(true)
            .with_timeline_semaphore(false);
        assert_eq!(custom.app_name, "custom-vvl");
        assert!(!custom.enable_shader_draw_parameters);
        assert!(custom.enable_image_cube_array);
        assert!(!custom.enable_sampler_anisotropy);
        assert!(custom.enable_draw_indirect_count);
        assert!(custom.enable_multi_draw_indirect);
        assert!(custom.fail_on_warnings);
        assert!(!custom.enable_timeline_semaphore);
    }

    #[test]
    fn env_flag_parsers_match_strict_vvl_contract() {
        for truthy in ["1", "true", "TRUE", "yes", "YES", " 1 ", " true "] {
            assert!(parse_require_vvl_value(truthy));
        }
        for falsy in ["", "0", "false", "no", "FALSE", "off"] {
            assert!(!parse_require_vvl_value(falsy));
        }
        assert!(parse_vk_instance_layers_has_vvl(
            "VK_LAYER_KHRONOS_validation"
        ));
        assert!(parse_vk_instance_layers_has_vvl(
            "VK_LAYER_OTHER:VK_LAYER_KHRONOS_validation"
        ));
        assert!(!parse_vk_instance_layers_has_vvl("VK_LAYER_MESA_overlay"));
        assert!(!parse_vk_instance_layers_has_vvl(""));
    }

    #[test]
    fn vvl_log_tracks_cleanliness_states() {
        let mut log = VvlLog::default();
        assert!(log.is_clean());
        assert!(log.is_strictly_clean());

        log.warnings.push("warn".to_owned());
        assert!(log.is_clean());
        assert!(!log.is_strictly_clean());

        log.errors.push("err".to_owned());
        assert!(!log.is_clean());
        assert!(!log.is_strictly_clean());
    }

    #[test]
    fn lavapipe_vvl_sync2_startup_submit_and_clean_teardown() {
        let Some(harness) =
            VvlLavapipeHarness::try_new(VvlHarnessConfig::new("vvl_test_support_self_test"))
        else {
            return;
        };

        assert!(!harness.device_name().is_empty());
        assert_ne!(harness.command_pool(), ash::vk::CommandPool::null());
        let _ctx = harness.device_context();

        if vvl_is_strictly_required() {
            assert!(harness.validation_enabled());
            assert!(harness.sync_validation_enabled());
        }

        harness
            .submit_one_time(|_cmd| Ok(()))
            .expect("empty one-time command buffer submit must succeed");
        harness.assert_zero_vvl_errors("empty command buffer submit");

        assert!(harness.take_errors().is_empty());
        let _warnings = harness.take_warnings();

        let (errors, _warnings) = harness.destroy_device_and_assert_clean();
        assert_eq!(errors, 0);
    }

    #[test]
    fn lavapipe_vvl_optional_features_startup_and_clean_teardown() {
        let cfg = VvlHarnessConfig::new("vvl_test_support_optional_features")
            .with_image_cube_array(true)
            .with_draw_indirect_count(true)
            .with_sampler_anisotropy(true);
        let Some(harness) = VvlLavapipeHarness::try_new(cfg) else {
            return;
        };

        assert!(!harness.device_name().is_empty());
        harness
            .submit_one_time(|_cmd| Ok(()))
            .expect("optional-features one-time command buffer submit must succeed");
        let (errors, _warnings) = harness.destroy_device_and_assert_clean();
        assert_eq!(errors, 0);
    }
}
