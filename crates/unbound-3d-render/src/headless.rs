use std::ffi::CStr;

use ash::vk;

use crate::bindless::{required_bindless_vulkan12_features, validate_bindless_vulkan12_features};
use crate::error::{RenderError, RenderResult};
use crate::vk_helpers::{DeviceContext, submit_one_time};

pub struct HeadlessDevice {
    _entry: ash::Entry,
    instance: ash::Instance,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    device_name: String,
}

impl HeadlessDevice {
    pub fn new() -> RenderResult<Self> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|err| RenderError::VulkanLoad(err.to_string()))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-headless")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"unbound-3d")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None)? };

        let force_cpu = std::env::var("UNBOUND_TEST_GPU")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);

        let (physical_device, queue_family, device_name) =
            match select_physical_device(&instance, force_cpu) {
                Ok(found) => found,
                Err(err) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(err);
                }
            };

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);

        let mut supported_vk11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut supported_vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported_features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut supported_vk11)
            .push_next(&mut supported_vk13);
        unsafe {
            instance.get_physical_device_features2(physical_device, &mut supported_features2);
        }
        let supported_features = supported_features2.features;
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .fill_mode_non_solid(supported_features.fill_mode_non_solid == vk::TRUE)
            .large_points(supported_features.large_points == vk::TRUE)
            .sampler_anisotropy(supported_features.sampler_anisotropy == vk::TRUE);

        let mut vk11_features = vk::PhysicalDeviceVulkan11Features::default()
            .shader_draw_parameters(supported_vk11.shader_draw_parameters == vk::TRUE);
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

        let device = match unsafe { instance.create_device(physical_device, &device_info, None) } {
            Ok(dev) => dev,
            Err(err) => {
                unsafe { instance.destroy_instance(None) };
                return Err(err.into());
            }
        };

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
        .with_sampler_anisotropy_enabled(supported_features.sampler_anisotropy == vk::TRUE);

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };

        Ok(Self {
            _entry: entry,
            instance,
            ctx,
            command_pool,
            device_name,
        })
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    #[must_use]
    pub const fn device_context(&self) -> &DeviceContext {
        &self.ctx
    }

    #[must_use]
    pub const fn command_pool(&self) -> vk::CommandPool {
        self.command_pool
    }

    pub fn submit_one_time<F>(&self, record: F) -> RenderResult<()>
    where
        F: FnOnce(vk::CommandBuffer) -> RenderResult<()>,
    {
        submit_one_time(&self.ctx, self.command_pool, record)
    }
}

impl Drop for HeadlessDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn select_physical_device(
    instance: &ash::Instance,
    force_cpu: bool,
) -> RenderResult<(vk::PhysicalDevice, u32, String)> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    if devices.is_empty() {
        return Err(RenderError::NoSuitableDevice(
            "no Vulkan physical devices found".to_owned(),
        ));
    }

    let mut best: Option<(i32, vk::PhysicalDevice, u32, String)> = None;
    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk12)
            .push_next(&mut vk13);
        unsafe { instance.get_physical_device_features2(pd, &mut features2) };
        if vk13.dynamic_rendering == vk::FALSE
            || vk13.synchronization2 == vk::FALSE
            || validate_bindless_vulkan12_features(&vk12).is_err()
        {
            continue;
        }

        let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some(family_idx) = queues
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        else {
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
            best = Some((score, pd, family_idx as u32, name));
        }
    }

    best.map(|(_, pd, q, name)| (pd, q, name)).ok_or_else(|| {
        RenderError::NoSuitableDevice(if force_cpu {
            "no Vulkan 1.3 Bindless CPU device (Lavapipe) available for UNBOUND_TEST_GPU=cpu"
                .to_owned()
        } else {
            "no Vulkan 1.3 device with dynamic_rendering, synchronization2, and Bindless Descriptor Indexing"
                .to_owned()
        })
    })
}
