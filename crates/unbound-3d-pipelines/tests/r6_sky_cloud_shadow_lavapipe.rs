use std::ffi::{CStr, c_void};
use std::mem::size_of;
use std::sync::{Arc, Mutex};

use ash::vk;
use unbound_3d_pipelines::passes::sky_atmosphere::{
    SkyAtmosphereConfig, SkyAtmospherePart, evaluate_sky_coupling, evaluate_sky_transmittance,
};
use unbound_3d_pipelines::passes::volumetric_cloud::{
    VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE, VolumetricCloudAtmosphereInput, VolumetricCloudConfig,
    VolumetricCloudNoiseResources, VolumetricCloudPart, VolumetricCloudShadowBindlessHandles,
    VolumetricCloudShadowConfig, VolumetricCloudShadowProjection,
    VolumetricCloudShadowPushConstants,
};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageDesc, cmd_transition_image, create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessPoolConfig, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, DeviceContext, ImageBarrierDesc, StrategyFramePlan, VulkanBindlessPool,
    required_bindless_vulkan12_features, validate_bindless_vulkan12_features,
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

struct CloudShadowVulkanHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    shadow_pipeline: vk::Pipeline,
    shadow_layout: vk::PipelineLayout,
    shadow_shader: vk::ShaderModule,
    destroyed: bool,
}

impl CloudShadowVulkanHarness {
    fn try_new() -> Option<(Self, VulkanBindlessPool)> {
        let env_gpu = gpu_test_env_requested();
        let force_cpu = env_gpu
            .as_deref()
            .map(|v| v.eq_ignore_ascii_case("cpu") || v.eq_ignore_ascii_case("lavapipe"))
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
            .application_name(c"unbound-3d-r6-sky-cloud-shadow-lavapipe")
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

        let shadow_shader = create_shader_module(
            &ctx.device,
            bytemuck::cast_slice(VolumetricCloudPart::shadow_shader_spirv()),
        )
        .expect("create cloud shadow shader module");
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<VolumetricCloudShadowPushConstants>() as u32);
        let set_layout = bindless.descriptor_set_layout();
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(core::slice::from_ref(&set_layout))
            .push_constant_ranges(core::slice::from_ref(&push_range));
        // SAFETY: Device, descriptor set layout, and push constant range are valid.
        let shadow_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
            .expect("create cloud shadow pipeline layout");
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shadow_shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(shadow_layout);
        // SAFETY: Compute pipeline create info is valid.
        let shadow_pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        }
        .expect("create cloud shadow compute pipeline")[0];

        Some((
            Self {
                _entry: entry,
                instance,
                debug_utils,
                debug_messenger,
                vvl_log,
                ctx,
                command_pool,
                shadow_pipeline,
                shadow_layout,
                shadow_shader,
                destroyed: false,
            },
            bindless,
        ))
    }

    fn dispatch_shadow(
        &self,
        pool: &VulkanBindlessPool,
        out_image: vk::Image,
        out_old_layout: vk::ImageLayout,
        pc: &VolumetricCloudShadowPushConstants,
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
                    self.shadow_pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.shadow_layout,
                    0,
                    core::slice::from_ref(&descriptor_set),
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.shadow_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(pc),
                );
                self.ctx.device.cmd_dispatch(
                    cmd,
                    pc.shadow_width
                        .div_ceil(VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE[0]),
                    pc.shadow_height
                        .div_ceil(VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE[1]),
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
        .expect("submit volumetric cloud shadow");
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
            self.ctx.device.destroy_pipeline(self.shadow_pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.shadow_layout, None);
            self.ctx
                .device
                .destroy_shader_module(self.shadow_shader, None);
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

#[test]
fn sky_coupling_and_shadow_projection_contract_consistent() {
    let noon_cfg = SkyAtmosphereConfig::noon();
    let sunset_cfg = SkyAtmosphereConfig::sunset();
    let noon_part = SkyAtmospherePart::new(noon_cfg.clone()).expect("valid noon sky config");
    let sunset_part = SkyAtmospherePart::new(sunset_cfg.clone()).expect("valid sunset sky config");

    let noon_coupling = noon_part.coupling_params();
    let sunset_coupling = sunset_part.coupling_params();
    assert_eq!(noon_coupling, evaluate_sky_coupling(&noon_cfg));
    assert_eq!(sunset_coupling, evaluate_sky_coupling(&sunset_cfg));
    assert_eq!(
        noon_coupling.sun_transmittance,
        evaluate_sky_transmittance(noon_coupling.sun_direction)
    );
    assert!(noon_coupling.sun_transmittance[2] > sunset_coupling.sun_transmittance[2]);
    assert!(sunset_coupling.sun_transmittance[0] > sunset_coupling.sun_transmittance[2]);

    let cloud_atmo = VolumetricCloudAtmosphereInput::from_sky_coupling(&noon_coupling);
    assert!(cloud_atmo.validate().is_ok());
    for c in 0..3 {
        assert!((cloud_atmo.sun_direction[c] - noon_coupling.sun_direction[c]).abs() < 1e-5);
    }
    assert!((cloud_atmo.sun_intensity - noon_cfg.sun_intensity * noon_cfg.exposure).abs() < 1e-3);

    let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
    let anchor = [120.0_f32, 0.0, -80.0];
    let proj = VolumetricCloudShadowProjection::from_anchor_and_sun(
        anchor,
        noon_coupling.sun_direction,
        &shadow_cfg,
    )
    .expect("valid cloud shadow projection");
    let uv_anchor = proj.project_world_to_uv(anchor);
    assert!((uv_anchor[0] - 0.5).abs() < 1e-4);
    assert!((uv_anchor[1] - 0.5).abs() < 1e-4);

    let shifted_along_sun = [
        anchor[0] + proj.sun_dir_and_min_transmittance[0] * 1_500.0,
        anchor[1] + proj.sun_dir_and_min_transmittance[1] * 1_500.0,
        anchor[2] + proj.sun_dir_and_min_transmittance[2] * 1_500.0,
    ];
    let uv_shifted = proj.project_world_to_uv(shifted_along_sun);
    assert!((uv_shifted[0] - uv_anchor[0]).abs() < 1e-4);
    assert!((uv_shifted[1] - uv_anchor[1]).abs() < 1e-4);
    assert!((proj.evaluate_edge_fade([0.5, 0.5]) - 1.0).abs() < 1e-5);
    assert!(proj.evaluate_edge_fade([0.0, 0.5]).abs() < 1e-5);
}

#[test]
fn lavapipe_cloud_shadow_map_generation_edge_fade_and_zero_vvl_errors() {
    let Some((harness, mut pool)) = CloudShadowVulkanHarness::try_new() else {
        return;
    };

    let mut noise = VolumetricCloudNoiseResources::generate_on_gpu(
        &harness.ctx,
        harness.command_pool,
        &mut pool,
        42,
    )
    .expect("generate cloud noise on GPU");

    let mut cloud_cfg = VolumetricCloudConfig::lavapipe_ci();
    cloud_cfg.global_coverage = 0.85;
    cloud_cfg.global_density = 0.90;
    let cloud_part = VolumetricCloudPart::new(cloud_cfg).expect("valid cloud config");

    let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
    let res = shadow_cfg.resolution;

    let sky_noon = SkyAtmospherePart::new(SkyAtmosphereConfig::noon()).expect("valid noon sky");
    let noon_coupling = sky_noon.coupling_params();
    let anchor = [0.0_f32, 0.0, 0.0];

    let uniform_noon = cloud_part
        .build_shadow_uniform(&shadow_cfg, anchor, noon_coupling.sun_direction, 0.0)
        .expect("build noon shadow uniform");
    let uniform_buf = pool
        .create_storage_buffer_from_slice(&[uniform_noon])
        .expect("create shadow uniform buffer");

    let mut shadow_image = GpuImage::new(
        &harness.ctx,
        ImageDesc {
            width: res,
            height: res,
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
    .expect("create cloud shadow map image");
    let out_shadow_rw = pool
        .register_external_storage_image_2d(shadow_image.view)
        .expect("register cloud shadow storage image");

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
    let attached = cloud_part
        .attach_shadow_map(
            &mut plan,
            &shadow_cfg,
            anchor,
            noon_coupling.sun_direction,
            VolumetricCloudShadowBindlessHandles {
                uniform_buffer: uniform_buf,
                noise: noise.handles,
                out_shadow_rw,
            },
        )
        .expect("attach cloud shadow map")
        .expect("enabled cloud shadow outputs");
    assert_eq!(attached.shadow_extent, [res, res]);
    assert_eq!(
        attached.dispatch_groups,
        [
            res.div_ceil(VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE[0]),
            res.div_ceil(VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE[1]),
            1,
        ]
    );

    let pc = VolumetricCloudShadowPushConstants {
        uniform_buf_handle: uniform_buf.raw(),
        shape_noise_handle: noise.handles.shape_noise_3d.raw(),
        detail_noise_handle: noise.handles.detail_noise_3d.raw(),
        weather_map_handle: noise.handles.weather_map_2d.raw(),
        out_shadow_rw_handle: out_shadow_rw.raw(),
        repeat_sampler_handle: noise.handles.repeat_sampler.raw(),
        shadow_width: res,
        shadow_height: res,
    };

    harness.dispatch_shadow(&pool, shadow_image.image, vk::ImageLayout::UNDEFINED, &pc);

    let noon_pixels = decode_rgba16f(&harness.readback_image_bytes(
        shadow_image.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::Extent3D {
            width: res,
            height: res,
            depth: 1,
        },
        8,
    ));
    assert_eq!(noon_pixels.len(), (res * res) as usize);

    let mut shadowed_interior_count = 0usize;
    let mut border_checked_count = 0usize;
    for y in 0..res {
        for x in 0..res {
            let p = noon_pixels[(y * res + x) as usize];
            assert!(
                p.iter().all(|v| v.is_finite()),
                "non-finite shadow pixel at ({x}, {y}): {p:?}"
            );
            let transmittance = p[0];
            let optical_depth = p[1];
            let edge_weight = p[2];
            assert!(
                transmittance >= shadow_cfg.min_transmittance - 2e-3 && transmittance <= 1.0 + 2e-3,
                "transmittance out of range at ({x}, {y}): {transmittance}"
            );
            assert!(
                optical_depth >= -1e-4,
                "negative optical depth at ({x}, {y}): {optical_depth}"
            );
            assert!(
                (-1e-3..=1.0 + 1e-3).contains(&edge_weight),
                "edge_weight out of range at ({x}, {y}): {edge_weight}"
            );

            let is_border = x == 0 || y == 0 || x + 1 == res || y + 1 == res;
            if is_border {
                border_checked_count += 1;
                assert!(
                    edge_weight < 0.05,
                    "border edge_weight did not fade at ({x}, {y}): {edge_weight}"
                );
                assert!(
                    transmittance > 0.95,
                    "border transmittance did not fade toward 1.0 at ({x}, {y}): {transmittance}"
                );
            } else if (24..res - 24).contains(&x) && (24..res - 24).contains(&y) {
                assert!(
                    edge_weight > 0.99,
                    "interior edge_weight should be 1.0 at ({x}, {y}): {edge_weight}"
                );
                if transmittance < 0.95 && optical_depth > 0.05 {
                    shadowed_interior_count += 1;
                }
            }
        }
    }
    assert!(border_checked_count > 0);
    assert!(
        shadowed_interior_count > 200,
        "expected substantial shadowed interior pixels, got {shadowed_interior_count}"
    );

    let low_sun_cfg = SkyAtmosphereConfig::from_sun_direction([-0.68, 0.36, 0.64]);
    let low_sun_coupling = evaluate_sky_coupling(&low_sun_cfg);
    let uniform_low_sun = cloud_part
        .build_shadow_uniform(&shadow_cfg, anchor, low_sun_coupling.sun_direction, 0.0)
        .expect("build low-sun shadow uniform");
    pool.update_storage_buffer(uniform_buf, bytemuck::bytes_of(&uniform_low_sun))
        .expect("update shadow uniform buffer");

    harness.dispatch_shadow(
        &pool,
        shadow_image.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        &pc,
    );
    let low_sun_pixels = decode_rgba16f(&harness.readback_image_bytes(
        shadow_image.image,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::Extent3D {
            width: res,
            height: res,
            depth: 1,
        },
        8,
    ));

    let mut diff_sum = 0.0_f64;
    let mut interior_samples = 0usize;
    for y in 24..(res - 24) {
        for x in 24..(res - 24) {
            let idx = (y * res + x) as usize;
            assert!(low_sun_pixels[idx].iter().all(|v| v.is_finite()));
            diff_sum += f64::from((noon_pixels[idx][0] - low_sun_pixels[idx][0]).abs());
            interior_samples += 1;
        }
    }
    let mean_diff = diff_sum / (interior_samples as f64);
    assert!(
        mean_diff > 1e-3,
        "expected sun angle shift to move cloud shadow projection, mean_diff={mean_diff}"
    );

    let _ = pool.unregister_storage_image_2d(out_shadow_rw);
    let _ = pool.destroy_storage_buffer(uniform_buf);
    shadow_image.destroy(&harness.ctx.device);
    noise.destroy(&harness.ctx, &mut pool);

    harness.assert_zero_vvl_errors();
    harness.destroy(pool);
}
