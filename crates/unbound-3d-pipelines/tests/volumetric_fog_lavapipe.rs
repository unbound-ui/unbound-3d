use std::ffi::{CStr, c_void};
use std::mem::{offset_of, size_of};
use std::sync::Mutex;

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::{
    CameraProjection, CameraState, GpuDirectionalLight, GpuLightBuffer, GpuPointLight,
    HeightFogConfig,
};
use unbound_3d_pipelines::CsmShadowUniform;
use unbound_3d_pipelines::passes::{
    FogMode, HeightFogUniform, VOLUMETRIC_FOG_FLAG_DISTANT_HEIGHT_FOG, VOLUMETRIC_FOG_FLAG_ENABLED,
    VOLUMETRIC_FOG_FLAG_USE_CSM, VOLUMETRIC_FOG_INVALID_HANDLE, VOLUMETRIC_FOG_NOISE_BYTES,
    VolumetricFogCompositePushConstants, VolumetricFogConfig, VolumetricFogDispatchPC,
    VolumetricFogInjectPushConstants, VolumetricFogInputs, VolumetricFogIntegratePushConstants,
    VolumetricFogPart, VolumetricFogTier, VolumetricFogUniform, apply_volumetric_fog_additive_cpu,
    apply_volumetric_fog_cpu, apply_volumetric_fog_forward_cpu,
    apply_volumetric_fog_premultiplied_cpu, apply_volumetric_fog_stylized_cpu,
    eval_distant_height_fog_for_mode_cpu, eval_sky_horizon_fog_for_mode_cpu,
    volumetric_fog_depth_to_slice_index_cpu, volumetric_fog_depth_to_slice_w_cpu,
    volumetric_fog_halton_3d_cpu, volumetric_fog_integrate_slice_cpu,
    volumetric_fog_slice_index_to_depth_cpu, volumetric_fog_slice_w_to_depth_cpu,
};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessSamplerDesc, CAMERA_HISTORY_VALID, CameraUniform, CanvasDesc,
    CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage, DeviceContext,
    HistoryResetReason, StrategyFramePlan, VulkanBindlessPool,
    math::{camera_view_and_proj, viewport_aspect},
    query_bindless_support, required_bindless_vulkan12_features,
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
        // SAFETY: user_data points to the pinned ValidationCapture owned by VolumetricFogVulkanHarness.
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

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

fn create_compute_pipeline(
    device: &ash::Device,
    set0_layout: vk::DescriptorSetLayout,
    push_constant_size: u32,
    spirv: &[u32],
) -> (vk::ShaderModule, vk::PipelineLayout, vk::Pipeline) {
    let module_info = vk::ShaderModuleCreateInfo::default().code(spirv);
    // SAFETY: spirv is valid SPIR-V words and device is valid.
    let module = unsafe { device.create_shader_module(&module_info, None) }
        .expect("create compute shader module");
    let pc_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size);
    let layouts = [set0_layout];
    let pc_ranges = [pc_range];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&layouts)
        .push_constant_ranges(&pc_ranges);
    // SAFETY: set0_layout and pc_ranges are valid for create_pipeline_layout.
    let pipe_layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .expect("create compute pipeline layout");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipe_layout);
    // SAFETY: pipe_info references valid shader module and pipeline layout.
    let pipelines =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None) }
            .expect("create compute pipeline");
    (module, pipe_layout, pipelines[0])
}

struct VolumetricFogVulkanHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    validation_capture: Box<ValidationCapture>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    inject_module: vk::ShaderModule,
    inject_layout: vk::PipelineLayout,
    inject_pipeline: vk::Pipeline,
    integrate_module: vk::ShaderModule,
    integrate_layout: vk::PipelineLayout,
    integrate_pipeline: vk::Pipeline,
    destroyed: bool,
}

impl VolumetricFogVulkanHarness {
    fn try_new() -> Option<(Self, VulkanBindlessPool)> {
        let env_gpu = gpu_test_env_requested();
        let force_cpu = env_gpu
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("cpu"));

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
            .application_name(c"unbound-3d-volumetric-fog-lavapipe")
            .api_version(vk::API_VERSION_1_3);
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&enabled_layers)
            .enabled_extension_names(&enabled_exts);

        // SAFETY: InstanceCreateInfo pointers remain valid for create_instance.
        let instance = match unsafe { entry.create_instance(&instance_info, None) } {
            Ok(inst) => inst,
            Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) if env_gpu.is_none() => {
                eprintln!("[skip] Vulkan ICD unavailable (ERROR_INCOMPATIBLE_DRIVER)");
                return None;
            }
            Err(err) => panic!("failed to create Vulkan 1.3 instance: {err:?}"),
        };

        let validation_capture = Box::new(ValidationCapture {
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
                .user_data(
                    (&*validation_capture as *const ValidationCapture)
                        .cast_mut()
                        .cast(),
                );
            // SAFETY: messenger_info and validation_capture outlive the debug messenger.
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .expect("create debug utils messenger");
            Some((loader, messenger))
        } else {
            None
        };

        // SAFETY: instance is validly created.
        let devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(d) => d,
            Err(err) if env_gpu.is_none() => {
                eprintln!("[skip] failed to enumerate Vulkan devices: {err:?}");
                if let Some((loader, messenger)) = debug_utils {
                    // SAFETY: messenger belongs to instance.
                    unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
                }
                // SAFETY: instance is no longer used.
                unsafe { instance.destroy_instance(None) };
                return None;
            }
            Err(err) => panic!("enumerate physical devices failed: {err:?}"),
        };

        let selected = devices
            .into_iter()
            .filter_map(|pd| {
                // SAFETY: pd is a valid physical device from instance.
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if props.api_version < vk::API_VERSION_1_3 {
                    return None;
                }
                if force_cpu && props.device_type != vk::PhysicalDeviceType::CPU {
                    return None;
                }
                let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
                let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
                let mut features2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut vk12)
                    .push_next(&mut vk13);
                // SAFETY: pd is a valid physical device.
                unsafe { instance.get_physical_device_features2(pd, &mut features2) };
                if vk13.dynamic_rendering == vk::FALSE
                    || vk13.synchronization2 == vk::FALSE
                    || validate_bindless_vulkan12_features(&vk12).is_err()
                {
                    return None;
                }
                // SAFETY: pd is a valid physical device.
                let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
                let family = queues.iter().position(|q| {
                    q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })?;
                let score = match props.device_type {
                    vk::PhysicalDeviceType::CPU if force_cpu => 100,
                    vk::PhysicalDeviceType::DISCRETE_GPU => 90,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 80,
                    vk::PhysicalDeviceType::CPU => 50,
                    _ => 10,
                };
                Some((score, pd, family as u32))
            })
            .max_by_key(|(score, _, _)| *score);

        let Some((_, physical_device, queue_family_index)) = selected else {
            if env_gpu.is_some() {
                panic!("no Vulkan 1.3 Bindless-capable physical device found for UNBOUND_TEST_GPU");
            }
            eprintln!("[skip] no Vulkan 1.3 Bindless-capable physical device found");
            if let Some((loader, messenger)) = debug_utils {
                // SAFETY: messenger belongs to instance.
                unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
            }
            // SAFETY: instance is no longer used.
            unsafe { instance.destroy_instance(None) };
            return None;
        };

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);
        let mut vk12_req = required_bindless_vulkan12_features();
        let mut vk13_req = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk12_req)
            .push_next(&mut vk13_req);
        let queue_infos = [queue_info];
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .push_next(&mut features2);

        // SAFETY: instance and physical_device are valid.
        let caps = unsafe { query_bindless_support(&instance, physical_device) }
            .expect("query bindless support");
        assert!(caps.supported);
        // SAFETY: physical_device and device_info are valid.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .expect("create Vulkan 1.3 logical device");
        // SAFETY: queue_family_index was validated above.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        // SAFETY: instance, physical_device, device, and queue are valid and belong together.
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device.clone(),
                queue,
                queue_family_index,
            )
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: device and pool_info are valid.
        let command_pool =
            unsafe { device.create_command_pool(&pool_info, None) }.expect("create command pool");

        let (pool_cfg, _) = BindlessPoolConfig::standard()
            .clamp_to_capabilities(&caps)
            .expect("clamp bindless config");
        let pool = VulkanBindlessPool::new(ctx.clone(), pool_cfg).expect("create bindless pool");

        let (inject_module, inject_layout, inject_pipeline) = create_compute_pipeline(
            &device,
            pool.descriptor_set_layout(),
            size_of::<VolumetricFogInjectPushConstants>() as u32,
            VolumetricFogPart::inject_shader_spirv(),
        );
        let (integrate_module, integrate_layout, integrate_pipeline) = create_compute_pipeline(
            &device,
            pool.descriptor_set_layout(),
            size_of::<VolumetricFogIntegratePushConstants>() as u32,
            VolumetricFogPart::integrate_shader_spirv(),
        );

        let harness = Self {
            _entry: entry,
            instance,
            debug_utils,
            validation_capture,
            ctx,
            command_pool,
            inject_module,
            inject_layout,
            inject_pipeline,
            integrate_module,
            integrate_layout,
            integrate_pipeline,
            destroyed: false,
        };
        Some((harness, pool))
    }

    fn assert_zero_validation_errors(&self) {
        let errors = self
            .validation_capture
            .errors
            .lock()
            .expect("lock validation errors");
        assert!(
            errors.is_empty(),
            "expected 0 VVL errors, got {}:\n{}",
            errors.len(),
            errors.join("\n---\n")
        );
    }

    fn destroy(&mut self, mut pool: VulkanBindlessPool) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        // SAFETY: Waiting for device idle before destroying owned Vulkan resources.
        let _ = unsafe { self.ctx.device.device_wait_idle() };
        pool.destroy();
        // SAFETY: Pipelines, layouts, shader modules, and command pool are owned by this harness.
        unsafe {
            self.ctx.device.destroy_pipeline(self.inject_pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.inject_layout, None);
            self.ctx
                .device
                .destroy_shader_module(self.inject_module, None);
            self.ctx
                .device
                .destroy_pipeline(self.integrate_pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.integrate_layout, None);
            self.ctx
                .device
                .destroy_shader_module(self.integrate_module, None);
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
        }
        if let Some((loader, messenger)) = self.debug_utils.take() {
            // SAFETY: messenger belongs to instance.
            unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
        }
        // SAFETY: instance is no longer used.
        unsafe { self.instance.destroy_instance(None) };
    }
}

fn readback_volume_3d(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    image: &GpuImage,
    dims: [u32; 3],
) -> Vec<[f32; 4]> {
    let voxel_count = (dims[0] as usize) * (dims[1] as usize) * (dims[2] as usize);
    let byte_len = (voxel_count * 8) as vk::DeviceSize;
    let mut staging = GpuBuffer::new(
        ctx,
        byte_len,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback staging buffer");

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: dims[0],
                height: dims[1],
                depth: dims[2],
            });
        // SAFETY: image is in TRANSFER_SRC_OPTIMAL and staging buffer has sufficient capacity.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                image.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging.buffer,
                &[region],
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("readback 3d volume");

    let raw = staging
        .read_bytes(&ctx.device, byte_len as usize)
        .expect("read staging bytes");
    staging.destroy(&ctx.device);

    let mut out = Vec::with_capacity(voxel_count);
    for chunk in raw.as_chunks::<8>().0 {
        let r = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let g = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
        let b = f16_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
        let a = f16_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
        out.push([r, g, b, a]);
    }
    out
}

fn build_camera_uniform(
    camera: &CameraState,
    width: u32,
    height: u32,
    frame_index: u32,
    history_valid: bool,
) -> CameraUniform {
    let aspect = viewport_aspect(width as f32, height as f32);
    let (view_arr, proj_arr) = camera_view_and_proj(camera, aspect);
    let view = Mat4::from_cols_array_2d(&view_arr);
    let proj = Mat4::from_cols_array_2d(&proj_arr);
    let view_proj = proj * view;
    let inv_view_proj = view_proj.inverse();
    CameraUniform {
        view_proj: view_proj.to_cols_array_2d(),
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
        unjittered_view_proj: view_proj.to_cols_array_2d(),
        prev_view_proj: view_proj.to_cols_array_2d(),
        jitter_offset: [0.0, 0.0],
        prev_jitter_offset: [0.0, 0.0],
        frame_index,
        history_flags: if history_valid {
            CAMERA_HISTORY_VALID
        } else {
            0
        },
        _pad_history: [0, 0],
    }
}

#[test]
fn layout_and_budget_exact() {
    assert_eq!(size_of::<VolumetricFogUniform>(), 64);
    assert_eq!(offset_of!(VolumetricFogUniform, grid_dims_and_inv_depth), 0);
    assert_eq!(offset_of!(VolumetricFogUniform, depth_params), 16);
    assert_eq!(offset_of!(VolumetricFogUniform, handle_and_flags), 32);
    assert_eq!(offset_of!(VolumetricFogUniform, blend_params), 48);

    assert_eq!(size_of::<VolumetricFogDispatchPC>(), 32);
    assert_eq!(size_of::<VolumetricFogInjectPushConstants>(), 80);
    assert_eq!(size_of::<VolumetricFogIntegratePushConstants>(), 32);
    assert_eq!(size_of::<VolumetricFogCompositePushConstants>(), 48);
    assert_eq!(VOLUMETRIC_FOG_NOISE_BYTES, 262_144);

    assert_eq!(VolumetricFogTier::LavapipeCi.grid_dims(), [64, 36, 32]);
    assert_eq!(
        VolumetricFogTier::LavapipeCi.total_volume_bytes(),
        1_769_472
    );
    assert_eq!(
        VolumetricFogTier::LavapipeCi.inject_dispatch_groups(),
        [8, 5, 8]
    );
    assert_eq!(
        VolumetricFogTier::LavapipeCi.integrate_dispatch_groups(),
        [8, 5, 1]
    );
    assert_eq!(VolumetricFogTier::LavapipeCi.max_local_lights(), 8);

    assert_eq!(VolumetricFogTier::Preview.grid_dims(), [96, 54, 48]);
    assert_eq!(VolumetricFogTier::Preview.total_volume_bytes(), 5_971_968);
    assert_eq!(
        VolumetricFogTier::Preview.inject_dispatch_groups(),
        [12, 7, 12]
    );
    assert_eq!(
        VolumetricFogTier::Preview.integrate_dispatch_groups(),
        [12, 7, 1]
    );
    assert_eq!(VolumetricFogTier::Preview.max_local_lights(), 12);

    assert_eq!(VolumetricFogTier::Studio.grid_dims(), [160, 90, 64]);
    assert_eq!(VolumetricFogTier::Studio.total_volume_bytes(), 22_118_400);
    assert_eq!(
        VolumetricFogTier::Studio.inject_dispatch_groups(),
        [20, 12, 16]
    );
    assert_eq!(
        VolumetricFogTier::Studio.integrate_dispatch_groups(),
        [20, 12, 1]
    );
    assert_eq!(VolumetricFogTier::Studio.max_local_lights(), 24);

    assert_eq!(VolumetricFogTier::Ultra.grid_dims(), [240, 135, 128]);
    assert_eq!(VolumetricFogTier::Ultra.total_volume_bytes(), 99_532_800);
    assert_eq!(
        VolumetricFogTier::Ultra.inject_dispatch_groups(),
        [30, 17, 32]
    );
    assert_eq!(
        VolumetricFogTier::Ultra.integrate_dispatch_groups(),
        [30, 17, 1]
    );
    assert_eq!(VolumetricFogTier::Ultra.max_local_lights(), 48);

    let part = VolumetricFogPart::new(VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi))
        .expect("valid volumetric fog config");
    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "final_output".to_owned(),
        dimension: CanvasDimension::D2,
        format: CanvasFormat::Rgba16Float,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        lifetime: CanvasLifetime::Transient,
    });
    let scene_hdr = plan.add_canvas(CanvasDesc {
        name: "scene_hdr".to_owned(),
        dimension: CanvasDimension::D2,
        format: CanvasFormat::Rgba16Float,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        lifetime: CanvasLifetime::Transient,
    });
    let scene_depth = plan.add_canvas(CanvasDesc {
        name: "scene_depth".to_owned(),
        dimension: CanvasDimension::D2,
        format: CanvasFormat::D32Float,
        extent: CanvasExtent::FULL_VIEWPORT,
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        lifetime: CanvasLifetime::Transient,
    });
    let outputs = part
        .attach(
            &mut plan,
            VolumetricFogInputs {
                scene_hdr,
                scene_depth,
                inject_push_constants: VolumetricFogInjectPushConstants {
                    dispatch: VolumetricFogDispatchPC::build(
                        VolumetricFogTier::LavapipeCi,
                        0,
                        HistoryResetReason::FIRST_FRAME,
                        1.0 / 60.0,
                    ),
                    buf_handles: [VOLUMETRIC_FOG_INVALID_HANDLE; 4],
                    aux_handles: [VOLUMETRIC_FOG_INVALID_HANDLE; 4],
                    extra_handles: [VOLUMETRIC_FOG_INVALID_HANDLE; 4],
                },
                integrate_push_constants: VolumetricFogIntegratePushConstants {
                    fog_ubo_buf: VOLUMETRIC_FOG_INVALID_HANDLE,
                    src_rw3d_handle: VOLUMETRIC_FOG_INVALID_HANDLE,
                    dst_rw3d_handle: VOLUMETRIC_FOG_INVALID_HANDLE,
                    flags: 0,
                    grid_w: 64,
                    grid_h: 36,
                    grid_d: 32,
                    _pad0: 0,
                },
                composite_push_constants: VolumetricFogCompositePushConstants {
                    tex_handles: [VOLUMETRIC_FOG_INVALID_HANDLE; 4],
                    buf_handles: [VOLUMETRIC_FOG_INVALID_HANDLE; 4],
                    tint_and_floor: [1.0, 1.0, 1.0, 0.0],
                },
            },
            HistoryResetReason::FIRST_FRAME,
            0,
            1.0 / 60.0,
        )
        .expect("attach volumetric fog part")
        .expect("volumetric fog enabled");

    assert_eq!(outputs.grid_dims, [64, 36, 32]);
    assert_eq!(outputs.inject_dispatch_groups, [8, 5, 8]);
    assert_eq!(outputs.integrate_dispatch_groups, [8, 5, 1]);
    assert_eq!(plan.passes.len(), 3);
}

#[test]
fn slice_roundtrip_and_monotonicity() {
    let nears = [0.1_f32, 0.25, 0.5, 1.0];
    let fars = [64.0_f32, 120.0, 256.0];
    let depths = [32_u32, 48, 64, 128];

    let mut max_err = 0.0_f32;
    for &z_near in &nears {
        for &z_far in &fars {
            for &d in &depths {
                let mut prev_dz = 0.0_f32;
                for k in 0..d {
                    let z0 = volumetric_fog_slice_index_to_depth_cpu(k as f32, z_near, z_far, d);
                    let z1 =
                        volumetric_fog_slice_index_to_depth_cpu((k + 1) as f32, z_near, z_far, d);
                    let dz = z1 - z0;
                    assert!(dz > prev_dz, "slice thickness must strictly increase");
                    prev_dz = dz;

                    let z_mid =
                        volumetric_fog_slice_index_to_depth_cpu(k as f32 + 0.5, z_near, z_far, d);
                    let k_back = volumetric_fog_depth_to_slice_index_cpu(z_mid, z_near, z_far, d);
                    let err = (k_back - (k as f32 + 0.5)).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    assert!(
                        err < 1e-5,
                        "round-trip error {err} >= 1e-5 for near={z_near}, far={z_far}, D={d}, k={k}"
                    );
                }
                let w0 = volumetric_fog_depth_to_slice_w_cpu(z_near, z_near, z_far);
                let w1 = volumetric_fog_depth_to_slice_w_cpu(z_far, z_near, z_far);
                assert!((w0 - 0.0).abs() < 1e-6);
                assert!((w1 - 1.0).abs() < 1e-6);
                assert!(
                    (volumetric_fog_slice_w_to_depth_cpu(0.0, z_near, z_far) - z_near).abs() < 1e-5
                );
                assert!(
                    (volumetric_fog_slice_w_to_depth_cpu(1.0, z_near, z_far) - z_far).abs() < 1e-4
                );
            }
        }
    }
    assert!(max_err < 1e-5, "max roundtrip error {max_err}");
}

#[test]
fn double_fog_cancellation_boundary() {
    let fog_far = 64.0_f32;
    let mode = FogMode::VolumetricWithDistantHeightFog { fog_far };
    let base_hf = HeightFogConfig {
        enabled: true,
        fog_color: [0.5, 0.6, 0.75],
        density: 0.02,
        height_falloff: 0.0,
        base_height: 0.0,
        start_distance: 2.0,
        max_opacity: 1.0,
        inscattering_color: [0.8, 0.7, 0.6],
        inscattering_exponent: 8.0,
        sky_horizon_blend: 0.8,
        ..HeightFogConfig::default()
    };

    assert_eq!(
        mode.effective_distant_start(base_hf.start_distance),
        Some(fog_far)
    );
    assert_eq!(FogMode::VolumetricOnly.effective_distant_start(2.0), None);
    assert_eq!(
        FogMode::AnalyticOnly.effective_distant_start(2.0),
        Some(2.0)
    );

    let cam_pos = [0.0_f32, 2.0, 0.0];
    let sun_dir = [0.0_f32, 1.0, 0.0];
    for d in [1.0_f32, 16.0, 32.0, 63.99, 64.0] {
        let eval =
            eval_distant_height_fog_for_mode_cpu(mode, [0.0, 2.0, -d], cam_pos, sun_dir, &base_hf);
        assert_eq!(
            eval.fog_factor, 0.0,
            "analytic height fog must contribute strictly 0.0 inside d={d} <= fog_far"
        );
    }

    let sigma_t = base_hf.density;
    let t_vol_at = |dist: f32| -> f32 {
        let clamped = dist.min(fog_far);
        (-(sigma_t * clamped)).exp()
    };
    let t_total_at = |dist: f32| -> f32 {
        let t_near = t_vol_at(dist);
        if dist <= fog_far {
            t_near
        } else {
            let distant = eval_distant_height_fog_for_mode_cpu(
                mode,
                [0.0, 2.0, -dist],
                cam_pos,
                sun_dir,
                &base_hf,
            );
            t_near * (1.0 - distant.fog_factor)
        }
    };

    let eps = 1e-4_f32;
    let t_before = t_total_at(fog_far - eps);
    let t_after = t_total_at(fog_far + eps);
    assert!(
        (t_after - t_before).abs() < 1e-4,
        "boundary jump too large: before={t_before}, after={t_after}"
    );

    let mut prev_t = 1.0_f32;
    for step in 1..=200 {
        let dist = step as f32;
        let t = t_total_at(dist);
        assert!(
            t <= prev_t + 1e-6,
            "total transmittance must be monotonically non-increasing at dist={dist}: {t} > {prev_t}"
        );
        prev_t = t;
    }

    let sky =
        eval_sky_horizon_fog_for_mode_cpu(mode, [0.0, 0.02, -1.0], cam_pos, sun_dir, &base_hf);
    assert!(sky.fog_factor > 0.0, "sky horizon fog should remain active");
    let sky_vol = [0.1_f32, 0.1, 0.1, t_vol_at(fog_far)];
    let sky_combined = apply_volumetric_fog_cpu([0.2, 0.3, 0.5], sky_vol);
    assert!(sky_combined.iter().all(|v| v.is_finite()));
}

#[test]
fn three_blend_helpers_smoke() {
    let fog = [0.25_f32, 0.15, 0.10, 0.12];
    let scene = [1.0_f32, 0.8, 0.6];

    let opaque = apply_volumetric_fog_cpu(scene, fog);
    assert!((opaque[0] - (1.0 * 0.12 + 0.25)).abs() < 1e-6);

    let transparent_zero_alpha = apply_volumetric_fog_forward_cpu([0.0, 0.0, 0.0, 0.0], fog);
    assert_eq!(transparent_zero_alpha, [0.0, 0.0, 0.0, 0.0]);

    let premul_half = apply_volumetric_fog_premultiplied_cpu([0.5, 0.4, 0.3, 0.5], fog);
    assert!((premul_half[0] - (0.5 * 0.12 + 0.25 * 0.5)).abs() < 1e-6);
    assert!((premul_half[3] - 0.5).abs() < 1e-6);

    let additive = apply_volumetric_fog_additive_cpu([2.0, 1.0, 0.5], fog);
    assert!((additive[0] - 2.0 * 0.12).abs() < 1e-6);
    assert!((additive[1] - 1.0 * 0.12).abs() < 1e-6);
    assert!((additive[2] - 0.5 * 0.12).abs() < 1e-6);

    let stylized = apply_volumetric_fog_stylized_cpu(scene, fog, [1.0, 0.5, 0.5], 0.3);
    assert!(
        stylized[0] >= scene[0] * 0.3 + fog[0] - 1e-5,
        "transmittance_floor = 0.3 must clamp effective transmittance >= 0.3"
    );
    assert!((stylized[1] - (scene[1] * 0.3 + fog[1] * 0.5)).abs() < 1e-5);

    let nan_safe = apply_volumetric_fog_cpu([f32::NAN, f32::INFINITY, -1.0], fog);
    assert!(nan_safe.iter().all(|v| v.is_finite() && *v >= 0.0));

    let slice = volumetric_fog_integrate_slice_cpu([0.0, 0.0, 0.0], 1.0, [0.5, 0.5, 0.5], 0.1, 2.0);
    assert!(slice[3] > 0.0 && slice[3] < 1.0);
    assert!(slice[0] > 0.0 && slice[0].is_finite());
}

#[test]
fn halton_and_first_frame_reset() {
    for f in 0..32_u32 {
        let j = volumetric_fog_halton_3d_cpu(f);
        for c in j {
            assert!((-0.5..=0.5).contains(&c), "halton jitter out of range: {c}");
        }
    }

    let Some((mut harness, mut pool)) = VolumetricFogVulkanHarness::try_new() else {
        return;
    };

    let tier = VolumetricFogTier::LavapipeCi;
    let dims = tier.grid_dims();
    let img_usage = vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let mut hist_prev_img = GpuImage::new_3d(
        &harness.ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        img_usage,
    )
    .expect("create hist_prev 3D image");
    let mut hist_curr_img = GpuImage::new_3d(
        &harness.ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        img_usage,
    )
    .expect("create hist_curr 3D image");
    let mut scatter_img = GpuImage::new_3d(
        &harness.ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        img_usage,
    )
    .expect("create scatter 3D image");

    let hist_prev_tex = pool
        .register_external_texture_3d(hist_prev_img.view)
        .expect("register hist_prev tex3d");
    let hist_curr_rw = pool
        .register_external_storage_image_3d(hist_curr_img.view)
        .expect("register hist_curr rw3d");
    let scatter_rw = pool
        .register_external_storage_image_3d(scatter_img.view)
        .expect("register scatter rw3d");
    let scatter_tex = pool
        .register_external_texture_3d(scatter_img.view)
        .expect("register scatter tex3d");
    let linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("create linear sampler");

    let camera = CameraState {
        position: [0.0, 2.0, 10.0],
        target: [0.0, 2.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 120.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };

    let mut cfg = VolumetricFogConfig::for_tier(tier);
    cfg.use_csm = false;
    cfg.fog_far = 64.0;
    cfg.fog_mode = FogMode::VolumetricOnly;
    let fog_ubo = cfg.build_uniform(
        camera.near,
        scatter_tex.raw(),
        hist_prev_tex.raw(),
        VOLUMETRIC_FOG_INVALID_HANDLE,
    );
    let hf_cfg = HeightFogConfig {
        enabled: true,
        fog_color: [0.6, 0.7, 0.8],
        density: 0.04,
        height_falloff: 0.0,
        base_height: 0.0,
        start_distance: 0.0,
        max_opacity: 1.0,
        inscattering_color: [1.0, 0.9, 0.8],
        inscattering_exponent: 4.0,
        sky_horizon_blend: 0.5,
        ..HeightFogConfig::default()
    };
    let hf_ubo = HeightFogUniform::from_config(&hf_cfg, [0.0, 1.0, 0.0]);
    let mut lights = GpuLightBuffer::empty();
    lights.header.directional_count = 1;
    lights.directional_lights[0] = GpuDirectionalLight {
        dir_intensity: [
            0.0,
            core::f32::consts::FRAC_1_SQRT_2,
            -core::f32::consts::FRAC_1_SQRT_2,
            4.0,
        ],
        color_ambient: [1.0, 0.95, 0.9, 0.2],
    };
    lights.header.point_count = 1;
    lights.point_lights[0] = GpuPointLight {
        pos_radius: [0.0, 2.0, 0.0, 20.0],
        color_intensity: [0.9, 0.5, 0.2, 5.0],
    };

    let cam_first = build_camera_uniform(&camera, 640, 360, 0, false);
    let cam_buf = pool
        .create_storage_buffer_from_slice(&[cam_first])
        .expect("create cam buf");
    let fog_buf = pool
        .create_storage_buffer_from_slice(&[fog_ubo])
        .expect("create fog buf");
    let hf_buf = pool
        .create_storage_buffer_from_slice(&[hf_ubo])
        .expect("create hf buf");
    let light_buf = pool
        .create_storage_buffer_from_slice(&[lights])
        .expect("create light buf");

    let run_pass = |reset: HistoryResetReason, hist_prev_handle: u32, frame_idx: u32| {
        let inject_pc = VolumetricFogInjectPushConstants {
            dispatch: VolumetricFogDispatchPC::build(tier, frame_idx, reset, 1.0 / 60.0),
            buf_handles: [cam_buf.raw(), fog_buf.raw(), hf_buf.raw(), light_buf.raw()],
            aux_handles: [
                VOLUMETRIC_FOG_INVALID_HANDLE,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                linear_sampler.raw(),
                hist_curr_rw.raw(),
            ],
            extra_handles: [
                VOLUMETRIC_FOG_INVALID_HANDLE,
                hist_prev_handle,
                VOLUMETRIC_FOG_INVALID_HANDLE,
                0,
            ],
        };
        let integrate_pc = VolumetricFogIntegratePushConstants {
            fog_ubo_buf: fog_buf.raw(),
            src_rw3d_handle: hist_curr_rw.raw(),
            dst_rw3d_handle: scatter_rw.raw(),
            flags: cfg.flags_bits(),
            grid_w: dims[0],
            grid_h: dims[1],
            grid_d: dims[2],
            _pad0: 0,
        };
        let set0 = pool.descriptor_set();
        let inject_groups = tier.inject_dispatch_groups();
        let integrate_groups = tier.integrate_dispatch_groups();

        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            for img in [hist_prev_img.image, hist_curr_img.image, scatter_img.image] {
                cmd_transition_image(
                    &harness.ctx.device,
                    cmd,
                    ImageBarrierDesc {
                        image: img,
                        aspect: vk::ImageAspectFlags::COLOR,
                        src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                        src_access: vk::AccessFlags2::NONE,
                        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                        dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE
                            | vk::AccessFlags2::SHADER_SAMPLED_READ,
                        old_layout: vk::ImageLayout::UNDEFINED,
                        new_layout: vk::ImageLayout::GENERAL,
                        mip_levels: 1,
                        array_layers: 1,
                    },
                );
            }
            // SAFETY: Pipelines, layouts, descriptor set, and push constants are valid.
            unsafe {
                harness.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    harness.inject_pipeline,
                );
                harness.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    harness.inject_layout,
                    0,
                    &[set0],
                    &[],
                );
                harness.ctx.device.cmd_push_constants(
                    cmd,
                    harness.inject_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&inject_pc),
                );
                harness.ctx.device.cmd_dispatch(
                    cmd,
                    inject_groups[0],
                    inject_groups[1],
                    inject_groups[2],
                );
            }
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: hist_curr_img.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::GENERAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            // SAFETY: Integrate pipeline, descriptor set, and push constants are valid.
            unsafe {
                harness.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    harness.integrate_pipeline,
                );
                harness.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    harness.integrate_layout,
                    0,
                    &[set0],
                    &[],
                );
                harness.ctx.device.cmd_push_constants(
                    cmd,
                    harness.integrate_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&integrate_pc),
                );
                harness.ctx.device.cmd_dispatch(
                    cmd,
                    integrate_groups[0],
                    integrate_groups[1],
                    integrate_groups[2],
                );
            }
            Ok(())
        })
        .expect("submit volumetric fog passes");
    };

    run_pass(HistoryResetReason::FIRST_FRAME, hist_prev_tex.raw(), 0);
    let first_frame = readback_volume_3d(&harness.ctx, harness.command_pool, &scatter_img, dims);

    run_pass(HistoryResetReason::NONE, VOLUMETRIC_FOG_INVALID_HANDLE, 0);
    let reference = readback_volume_3d(&harness.ctx, harness.command_pool, &scatter_img, dims);

    run_pass(HistoryResetReason::CAMERA_CUT, hist_prev_tex.raw(), 0);
    let cut_frame = readback_volume_3d(&harness.ctx, harness.command_pool, &scatter_img, dims);

    let mut max_first_diff = 0.0_f32;
    let mut max_cut_diff = 0.0_f32;
    let mut any_positive_scatter = false;
    for i in 0..first_frame.len() {
        for c in 0..4 {
            assert!(
                first_frame[i][c].is_finite(),
                "NaN/Inf in first frame voxel {i} channel {c}"
            );
            assert!(
                cut_frame[i][c].is_finite(),
                "NaN/Inf in camera cut voxel {i} channel {c}"
            );
            let d1 = (first_frame[i][c] - reference[i][c]).abs();
            let d2 = (cut_frame[i][c] - reference[i][c]).abs();
            if d1 > max_first_diff {
                max_first_diff = d1;
            }
            if d2 > max_cut_diff {
                max_cut_diff = d2;
            }
        }
        if first_frame[i][0] > 1e-4 {
            any_positive_scatter = true;
        }
    }
    assert!(
        any_positive_scatter,
        "expected positive in-scattered radiance"
    );
    assert!(
        max_first_diff < 1e-4,
        "FIRST_FRAME must match single-frame reference (no black flash), max diff = {max_first_diff}"
    );
    assert!(
        max_cut_diff < 1e-4,
        "CAMERA_CUT must match single-frame reference (no ghosting), max diff = {max_cut_diff}"
    );

    harness.assert_zero_validation_errors();
    hist_prev_img.destroy(&harness.ctx.device);
    hist_curr_img.destroy(&harness.ctx.device);
    scatter_img.destroy(&harness.ctx.device);
    harness.destroy(pool);
}

#[test]
fn csm_volumetric_no_normal_bias_fallback() {
    let Some((mut harness, mut pool)) = VolumetricFogVulkanHarness::try_new() else {
        return;
    };

    let tier = VolumetricFogTier::LavapipeCi;
    let dims = tier.grid_dims();
    let img_usage = vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::TRANSFER_SRC;
    let mut media_img = GpuImage::new_3d(
        &harness.ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        img_usage,
    )
    .expect("create media 3D image");
    let mut scatter_img = GpuImage::new_3d(
        &harness.ctx,
        dims[0],
        dims[1],
        dims[2],
        1,
        vk::Format::R16G16B16A16_SFLOAT,
        img_usage,
    )
    .expect("create scatter 3D image");

    let atlas_size = 64_u32;
    let mut shadow_atlas_img = GpuImage::new(
        &harness.ctx,
        ImageDesc {
            width: atlas_size,
            height: atlas_size,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R32_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            aspect: vk::ImageAspectFlags::COLOR,
            flags: vk::ImageCreateFlags::empty(),
            view_type: vk::ImageViewType::TYPE_2D,
        },
    )
    .expect("create shadow atlas image");

    let mut atlas_pixels = vec![1.0_f32; (atlas_size * atlas_size) as usize];
    for y in 0..atlas_size {
        for x in 0..(atlas_size / 2) {
            atlas_pixels[(y * atlas_size + x) as usize] = 0.05;
        }
    }
    let mut atlas_staging = GpuBuffer::new(
        &harness.ctx,
        (atlas_pixels.len() * 4) as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create atlas staging buffer");
    atlas_staging
        .write_bytes(&harness.ctx.device, bytemuck::cast_slice(&atlas_pixels))
        .expect("upload atlas staging");

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: shadow_atlas_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::TRANSFER,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: atlas_size,
                height: atlas_size,
                depth: 1,
            });
        // SAFETY: shadow_atlas_img is in TRANSFER_DST_OPTIMAL and staging buffer matches size.
        unsafe {
            harness.ctx.device.cmd_copy_buffer_to_image(
                cmd,
                atlas_staging.buffer,
                shadow_atlas_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: shadow_atlas_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("upload shadow atlas");
    atlas_staging.destroy(&harness.ctx.device);

    let shadow_atlas_tex = pool
        .register_external_texture_2d(shadow_atlas_img.view)
        .expect("register shadow atlas tex2d");
    let media_rw = pool
        .register_external_storage_image_3d(media_img.view)
        .expect("register media rw3d");
    let scatter_rw = pool
        .register_external_storage_image_3d(scatter_img.view)
        .expect("register scatter rw3d");
    let scatter_tex = pool
        .register_external_texture_3d(scatter_img.view)
        .expect("register scatter tex3d");
    let linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("create linear sampler");
    let nearest_sampler = pool
        .create_sampler(BindlessSamplerDesc::nearest_clamp())
        .expect("create nearest sampler");

    let camera = CameraState {
        position: [0.0, 2.0, 10.0],
        target: [0.0, 2.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 120.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };
    let cam_ubo = build_camera_uniform(&camera, 640, 360, 0, false);

    let light_view =
        glam::camera::rh::view::look_at_mat4(Vec3::new(0.0, 30.0, 0.0), Vec3::ZERO, Vec3::NEG_Z);
    let light_proj =
        glam::camera::rh::proj::directx::orthographic(-25.0, 25.0, -25.0, 25.0, 0.1, 80.0);
    let light_vp = light_proj * light_view;
    let identity = Mat4::IDENTITY.to_cols_array_2d();
    let csm_ubo = CsmShadowUniform {
        light_view_proj: [light_vp.to_cols_array_2d(), identity, identity, identity],
        cascade_splits: [40.0, f32::MAX, f32::MAX, f32::MAX],
        cascade_texel_sizes: [0.5, 1.0, 1.0, 1.0],
        atlas_uv_rects: [[0.0, 0.0, 1.0, 1.0]; 4],
        bias_params: [0.001, 0.0, 100.0, 0.0],
        filter_params: [1.0 / (atlas_size as f32), 1.0, 1.0, 0.0],
    };

    let mut cfg = VolumetricFogConfig::for_tier(tier);
    cfg.use_csm = true;
    cfg.fog_far = 64.0;
    cfg.fog_mode = FogMode::VolumetricWithDistantHeightFog { fog_far: 64.0 };
    assert_ne!(cfg.flags_bits() & VOLUMETRIC_FOG_FLAG_ENABLED, 0);
    assert_ne!(cfg.flags_bits() & VOLUMETRIC_FOG_FLAG_USE_CSM, 0);
    assert_ne!(cfg.flags_bits() & VOLUMETRIC_FOG_FLAG_DISTANT_HEIGHT_FOG, 0);

    let fog_ubo = cfg.build_uniform(
        camera.near,
        scatter_tex.raw(),
        VOLUMETRIC_FOG_INVALID_HANDLE,
        VOLUMETRIC_FOG_INVALID_HANDLE,
    );
    let hf_cfg = HeightFogConfig {
        enabled: true,
        fog_color: [0.8, 0.85, 0.9],
        density: 0.06,
        height_falloff: 0.0,
        base_height: 0.0,
        start_distance: 0.0,
        max_opacity: 1.0,
        inscattering_color: [1.0, 0.95, 0.85],
        inscattering_exponent: 4.0,
        sky_horizon_blend: 0.5,
        ..HeightFogConfig::default()
    };
    let hf_ubo = HeightFogUniform::from_config(&hf_cfg, [0.0, 1.0, 0.0]);
    let mut lights = GpuLightBuffer::empty();
    lights.header.directional_count = 1;
    lights.directional_lights[0] = GpuDirectionalLight {
        dir_intensity: [0.0, 1.0, 0.0, 8.0],
        color_ambient: [1.0, 0.95, 0.85, 0.0],
    };

    let cam_buf = pool
        .create_storage_buffer_from_slice(&[cam_ubo])
        .expect("create cam buf");
    let fog_buf = pool
        .create_storage_buffer_from_slice(&[fog_ubo])
        .expect("create fog buf");
    let hf_buf = pool
        .create_storage_buffer_from_slice(&[hf_ubo])
        .expect("create hf buf");
    let light_buf = pool
        .create_storage_buffer_from_slice(&[lights])
        .expect("create light buf");
    let csm_buf = pool
        .create_storage_buffer_from_slice(&[csm_ubo])
        .expect("create csm buf");

    let inject_pc = VolumetricFogInjectPushConstants {
        dispatch: VolumetricFogDispatchPC::build(
            tier,
            0,
            HistoryResetReason::FIRST_FRAME,
            1.0 / 60.0,
        ),
        buf_handles: [cam_buf.raw(), fog_buf.raw(), hf_buf.raw(), light_buf.raw()],
        aux_handles: [
            csm_buf.raw(),
            shadow_atlas_tex.raw(),
            linear_sampler.raw(),
            media_rw.raw(),
        ],
        extra_handles: [
            nearest_sampler.raw(),
            VOLUMETRIC_FOG_INVALID_HANDLE,
            VOLUMETRIC_FOG_INVALID_HANDLE,
            0,
        ],
    };
    let integrate_pc = VolumetricFogIntegratePushConstants {
        fog_ubo_buf: fog_buf.raw(),
        src_rw3d_handle: media_rw.raw(),
        dst_rw3d_handle: scatter_rw.raw(),
        flags: cfg.flags_bits(),
        grid_w: dims[0],
        grid_h: dims[1],
        grid_d: dims[2],
        _pad0: 0,
    };

    let set0 = pool.descriptor_set();
    let inject_groups = tier.inject_dispatch_groups();
    let integrate_groups = tier.integrate_dispatch_groups();

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        for img in [media_img.image, scatter_img.image] {
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
        }
        // SAFETY: Pipelines, layouts, descriptor set, and push constants are valid.
        unsafe {
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                harness.inject_pipeline,
            );
            harness.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                harness.inject_layout,
                0,
                &[set0],
                &[],
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                harness.inject_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&inject_pc),
            );
            harness.ctx.device.cmd_dispatch(
                cmd,
                inject_groups[0],
                inject_groups[1],
                inject_groups[2],
            );
        }
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: media_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        // SAFETY: Integrate pipeline, descriptor set, and push constants are valid.
        unsafe {
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                harness.integrate_pipeline,
            );
            harness.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                harness.integrate_layout,
                0,
                &[set0],
                &[],
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                harness.integrate_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&integrate_pc),
            );
            harness.ctx.device.cmd_dispatch(
                cmd,
                integrate_groups[0],
                integrate_groups[1],
                integrate_groups[2],
            );
        }
        Ok(())
    })
    .expect("submit CSM volumetric fog passes");

    let media = readback_volume_3d(&harness.ctx, harness.command_pool, &media_img, dims);
    let scatter = readback_volume_3d(&harness.ctx, harness.command_pool, &scatter_img, dims);

    let idx = |x: u32, y: u32, z: u32| -> usize {
        (x as usize)
            + (y as usize) * (dims[0] as usize)
            + (z as usize) * (dims[0] as usize) * (dims[1] as usize)
    };

    let y_mid = dims[1] / 2;
    let z_in_cascade = 20_u32;
    let shadowed_media = media[idx(12, y_mid, z_in_cascade)];
    let lit_media = media[idx(dims[0] - 12, y_mid, z_in_cascade)];
    assert!(
        lit_media[0] > 1e-3 && shadowed_media[0] < lit_media[0] * 0.1,
        "expected clear shadow band vs lit shaft (shadowed={shadowed_media:?}, lit={lit_media:?})"
    );

    let shadowed_scatter = scatter[idx(12, y_mid, z_in_cascade)];
    let lit_scatter = scatter[idx(dims[0] - 12, y_mid, z_in_cascade)];
    assert!(
        lit_scatter[0] > shadowed_scatter[0] * 2.0,
        "integrated volumetric shaft must be brighter than shadowed band (shadowed={shadowed_scatter:?}, lit={lit_scatter:?})"
    );

    let z_past_cascade = dims[2] - 1;
    let faded_shadow_side = media[idx(12, y_mid, z_past_cascade)];
    let faded_lit_side = media[idx(dims[0] - 12, y_mid, z_past_cascade)];
    assert!(
        faded_shadow_side[0] > 1e-3
            && (faded_shadow_side[0] - faded_lit_side[0]).abs() < faded_lit_side[0] * 0.35,
        "past final cascade fade should return visibility to 1.0 (left={faded_shadow_side:?}, right={faded_lit_side:?})"
    );

    for v in media.iter().chain(scatter.iter()) {
        for c in v {
            assert!(c.is_finite(), "detected NaN/Inf in CSM volumetric volume");
        }
    }

    harness.assert_zero_validation_errors();
    media_img.destroy(&harness.ctx.device);
    scatter_img.destroy(&harness.ctx.device);
    shadow_atlas_img.destroy(&harness.ctx.device);
    harness.destroy(pool);
}
