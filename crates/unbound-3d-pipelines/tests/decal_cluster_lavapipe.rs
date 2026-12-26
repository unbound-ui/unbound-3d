use std::ffi::{CStr, c_void};
use std::mem::{offset_of, size_of};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3};
use unbound_3d_core::{
    CameraProjection, CameraState, PbrVertex, RenderLayerMask, SurfaceShadingFlags,
};
use unbound_3d_pipelines::passes::{
    CLUSTER_DIM, DECAL_BLEND_ALPHA, DECAL_BLEND_EMISSIVE, DECAL_BLEND_MULTIPLY,
    DECAL_BLEND_NORMAL_ONLY, DECAL_CLUSTER_COUNT, DECAL_FLAG_AFFECT_ALBEDO,
    DECAL_FLAG_AFFECT_NORMAL, DECAL_FLAG_TOON_MODULATE, DecalBlendMode, DecalClusterConfig,
    DecalClusterCullPushConstants, DecalClusterHeader, DecalClusterPart, DepthNormalEncoding,
    DepthNormalPrepassConfig, DepthNormalPrepassPart, GpuDecalData, INVALID_DECAL_HANDLE,
    MAX_ACTIVE_DECALS, MAX_DECALS_PER_CLUSTER, STENCIL_RECEIVE_DECALS,
    compute_decal_cluster_index_cpu, unpack_surface_shading_flags,
};
use unbound_3d_render::vk_helpers::submit_one_time;
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, CanvasDesc, CanvasDimension, CanvasExtent,
    CanvasFormat, CanvasLifetime, CanvasUsage, ColorAttachmentDesc, CompareOp, DeviceContext,
    LoadOp, MAT_FLAG_RECEIVE_DECALS, PassBufferAccess, PassBufferBinding, PassCommand, PassDesc,
    PassExecutionStats, PassKind, PassResourceAccess, PassResourceBinding, PbrMaterialSlot,
    RenderGraphExecutor, ShaderPipelineCache, ShaderPipelineDesc, ShaderStage,
    SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain, StencilOp, StoreOp,
    StrategyFramePlan, VulkanBindlessPool, builtin_slang_module_root,
    math::{camera_view_and_proj, viewport_aspect},
    query_bindless_support, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};

static TEMP_SHADER_COUNTER: AtomicU64 = AtomicU64::new(0);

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
        // SAFETY: user_data points to the pinned ValidationCapture owned by DecalVulkanHarness.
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

struct DecalVulkanHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    validation_capture: Box<ValidationCapture>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    cull_pipeline_layout: vk::PipelineLayout,
    cull_pipeline: vk::Pipeline,
    cull_shader_module: vk::ShaderModule,
    destroyed: bool,
}

impl DecalVulkanHarness {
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

        let validation_layer_exts = if has_validation_layer {
            // SAFETY: Entry is validly loaded and validation_layer was enumerated above.
            unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let has_validation_features = validation_layer_exts.iter().any(|ext| {
            // SAFETY: extension_name is a NUL-terminated fixed-size C array from Vulkan.
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == ash::ext::validation_features::NAME
        });

        let enable_validation = has_validation_layer && has_debug_utils;
        let enable_sync_validation = enable_validation && has_validation_features;
        let enabled_layers: Vec<*const std::ffi::c_char> = if enable_validation {
            vec![validation_layer.as_ptr()]
        } else {
            Vec::new()
        };
        let mut enabled_exts: Vec<*const std::ffi::c_char> = if enable_validation {
            vec![ash::ext::debug_utils::NAME.as_ptr()]
        } else {
            Vec::new()
        };
        if enable_sync_validation {
            enabled_exts.push(ash::ext::validation_features::NAME.as_ptr());
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-decal-cluster-lavapipe")
            .api_version(vk::API_VERSION_1_3);
        let sync_enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut validation_features =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_enables);
        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&enabled_layers)
            .enabled_extension_names(&enabled_exts);
        if enable_sync_validation {
            instance_info = instance_info.push_next(&mut validation_features);
        }

        // SAFETY: InstanceCreateInfo pointers remain valid for the duration of create_instance.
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
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 70,
                    vk::PhysicalDeviceType::CPU => 50,
                    _ => 20,
                };
                Some((score, pd, family as u32))
            })
            .max_by_key(|(score, ..)| *score)
            .map(|(_, pd, q)| (pd, q));

        let Some((physical_device, queue_family)) = selected else {
            if env_gpu.is_some() {
                panic!("UNBOUND_TEST_GPU is set, no suitable Vulkan 1.3 Bindless device found");
            }
            eprintln!("[skip] no suitable Vulkan 1.3 Bindless device found");
            if let Some((loader, messenger)) = debug_utils {
                // SAFETY: messenger belongs to instance.
                unsafe { loader.destroy_debug_utils_messenger(messenger, None) };
            }
            // SAFETY: instance is no longer used.
            unsafe { instance.destroy_instance(None) };
            return None;
        };

        // SAFETY: instance and physical_device are valid.
        let caps = unsafe { query_bindless_support(&instance, physical_device) }
            .expect("query bindless support");
        assert!(caps.supported);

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
        // SAFETY: device_info and feature structs remain valid during create_device.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .expect("create Vulkan 1.3 logical device");
        // SAFETY: queue_family and index 0 were requested in DeviceCreateInfo.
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

        let pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
            .expect("create VulkanBindlessPool");

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family);
        // SAFETY: device is valid.
        let command_pool =
            unsafe { device.create_command_pool(&pool_info, None) }.expect("create command pool");

        let shader_info =
            vk::ShaderModuleCreateInfo::default().code(DecalClusterPart::cull_shader_spirv());
        // SAFETY: DECAL_CLUSTER_CULL_COMP_SPV is valid SPIR-V 1.6 code.
        let cull_shader_module = unsafe { ctx.device.create_shader_module(&shader_info, None) }
            .expect("create decal cluster cull shader module");

        let set_layouts = [pool.descriptor_set_layout()];
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<DecalClusterCullPushConstants>() as u32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&push_range));
        // SAFETY: set_layouts and push_range remain valid during create_pipeline_layout.
        let cull_pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
            .expect("create cull pipeline layout");

        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(cull_shader_module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(cull_pipeline_layout);
        // SAFETY: shader module and pipeline layout are valid.
        let cull_pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        }
        .expect("create decal cluster cull compute pipeline")[0];

        Some((
            Self {
                _entry: entry,
                instance,
                debug_utils,
                validation_capture,
                ctx,
                command_pool,
                cull_pipeline_layout,
                cull_pipeline,
                cull_shader_module,
                destroyed: false,
            },
            pool,
        ))
    }

    fn dispatch_cull(
        &self,
        pool: &VulkanBindlessPool,
        pc: &DecalClusterCullPushConstants,
        groups: [u32; 3],
    ) {
        let descriptor_set = pool.descriptor_set();
        let pc_bytes = bytemuck::bytes_of(pc);
        submit_one_time(&self.ctx, self.command_pool, |cmd| {
            // SAFETY: Command buffer is in recording state and pipeline/set are valid.
            unsafe {
                self.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.cull_pipeline,
                );
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.cull_pipeline_layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
                self.ctx.device.cmd_push_constants(
                    cmd,
                    self.cull_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    pc_bytes,
                );
                self.ctx
                    .device
                    .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);

                let barrier = vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    )
                    .dst_access_mask(
                        vk::AccessFlags2::HOST_READ | vk::AccessFlags2::SHADER_STORAGE_READ,
                    );
                let dep =
                    vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier));
                self.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
            }
            Ok(())
        })
        .expect("submit decal cluster cull compute pass");
    }

    fn finish_and_assert_zero_vvl_errors(mut self, pool: VulkanBindlessPool) {
        // SAFETY: Wait for all GPU work to finish before destroying resources.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        drop(pool);
        // SAFETY: All GPU work has completed; resources belong to self.ctx.device.
        unsafe {
            self.ctx.device.destroy_pipeline(self.cull_pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.cull_pipeline_layout, None);
            self.ctx
                .device
                .destroy_shader_module(self.cull_shader_module, None);
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some((loader, messenger)) = self.debug_utils.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
        self.destroyed = true;

        let errors = self
            .validation_capture
            .errors
            .lock()
            .expect("lock validation errors")
            .clone();
        assert!(
            errors.is_empty(),
            "expected 0 Vulkan validation errors, got {}:\n{}",
            errors.len(),
            errors.join("\n---\n")
        );
    }
}

impl Drop for DecalVulkanHarness {
    fn drop(&mut self) {
        if !self.destroyed {
            // SAFETY: Best-effort cleanup on panic unwind.
            unsafe {
                let _ = self.ctx.device.device_wait_idle();
                self.ctx.device.destroy_pipeline(self.cull_pipeline, None);
                self.ctx
                    .device
                    .destroy_pipeline_layout(self.cull_pipeline_layout, None);
                self.ctx
                    .device
                    .destroy_shader_module(self.cull_shader_module, None);
                self.ctx
                    .device
                    .destroy_command_pool(self.command_pool, None);
                self.ctx.device.destroy_device(None);
                if let Some((loader, messenger)) = self.debug_utils.take() {
                    loader.destroy_debug_utils_messenger(messenger, None);
                }
                self.instance.destroy_instance(None);
            }
            self.destroyed = true;
        }
    }
}

fn find_memory_type(ctx: &DeviceContext, type_bits: u32, required: vk::MemoryPropertyFlags) -> u32 {
    let props = ctx.memory_properties;
    (0..props.memory_type_count)
        .find(|&idx| {
            (type_bits & (1 << idx)) != 0
                && props.memory_types[idx as usize]
                    .property_flags
                    .contains(required)
        })
        .expect("find matching Vulkan memory type")
}

struct TestImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    width: u32,
    height: u32,
}

impl TestImage {
    fn new(
        ctx: &DeviceContext,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        aspect: vk::ImageAspectFlags,
    ) -> Self {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Device is valid.
        let image = unsafe { ctx.device.create_image(&info, None) }.expect("create test image");
        // SAFETY: Image belongs to device.
        let req = unsafe { ctx.device.get_image_memory_requirements(image) };
        let mem_idx = find_memory_type(
            ctx,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        );
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        // SAFETY: Allocation info is valid.
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None) }.expect("alloc image mem");
        // SAFETY: Memory matches image requirements.
        unsafe { ctx.device.bind_image_memory(image, memory, 0) }.expect("bind image mem");

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: Image is bound to memory.
        let view = unsafe { ctx.device.create_image_view(&view_info, None) }
            .expect("create test image view");

        Self {
            image,
            memory,
            view,
            width,
            height,
        }
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: Caller ensures GPU work referencing the image has completed.
        unsafe {
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

struct ReadbackBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    byte_len: usize,
}

impl ReadbackBuffer {
    fn new(ctx: &DeviceContext, byte_len: usize) -> Self {
        let info = vk::BufferCreateInfo::default()
            .size(byte_len as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Device is valid.
        let buffer = unsafe { ctx.device.create_buffer(&info, None) }.expect("create readback buf");
        // SAFETY: Buffer belongs to device.
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_idx = find_memory_type(
            ctx,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        // SAFETY: Allocation info is valid.
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None) }.expect("alloc readback");
        // SAFETY: Memory matches buffer requirements.
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) }.expect("bind readback");
        Self {
            buffer,
            memory,
            byte_len,
        }
    }

    fn read_bytes(&self, device: &ash::Device) -> Vec<u8> {
        let mut out = vec![0u8; self.byte_len];
        // SAFETY: Memory is HOST_VISIBLE | HOST_COHERENT and large enough for byte_len.
        unsafe {
            let ptr = device
                .map_memory(
                    self.memory,
                    0,
                    self.byte_len as u64,
                    vk::MemoryMapFlags::empty(),
                )
                .expect("map readback buffer");
            core::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), self.byte_len);
            device.unmap_memory(self.memory);
        }
        out
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: Caller ensures GPU work referencing the buffer has completed.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

fn compile_inline_slang(
    source: &str,
    stage: ShaderStage,
    label: &str,
    prebuilt_spv: &[u32],
) -> Vec<u32> {
    let Ok(toolchain) = SlangcToolchain::discover() else {
        return prebuilt_spv.to_vec();
    };
    let unique = TEMP_SHADER_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp_dir = std::env::temp_dir().join(format!(
        "unbound_3d_decal_test_{}_{}",
        std::process::id(),
        unique
    ));
    std::fs::create_dir_all(&temp_dir).expect("create temp shader dir");
    let source_path = temp_dir.join(format!("{label}.slang"));
    std::fs::write(&source_path, source).expect("write temp slang shader");
    let req = SlangcCompileRequest {
        source_path,
        entry_point: "main".to_owned(),
        stage,
        source_label: label.to_owned(),
        include_dirs: vec![builtin_slang_module_root()],
        defines: Vec::new(),
        optimization: SlangOptimizationLevel::Default,
        validate_spirv: false,
    };
    let compiled = toolchain
        .compile_to_module(&req)
        .unwrap_or_else(|err| panic!("failed to compile {label}: {err}"));
    let _ = std::fs::remove_dir_all(&temp_dir);
    compiled.module.spirv_words
}

fn test_camera() -> CameraState {
    CameraState {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.0, -1.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    }
}

fn make_world_box_decal(center: Vec3, scale: Vec3, rotation: Quat) -> GpuDecalData {
    let decal_to_world = Mat4::from_scale_rotation_translation(scale, rotation, center);
    GpuDecalData::from_decal_to_world(decal_to_world)
}

#[test]
fn decal_layout_and_bindless_ssbo_roundtrip() {
    assert_eq!(size_of::<GpuDecalData>(), 128);
    assert_eq!(offset_of!(GpuDecalData, world_to_decal_row0), 0);
    assert_eq!(offset_of!(GpuDecalData, world_to_decal_row1), 16);
    assert_eq!(offset_of!(GpuDecalData, world_to_decal_row2), 32);
    assert_eq!(offset_of!(GpuDecalData, albedo_tint), 48);
    assert_eq!(offset_of!(GpuDecalData, emissive_strength), 64);
    assert_eq!(offset_of!(GpuDecalData, tex_handles), 80);
    assert_eq!(offset_of!(GpuDecalData, surface_params), 96);
    assert_eq!(offset_of!(GpuDecalData, meta), 112);

    assert_eq!(size_of::<DecalClusterHeader>(), 8);
    assert_eq!(offset_of!(DecalClusterHeader, offset), 0);
    assert_eq!(offset_of!(DecalClusterHeader, count), 4);
    assert_eq!(CLUSTER_DIM, [16, 9, 24]);
    assert_eq!(DECAL_CLUSTER_COUNT, 3456);
    assert_eq!(MAX_DECALS_PER_CLUSTER, 32);
    assert_eq!(MAX_ACTIVE_DECALS, 512);
    assert_eq!(STENCIL_RECEIVE_DECALS, 0x01);

    let recv = DecalClusterPart::stencil_receive_state();
    assert!(recv.enabled);
    assert_eq!(recv.front.write_mask, 0x01);
    assert_eq!(recv.front.reference, 0x01);
    assert_eq!(recv.front.pass_op, StencilOp::Replace);
    assert_eq!(recv.front.compare_op, CompareOp::Always);
    let excl = DecalClusterPart::stencil_exclude_state();
    assert_eq!(excl.front.write_mask, 0x01);
    assert_eq!(excl.front.reference, 0x00);

    let part = DecalClusterPart::new(DecalClusterConfig::standard()).expect("valid config");
    assert_eq!(part.dispatch_groups(), [4, 3, 6]);
    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output".to_owned(),
        format: CanvasFormat::Rgba8Srgb,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });
    let pc = DecalClusterCullPushConstants {
        inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        decal_buffer_handle: 0,
        cluster_header_buffer_handle: 1,
        cluster_index_buffer_handle: 2,
        decal_count: 1,
        near_plane: 0.1,
        far_plane: 100.0,
        cluster_dim_x: CLUSTER_DIM[0],
        cluster_dim_y: CLUSTER_DIM[1],
        cluster_dim_z: CLUSTER_DIM[2],
        max_decals_per_cluster: MAX_DECALS_PER_CLUSTER,
        _pad0: 0,
        _pad1: 0,
    };
    let outputs = part
        .attach(&mut plan, pc)
        .expect("attach decal cluster pass")
        .expect("enabled decal cluster pass");
    assert_eq!(outputs.total_clusters, 3456);
    assert_eq!(plan.passes.len(), 1);
    assert_eq!(plan.passes[0].name, "decal_cluster_cull");
    assert_eq!(
        plan.passes[0].buffer_accesses,
        vec![
            PassBufferBinding::whole(BindlessBufferHandle::new(0), PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(BindlessBufferHandle::new(1), PassBufferAccess::ShaderWrite),
            PassBufferBinding::whole(BindlessBufferHandle::new(2), PassBufferAccess::ShaderWrite),
        ]
    );
    assert_eq!(
        DecalClusterPart::fragment_read_buffer_accesses(
            BindlessBufferHandle::new(0),
            BindlessBufferHandle::new(1),
            BindlessBufferHandle::new(2),
        ),
        [
            PassBufferBinding::whole(BindlessBufferHandle::new(0), PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(BindlessBufferHandle::new(1), PassBufferAccess::ShaderRead),
            PassBufferBinding::whole(BindlessBufferHandle::new(2), PassBufferAccess::ShaderRead),
        ]
    );

    let Some((harness, mut pool)) = DecalVulkanHarness::try_new() else {
        return;
    };

    let sample_decals = vec![
        make_world_box_decal(Vec3::new(1.0, -2.0, -5.0), Vec3::splat(2.0), Quat::IDENTITY)
            .with_albedo_tint([0.8, 0.2, 0.1, 0.75])
            .with_emissive([0.1, 0.9, 0.3], 2.5)
            .with_tex_handles(3, 4, 5, 1)
            .with_fade_angle_cos(0.35)
            .with_normal_blend_weight(0.9)
            .with_orm_overrides(0.4, 0.1)
            .with_target_layer_mask(0x0000_0005)
            .with_blend_mode(DecalBlendMode::Multiply)
            .with_sort_priority(42)
            .with_flags(DECAL_FLAG_AFFECT_ALBEDO | DECAL_FLAG_TOON_MODULATE),
        make_world_box_decal(
            Vec3::new(-3.0, 0.5, -12.0),
            Vec3::new(1.5, 0.5, 3.0),
            Quat::from_rotation_y(0.5),
        )
        .with_blend_mode(DecalBlendMode::Emissive)
        .with_sort_priority(99),
    ];

    let decal_handle = pool
        .create_storage_buffer_from_slice(&sample_decals)
        .expect("create decal ssbo");
    let raw_before = pool
        .read_storage_buffer(
            decal_handle,
            sample_decals.len() * size_of::<GpuDecalData>(),
        )
        .expect("read decal ssbo");
    let roundtrip_before: &[GpuDecalData] = bytemuck::cast_slice(&raw_before);
    assert_eq!(roundtrip_before, sample_decals.as_slice());

    let updated = vec![
        sample_decals[1].with_sort_priority(7),
        sample_decals[0].with_blend_mode(DecalBlendMode::NormalOnly),
    ];
    pool.update_storage_buffer(decal_handle, bytemuck::cast_slice(&updated))
        .expect("update decal ssbo");
    let raw_after = pool
        .read_storage_buffer(decal_handle, updated.len() * size_of::<GpuDecalData>())
        .expect("read updated decal ssbo");
    let roundtrip_after: &[GpuDecalData] = bytemuck::cast_slice(&raw_after);
    assert_eq!(roundtrip_after, updated.as_slice());

    pool.destroy_storage_buffer(decal_handle)
        .expect("destroy decal ssbo");
    harness.finish_and_assert_zero_vvl_errors(pool);
}

#[test]
fn decal_cluster_cull_128_decals_and_32_clamp_lavapipe() {
    let Some((harness, mut pool)) = DecalVulkanHarness::try_new() else {
        return;
    };

    let cam = test_camera();
    let (_view, view_proj) = camera_view_and_proj(&cam, viewport_aspect(1280.0, 720.0));
    let inv_view_proj = Mat4::from_cols_array_2d(&view_proj).inverse();

    let mut decals = Vec::with_capacity(128);
    for i in 0u32..48u32 {
        let priority = (47 - i) * 10 + 5;
        decals.push(
            make_world_box_decal(Vec3::new(0.0, 0.0, -4.0), Vec3::splat(0.4), Quat::IDENTITY)
                .with_sort_priority(priority),
        );
    }
    for i in 0u32..80u32 {
        let x = -2.2 - (i % 5) as f32 * 0.25;
        let y = 1.1 + ((i / 5) % 4) as f32 * 0.2;
        let z = -6.0 - (i / 20) as f32 * 1.5;
        decals.push(
            make_world_box_decal(Vec3::new(x, y, z), Vec3::splat(0.35), Quat::IDENTITY)
                .with_sort_priority(500 + i),
        );
    }
    assert_eq!(decals.len(), 128);

    let total_clusters = DECAL_CLUSTER_COUNT as usize;
    let total_indices = total_clusters * (MAX_DECALS_PER_CLUSTER as usize);
    let zero_headers = vec![DecalClusterHeader::default(); total_clusters];
    let sentinel_indices = vec![INVALID_DECAL_HANDLE; total_indices];

    let decal_handle = pool
        .create_storage_buffer_from_slice(&decals)
        .expect("create decal buffer");
    let header_handle = pool
        .create_storage_buffer_from_slice(&zero_headers)
        .expect("create header buffer");
    let index_handle = pool
        .create_storage_buffer_from_slice(&sentinel_indices)
        .expect("create index buffer");

    let pc = DecalClusterCullPushConstants {
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        decal_buffer_handle: decal_handle.raw(),
        cluster_header_buffer_handle: header_handle.raw(),
        cluster_index_buffer_handle: index_handle.raw(),
        decal_count: decals.len() as u32,
        near_plane: cam.near,
        far_plane: cam.far,
        cluster_dim_x: CLUSTER_DIM[0],
        cluster_dim_y: CLUSTER_DIM[1],
        cluster_dim_z: CLUSTER_DIM[2],
        max_decals_per_cluster: MAX_DECALS_PER_CLUSTER,
        _pad0: 0,
        _pad1: 0,
    };

    let part = DecalClusterPart::new(DecalClusterConfig::standard()).expect("valid config");
    harness.dispatch_cull(&pool, &pc, part.dispatch_groups());

    let header_bytes = pool
        .read_storage_buffer(
            header_handle,
            total_clusters * size_of::<DecalClusterHeader>(),
        )
        .expect("readback headers");
    let index_bytes = pool
        .read_storage_buffer(index_handle, total_indices * size_of::<u32>())
        .expect("readback indices");
    let headers: &[DecalClusterHeader] = bytemuck::cast_slice(&header_bytes);
    let indices: &[u32] = bytemuck::cast_slice(&index_bytes);

    let center_cluster =
        compute_decal_cluster_index_cpu([0.5, 0.5], 4.0, cam.near, cam.far, CLUSTER_DIM) as usize;
    let center_header = headers[center_cluster];
    assert_eq!(
        center_header.count, MAX_DECALS_PER_CLUSTER,
        "center cluster with 48 overlapping decals must clamp strictly to 32"
    );
    assert_eq!(
        center_header.offset,
        (center_cluster as u32) * MAX_DECALS_PER_CLUSTER
    );

    let mut prev_priority = 0u32;
    for k in 0..(center_header.count as usize) {
        let decal_idx = indices[(center_header.offset as usize) + k];
        assert!(
            decal_idx < 48,
            "expected overlapping decal index < 48, got {decal_idx}"
        );
        let prio = decals[decal_idx as usize].meta[2];
        assert!(
            prio >= prev_priority,
            "indices must be sorted by ascending sort_priority: {prio} < {prev_priority}"
        );
        prev_priority = prio;
    }
    let min_expected_prio = 5;
    let first_decal_idx = indices[center_header.offset as usize];
    assert_eq!(decals[first_decal_idx as usize].meta[2], min_expected_prio);

    let empty_cluster =
        compute_decal_cluster_index_cpu([0.92, 0.92], 25.0, cam.near, cam.far, CLUSTER_DIM)
            as usize;
    assert_eq!(
        headers[empty_cluster].count, 0,
        "empty bottom-right far cluster must have count == 0"
    );

    let non_empty_clusters = headers.iter().filter(|h| h.count > 0).count();
    let empty_clusters = headers.iter().filter(|h| h.count == 0).count();
    assert!(non_empty_clusters >= 4, "expected multiple hit clusters");
    assert!(
        empty_clusters > total_clusters / 2,
        "expected majority of frustum empty"
    );

    for (cid, h) in headers.iter().enumerate() {
        assert!(h.count <= MAX_DECALS_PER_CLUSTER);
        assert_eq!(h.offset, (cid as u32) * MAX_DECALS_PER_CLUSTER);
        for k in 0..(h.count as usize) {
            let idx = indices[(h.offset as usize) + k];
            assert!(
                idx < 128,
                "out-of-bounds decal index {idx} in cluster {cid}"
            );
        }
    }

    pool.destroy_storage_buffer(index_handle)
        .expect("destroy index buffer");
    pool.destroy_storage_buffer(header_handle)
        .expect("destroy header buffer");
    pool.destroy_storage_buffer(decal_handle)
        .expect("destroy decal buffer");
    harness.finish_and_assert_zero_vvl_errors(pool);
}

const DECAL_EVAL_VERT_SLANG: &str = r#"
struct VsOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    float2 pos = float2(
        (vid == 1u) ? 3.0 : -1.0,
        (vid == 2u) ? 3.0 : -1.0
    );
    VsOut o;
    o.position = float4(pos, 0.5, 1.0);
    o.uv = pos * 0.5 + 0.5;
    return o;
}
"#;

const DECAL_EVAL_FRAG_SLANG: &str = r#"
import unbound.camera;
import unbound.decal_cluster;
import unbound.pbr_extensions;

struct EvalPushConstants {
    float4 world_pos_linear_z;
    float4 base_albedo_pad;
    float4 base_normal_pad;
    uint decal_buffer_handle;
    uint header_buffer_handle;
    uint index_buffer_handle;
    uint material_flags;
    uint instance_layer_mask;
    float near_plane;
    float far_plane;
    uint _pad0;
};

[[vk::push_constant]]
ConstantBuffer<EvalPushConstants> pc;

[[vk::binding(0, 0)]]
Texture2D bindless_textures[];

[[vk::binding(1, 0)]]
SamplerState bindless_samplers[];

[[vk::binding(2, 0)]]
StructuredBuffer<GpuDecalData> bindless_decals[];

[[vk::binding(2, 0)]]
StructuredBuffer<DecalClusterHeader> bindless_headers[];

[[vk::binding(2, 0)]]
StructuredBuffer<uint> bindless_indices[];

struct FsOut {
    float4 out_albedo_weight : SV_Target0;
    float4 out_normal_pad : SV_Target1;
    float4 out_emissive_toon_r : SV_Target2;
};

[shader("fragment")]
FsOut main(float4 frag_pos : SV_Position, float2 uv : TEXCOORD0) {
    DecalSurfaceState surface = make_decal_surface_state(
        pc.base_albedo_pad.xyz,
        pc.base_normal_pad.xyz,
        0.5,
        0.0,
        1.0,
        float3(0.0, 0.0, 0.0)
    );

    DecalSurfaceState evaluated = evaluate_cluster_decals(
        surface,
        pc.world_pos_linear_z.xyz,
        uv,
        pc.world_pos_linear_z.w,
        pc.near_plane,
        pc.far_plane,
        pc.material_flags,
        pc.instance_layer_mask,
        bindless_decals[NonUniformResourceIndex(pc.decal_buffer_handle)],
        bindless_headers[NonUniformResourceIndex(pc.header_buffer_handle)],
        bindless_indices[NonUniformResourceIndex(pc.index_buffer_handle)],
        bindless_textures,
        bindless_samplers
    );

    FsOut o;
    o.out_albedo_weight = float4(evaluated.albedo, evaluated.toon_modulate_weight);
    o.out_normal_pad = float4(evaluated.world_normal, evaluated.toon_modulate.z);
    o.out_emissive_toon_r = float4(evaluated.emissive, evaluated.toon_modulate.x);
    return o;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EvalFragPushConstants {
    world_pos_linear_z: [f32; 4],
    base_albedo_pad: [f32; 4],
    base_normal_pad: [f32; 4],
    decal_buffer_handle: u32,
    header_buffer_handle: u32,
    index_buffer_handle: u32,
    material_flags: u32,
    instance_layer_mask: u32,
    near_plane: f32,
    far_plane: f32,
    _pad0: u32,
}

#[test]
fn decal_blend_modes_sort_priority_and_triple_gates_fragment_lavapipe() {
    let vert_spv = compile_inline_slang(
        DECAL_EVAL_VERT_SLANG,
        ShaderStage::Vertex,
        "decal_eval_test.vert",
        DECAL_EVAL_VERT_SPV,
    );
    let frag_spv = compile_inline_slang(
        DECAL_EVAL_FRAG_SLANG,
        ShaderStage::Fragment,
        "decal_eval_test.frag",
        DECAL_EVAL_FRAG_SPV,
    );

    let Some((harness, mut pool)) = DecalVulkanHarness::try_new() else {
        return;
    };

    let cam = test_camera();
    let (_view, view_proj) = camera_view_and_proj(&cam, viewport_aspect(64.0, 64.0));
    let inv_view_proj = Mat4::from_cols_array_2d(&view_proj).inverse();
    let target_world = Vec3::new(0.0, 0.0, -4.0);

    let set_layouts = [pool.descriptor_set_layout()];
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(size_of::<EvalFragPushConstants>() as u32);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(std::slice::from_ref(&push_range));
    // SAFETY: Device and descriptor set layout are valid.
    let gfx_layout = unsafe {
        harness
            .ctx
            .device
            .create_pipeline_layout(&layout_info, None)
    }
    .expect("create eval graphics layout");

    let vert_mod = unsafe {
        harness
            .ctx
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert_spv), None)
    }
    .expect("create vert shader module");
    let frag_mod = unsafe {
        harness
            .ctx
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_spv), None)
    }
    .expect("create frag shader module");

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
    let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: 16.0,
        height: 16.0,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D {
            width: 16,
            height: 16,
        },
    };
    let vp_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(std::slice::from_ref(&viewport))
        .scissors(std::slice::from_ref(&scissor));
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let blend_atts = [blend_att, blend_att, blend_att];
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_atts);
    let color_formats = [
        vk::Format::R32G32B32A32_SFLOAT,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::Format::R32G32B32A32_SFLOAT,
    ];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    let pipe_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_asm)
        .viewport_state(&vp_state)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .layout(gfx_layout);
    // SAFETY: All referenced structs and shader modules remain valid during pipeline creation.
    let gfx_pipeline = unsafe {
        harness
            .ctx
            .device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
    }
    .expect("create eval graphics pipeline")[0];

    let img_albedo = TestImage::new(
        &harness.ctx,
        16,
        16,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    );
    let img_normal = TestImage::new(
        &harness.ctx,
        16,
        16,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    );
    let img_emissive = TestImage::new(
        &harness.ctx,
        16,
        16,
        vk::Format::R32G32B32A32_SFLOAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    );
    let rb_albedo = ReadbackBuffer::new(&harness.ctx, 16 * 16 * 16);
    let rb_normal = ReadbackBuffer::new(&harness.ctx, 16 * 16 * 16);
    let rb_emissive = ReadbackBuffer::new(&harness.ctx, 16 * 16 * 16);

    let total_clusters = DECAL_CLUSTER_COUNT as usize;
    let total_indices = total_clusters * (MAX_DECALS_PER_CLUSTER as usize);
    let header_handle = pool
        .create_storage_buffer_from_slice(&vec![DecalClusterHeader::default(); total_clusters])
        .expect("create eval headers");
    let index_handle = pool
        .create_storage_buffer_from_slice(&vec![INVALID_DECAL_HANDLE; total_indices])
        .expect("create eval indices");
    let decal_handle = pool
        .create_storage_buffer_from_slice(&vec![GpuDecalData::default(); 4])
        .expect("create eval decals");

    let part = DecalClusterPart::new(DecalClusterConfig::standard()).expect("valid config");

    let run_case = |pool: &mut VulkanBindlessPool,
                    decals: &[GpuDecalData],
                    base_albedo: [f32; 3],
                    base_normal: [f32; 3],
                    material_flags: u32,
                    instance_layer_mask: u32|
     -> ([f32; 4], [f32; 4], [f32; 4]) {
        let mut padded = vec![GpuDecalData::default(); 4];
        padded[..decals.len()].copy_from_slice(decals);
        pool.update_storage_buffer(decal_handle, bytemuck::cast_slice(&padded))
            .expect("update case decals");

        let cull_pc = DecalClusterCullPushConstants {
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            decal_buffer_handle: decal_handle.raw(),
            cluster_header_buffer_handle: header_handle.raw(),
            cluster_index_buffer_handle: index_handle.raw(),
            decal_count: decals.len() as u32,
            near_plane: cam.near,
            far_plane: cam.far,
            cluster_dim_x: CLUSTER_DIM[0],
            cluster_dim_y: CLUSTER_DIM[1],
            cluster_dim_z: CLUSTER_DIM[2],
            max_decals_per_cluster: MAX_DECALS_PER_CLUSTER,
            _pad0: 0,
            _pad1: 0,
        };
        harness.dispatch_cull(pool, &cull_pc, part.dispatch_groups());

        let frag_pc = EvalFragPushConstants {
            world_pos_linear_z: [target_world.x, target_world.y, target_world.z, 4.0],
            base_albedo_pad: [base_albedo[0], base_albedo[1], base_albedo[2], 0.0],
            base_normal_pad: [base_normal[0], base_normal[1], base_normal[2], 0.0],
            decal_buffer_handle: decal_handle.raw(),
            header_buffer_handle: header_handle.raw(),
            index_buffer_handle: index_handle.raw(),
            material_flags,
            instance_layer_mask,
            near_plane: cam.near,
            far_plane: cam.far,
            _pad0: 0,
        };
        let descriptor_set = pool.descriptor_set();

        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            let subresource = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_color = [img_albedo.image, img_normal.image, img_emissive.image].map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(image)
                    .subresource_range(subresource)
            });
            let dep_start = vk::DependencyInfo::default().image_memory_barriers(&to_color);
            // SAFETY: Command buffer is in recording state.
            unsafe {
                harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep_start);
            }

            let color_atts = [img_albedo.view, img_normal.view, img_emissive.view].map(|view| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [0.0, 0.0, 0.0, 0.0],
                        },
                    })
            });
            let render_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent: vk::Extent2D {
                        width: 16,
                        height: 16,
                    },
                })
                .layer_count(1)
                .color_attachments(&color_atts);

            // SAFETY: Dynamic rendering attachments and pipeline match color_formats.
            unsafe {
                harness.ctx.device.cmd_begin_rendering(cmd, &render_info);
                harness.ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    gfx_pipeline,
                );
                harness.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    gfx_layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
                harness.ctx.device.cmd_push_constants(
                    cmd,
                    gfx_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&frag_pc),
                );
                harness.ctx.device.cmd_draw(cmd, 3, 1, 0, 0);
                harness.ctx.device.cmd_end_rendering(cmd);
            }

            let to_src = [img_albedo.image, img_normal.image, img_emissive.image].map(|image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                    .image(image)
                    .subresource_range(subresource)
            });
            let dep_copy = vk::DependencyInfo::default().image_memory_barriers(&to_src);
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 16,
                    height: 16,
                    depth: 1,
                });
            // SAFETY: Images are transitioned to TRANSFER_SRC_OPTIMAL and readback buffers fit 16x16 RGBA32F.
            unsafe {
                harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep_copy);
                harness.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img_albedo.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb_albedo.buffer,
                    &[region],
                );
                harness.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img_normal.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb_normal.buffer,
                    &[region],
                );
                harness.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img_emissive.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    rb_emissive.buffer,
                    &[region],
                );
            }
            Ok(())
        })
        .expect("submit fragment decal eval pass");

        let a_bytes = rb_albedo.read_bytes(&harness.ctx.device);
        let n_bytes = rb_normal.read_bytes(&harness.ctx.device);
        let e_bytes = rb_emissive.read_bytes(&harness.ctx.device);
        let a_px: &[[f32; 4]] = bytemuck::cast_slice(&a_bytes);
        let n_px: &[[f32; 4]] = bytemuck::cast_slice(&n_bytes);
        let e_px: &[[f32; 4]] = bytemuck::cast_slice(&e_bytes);

        for px in a_px.iter().chain(n_px.iter()).chain(e_px.iter()) {
            for &ch in px {
                assert!(ch.is_finite(), "NaN/Inf detected in decal fragment output");
            }
        }

        let center = 8 * 16 + 8;
        (a_px[center], n_px[center], e_px[center])
    };

    let base_albedo = [0.4, 0.4, 0.4];
    let base_normal = [0.0, 1.0, 0.0];
    let receive_flags = PbrMaterialSlot::default()
        .with_receive_decals(true)
        .material_flags();
    assert_ne!(receive_flags & MAT_FLAG_RECEIVE_DECALS, 0);

    let alpha_decal = make_world_box_decal(target_world, Vec3::splat(2.0), Quat::IDENTITY)
        .with_albedo_tint([1.0, 0.0, 0.0, 0.5])
        .with_blend_mode(DecalBlendMode::Alpha)
        .with_flags(DECAL_FLAG_AFFECT_ALBEDO);
    let (a, _n, _e) = run_case(
        &mut pool,
        &[alpha_decal],
        base_albedo,
        base_normal,
        receive_flags,
        0x1,
    );
    assert!(
        (a[0] - 0.7).abs() < 1e-3,
        "Alpha R expected 0.7, got {}",
        a[0]
    );
    assert!(
        (a[1] - 0.2).abs() < 1e-3,
        "Alpha G expected 0.2, got {}",
        a[1]
    );
    assert!(
        (a[2] - 0.2).abs() < 1e-3,
        "Alpha B expected 0.2, got {}",
        a[2]
    );

    let mult_decal = make_world_box_decal(target_world, Vec3::splat(2.0), Quat::IDENTITY)
        .with_albedo_tint([1.0, 0.5, 0.0, 1.0])
        .with_blend_mode(DecalBlendMode::Multiply)
        .with_flags(DECAL_FLAG_AFFECT_ALBEDO);
    let (a, _n, _e) = run_case(
        &mut pool,
        &[mult_decal],
        [0.8, 0.8, 0.8],
        base_normal,
        receive_flags,
        0x1,
    );
    assert!(
        (a[0] - 0.8).abs() < 1e-3,
        "Multiply R expected 0.8, got {}",
        a[0]
    );
    assert!(
        (a[1] - 0.4).abs() < 1e-3,
        "Multiply G expected 0.4, got {}",
        a[1]
    );
    assert!(a[2].abs() < 1e-3, "Multiply B expected 0.0, got {}", a[2]);

    let normal_decal =
        make_world_box_decal(target_world, Vec3::splat(2.0), Quat::from_rotation_z(-0.7))
            .with_albedo_tint([1.0, 0.0, 0.0, 1.0])
            .with_normal_blend_weight(1.0)
            .with_blend_mode(DecalBlendMode::NormalOnly)
            .with_flags(DECAL_FLAG_AFFECT_NORMAL);
    let (a, n, _e) = run_case(
        &mut pool,
        &[normal_decal],
        base_albedo,
        base_normal,
        receive_flags,
        0x1,
    );
    assert!((a[0] - 0.4).abs() < 1e-3, "NormalOnly must preserve albedo");
    assert!(
        n[0].abs() > 0.3,
        "NormalOnly must tilt world normal X, got {n:?}"
    );

    let emissive_decal = make_world_box_decal(target_world, Vec3::splat(2.0), Quat::IDENTITY)
        .with_emissive([0.0, 1.0, 0.25], 2.0)
        .with_blend_mode(DecalBlendMode::Emissive)
        .with_flags(DECAL_FLAG_AFFECT_ALBEDO);
    let (a, _n, e) = run_case(
        &mut pool,
        &[emissive_decal],
        base_albedo,
        base_normal,
        receive_flags,
        0x1,
    );
    assert!((a[0] - 0.4).abs() < 1e-3, "Emissive must preserve albedo");
    assert!(
        (e[1] - 2.0).abs() < 1e-3,
        "Emissive G expected 2.0, got {}",
        e[1]
    );
    assert!(
        (e[2] - 0.5).abs() < 1e-3,
        "Emissive B expected 0.5, got {}",
        e[2]
    );

    let high_prio_blue = make_world_box_decal(target_world, Vec3::splat(2.0), Quat::IDENTITY)
        .with_albedo_tint([0.0, 0.0, 1.0, 1.0])
        .with_blend_mode(DecalBlendMode::Alpha)
        .with_sort_priority(20)
        .with_flags(DECAL_FLAG_AFFECT_ALBEDO | DECAL_FLAG_TOON_MODULATE);
    let low_prio_red = make_world_box_decal(target_world, Vec3::splat(2.0), Quat::IDENTITY)
        .with_albedo_tint([1.0, 0.0, 0.0, 1.0])
        .with_blend_mode(DecalBlendMode::Alpha)
        .with_sort_priority(10)
        .with_flags(DECAL_FLAG_AFFECT_ALBEDO | DECAL_FLAG_TOON_MODULATE);
    let (a, n, _e) = run_case(
        &mut pool,
        &[high_prio_blue, low_prio_red],
        base_albedo,
        base_normal,
        receive_flags,
        0x1,
    );
    assert!(
        a[2] > 0.99 && a[0] < 0.01,
        "higher sort_priority must overwrite lower, got {a:?}"
    );
    assert!(
        a[3] > 0.99,
        "toon_modulate_weight expected 1.0, got {}",
        a[3]
    );
    assert!(n[3] > 0.99, "toon_modulate.z expected 1.0, got {}", n[3]);

    let no_receive_flags = PbrMaterialSlot::default()
        .with_receive_decals(false)
        .material_flags();
    assert_eq!(no_receive_flags & MAT_FLAG_RECEIVE_DECALS, 0);
    let (a, _n, _e) = run_case(
        &mut pool,
        &[alpha_decal],
        base_albedo,
        base_normal,
        no_receive_flags,
        0x1,
    );
    assert!(
        (a[0] - base_albedo[0]).abs() < 1e-4 && (a[1] - base_albedo[1]).abs() < 1e-4,
        "MAT_FLAG_RECEIVE_DECALS == 0 must skip all decals, got {a:?}"
    );

    let layer2_decal = alpha_decal.with_target_layer_mask(1 << 2);
    let (a, _n, _e) = run_case(
        &mut pool,
        &[layer2_decal],
        base_albedo,
        base_normal,
        receive_flags,
        1 << 0,
    );
    assert!(
        (a[0] - base_albedo[0]).abs() < 1e-4 && (a[1] - base_albedo[1]).abs() < 1e-4,
        "mismatched target_layer_mask must skip decal, got {a:?}"
    );

    let steep_decal = alpha_decal.with_fade_angle_cos(0.8);
    let grazing_normal = Vec3::new(0.866_025_4, 0.5, 0.0).normalize().to_array();
    let (a, _n, _e) = run_case(
        &mut pool,
        &[steep_decal],
        base_albedo,
        grazing_normal,
        receive_flags,
        0x1,
    );
    assert!(
        (a[0] - base_albedo[0]).abs() < 1e-4 && (a[1] - base_albedo[1]).abs() < 1e-4,
        "grazing angle below fade_angle_cos must skip decal, got {a:?}"
    );

    assert_eq!(DECAL_BLEND_ALPHA, 0);
    assert_eq!(DECAL_BLEND_MULTIPLY, 1);
    assert_eq!(DECAL_BLEND_NORMAL_ONLY, 2);
    assert_eq!(DECAL_BLEND_EMISSIVE, 3);

    // SAFETY: Wait idle before destroying test graphics resources.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
        harness.ctx.device.destroy_pipeline(gfx_pipeline, None);
        harness.ctx.device.destroy_pipeline_layout(gfx_layout, None);
        harness.ctx.device.destroy_shader_module(vert_mod, None);
        harness.ctx.device.destroy_shader_module(frag_mod, None);
    }
    img_albedo.destroy(&harness.ctx.device);
    img_normal.destroy(&harness.ctx.device);
    img_emissive.destroy(&harness.ctx.device);
    rb_albedo.destroy(&harness.ctx.device);
    rb_normal.destroy(&harness.ctx.device);
    rb_emissive.destroy(&harness.ctx.device);
    pool.destroy_storage_buffer(index_handle)
        .expect("destroy eval indices");
    pool.destroy_storage_buffer(header_handle)
        .expect("destroy eval headers");
    pool.destroy_storage_buffer(decal_handle)
        .expect("destroy eval decals");
    harness.finish_and_assert_zero_vvl_errors(pool);
}

const STENCIL_TEST_VERT_SLANG: &str = r#"
struct Pc {
    float4 rect_ndc;
    float4 color;
};

[[vk::push_constant]]
ConstantBuffer<Pc> pc;

[shader("vertex")]
float4 main(uint vid : SV_VertexID) : SV_Position {
    float2 corners[6] = {
        float2(pc.rect_ndc.x, pc.rect_ndc.y),
        float2(pc.rect_ndc.z, pc.rect_ndc.y),
        float2(pc.rect_ndc.z, pc.rect_ndc.w),
        float2(pc.rect_ndc.x, pc.rect_ndc.y),
        float2(pc.rect_ndc.z, pc.rect_ndc.w),
        float2(pc.rect_ndc.x, pc.rect_ndc.w)
    };
    return float4(corners[vid], 0.5, 1.0);
}
"#;

const STENCIL_TEST_FRAG_SLANG: &str = r#"
struct Pc {
    float4 rect_ndc;
    float4 color;
};

[[vk::push_constant]]
ConstantBuffer<Pc> pc;

[shader("fragment")]
float4 main() : SV_Target0 {
    return pc.color;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StencilQuadPc {
    rect_ndc: [f32; 4],
    color: [f32; 4],
}

fn to_vk_stencil_op(op: StencilOp) -> vk::StencilOp {
    match op {
        StencilOp::Keep => vk::StencilOp::KEEP,
        StencilOp::Zero => vk::StencilOp::ZERO,
        StencilOp::Replace => vk::StencilOp::REPLACE,
        StencilOp::IncrementClamp => vk::StencilOp::INCREMENT_AND_CLAMP,
        StencilOp::DecrementClamp => vk::StencilOp::DECREMENT_AND_CLAMP,
        StencilOp::Invert => vk::StencilOp::INVERT,
        StencilOp::IncrementWrap => vk::StencilOp::INCREMENT_AND_WRAP,
        StencilOp::DecrementWrap => vk::StencilOp::DECREMENT_AND_WRAP,
    }
}

fn to_vk_compare_op(op: CompareOp) -> vk::CompareOp {
    match op {
        CompareOp::Never => vk::CompareOp::NEVER,
        CompareOp::Less => vk::CompareOp::LESS,
        CompareOp::Equal => vk::CompareOp::EQUAL,
        CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
        CompareOp::Greater => vk::CompareOp::GREATER,
        CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
        CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

#[test]
fn decal_stencil_receive_bit_non_destructive_lavapipe() {
    let vert_spv = compile_inline_slang(
        STENCIL_TEST_VERT_SLANG,
        ShaderStage::Vertex,
        "decal_stencil_test.vert",
        STENCIL_TEST_VERT_SPV,
    );
    let frag_spv = compile_inline_slang(
        STENCIL_TEST_FRAG_SLANG,
        ShaderStage::Fragment,
        "decal_stencil_test.frag",
        STENCIL_TEST_FRAG_SPV,
    );

    let Some((harness, pool)) = DecalVulkanHarness::try_new() else {
        return;
    };

    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(size_of::<StencilQuadPc>() as u32);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .push_constant_ranges(std::slice::from_ref(&push_range));
    // SAFETY: Device is valid.
    let layout = unsafe {
        harness
            .ctx
            .device
            .create_pipeline_layout(&layout_info, None)
    }
    .expect("create stencil test layout");

    let vert_mod = unsafe {
        harness
            .ctx
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert_spv), None)
    }
    .expect("create stencil vert module");
    let frag_mod = unsafe {
        harness
            .ctx
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_spv), None)
    }
    .expect("create stencil frag module");

    let build_pipe = |stencil_op: vk::StencilOpState| -> vk::Pipeline {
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
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 16,
                height: 16,
            },
        };
        let vp_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(std::slice::from_ref(&viewport))
            .scissors(std::slice::from_ref(&scissor));
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds_state = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false)
            .stencil_test_enable(true)
            .front(stencil_op)
            .back(stencil_op);
        let blend_att = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&blend_att));
        let color_formats = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(vk::Format::D32_SFLOAT_S8_UINT)
            .stencil_attachment_format(vk::Format::D32_SFLOAT_S8_UINT);
        let pipe_info = vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut rendering_info)
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_asm)
            .viewport_state(&vp_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&ds_state)
            .color_blend_state(&color_blend)
            .layout(layout);
        // SAFETY: All referenced structs and shader modules remain valid during creation.
        unsafe {
            harness.ctx.device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[pipe_info],
                None,
            )
        }
        .expect("create stencil test pipeline")[0]
    };

    let recv = DecalClusterPart::stencil_receive_state().front;
    let excl = DecalClusterPart::stencil_exclude_state().front;
    let pipe_write_recv = build_pipe(
        vk::StencilOpState::default()
            .fail_op(to_vk_stencil_op(recv.fail_op))
            .pass_op(to_vk_stencil_op(recv.pass_op))
            .depth_fail_op(to_vk_stencil_op(recv.depth_fail_op))
            .compare_op(to_vk_compare_op(recv.compare_op))
            .compare_mask(u32::from(recv.compare_mask))
            .write_mask(u32::from(recv.write_mask))
            .reference(u32::from(recv.reference)),
    );
    let pipe_write_excl = build_pipe(
        vk::StencilOpState::default()
            .fail_op(to_vk_stencil_op(excl.fail_op))
            .pass_op(to_vk_stencil_op(excl.pass_op))
            .depth_fail_op(to_vk_stencil_op(excl.depth_fail_op))
            .compare_op(to_vk_compare_op(excl.compare_op))
            .compare_mask(u32::from(excl.compare_mask))
            .write_mask(u32::from(excl.write_mask))
            .reference(u32::from(excl.reference)),
    );
    let pipe_verify_07 = build_pipe(
        vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::KEEP)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::EQUAL)
            .compare_mask(0xFF)
            .write_mask(0x00)
            .reference(0x07),
    );
    let pipe_verify_06 = build_pipe(
        vk::StencilOpState::default()
            .fail_op(vk::StencilOp::KEEP)
            .pass_op(vk::StencilOp::KEEP)
            .depth_fail_op(vk::StencilOp::KEEP)
            .compare_op(vk::CompareOp::EQUAL)
            .compare_mask(0xFF)
            .write_mask(0x00)
            .reference(0x06),
    );

    let color_img = TestImage::new(
        &harness.ctx,
        16,
        16,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    );
    let ds_img = TestImage::new(
        &harness.ctx,
        16,
        16,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    );
    let readback = ReadbackBuffer::new(&harness.ctx, 16 * 16 * 4);

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        let color_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let ds_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let init_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(color_img.image)
                .subresource_range(color_sub),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(ds_img.image)
                .subresource_range(ds_sub),
        ];
        let dep_init = vk::DependencyInfo::default().image_memory_barriers(&init_barriers);
        // SAFETY: Command buffer is in recording state.
        unsafe { harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep_init) };

        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(color_img.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 1.0],
                },
            });
        let ds_att_clear = vk::RenderingAttachmentInfo::default()
            .image_view(ds_img.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0x06,
                },
            });
        let pass1 = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 16,
                    height: 16,
                },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att))
            .depth_attachment(&ds_att_clear)
            .stencil_attachment(&ds_att_clear);

        let left_pc = StencilQuadPc {
            rect_ndc: [-1.0, -1.0, 0.0, 1.0],
            color: [0.0, 0.0, 0.0, 1.0],
        };
        let right_pc = StencilQuadPc {
            rect_ndc: [0.0, -1.0, 1.0, 1.0],
            color: [0.0, 0.0, 0.0, 1.0],
        };

        // SAFETY: Pipelines and attachments match dynamic rendering formats.
        unsafe {
            harness.ctx.device.cmd_begin_rendering(cmd, &pass1);
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipe_write_recv,
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&left_pc),
            );
            harness.ctx.device.cmd_draw(cmd, 6, 1, 0, 0);

            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipe_write_excl,
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&right_pc),
            );
            harness.ctx.device.cmd_draw(cmd, 6, 1, 0, 0);
            harness.ctx.device.cmd_end_rendering(cmd);
        }

        let ds_barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS)
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ)
            .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .image(ds_img.image)
            .subresource_range(ds_sub);
        let dep_mid =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&ds_barrier));
        // SAFETY: Command buffer is in recording state.
        unsafe { harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep_mid) };

        let ds_att_load = vk::RenderingAttachmentInfo::default()
            .image_view(ds_img.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let pass2 = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 16,
                    height: 16,
                },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att))
            .depth_attachment(&ds_att_load)
            .stencil_attachment(&ds_att_load);

        let full_green = StencilQuadPc {
            rect_ndc: [-1.0, -1.0, 1.0, 1.0],
            color: [0.0, 1.0, 0.0, 1.0],
        };
        let full_blue = StencilQuadPc {
            rect_ndc: [-1.0, -1.0, 1.0, 1.0],
            color: [0.0, 0.0, 1.0, 1.0],
        };

        // SAFETY: Pipelines and attachments match dynamic rendering formats.
        unsafe {
            harness.ctx.device.cmd_begin_rendering(cmd, &pass2);
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipe_verify_07,
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&full_green),
            );
            harness.ctx.device.cmd_draw(cmd, 6, 1, 0, 0);

            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipe_verify_06,
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&full_blue),
            );
            harness.ctx.device.cmd_draw(cmd, 6, 1, 0, 0);
            harness.ctx.device.cmd_end_rendering(cmd);
        }

        let to_src = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(color_img.image)
            .subresource_range(color_sub);
        let dep_copy =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src));
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: color_img.width,
                height: color_img.height,
                depth: 1,
            });
        // SAFETY: Image layout is TRANSFER_SRC_OPTIMAL and readback buffer fits 16x16 RGBA8.
        unsafe {
            harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep_copy);
            harness.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                color_img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback.buffer,
                &[region],
            );
        }
        Ok(())
    })
    .expect("submit stencil verification pass");

    let pixels = readback.read_bytes(&harness.ctx.device);
    let left_px = &pixels[(8 * 16 + 4) * 4..(8 * 16 + 4) * 4 + 4];
    let right_px = &pixels[(8 * 16 + 12) * 4..(8 * 16 + 12) * 4 + 4];
    assert_eq!(
        left_px,
        &[0, 255, 0, 255],
        "receive region must preserve 0x06 and set bit0 -> 0x07"
    );
    assert_eq!(
        right_px,
        &[0, 0, 255, 255],
        "exclude region must preserve 0x06 and clear bit0 -> 0x06"
    );

    // SAFETY: Wait idle before destroying stencil test resources.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
        harness.ctx.device.destroy_pipeline(pipe_write_recv, None);
        harness.ctx.device.destroy_pipeline(pipe_write_excl, None);
        harness.ctx.device.destroy_pipeline(pipe_verify_07, None);
        harness.ctx.device.destroy_pipeline(pipe_verify_06, None);
        harness.ctx.device.destroy_pipeline_layout(layout, None);
        harness.ctx.device.destroy_shader_module(vert_mod, None);
        harness.ctx.device.destroy_shader_module(frag_mod, None);
    }
    color_img.destroy(&harness.ctx.device);
    ds_img.destroy(&harness.ctx.device);
    readback.destroy(&harness.ctx.device);
    harness.finish_and_assert_zero_vvl_errors(pool);
}

struct HostUploadBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl HostUploadBuffer {
    fn from_bytes(ctx: &DeviceContext, usage: vk::BufferUsageFlags, bytes: &[u8]) -> Self {
        let info = vk::BufferCreateInfo::default()
            .size(bytes.len() as u64)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Device is valid.
        let buffer = unsafe { ctx.device.create_buffer(&info, None) }.expect("create upload buf");
        // SAFETY: Buffer belongs to device.
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_idx = find_memory_type(
            ctx,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        );
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_idx);
        // SAFETY: Allocation info is valid.
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None) }.expect("alloc upload mem");
        // SAFETY: Memory matches buffer requirements and is host-visible/coherent.
        unsafe {
            ctx.device
                .bind_buffer_memory(buffer, memory, 0)
                .expect("bind upload mem");
            let ptr = ctx
                .device
                .map_memory(memory, 0, bytes.len() as u64, vk::MemoryMapFlags::empty())
                .expect("map upload mem");
            core::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            ctx.device.unmap_memory(memory);
        }
        Self { buffer, memory }
    }

    fn destroy(self, device: &ash::Device) {
        // SAFETY: Caller ensures GPU work referencing the buffer has completed.
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BufferSyncVerifyPc {
    header_buffer_handle: u32,
    index_buffer_handle: u32,
    cluster_index: u32,
    _pad: u32,
}

const BUFFER_SYNC_VERIFY_VERT_SLANG: &str = r#"
struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut main(uint vid : SV_VertexID) {
    float2 pos = float2((vid == 1u) ? 3.0 : -1.0, (vid == 2u) ? 3.0 : -1.0);
    VsOut o;
    o.pos = float4(pos, 0.0, 1.0);
    o.uv = pos * 0.5 + 0.5;
    return o;
}
"#;

const BUFFER_SYNC_VERIFY_FRAG_SLANG: &str = r#"
import unbound.decal_cluster;

struct SyncVerifyPc {
    uint header_buffer_handle;
    uint index_buffer_handle;
    uint cluster_index;
    uint _pad;
};

[[vk::push_constant]]
ConstantBuffer<SyncVerifyPc> pc;

[[vk::binding(2, 0)]]
ByteAddressBuffer bindless_storage_buffers[];

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    uint header_byte_base = pc.cluster_index * 8u;
    uint offset = bindless_storage_buffers[NonUniformResourceIndex(pc.header_buffer_handle)].Load(header_byte_base);
    uint count = bindless_storage_buffers[NonUniformResourceIndex(pc.header_buffer_handle)].Load(header_byte_base + 4u);
    uint first_idx = count > 0u
        ? bindless_storage_buffers[NonUniformResourceIndex(pc.index_buffer_handle)].Load(offset * 4u)
        : 0xFFFFu;
    float has_hit = count > 0u ? 1.0 : 0.0;
    float is_decal_zero = (count > 0u && first_idx == 0u) ? 1.0 : 0.0;
    return float4(has_hit, is_decal_zero, 0.0, 1.0);
}
"#;

#[test]
fn decal_cluster_render_graph_buffer_accesses_sync_lavapipe() {
    let Some((harness, mut pool)) = DecalVulkanHarness::try_new() else {
        return;
    };

    let cam = test_camera();
    let (_view, view_proj) = camera_view_and_proj(&cam, viewport_aspect(1280.0, 720.0));
    let inv_view_proj = Mat4::from_cols_array_2d(&view_proj).inverse();

    let decal = make_world_box_decal(Vec3::new(0.0, 0.0, -5.0), Vec3::splat(3.0), Quat::IDENTITY);
    let decal_handle = pool
        .create_storage_buffer_from_slice(&[decal])
        .expect("create decal ssbo");
    let headers_init = vec![DecalClusterHeader::zeroed(); DECAL_CLUSTER_COUNT as usize];
    let header_handle = pool
        .create_storage_buffer_from_slice(&headers_init)
        .expect("create header ssbo");
    let indices_init = vec![0u32; (DECAL_CLUSTER_COUNT * MAX_DECALS_PER_CLUSTER) as usize];
    let index_handle = pool
        .create_storage_buffer_from_slice(&indices_init)
        .expect("create index ssbo");

    let pc = DecalClusterCullPushConstants {
        inv_view_proj: inv_view_proj.to_cols_array_2d(),
        decal_buffer_handle: decal_handle.raw(),
        cluster_header_buffer_handle: header_handle.raw(),
        cluster_index_buffer_handle: index_handle.raw(),
        decal_count: 1,
        near_plane: cam.near,
        far_plane: cam.far,
        cluster_dim_x: CLUSTER_DIM[0],
        cluster_dim_y: CLUSTER_DIM[1],
        cluster_dim_z: CLUSTER_DIM[2],
        max_decals_per_cluster: MAX_DECALS_PER_CLUSTER,
        _pad0: 0,
        _pad1: 0,
    };

    let part = DecalClusterPart::new(DecalClusterConfig::standard()).expect("valid config");
    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });
    let _cull_out = part
        .attach(&mut plan, pc)
        .expect("attach decal cluster cull")
        .expect("decal cluster pass enabled");

    let output_canvas = plan.output_canvas;
    plan.add_pass(PassDesc {
        name: "decal_cluster_fragment_consumer".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: output_canvas,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: DecalClusterPart::fragment_read_buffer_accesses(
            decal_handle,
            header_handle,
            index_handle,
        )
        .to_vec(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: output_canvas,
            load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: true,
        commands: Vec::new(),
    });
    plan.validate().expect("valid two-pass decal sync plan");

    let target_cluster =
        compute_decal_cluster_index_cpu([0.5, 0.5], 5.0, cam.near, cam.far, CLUSTER_DIM);
    let vert_spv = compile_inline_slang(
        BUFFER_SYNC_VERIFY_VERT_SLANG,
        ShaderStage::Vertex,
        "decal_sync_verify.vert",
        BUFFER_SYNC_VERIFY_VERT_SPV,
    );
    let frag_spv = compile_inline_slang(
        BUFFER_SYNC_VERIFY_FRAG_SLANG,
        ShaderStage::Fragment,
        "decal_sync_verify.frag",
        BUFFER_SYNC_VERIFY_FRAG_SPV,
    );
    let (frag_vert_mod, frag_frag_mod, frag_layout, frag_pipeline) = {
        let vert_mod = unsafe {
            harness
                .ctx
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert_spv), None)
        }
        .expect("create sync verify vert module");
        let frag_mod = unsafe {
            harness
                .ctx
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag_spv), None)
        }
        .expect("create sync verify frag module");
        let set_layouts = [pool.descriptor_set_layout()];
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(size_of::<BufferSyncVerifyPc>() as u32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let layout = unsafe {
            harness
                .ctx
                .device
                .create_pipeline_layout(&layout_info, None)
        }
        .expect("create sync verify layout");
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
        let input_asm = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 16,
                height: 16,
            },
        };
        let vp_state = vk::PipelineViewportStateCreateInfo::default()
            .viewports(std::slice::from_ref(&viewport))
            .scissors(std::slice::from_ref(&scissor));
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_att = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&blend_att));
        let color_formats = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering_info =
            vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
        let pipe_info = vk::GraphicsPipelineCreateInfo::default()
            .push_next(&mut rendering_info)
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_asm)
            .viewport_state(&vp_state)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&color_blend)
            .layout(layout);
        let pipeline = unsafe {
            harness.ctx.device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                &[pipe_info],
                None,
            )
        }
        .expect("create sync verify graphics pipeline")[0];
        (vert_mod, frag_mod, layout, pipeline)
    };

    let buffer_bindings = [
        (
            decal_handle,
            pool.storage_buffer_vk(decal_handle)
                .expect("decal vk buffer"),
        ),
        (
            header_handle,
            pool.storage_buffer_vk(header_handle)
                .expect("header vk buffer"),
        ),
        (
            index_handle,
            pool.storage_buffer_vk(index_handle)
                .expect("index vk buffer"),
        ),
    ];

    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());
    let readback = ReadbackBuffer::new(&harness.ctx, 16 * 16 * 4);
    let groups = part.dispatch_groups();
    let bindless_set = pool.descriptor_set();
    let mut output_image = vk::Image::null();

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        executor.execute_plan_with_buffers(
            cmd,
            &plan,
            16,
            16,
            &[],
            &buffer_bindings,
            |pass_ctx| {
                if pass_ctx.pass_name == "decal_cluster_cull" {
                    // SAFETY: Cull pipeline and bindless descriptor set are valid.
                    unsafe {
                        pass_ctx.device.cmd_bind_pipeline(
                            pass_ctx.cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            harness.cull_pipeline,
                        );
                        pass_ctx.device.cmd_bind_descriptor_sets(
                            pass_ctx.cmd,
                            vk::PipelineBindPoint::COMPUTE,
                            harness.cull_pipeline_layout,
                            0,
                            &[bindless_set],
                            &[],
                        );
                        pass_ctx.device.cmd_push_constants(
                            pass_ctx.cmd,
                            harness.cull_pipeline_layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            bytemuck::bytes_of(&pc),
                        );
                        pass_ctx
                            .device
                            .cmd_dispatch(pass_ctx.cmd, groups[0], groups[1], groups[2]);
                    }
                } else if pass_ctx.pass_name == "decal_cluster_fragment_consumer" {
                    if let Some(out) = pass_ctx.canvas(output_canvas) {
                        output_image = out.image;
                    }
                    let verify_pc = BufferSyncVerifyPc {
                        header_buffer_handle: header_handle.raw(),
                        index_buffer_handle: index_handle.raw(),
                        cluster_index: target_cluster,
                        _pad: 0,
                    };
                    // SAFETY: Fragment pipeline and bindless descriptor set are valid.
                    unsafe {
                        pass_ctx.device.cmd_bind_pipeline(
                            pass_ctx.cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            frag_pipeline,
                        );
                        pass_ctx.device.cmd_bind_descriptor_sets(
                            pass_ctx.cmd,
                            vk::PipelineBindPoint::GRAPHICS,
                            frag_layout,
                            0,
                            &[bindless_set],
                            &[],
                        );
                        pass_ctx.device.cmd_push_constants(
                            pass_ctx.cmd,
                            frag_layout,
                            vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&verify_pc),
                        );
                        pass_ctx.device.cmd_draw(pass_ctx.cmd, 3, 1, 0, 0);
                    }
                }
                Ok(PassExecutionStats::default())
            },
        )?;

        if output_image != vk::Image::null() {
            let color_sub = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let to_src = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(output_image)
                .subresource_range(color_sub);
            let dep =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src));
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: 16,
                    height: 16,
                    depth: 1,
                });
            // SAFETY: Image is transitioned to TRANSFER_SRC_OPTIMAL before copy.
            unsafe {
                harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
                harness.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    output_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback.buffer,
                    &[region],
                );
            }
        }
        Ok(())
    })
    .expect("execute two-pass decal cluster render graph with automatic buffer barriers");

    let header_bytes = pool
        .read_storage_buffer(
            header_handle,
            DECAL_CLUSTER_COUNT as usize * size_of::<DecalClusterHeader>(),
        )
        .expect("read cluster headers");
    let headers: &[DecalClusterHeader] = bytemuck::cast_slice(&header_bytes);
    let target_hdr = headers[target_cluster as usize];
    assert_eq!(
        target_hdr.count, 1,
        "center cluster must contain the single test decal after RenderGraphExecutor dispatch"
    );

    let pixels = readback.read_bytes(&harness.ctx.device);
    let center_px = &pixels[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
    assert_eq!(
        center_px,
        &[255, 255, 0, 255],
        "fragment pass must observe compute-written cluster header/index via automatic RenderGraph buffer barrier"
    );

    // SAFETY: Wait idle before destroying temporary fragment verification pipeline.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
        harness.ctx.device.destroy_pipeline(frag_pipeline, None);
        harness
            .ctx
            .device
            .destroy_pipeline_layout(frag_layout, None);
        harness
            .ctx
            .device
            .destroy_shader_module(frag_vert_mod, None);
        harness
            .ctx
            .device
            .destroy_shader_module(frag_frag_mod, None);
    }
    readback.destroy(&harness.ctx.device);
    executor.destroy();
    pool.destroy_storage_buffer(decal_handle)
        .expect("destroy decal ssbo");
    pool.destroy_storage_buffer(header_handle)
        .expect("destroy header ssbo");
    pool.destroy_storage_buffer(index_handle)
        .expect("destroy index ssbo");
    harness.finish_and_assert_zero_vvl_errors(pool);
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15);
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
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
            f &= 0x03FF;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

#[test]
fn depth_normal_prepass_decal_stencil_hook_lavapipe() {
    let Some((harness, pool)) = DecalVulkanHarness::try_new() else {
        return;
    };

    let mut cfg = DepthNormalPrepassConfig::standard(
        RenderLayerMask::layer(0).union(RenderLayerMask::layer(1)),
    )
    .with_decal_receiver_mask(Some(RenderLayerMask::layer(0)));
    cfg.depth_format = CanvasFormat::D32FloatS8Uint;
    cfg.encoding = DepthNormalEncoding::OctahedralRoughnessFlags;
    let part = DepthNormalPrepassPart::new(cfg).expect("valid decal-hook prepass config");

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output".to_owned(),
        format: CanvasFormat::Rgba8Srgb,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: 1,
        lifetime: CanvasLifetime::Transient,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
    });
    let expected_flags = SurfaceShadingFlags::DEFAULT_PBR;
    let expected_roughness = 0.35_f32;
    let _out = part
        .attach_with_surface(
            &mut plan,
            Mat4::IDENTITY.to_cols_array_2d(),
            Mat4::IDENTITY.to_cols_array_2d(),
            expected_roughness,
            expected_flags,
        )
        .expect("attach depth_normal_prepass with decal receiver mask");

    assert_eq!(plan.pipelines.len(), 2);
    assert_eq!(plan.passes[0].commands.len(), 2);

    let mut pipeline_cache =
        ShaderPipelineCache::new(&harness.ctx.device).expect("create ShaderPipelineCache");
    let mut temp_layouts = Vec::new();
    let mut compiled = Vec::new();
    for pdesc in &plan.pipelines {
        let ShaderPipelineDesc::Graphics(g) = pdesc else {
            panic!("expected graphics pipeline from DepthNormalPrepassPart");
        };
        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(g.push_constant_size);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        // SAFETY: Device is valid.
        let layout = unsafe {
            harness
                .ctx
                .device
                .create_pipeline_layout(&layout_info, None)
        }
        .expect("create prepass pipeline layout");
        temp_layouts.push(layout);
        let info = pipeline_cache
            .get_or_create(&harness.ctx, pdesc, layout)
            .expect("compile DepthNormalPrepassPart pipeline");
        compiled.push(info);
    }

    let make_quad_verts = |x0: f32, x1: f32| -> [PbrVertex; 4] {
        let normal = [0.0, 0.0, 1.0];
        let tangent = [1.0, 0.0, 0.0, 1.0];
        [
            PbrVertex {
                position: [x0, -1.0, 0.5],
                normal,
                uv0: [0.0, 1.0],
                tangent,
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            },
            PbrVertex {
                position: [x1, -1.0, 0.5],
                normal,
                uv0: [1.0, 1.0],
                tangent,
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            },
            PbrVertex {
                position: [x1, 1.0, 0.5],
                normal,
                uv0: [1.0, 0.0],
                tangent,
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            },
            PbrVertex {
                position: [x0, 1.0, 0.5],
                normal,
                uv0: [0.0, 0.0],
                tangent,
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            },
        ]
    };
    let left_verts = make_quad_verts(-1.0, 0.0);
    let right_verts = make_quad_verts(0.0, 1.0);
    let indices: [u32; 6] = [0, 2, 1, 0, 3, 2];

    let left_vbo = HostUploadBuffer::from_bytes(
        &harness.ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&left_verts),
    );
    let right_vbo = HostUploadBuffer::from_bytes(
        &harness.ctx,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        bytemuck::cast_slice(&right_verts),
    );
    let ibo = HostUploadBuffer::from_bytes(
        &harness.ctx,
        vk::BufferUsageFlags::INDEX_BUFFER,
        bytemuck::cast_slice(&indices),
    );

    let normal_img = TestImage::new(
        &harness.ctx,
        16,
        16,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::COLOR,
    );
    let ds_img = TestImage::new(
        &harness.ctx,
        16,
        16,
        vk::Format::D32_SFLOAT_S8_UINT,
        vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
    );
    let stencil_readback = ReadbackBuffer::new(&harness.ctx, 16 * 16);
    let normal_readback = ReadbackBuffer::new(&harness.ctx, 16 * 16 * 8);

    let push_bytes_0 = match &plan.passes[0].commands[0] {
        PassCommand::Draw(d) => d.push_constants.clone(),
        _ => panic!("expected Draw command 0"),
    };
    let push_bytes_1 = match &plan.passes[0].commands[1] {
        PassCommand::Draw(d) => d.push_constants.clone(),
        _ => panic!("expected Draw command 1"),
    };

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        let color_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let ds_sub = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let init_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(normal_img.image)
                .subresource_range(color_sub),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .image(ds_img.image)
                .subresource_range(ds_sub),
        ];
        let dep_init = vk::DependencyInfo::default().image_memory_barriers(&init_barriers);
        // SAFETY: Command buffer is in recording state.
        unsafe { harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep_init) };

        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(normal_img.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                },
            });
        let ds_att = vk::RenderingAttachmentInfo::default()
            .image_view(ds_img.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 0.0,
                    stencil: 0x06,
                },
            });
        let render_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 16,
                    height: 16,
                },
            })
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att))
            .depth_attachment(&ds_att)
            .stencil_attachment(&ds_att);
        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: 16,
                height: 16,
            },
        };

        // SAFETY: Pipelines, attachments, and vertex/index buffers match dynamic rendering state.
        unsafe {
            harness.ctx.device.cmd_begin_rendering(cmd, &render_info);
            harness.ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
            harness.ctx.device.cmd_set_scissor(cmd, 0, &[scissor]);
            harness
                .ctx
                .device
                .cmd_bind_index_buffer(cmd, ibo.buffer, 0, vk::IndexType::UINT32);

            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                compiled[0].pipeline,
            );
            harness
                .ctx
                .device
                .cmd_bind_vertex_buffers(cmd, 0, &[left_vbo.buffer], &[0]);
            harness.ctx.device.cmd_push_constants(
                cmd,
                compiled[0].layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                &push_bytes_0,
            );
            harness.ctx.device.cmd_draw_indexed(cmd, 6, 1, 0, 0, 0);

            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                compiled[1].pipeline,
            );
            harness
                .ctx
                .device
                .cmd_bind_vertex_buffers(cmd, 0, &[right_vbo.buffer], &[0]);
            harness.ctx.device.cmd_push_constants(
                cmd,
                compiled[1].layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                &push_bytes_1,
            );
            harness.ctx.device.cmd_draw_indexed(cmd, 6, 1, 0, 0, 0);

            harness.ctx.device.cmd_end_rendering(cmd);
        }

        let copy_barriers = [
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(normal_img.image)
                .subresource_range(color_sub),
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(ds_img.image)
                .subresource_range(ds_sub),
        ];
        let dep_copy = vk::DependencyInfo::default().image_memory_barriers(&copy_barriers);
        let stencil_region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::STENCIL,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: 16,
                height: 16,
                depth: 1,
            });
        let normal_region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: 16,
                height: 16,
                depth: 1,
            });
        // SAFETY: Both images are in TRANSFER_SRC_OPTIMAL and readback buffers have exact sizes.
        unsafe {
            harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep_copy);
            harness.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                ds_img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                stencil_readback.buffer,
                &[stencil_region],
            );
            harness.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                normal_img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                normal_readback.buffer,
                &[normal_region],
            );
        }
        Ok(())
    })
    .expect("submit DepthNormalPrepassPart decal stencil hook pass");

    let stencil_bytes = stencil_readback.read_bytes(&harness.ctx.device);
    let left_stencil = stencil_bytes[8 * 16 + 4];
    let right_stencil = stencil_bytes[8 * 16 + 12];
    assert_eq!(
        left_stencil, 0x07,
        "layer 0 (decal receiver) must set bit0 while preserving 0x06 -> 0x07"
    );
    assert_eq!(
        right_stencil, 0x06,
        "layer 1 (decal excluded) must clear bit0 while preserving 0x06 -> 0x06"
    );

    let normal_bytes = normal_readback.read_bytes(&harness.ctx.device);
    let normal_u16: &[u16] = bytemuck::cast_slice(&normal_bytes);
    for (label, px_idx) in [("left_receive", 8 * 16 + 4), ("right_exclude", 8 * 16 + 12)] {
        let base = px_idx * 4;
        let roughness = f16_to_f32(normal_u16[base + 2]);
        let packed_flags = f16_to_f32(normal_u16[base + 3]);
        assert!(
            (roughness - expected_roughness).abs() < 0.01,
            "{label} roughness mismatch: got {roughness}, expected {expected_roughness}"
        );
        assert_eq!(
            unpack_surface_shading_flags(packed_flags),
            expected_flags,
            "{label} 10-bit SurfaceShadingFlags contract must remain intact"
        );
    }

    // SAFETY: Wait idle before destroying prepass test pipelines and layouts.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
    }
    pipeline_cache.destroy(&harness.ctx.device);
    for layout in temp_layouts {
        // SAFETY: Layouts are no longer referenced after pipeline_cache.destroy().
        unsafe { harness.ctx.device.destroy_pipeline_layout(layout, None) };
    }
    left_vbo.destroy(&harness.ctx.device);
    right_vbo.destroy(&harness.ctx.device);
    ibo.destroy(&harness.ctx.device);
    normal_img.destroy(&harness.ctx.device);
    ds_img.destroy(&harness.ctx.device);
    stencil_readback.destroy(&harness.ctx.device);
    normal_readback.destroy(&harness.ctx.device);
    harness.finish_and_assert_zero_vvl_errors(pool);
}

#[rustfmt::skip]
const DECAL_EVAL_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x00000025, 0x00000000, 0x00020011, 0x0000114b, 0x00020011,
    0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0009000f, 0x00000000, 0x00000001, 0x6e69616d,
    0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00000005, 0x00030003, 0x0000000b, 0x00000001,
    0x00030005, 0x00000006, 0x00736f70, 0x00080005, 0x00000003, 0x72746e65, 0x696f5079, 0x6150746e,
    0x5f6d6172, 0x6e69616d, 0x0076752e, 0x00040005, 0x00000001, 0x6e69616d, 0x00000000, 0x00040047,
    0x00000005, 0x0000000b, 0x00001148, 0x00040047, 0x00000004, 0x0000000b, 0x0000002a, 0x00040047,
    0x00000002, 0x0000000b, 0x00000000, 0x00040047, 0x00000003, 0x0000001e, 0x00000000, 0x00020013,
    0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00030016, 0x00000009, 0x00000020, 0x00040017,
    0x0000000a, 0x00000009, 0x00000004, 0x00040017, 0x0000000b, 0x00000009, 0x00000002, 0x00040015,
    0x0000000c, 0x00000020, 0x00000001, 0x00040020, 0x0000000d, 0x00000001, 0x0000000c, 0x00040015,
    0x0000000e, 0x00000020, 0x00000000, 0x00020014, 0x0000000f, 0x0004002b, 0x0000000e, 0x00000010,
    0x00000001, 0x0004002b, 0x00000009, 0x00000011, 0xbf800000, 0x0004002b, 0x00000009, 0x00000012,
    0x40400000, 0x0004002b, 0x0000000e, 0x00000013, 0x00000002, 0x0004002b, 0x00000009, 0x00000014,
    0x3f000000, 0x0004002b, 0x00000009, 0x00000015, 0x3f800000, 0x00040020, 0x00000016, 0x00000003,
    0x0000000a, 0x00040020, 0x00000017, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000d, 0x00000005,
    0x00000001, 0x0004003b, 0x0000000d, 0x00000004, 0x00000001, 0x0004003b, 0x00000016, 0x00000002,
    0x00000003, 0x0004003b, 0x00000017, 0x00000003, 0x00000003, 0x0005002c, 0x0000000b, 0x00000018,
    0x00000014, 0x00000014, 0x00050036, 0x00000007, 0x00000001, 0x00000000, 0x00000008, 0x000200f8,
    0x00000019, 0x0004003d, 0x0000000c, 0x0000001a, 0x00000005, 0x0004003d, 0x0000000c, 0x0000001b,
    0x00000004, 0x00050082, 0x0000000c, 0x0000001c, 0x0000001b, 0x0000001a, 0x0004007c, 0x0000000e,
    0x0000001d, 0x0000001c, 0x000500aa, 0x0000000f, 0x0000001e, 0x0000001d, 0x00000010, 0x000600a9,
    0x00000009, 0x0000001f, 0x0000001e, 0x00000012, 0x00000011, 0x000500aa, 0x0000000f, 0x00000020,
    0x0000001d, 0x00000013, 0x000600a9, 0x00000009, 0x00000021, 0x00000020, 0x00000012, 0x00000011,
    0x00050050, 0x0000000b, 0x00000006, 0x0000001f, 0x00000021, 0x00060050, 0x0000000a, 0x00000022,
    0x00000006, 0x00000014, 0x00000015, 0x0005008e, 0x0000000b, 0x00000023, 0x00000006, 0x00000014,
    0x00050081, 0x0000000b, 0x00000024, 0x00000023, 0x00000018, 0x0003003e, 0x00000002, 0x00000022,
    0x0003003e, 0x00000003, 0x00000024, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const DECAL_EVAL_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x000001eb, 0x00000000, 0x00020011, 0x000014b6, 0x00020011,
    0x000014b5, 0x00020011, 0x000014bc, 0x00020011, 0x000014bb, 0x00020011, 0x00000001, 0x000b000a,
    0x5f565053, 0x5f52484b, 0x726f7473, 0x5f656761, 0x66667562, 0x735f7265, 0x61726f74, 0x635f6567,
    0x7373616c, 0x00000000, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000,
    0x0003000e, 0x00000000, 0x00000001, 0x000f000f, 0x00000004, 0x00000002, 0x6e69616d, 0x00000000,
    0x00000003, 0x00000004, 0x00000005, 0x00000006, 0x00000007, 0x00000008, 0x00000009, 0x0000000a,
    0x0000000b, 0x0000000c, 0x00030010, 0x00000002, 0x00000007, 0x00030003, 0x0000000b, 0x00000001,
    0x00090005, 0x0000000d, 0x6c617645, 0x68737550, 0x736e6f43, 0x746e6174, 0x74735f73, 0x30333464,
    0x00000000, 0x00080006, 0x0000000d, 0x00000000, 0x6c726f77, 0x6f705f64, 0x696c5f73, 0x7261656e,
    0x00007a5f, 0x00070006, 0x0000000d, 0x00000001, 0x65736162, 0x626c615f, 0x5f6f6465, 0x00646170,
    0x00070006, 0x0000000d, 0x00000002, 0x65736162, 0x726f6e5f, 0x5f6c616d, 0x00646170, 0x00080006,
    0x0000000d, 0x00000003, 0x61636564, 0x75625f6c, 0x72656666, 0x6e61685f, 0x00656c64, 0x00090006,
    0x0000000d, 0x00000004, 0x64616568, 0x625f7265, 0x65666675, 0x61685f72, 0x656c646e, 0x00000000,
    0x00080006, 0x0000000d, 0x00000005, 0x65646e69, 0x75625f78, 0x72656666, 0x6e61685f, 0x00656c64,
    0x00070006, 0x0000000d, 0x00000006, 0x6574616d, 0x6c616972, 0x616c665f, 0x00007367, 0x00080006,
    0x0000000d, 0x00000007, 0x74736e69, 0x65636e61, 0x79616c5f, 0x6d5f7265, 0x006b7361, 0x00060006,
    0x0000000d, 0x00000008, 0x7261656e, 0x616c705f, 0x0000656e, 0x00060006, 0x0000000d, 0x00000009,
    0x5f726166, 0x6e616c70, 0x00000065, 0x00050006, 0x0000000d, 0x0000000a, 0x6461705f, 0x00000030,
    0x00030005, 0x00000003, 0x00006370, 0x00030005, 0x0000000c, 0x00007675, 0x00070005, 0x0000000e,
    0x44757047, 0x6c616365, 0x61746144, 0x6474735f, 0x00303334, 0x00080006, 0x0000000e, 0x00000000,
    0x6c726f77, 0x6f745f64, 0x6365645f, 0x725f6c61, 0x0030776f, 0x00080006, 0x0000000e, 0x00000001,
    0x6c726f77, 0x6f745f64, 0x6365645f, 0x725f6c61, 0x0031776f, 0x00080006, 0x0000000e, 0x00000002,
    0x6c726f77, 0x6f745f64, 0x6365645f, 0x725f6c61, 0x0032776f, 0x00060006, 0x0000000e, 0x00000003,
    0x65626c61, 0x745f6f64, 0x00746e69, 0x00080006, 0x0000000e, 0x00000004, 0x73696d65, 0x65766973,
    0x7274735f, 0x74676e65, 0x00000068, 0x00060006, 0x0000000e, 0x00000005, 0x5f786574, 0x646e6168,
    0x0073656c, 0x00070006, 0x0000000e, 0x00000006, 0x66727573, 0x5f656361, 0x61726170, 0x0000736d,
    0x00050006, 0x0000000e, 0x00000007, 0x6174656d, 0x00000000, 0x00070005, 0x0000000f, 0x75727453,
    0x72757463, 0x75426465, 0x72656666, 0x00000000, 0x00060006, 0x0000000f, 0x00000000, 0x656d5f5f,
    0x7265626d, 0x00000030, 0x00060005, 0x00000004, 0x646e6962, 0x7373656c, 0x6365645f, 0x00736c61,
    0x00090005, 0x00000010, 0x61636544, 0x756c436c, 0x72657473, 0x64616548, 0x735f7265, 0x33346474,
    0x00000030, 0x00050006, 0x00000010, 0x00000000, 0x7366666f, 0x00007465, 0x00050006, 0x00000010,
    0x00000001, 0x6e756f63, 0x00000074, 0x00070005, 0x00000011, 0x75727453, 0x72757463, 0x75426465,
    0x72656666, 0x00000000, 0x00060006, 0x00000011, 0x00000000, 0x656d5f5f, 0x7265626d, 0x00000030,
    0x00070005, 0x00000005, 0x646e6962, 0x7373656c, 0x6165685f, 0x73726564, 0x00000000, 0x00070005,
    0x00000012, 0x75727453, 0x72757463, 0x75426465, 0x72656666, 0x00000000, 0x00060006, 0x00000012,
    0x00000000, 0x656d5f5f, 0x7265626d, 0x00000030, 0x00070005, 0x00000006, 0x646e6962, 0x7373656c,
    0x646e695f, 0x73656369, 0x00000000, 0x00070005, 0x00000007, 0x646e6962, 0x7373656c, 0x7865745f,
    0x65727574, 0x00000073, 0x00070005, 0x00000008, 0x646e6962, 0x7373656c, 0x6d61735f, 0x72656c70,
    0x00000073, 0x000c0005, 0x00000009, 0x72746e65, 0x696f5079, 0x6150746e, 0x5f6d6172, 0x6e69616d,
    0x74756f2e, 0x626c615f, 0x5f6f6465, 0x67696577, 0x00007468, 0x000b0005, 0x0000000a, 0x72746e65,
    0x696f5079, 0x6150746e, 0x5f6d6172, 0x6e69616d, 0x74756f2e, 0x726f6e5f, 0x5f6c616d, 0x00646170,
    0x000d0005, 0x0000000b, 0x72746e65, 0x696f5079, 0x6150746e, 0x5f6d6172, 0x6e69616d, 0x74756f2e,
    0x696d655f, 0x76697373, 0x6f745f65, 0x725f6e6f, 0x00000000, 0x00040005, 0x00000002, 0x6e69616d,
    0x00000000, 0x00030047, 0x0000000d, 0x00000002, 0x00050048, 0x0000000d, 0x00000000, 0x00000023,
    0x00000000, 0x00050048, 0x0000000d, 0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x0000000d,
    0x00000002, 0x00000023, 0x00000020, 0x00050048, 0x0000000d, 0x00000003, 0x00000023, 0x00000030,
    0x00050048, 0x0000000d, 0x00000004, 0x00000023, 0x00000034, 0x00050048, 0x0000000d, 0x00000005,
    0x00000023, 0x00000038, 0x00050048, 0x0000000d, 0x00000006, 0x00000023, 0x0000003c, 0x00050048,
    0x0000000d, 0x00000007, 0x00000023, 0x00000040, 0x00050048, 0x0000000d, 0x00000008, 0x00000023,
    0x00000044, 0x00050048, 0x0000000d, 0x00000009, 0x00000023, 0x00000048, 0x00050048, 0x0000000d,
    0x0000000a, 0x00000023, 0x0000004c, 0x00040047, 0x0000000c, 0x0000001e, 0x00000000, 0x00050048,
    0x0000000e, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000e, 0x00000001, 0x00000023,
    0x00000010, 0x00050048, 0x0000000e, 0x00000002, 0x00000023, 0x00000020, 0x00050048, 0x0000000e,
    0x00000003, 0x00000023, 0x00000030, 0x00050048, 0x0000000e, 0x00000004, 0x00000023, 0x00000040,
    0x00050048, 0x0000000e, 0x00000005, 0x00000023, 0x00000050, 0x00050048, 0x0000000e, 0x00000006,
    0x00000023, 0x00000060, 0x00050048, 0x0000000e, 0x00000007, 0x00000023, 0x00000070, 0x00040047,
    0x00000013, 0x00000006, 0x00000080, 0x00030047, 0x0000000f, 0x00000002, 0x00050048, 0x0000000f,
    0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000004, 0x00000021, 0x00000002, 0x00040047,
    0x00000004, 0x00000022, 0x00000000, 0x00030047, 0x00000004, 0x00000018, 0x00050048, 0x00000010,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000010, 0x00000001, 0x00000023, 0x00000004,
    0x00040047, 0x00000014, 0x00000006, 0x00000008, 0x00030047, 0x00000011, 0x00000002, 0x00050048,
    0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000005, 0x00000021, 0x00000002,
    0x00040047, 0x00000005, 0x00000022, 0x00000000, 0x00030047, 0x00000005, 0x00000018, 0x00040047,
    0x00000015, 0x00000006, 0x00000004, 0x00030047, 0x00000012, 0x00000002, 0x00050048, 0x00000012,
    0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000006, 0x00000021, 0x00000002, 0x00040047,
    0x00000006, 0x00000022, 0x00000000, 0x00030047, 0x00000006, 0x00000018, 0x00040047, 0x00000016,
    0x00000006, 0x00000008, 0x00040047, 0x00000017, 0x00000006, 0x00000004, 0x00040047, 0x00000018,
    0x00000006, 0x00000080, 0x00040047, 0x00000007, 0x00000021, 0x00000000, 0x00040047, 0x00000007,
    0x00000022, 0x00000000, 0x00040047, 0x00000008, 0x00000021, 0x00000001, 0x00040047, 0x00000008,
    0x00000022, 0x00000000, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000a,
    0x0000001e, 0x00000001, 0x00040047, 0x0000000b, 0x0000001e, 0x00000002, 0x00030047, 0x00000019,
    0x000014b4, 0x00030047, 0x0000001a, 0x000014b4, 0x00030047, 0x0000001b, 0x000014b4, 0x00030047,
    0x0000001c, 0x000014b4, 0x00030047, 0x0000001d, 0x000014b4, 0x00030047, 0x0000001e, 0x000014b4,
    0x00030047, 0x0000001f, 0x000014b4, 0x00030047, 0x00000020, 0x000014b4, 0x00030047, 0x00000021,
    0x000014b4, 0x00030047, 0x00000022, 0x000014b4, 0x00030047, 0x00000023, 0x000014b4, 0x00030047,
    0x00000024, 0x000014b4, 0x00030047, 0x00000025, 0x000014b4, 0x00030047, 0x00000026, 0x000014b4,
    0x00030047, 0x00000027, 0x000014b4, 0x00020013, 0x00000028, 0x00030021, 0x00000029, 0x00000028,
    0x00030016, 0x0000002a, 0x00000020, 0x00040017, 0x0000002b, 0x0000002a, 0x00000003, 0x00040017,
    0x0000002c, 0x0000002a, 0x00000004, 0x00040015, 0x0000002d, 0x00000020, 0x00000000, 0x000d001e,
    0x0000000d, 0x0000002c, 0x0000002c, 0x0000002c, 0x0000002d, 0x0000002d, 0x0000002d, 0x0000002d,
    0x0000002d, 0x0000002a, 0x0000002a, 0x0000002d, 0x00040020, 0x0000002e, 0x00000009, 0x0000000d,
    0x00040015, 0x0000002f, 0x00000020, 0x00000001, 0x0004002b, 0x0000002f, 0x00000030, 0x00000001,
    0x00040020, 0x00000031, 0x00000009, 0x0000002c, 0x0004002b, 0x0000002f, 0x00000032, 0x00000002,
    0x0004002b, 0x0000002f, 0x00000033, 0x00000000, 0x00020014, 0x00000034, 0x0004002b, 0x0000002a,
    0x00000035, 0x3727c5ac, 0x0004002b, 0x0000002a, 0x00000036, 0x00000000, 0x0004002b, 0x0000002a,
    0x00000037, 0x3f800000, 0x0006002c, 0x0000002b, 0x00000038, 0x00000036, 0x00000037, 0x00000036,
    0x0004002b, 0x0000002f, 0x00000039, 0x00000003, 0x0004002b, 0x0000002f, 0x0000003a, 0x00000004,
    0x0004002b, 0x0000002f, 0x0000003b, 0x00000005, 0x0004002b, 0x0000002f, 0x0000003c, 0x00000006,
    0x0006002c, 0x0000002b, 0x0000003d, 0x00000037, 0x00000037, 0x00000037, 0x0004002b, 0x0000002f,
    0x0000003e, 0x00000007, 0x0004002b, 0x0000002a, 0x0000003f, 0x3f000000, 0x0006002c, 0x0000002b,
    0x00000040, 0x00000036, 0x00000036, 0x00000036, 0x0004002b, 0x0000002f, 0x00000041, 0x00000008,
    0x00040020, 0x00000042, 0x00000009, 0x0000002a, 0x0004002b, 0x0000002f, 0x00000043, 0x00000009,
    0x00040020, 0x00000044, 0x00000009, 0x0000002d, 0x00040017, 0x00000045, 0x0000002a, 0x00000002,
    0x00040020, 0x00000046, 0x00000001, 0x00000045, 0x00040017, 0x00000047, 0x0000002d, 0x00000004,
    0x000a001e, 0x0000000e, 0x0000002c, 0x0000002c, 0x0000002c, 0x0000002c, 0x0000002c, 0x00000047,
    0x0000002c, 0x00000047, 0x0003001d, 0x00000013, 0x0000000e, 0x0003001e, 0x0000000f, 0x00000013,
    0x0003001d, 0x00000048, 0x0000000f, 0x00040020, 0x00000049, 0x0000000c, 0x00000048, 0x0004001e,
    0x00000010, 0x0000002d, 0x0000002d, 0x0003001d, 0x00000014, 0x00000010, 0x0003001e, 0x00000011,
    0x00000014, 0x0003001d, 0x0000004a, 0x00000011, 0x00040020, 0x0000004b, 0x0000000c, 0x0000004a,
    0x0003001d, 0x00000015, 0x0000002d, 0x0003001e, 0x00000012, 0x00000015, 0x0003001d, 0x0000004c,
    0x00000012, 0x00040020, 0x0000004d, 0x0000000c, 0x0000004c, 0x0004002b, 0x0000002d, 0x0000004e,
    0x00000008, 0x0004002b, 0x0000002d, 0x0000004f, 0x00000000, 0x0005002c, 0x00000045, 0x00000050,
    0x00000036, 0x00000036, 0x0005002c, 0x00000045, 0x00000051, 0x00000037, 0x00000037, 0x0004002b,
    0x0000002a, 0x00000052, 0x41800000, 0x0004002b, 0x0000002d, 0x00000053, 0x0000000f, 0x0004002b,
    0x0000002a, 0x00000054, 0x41100000, 0x0004002b, 0x0000002a, 0x00000055, 0x38d1b717, 0x0004002b,
    0x0000002a, 0x00000056, 0x41c00000, 0x0004002b, 0x0000002d, 0x00000057, 0x00000017, 0x0004002b,
    0x0000002d, 0x00000058, 0x00000010, 0x0004002b, 0x0000002d, 0x00000059, 0x00000090, 0x00040020,
    0x00000016, 0x0000000c, 0x00000010, 0x0004002b, 0x0000002d, 0x0000005a, 0x00000020, 0x0006002c,
    0x0000002b, 0x0000005b, 0x00000036, 0x00000037, 0x00000036, 0x00040020, 0x00000017, 0x0000000c,
    0x0000002d, 0x00040020, 0x00000018, 0x0000000c, 0x0000000e, 0x00030029, 0x00000034, 0x0000005c,
    0x0006002c, 0x0000002b, 0x0000005d, 0x00000036, 0x00000037, 0x00000036, 0x0004002b, 0x0000002a,
    0x0000005e, 0xbf7fbe77, 0x0004002b, 0x0000002a, 0x0000005f, 0x3dcccccd, 0x0004002b, 0x0000002d,
    0x00000060, 0xffffffff, 0x00090019, 0x00000061, 0x0000002a, 0x00000001, 0x00000002, 0x00000000,
    0x00000000, 0x00000001, 0x00000000, 0x0003001d, 0x00000062, 0x00000061, 0x00040020, 0x00000063,
    0x00000000, 0x00000062, 0x00040020, 0x00000064, 0x00000000, 0x00000061, 0x0002001a, 0x00000065,
    0x0003001d, 0x00000066, 0x00000065, 0x00040020, 0x00000067, 0x00000000, 0x00000066, 0x00040020,
    0x00000068, 0x00000000, 0x00000065, 0x0003001b, 0x00000069, 0x00000061, 0x0007002c, 0x0000002c,
    0x0000006a, 0x00000037, 0x00000037, 0x00000037, 0x00000037, 0x0004002b, 0x0000002d, 0x0000006b,
    0x00000002, 0x0004002b, 0x0000002d, 0x0000006c, 0x00000003, 0x0003002a, 0x00000034, 0x0000006d,
    0x0006002c, 0x0000002b, 0x0000006e, 0x00000037, 0x00000036, 0x00000036, 0x0006002c, 0x0000002b,
    0x0000006f, 0x00000036, 0x00000036, 0x00000037, 0x0007002c, 0x0000002c, 0x00000070, 0x0000003f,
    0x0000003f, 0x00000037, 0x00000037, 0x0004002b, 0x0000002a, 0x00000071, 0x40000000, 0x0004002b,
    0x0000002d, 0x00000072, 0x00000004, 0x0004002b, 0x0000002d, 0x00000073, 0x00000001, 0x00040020,
    0x00000074, 0x00000003, 0x0000002c, 0x0004003b, 0x0000002e, 0x00000003, 0x00000009, 0x0004003b,
    0x00000046, 0x0000000c, 0x00000001, 0x0004003b, 0x00000049, 0x00000004, 0x0000000c, 0x0004003b,
    0x0000004b, 0x00000005, 0x0000000c, 0x0004003b, 0x0000004d, 0x00000006, 0x0000000c, 0x0004003b,
    0x00000063, 0x00000007, 0x00000000, 0x0004003b, 0x00000067, 0x00000008, 0x00000000, 0x0004003b,
    0x00000074, 0x00000009, 0x00000003, 0x0004003b, 0x00000074, 0x0000000a, 0x00000003, 0x0004003b,
    0x00000074, 0x0000000b, 0x00000003, 0x0005002c, 0x00000045, 0x00000075, 0x0000003f, 0x0000003f,
    0x00040020, 0x00000076, 0x0000000c, 0x0000002c, 0x0004002b, 0x0000002d, 0x00000077, 0x00000005,
    0x00040020, 0x00000078, 0x0000000c, 0x00000047, 0x0004002b, 0x0000002d, 0x00000079, 0x00000006,
    0x0004002b, 0x0000002d, 0x0000007a, 0x00000007, 0x00050036, 0x00000028, 0x00000002, 0x00000000,
    0x00000029, 0x000200f8, 0x0000007b, 0x00050041, 0x00000031, 0x0000007c, 0x00000003, 0x00000030,
    0x0004003d, 0x0000002c, 0x0000007d, 0x0000007c, 0x0008004f, 0x0000002b, 0x0000007e, 0x0000007d,
    0x0000007d, 0x00000000, 0x00000001, 0x00000002, 0x00050041, 0x00000031, 0x0000007f, 0x00000003,
    0x00000032, 0x0004003d, 0x0000002c, 0x00000080, 0x0000007f, 0x0008004f, 0x0000002b, 0x00000081,
    0x00000080, 0x00000080, 0x00000000, 0x00000001, 0x00000002, 0x0006000c, 0x0000002a, 0x00000082,
    0x00000001, 0x00000042, 0x00000081, 0x000500ba, 0x00000034, 0x00000083, 0x00000082, 0x00000035,
    0x000300f7, 0x00000084, 0x00000000, 0x000400fa, 0x00000083, 0x00000085, 0x00000086, 0x000200f8,
    0x00000085, 0x00060050, 0x0000002b, 0x00000087, 0x00000082, 0x00000082, 0x00000082, 0x00050088,
    0x0000002b, 0x00000088, 0x00000081, 0x00000087, 0x000200f9, 0x00000084, 0x000200f8, 0x00000086,
    0x000200f9, 0x00000084, 0x000200f8, 0x00000084, 0x000700f5, 0x0000002b, 0x00000089, 0x00000038,
    0x00000086, 0x00000088, 0x00000085, 0x00050041, 0x00000031, 0x0000008a, 0x00000003, 0x00000033,
    0x0004003d, 0x0000002c, 0x0000008b, 0x0000008a, 0x0008004f, 0x0000002b, 0x0000008c, 0x0000008b,
    0x0000008b, 0x00000000, 0x00000001, 0x00000002, 0x00050051, 0x0000002a, 0x0000008d, 0x0000008b,
    0x00000003, 0x00050041, 0x00000042, 0x0000008e, 0x00000003, 0x00000041, 0x0004003d, 0x0000002a,
    0x0000008f, 0x0000008e, 0x00050041, 0x00000042, 0x00000090, 0x00000003, 0x00000043, 0x0004003d,
    0x0000002a, 0x00000091, 0x00000090, 0x00050041, 0x00000044, 0x00000092, 0x00000003, 0x0000003c,
    0x0004003d, 0x0000002d, 0x00000093, 0x00000092, 0x00050041, 0x00000044, 0x00000094, 0x00000003,
    0x0000003e, 0x0004003d, 0x0000002d, 0x00000095, 0x00000094, 0x00050041, 0x00000044, 0x00000096,
    0x00000003, 0x00000039, 0x0004003d, 0x0000002d, 0x00000097, 0x00000096, 0x00050041, 0x00000044,
    0x00000098, 0x00000003, 0x0000003a, 0x0004003d, 0x0000002d, 0x00000099, 0x00000098, 0x00050041,
    0x00000044, 0x0000009a, 0x00000003, 0x0000003b, 0x0004003d, 0x0000002d, 0x0000009b, 0x0000009a,
    0x0004003d, 0x00000045, 0x0000009c, 0x0000000c, 0x000300f7, 0x0000009d, 0x00000000, 0x000300fb,
    0x0000004f, 0x0000009e, 0x000200f8, 0x0000009e, 0x000500c7, 0x0000002d, 0x0000009f, 0x00000093,
    0x0000004e, 0x000500aa, 0x00000034, 0x000000a0, 0x0000009f, 0x0000004f, 0x000300f7, 0x000000a1,
    0x00000000, 0x000400fa, 0x000000a0, 0x000000a2, 0x000000a1, 0x000200f8, 0x000000a2, 0x000200f9,
    0x0000009d, 0x000200f8, 0x000000a1, 0x0008000c, 0x00000045, 0x000000a3, 0x00000001, 0x0000002b,
    0x0000009c, 0x00000050, 0x00000051, 0x00050051, 0x0000002a, 0x000000a4, 0x000000a3, 0x00000000,
    0x00050085, 0x0000002a, 0x000000a5, 0x000000a4, 0x00000052, 0x0006000c, 0x0000002a, 0x000000a6,
    0x00000001, 0x00000008, 0x000000a5, 0x0004006d, 0x0000002d, 0x000000a7, 0x000000a6, 0x0007000c,
    0x0000002d, 0x000000a8, 0x00000001, 0x00000026, 0x000000a7, 0x00000053, 0x00050051, 0x0000002a,
    0x000000a9, 0x000000a3, 0x00000001, 0x00050085, 0x0000002a, 0x000000aa, 0x000000a9, 0x00000054,
    0x0006000c, 0x0000002a, 0x000000ab, 0x00000001, 0x00000008, 0x000000aa, 0x0004006d, 0x0000002d,
    0x000000ac, 0x000000ab, 0x0007000c, 0x0000002d, 0x000000ad, 0x00000001, 0x00000026, 0x000000ac,
    0x0000004e, 0x0007000c, 0x0000002a, 0x000000ae, 0x00000001, 0x00000050, 0x0000008f, 0x00000035,
    0x00050081, 0x0000002a, 0x000000af, 0x000000ae, 0x00000055, 0x0007000c, 0x0000002a, 0x000000b0,
    0x00000001, 0x00000050, 0x00000091, 0x000000af, 0x0008000c, 0x0000002a, 0x000000b1, 0x00000001,
    0x0000002b, 0x0000008d, 0x000000ae, 0x000000b0, 0x00050088, 0x0000002a, 0x000000b2, 0x000000b1,
    0x000000ae, 0x0006000c, 0x0000002a, 0x000000b3, 0x00000001, 0x0000001c, 0x000000b2, 0x00050088,
    0x0000002a, 0x000000b4, 0x000000b0, 0x000000ae, 0x0006000c, 0x0000002a, 0x000000b5, 0x00000001,
    0x0000001c, 0x000000b4, 0x0007000c, 0x0000002a, 0x000000b6, 0x00000001, 0x00000050, 0x000000b5,
    0x00000035, 0x00050088, 0x0000002a, 0x000000b7, 0x000000b3, 0x000000b6, 0x0008000c, 0x0000002a,
    0x000000b8, 0x00000001, 0x0000002b, 0x000000b7, 0x00000036, 0x00000037, 0x00050085, 0x0000002a,
    0x000000b9, 0x000000b8, 0x00000056, 0x0006000c, 0x0000002a, 0x000000ba, 0x00000001, 0x00000008,
    0x000000b9, 0x0007000c, 0x0000002a, 0x000000bb, 0x00000001, 0x00000050, 0x000000ba, 0x00000036,
    0x0004006d, 0x0000002d, 0x000000bc, 0x000000bb, 0x0007000c, 0x0000002d, 0x000000bd, 0x00000001,
    0x00000026, 0x000000bc, 0x00000057, 0x00050084, 0x0000002d, 0x000000be, 0x000000ad, 0x00000058,
    0x00050080, 0x0000002d, 0x000000bf, 0x000000a8, 0x000000be, 0x00050084, 0x0000002d, 0x000000c0,
    0x000000bd, 0x00000059, 0x00050080, 0x0000002d, 0x000000c1, 0x000000bf, 0x000000c0, 0x00070041,
    0x00000016, 0x00000019, 0x00000005, 0x00000099, 0x00000033, 0x000000c1, 0x00050041, 0x00000017,
    0x000000c2, 0x00000019, 0x0000004f, 0x0004003d, 0x0000002d, 0x000000c3, 0x000000c2, 0x00050041,
    0x00000017, 0x000000c4, 0x00000019, 0x00000073, 0x0004003d, 0x0000002d, 0x000000c5, 0x000000c4,
    0x0007000c, 0x0000002d, 0x000000c6, 0x00000001, 0x00000026, 0x000000c5, 0x0000005a, 0x000500aa,
    0x00000034, 0x000000c7, 0x000000c6, 0x0000004f, 0x000300f7, 0x000000c8, 0x00000000, 0x000400fa,
    0x000000c7, 0x000000c9, 0x000000c8, 0x000200f8, 0x000000c9, 0x000200f9, 0x0000009d, 0x000200f8,
    0x000000c8, 0x0006000c, 0x0000002a, 0x000000ca, 0x00000001, 0x00000042, 0x00000089, 0x000500ba,
    0x00000034, 0x000000cb, 0x000000ca, 0x00000035, 0x000300f7, 0x000000cc, 0x00000000, 0x000400fa,
    0x000000cb, 0x000000cd, 0x000000ce, 0x000200f8, 0x000000cd, 0x00060050, 0x0000002b, 0x000000cf,
    0x000000ca, 0x000000ca, 0x000000ca, 0x00050088, 0x0000002b, 0x000000d0, 0x00000089, 0x000000cf,
    0x000200f9, 0x000000cc, 0x000200f8, 0x000000ce, 0x000200f9, 0x000000cc, 0x000200f8, 0x000000cc,
    0x000700f5, 0x0000002b, 0x000000d1, 0x0000005b, 0x000000ce, 0x000000d0, 0x000000cd, 0x000200f9,
    0x000000d2, 0x000200f8, 0x000000d2, 0x000700f5, 0x0000002b, 0x000000d3, 0x0000007e, 0x000000cc,
    0x000000d4, 0x000000d5, 0x000700f5, 0x0000002b, 0x000000d6, 0x000000d1, 0x000000cc, 0x000000d7,
    0x000000d5, 0x000700f5, 0x0000002b, 0x000000d8, 0x00000040, 0x000000cc, 0x000000d9, 0x000000d5,
    0x000700f5, 0x0000002b, 0x000000da, 0x0000003d, 0x000000cc, 0x000000db, 0x000000d5, 0x000700f5,
    0x0000002a, 0x000000dc, 0x00000036, 0x000000cc, 0x000000dd, 0x000000d5, 0x000700f5, 0x0000002d,
    0x000000de, 0x000000df, 0x000000d5, 0x0000004f, 0x000000cc, 0x000400f6, 0x000000e0, 0x000000d5,
    0x00000000, 0x000200f9, 0x000000e1, 0x000200f8, 0x000000e1, 0x000300f7, 0x000000e2, 0x00000000,
    0x000300fb, 0x00000033, 0x000000e3, 0x000200f8, 0x000000e3, 0x000500b0, 0x00000034, 0x000000e4,
    0x000000de, 0x000000c6, 0x000300f7, 0x000000e5, 0x00000000, 0x000400fa, 0x000000e4, 0x000000e5,
    0x000000e0, 0x000200f8, 0x000000e5, 0x00050080, 0x0000002d, 0x0000001a, 0x000000c3, 0x000000de,
    0x00070041, 0x00000017, 0x0000001b, 0x00000006, 0x0000009b, 0x00000033, 0x0000001a, 0x0004003d,
    0x0000002d, 0x0000001c, 0x0000001b, 0x00070041, 0x00000018, 0x0000001d, 0x00000004, 0x00000097,
    0x00000033, 0x0000001c, 0x00050041, 0x00000076, 0x000000e6, 0x0000001d, 0x0000004f, 0x0004003d,
    0x0000002c, 0x000000e7, 0x000000e6, 0x00050041, 0x00000076, 0x000000e8, 0x0000001d, 0x00000073,
    0x0004003d, 0x0000002c, 0x000000e9, 0x000000e8, 0x00050041, 0x00000076, 0x000000ea, 0x0000001d,
    0x0000006b, 0x0004003d, 0x0000002c, 0x000000eb, 0x000000ea, 0x00050041, 0x00000076, 0x000000ec,
    0x0000001d, 0x0000006c, 0x0004003d, 0x0000002c, 0x000000ed, 0x000000ec, 0x00050041, 0x00000076,
    0x000000ee, 0x0000001d, 0x00000072, 0x0004003d, 0x0000002c, 0x000000ef, 0x000000ee, 0x00050041,
    0x00000078, 0x000000f0, 0x0000001d, 0x00000077, 0x0004003d, 0x00000047, 0x000000f1, 0x000000f0,
    0x00050041, 0x00000076, 0x000000f2, 0x0000001d, 0x00000079, 0x0004003d, 0x0000002c, 0x000000f3,
    0x000000f2, 0x00050041, 0x00000078, 0x000000f4, 0x0000001d, 0x0000007a, 0x0004003d, 0x00000047,
    0x000000f5, 0x000000f4, 0x00050051, 0x0000002d, 0x000000f6, 0x000000f5, 0x00000000, 0x000500c7,
    0x0000002d, 0x000000f7, 0x00000095, 0x000000f6, 0x000500aa, 0x00000034, 0x000000f8, 0x000000f7,
    0x0000004f, 0x000300f7, 0x000000f9, 0x00000000, 0x000400fa, 0x000000f8, 0x000000fa, 0x000000f9,
    0x000200f8, 0x000000fa, 0x000200f9, 0x000000e2, 0x000200f8, 0x000000f9, 0x00050050, 0x0000002c,
    0x000000fb, 0x0000008c, 0x00000037, 0x00050094, 0x0000002a, 0x000000fc, 0x000000e7, 0x000000fb,
    0x00050094, 0x0000002a, 0x000000fd, 0x000000e9, 0x000000fb, 0x00050094, 0x0000002a, 0x000000fe,
    0x000000eb, 0x000000fb, 0x00060050, 0x0000002b, 0x000000ff, 0x000000fc, 0x000000fd, 0x000000fe,
    0x0006000c, 0x0000002a, 0x00000100, 0x00000001, 0x00000004, 0x000000fc, 0x000500ba, 0x00000034,
    0x00000101, 0x00000100, 0x0000003f, 0x000300f7, 0x00000102, 0x00000000, 0x000400fa, 0x00000101,
    0x00000103, 0x00000104, 0x000200f8, 0x00000103, 0x000200f9, 0x00000102, 0x000200f8, 0x00000104,
    0x0006000c, 0x0000002a, 0x00000105, 0x00000001, 0x00000004, 0x000000fd, 0x000500ba, 0x00000034,
    0x00000106, 0x00000105, 0x0000003f, 0x000200f9, 0x00000102, 0x000200f8, 0x00000102, 0x000700f5,
    0x00000034, 0x00000107, 0x00000106, 0x00000104, 0x0000005c, 0x00000103, 0x000300f7, 0x00000108,
    0x00000000, 0x000400fa, 0x00000107, 0x00000109, 0x0000010a, 0x000200f8, 0x00000109, 0x000200f9,
    0x00000108, 0x000200f8, 0x0000010a, 0x0006000c, 0x0000002a, 0x0000010b, 0x00000001, 0x00000004,
    0x000000fe, 0x000500ba, 0x00000034, 0x0000010c, 0x0000010b, 0x0000003f, 0x000200f9, 0x00000108,
    0x000200f8, 0x00000108, 0x000700f5, 0x00000034, 0x0000010d, 0x0000010c, 0x0000010a, 0x0000005c,
    0x00000109, 0x000300f7, 0x0000010e, 0x00000000, 0x000400fa, 0x0000010d, 0x0000010f, 0x0000010e,
    0x000200f8, 0x0000010f, 0x000200f9, 0x000000e2, 0x000200f8, 0x0000010e, 0x0008004f, 0x0000002b,
    0x00000110, 0x000000e9, 0x000000e9, 0x00000000, 0x00000001, 0x00000002, 0x0006000c, 0x0000002a,
    0x00000111, 0x00000001, 0x00000042, 0x00000110, 0x000500ba, 0x00000034, 0x00000112, 0x00000111,
    0x00000035, 0x000300f7, 0x00000113, 0x00000000, 0x000400fa, 0x00000112, 0x00000114, 0x00000115,
    0x000200f8, 0x00000114, 0x00060050, 0x0000002b, 0x00000116, 0x00000111, 0x00000111, 0x00000111,
    0x00050088, 0x0000002b, 0x00000117, 0x00000110, 0x00000116, 0x000200f9, 0x00000113, 0x000200f8,
    0x00000115, 0x000200f9, 0x00000113, 0x000200f8, 0x00000113, 0x000700f5, 0x0000002b, 0x00000118,
    0x0000005d, 0x00000115, 0x00000117, 0x00000114, 0x00050094, 0x0000002a, 0x00000119, 0x000000d6,
    0x00000118, 0x00050051, 0x0000002a, 0x0000011a, 0x000000f3, 0x00000000, 0x000500b8, 0x00000034,
    0x0000011b, 0x00000119, 0x0000011a, 0x000300f7, 0x0000011c, 0x00000000, 0x000400fa, 0x0000011b,
    0x0000011d, 0x0000011c, 0x000200f8, 0x0000011d, 0x000200f9, 0x000000e2, 0x000200f8, 0x0000011c,
    0x000500ba, 0x00000034, 0x0000011e, 0x0000011a, 0x0000005e, 0x000300f7, 0x0000011f, 0x00000000,
    0x000400fa, 0x0000011e, 0x00000120, 0x00000121, 0x000200f8, 0x00000120, 0x00050081, 0x0000002a,
    0x00000122, 0x0000011a, 0x0000005f, 0x0007000c, 0x0000002a, 0x00000123, 0x00000001, 0x0000004f,
    0x00000122, 0x00000037, 0x00050081, 0x0000002a, 0x00000124, 0x0000011a, 0x00000035, 0x000500ba,
    0x00000034, 0x00000125, 0x00000123, 0x00000124, 0x000300f7, 0x00000126, 0x00000000, 0x000400fa,
    0x00000125, 0x00000127, 0x00000128, 0x000200f8, 0x00000127, 0x00050083, 0x0000002a, 0x00000129,
    0x00000119, 0x0000011a, 0x00050083, 0x0000002a, 0x0000012a, 0x00000123, 0x0000011a, 0x00050088,
    0x0000002a, 0x0000012b, 0x00000129, 0x0000012a, 0x0008000c, 0x0000002a, 0x0000012c, 0x00000001,
    0x0000002b, 0x0000012b, 0x00000036, 0x00000037, 0x000200f9, 0x00000126, 0x000200f8, 0x00000128,
    0x000200f9, 0x00000126, 0x000200f8, 0x00000126, 0x000700f5, 0x0000002a, 0x0000012d, 0x00000037,
    0x00000128, 0x0000012c, 0x00000127, 0x000200f9, 0x0000011f, 0x000200f8, 0x00000121, 0x000200f9,
    0x0000011f, 0x000200f8, 0x0000011f, 0x000700f5, 0x0000002a, 0x0000012e, 0x00000037, 0x00000121,
    0x0000012d, 0x00000126, 0x0007004f, 0x00000045, 0x0000012f, 0x000000ff, 0x000000ff, 0x00000000,
    0x00000002, 0x00050081, 0x00000045, 0x00000130, 0x0000012f, 0x00000075, 0x00050051, 0x0000002d,
    0x00000131, 0x000000f1, 0x00000003, 0x00050051, 0x0000002d, 0x00000132, 0x000000f1, 0x00000000,
    0x000300f7, 0x00000133, 0x00000000, 0x000300fb, 0x0000004f, 0x00000134, 0x000200f8, 0x00000134,
    0x000500aa, 0x00000034, 0x00000135, 0x00000132, 0x00000060, 0x000300f7, 0x00000136, 0x00000000,
    0x000400fa, 0x00000135, 0x00000137, 0x00000138, 0x000200f8, 0x00000137, 0x000200f9, 0x00000136,
    0x000200f8, 0x00000138, 0x000500aa, 0x00000034, 0x00000139, 0x00000131, 0x00000060, 0x000200f9,
    0x00000136, 0x000200f8, 0x00000136, 0x000700f5, 0x00000034, 0x0000013a, 0x00000139, 0x00000138,
    0x0000005c, 0x00000137, 0x000300f7, 0x0000013b, 0x00000000, 0x000400fa, 0x0000013a, 0x0000013c,
    0x0000013b, 0x000200f8, 0x0000013c, 0x000200f9, 0x00000133, 0x000200f8, 0x0000013b, 0x00050041,
    0x00000064, 0x0000001e, 0x00000007, 0x00000132, 0x00050041, 0x00000068, 0x0000001f, 0x00000008,
    0x00000131, 0x0004003d, 0x00000061, 0x00000020, 0x0000001e, 0x0004003d, 0x00000065, 0x00000021,
    0x0000001f, 0x00050056, 0x00000069, 0x00000022, 0x00000020, 0x00000021, 0x00070058, 0x0000002c,
    0x0000013d, 0x00000022, 0x00000130, 0x00000002, 0x00000036, 0x000200f9, 0x00000133, 0x000200f8,
    0x00000133, 0x000700f5, 0x0000002c, 0x0000013e, 0x0000006a, 0x0000013c, 0x0000013d, 0x0000013b,
    0x00050051, 0x0000002a, 0x0000013f, 0x0000013e, 0x00000003, 0x00050051, 0x0000002a, 0x00000140,
    0x000000ed, 0x00000003, 0x00050085, 0x0000002a, 0x00000141, 0x0000013f, 0x00000140, 0x00050085,
    0x0000002a, 0x00000142, 0x00000141, 0x0000012e, 0x0008000c, 0x0000002a, 0x00000143, 0x00000001,
    0x0000002b, 0x00000142, 0x00000036, 0x00000037, 0x000500bc, 0x00000034, 0x00000144, 0x00000143,
    0x00000055, 0x000300f7, 0x00000145, 0x00000000, 0x000400fa, 0x00000144, 0x00000146, 0x00000145,
    0x000200f8, 0x00000146, 0x000200f9, 0x000000e2, 0x000200f8, 0x00000145, 0x0008004f, 0x0000002b,
    0x00000147, 0x0000013e, 0x0000013e, 0x00000000, 0x00000001, 0x00000002, 0x0008004f, 0x0000002b,
    0x00000148, 0x000000ed, 0x000000ed, 0x00000000, 0x00000001, 0x00000002, 0x00050085, 0x0000002b,
    0x00000149, 0x00000147, 0x00000148, 0x00050051, 0x0000002d, 0x0000014a, 0x000000f5, 0x00000001,
    0x00050051, 0x0000002d, 0x0000014b, 0x000000f5, 0x00000003, 0x000500aa, 0x00000034, 0x0000014c,
    0x0000014a, 0x0000006b, 0x000300f7, 0x0000014d, 0x00000000, 0x000400fa, 0x0000014c, 0x0000014e,
    0x0000014f, 0x000200f8, 0x0000014e, 0x000200f9, 0x0000014d, 0x000200f8, 0x0000014f, 0x000500c7,
    0x0000002d, 0x00000150, 0x0000014b, 0x0000006b, 0x000500ab, 0x00000034, 0x00000151, 0x00000150,
    0x0000004f, 0x000200f9, 0x0000014d, 0x000200f8, 0x0000014d, 0x000700f5, 0x00000034, 0x00000152,
    0x00000151, 0x0000014f, 0x0000005c, 0x0000014e, 0x000300f7, 0x00000153, 0x00000000, 0x000400fa,
    0x00000152, 0x00000154, 0x00000155, 0x000200f8, 0x00000154, 0x000500ab, 0x00000034, 0x00000156,
    0x0000014a, 0x0000006c, 0x000200f9, 0x00000153, 0x000200f8, 0x00000155, 0x000200f9, 0x00000153,
    0x000200f8, 0x00000153, 0x000700f5, 0x00000034, 0x00000157, 0x0000006d, 0x00000155, 0x00000156,
    0x00000154, 0x000300f7, 0x00000158, 0x00000000, 0x000400fa, 0x00000157, 0x00000159, 0x00000158,
    0x000200f8, 0x00000159, 0x00050051, 0x0000002a, 0x0000015a, 0x000000f3, 0x00000001, 0x00050085,
    0x0000002a, 0x0000015b, 0x00000143, 0x0000015a, 0x0008000c, 0x0000002a, 0x0000015c, 0x00000001,
    0x0000002b, 0x0000015b, 0x00000036, 0x00000037, 0x000500ba, 0x00000034, 0x0000015d, 0x0000015c,
    0x00000055, 0x000300f7, 0x0000015e, 0x00000000, 0x000400fa, 0x0000015d, 0x0000015f, 0x0000015e,
    0x000200f8, 0x0000015f, 0x0008004f, 0x0000002b, 0x00000160, 0x000000e7, 0x000000e7, 0x00000000,
    0x00000001, 0x00000002, 0x0006000c, 0x0000002a, 0x00000161, 0x00000001, 0x00000042, 0x00000160,
    0x000500ba, 0x00000034, 0x00000162, 0x00000161, 0x00000035, 0x000300f7, 0x00000163, 0x00000000,
    0x000400fa, 0x00000162, 0x00000164, 0x00000165, 0x000200f8, 0x00000164, 0x00060050, 0x0000002b,
    0x00000166, 0x00000161, 0x00000161, 0x00000161, 0x00050088, 0x0000002b, 0x00000167, 0x00000160,
    0x00000166, 0x000200f9, 0x00000163, 0x000200f8, 0x00000165, 0x000200f9, 0x00000163, 0x000200f8,
    0x00000163, 0x000700f5, 0x0000002b, 0x00000168, 0x0000006e, 0x00000165, 0x00000167, 0x00000164,
    0x0008004f, 0x0000002b, 0x00000169, 0x000000eb, 0x000000eb, 0x00000000, 0x00000001, 0x00000002,
    0x0006000c, 0x0000002a, 0x0000016a, 0x00000001, 0x00000042, 0x00000169, 0x000500ba, 0x00000034,
    0x0000016b, 0x0000016a, 0x00000035, 0x000300f7, 0x0000016c, 0x00000000, 0x000400fa, 0x0000016b,
    0x0000016d, 0x0000016e, 0x000200f8, 0x0000016d, 0x00060050, 0x0000002b, 0x0000016f, 0x0000016a,
    0x0000016a, 0x0000016a, 0x00050088, 0x0000002b, 0x00000170, 0x00000169, 0x0000016f, 0x000200f9,
    0x0000016c, 0x000200f8, 0x0000016e, 0x000200f9, 0x0000016c, 0x000200f8, 0x0000016c, 0x000700f5,
    0x0000002b, 0x00000171, 0x0000006f, 0x0000016e, 0x00000170, 0x0000016d, 0x00050051, 0x0000002d,
    0x00000172, 0x000000f1, 0x00000001, 0x000300f7, 0x00000173, 0x00000000, 0x000300fb, 0x0000004f,
    0x00000174, 0x000200f8, 0x00000174, 0x000500aa, 0x00000034, 0x00000175, 0x00000172, 0x00000060,
    0x000300f7, 0x00000176, 0x00000000, 0x000400fa, 0x00000175, 0x00000177, 0x00000178, 0x000200f8,
    0x00000177, 0x000200f9, 0x00000176, 0x000200f8, 0x00000178, 0x000500aa, 0x00000034, 0x00000179,
    0x00000131, 0x00000060, 0x000200f9, 0x00000176, 0x000200f8, 0x00000176, 0x000700f5, 0x00000034,
    0x0000017a, 0x00000179, 0x00000178, 0x0000005c, 0x00000177, 0x000300f7, 0x0000017b, 0x00000000,
    0x000400fa, 0x0000017a, 0x0000017c, 0x0000017b, 0x000200f8, 0x0000017c, 0x000200f9, 0x00000173,
    0x000200f8, 0x0000017b, 0x00050041, 0x00000064, 0x00000023, 0x00000007, 0x00000172, 0x00050041,
    0x00000068, 0x00000024, 0x00000008, 0x00000131, 0x0004003d, 0x00000061, 0x00000025, 0x00000023,
    0x0004003d, 0x00000065, 0x00000026, 0x00000024, 0x00050056, 0x00000069, 0x00000027, 0x00000025,
    0x00000026, 0x00070058, 0x0000002c, 0x0000017d, 0x00000027, 0x00000130, 0x00000002, 0x00000036,
    0x000200f9, 0x00000173, 0x000200f8, 0x00000173, 0x000700f5, 0x0000002c, 0x0000017e, 0x00000070,
    0x0000017c, 0x0000017d, 0x0000017b, 0x0008004f, 0x0000002b, 0x0000017f, 0x0000017e, 0x0000017e,
    0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x0000002b, 0x00000180, 0x0000017f, 0x00000071,
    0x00050083, 0x0000002b, 0x00000181, 0x00000180, 0x0000003d, 0x0006000c, 0x0000002a, 0x00000182,
    0x00000001, 0x00000042, 0x00000181, 0x000500ba, 0x00000034, 0x00000183, 0x00000182, 0x00000035,
    0x000300f7, 0x00000184, 0x00000000, 0x000400fa, 0x00000183, 0x00000185, 0x00000186, 0x000200f8,
    0x00000185, 0x00060050, 0x0000002b, 0x00000187, 0x00000182, 0x00000182, 0x00000182, 0x00050088,
    0x0000002b, 0x00000188, 0x00000181, 0x00000187, 0x000200f9, 0x00000184, 0x000200f8, 0x00000186,
    0x000200f9, 0x00000184, 0x000200f8, 0x00000184, 0x000700f5, 0x0000002b, 0x00000189, 0x0000006f,
    0x00000186, 0x00000188, 0x00000185, 0x00050051, 0x0000002a, 0x0000018a, 0x00000189, 0x00000000,
    0x0005008e, 0x0000002b, 0x0000018b, 0x00000168, 0x0000018a, 0x00050051, 0x0000002a, 0x0000018c,
    0x00000189, 0x00000001, 0x0005008e, 0x0000002b, 0x0000018d, 0x00000171, 0x0000018c, 0x00050081,
    0x0000002b, 0x0000018e, 0x0000018b, 0x0000018d, 0x00050051, 0x0000002a, 0x0000018f, 0x00000189,
    0x00000002, 0x0005008e, 0x0000002b, 0x00000190, 0x00000118, 0x0000018f, 0x00050081, 0x0000002b,
    0x00000191, 0x0000018e, 0x00000190, 0x0006000c, 0x0000002a, 0x00000192, 0x00000001, 0x00000042,
    0x00000191, 0x000500ba, 0x00000034, 0x00000193, 0x00000192, 0x00000035, 0x000300f7, 0x00000194,
    0x00000000, 0x000400fa, 0x00000193, 0x00000195, 0x00000196, 0x000200f8, 0x00000195, 0x00060050,
    0x0000002b, 0x00000197, 0x00000192, 0x00000192, 0x00000192, 0x00050088, 0x0000002b, 0x00000198,
    0x00000191, 0x00000197, 0x000200f9, 0x00000194, 0x000200f8, 0x00000196, 0x000200f9, 0x00000194,
    0x000200f8, 0x00000194, 0x000700f5, 0x0000002b, 0x00000199, 0x00000118, 0x00000196, 0x00000198,
    0x00000195, 0x00060050, 0x0000002b, 0x0000019a, 0x0000015c, 0x0000015c, 0x0000015c, 0x0008000c,
    0x0000002b, 0x0000019b, 0x00000001, 0x0000002e, 0x000000d6, 0x00000199, 0x0000019a, 0x0006000c,
    0x0000002a, 0x0000019c, 0x00000001, 0x00000042, 0x0000019b, 0x000500ba, 0x00000034, 0x0000019d,
    0x0000019c, 0x00000035, 0x000300f7, 0x0000019e, 0x00000000, 0x000400fa, 0x0000019d, 0x0000019f,
    0x000001a0, 0x000200f8, 0x0000019f, 0x00060050, 0x0000002b, 0x000001a1, 0x0000019c, 0x0000019c,
    0x0000019c, 0x00050088, 0x0000002b, 0x000001a2, 0x0000019b, 0x000001a1, 0x000200f9, 0x0000019e,
    0x000200f8, 0x000001a0, 0x000200f9, 0x0000019e, 0x000200f8, 0x0000019e, 0x000700f5, 0x0000002b,
    0x000001a3, 0x000000d6, 0x000001a0, 0x000001a2, 0x0000019f, 0x000200f9, 0x0000015e, 0x000200f8,
    0x0000015e, 0x000700f5, 0x0000002b, 0x000001a4, 0x000000d6, 0x00000159, 0x000001a3, 0x0000019e,
    0x000200f9, 0x00000158, 0x000200f8, 0x00000158, 0x000700f5, 0x0000002b, 0x000001a5, 0x000000d6,
    0x00000153, 0x000001a4, 0x0000015e, 0x000500aa, 0x00000034, 0x000001a6, 0x0000014a, 0x0000004f,
    0x000300f7, 0x000001a7, 0x00000000, 0x000400fa, 0x000001a6, 0x000001a8, 0x000001a9, 0x000200f8,
    0x000001a8, 0x000500c7, 0x0000002d, 0x000001aa, 0x0000014b, 0x00000073, 0x000500ab, 0x00000034,
    0x000001ab, 0x000001aa, 0x0000004f, 0x000300f7, 0x000001ac, 0x00000000, 0x000400fa, 0x000001ab,
    0x000001ad, 0x000001ac, 0x000200f8, 0x000001ad, 0x00060050, 0x0000002b, 0x000001ae, 0x00000143,
    0x00000143, 0x00000143, 0x0008000c, 0x0000002b, 0x000001af, 0x00000001, 0x0000002e, 0x000000d3,
    0x00000149, 0x000001ae, 0x000200f9, 0x000001ac, 0x000200f8, 0x000001ac, 0x000700f5, 0x0000002b,
    0x000001b0, 0x000000d3, 0x000001a8, 0x000001af, 0x000001ad, 0x00050051, 0x0000002a, 0x000001b1,
    0x000000ef, 0x00000003, 0x000500ba, 0x00000034, 0x000001b2, 0x000001b1, 0x00000036, 0x000300f7,
    0x000001b3, 0x00000000, 0x000400fa, 0x000001b2, 0x000001b4, 0x000001b3, 0x000200f8, 0x000001b4,
    0x0008004f, 0x0000002b, 0x000001b5, 0x000000ef, 0x000000ef, 0x00000000, 0x00000001, 0x00000002,
    0x0005008e, 0x0000002b, 0x000001b6, 0x000001b5, 0x000001b1, 0x0005008e, 0x0000002b, 0x000001b7,
    0x000001b6, 0x00000143, 0x00050081, 0x0000002b, 0x000001b8, 0x000000d8, 0x000001b7, 0x000200f9,
    0x000001b3, 0x000200f8, 0x000001b3, 0x000700f5, 0x0000002b, 0x000001b9, 0x000000d8, 0x000001ac,
    0x000001b8, 0x000001b4, 0x000200f9, 0x000001a7, 0x000200f8, 0x000001a9, 0x000500aa, 0x00000034,
    0x000001ba, 0x0000014a, 0x00000073, 0x000300f7, 0x000001bb, 0x00000000, 0x000400fa, 0x000001ba,
    0x000001bc, 0x000001bd, 0x000200f8, 0x000001bc, 0x000500c7, 0x0000002d, 0x000001be, 0x0000014b,
    0x00000073, 0x000500ab, 0x00000034, 0x000001bf, 0x000001be, 0x0000004f, 0x000300f7, 0x000001c0,
    0x00000000, 0x000400fa, 0x000001bf, 0x000001c1, 0x000001c0, 0x000200f8, 0x000001c1, 0x00050085,
    0x0000002b, 0x000001c2, 0x000000d3, 0x00000149, 0x00060050, 0x0000002b, 0x000001c3, 0x00000143,
    0x00000143, 0x00000143, 0x0008000c, 0x0000002b, 0x000001c4, 0x00000001, 0x0000002e, 0x000000d3,
    0x000001c2, 0x000001c3, 0x000200f9, 0x000001c0, 0x000200f8, 0x000001c0, 0x000700f5, 0x0000002b,
    0x000001c5, 0x000000d3, 0x000001bc, 0x000001c4, 0x000001c1, 0x000200f9, 0x000001bb, 0x000200f8,
    0x000001bd, 0x000500aa, 0x00000034, 0x000001c6, 0x0000014a, 0x0000006c, 0x000300f7, 0x000001c7,
    0x00000000, 0x000400fa, 0x000001c6, 0x000001c8, 0x000001c7, 0x000200f8, 0x000001c8, 0x00050051,
    0x0000002a, 0x000001c9, 0x000000ef, 0x00000003, 0x0007000c, 0x0000002a, 0x000001ca, 0x00000001,
    0x00000050, 0x000001c9, 0x00000036, 0x0008004f, 0x0000002b, 0x000001cb, 0x000000ef, 0x000000ef,
    0x00000000, 0x00000001, 0x00000002, 0x0005008e, 0x0000002b, 0x000001cc, 0x000001cb, 0x000001ca,
    0x00050085, 0x0000002b, 0x000001cd, 0x000001cc, 0x00000147, 0x0005008e, 0x0000002b, 0x000001ce,
    0x000001cd, 0x00000143, 0x00050081, 0x0000002b, 0x000001cf, 0x000000d8, 0x000001ce, 0x000200f9,
    0x000001c7, 0x000200f8, 0x000001c7, 0x000700f5, 0x0000002b, 0x000001d0, 0x000000d8, 0x000001bd,
    0x000001cf, 0x000001c8, 0x000200f9, 0x000001bb, 0x000200f8, 0x000001bb, 0x000700f5, 0x0000002b,
    0x000001d1, 0x000001c5, 0x000001c0, 0x000000d3, 0x000001c7, 0x000700f5, 0x0000002b, 0x000001d2,
    0x000000d8, 0x000001c0, 0x000001d0, 0x000001c7, 0x000200f9, 0x000001a7, 0x000200f8, 0x000001a7,
    0x000700f5, 0x0000002b, 0x000001d3, 0x000001b0, 0x000001b3, 0x000001d1, 0x000001bb, 0x000700f5,
    0x0000002b, 0x000001d4, 0x000001b9, 0x000001b3, 0x000001d2, 0x000001bb, 0x000500c7, 0x0000002d,
    0x000001d5, 0x0000014b, 0x0000004e, 0x000500ab, 0x00000034, 0x000001d6, 0x000001d5, 0x0000004f,
    0x000300f7, 0x000001d7, 0x00000000, 0x000400fa, 0x000001d6, 0x000001d8, 0x000001d7, 0x000200f8,
    0x000001d8, 0x00060050, 0x0000002b, 0x000001d9, 0x00000143, 0x00000143, 0x00000143, 0x0008000c,
    0x0000002b, 0x000001da, 0x00000001, 0x0000002e, 0x000000da, 0x00000149, 0x000001d9, 0x00050083,
    0x0000002a, 0x000001db, 0x00000037, 0x000000dc, 0x00050085, 0x0000002a, 0x000001dc, 0x00000143,
    0x000001db, 0x00050081, 0x0000002a, 0x000001dd, 0x000000dc, 0x000001dc, 0x0008000c, 0x0000002a,
    0x000001de, 0x00000001, 0x0000002b, 0x000001dd, 0x00000036, 0x00000037, 0x000200f9, 0x000001d7,
    0x000200f8, 0x000001d7, 0x000700f5, 0x0000002b, 0x000001df, 0x000000da, 0x000001a7, 0x000001da,
    0x000001d8, 0x000700f5, 0x0000002a, 0x000001e0, 0x000000dc, 0x000001a7, 0x000001de, 0x000001d8,
    0x000200f9, 0x000000e2, 0x000200f8, 0x000000e2, 0x000d00f5, 0x0000002b, 0x000000d4, 0x000000d3,
    0x000000fa, 0x000000d3, 0x0000010f, 0x000000d3, 0x0000011d, 0x000000d3, 0x00000146, 0x000001d3,
    0x000001d7, 0x000d00f5, 0x0000002b, 0x000000d7, 0x000000d6, 0x000000fa, 0x000000d6, 0x0000010f,
    0x000000d6, 0x0000011d, 0x000000d6, 0x00000146, 0x000001a5, 0x000001d7, 0x000d00f5, 0x0000002b,
    0x000000d9, 0x000000d8, 0x000000fa, 0x000000d8, 0x0000010f, 0x000000d8, 0x0000011d, 0x000000d8,
    0x00000146, 0x000001d4, 0x000001d7, 0x000d00f5, 0x0000002b, 0x000000db, 0x000000da, 0x000000fa,
    0x000000da, 0x0000010f, 0x000000da, 0x0000011d, 0x000000da, 0x00000146, 0x000001df, 0x000001d7,
    0x000d00f5, 0x0000002a, 0x000000dd, 0x000000dc, 0x000000fa, 0x000000dc, 0x0000010f, 0x000000dc,
    0x0000011d, 0x000000dc, 0x00000146, 0x000001e0, 0x000001d7, 0x00050080, 0x0000002d, 0x000000df,
    0x000000de, 0x00000073, 0x000200f9, 0x000000d5, 0x000200f8, 0x000000d5, 0x000200f9, 0x000000d2,
    0x000200f8, 0x000000e0, 0x000200f9, 0x0000009d, 0x000200f8, 0x0000009d, 0x000900f5, 0x0000002b,
    0x000001e1, 0x0000007e, 0x000000a2, 0x0000007e, 0x000000c9, 0x000000d3, 0x000000e0, 0x000900f5,
    0x0000002b, 0x000001e2, 0x00000089, 0x000000a2, 0x00000089, 0x000000c9, 0x000000d6, 0x000000e0,
    0x000900f5, 0x0000002b, 0x000001e3, 0x00000040, 0x000000a2, 0x00000040, 0x000000c9, 0x000000d8,
    0x000000e0, 0x000900f5, 0x0000002b, 0x000001e4, 0x0000003d, 0x000000a2, 0x0000003d, 0x000000c9,
    0x000000da, 0x000000e0, 0x000900f5, 0x0000002a, 0x000001e5, 0x00000036, 0x000000a2, 0x00000036,
    0x000000c9, 0x000000dc, 0x000000e0, 0x00050050, 0x0000002c, 0x000001e6, 0x000001e1, 0x000001e5,
    0x00050051, 0x0000002a, 0x000001e7, 0x000001e4, 0x00000002, 0x00050050, 0x0000002c, 0x000001e8,
    0x000001e2, 0x000001e7, 0x00050051, 0x0000002a, 0x000001e9, 0x000001e4, 0x00000000, 0x00050050,
    0x0000002c, 0x000001ea, 0x000001e3, 0x000001e9, 0x0003003e, 0x00000009, 0x000001e6, 0x0003003e,
    0x0000000a, 0x000001e8, 0x0003003e, 0x0000000b, 0x000001ea, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const STENCIL_TEST_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x0000002d, 0x00000000, 0x00020011, 0x0000114b, 0x00020011,
    0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0009000f, 0x00000000, 0x00000001, 0x6e69616d,
    0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00000005, 0x00030003, 0x0000000b, 0x00000001,
    0x00050005, 0x00000006, 0x735f6350, 0x33346474, 0x00000030, 0x00060006, 0x00000006, 0x00000000,
    0x74636572, 0x63646e5f, 0x00000000, 0x00050006, 0x00000006, 0x00000001, 0x6f6c6f63, 0x00000072,
    0x00030005, 0x00000002, 0x00006370, 0x00040005, 0x00000007, 0x6e726f63, 0x00737265, 0x00040005,
    0x00000001, 0x6e69616d, 0x00000000, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000006, 0x00000001, 0x00000023, 0x00000010,
    0x00040047, 0x00000005, 0x0000000b, 0x00001148, 0x00040047, 0x00000004, 0x0000000b, 0x0000002a,
    0x00040047, 0x00000003, 0x0000000b, 0x00000000, 0x00020013, 0x00000008, 0x00030021, 0x00000009,
    0x00000008, 0x00030016, 0x0000000a, 0x00000020, 0x00040017, 0x0000000b, 0x0000000a, 0x00000002,
    0x00040015, 0x0000000c, 0x00000020, 0x00000001, 0x0004002b, 0x0000000c, 0x0000000d, 0x00000006,
    0x0004001c, 0x0000000e, 0x0000000b, 0x0000000d, 0x00040020, 0x0000000f, 0x00000007, 0x0000000e,
    0x00040017, 0x00000010, 0x0000000a, 0x00000004, 0x0004001e, 0x00000006, 0x00000010, 0x00000010,
    0x00040020, 0x00000011, 0x00000009, 0x00000006, 0x0004002b, 0x0000000c, 0x00000012, 0x00000000,
    0x00040020, 0x00000013, 0x00000009, 0x00000010, 0x00040020, 0x00000014, 0x00000001, 0x0000000c,
    0x00040015, 0x00000015, 0x00000020, 0x00000000, 0x00040020, 0x00000016, 0x00000007, 0x0000000b,
    0x0004002b, 0x0000000a, 0x00000017, 0x3f000000, 0x0004002b, 0x0000000a, 0x00000018, 0x3f800000,
    0x00040020, 0x00000019, 0x00000003, 0x00000010, 0x0004003b, 0x00000011, 0x00000002, 0x00000009,
    0x0004003b, 0x00000014, 0x00000005, 0x00000001, 0x0004003b, 0x00000014, 0x00000004, 0x00000001,
    0x0004003b, 0x00000019, 0x00000003, 0x00000003, 0x00050036, 0x00000008, 0x00000001, 0x00000000,
    0x00000009, 0x000200f8, 0x0000001a, 0x0004003b, 0x0000000f, 0x0000001b, 0x00000007, 0x00050041,
    0x00000013, 0x0000001c, 0x00000002, 0x00000012, 0x0004003d, 0x00000010, 0x0000001d, 0x0000001c,
    0x00050051, 0x0000000a, 0x0000001e, 0x0000001d, 0x00000000, 0x00050051, 0x0000000a, 0x0000001f,
    0x0000001d, 0x00000001, 0x00050050, 0x0000000b, 0x00000020, 0x0000001e, 0x0000001f, 0x00050051,
    0x0000000a, 0x00000021, 0x0000001d, 0x00000002, 0x00050050, 0x0000000b, 0x00000022, 0x00000021,
    0x0000001f, 0x00050051, 0x0000000a, 0x00000023, 0x0000001d, 0x00000003, 0x00050050, 0x0000000b,
    0x00000024, 0x00000021, 0x00000023, 0x00050050, 0x0000000b, 0x00000025, 0x0000001e, 0x00000023,
    0x00090050, 0x0000000e, 0x00000007, 0x00000020, 0x00000022, 0x00000024, 0x00000020, 0x00000024,
    0x00000025, 0x0003003e, 0x0000001b, 0x00000007, 0x0004003d, 0x0000000c, 0x00000026, 0x00000005,
    0x0004003d, 0x0000000c, 0x00000027, 0x00000004, 0x00050082, 0x0000000c, 0x00000028, 0x00000027,
    0x00000026, 0x0004007c, 0x00000015, 0x00000029, 0x00000028, 0x00050041, 0x00000016, 0x0000002a,
    0x0000001b, 0x00000029, 0x0004003d, 0x0000000b, 0x0000002b, 0x0000002a, 0x00060050, 0x00000010,
    0x0000002c, 0x0000002b, 0x00000017, 0x00000018, 0x0003003e, 0x00000003, 0x0000002c, 0x000100fd,
    0x00010038,
];

#[rustfmt::skip]
const STENCIL_TEST_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x00000011, 0x00000000, 0x00020011, 0x00000001, 0x0003000e,
    0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000, 0x00000002,
    0x00000003, 0x00030010, 0x00000001, 0x00000007, 0x00030003, 0x0000000b, 0x00000001, 0x00050005,
    0x00000004, 0x735f6350, 0x33346474, 0x00000030, 0x00060006, 0x00000004, 0x00000000, 0x74636572,
    0x63646e5f, 0x00000000, 0x00050006, 0x00000004, 0x00000001, 0x6f6c6f63, 0x00000072, 0x00030005,
    0x00000002, 0x00006370, 0x00080005, 0x00000003, 0x72746e65, 0x696f5079, 0x6150746e, 0x5f6d6172,
    0x6e69616d, 0x00000000, 0x00040005, 0x00000001, 0x6e69616d, 0x00000000, 0x00030047, 0x00000004,
    0x00000002, 0x00050048, 0x00000004, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000004,
    0x00000001, 0x00000023, 0x00000010, 0x00040047, 0x00000003, 0x0000001e, 0x00000000, 0x00020013,
    0x00000005, 0x00030021, 0x00000006, 0x00000005, 0x00030016, 0x00000007, 0x00000020, 0x00040017,
    0x00000008, 0x00000007, 0x00000004, 0x0004001e, 0x00000004, 0x00000008, 0x00000008, 0x00040020,
    0x00000009, 0x00000009, 0x00000004, 0x00040015, 0x0000000a, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000a, 0x0000000b, 0x00000001, 0x00040020, 0x0000000c, 0x00000009, 0x00000008, 0x00040020,
    0x0000000d, 0x00000003, 0x00000008, 0x0004003b, 0x00000009, 0x00000002, 0x00000009, 0x0004003b,
    0x0000000d, 0x00000003, 0x00000003, 0x00050036, 0x00000005, 0x00000001, 0x00000000, 0x00000006,
    0x000200f8, 0x0000000e, 0x00050041, 0x0000000c, 0x0000000f, 0x00000002, 0x0000000b, 0x0004003d,
    0x00000008, 0x00000010, 0x0000000f, 0x0003003e, 0x00000003, 0x00000010, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const BUFFER_SYNC_VERIFY_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x00000026, 0x00000000, 0x00020011, 0x0000114b, 0x00020011,
    0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0009000f, 0x00000000, 0x00000001, 0x6e69616d,
    0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00000005, 0x00030003, 0x0000000b, 0x00000001,
    0x00030005, 0x00000006, 0x00736f70, 0x00080005, 0x00000003, 0x72746e65, 0x696f5079, 0x6150746e,
    0x5f6d6172, 0x6e69616d, 0x0076752e, 0x00040005, 0x00000001, 0x6e69616d, 0x00000000, 0x00040047,
    0x00000005, 0x0000000b, 0x00001148, 0x00040047, 0x00000004, 0x0000000b, 0x0000002a, 0x00040047,
    0x00000002, 0x0000000b, 0x00000000, 0x00040047, 0x00000003, 0x0000001e, 0x00000000, 0x00020013,
    0x00000007, 0x00030021, 0x00000008, 0x00000007, 0x00030016, 0x00000009, 0x00000020, 0x00040017,
    0x0000000a, 0x00000009, 0x00000004, 0x00040017, 0x0000000b, 0x00000009, 0x00000002, 0x00040015,
    0x0000000c, 0x00000020, 0x00000001, 0x00040020, 0x0000000d, 0x00000001, 0x0000000c, 0x00040015,
    0x0000000e, 0x00000020, 0x00000000, 0x00020014, 0x0000000f, 0x0004002b, 0x0000000e, 0x00000010,
    0x00000001, 0x0004002b, 0x00000009, 0x00000011, 0xbf800000, 0x0004002b, 0x00000009, 0x00000012,
    0x40400000, 0x0004002b, 0x0000000e, 0x00000013, 0x00000002, 0x0004002b, 0x00000009, 0x00000014,
    0x00000000, 0x0004002b, 0x00000009, 0x00000015, 0x3f800000, 0x0004002b, 0x00000009, 0x00000016,
    0x3f000000, 0x00040020, 0x00000017, 0x00000003, 0x0000000a, 0x00040020, 0x00000018, 0x00000003,
    0x0000000b, 0x0004003b, 0x0000000d, 0x00000005, 0x00000001, 0x0004003b, 0x0000000d, 0x00000004,
    0x00000001, 0x0004003b, 0x00000017, 0x00000002, 0x00000003, 0x0004003b, 0x00000018, 0x00000003,
    0x00000003, 0x0005002c, 0x0000000b, 0x00000019, 0x00000016, 0x00000016, 0x00050036, 0x00000007,
    0x00000001, 0x00000000, 0x00000008, 0x000200f8, 0x0000001a, 0x0004003d, 0x0000000c, 0x0000001b,
    0x00000005, 0x0004003d, 0x0000000c, 0x0000001c, 0x00000004, 0x00050082, 0x0000000c, 0x0000001d,
    0x0000001c, 0x0000001b, 0x0004007c, 0x0000000e, 0x0000001e, 0x0000001d, 0x000500aa, 0x0000000f,
    0x0000001f, 0x0000001e, 0x00000010, 0x000600a9, 0x00000009, 0x00000020, 0x0000001f, 0x00000012,
    0x00000011, 0x000500aa, 0x0000000f, 0x00000021, 0x0000001e, 0x00000013, 0x000600a9, 0x00000009,
    0x00000022, 0x00000021, 0x00000012, 0x00000011, 0x00050050, 0x0000000b, 0x00000006, 0x00000020,
    0x00000022, 0x00060050, 0x0000000a, 0x00000023, 0x00000006, 0x00000014, 0x00000015, 0x0005008e,
    0x0000000b, 0x00000024, 0x00000006, 0x00000016, 0x00050081, 0x0000000b, 0x00000025, 0x00000024,
    0x00000019, 0x0003003e, 0x00000002, 0x00000023, 0x0003003e, 0x00000003, 0x00000025, 0x000100fd,
    0x00010038,
];

#[rustfmt::skip]
const BUFFER_SYNC_VERIFY_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x0000003f, 0x00000000, 0x00020011, 0x000014b5, 0x00020011,
    0x000014b6, 0x00020011, 0x000014bc, 0x00020011, 0x00000001, 0x000b000a, 0x5f565053, 0x5f52484b,
    0x726f7473, 0x5f656761, 0x66667562, 0x735f7265, 0x61726f74, 0x635f6567, 0x7373616c, 0x00000000,
    0x0003000e, 0x00000000, 0x00000001, 0x0008000f, 0x00000004, 0x00000001, 0x6e69616d, 0x00000000,
    0x00000002, 0x00000003, 0x00000004, 0x00030010, 0x00000001, 0x00000007, 0x00030003, 0x0000000b,
    0x00000001, 0x00070005, 0x00000005, 0x636e7953, 0x69726556, 0x63507966, 0x6474735f, 0x00303334,
    0x00090006, 0x00000005, 0x00000000, 0x64616568, 0x625f7265, 0x65666675, 0x61685f72, 0x656c646e,
    0x00000000, 0x00080006, 0x00000005, 0x00000001, 0x65646e69, 0x75625f78, 0x72656666, 0x6e61685f,
    0x00656c64, 0x00070006, 0x00000005, 0x00000002, 0x73756c63, 0x5f726574, 0x65646e69, 0x00000078,
    0x00050006, 0x00000005, 0x00000003, 0x6461705f, 0x00000000, 0x00030005, 0x00000002, 0x00006370,
    0x00070005, 0x00000006, 0x64616568, 0x625f7265, 0x5f657479, 0x65736162, 0x00000000, 0x00070005,
    0x00000007, 0x75727453, 0x72757463, 0x75426465, 0x72656666, 0x00000000, 0x00060006, 0x00000007,
    0x00000000, 0x656d5f5f, 0x7265626d, 0x00000030, 0x00090005, 0x00000003, 0x646e6962, 0x7373656c,
    0x6f74735f, 0x65676172, 0x6675625f, 0x73726566, 0x00000000, 0x00050005, 0x00000008, 0x73726966,
    0x64695f74, 0x00000078, 0x00040005, 0x00000009, 0x5f736168, 0x00746968, 0x00060005, 0x0000000a,
    0x645f7369, 0x6c616365, 0x72657a5f, 0x0000006f, 0x00080005, 0x00000004, 0x72746e65, 0x696f5079,
    0x6150746e, 0x5f6d6172, 0x6e69616d, 0x00000000, 0x00040005, 0x00000001, 0x6e69616d, 0x00000000,
    0x00030047, 0x00000005, 0x00000002, 0x00050048, 0x00000005, 0x00000000, 0x00000023, 0x00000000,
    0x00050048, 0x00000005, 0x00000001, 0x00000023, 0x00000004, 0x00050048, 0x00000005, 0x00000002,
    0x00000023, 0x00000008, 0x00050048, 0x00000005, 0x00000003, 0x00000023, 0x0000000c, 0x00030047,
    0x0000000b, 0x000014b4, 0x00040047, 0x0000000c, 0x00000006, 0x00000004, 0x00030047, 0x00000007,
    0x00000002, 0x00050048, 0x00000007, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000003,
    0x00000021, 0x00000002, 0x00040047, 0x00000003, 0x00000022, 0x00000000, 0x00030047, 0x00000003,
    0x00000018, 0x00030047, 0x0000000d, 0x000014b4, 0x00040047, 0x0000000e, 0x00000006, 0x00000004,
    0x00030047, 0x0000000f, 0x000014b4, 0x00030047, 0x00000010, 0x000014b4, 0x00030047, 0x00000011,
    0x000014b4, 0x00030047, 0x00000012, 0x000014b4, 0x00030047, 0x00000013, 0x000014b4, 0x00030047,
    0x00000014, 0x000014b4, 0x00030047, 0x00000015, 0x000014b4, 0x00030047, 0x00000016, 0x000014b4,
    0x00030047, 0x00000017, 0x000014b4, 0x00040047, 0x00000004, 0x0000001e, 0x00000000, 0x00020013,
    0x00000018, 0x00030021, 0x00000019, 0x00000018, 0x00040015, 0x0000001a, 0x00000020, 0x00000000,
    0x0006001e, 0x00000005, 0x0000001a, 0x0000001a, 0x0000001a, 0x0000001a, 0x00040020, 0x0000001b,
    0x00000009, 0x00000005, 0x00040015, 0x0000001c, 0x00000020, 0x00000001, 0x0004002b, 0x0000001c,
    0x0000001d, 0x00000002, 0x00040020, 0x0000001e, 0x00000009, 0x0000001a, 0x0004002b, 0x0000001a,
    0x0000001f, 0x00000008, 0x0004002b, 0x0000001c, 0x00000020, 0x00000000, 0x0003001d, 0x0000000c,
    0x0000001a, 0x0003001e, 0x00000007, 0x0000000c, 0x0003001d, 0x00000021, 0x00000007, 0x00040020,
    0x00000022, 0x0000000c, 0x00000021, 0x0004002b, 0x0000001a, 0x00000023, 0x00000004, 0x00040020,
    0x0000000e, 0x0000000c, 0x0000001a, 0x00020014, 0x00000024, 0x0004002b, 0x0000001a, 0x00000025,
    0x00000000, 0x0004002b, 0x0000001c, 0x00000026, 0x00000001, 0x0004002b, 0x0000001a, 0x00000027,
    0x0000ffff, 0x00030016, 0x00000028, 0x00000020, 0x0004002b, 0x00000028, 0x00000029, 0x00000000,
    0x0004002b, 0x00000028, 0x0000002a, 0x3f800000, 0x0003002a, 0x00000024, 0x0000002b, 0x00040017,
    0x0000002c, 0x00000028, 0x00000004, 0x00040020, 0x0000002d, 0x00000003, 0x0000002c, 0x0004003b,
    0x0000001b, 0x00000002, 0x00000009, 0x0004003b, 0x00000022, 0x00000003, 0x0000000c, 0x0004003b,
    0x0000002d, 0x00000004, 0x00000003, 0x00050036, 0x00000018, 0x00000001, 0x00000000, 0x00000019,
    0x000200f8, 0x0000002e, 0x00050041, 0x0000001e, 0x0000002f, 0x00000002, 0x0000001d, 0x0004003d,
    0x0000001a, 0x00000030, 0x0000002f, 0x00050084, 0x0000001a, 0x00000006, 0x00000030, 0x0000001f,
    0x00050041, 0x0000001e, 0x00000031, 0x00000002, 0x00000020, 0x0004003d, 0x0000001a, 0x0000000b,
    0x00000031, 0x00050086, 0x0000001a, 0x0000000d, 0x00000006, 0x00000023, 0x00070041, 0x0000000e,
    0x0000000f, 0x00000003, 0x0000000b, 0x00000020, 0x0000000d, 0x0004003d, 0x0000001a, 0x00000010,
    0x0000000f, 0x00050080, 0x0000001a, 0x00000032, 0x00000006, 0x00000023, 0x00050086, 0x0000001a,
    0x00000011, 0x00000032, 0x00000023, 0x00070041, 0x0000000e, 0x00000012, 0x00000003, 0x0000000b,
    0x00000020, 0x00000011, 0x0004003d, 0x0000001a, 0x00000013, 0x00000012, 0x000500ac, 0x00000024,
    0x00000033, 0x00000013, 0x00000025, 0x000300f7, 0x00000034, 0x00000000, 0x000400fa, 0x00000033,
    0x00000035, 0x00000036, 0x000200f8, 0x00000035, 0x00050041, 0x0000001e, 0x00000037, 0x00000002,
    0x00000026, 0x0004003d, 0x0000001a, 0x00000014, 0x00000037, 0x00050084, 0x0000001a, 0x00000038,
    0x00000010, 0x00000023, 0x00050086, 0x0000001a, 0x00000015, 0x00000038, 0x00000023, 0x00070041,
    0x0000000e, 0x00000016, 0x00000003, 0x00000014, 0x00000020, 0x00000015, 0x0004003d, 0x0000001a,
    0x00000017, 0x00000016, 0x000200f9, 0x00000034, 0x000200f8, 0x00000036, 0x000200f9, 0x00000034,
    0x000200f8, 0x00000034, 0x000700f5, 0x0000001a, 0x00000008, 0x00000027, 0x00000036, 0x00000017,
    0x00000035, 0x000600a9, 0x00000028, 0x00000009, 0x00000033, 0x0000002a, 0x00000029, 0x000300f7,
    0x00000039, 0x00000000, 0x000400fa, 0x00000033, 0x0000003a, 0x0000003b, 0x000200f8, 0x0000003a,
    0x000500aa, 0x00000024, 0x0000003c, 0x00000008, 0x00000025, 0x000200f9, 0x00000039, 0x000200f8,
    0x0000003b, 0x000200f9, 0x00000039, 0x000200f8, 0x00000039, 0x000700f5, 0x00000024, 0x0000003d,
    0x0000002b, 0x0000003b, 0x0000003c, 0x0000003a, 0x000600a9, 0x00000028, 0x0000000a, 0x0000003d,
    0x0000002a, 0x00000029, 0x00070050, 0x0000002c, 0x0000003e, 0x00000009, 0x0000000a, 0x00000029,
    0x0000002a, 0x0003003e, 0x00000004, 0x0000003e, 0x000100fd, 0x00010038,
];
