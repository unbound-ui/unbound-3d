use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use glam::{Mat4, Quat, Vec3};
use unbound_3d_core::{FrameVertexUpdate, MeshData, PbrMaterial, PbrVertex, Submesh};
use unbound_3d_pipelines::passes::{
    CpuBvhMeshRef, DDGI_BVH_TRACE_WORKGROUP_SIZE, DdgiBvhInstanceInput, DdgiBvhTracePushConstants,
    DdgiGpuBvh, SwBvhGpuHitResult, SwBvhRay, ddgi_bvh_trace_test_spv, trace_ray_cpu_reference,
};
use unbound_3d_render::vk_helpers::submit_one_time;
use unbound_3d_render::{
    BindlessPoolConfig, DeviceContext, GpuMesh, RenderError, RenderResult, VulkanBindlessPool,
    required_bindless_vulkan12_features, validate_bindless_vulkan12_features,
};

#[derive(Default)]
struct VvlCapture {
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
        // SAFETY: user_data points to the pinned Mutex<VvlCapture> owned by LavapipeHarness.
        let log = unsafe { &*(user_data as *const Mutex<VvlCapture>) };
        if let Ok(mut guard) = log.lock() {
            guard.errors.push(msg);
        }
    }
    vk::FALSE
}

fn vulkan_required_by_env() -> bool {
    std::env::var("UNBOUND_TEST_GPU")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "cpu" | "gpu" | "vulkan"))
}

fn is_vulkan_unavailable(err: &RenderError) -> bool {
    matches!(
        err,
        RenderError::VulkanLoad(_)
            | RenderError::NoSuitableDevice(_)
            | RenderError::Vulkan(vk::Result::ERROR_INCOMPATIBLE_DRIVER)
    )
}

struct LavapipeHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    vvl_capture: Arc<Mutex<VvlCapture>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
}

impl LavapipeHarness {
    #[track_caller]
    fn try_new() -> Option<Self> {
        match Self::new() {
            Ok(harness) => Some(harness),
            Err(err) if is_vulkan_unavailable(&err) && !vulkan_required_by_env() => {
                eprintln!("[ddgi_bvh_lavapipe] skipping GPU test (no Vulkan driver): {err}");
                None
            }
            Err(err) => panic!("Lavapipe Vulkan init failed: {err}"),
        }
    }

    fn new() -> RenderResult<Self> {
        // SAFETY: Loading the Vulkan shared library is safe when handled via ash::Entry.
        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| RenderError::VulkanLoad(e.to_string()))?;

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        // SAFETY: Querying instance layer properties on a valid Entry is safe.
        let layer_props =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = layer_props.iter().any(|l| {
            // SAFETY: Vulkan guarantees layer_name is NUL-terminated.
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation_layer
        });

        // SAFETY: Querying instance extension properties on a valid Entry is safe.
        let ext_props =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let vvl_ext_props = if has_vvl {
            // SAFETY: Querying layer-level instance extensions for VK_LAYER_KHRONOS_validation is safe.
            unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                .expect("enumerate validation layer extensions")
        } else {
            Vec::new()
        };
        let has_debug_utils = ext_props.iter().chain(vvl_ext_props.iter()).any(|e| {
            // SAFETY: Vulkan guarantees extension_name is NUL-terminated.
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = ext_props.iter().chain(vvl_ext_props.iter()).any(|e| {
            // SAFETY: Vulkan guarantees extension_name is NUL-terminated.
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
            .application_name(c"unbound-3d-ddgi-bvh-lavapipe")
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

        let sync_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut val_features_ext =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_features);

        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if has_vvl && has_val_features {
            instance_info = instance_info.push_next(&mut val_features_ext);
        }

        // SAFETY: instance_info pointers remain valid for the duration of create_instance.
        let instance = unsafe { entry.create_instance(&instance_info, None) }?;

        let vvl_capture = Arc::new(Mutex::new(VvlCapture::default()));
        let (debug_utils, debug_messenger) = if has_vvl && has_debug_utils {
            let du = ash::ext::debug_utils::Instance::new(&entry, &instance);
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
                .user_data(Arc::as_ptr(&vvl_capture) as *mut c_void);
            // SAFETY: vvl_capture is kept alive inside LavapipeHarness until after destroy_debug_utils_messenger.
            let messenger = unsafe { du.create_debug_utils_messenger(&messenger_info, None) }?;
            (Some(du), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        // SAFETY: Enumerating physical devices on a valid Instance is safe.
        let physical_devices = unsafe { instance.enumerate_physical_devices() }?;
        if physical_devices.is_empty() {
            return Err(RenderError::NoSuitableDevice(
                "no Vulkan physical device found".to_owned(),
            ));
        }

        let prefer_cpu = std::env::var("UNBOUND_TEST_GPU")
            .ok()
            .is_none_or(|v| v.trim().eq_ignore_ascii_case("cpu"));

        let mut chosen = None;
        for &pd in &physical_devices {
            // SAFETY: Querying properties on a valid physical device is safe.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
            if props.api_version < vk::API_VERSION_1_3 {
                continue;
            }
            let mut supported_vk12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut supported_features2 =
                vk::PhysicalDeviceFeatures2::default().push_next(&mut supported_vk12);
            // SAFETY: Querying physical device features2 on a valid physical device is safe.
            unsafe { instance.get_physical_device_features2(pd, &mut supported_features2) };
            if validate_bindless_vulkan12_features(&supported_vk12).is_err() {
                continue;
            }
            // SAFETY: Querying queue family properties on a valid physical device is safe.
            let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let Some(q_idx) = queues
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            if prefer_cpu && is_cpu {
                chosen = Some((pd, q_idx as u32));
                break;
            }
            if chosen.is_none() {
                chosen = Some((pd, q_idx as u32));
            }
        }

        let (physical_device, queue_family_index) = chosen.ok_or_else(|| {
            RenderError::NoSuitableDevice("no Vulkan 1.3 compute+bindless device found".to_owned())
        })?;

        let priorities = [1.0_f32];
        let queue_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities)];

        let mut features12 = required_bindless_vulkan12_features();
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut features12)
            .push_next(&mut features13);

        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_infos)
            .push_next(&mut features2);

        // SAFETY: device_info and chained feature structs remain valid during create_device.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }?;
        // SAFETY: queue_family_index was validated above and queue 0 was requested.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        // SAFETY: instance, physical_device, device, queue, and queue_family_index are valid and matched.
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device,
                queue,
                queue_family_index,
            )
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: ctx.device is valid.
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }?;

        Ok(Self {
            _entry: entry,
            instance,
            debug_utils,
            debug_messenger,
            vvl_capture,
            ctx,
            command_pool,
        })
    }

    fn assert_zero_vvl_errors(&self) {
        let guard = self.vvl_capture.lock().expect("lock VVL capture");
        assert!(
            guard.errors.is_empty(),
            "expected 0 VVL errors, got {}:\n{}",
            guard.errors.len(),
            guard.errors.join("\n---\n")
        );
    }
}

impl Drop for LavapipeHarness {
    fn drop(&mut self) {
        // SAFETY: All resources are torn down in reverse creation order after device_wait_idle.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some(du) = &self.debug_utils {
                du.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    set0_layout: vk::DescriptorSetLayout,
    push_constant_size: u32,
    spv_words: &[u32],
) -> (vk::PipelineLayout, vk::Pipeline) {
    let module_info = vk::ShaderModuleCreateInfo::default().code(spv_words);
    // SAFETY: spv_words is a valid SPIR-V 1.6 compute shader module.
    let module = unsafe { device.create_shader_module(&module_info, None) }
        .expect("create compute shader module");

    let pc_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size)];
    let set_layouts = [set0_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pc_ranges);
    // SAFETY: set_layouts and pc_ranges remain valid during create_pipeline_layout.
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .expect("create pipeline layout");

    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let pipe_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(layout);
    // SAFETY: pipe_info references valid shader module and pipeline layout.
    let pipelines =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None) }
            .expect("create compute pipeline");

    // SAFETY: Shader module can be destroyed immediately after pipeline creation.
    unsafe {
        device.destroy_shader_module(module, None);
    }

    (layout, pipelines[0])
}

fn build_unit_cube_two_submeshes() -> MeshData {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [
                [-0.5, -0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.5, 0.5],
                [-0.5, 0.5, 0.5],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [0.5, -0.5, -0.5],
                [-0.5, -0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [0.5, 0.5, -0.5],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [0.5, -0.5, 0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [0.5, 0.5, 0.5],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [-0.5, -0.5, 0.5],
                [-0.5, 0.5, 0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, 1.0, 0.0],
            [
                [-0.5, 0.5, 0.5],
                [0.5, 0.5, 0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, -0.5, 0.5],
                [-0.5, -0.5, 0.5],
            ],
        ),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (normal, quad) in faces {
        let base = vertices.len() as u32;
        for pos in quad {
            vertices.push(PbrVertex::new(pos, normal));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, 18, 0), Submesh::new(18, 18, 1)],
        vec![PbrMaterial::default(), PbrMaterial::default()],
    )
}

fn build_cornell_room_mesh() -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let quads: [([f32; 3], [[f32; 3]; 4]); 5] = [
        (
            [0.0, 1.0, 0.0],
            [
                [-5.0, 0.0, 5.0],
                [5.0, 0.0, 5.0],
                [5.0, 0.0, -5.0],
                [-5.0, 0.0, -5.0],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-5.0, 6.0, -5.0],
                [5.0, 6.0, -5.0],
                [5.0, 6.0, 5.0],
                [-5.0, 6.0, 5.0],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [-5.0, 0.0, -5.0],
                [5.0, 0.0, -5.0],
                [5.0, 6.0, -5.0],
                [-5.0, 6.0, -5.0],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [-5.0, 0.0, 5.0],
                [-5.0, 0.0, -5.0],
                [-5.0, 6.0, -5.0],
                [-5.0, 6.0, 5.0],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [5.0, 0.0, -5.0],
                [5.0, 0.0, 5.0],
                [5.0, 6.0, 5.0],
                [5.0, 6.0, -5.0],
            ],
        ),
    ];

    for (normal, quad) in quads {
        let base = vertices.len() as u32;
        for pos in quad {
            vertices.push(PbrVertex::new(pos, normal));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let index_count = indices.len() as u32;
    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, index_count, 0)],
        vec![PbrMaterial::default()],
    )
}

fn generate_256_deterministic_rays() -> Vec<SwBvhRay> {
    let mut rays = Vec::with_capacity(256);

    for i in 0..128_u32 {
        let row = i / 16;
        let col = i % 16;
        let tx = -3.8 + (col as f32) * (7.6 / 15.0);
        let ty = 0.4 + (row as f32) * (4.8 / 7.0);
        let target = Vec3::new(tx, ty, -3.5);
        let origin = Vec3::new(0.0, 2.5, 4.2);
        let dir = (target - origin).normalize();
        rays.push(SwBvhRay::new(
            origin.to_array(),
            dir.to_array(),
            0.001,
            100.0,
        ));
    }

    for i in 0..32_u32 {
        let angle = (i as f32) * (std::f32::consts::TAU / 32.0);
        let origin = if i < 16 {
            Vec3::new(-2.0, 1.0, -1.5)
        } else {
            Vec3::new(2.0, 1.0, -1.5)
        };
        let dir = Vec3::new(angle.cos(), 0.25 * (angle * 2.0).sin(), angle.sin()).normalize();
        rays.push(SwBvhRay::new(
            origin.to_array(),
            dir.to_array(),
            0.001,
            50.0,
        ));
    }

    for i in 0..48_u32 {
        let t = (i as f32) / 47.0;
        let origin = Vec3::new(-4.5 + t * 9.0, 1.0 + 0.02 * ((i % 5) as f32), 3.8);
        let target = Vec3::new(-2.0 + t * 4.0, 1.0 + 0.5 * ((i % 3) as f32 - 1.0), -1.5);
        let dir = (target - origin).normalize();
        rays.push(SwBvhRay::new(
            origin.to_array(),
            dir.to_array(),
            0.001,
            80.0,
        ));
    }

    for i in 0..32_u32 {
        let x = -3.0 + (i as f32) * (6.0 / 31.0);
        let origin = Vec3::new(x, 2.5, 4.8);
        let dir = Vec3::new(0.05 * ((i as f32) - 16.0), 0.1, 1.0).normalize();
        rays.push(SwBvhRay::new(
            origin.to_array(),
            dir.to_array(),
            0.001,
            100.0,
        ));
    }

    for i in 0..16_u32 {
        let ray = match i {
            0..=3 => SwBvhRay::new([0.0, 2.0, 0.0], [0.0, 0.0, 0.0], 0.001, 100.0),
            4..=7 => SwBvhRay::new([0.0, 2.0, 0.0], [1.0, 0.0, 0.0], 10.0, 1.0),
            8..=11 => SwBvhRay::new([0.0, 2.5, 4.0], [0.0, 0.0, -1.0], 0.001, 100.0),
            _ => SwBvhRay::new([0.0, 2.5, 0.0], [0.0, -1.0, 0.0], 0.001, 100.0),
        };
        rays.push(ray);
    }

    assert_eq!(rays.len(), 256);
    rays
}

fn dispatch_and_readback_rays(
    harness: &LavapipeHarness,
    pool: &mut VulkanBindlessPool,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    handles: unbound_3d_pipelines::passes::DdgiBvhFrameHandles,
    rays: &[SwBvhRay],
) -> Vec<SwBvhGpuHitResult> {
    let rays_handle = pool
        .create_storage_buffer_from_slice(rays)
        .expect("create rays SSBO");
    let init_hits = vec![SwBvhGpuHitResult::default(); rays.len()];
    let hits_handle = pool
        .create_storage_buffer_from_slice(&init_hits)
        .expect("create hits SSBO");

    let pc = DdgiBvhTracePushConstants {
        tlas_nodes_handle: handles.tlas_nodes_handle.raw(),
        tlas_instances_handle: handles.tlas_instances_handle.raw(),
        blas_nodes_handle: handles.blas_nodes_handle.raw(),
        blas_prims_handle: handles.blas_prims_handle.raw(),
        tlas_node_count: handles.tlas_node_count,
        rays_handle: rays_handle.raw(),
        hits_handle: hits_handle.raw(),
        ray_count: rays.len() as u32,
    };
    let set0 = pool.descriptor_set();
    let groups_x = (rays.len() as u32).div_ceil(DDGI_BVH_TRACE_WORKGROUP_SIZE);

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        // SAFETY: Command buffer is in recording state with valid bindless pipeline and descriptor set.
        unsafe {
            harness
                .ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            harness.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set0],
                &[],
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            harness.ctx.device.cmd_dispatch(cmd, groups_x, 1, 1);
        }
        Ok(())
    })
    .expect("submit SW-BVH trace compute pass");

    let byte_len = rays.len() * core::mem::size_of::<SwBvhGpuHitResult>();
    let raw = pool
        .read_storage_buffer(hits_handle, byte_len)
        .expect("readback hits SSBO");
    let results: Vec<SwBvhGpuHitResult> = bytemuck::cast_slice(&raw).to_vec();

    let _ = pool.destroy_storage_buffer(rays_handle);
    let _ = pool.destroy_storage_buffer(hits_handle);
    results
}

fn assert_gpu_matches_cpu_reference(
    label: &str,
    rays: &[SwBvhRay],
    gpu_hits: &[SwBvhGpuHitResult],
    meshes_by_instance: &[CpuBvhMeshRef<'_>],
    instances: &[unbound_3d_pipelines::passes::GpuBvhInstance],
) -> (usize, usize, usize) {
    assert_eq!(rays.len(), gpu_hits.len());
    let mut front_hits = 0_usize;
    let mut back_hits = 0_usize;
    let mut misses = 0_usize;

    for (idx, (&ray, &gpu)) in rays.iter().zip(gpu_hits.iter()).enumerate() {
        assert!(
            gpu.t.is_finite()
                && gpu.bary_u.is_finite()
                && gpu.bary_v.is_finite()
                && gpu.world_pos.iter().all(|c| c.is_finite())
                && gpu.world_normal.iter().all(|c| c.is_finite()),
            "[{label}] ray {idx} produced NaN/Inf: {gpu:?}"
        );

        let cpu = trace_ray_cpu_reference(meshes_by_instance, instances, ray);
        assert_eq!(
            gpu.is_hit(),
            cpu.is_hit(),
            "[{label}] ray {idx} hit mismatch: gpu={gpu:?} cpu={cpu:?} ray={ray:?}"
        );

        if gpu.is_hit() {
            let dt = (gpu.t - cpu.t).abs();
            assert!(
                dt < 1e-4,
                "[{label}] ray {idx} t mismatch ({dt}): gpu={} cpu={}",
                gpu.t,
                cpu.t
            );
            let gn = Vec3::from_array(gpu.world_normal);
            let cn = Vec3::from_array(cpu.world_normal);
            let ndot = gn.dot(cn);
            assert!(
                ndot > 0.999,
                "[{label}] ray {idx} normal mismatch (dot={ndot}): gpu={gn:?} cpu={cn:?}"
            );
            assert_eq!(
                gpu.material_slot, cpu.material_slot,
                "[{label}] ray {idx} material_slot mismatch"
            );
            assert_eq!(
                gpu.is_backface(),
                cpu.is_backface(),
                "[{label}] ray {idx} is_backface mismatch: gpu={gpu:?} cpu={cpu:?}"
            );
            if gpu.is_backface() {
                back_hits += 1;
            } else {
                front_hits += 1;
            }
        } else {
            misses += 1;
        }
    }

    (front_hits, back_hits, misses)
}

#[test]
fn ddgi_bvh_256_rays_non_uniform_negative_scale_and_frame2_tlas_refit_lavapipe() {
    let Some(harness) = LavapipeHarness::try_new() else {
        return;
    };

    let mut pool = VulkanBindlessPool::new(harness.ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");

    let room_mesh_data = build_cornell_room_mesh();
    let cube_mesh_data = build_unit_cube_two_submeshes();
    let dyn_mesh_data = build_unit_cube_two_submeshes();

    let mut room_gpu = GpuMesh::upload(&harness.ctx, room_mesh_data.clone()).expect("upload room");
    room_gpu
        .register_bindless_ssbos(&mut pool)
        .expect("register room SSBOs");

    let mut cube_gpu = GpuMesh::upload(&harness.ctx, cube_mesh_data.clone()).expect("upload cube");
    cube_gpu
        .register_bindless_ssbos(&mut pool)
        .expect("register cube SSBOs");

    let mut dyn_gpu = GpuMesh::upload(&harness.ctx, dyn_mesh_data.clone()).expect("upload dyn");
    dyn_gpu
        .register_bindless_ssbos(&mut pool)
        .expect("register dyn SSBOs");

    let mut gpu_bvh = DdgiGpuBvh::new();
    let room_blas = gpu_bvh
        .blas_pool_mut()
        .build_submesh_blas(
            &room_mesh_data.vertices,
            &room_mesh_data.indices,
            0,
            room_mesh_data.indices.len() as u32,
            0,
        )
        .expect("build room BLAS");
    let cube_blas_a = gpu_bvh
        .blas_pool_mut()
        .build_submesh_blas(&cube_mesh_data.vertices, &cube_mesh_data.indices, 0, 18, 0)
        .expect("build cube submesh 0 BLAS");
    let cube_blas_b = gpu_bvh
        .blas_pool_mut()
        .build_submesh_blas(&cube_mesh_data.vertices, &cube_mesh_data.indices, 18, 18, 0)
        .expect("build cube submesh 1 BLAS");

    gpu_bvh.upload_blas(&mut pool).expect("upload BLAS");

    let non_uniform_xform = Mat4::from_translation(Vec3::new(-2.0, 1.0, -1.5))
        * Mat4::from_rotation_y(0.45)
        * Mat4::from_scale(Vec3::new(2.0, 0.5, 1.0));
    let negative_scale_xform = Mat4::from_translation(Vec3::new(2.0, 1.0, -1.5))
        * Mat4::from_rotation_z(0.25)
        * Mat4::from_scale(Vec3::new(-1.5, 1.2, 1.0));
    let dynamic_xform_f1 =
        Mat4::from_translation(Vec3::new(0.0, 2.5, -1.0)) * Mat4::from_scale(Vec3::splat(1.2));

    let dyn_ibo_handle = dyn_gpu.ibo_ssbo_handle();
    let make_instances =
        |dyn_xform: Mat4, dyn_vbo_handle: unbound_3d_render::BindlessBufferHandle| {
            vec![
                DdgiBvhInstanceInput {
                    id: 1,
                    blas_id: room_blas,
                    local_to_world: Mat4::IDENTITY,
                    vbo_ssbo_handle: room_gpu.active_vbo_ssbo_handle(),
                    ibo_ssbo_handle: room_gpu.ibo_ssbo_handle(),
                    index_offset: 0,
                    vertex_offset: 0,
                    material_slot: 10,
                    two_sided: false,
                    opaque: true,
                },
                DdgiBvhInstanceInput {
                    id: 2,
                    blas_id: cube_blas_a,
                    local_to_world: non_uniform_xform,
                    vbo_ssbo_handle: cube_gpu.active_vbo_ssbo_handle(),
                    ibo_ssbo_handle: cube_gpu.ibo_ssbo_handle(),
                    index_offset: 0,
                    vertex_offset: 0,
                    material_slot: 21,
                    two_sided: false,
                    opaque: true,
                },
                DdgiBvhInstanceInput {
                    id: 3,
                    blas_id: cube_blas_b,
                    local_to_world: non_uniform_xform,
                    vbo_ssbo_handle: cube_gpu.active_vbo_ssbo_handle(),
                    ibo_ssbo_handle: cube_gpu.ibo_ssbo_handle(),
                    index_offset: 18,
                    vertex_offset: 0,
                    material_slot: 22,
                    two_sided: false,
                    opaque: true,
                },
                DdgiBvhInstanceInput {
                    id: 4,
                    blas_id: cube_blas_a,
                    local_to_world: negative_scale_xform,
                    vbo_ssbo_handle: cube_gpu.active_vbo_ssbo_handle(),
                    ibo_ssbo_handle: cube_gpu.ibo_ssbo_handle(),
                    index_offset: 0,
                    vertex_offset: 0,
                    material_slot: 31,
                    two_sided: false,
                    opaque: true,
                },
                DdgiBvhInstanceInput {
                    id: 5,
                    blas_id: cube_blas_b,
                    local_to_world: negative_scale_xform,
                    vbo_ssbo_handle: cube_gpu.active_vbo_ssbo_handle(),
                    ibo_ssbo_handle: cube_gpu.ibo_ssbo_handle(),
                    index_offset: 18,
                    vertex_offset: 0,
                    material_slot: 32,
                    two_sided: false,
                    opaque: true,
                },
                DdgiBvhInstanceInput {
                    id: 6,
                    blas_id: cube_blas_a,
                    local_to_world: dyn_xform,
                    vbo_ssbo_handle: dyn_vbo_handle,
                    ibo_ssbo_handle: dyn_ibo_handle,
                    index_offset: 0,
                    vertex_offset: 0,
                    material_slot: 41,
                    two_sided: false,
                    opaque: true,
                },
                DdgiBvhInstanceInput {
                    id: 7,
                    blas_id: cube_blas_b,
                    local_to_world: dyn_xform,
                    vbo_ssbo_handle: dyn_vbo_handle,
                    ibo_ssbo_handle: dyn_ibo_handle,
                    index_offset: 18,
                    vertex_offset: 0,
                    material_slot: 42,
                    two_sided: false,
                    opaque: true,
                },
            ]
        };

    let f1_inputs = make_instances(dynamic_xform_f1, dyn_gpu.active_vbo_ssbo_handle());
    let f1_handles = gpu_bvh
        .build_and_upload_tlas(&mut pool, &f1_inputs)
        .expect("build Frame-1 TLAS");

    let (layout, pipe) = create_compute_pipeline(
        &harness.ctx.device,
        pool.descriptor_set_layout(),
        core::mem::size_of::<DdgiBvhTracePushConstants>() as u32,
        ddgi_bvh_trace_test_spv(),
    );

    let rays = generate_256_deterministic_rays();
    let f1_gpu_hits =
        dispatch_and_readback_rays(&harness, &mut pool, layout, pipe, f1_handles, &rays);

    let f1_meshes = [
        CpuBvhMeshRef {
            vertices: &room_mesh_data.vertices,
            indices: &room_mesh_data.indices,
        },
        CpuBvhMeshRef {
            vertices: &cube_mesh_data.vertices,
            indices: &cube_mesh_data.indices,
        },
        CpuBvhMeshRef {
            vertices: &cube_mesh_data.vertices,
            indices: &cube_mesh_data.indices,
        },
        CpuBvhMeshRef {
            vertices: &cube_mesh_data.vertices,
            indices: &cube_mesh_data.indices,
        },
        CpuBvhMeshRef {
            vertices: &cube_mesh_data.vertices,
            indices: &cube_mesh_data.indices,
        },
        CpuBvhMeshRef {
            vertices: &dyn_mesh_data.vertices,
            indices: &dyn_mesh_data.indices,
        },
        CpuBvhMeshRef {
            vertices: &dyn_mesh_data.vertices,
            indices: &dyn_mesh_data.indices,
        },
    ];
    let (f1_front, f1_back, f1_miss) = assert_gpu_matches_cpu_reference(
        "Frame-1",
        &rays,
        &f1_gpu_hits,
        &f1_meshes,
        gpu_bvh.cpu_instances(),
    );
    assert!(f1_front >= 100, "expected >=100 front hits, got {f1_front}");
    assert!(f1_back >= 20, "expected >=20 back hits, got {f1_back}");
    assert!(f1_miss >= 32, "expected >=32 misses, got {f1_miss}");

    let old_slot = dyn_gpu.active_vbo_slot();
    let mut updated_dyn_positions = Vec::with_capacity(dyn_mesh_data.vertices.len());
    for v in &dyn_mesh_data.vertices {
        updated_dyn_positions.push(v.position);
    }
    let vertex_update = FrameVertexUpdate::new(updated_dyn_positions);
    let new_slot = dyn_gpu
        .update_frame_vertices(&harness.ctx.device, &vertex_update)
        .expect("rotate dynamic GpuMesh vbo_ring");
    assert_ne!(old_slot, new_slot);

    let dynamic_xform_f2 = Mat4::from_translation(Vec3::new(1.8, 3.6, -2.6))
        * Mat4::from_quat(Quat::from_euler(glam::EulerRot::YXZ, 0.9, 0.35, -0.2))
        * Mat4::from_scale(Vec3::new(1.4, 0.8, 1.1));
    let f2_inputs = make_instances(dynamic_xform_f2, dyn_gpu.active_vbo_ssbo_handle());
    let f2_handles = gpu_bvh
        .refit_and_upload_tlas(&mut pool, &f2_inputs)
        .expect("refit Frame-2 TLAS");
    assert_ne!(f1_handles.ring_slot, f2_handles.ring_slot);

    let f2_gpu_hits =
        dispatch_and_readback_rays(&harness, &mut pool, layout, pipe, f2_handles, &rays);
    let _ = assert_gpu_matches_cpu_reference(
        "Frame-2-Refit",
        &rays,
        &f2_gpu_hits,
        &f1_meshes,
        gpu_bvh.cpu_instances(),
    );

    let probe_ray = SwBvhRay::new([0.0, 2.5, 4.0], [0.0, 0.0, -1.0], 0.001, 100.0);
    let probe_f1 = trace_ray_cpu_reference(
        &f1_meshes,
        &{
            let mut tmp_bvh = DdgiGpuBvh::new();
            let _ = tmp_bvh.blas_pool_mut().build_submesh_blas(
                &room_mesh_data.vertices,
                &room_mesh_data.indices,
                0,
                room_mesh_data.indices.len() as u32,
                0,
            );
            let _ = tmp_bvh.blas_pool_mut().build_submesh_blas(
                &cube_mesh_data.vertices,
                &cube_mesh_data.indices,
                0,
                18,
                0,
            );
            let _ = tmp_bvh.blas_pool_mut().build_submesh_blas(
                &cube_mesh_data.vertices,
                &cube_mesh_data.indices,
                18,
                18,
                0,
            );
            let _ = tmp_bvh.build_and_upload_tlas(&mut pool, &f1_inputs);
            let insts = tmp_bvh.cpu_instances().to_vec();
            tmp_bvh.destroy(&mut pool);
            insts
        },
        probe_ray,
    );
    let probe_f2 = trace_ray_cpu_reference(&f1_meshes, gpu_bvh.cpu_instances(), probe_ray);
    assert_eq!(probe_f1.material_slot, 41);
    assert_ne!(
        probe_f2.material_slot, 41,
        "Frame-2 TLAS Refit must clear old dynamic object shadow"
    );

    // SAFETY: All GPU work has completed via submit_one_time before destroying pipelines and buffers.
    unsafe {
        harness.ctx.device.destroy_pipeline(pipe, None);
        harness.ctx.device.destroy_pipeline_layout(layout, None);
    }
    gpu_bvh.destroy(&mut pool);
    room_gpu
        .unregister_bindless_ssbos(&mut pool)
        .expect("unregister room SSBOs");
    cube_gpu
        .unregister_bindless_ssbos(&mut pool)
        .expect("unregister cube SSBOs");
    dyn_gpu
        .unregister_bindless_ssbos(&mut pool)
        .expect("unregister dyn SSBOs");
    pool.destroy();
    room_gpu.destroy(&harness.ctx.device);
    cube_gpu.destroy(&harness.ctx.device);
    dyn_gpu.destroy(&harness.ctx.device);

    harness.assert_zero_vvl_errors();
}
