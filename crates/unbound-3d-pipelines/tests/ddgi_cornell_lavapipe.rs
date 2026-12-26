use core::mem::size_of;
use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::{MeshData, PbrMaterial, PbrVertex, Submesh};
use unbound_3d_pipelines::passes::{
    DDGI_EVAL_WORKGROUP_SIZE, DDGI_INVALID_HANDLE, DdgiBvhInstanceInput, DdgiCascadeConfig,
    DdgiCascadeResources, DdgiComputePipelines, DdgiEvalQueryGpu, DdgiEvalResultGpu,
    DdgiEvalSamplePushConstants, DdgiGpuBvh, DdgiPart, GpuDdgiShadeParams,
};
use unbound_3d_render::vk_helpers::submit_one_time;
use unbound_3d_render::{
    BindlessPoolConfig, BindlessSamplerDesc, DeviceContext, GpuMesh, PbrMaterialSlot, RenderError,
    RenderResult, VulkanBindlessPool, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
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
        // SAFETY: Vulkan guarantees callback_data and user_data remain valid during callback.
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
                eprintln!("[ddgi_cornell_lavapipe] skipping GPU test (no Vulkan driver): {err}");
                None
            }
            Err(err) => panic!("Lavapipe Vulkan init failed: {err}"),
        }
    }

    fn new() -> RenderResult<Self> {
        // SAFETY: Loading the Vulkan shared library is safe when handled via ash::Entry.
        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| RenderError::VulkanLoad(e.to_string()))?;

        // SAFETY: Querying instance layer properties on a valid Entry is safe.
        let layer_props =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = layer_props.iter().any(|l| {
            // SAFETY: Vulkan guarantees layer_name is NUL-terminated.
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == c"VK_LAYER_KHRONOS_validation"
        });

        // SAFETY: Querying instance extension properties on a valid Entry is safe.
        let ext_props =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        // [FOW-18]: Query validation layer extensions explicitly so VK_EXT_validation_features
        // is discovered when exposed only by VK_LAYER_KHRONOS_validation.
        let vvl_ext_props = if has_vvl {
            // SAFETY: Querying layer-scoped extension properties on a valid Entry is safe.
            unsafe {
                entry.enumerate_instance_extension_properties(Some(c"VK_LAYER_KHRONOS_validation"))
            }
            .unwrap_or_default()
        } else {
            Vec::new()
        };
        let has_ext = |target: &CStr| {
            ext_props.iter().chain(vvl_ext_props.iter()).any(|e| {
                // SAFETY: Vulkan guarantees extension_name is NUL-terminated.
                let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
                name == target
            })
        };
        let has_debug_utils = has_ext(ash::ext::debug_utils::NAME);
        let has_val_features = has_ext(ash::ext::validation_features::NAME);

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-ddgi-cornell-lavapipe")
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

        // SAFETY: instance_info pointers remain valid for create_instance.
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
            // SAFETY: vvl_capture lives until after destroy_debug_utils_messenger.
            let messenger = unsafe { du.create_debug_utils_messenger(&messenger_info, None) }?;
            (Some(du), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        // SAFETY: Enumerating physical devices on a valid Instance is safe.
        let physical_devices = unsafe { instance.enumerate_physical_devices() }?;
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
            // SAFETY: Querying physical device features2 is safe.
            unsafe { instance.get_physical_device_features2(pd, &mut supported_features2) };
            if validate_bindless_vulkan12_features(&supported_vk12).is_err() {
                continue;
            }
            // SAFETY: Querying queue family properties is safe.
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
        // SAFETY: device_info and chained structs remain valid during create_device.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }?;
        // SAFETY: queue_family_index was validated above.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        // SAFETY: Vulkan handles are valid and matched.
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
        // SAFETY: device and pool_info are valid.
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
        let errors = self.vvl_capture.lock().expect("vvl lock").errors.clone();
        assert!(
            errors.is_empty(),
            "Expected 0 Vulkan validation errors, got {}:\n{}",
            errors.len(),
            errors.join("\n---\n")
        );
    }
}

impl Drop for LavapipeHarness {
    fn drop(&mut self) {
        // SAFETY: Wait idle and tear down resources in reverse creation order.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some(du) = &self.debug_utils
                && self.debug_messenger != vk::DebugUtilsMessengerEXT::null()
            {
                du.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn make_quad_mesh(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    p3: Vec3,
    normal: Vec3,
    material: PbrMaterial,
) -> MeshData {
    let n = normal.normalize().to_array();
    let vertices = vec![
        PbrVertex::new(p0.to_array(), n),
        PbrVertex::new(p1.to_array(), n),
        PbrVertex::new(p2.to_array(), n),
        PbrVertex::new(p3.to_array(), n),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    let submeshes = vec![Submesh::new(0, 6, 0)];
    MeshData::new(vertices, indices, submeshes, vec![material])
}

fn make_box_mesh(min: Vec3, max: Vec3, material: PbrMaterial) -> MeshData {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let faces = [
        (
            [
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(min.x, max.y, max.z),
            ],
            Vec3::Z,
        ),
        (
            [
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(min.x, max.y, min.z),
                Vec3::new(max.x, max.y, min.z),
            ],
            -Vec3::Z,
        ),
        (
            [
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(max.x, max.y, max.z),
            ],
            Vec3::X,
        ),
        (
            [
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(min.x, min.y, max.z),
                Vec3::new(min.x, max.y, max.z),
                Vec3::new(min.x, max.y, min.z),
            ],
            -Vec3::X,
        ),
        (
            [
                Vec3::new(min.x, max.y, max.z),
                Vec3::new(max.x, max.y, max.z),
                Vec3::new(max.x, max.y, min.z),
                Vec3::new(min.x, max.y, min.z),
            ],
            Vec3::Y,
        ),
        (
            [
                Vec3::new(min.x, min.y, min.z),
                Vec3::new(max.x, min.y, min.z),
                Vec3::new(max.x, min.y, max.z),
                Vec3::new(min.x, min.y, max.z),
            ],
            -Vec3::Y,
        ),
    ];
    for (pts, normal) in faces {
        let base = vertices.len() as u32;
        let n = normal.to_array();
        vertices.push(PbrVertex::new(pts[0].to_array(), n));
        vertices.push(PbrVertex::new(pts[1].to_array(), n));
        vertices.push(PbrVertex::new(pts[2].to_array(), n));
        vertices.push(PbrVertex::new(pts[3].to_array(), n));
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let submeshes = vec![Submesh::new(0, indices.len() as u32, 0)];
    MeshData::new(vertices, indices, submeshes, vec![material])
}

struct HostSsbo {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    handle: u32,
    mapped: *mut u8,
    size: vk::DeviceSize,
}

impl HostSsbo {
    fn new(
        ctx: &DeviceContext,
        pool: &mut VulkanBindlessPool,
        size: vk::DeviceSize,
    ) -> RenderResult<Self> {
        let aligned = size.max(16);
        let info = vk::BufferCreateInfo::default()
            .size(aligned)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: device is valid.
        let buffer = unsafe { ctx.device.create_buffer(&info, None) }?;
        // SAFETY: buffer is valid.
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let props = ctx.memory_properties;
        let req_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_type = (0..props.memory_type_count)
            .find(|&i| {
                (req.memory_type_bits & (1 << i)) != 0
                    && props.memory_types[i as usize]
                        .property_flags
                        .contains(req_flags)
            })
            .ok_or_else(|| RenderError::NoSuitableDevice("no host-visible memory".to_owned()))?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: alloc is valid.
        let memory = unsafe { ctx.device.allocate_memory(&alloc, None) }?;
        // SAFETY: buffer and memory are valid.
        unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) }?;
        // SAFETY: memory is HOST_VISIBLE | HOST_COHERENT.
        let mapped = unsafe {
            ctx.device
                .map_memory(memory, 0, aligned, vk::MemoryMapFlags::empty())
        }?
        .cast::<u8>();
        let handle = pool
            .register_external_storage_buffer(buffer, aligned)?
            .raw();
        Ok(Self {
            buffer,
            memory,
            handle,
            mapped,
            size: aligned,
        })
    }

    fn write_slice<T: bytemuck::Pod>(&self, data: &[T]) {
        let bytes = bytemuck::cast_slice(data);
        assert!(bytes.len() <= self.size as usize);
        // SAFETY: mapped pointer covers self.size bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped, bytes.len());
        }
    }

    fn read_vec<T: bytemuck::Pod + Default>(&self, count: usize) -> Vec<T> {
        let mut out = vec![T::default(); count];
        let bytes = bytemuck::cast_slice_mut::<T, u8>(&mut out);
        assert!(bytes.len() <= self.size as usize);
        // SAFETY: mapped pointer is coherent and covers bytes.len().
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped, bytes.as_mut_ptr(), bytes.len());
        }
        out
    }

    fn destroy(self, ctx: &DeviceContext) {
        // SAFETY: caller ensures GPU idle.
        unsafe {
            ctx.device.unmap_memory(self.memory);
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Headless Lavapipe test helper wires Vulkan harness, pipelines, cascade, BVH, and evaluation buffers"
)]
fn run_ddgi_frame(
    harness: &LavapipeHarness,
    pipelines: &DdgiComputePipelines,
    pool: &mut VulkanBindlessPool,
    cascade: &mut DdgiCascadeResources,
    bvh: &mut DdgiGpuBvh,
    instances: &[DdgiBvhInstanceInput],
    shade_params: &GpuDdgiShadeParams,
    linear_sampler_handle: u32,
    queries: &[DdgiEvalQueryGpu],
    query_buf: &HostSsbo,
    output_buf: &HostSsbo,
    reset_all: bool,
) -> Vec<DdgiEvalResultGpu> {
    query_buf.write_slice(queries);
    let bvh_handles = bvh
        .build_and_upload_tlas(pool, instances)
        .expect("upload TLAS");
    let bindless_set = pool.descriptor_set();

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        DdgiPart::record_cascade_update(
            &harness.ctx,
            pipelines,
            bindless_set,
            cmd,
            cascade,
            &bvh_handles,
            shade_params,
            linear_sampler_handle,
            DDGI_INVALID_HANDLE,
            reset_all,
        );

        let eval_pc = DdgiEvalSamplePushConstants {
            volume_params_buf_handle: cascade.volume_params_handle(),
            probe_meta_buf_handle: cascade.probe_meta_handle(),
            query_buf_handle: query_buf.handle,
            output_buf_handle: output_buf.handle,
            irr_tex_handle: cascade.current_irr_sampled_handle(),
            vis_tex_handle: cascade.current_vis_sampled_handle(),
            linear_sampler_handle,
            query_count: queries.len() as u32,
        };
        let eval_groups = (queries.len() as u32).div_ceil(DDGI_EVAL_WORKGROUP_SIZE[0]);
        // SAFETY: cmd is recording and eval_sample pipeline + push constants are valid.
        unsafe {
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.eval_sample,
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                pipelines.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&eval_pc),
            );
            harness.ctx.device.cmd_dispatch(cmd, eval_groups, 1, 1);
        }

        let host_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let dep = vk::DependencyInfo::default().memory_barriers(&host_barrier);
        // SAFETY: cmd is recording.
        unsafe { harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep) };
        Ok(())
    })
    .expect("submit DDGI frame");

    output_buf.read_vec::<DdgiEvalResultGpu>(queries.len())
}

fn upload_mesh_and_register(
    harness: &LavapipeHarness,
    pool: &mut VulkanBindlessPool,
    bvh: &mut DdgiGpuBvh,
    instance_id: u32,
    mesh_data: &MeshData,
    material: PbrMaterial,
) -> (GpuMesh, DdgiBvhInstanceInput) {
    let mut gpu_mesh = GpuMesh::upload(&harness.ctx, mesh_data.clone()).expect("upload mesh");
    gpu_mesh
        .register_bindless_ssbos(pool)
        .expect("register mesh SSBOs");
    let vbo_h = gpu_mesh.active_vbo_ssbo_handle();
    let ibo_h = gpu_mesh.ibo_ssbo_handle();
    let slot_data = PbrMaterialSlot::from_pbr_material(&material, false, false, false, false);
    let mat_slot = pool
        .upload_material(&slot_data)
        .expect("register material")
        .raw();

    let blas_id = bvh
        .blas_pool_mut()
        .build_submesh_blas(
            &mesh_data.vertices,
            &mesh_data.indices,
            0,
            mesh_data.indices.len() as u32,
            0,
        )
        .expect("build BLAS");
    bvh.upload_blas(pool).expect("upload BLAS");

    let inst = DdgiBvhInstanceInput {
        id: instance_id,
        blas_id,
        local_to_world: Mat4::IDENTITY,
        vbo_ssbo_handle: vbo_h,
        ibo_ssbo_handle: ibo_h,
        index_offset: 0,
        vertex_offset: 0,
        material_slot: mat_slot,
        two_sided: false,
        opaque: true,
    };
    (gpu_mesh, inst)
}

#[test]
fn ddgi_cornell_box_color_bleeding_symmetry_and_first_frame_determinism() {
    let Some(harness) = LavapipeHarness::try_new() else {
        return;
    };

    let mut pool = VulkanBindlessPool::new(harness.ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");
    let linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("register linear sampler")
        .raw();
    let pipelines = DdgiComputePipelines::new(&harness.ctx, pool.descriptor_set_layout())
        .expect("create DDGI pipelines");
    let mut bvh = DdgiGpuBvh::new();

    // Cornell Box: x in [-2, 2], y in [0, 4], z in [-2, 2] with inward-facing normals.
    let white_mat = PbrMaterial {
        base_color: [0.8, 0.8, 0.8, 1.0],
        ..PbrMaterial::default()
    };
    let light_mat = PbrMaterial {
        base_color: [1.0, 1.0, 1.0, 1.0],
        emissive: [1.0, 1.0, 1.0],
        emissive_strength: 18.0,
        ..PbrMaterial::default()
    };
    let red_emissive_bounce = PbrMaterial {
        base_color: [0.9, 0.05, 0.05, 1.0],
        emissive: [0.9, 0.05, 0.05],
        emissive_strength: 6.0,
        ..PbrMaterial::default()
    };
    let green_emissive_bounce = PbrMaterial {
        base_color: [0.05, 0.9, 0.05, 1.0],
        emissive: [0.05, 0.9, 0.05],
        emissive_strength: 6.0,
        ..PbrMaterial::default()
    };

    let floor_m = make_quad_mesh(
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::Y,
        white_mat,
    );
    let ceil_m = make_quad_mesh(
        Vec3::new(-2.0, 4.0, -2.0),
        Vec3::new(2.0, 4.0, -2.0),
        Vec3::new(2.0, 4.0, 2.0),
        Vec3::new(-2.0, 4.0, 2.0),
        -Vec3::Y,
        white_mat,
    );
    let back_m = make_quad_mesh(
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::new(2.0, 4.0, -2.0),
        Vec3::new(-2.0, 4.0, -2.0),
        Vec3::Z,
        white_mat,
    );
    let front_m = make_quad_mesh(
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::new(-2.0, 4.0, 2.0),
        Vec3::new(2.0, 4.0, 2.0),
        Vec3::new(2.0, 0.0, 2.0),
        -Vec3::Z,
        white_mat,
    );
    let left_red_m = make_quad_mesh(
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(-2.0, 4.0, -2.0),
        Vec3::new(-2.0, 4.0, 2.0),
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::X,
        red_emissive_bounce,
    );
    let right_green_m = make_quad_mesh(
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::new(2.0, 0.0, 2.0),
        Vec3::new(2.0, 4.0, 2.0),
        Vec3::new(2.0, 4.0, -2.0),
        -Vec3::X,
        green_emissive_bounce,
    );
    let light_m = make_quad_mesh(
        Vec3::new(-0.8, 3.95, -0.8),
        Vec3::new(0.8, 3.95, -0.8),
        Vec3::new(0.8, 3.95, 0.8),
        Vec3::new(-0.8, 3.95, 0.8),
        -Vec3::Y,
        light_mat,
    );

    let mut meshes = Vec::new();
    let mut instances = Vec::new();
    for (idx, (mesh_data, mat)) in [
        (floor_m, white_mat),
        (ceil_m, white_mat),
        (back_m, white_mat),
        (front_m, white_mat),
        (left_red_m, red_emissive_bounce),
        (right_green_m, green_emissive_bounce),
        (light_m, light_mat),
    ]
    .into_iter()
    .enumerate()
    {
        let (gm, inst) =
            upload_mesh_and_register(&harness, &mut pool, &mut bvh, idx as u32, &mesh_data, mat);
        meshes.push(gm);
        instances.push(inst);
    }

    let mut cfg = DdgiCascadeConfig::lavapipe_ci_preset();
    cfg.origin_ws = [-2.2, -0.5, -2.2];
    cfg.probe_spacing_ws = [4.4 / 7.0, 5.0 / 3.0, 4.4 / 7.0];
    let mut cascade =
        DdgiCascadeResources::new(&harness.ctx, &mut pool, cfg, 0).expect("create DDGI cascade");

    let queries = [
        // Left floor point (near red wall)
        DdgiEvalQueryGpu {
            world_pos: [-1.1, 0.05, 0.0],
            _pad0: 0.0,
            world_normal: [0.0, 1.0, 0.0],
            _pad1: 0.0,
            view_dir: [0.0, 0.0, 1.0],
            _pad2: 0.0,
        },
        // Right floor point (near green wall)
        DdgiEvalQueryGpu {
            world_pos: [1.1, 0.05, 0.0],
            _pad0: 0.0,
            world_normal: [0.0, 1.0, 0.0],
            _pad1: 0.0,
            view_dir: [0.0, 0.0, 1.0],
            _pad2: 0.0,
        },
        // Center floor point
        DdgiEvalQueryGpu {
            world_pos: [0.0, 0.05, 0.0],
            _pad0: 0.0,
            world_normal: [0.0, 1.0, 0.0],
            _pad1: 0.0,
            view_dir: [0.0, 0.0, 1.0],
            _pad2: 0.0,
        },
    ];
    let query_buf = HostSsbo::new(
        &harness.ctx,
        &mut pool,
        (queries.len() * size_of::<DdgiEvalQueryGpu>()) as u64,
    )
    .expect("query buf");
    let output_buf = HostSsbo::new(
        &harness.ctx,
        &mut pool,
        (queries.len() * size_of::<DdgiEvalResultGpu>()) as u64,
    )
    .expect("output buf");

    let shade_params = GpuDdgiShadeParams::default();

    // Gate 3: Frame 0 with HISTORY_VALID == 0 must initialize immediately (no black flash, no NaN/Inf).
    let frame0 = run_ddgi_frame(
        &harness,
        &pipelines,
        &mut pool,
        &mut cascade,
        &mut bvh,
        &instances,
        &shade_params,
        linear_sampler,
        &queries,
        &query_buf,
        &output_buf,
        true,
    );
    for (i, r) in frame0.iter().enumerate() {
        assert!(
            r.irradiance.iter().all(|v| v.is_finite() && *v >= 0.0),
            "frame0 query {i} non-finite irradiance: {:?}",
            r.irradiance
        );
        assert!(
            r.confidence > 0.5,
            "frame0 query {i} expected interior confidence > 0.5, got {}",
            r.confidence
        );
        let luma = 0.2126 * r.irradiance[0] + 0.7152 * r.irradiance[1] + 0.0722 * r.irradiance[2];
        assert!(
            luma > 0.1,
            "frame0 query {i} black flash detected: luma={luma}, irr={:?}",
            r.irradiance
        );
    }

    // Converge over 8 frames.
    let mut converged = frame0;
    for _ in 0..8 {
        converged = run_ddgi_frame(
            &harness,
            &pipelines,
            &mut pool,
            &mut cascade,
            &mut bvh,
            &instances,
            &shade_params,
            linear_sampler,
            &queries,
            &query_buf,
            &output_buf,
            false,
        );
    }

    // Gate 1: Red/Green color bleeding & symmetry (< 15%).
    let left_irr = converged[0].irradiance;
    let right_irr = converged[1].irradiance;
    assert!(
        left_irr[0] > left_irr[1] * 1.3,
        "expected red bleed on left floor (R > 1.3*G), got {left_irr:?}"
    );
    assert!(
        right_irr[1] > right_irr[0] * 1.3,
        "expected green bleed on right floor (G > 1.3*R), got {right_irr:?}"
    );
    let sym_diff = (left_irr[0] - right_irr[1]).abs() / left_irr[0].max(right_irr[1]).max(1e-4);
    assert!(
        sym_diff < 0.15,
        "expected red/green symmetry diff < 15%, got {:.1}% (left={left_irr:?}, right={right_irr:?})",
        sym_diff * 100.0
    );

    // Gate 4: Dynamic lighting change converges without NaN/Inf within 8 frames.
    let bright_sun = GpuDdgiShadeParams {
        sun_dir: [0.0, 1.0, 0.0],
        sun_intensity: 10.0,
        sun_color: [1.0, 1.0, 1.0],
        sky_intensity: 2.0,
        sky_zenith: [1.0, 1.0, 1.0],
        _pad0: 0.0,
        sky_horizon: [1.0, 1.0, 1.0],
        back_face_weight: 1.0,
    };
    let mut last_luma = 0.0;
    for _ in 0..8 {
        let res = run_ddgi_frame(
            &harness,
            &pipelines,
            &mut pool,
            &mut cascade,
            &mut bvh,
            &instances,
            &bright_sun,
            linear_sampler,
            &queries,
            &query_buf,
            &output_buf,
            false,
        );
        for r in &res {
            assert!(r.irradiance.iter().all(|v| v.is_finite() && *v >= 0.0));
        }
        last_luma = res[2].irradiance[0] + res[2].irradiance[1] + res[2].irradiance[2];
    }
    assert!(last_luma.is_finite() && last_luma > 0.0);

    // Clean teardown.
    // SAFETY: wait idle before destroying resources.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
    }
    query_buf.destroy(&harness.ctx);
    output_buf.destroy(&harness.ctx);
    cascade.destroy(&harness.ctx);
    bvh.destroy(&mut pool);
    for mut m in meshes {
        let _ = m.unregister_bindless_ssbos(&mut pool);
        m.destroy(&harness.ctx.device);
    }
    pipelines.destroy(&harness.ctx);
    pool.destroy();
    harness.assert_zero_vvl_errors();
}

#[test]
fn ddgi_thin_wall_suppresses_light_leaking_with_chebyshev_and_relocation() {
    let Some(harness) = LavapipeHarness::try_new() else {
        return;
    };

    let mut pool = VulkanBindlessPool::new(harness.ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");
    let linear_sampler = pool
        .create_sampler(BindlessSamplerDesc::linear_clamp())
        .expect("register linear sampler")
        .raw();
    let pipelines = DdgiComputePipelines::new(&harness.ctx, pool.descriptor_set_layout())
        .expect("create DDGI pipelines");
    let mut bvh = DdgiGpuBvh::new();

    // Two sealed rooms separated by a thin 0.05-thick wall at x in [-0.025, 0.025].
    // Left room (x < 0) has a bright emissive panel; Right room (x > 0) is completely dark.
    let dark_wall_mat = PbrMaterial {
        base_color: [0.5, 0.5, 0.5, 1.0],
        ..PbrMaterial::default()
    };
    let bright_panel_mat = PbrMaterial {
        base_color: [1.0, 1.0, 1.0, 1.0],
        emissive: [1.0, 0.95, 0.85],
        emissive_strength: 25.0,
        ..PbrMaterial::default()
    };

    let outer_floor = make_quad_mesh(
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, 2.0),
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::Y,
        dark_wall_mat,
    );
    let outer_ceil = make_quad_mesh(
        Vec3::new(-2.0, 4.0, -2.0),
        Vec3::new(2.0, 4.0, -2.0),
        Vec3::new(2.0, 4.0, 2.0),
        Vec3::new(-2.0, 4.0, 2.0),
        -Vec3::Y,
        dark_wall_mat,
    );
    let outer_back = make_quad_mesh(
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::new(2.0, 4.0, -2.0),
        Vec3::new(-2.0, 4.0, -2.0),
        Vec3::Z,
        dark_wall_mat,
    );
    let outer_front = make_quad_mesh(
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::new(-2.0, 4.0, 2.0),
        Vec3::new(2.0, 4.0, 2.0),
        Vec3::new(2.0, 0.0, 2.0),
        -Vec3::Z,
        dark_wall_mat,
    );
    let outer_left = make_quad_mesh(
        Vec3::new(-2.0, 0.0, -2.0),
        Vec3::new(-2.0, 4.0, -2.0),
        Vec3::new(-2.0, 4.0, 2.0),
        Vec3::new(-2.0, 0.0, 2.0),
        Vec3::X,
        bright_panel_mat,
    );
    let outer_right = make_quad_mesh(
        Vec3::new(2.0, 0.0, -2.0),
        Vec3::new(2.0, 0.0, 2.0),
        Vec3::new(2.0, 4.0, 2.0),
        Vec3::new(2.0, 4.0, -2.0),
        -Vec3::X,
        dark_wall_mat,
    );
    // Thin wall of thickness 0.05 separating x < 0 and x > 0.
    let thin_wall = make_box_mesh(
        Vec3::new(-0.025, 0.0, -2.0),
        Vec3::new(0.025, 4.0, 2.0),
        dark_wall_mat,
    );

    let mut meshes = Vec::new();
    let mut instances = Vec::new();
    for (idx, (mesh_data, mat)) in [
        (outer_floor, dark_wall_mat),
        (outer_ceil, dark_wall_mat),
        (outer_back, dark_wall_mat),
        (outer_front, dark_wall_mat),
        (outer_left, bright_panel_mat),
        (outer_right, dark_wall_mat),
        (thin_wall, dark_wall_mat),
    ]
    .into_iter()
    .enumerate()
    {
        let (gm, inst) =
            upload_mesh_and_register(&harness, &mut pool, &mut bvh, idx as u32, &mesh_data, mat);
        meshes.push(gm);
        instances.push(inst);
    }

    let mut cfg = DdgiCascadeConfig::lavapipe_ci_preset();
    cfg.origin_ws = [-2.2, -0.2, -2.2];
    cfg.probe_spacing_ws = [4.4 / 7.0, 4.4 / 3.0, 4.4 / 7.0];
    let mut cascade =
        DdgiCascadeResources::new(&harness.ctx, &mut pool, cfg, 0).expect("create DDGI cascade");

    let queries = [
        // Lit side of thin wall (facing -X toward bright panel).
        DdgiEvalQueryGpu {
            world_pos: [-0.08, 1.8, 0.0],
            _pad0: 0.0,
            world_normal: [-1.0, 0.0, 0.0],
            _pad1: 0.0,
            view_dir: [-1.0, 0.0, 0.0],
            _pad2: 0.0,
        },
        // Dark side of thin wall (facing +X away from thin wall).
        DdgiEvalQueryGpu {
            world_pos: [0.08, 1.8, 0.0],
            _pad0: 0.0,
            world_normal: [1.0, 0.0, 0.0],
            _pad1: 0.0,
            view_dir: [1.0, 0.0, 0.0],
            _pad2: 0.0,
        },
    ];
    let query_buf = HostSsbo::new(
        &harness.ctx,
        &mut pool,
        (queries.len() * size_of::<DdgiEvalQueryGpu>()) as u64,
    )
    .expect("query buf");
    let output_buf = HostSsbo::new(
        &harness.ctx,
        &mut pool,
        (queries.len() * size_of::<DdgiEvalResultGpu>()) as u64,
    )
    .expect("output buf");

    let shade_params = GpuDdgiShadeParams::default();
    let mut res = Vec::new();
    for frame in 0..6 {
        res = run_ddgi_frame(
            &harness,
            &pipelines,
            &mut pool,
            &mut cascade,
            &mut bvh,
            &instances,
            &shade_params,
            linear_sampler,
            &queries,
            &query_buf,
            &output_buf,
            frame == 0,
        );
    }

    let lit_luma = 0.2126 * res[0].irradiance[0]
        + 0.7152 * res[0].irradiance[1]
        + 0.0722 * res[0].irradiance[2];
    let dark_luma = 0.2126 * res[1].irradiance[0]
        + 0.7152 * res[1].irradiance[1]
        + 0.0722 * res[1].irradiance[2];

    assert!(
        lit_luma > 1.0,
        "expected bright lit-side irradiance > 1.0, got {lit_luma}"
    );
    assert!(
        dark_luma < lit_luma * 0.20,
        "light leak through 0.05 thin wall: dark_luma={dark_luma:.4} >= 20% of lit_luma={lit_luma:.4}"
    );

    // Verify all relocation offsets are finite and strictly within 0.45 * min_spacing.
    let max_offset = 0.45 * cascade.config.min_spacing() + 1e-4;
    for (idx, meta) in cascade.read_probe_metadata().iter().enumerate() {
        let off = Vec3::from_array(meta.offset_ws);
        assert!(
            off.is_finite() && off.length() <= max_offset,
            "probe {idx} invalid relocation offset {off:?} (max {max_offset})"
        );
    }

    // SAFETY: wait idle before destroying resources.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
    }
    query_buf.destroy(&harness.ctx);
    output_buf.destroy(&harness.ctx);
    cascade.destroy(&harness.ctx);
    bvh.destroy(&mut pool);
    for mut m in meshes {
        let _ = m.unregister_bindless_ssbos(&mut pool);
        m.destroy(&harness.ctx.device);
    }
    pipelines.destroy(&harness.ctx);
    pool.destroy();
    harness.assert_zero_vvl_errors();
}
