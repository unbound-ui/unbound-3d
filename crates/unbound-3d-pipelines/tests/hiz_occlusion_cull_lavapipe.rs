use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::{
    CameraProjection, CameraState, MeshData, PbrMaterial, PbrVertex, RenderLayerMask, Submesh,
    SurfaceShadingFlags,
};
use unbound_3d_pipelines::passes::{
    CULL_FLAG_DISABLE_OCCLUSION, DepthNormalPrepassConfig, DepthNormalPrepassPart, GpuCullInstance,
    GpuMeshDrawTemplate, HIZ_CULL_MAX_CI_SMOKE_INSTANCES, HiZCullBufferSet, HiZCullInstanceInput,
    HiZCullParamsGpu, HiZOcclusionCullConfig, HiZOcclusionCullPart, INVALID_HIZ_CULL_HANDLE,
    build_hiz_cull_buckets, compute_hiz_mip_extents, hiz_cull_bitset_u32_words,
};
use unbound_3d_render::math::{camera_view_proj, viewport_aspect};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageDesc, cmd_transition_image, cmd_transition_image_subresource,
    submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessSamplerDesc, BindlessSamplerHandle,
    BindlessTextureHandle, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId,
    CanvasLifetime, CanvasUsage, DeviceContext, GpuInstanceData, GpuMesh, ImageBarrierDesc,
    ImageSubresourceBarrierDesc, MeshDrawBinding, MeshId, PassCommand, PassExecutionStats,
    RenderGraphExecutor, ResolvedCanvas, ShaderPipelineCache, ShaderPipelineDesc,
    ShaderPipelineHandle, SimpleDrawResourceTable, StrategyFramePlan, VulkanBindlessPool,
    record_draw_primitive, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};

#[derive(Default)]
struct VvlLog {
    errors: Vec<String>,
    warnings: Vec<String>,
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
            String::new()
        } else {
            CStr::from_ptr(data.p_message)
                .to_string_lossy()
                .into_owned()
        }
    };
    // SAFETY: user_data points to the pinned Arc<Mutex<VvlLog>> owned by ValidatedHarness.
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

fn gpu_test_env_requested() -> Option<String> {
    std::env::var("UNBOUND_TEST_GPU")
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

struct HiZMipImage {
    gpu_image: GpuImage,
    mip_views: Vec<vk::ImageView>,
    mip_levels: u32,
    width: u32,
    height: u32,
    bindless_handle: BindlessTextureHandle,
}

impl HiZMipImage {
    fn new(ctx: &DeviceContext, pool: &mut VulkanBindlessPool, width: u32, height: u32) -> Self {
        let mip_levels = compute_hiz_mip_extents(width, height, 0).len() as u32;
        let gpu_image = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                flags: vk::ImageCreateFlags::empty(),
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R32_SFLOAT,
                usage: vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
            },
        )
        .expect("create Hi-Z R32Float mip image");

        let mut mip_views = Vec::with_capacity(mip_levels as usize);
        for mip in 0..mip_levels {
            let view_info = vk::ImageViewCreateInfo::default()
                .image(gpu_image.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(vk::Format::R32_SFLOAT)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: mip,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: gpu_image is valid and mip is in 0..mip_levels.
            let view = unsafe { ctx.device.create_image_view(&view_info, None) }
                .expect("create Hi-Z per-mip image view");
            mip_views.push(view);
        }

        let bindless_handle = pool
            .register_external_texture_2d(gpu_image.view)
            .expect("register Hi-Z texture in bindless pool");

        Self {
            gpu_image,
            mip_views,
            mip_levels,
            width,
            height,
            bindless_handle,
        }
    }

    fn as_resolved_canvas(&self) -> ResolvedCanvas {
        ResolvedCanvas {
            image: self.gpu_image.image,
            view: self.gpu_image.view,
            sampled_view: self.gpu_image.view,
            format: vk::Format::R32_SFLOAT,
            extent: (self.width, self.height, 1),
            mip_levels: self.mip_levels,
            array_layers: 1,
            aspect: vk::ImageAspectFlags::COLOR,
        }
    }

    fn destroy(mut self, device: &ash::Device, pool: &mut VulkanBindlessPool) {
        let _ = pool.unregister_texture_2d(self.bindless_handle);
        for v in self.mip_views {
            // SAFETY: caller ensures GPU idle before destroying views.
            unsafe {
                device.destroy_image_view(v, None);
            }
        }
        self.gpu_image.destroy(device);
    }
}

struct ValidatedHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    pool: VulkanBindlessPool,
    hiz_sampler: BindlessSamplerHandle,
    hiz_copy_set_layout: vk::DescriptorSetLayout,
    hiz_ds_set_layout: vk::DescriptorSetLayout,
    hiz_desc_pool: vk::DescriptorPool,
}

impl ValidatedHarness {
    fn try_new() -> Option<Self> {
        let explicit_gpu = gpu_test_env_requested();
        // SAFETY: loading Vulkan loader library.
        let entry = match unsafe { ash::Entry::load() } {
            Ok(e) => e,
            Err(err) => {
                if explicit_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set but Vulkan loader failed: {err}");
                }
                eprintln!("[skip] Vulkan loader unavailable: {err}");
                return None;
            }
        };

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-hiz-cull-test")
            .api_version(vk::API_VERSION_1_3);

        let avail_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_debug_utils = avail_exts.iter().any(|p| {
            // SAFETY: extension_name is NUL-terminated ASCII from Vulkan.
            let name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let avail_layers =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = avail_layers.iter().any(|l| {
            // SAFETY: layer_name is NUL-terminated ASCII from Vulkan.
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == c"VK_LAYER_KHRONOS_validation"
        });

        let mut ext_ptrs: Vec<*const i8> = Vec::new();
        if has_debug_utils {
            ext_ptrs.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let mut layer_ptrs: Vec<*const i8> = Vec::new();
        if has_vvl {
            layer_ptrs.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
        }

        let inst_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs)
            .enabled_layer_names(&layer_ptrs);

        // SAFETY: creating Vulkan instance with verified extensions and layers.
        let instance = match unsafe { entry.create_instance(&inst_info, None) } {
            Ok(i) => i,
            Err(err) => {
                if explicit_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set but Vulkan instance creation failed: {err}");
                }
                eprintln!("[skip] Vulkan instance unavailable: {err}");
                return None;
            }
        };

        let vvl_log = Arc::new(Mutex::new(VvlLog::default()));
        let debug_utils = if has_debug_utils {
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
            // SAFETY: vvl_log Arc lives inside ValidatedHarness longer than debug messenger.
            unsafe { loader.create_debug_utils_messenger(&msg_info, None) }
                .ok()
                .map(|m| (loader, m))
        } else {
            None
        };

        // SAFETY: enumerating physical devices from a valid instance.
        let pdevs = match unsafe { instance.enumerate_physical_devices() } {
            Ok(list) if !list.is_empty() => list,
            _ => {
                if explicit_gpu.is_some() {
                    panic!("UNBOUND_TEST_GPU is set but no Vulkan physical devices were found");
                }
                eprintln!("[skip] no Vulkan physical device found");
                if let Some((loader, m)) = debug_utils {
                    // SAFETY: destroying messenger before instance.
                    unsafe { loader.destroy_debug_utils_messenger(m, None) };
                }
                // SAFETY: destroying instance with no child handles left.
                unsafe { instance.destroy_instance(None) };
                return None;
            }
        };

        let prefer_cpu = explicit_gpu
            .as_deref()
            .is_some_and(|v| v.eq_ignore_ascii_case("cpu"));
        let physical_device = pdevs
            .iter()
            .copied()
            .find(|&pd| {
                // SAFETY: querying device properties from valid physical device.
                let props = unsafe { instance.get_physical_device_properties(pd) };
                if prefer_cpu {
                    props.device_type == vk::PhysicalDeviceType::CPU
                } else {
                    true
                }
            })
            .unwrap_or(pdevs[0]);

        let mut vk12_supported = vk::PhysicalDeviceVulkan12Features::default();
        let mut feats2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_supported);
        // SAFETY: querying Vulkan 1.2 feature support.
        unsafe { instance.get_physical_device_features2(physical_device, &mut feats2) };
        if let Err(err) = validate_bindless_vulkan12_features(&vk12_supported) {
            if explicit_gpu.is_some() {
                panic!("device lacks bindless Vulkan 1.2 features: {err:?}");
            }
            eprintln!("[skip] bindless Vulkan 1.2 unsupported: {err:?}");
            if let Some((loader, m)) = debug_utils {
                // SAFETY: destroying messenger before instance.
                unsafe { loader.destroy_debug_utils_messenger(m, None) };
            }
            // SAFETY: destroying instance.
            unsafe { instance.destroy_instance(None) };
            return None;
        }

        // SAFETY: querying queue families.
        let qprops =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let queue_family_index = qprops
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .map(|(i, _)| i as u32)
            .expect("graphics+compute queue family");

        let prios = [1.0_f32];
        let q_infos = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&prios)];

        let mut vk11 = vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut vk12 = required_bindless_vulkan12_features().draw_indirect_count(true);
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let dev_feats = vk::PhysicalDeviceFeatures {
            multi_draw_indirect: vk::TRUE,
            ..Default::default()
        };

        let dev_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_infos)
            .enabled_features(&dev_feats)
            .push_next(&mut vk11)
            .push_next(&mut vk12)
            .push_next(&mut vk13);

        // SAFETY: creating logical device with validated features.
        let device = unsafe { instance.create_device(physical_device, &dev_info, None) }
            .expect("create Vulkan logical device");
        // SAFETY: retrieving graphics+compute queue 0.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        // SAFETY: constructing DeviceContext from valid Vulkan handles.
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device,
                queue,
                queue_family_index,
            )
        };
        let device = ctx.device.clone();

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(queue_family_index);
        // SAFETY: creating command pool on valid device.
        let command_pool =
            unsafe { device.create_command_pool(&pool_info, None) }.expect("create command pool");

        let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
            .expect("create VulkanBindlessPool");
        let hiz_sampler = pool
            .create_sampler(BindlessSamplerDesc {
                mag_filter: vk::Filter::NEAREST,
                min_filter: vk::Filter::NEAREST,
                mipmap_mode: vk::SamplerMipmapMode::NEAREST,
                address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                max_anisotropy: None,
                min_lod: 0.0,
                max_lod: vk::LOD_CLAMP_NONE,
            })
            .expect("create Hi-Z nearest clamp sampler");

        let copy_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: creating descriptor set layout for Hi-Z copy pass.
        let hiz_copy_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&copy_bindings),
                None,
            )
        }
        .expect("create hiz_copy_set_layout");

        let ds_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        // SAFETY: creating descriptor set layout for Hi-Z downsample pass.
        let hiz_ds_set_layout = unsafe {
            device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&ds_bindings),
                None,
            )
        }
        .expect("create hiz_ds_set_layout");

        let desc_pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 128,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 512,
            },
        ];
        // SAFETY: creating descriptor pool for Hi-Z mip passes.
        let hiz_desc_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                    .max_sets(256)
                    .pool_sizes(&desc_pool_sizes),
                None,
            )
        }
        .expect("create hiz_desc_pool");

        Some(Self {
            _entry: entry,
            instance,
            debug_utils,
            vvl_log,
            ctx,
            command_pool,
            pool,
            hiz_sampler,
            hiz_copy_set_layout,
            hiz_ds_set_layout,
            hiz_desc_pool,
        })
    }

    fn assert_zero_vvl_errors(&self, context: &str) {
        let guard = self.vvl_log.lock().expect("lock vvl log");
        assert!(
            guard.errors.is_empty(),
            "[{context}] expected 0 VVL errors, got {}:\n{}",
            guard.errors.len(),
            guard.errors.join("\n---\n")
        );
    }

    fn destroy(mut self) {
        // SAFETY: waiting for device idle before cleanup.
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        let _ = self.pool.destroy_sampler(self.hiz_sampler);
        self.pool.destroy();
        // SAFETY: destroying owned Vulkan resources in reverse order.
        unsafe {
            self.ctx
                .device
                .destroy_descriptor_pool(self.hiz_desc_pool, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.hiz_ds_set_layout, None);
            self.ctx
                .device
                .destroy_descriptor_set_layout(self.hiz_copy_set_layout, None);
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some((loader, m)) = self.debug_utils {
                loader.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn make_unit_cube_mesh() -> MeshData {
    let corners: [([f32; 3], [f32; 3]); 24] = [
        ([-0.5, -0.5, 0.5], [0.0, 0.0, 1.0]),
        ([0.5, -0.5, 0.5], [0.0, 0.0, 1.0]),
        ([0.5, 0.5, 0.5], [0.0, 0.0, 1.0]),
        ([-0.5, 0.5, 0.5], [0.0, 0.0, 1.0]),
        ([0.5, -0.5, -0.5], [0.0, 0.0, -1.0]),
        ([-0.5, -0.5, -0.5], [0.0, 0.0, -1.0]),
        ([-0.5, 0.5, -0.5], [0.0, 0.0, -1.0]),
        ([0.5, 0.5, -0.5], [0.0, 0.0, -1.0]),
        ([-0.5, 0.5, 0.5], [0.0, 1.0, 0.0]),
        ([0.5, 0.5, 0.5], [0.0, 1.0, 0.0]),
        ([0.5, 0.5, -0.5], [0.0, 1.0, 0.0]),
        ([-0.5, 0.5, -0.5], [0.0, 1.0, 0.0]),
        ([-0.5, -0.5, -0.5], [0.0, -1.0, 0.0]),
        ([0.5, -0.5, -0.5], [0.0, -1.0, 0.0]),
        ([0.5, -0.5, 0.5], [0.0, -1.0, 0.0]),
        ([-0.5, -0.5, 0.5], [0.0, -1.0, 0.0]),
        ([0.5, -0.5, 0.5], [1.0, 0.0, 0.0]),
        ([0.5, -0.5, -0.5], [1.0, 0.0, 0.0]),
        ([0.5, 0.5, -0.5], [1.0, 0.0, 0.0]),
        ([0.5, 0.5, 0.5], [1.0, 0.0, 0.0]),
        ([-0.5, -0.5, -0.5], [-1.0, 0.0, 0.0]),
        ([-0.5, -0.5, 0.5], [-1.0, 0.0, 0.0]),
        ([-0.5, 0.5, 0.5], [-1.0, 0.0, 0.0]),
        ([-0.5, 0.5, -0.5], [-1.0, 0.0, 0.0]),
    ];

    let vertices: Vec<PbrVertex> = corners
        .iter()
        .map(|&(position, normal)| PbrVertex {
            position,
            normal,
            uv0: [0.0, 0.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        })
        .collect();

    let mut indices = Vec::with_capacity(36);
    for face in 0..6_u32 {
        let base = face * 4;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    MeshData::new(
        vertices,
        indices,
        vec![Submesh::new(0, 36, 0)],
        vec![PbrMaterial::default()],
    )
}

fn instance_from_box(
    center: Vec3,
    half_extents: Vec3,
    flags: u32,
    idx: u32,
) -> (GpuInstanceData, GpuCullInstance) {
    let model = Mat4::from_translation(center) * Mat4::from_scale(half_extents * 2.0);
    let cols = model.to_cols_array_2d();
    let gpu_inst = GpuInstanceData {
        model_col0: cols[0],
        model_col1: cols[1],
        model_col2: cols[2],
        model_col3: cols[3],
        color_tint: [1.0, 1.0, 1.0, 1.0],
        material_params: [1.0, 0.5, 1.0, 0.0],
    };
    let cull_inst = GpuCullInstance {
        aabb_min: (center - half_extents).to_array(),
        mesh_template_id: 0,
        aabb_max: (center + half_extents).to_array(),
        instance_data_idx: idx,
        lod_distances: [0.0; 4],
        cull_flags: flags,
        layer_mask_low32: 1,
        material_slot: 0,
        bucket_idx: 0,
    };
    (gpu_inst, cull_inst)
}

struct FrameRunResult {
    pass1_count: u32,
    pass2_count: u32,
    visibility_bits: Vec<u32>,
    frustum_bits: Vec<u32>,
    depth_pixels: Vec<f32>,
}

struct TwoPassSceneRunner {
    width: u32,
    height: u32,
    mesh_id: MeshId,
    gpu_mesh: GpuMesh,
    executor: RenderGraphExecutor,
    hiz_mid: HiZMipImage,
    hiz_hist: [HiZMipImage; 2],
    hist_write_idx: usize,
    buffers: HiZCullBufferSet,
    instance_data_buf: GpuBuffer,
    instance_data_handle: BindlessBufferHandle,
    depth_readback: GpuBuffer,
    max_instances: u32,
}

impl TwoPassSceneRunner {
    fn new(harness: &mut ValidatedHarness, width: u32, height: u32, max_instances: u32) -> Self {
        assert!(max_instances <= HIZ_CULL_MAX_CI_SMOKE_INSTANCES);
        let mesh_data = make_unit_cube_mesh();
        let gpu_mesh = GpuMesh::upload(&harness.ctx, mesh_data).expect("upload unit cube mesh");
        let mesh_id = MeshId::new(1);

        let executor = RenderGraphExecutor::new(harness.ctx.clone());
        let hiz_mid = HiZMipImage::new(&harness.ctx, &mut harness.pool, width, height);
        let hiz_hist = [
            HiZMipImage::new(&harness.ctx, &mut harness.pool, width, height),
            HiZMipImage::new(&harness.ctx, &mut harness.pool, width, height),
        ];

        let cap = max_instances.max(1);
        let bitset_bytes = (hiz_cull_bitset_u32_words(cap) as u64) * 4;
        let params_pass1_buf = harness
            .pool
            .create_storage_buffer(core::mem::size_of::<HiZCullParamsGpu>() as u64, None)
            .expect("params_pass1_buf");
        let params_pass2_buf = harness
            .pool
            .create_storage_buffer(core::mem::size_of::<HiZCullParamsGpu>() as u64, None)
            .expect("params_pass2_buf");
        let instances_buf = harness
            .pool
            .create_storage_buffer(
                (cap as u64) * (core::mem::size_of::<GpuCullInstance>() as u64),
                None,
            )
            .expect("instances_buf");
        let templates_buf = harness
            .pool
            .create_storage_buffer(core::mem::size_of::<GpuMeshDrawTemplate>() as u64, None)
            .expect("templates_buf");
        let buckets_buf = harness
            .pool
            .create_storage_buffer(
                16 * (core::mem::size_of::<unbound_3d_pipelines::passes::GpuHiZCullBucket>()
                    as u64),
                None,
            )
            .expect("buckets_buf");
        let indirect_cmds_pass1_buf = harness
            .pool
            .create_storage_buffer(
                (cap as u64) * (core::mem::size_of::<GpuMeshDrawTemplate>() as u64),
                None,
            )
            .expect("indirect_cmds_pass1_buf");
        let draw_counts_pass1_buf = harness
            .pool
            .create_storage_buffer(16 * 4, None)
            .expect("draw_counts_pass1_buf");
        let indirect_cmds_pass2_buf = harness
            .pool
            .create_storage_buffer(
                (cap as u64) * (core::mem::size_of::<GpuMeshDrawTemplate>() as u64),
                None,
            )
            .expect("indirect_cmds_pass2_buf");
        let draw_counts_pass2_buf = harness
            .pool
            .create_storage_buffer(16 * 4, None)
            .expect("draw_counts_pass2_buf");
        let visibility_bitset_buf = harness
            .pool
            .create_storage_buffer(bitset_bytes, None)
            .expect("visibility_bitset_buf");
        let frustum_bitset_buf = harness
            .pool
            .create_storage_buffer(bitset_bytes, None)
            .expect("frustum_bitset_buf");
        let instance_data_size = (cap as u64) * (core::mem::size_of::<GpuInstanceData>() as u64);
        let instance_data_buf = GpuBuffer::new(
            &harness.ctx,
            instance_data_size,
            vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create instance_data_buf");
        let instance_data_handle = harness
            .pool
            .register_external_storage_buffer(instance_data_buf.buffer, instance_data_size)
            .expect("register instance_data_buf");

        let template = GpuMeshDrawTemplate {
            index_count: 36,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        };
        harness
            .pool
            .update_storage_buffer(templates_buf, bytemuck::bytes_of(&template))
            .expect("upload mesh draw template");

        let depth_readback = GpuBuffer::new(
            &harness.ctx,
            u64::from(width) * u64::from(height) * 4,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create depth readback buffer");

        let buffers = HiZCullBufferSet {
            params_pass1_buf,
            params_pass2_buf,
            instances_buf,
            templates_buf,
            buckets_buf,
            indirect_cmds_pass1_buf,
            draw_counts_pass1_buf,
            indirect_cmds_pass2_buf,
            draw_counts_pass2_buf,
            visibility_bitset_buf,
            frustum_bitset_buf,
        };

        Self {
            width,
            height,
            mesh_id,
            gpu_mesh,
            executor,
            hiz_mid,
            hiz_hist,
            hist_write_idx: 0,
            buffers,
            instance_data_buf,
            instance_data_handle,
            depth_readback,
            max_instances: cap,
        }
    }

    fn run_frame(
        &mut self,
        harness: &mut ValidatedHarness,
        gpu_instances: &[GpuInstanceData],
        cull_instances: &[GpuCullInstance],
        curr_vp: [[f32; 4]; 4],
        prev_vp: [[f32; 4]; 4],
        history_valid: bool,
    ) -> FrameRunResult {
        assert_eq!(gpu_instances.len(), cull_instances.len());
        let instance_count = cull_instances.len() as u32;
        assert!(instance_count <= self.max_instances);

        let inputs: Vec<HiZCullInstanceInput> = cull_instances
            .iter()
            .copied()
            .map(|instance| HiZCullInstanceInput {
                mesh_id: self.mesh_id,
                pipeline: ShaderPipelineHandle::new(0),
                instance,
            })
            .collect();
        let bucket_plan = build_hiz_cull_buckets(&inputs);

        if !gpu_instances.is_empty() {
            self.instance_data_buf
                .write_bytes(&harness.ctx.device, bytemuck::cast_slice(gpu_instances))
                .expect("upload instance data");
            harness
                .pool
                .update_storage_buffer(
                    self.buffers.instances_buf,
                    bytemuck::cast_slice(&bucket_plan.instances),
                )
                .expect("upload cull instances");
            harness
                .pool
                .update_storage_buffer(
                    self.buffers.buckets_buf,
                    bytemuck::cast_slice(&bucket_plan.gpu_buckets),
                )
                .expect("upload cull buckets");
        }

        let zero_counts = [0_u32; 16];
        harness
            .pool
            .update_storage_buffer(
                self.buffers.draw_counts_pass1_buf,
                bytemuck::cast_slice(&zero_counts),
            )
            .expect("zero draw_counts_pass1");
        harness
            .pool
            .update_storage_buffer(
                self.buffers.draw_counts_pass2_buf,
                bytemuck::cast_slice(&zero_counts),
            )
            .expect("zero draw_counts_pass2");

        let bitset_words = hiz_cull_bitset_u32_words(self.max_instances) as usize;
        let zero_bits = vec![0_u32; bitset_words];
        harness
            .pool
            .update_storage_buffer(
                self.buffers.visibility_bitset_buf,
                bytemuck::cast_slice(&zero_bits),
            )
            .expect("zero visibility_bitset");
        harness
            .pool
            .update_storage_buffer(
                self.buffers.frustum_bitset_buf,
                bytemuck::cast_slice(&zero_bits),
            )
            .expect("zero frustum_bitset");

        let prev_hist_idx = 1 - self.hist_write_idx;
        let curr_hist_idx = self.hist_write_idx;

        let prev_hiz_tex_handle = if history_valid {
            self.hiz_hist[prev_hist_idx].bindless_handle.raw()
        } else {
            INVALID_HIZ_CULL_HANDLE
        };

        let params_pass1 = HiZCullParamsGpu {
            hiz_view_proj: prev_vp,
            frustum_view_proj: curr_vp,
            viewport_width: self.width,
            viewport_height: self.height,
            hiz_mip_count: self.hiz_hist[prev_hist_idx].mip_levels,
            instance_count,
            instances_buf_handle: self.buffers.instances_buf.raw(),
            templates_buf_handle: self.buffers.templates_buf.raw(),
            buckets_buf_handle: self.buffers.buckets_buf.raw(),
            indirect_cmds_buf_handle: self.buffers.indirect_cmds_pass1_buf.raw(),
            draw_counts_buf_handle: self.buffers.draw_counts_pass1_buf.raw(),
            visibility_bitset_buf_handle: self.buffers.visibility_bitset_buf.raw(),
            frustum_bitset_buf_handle: self.buffers.frustum_bitset_buf.raw(),
            hiz_tex_handle: prev_hiz_tex_handle,
            hiz_sampler_handle: harness.hiz_sampler.raw(),
            history_valid: u32::from(history_valid),
            pass_index: 0,
            layer_mask_filter: u32::MAX,
        };
        harness
            .pool
            .update_storage_buffer(
                self.buffers.params_pass1_buf,
                bytemuck::bytes_of(&params_pass1),
            )
            .expect("upload params_pass1");

        let params_pass2 = HiZCullParamsGpu {
            hiz_view_proj: curr_vp,
            frustum_view_proj: curr_vp,
            viewport_width: self.width,
            viewport_height: self.height,
            hiz_mip_count: self.hiz_mid.mip_levels,
            instance_count,
            instances_buf_handle: self.buffers.instances_buf.raw(),
            templates_buf_handle: self.buffers.templates_buf.raw(),
            buckets_buf_handle: self.buffers.buckets_buf.raw(),
            indirect_cmds_buf_handle: self.buffers.indirect_cmds_pass2_buf.raw(),
            draw_counts_buf_handle: self.buffers.draw_counts_pass2_buf.raw(),
            visibility_bitset_buf_handle: self.buffers.visibility_bitset_buf.raw(),
            frustum_bitset_buf_handle: self.buffers.frustum_bitset_buf.raw(),
            hiz_tex_handle: self.hiz_mid.bindless_handle.raw(),
            hiz_sampler_handle: harness.hiz_sampler.raw(),
            history_valid: 1,
            pass_index: 1,
            layer_mask_filter: u32::MAX,
        };
        harness
            .pool
            .update_storage_buffer(
                self.buffers.params_pass2_buf,
                bytemuck::bytes_of(&params_pass2),
            )
            .expect("upload params_pass2");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });

        let prev_hiz_canvas = if history_valid {
            Some(plan.add_canvas(CanvasDesc {
                name: "prev_hiz_external".to_owned(),
                format: CanvasFormat::R32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: self.hiz_hist[prev_hist_idx].mip_levels,
                lifetime: CanvasLifetime::History,
                usage: CanvasUsage::SAMPLED | CanvasUsage::STORAGE | CanvasUsage::TRANSFER_SRC,
            }))
        } else {
            None
        };

        let prepass_part = DepthNormalPrepassPart::new(DepthNormalPrepassConfig::octahedral(
            RenderLayerMask::DEFAULT,
            0.5,
            SurfaceShadingFlags::DEFAULT_PBR,
        ))
        .expect("prepass part");
        let cull_part =
            HiZOcclusionCullPart::new(HiZOcclusionCullConfig::standard()).expect("cull part");

        let loop_out = cull_part
            .attach_two_pass_prepass_loop(
                &mut plan,
                &prepass_part,
                &self.buffers,
                self.instance_data_handle,
                &bucket_plan.buckets,
                instance_count,
                curr_vp,
                self.width,
                self.height,
                prev_hiz_canvas,
                0.5,
                SurfaceShadingFlags::DEFAULT_PBR,
            )
            .expect("attach two-pass loop")
            .expect("enabled loop");

        let bindless_set_layout = harness.pool.descriptor_set_layout();
        let bindless_set = harness.pool.descriptor_set();

        let mut pipeline_cache =
            ShaderPipelineCache::new(&harness.ctx.device).expect("create ShaderPipelineCache");
        let mut compiled_pipes = Vec::with_capacity(plan.pipelines.len());
        let mut temp_layouts: Vec<vk::PipelineLayout> = Vec::with_capacity(plan.pipelines.len());
        for pdesc in &plan.pipelines {
            match pdesc {
                ShaderPipelineDesc::Compute(c) => {
                    let set_layouts: &[vk::DescriptorSetLayout] =
                        if c.compute_shader.source_label.contains("hiz_occlusion_cull") {
                            &[bindless_set_layout]
                        } else if c.compute_shader.source_label.contains("copy_mip0") {
                            &[harness.hiz_copy_set_layout]
                        } else {
                            &[harness.hiz_ds_set_layout]
                        };
                    let pc_range = vk::PushConstantRange {
                        stage_flags: vk::ShaderStageFlags::COMPUTE,
                        offset: 0,
                        size: c.push_constant_size,
                    };
                    let layout_info = vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(set_layouts)
                        .push_constant_ranges(std::slice::from_ref(&pc_range));
                    // SAFETY: creating pipeline layout on valid device.
                    let layout = unsafe {
                        harness
                            .ctx
                            .device
                            .create_pipeline_layout(&layout_info, None)
                    }
                    .expect("compute pipeline layout");
                    temp_layouts.push(layout);
                    let info = pipeline_cache
                        .get_or_create(&harness.ctx, pdesc, layout)
                        .expect("build compute pipeline");
                    compiled_pipes.push(info);
                }
                ShaderPipelineDesc::Graphics(g) => {
                    let pc_range = vk::PushConstantRange {
                        stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                        offset: 0,
                        size: g.push_constant_size,
                    };
                    let layout_info = vk::PipelineLayoutCreateInfo::default()
                        .push_constant_ranges(std::slice::from_ref(&pc_range));
                    // SAFETY: creating graphics pipeline layout.
                    let layout = unsafe {
                        harness
                            .ctx
                            .device
                            .create_pipeline_layout(&layout_info, None)
                    }
                    .expect("graphics pipeline layout");
                    temp_layouts.push(layout);
                    let info = pipeline_cache
                        .get_or_create(&harness.ctx, pdesc, layout)
                        .expect("build graphics pipeline");
                    compiled_pipes.push(info);
                }
            }
        }

        let mut external_bindings: Vec<(CanvasId, ResolvedCanvas)> = vec![
            (
                loop_out.hiz_mid.hiz_canvas,
                self.hiz_mid.as_resolved_canvas(),
            ),
            (
                loop_out.hiz_final.hiz_canvas,
                self.hiz_hist[curr_hist_idx].as_resolved_canvas(),
            ),
        ];
        if let Some(prev_cid) = prev_hiz_canvas {
            external_bindings.push((prev_cid, self.hiz_hist[prev_hist_idx].as_resolved_canvas()));
        }

        let all_buf_handles = [
            self.buffers.params_pass1_buf,
            self.buffers.params_pass2_buf,
            self.buffers.instances_buf,
            self.buffers.templates_buf,
            self.buffers.buckets_buf,
            self.buffers.indirect_cmds_pass1_buf,
            self.buffers.draw_counts_pass1_buf,
            self.buffers.indirect_cmds_pass2_buf,
            self.buffers.draw_counts_pass2_buf,
            self.buffers.visibility_bitset_buf,
            self.buffers.frustum_bitset_buf,
            self.instance_data_handle,
        ];
        let mut buffer_bindings: Vec<(BindlessBufferHandle, vk::Buffer)> =
            Vec::with_capacity(all_buf_handles.len());
        let mut resolver = SimpleDrawResourceTable::new();
        for h in all_buf_handles {
            let vk_buf = harness.pool.storage_buffer_vk(h).expect("vk buffer");
            buffer_bindings.push((h, vk_buf));
            resolver.insert_buffer(h, vk_buf);
        }
        let inst_vk_buf = harness
            .pool
            .storage_buffer_vk(self.instance_data_handle)
            .expect("inst vk buffer");

        let vbo = self.gpu_mesh.active_vbo();
        resolver.insert_mesh(
            self.mesh_id,
            MeshDrawBinding {
                vertex_buffer: Some(vbo),
                vertex_buffer_offset: 0,
                index_buffer: Some(self.gpu_mesh.ibo()),
                index_buffer_offset: 0,
                index_type: vk::IndexType::UINT32,
                index_count: 36,
                first_index: 0,
                vertex_offset: 0,
                vertex_count: 24,
            },
        );

        let mut allocated_sets: Vec<vk::DescriptorSet> = Vec::new();
        let mut final_depth_image = vk::Image::null();
        let depth_canvas_id = loop_out.prepass_pass1.depth_canvas;
        let hiz_mid_canvas_id = loop_out.hiz_mid.hiz_canvas;
        let hiz_final_canvas_id = loop_out.hiz_final.hiz_canvas;
        let hiz_mid_mip_views = self.hiz_mid.mip_views.clone();
        let hiz_final_mip_views = self.hiz_hist[curr_hist_idx].mip_views.clone();
        let hiz_copy_layout = harness.hiz_copy_set_layout;
        let hiz_ds_layout = harness.hiz_ds_set_layout;
        let hiz_desc_pool = harness.hiz_desc_pool;
        let readback_buf = self.depth_readback.buffer;
        let width = self.width;
        let height = self.height;

        submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
            self.executor.execute_plan_with_buffers(
                cmd,
                &plan,
                width,
                height,
                &external_bindings,
                &buffer_bindings,
                |pass_ctx| {
                    let pass_desc = plan
                        .passes
                        .iter()
                        .find(|p| p.name == pass_ctx.pass_name)
                        .expect("pass desc");

                    if pass_ctx.pass_name == "prepass_pass1"
                        || pass_ctx.pass_name == "prepass_pass2"
                    {
                        if let Some(dc) = pass_ctx.canvas(depth_canvas_id) {
                            final_depth_image = dc.image;
                        }
                        for pcmd in &pass_desc.commands {
                            if let PassCommand::Draw(dc) = pcmd {
                                let info = compiled_pipes[dc.pipeline.raw() as usize];
                                // SAFETY: binding Binding 1 GpuInstanceData buffer before IndirectCount draw.
                                unsafe {
                                    pass_ctx.device.cmd_bind_vertex_buffers(
                                        pass_ctx.cmd,
                                        1,
                                        &[inst_vk_buf],
                                        &[0],
                                    );
                                }
                                record_draw_primitive(
                                    pass_ctx.device,
                                    pass_ctx.cmd,
                                    &info,
                                    &dc.primitive,
                                    &dc.push_constants,
                                    &resolver,
                                )?;
                            }
                        }
                        return Ok(PassExecutionStats::default());
                    }

                    if pass_ctx.pass_name == "hiz_cull_pass1"
                        || pass_ctx.pass_name == "hiz_cull_pass2"
                    {
                        for pcmd in &pass_desc.commands {
                            if let PassCommand::DispatchCompute(disp) = pcmd {
                                let info = compiled_pipes[disp.pipeline.raw() as usize];
                                let (pipe, layout, stages) =
                                    (info.pipeline, info.layout, info.push_constant_stages);
                                // SAFETY: dispatching bindless Hi-Z cull compute pass.
                                unsafe {
                                    pass_ctx.device.cmd_bind_pipeline(
                                        pass_ctx.cmd,
                                        vk::PipelineBindPoint::COMPUTE,
                                        pipe,
                                    );
                                    pass_ctx.device.cmd_bind_descriptor_sets(
                                        pass_ctx.cmd,
                                        vk::PipelineBindPoint::COMPUTE,
                                        layout,
                                        0,
                                        &[bindless_set],
                                        &[],
                                    );
                                    pass_ctx.device.cmd_push_constants(
                                        pass_ctx.cmd,
                                        layout,
                                        stages,
                                        0,
                                        &disp.push_constants,
                                    );
                                    pass_ctx.device.cmd_dispatch(
                                        pass_ctx.cmd,
                                        disp.group_count[0],
                                        disp.group_count[1],
                                        disp.group_count[2],
                                    );
                                }
                            }
                        }
                        return Ok(PassExecutionStats::default());
                    }

                    let is_mid = pass_ctx.pass_name.starts_with("hiz_build_mid");
                    let target_canvas_id = if is_mid {
                        hiz_mid_canvas_id
                    } else {
                        hiz_final_canvas_id
                    };
                    let target_mip_views = if is_mid {
                        &hiz_mid_mip_views
                    } else {
                        &hiz_final_mip_views
                    };

                    if pass_ctx.pass_name.ends_with("_mip0") {
                        let depth_res = pass_ctx.canvas(depth_canvas_id).expect("depth canvas");
                        let alloc_info = vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(hiz_desc_pool)
                            .set_layouts(std::slice::from_ref(&hiz_copy_layout));
                        // SAFETY: allocating transient descriptor set for Hi-Z mip0 copy.
                        let set =
                            unsafe { pass_ctx.device.allocate_descriptor_sets(&alloc_info)? }[0];
                        allocated_sets.push(set);
                        let src_info = vk::DescriptorImageInfo::default()
                            .image_view(depth_res.sampled_view)
                            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                        let dst_info = vk::DescriptorImageInfo::default()
                            .image_view(target_mip_views[0])
                            .image_layout(vk::ImageLayout::GENERAL);
                        let writes = [
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(0)
                                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                                .image_info(std::slice::from_ref(&src_info)),
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding(1)
                                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                                .image_info(std::slice::from_ref(&dst_info)),
                        ];
                        // SAFETY: updating valid descriptor set.
                        unsafe { pass_ctx.device.update_descriptor_sets(&writes, &[]) };

                        for pcmd in &pass_desc.commands {
                            if let PassCommand::DispatchCompute(disp) = pcmd {
                                let info = compiled_pipes[disp.pipeline.raw() as usize];
                                let (pipe, layout, stages) =
                                    (info.pipeline, info.layout, info.push_constant_stages);
                                // SAFETY: dispatching Hi-Z mip0 copy.
                                unsafe {
                                    pass_ctx.device.cmd_bind_pipeline(
                                        pass_ctx.cmd,
                                        vk::PipelineBindPoint::COMPUTE,
                                        pipe,
                                    );
                                    pass_ctx.device.cmd_bind_descriptor_sets(
                                        pass_ctx.cmd,
                                        vk::PipelineBindPoint::COMPUTE,
                                        layout,
                                        0,
                                        &[set],
                                        &[],
                                    );
                                    pass_ctx.device.cmd_push_constants(
                                        pass_ctx.cmd,
                                        layout,
                                        stages,
                                        0,
                                        &disp.push_constants,
                                    );
                                    pass_ctx.device.cmd_dispatch(
                                        pass_ctx.cmd,
                                        disp.group_count[0],
                                        disp.group_count[1],
                                        disp.group_count[2],
                                    );
                                }
                            }
                        }
                        return Ok(PassExecutionStats::default());
                    }

                    let hiz_res = pass_ctx.canvas(target_canvas_id).expect("hiz canvas");
                    for (cmd_idx, pcmd) in pass_desc.commands.iter().enumerate() {
                        if let PassCommand::DispatchCompute(disp) = pcmd {
                            let src_mip = cmd_idx;
                            let dst_mip = cmd_idx + 1;
                            if cmd_idx >= 1 {
                                let barrier = ImageSubresourceBarrierDesc::single_mip(
                                    hiz_res.image,
                                    hiz_res.aspect,
                                    src_mip as u32,
                                    1,
                                    vk::ImageLayout::GENERAL,
                                    vk::ImageLayout::GENERAL,
                                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                                    vk::AccessFlags2::SHADER_STORAGE_READ,
                                );
                                cmd_transition_image_subresource(
                                    pass_ctx.device,
                                    pass_ctx.cmd,
                                    barrier,
                                );
                            }
                            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                                .descriptor_pool(hiz_desc_pool)
                                .set_layouts(std::slice::from_ref(&hiz_ds_layout));
                            // SAFETY: allocating descriptor set for Hi-Z mip downsample step.
                            let set =
                                unsafe { pass_ctx.device.allocate_descriptor_sets(&alloc_info)? }
                                    [0];
                            allocated_sets.push(set);
                            let src_info = vk::DescriptorImageInfo::default()
                                .image_view(target_mip_views[src_mip])
                                .image_layout(vk::ImageLayout::GENERAL);
                            let dst_info = vk::DescriptorImageInfo::default()
                                .image_view(target_mip_views[dst_mip])
                                .image_layout(vk::ImageLayout::GENERAL);
                            let writes = [
                                vk::WriteDescriptorSet::default()
                                    .dst_set(set)
                                    .dst_binding(0)
                                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                                    .image_info(std::slice::from_ref(&src_info)),
                                vk::WriteDescriptorSet::default()
                                    .dst_set(set)
                                    .dst_binding(1)
                                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                                    .image_info(std::slice::from_ref(&dst_info)),
                            ];
                            // SAFETY: updating valid descriptor set.
                            unsafe { pass_ctx.device.update_descriptor_sets(&writes, &[]) };

                            let info = compiled_pipes[disp.pipeline.raw() as usize];
                            let (pipe, layout, stages) =
                                (info.pipeline, info.layout, info.push_constant_stages);
                            // SAFETY: dispatching Hi-Z downsample mip step.
                            unsafe {
                                pass_ctx.device.cmd_bind_pipeline(
                                    pass_ctx.cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    pipe,
                                );
                                pass_ctx.device.cmd_bind_descriptor_sets(
                                    pass_ctx.cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    layout,
                                    0,
                                    &[set],
                                    &[],
                                );
                                pass_ctx.device.cmd_push_constants(
                                    pass_ctx.cmd,
                                    layout,
                                    stages,
                                    0,
                                    &disp.push_constants,
                                );
                                pass_ctx.device.cmd_dispatch(
                                    pass_ctx.cmd,
                                    disp.group_count[0],
                                    disp.group_count[1],
                                    disp.group_count[2],
                                );
                            }
                        }
                    }
                    Ok(PassExecutionStats::default())
                },
            )?;

            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: final_depth_image,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                });
            // SAFETY: copying D32Float depth image into host-visible readback buffer.
            unsafe {
                harness.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    final_depth_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf,
                    &[region],
                );
            }
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: final_depth_image,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    src_stage: vk::PipelineStageFlags2::COPY,
                    src_access: vk::AccessFlags2::TRANSFER_READ,
                    dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS,
                    dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                    old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );

            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: self.hiz_hist[curr_hist_idx].gpu_image.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::ALL_TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    mip_levels: self.hiz_hist[curr_hist_idx].mip_levels,
                    array_layers: 1,
                },
            );
            Ok(())
        })
        .expect("execute two-pass Hi-Z occlusion cull graph");

        pipeline_cache.destroy(&harness.ctx.device);
        // SAFETY: freeing temporary pipeline layouts and descriptor sets after queue idle.
        unsafe {
            if !allocated_sets.is_empty() {
                let _ = harness
                    .ctx
                    .device
                    .free_descriptor_sets(hiz_desc_pool, &allocated_sets);
            }
            for layout in temp_layouts {
                harness.ctx.device.destroy_pipeline_layout(layout, None);
            }
        }

        let c1_bytes = harness
            .pool
            .read_storage_buffer(self.buffers.draw_counts_pass1_buf, 4)
            .expect("read draw_counts_pass1");
        let c2_bytes = harness
            .pool
            .read_storage_buffer(self.buffers.draw_counts_pass2_buf, 4)
            .expect("read draw_counts_pass2");
        let vis_bytes = harness
            .pool
            .read_storage_buffer(self.buffers.visibility_bitset_buf, bitset_words * 4)
            .expect("read visibility_bitset");
        let frus_bytes = harness
            .pool
            .read_storage_buffer(self.buffers.frustum_bitset_buf, bitset_words * 4)
            .expect("read frustum_bitset");
        let depth_bytes = self
            .depth_readback
            .read_bytes(&harness.ctx.device, (width * height * 4) as usize)
            .expect("read depth buffer");

        self.hist_write_idx = 1 - self.hist_write_idx;

        FrameRunResult {
            pass1_count: u32::from_le_bytes(c1_bytes[..4].try_into().unwrap()),
            pass2_count: u32::from_le_bytes(c2_bytes[..4].try_into().unwrap()),
            visibility_bits: bytemuck::cast_slice(&vis_bytes).to_vec(),
            frustum_bits: bytemuck::cast_slice(&frus_bytes).to_vec(),
            depth_pixels: bytemuck::cast_slice(&depth_bytes).to_vec(),
        }
    }

    fn destroy(mut self, harness: &mut ValidatedHarness) {
        self.executor.destroy();
        self.gpu_mesh.destroy(&harness.ctx.device);
        self.depth_readback.destroy(&harness.ctx.device);
        self.hiz_mid.destroy(&harness.ctx.device, &mut harness.pool);
        for img in self.hiz_hist {
            img.destroy(&harness.ctx.device, &mut harness.pool);
        }
        let handles = [
            self.buffers.params_pass1_buf,
            self.buffers.params_pass2_buf,
            self.buffers.instances_buf,
            self.buffers.templates_buf,
            self.buffers.buckets_buf,
            self.buffers.indirect_cmds_pass1_buf,
            self.buffers.draw_counts_pass1_buf,
            self.buffers.indirect_cmds_pass2_buf,
            self.buffers.draw_counts_pass2_buf,
            self.buffers.visibility_bitset_buf,
            self.buffers.frustum_bitset_buf,
        ];
        for h in handles {
            let _ = harness.pool.destroy_storage_buffer(h);
        }
        let _ = harness
            .pool
            .unregister_storage_buffer(self.instance_data_handle);
        self.instance_data_buf.destroy(&harness.ctx.device);
    }
}

fn test_camera_vp(width: u32, height: u32) -> [[f32; 4]; 4] {
    let cam = CameraState {
        position: [0.0, 0.0, 6.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };
    camera_view_proj(&cam, viewport_aspect(width as f32, height as f32))
}

fn max_abs_depth_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn hiz_cull_first_frame_history_invalid_fallback() {
    let Some(mut harness) = ValidatedHarness::try_new() else {
        return;
    };
    let (w, h) = (128, 128);
    let vp = test_camera_vp(w, h);
    let mut runner = TwoPassSceneRunner::new(&mut harness, w, h, 64);

    let mut gpu_insts = Vec::new();
    let mut cull_insts = Vec::new();
    for i in 0..8_u32 {
        let x = -2.0 + (i as f32) * 0.55;
        let (gi, ci) = instance_from_box(Vec3::new(x, 0.0, 0.0), Vec3::splat(0.2), 0, i);
        gpu_insts.push(gi);
        cull_insts.push(ci);
    }
    let (gi_off, ci_off) = instance_from_box(Vec3::new(100.0, 0.0, 0.0), Vec3::splat(0.5), 0, 8);
    gpu_insts.push(gi_off);
    cull_insts.push(ci_off);

    let res = runner.run_frame(&mut harness, &gpu_insts, &cull_insts, vp, vp, false);
    assert_eq!(res.pass1_count, 8);
    assert_eq!(res.pass2_count, 0);
    assert_eq!(res.frustum_bits[0] & 0x1FF, 0xFF);
    assert_eq!(res.visibility_bits[0] & 0x1FF, 0xFF);
    let max_depth = res.depth_pixels.iter().copied().fold(0.0_f32, f32::max);
    assert!(
        max_depth > 0.01,
        "expected non-zero reverse-Z depth, got max_depth={max_depth}"
    );

    let mut ref_cull = cull_insts.clone();
    for ci in &mut ref_cull {
        ci.cull_flags = CULL_FLAG_DISABLE_OCCLUSION;
    }
    let ref_res = runner.run_frame(&mut harness, &gpu_insts, &ref_cull, vp, vp, false);
    assert!(max_abs_depth_diff(&res.depth_pixels, &ref_res.depth_pixels) < 1e-6);

    harness.assert_zero_vvl_errors("hiz_cull_first_frame_history_invalid_fallback");
    runner.destroy(&mut harness);
    harness.destroy();
}

#[test]
fn hiz_cull_occluded_cluster_rejected() {
    let Some(mut harness) = ValidatedHarness::try_new() else {
        return;
    };
    let (w, h) = (128, 128);
    let vp = test_camera_vp(w, h);
    let mut runner = TwoPassSceneRunner::new(&mut harness, w, h, 128);

    let mut gpu_insts = Vec::new();
    let mut cull_insts = Vec::new();

    let (wall_gi, wall_ci) =
        instance_from_box(Vec3::new(0.0, 0.0, 2.0), Vec3::new(2.2, 2.2, 0.2), 0, 0);
    gpu_insts.push(wall_gi);
    cull_insts.push(wall_ci);

    let hidden_count = 32_u32;
    for i in 0..hidden_count {
        let gx = ((i % 8) as f32 - 3.5) * 0.35;
        let gy = ((i / 8) as f32 - 1.5) * 0.35;
        let (gi, ci) = instance_from_box(Vec3::new(gx, gy, -4.0), Vec3::splat(0.12), 0, i + 1);
        gpu_insts.push(gi);
        cull_insts.push(ci);
    }

    let frame1 = runner.run_frame(&mut harness, &gpu_insts, &cull_insts, vp, vp, false);
    assert_eq!(frame1.pass1_count, 1 + hidden_count);
    assert_eq!(frame1.pass2_count, 0);

    let frame2 = runner.run_frame(&mut harness, &gpu_insts, &cull_insts, vp, vp, true);
    assert_eq!(
        frame2.pass1_count, 1,
        "all 32 hidden instances behind giant wall must be culled in pass 1"
    );
    assert_eq!(
        frame2.pass2_count, 0,
        "all 32 hidden instances must remain culled in pass 2"
    );
    assert!(
        max_abs_depth_diff(&frame1.depth_pixels, &frame2.depth_pixels) < 1e-5,
        "occluded cluster culling must match reference depth buffer"
    );

    harness.assert_zero_vvl_errors("hiz_cull_occluded_cluster_rejected");
    runner.destroy(&mut harness);
    harness.destroy();
}

#[test]
fn hiz_cull_sudden_disocclusion_zero_popping() {
    let Some(mut harness) = ValidatedHarness::try_new() else {
        return;
    };
    let (w, h) = (128, 128);
    let vp = test_camera_vp(w, h);
    let mut runner = TwoPassSceneRunner::new(&mut harness, w, h, 64);

    let mut gpu_f1 = Vec::new();
    let mut cull_f1 = Vec::new();
    let (wall_gi, wall_ci) =
        instance_from_box(Vec3::new(0.0, 0.0, 2.0), Vec3::new(2.2, 2.2, 0.2), 0, 0);
    gpu_f1.push(wall_gi);
    cull_f1.push(wall_ci);

    let hidden_count = 12_u32;
    for i in 0..hidden_count {
        let gx = ((i % 4) as f32 - 1.5) * 0.55;
        let gy = ((i / 4) as f32 - 1.0) * 0.55;
        let (gi, ci) = instance_from_box(Vec3::new(gx, gy, -3.0), Vec3::splat(0.18), 0, i + 1);
        gpu_f1.push(gi);
        cull_f1.push(ci);
    }

    let _frame1 = runner.run_frame(&mut harness, &gpu_f1, &cull_f1, vp, vp, false);

    let mut gpu_f2 = gpu_f1.clone();
    let mut cull_f2 = cull_f1.clone();
    let (moved_wall_gi, moved_wall_ci) =
        instance_from_box(Vec3::new(50.0, 0.0, 2.0), Vec3::new(2.2, 2.2, 0.2), 0, 0);
    gpu_f2[0] = moved_wall_gi;
    cull_f2[0] = moved_wall_ci;

    let frame2 = runner.run_frame(&mut harness, &gpu_f2, &cull_f2, vp, vp, true);
    assert_eq!(
        frame2.pass1_count, 0,
        "pass 1 still sees stale wall in prev_hiz and culls newly exposed cluster"
    );
    assert_eq!(
        frame2.pass2_count, hidden_count,
        "pass 2 must immediately recover and draw all newly exposed instances in the same frame"
    );

    let mut ref_runner = TwoPassSceneRunner::new(&mut harness, w, h, 64);
    let ref_frame = ref_runner.run_frame(&mut harness, &gpu_f2, &cull_f2, vp, vp, false);
    assert!(
        max_abs_depth_diff(&frame2.depth_pixels, &ref_frame.depth_pixels) < 1e-5,
        "same-frame pass 2 recovery must match unculled reference frame (zero 1-frame popping)"
    );

    harness.assert_zero_vvl_errors("hiz_cull_sudden_disocclusion_zero_popping");
    ref_runner.destroy(&mut harness);
    runner.destroy(&mut harness);
    harness.destroy();
}

#[test]
fn hiz_cull_edge_guards() {
    let Some(mut harness) = ValidatedHarness::try_new() else {
        return;
    };
    let (w, h) = (128, 128);
    let vp = test_camera_vp(w, h);
    let mut runner = TwoPassSceneRunner::new(&mut harness, w, h, 64);

    let mut gpu_insts = Vec::new();
    let mut cull_insts = Vec::new();

    let (wall_gi, wall_ci) =
        instance_from_box(Vec3::new(0.0, 0.0, 2.0), Vec3::new(2.5, 2.5, 0.2), 0, 0);
    gpu_insts.push(wall_gi);
    cull_insts.push(wall_ci);

    let (near_gi, near_ci) =
        instance_from_box(Vec3::new(0.0, 0.0, 5.95), Vec3::new(0.05, 0.05, 0.2), 0, 1);
    gpu_insts.push(near_gi);
    cull_insts.push(near_ci);

    let (no_occ_gi, no_occ_ci) = instance_from_box(
        Vec3::new(0.0, 0.0, -4.0),
        Vec3::splat(0.2),
        CULL_FLAG_DISABLE_OCCLUSION,
        2,
    );
    gpu_insts.push(no_occ_gi);
    cull_insts.push(no_occ_ci);

    let (nan_gi, mut nan_ci) = instance_from_box(Vec3::new(0.0, 0.0, -4.0), Vec3::splat(0.2), 0, 3);
    nan_ci.aabb_min = [f32::NAN, 0.0, 0.0];
    gpu_insts.push(nan_gi);
    cull_insts.push(nan_ci);

    let (hidden_gi, hidden_ci) =
        instance_from_box(Vec3::new(0.0, 0.0, -4.0), Vec3::splat(0.15), 0, 4);
    gpu_insts.push(hidden_gi);
    cull_insts.push(hidden_ci);

    let _frame1 = runner.run_frame(&mut harness, &gpu_insts, &cull_insts, vp, vp, false);
    let frame2 = runner.run_frame(&mut harness, &gpu_insts, &cull_insts, vp, vp, true);

    let vis = frame2.visibility_bits[0];
    assert_eq!(
        frame2.pass1_count, 4,
        "wall + near-plane + DISABLE_OCCLUSION + NaN AABB must all survive pass 1 while hidden box is culled (vis={vis:#b}, frus={:#b})",
        frame2.frustum_bits[0]
    );
    assert_eq!(frame2.pass2_count, 0);
    assert_ne!(vis & (1 << 0), 0, "wall must be visible");
    assert_ne!(
        vis & (1 << 1),
        0,
        "near-plane straddling instance must never be culled"
    );
    assert_ne!(
        vis & (1 << 2),
        0,
        "CULL_FLAG_DISABLE_OCCLUSION must never be culled"
    );
    assert_ne!(vis & (1 << 3), 0, "NaN AABB must conservatively survive");
    assert_eq!(
        vis & (1 << 4),
        0,
        "normal hidden instance behind wall must be culled"
    );

    let empty = runner.run_frame(&mut harness, &[], &[], vp, vp, true);
    assert_eq!(empty.pass1_count, 0);
    assert_eq!(empty.pass2_count, 0);

    harness.assert_zero_vvl_errors("hiz_cull_edge_guards");
    runner.destroy(&mut harness);
    harness.destroy();
}
