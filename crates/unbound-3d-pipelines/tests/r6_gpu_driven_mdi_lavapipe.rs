use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::{
    CameraProjection, CameraState, MeshData, PbrMaterial, PbrVertex, RenderLayerMask, Submesh,
    SurfaceShadingFlags,
};
use unbound_3d_pipelines::passes::hiz_occlusion_cull::{
    CULL_FLAG_DISABLE_OCCLUSION, DrawIndexedIndirectCommand, GpuCullInstance, GpuHiZCullBucket,
    GpuMdiBatchCounters, GpuMdiVisibleInstanceMeta, GpuMeshDrawTemplate, HiZCullInstanceInput,
    HiZOcclusionCullConfig, HiZOcclusionCullPart, INVALID_HIZ_CULL_HANDLE, MdiCompactionBufferSet,
    MdiCompactionParamsGpu, build_mdi_compaction_plan, evaluate_mdi_compaction_cpu,
    hiz_cull_bitset_u32_words,
};
use unbound_3d_pipelines::passes::{
    DepthNormalPrepassConfig, DepthNormalPrepassPart, DepthNormalPrepassTarget,
    compute_hiz_mip_extents,
};
use unbound_3d_render::math::camera_view_proj;
use unbound_3d_render::vk_helpers::{GpuBuffer, GpuImage, ImageDesc, submit_one_time};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessSamplerDesc, BindlessSamplerHandle,
    BindlessTextureHandle, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId,
    CanvasLifetime, CanvasUsage, DeviceContext, GpuInstanceData, GpuMesh, MeshDrawBinding, MeshId,
    PassCommand, PassExecutionStats, RenderGraphExecutor, ResolvedCanvas, ResourceState,
    ShaderPipelineCache, ShaderPipelineDesc, ShaderPipelineHandle, SimpleDrawResourceTable,
    StrategyFramePlan, VulkanBindlessPool, record_draw_primitive,
    required_bindless_vulkan12_features, validate_bindless_vulkan12_features,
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
    // SAFETY: user_data points to the pinned Arc<Mutex<VvlLog>> owned by MdiValidatedHarness.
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

fn vvl_is_strictly_required() -> bool {
    let env_req = std::env::var("UNBOUND_REQUIRE_VVL")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false);
    let layer_env = std::env::var("VK_INSTANCE_LAYERS")
        .map(|v| v.contains("VK_LAYER_KHRONOS_validation"))
        .unwrap_or(false);
    env_req || layer_env
}

struct MdiValidatedHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    pool: VulkanBindlessPool,
    hiz_sampler: BindlessSamplerHandle,
}

impl MdiValidatedHarness {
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

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        // SAFETY: querying instance layer properties on a valid Entry.
        let avail_layers =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = avail_layers.iter().any(|l| {
            // SAFETY: Vulkan guarantees layer_name is NUL-terminated ASCII.
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation_layer
        });

        // SAFETY: querying global instance extensions.
        let avail_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let vvl_exts = if has_vvl {
            // SAFETY: querying layer-level instance extensions for VK_LAYER_KHRONOS_validation.
            unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                .expect("enumerate validation layer extensions")
        } else {
            Vec::new()
        };

        let has_debug_utils = avail_exts.iter().chain(vvl_exts.iter()).any(|p| {
            // SAFETY: extension_name is NUL-terminated ASCII from Vulkan.
            let name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = avail_exts.iter().chain(vvl_exts.iter()).any(|p| {
            // SAFETY: extension_name is NUL-terminated ASCII from Vulkan.
            let name = unsafe { CStr::from_ptr(p.extension_name.as_ptr()) };
            name == ash::ext::validation_features::NAME
        });
        let require_vvl = vvl_is_strictly_required();
        if require_vvl {
            assert!(
                has_vvl,
                "UNBOUND_REQUIRE_VVL is set but VK_LAYER_KHRONOS_validation is not installed"
            );
            assert!(
                has_debug_utils,
                "UNBOUND_REQUIRE_VVL is set but VK_EXT_debug_utils is not available"
            );
        }
        if has_vvl {
            assert!(
                has_val_features,
                "VK_EXT_validation_features must be available when VK_LAYER_KHRONOS_validation is present"
            );
        }

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-r6-mdi-lavapipe")
            .api_version(vk::API_VERSION_1_3);

        let mut ext_ptrs: Vec<*const i8> = Vec::new();
        if has_debug_utils {
            ext_ptrs.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        if has_vvl && has_val_features {
            ext_ptrs.push(ash::ext::validation_features::NAME.as_ptr());
        }
        let mut layer_ptrs: Vec<*const i8> = Vec::new();
        if has_vvl {
            layer_ptrs.push(validation_layer.as_ptr());
        }

        let enabled_validation_features =
            [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut validation_features = vk::ValidationFeaturesEXT::default()
            .enabled_validation_features(&enabled_validation_features);

        let mut inst_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&ext_ptrs)
            .enabled_layer_names(&layer_ptrs);
        if has_vvl && has_val_features {
            inst_info = inst_info.push_next(&mut validation_features);
        }

        // SAFETY: creating Vulkan instance with verified extensions, layers, and sync validation.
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
            // SAFETY: vvl_log Arc lives inside MdiValidatedHarness longer than debug messenger.
            unsafe { loader.create_debug_utils_messenger(&msg_info, None) }
                .ok()
                .map(|m| (loader, m))
        } else {
            None
        };
        if require_vvl {
            assert!(
                debug_utils.is_some(),
                "UNBOUND_REQUIRE_VVL is set but VkDebugUtilsMessengerEXT creation failed"
            );
        }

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

        Some(Self {
            _entry: entry,
            instance,
            debug_utils,
            vvl_log,
            ctx,
            command_pool,
            pool,
            hiz_sampler,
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
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some((loader, m)) = self.debug_utils {
                loader.destroy_debug_utils_messenger(m, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

struct ConstantHiZTexture {
    gpu_image: GpuImage,
    mip_levels: u32,
    width: u32,
    height: u32,
    bindless_handle: BindlessTextureHandle,
}

impl ConstantHiZTexture {
    fn new_filled(
        ctx: &DeviceContext,
        command_pool: vk::CommandPool,
        pool: &mut VulkanBindlessPool,
        width: u32,
        height: u32,
        fill_depth: f32,
    ) -> Self {
        let mip_extents = compute_hiz_mip_extents(width, height, 0);
        let mip_levels = mip_extents.len() as u32;
        let gpu_image = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                flags: vk::ImageCreateFlags::empty(),
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R32_SFLOAT,
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
            },
        )
        .expect("create constant Hi-Z R32Float image");

        let mut total_texels = 0_usize;
        let mut mip_offsets = Vec::with_capacity(mip_extents.len());
        for &(mw, mh) in &mip_extents {
            mip_offsets.push((total_texels * 4) as u64);
            total_texels += (mw as usize) * (mh as usize);
        }
        let texel_data = vec![fill_depth; total_texels];
        let mut staging = GpuBuffer::new(
            ctx,
            (total_texels * 4) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .expect("create Hi-Z staging buffer");
        staging
            .write_bytes(&ctx.device, bytemuck::cast_slice(&texel_data))
            .expect("upload Hi-Z staging texels");

        let subresource_all = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: mip_levels,
            base_array_layer: 0,
            layer_count: 1,
        };

        submit_one_time(ctx, command_pool, |cmd| {
            let to_dst = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(gpu_image.image)
                .subresource_range(subresource_all);
            let dep_to_dst =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_dst));
            // SAFETY: recording synchronization2 layout transition on valid command buffer.
            unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep_to_dst) };

            let mut regions = Vec::with_capacity(mip_extents.len());
            for (mip_idx, &(mw, mh)) in mip_extents.iter().enumerate() {
                regions.push(vk::BufferImageCopy {
                    buffer_offset: mip_offsets[mip_idx],
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip_idx as u32,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    image_extent: vk::Extent3D {
                        width: mw,
                        height: mh,
                        depth: 1,
                    },
                });
            }
            // SAFETY: copying validated staging buffer regions into each Hi-Z mip level.
            unsafe {
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    staging.buffer,
                    gpu_image.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
            }

            let to_read = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(gpu_image.image)
                .subresource_range(subresource_all);
            let dep_to_read =
                vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_read));
            // SAFETY: transitioning Hi-Z pyramid into SHADER_READ_ONLY_OPTIMAL.
            unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &dep_to_read) };
            Ok(())
        })
        .expect("upload constant Hi-Z mip pyramid");

        staging.destroy(&ctx.device);

        let bindless_handle = pool
            .register_external_texture_2d(gpu_image.view)
            .expect("register constant Hi-Z texture in bindless pool");

        Self {
            gpu_image,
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
        self.gpu_image.destroy(device);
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

fn make_cull_instance(
    center: Vec3,
    half_extents: Vec3,
    mesh_template_id: u32,
    instance_data_idx: u32,
    cull_flags: u32,
    layer_mask_low32: u32,
    material_slot: u32,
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
        mesh_template_id,
        aabb_max: (center + half_extents).to_array(),
        instance_data_idx,
        lod_distances: [0.0; 4],
        cull_flags,
        layer_mask_low32,
        material_slot,
        bucket_idx: 0,
    };
    (gpu_inst, cull_inst)
}

fn readback_storage_buffer(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    src_buf: vk::Buffer,
    size_bytes: u64,
) -> Vec<u8> {
    let mut staging = GpuBuffer::new(
        ctx,
        size_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback staging buffer");

    submit_one_time(ctx, command_pool, |cmd| {
        let region = vk::BufferCopy {
            src_offset: 0,
            dst_offset: 0,
            size: size_bytes,
        };
        // SAFETY: copying validated device storage buffer to host-visible staging buffer.
        unsafe {
            ctx.device
                .cmd_copy_buffer(cmd, src_buf, staging.buffer, std::slice::from_ref(&region));
        }
        Ok(())
    })
    .expect("copy storage buffer to readback staging");

    let out = staging
        .read_bytes(&ctx.device, size_bytes as usize)
        .expect("read back staging bytes");
    staging.destroy(&ctx.device);
    out
}

#[test]
fn r6_mdi_compaction_frustum_hiz_and_multi_batch_lavapipe() {
    let Some(mut harness) = MdiValidatedHarness::try_new() else {
        return;
    };

    let width = 64_u32;
    let height = 64_u32;
    let fill_depth = 0.5_f32;
    let hiz_tex = ConstantHiZTexture::new_filled(
        &harness.ctx,
        harness.command_pool,
        &mut harness.pool,
        width,
        height,
        fill_depth,
    );

    let cam = CameraState {
        position: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };
    let vp = camera_view_proj(&cam, 1.0);

    let templates = [
        GpuMeshDrawTemplate {
            index_count: 36,
            instance_count: 1,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        },
        GpuMeshDrawTemplate {
            index_count: 72,
            instance_count: 2,
            first_index: 36,
            vertex_offset: 24,
            first_instance: 0,
        },
    ];

    let mut inputs = Vec::new();
    type MdiInstanceSpec = (MeshId, u32, Vec3, Vec3, u32, u32, u32, u32);
    let specs: [MdiInstanceSpec; 8] = [
        (
            MeshId::new(1),
            0,
            Vec3::new(0.0, 0.0, 4.82),
            Vec3::splat(0.04),
            10,
            0,
            1,
            100,
        ),
        (
            MeshId::new(1),
            0,
            Vec3::new(0.0, 0.0, -4.0),
            Vec3::splat(0.4),
            11,
            0,
            1,
            101,
        ),
        (
            MeshId::new(1),
            0,
            Vec3::new(0.0, 0.0, -4.5),
            Vec3::splat(0.4),
            12,
            CULL_FLAG_DISABLE_OCCLUSION,
            1,
            102,
        ),
        (
            MeshId::new(1),
            0,
            Vec3::new(60.0, 60.0, -2.0),
            Vec3::splat(0.5),
            13,
            0,
            1,
            103,
        ),
        (
            MeshId::new(2),
            1,
            Vec3::new(0.05, 0.0, 4.82),
            Vec3::splat(0.03),
            20,
            0,
            1,
            200,
        ),
        (
            MeshId::new(2),
            1,
            Vec3::new(-0.05, 0.0, 4.82),
            Vec3::splat(0.03),
            21,
            0,
            1,
            201,
        ),
        (
            MeshId::new(2),
            1,
            Vec3::new(0.0, 0.0, -6.0),
            Vec3::splat(0.4),
            22,
            0,
            1,
            202,
        ),
        (
            MeshId::new(2),
            1,
            Vec3::new(0.0, 0.0, 4.82),
            Vec3::splat(0.03),
            23,
            0,
            2,
            203,
        ),
    ];

    for (mesh_id, tmpl_id, center, half, inst_idx, flags, layer, mat_slot) in specs {
        let (_, cull_inst) =
            make_cull_instance(center, half, tmpl_id, inst_idx, flags, layer, mat_slot);
        inputs.push(HiZCullInstanceInput {
            mesh_id,
            pipeline: ShaderPipelineHandle::new(0),
            instance: cull_inst,
        });
    }

    let mdi_plan = build_mdi_compaction_plan(&inputs);
    assert_eq!(mdi_plan.batches.len(), 2);
    let instance_count = mdi_plan.instances.len() as u32;
    let batch_count = mdi_plan.batches.len() as u32;
    let cmd_capacity = mdi_plan.total_cmd_capacity;

    let mip_extents = compute_hiz_mip_extents(width, height, 0);
    let cpu_mip_storage: Vec<Vec<f32>> = mip_extents
        .iter()
        .map(|&(mw, mh)| vec![fill_depth; (mw as usize) * (mh as usize)])
        .collect();
    let cpu_mips: Vec<(&[f32], u32, u32)> = cpu_mip_storage
        .iter()
        .zip(mip_extents.iter())
        .map(|(buf, &(mw, mh))| (buf.as_slice(), mw, mh))
        .collect();
    let cpu_expected = evaluate_mdi_compaction_cpu(
        &mdi_plan.instances,
        &templates,
        &mdi_plan.gpu_buckets,
        vp,
        vp,
        &cpu_mips,
        width,
        height,
        true,
        1,
    );
    assert_eq!(cpu_expected.batches[0].counters.draw_count, 2);
    assert_eq!(cpu_expected.batches[0].counters.occluded_count, 1);
    assert_eq!(cpu_expected.batches[1].counters.draw_count, 2);
    assert_eq!(cpu_expected.batches[1].counters.occluded_count, 1);

    let params_buf = harness
        .pool
        .create_storage_buffer(core::mem::size_of::<MdiCompactionParamsGpu>() as u64, None)
        .expect("params_buf");
    let instances_buf = harness
        .pool
        .create_storage_buffer(
            (instance_count as u64) * (core::mem::size_of::<GpuCullInstance>() as u64),
            None,
        )
        .expect("instances_buf");
    let templates_buf = harness
        .pool
        .create_storage_buffer(
            (templates.len() as u64) * (core::mem::size_of::<GpuMeshDrawTemplate>() as u64),
            None,
        )
        .expect("templates_buf");
    let buckets_buf = harness
        .pool
        .create_storage_buffer(
            (batch_count as u64) * (core::mem::size_of::<GpuHiZCullBucket>() as u64),
            None,
        )
        .expect("buckets_buf");
    let indirect_cmds_size =
        (cmd_capacity as u64) * (core::mem::size_of::<DrawIndexedIndirectCommand>() as u64);
    let indirect_cmds_buf = harness
        .pool
        .create_storage_buffer(indirect_cmds_size, None)
        .expect("indirect_cmds_buf");
    let batch_counters_size =
        (batch_count as u64) * (core::mem::size_of::<GpuMdiBatchCounters>() as u64);
    let batch_counters_buf = harness
        .pool
        .create_storage_buffer(batch_counters_size, None)
        .expect("batch_counters_buf");
    let visible_meta_size =
        (cmd_capacity as u64) * (core::mem::size_of::<GpuMdiVisibleInstanceMeta>() as u64);
    let visible_meta_buf = harness
        .pool
        .create_storage_buffer(visible_meta_size, None)
        .expect("visible_meta_buf");
    let bitset_bytes = (hiz_cull_bitset_u32_words(instance_count) as u64) * 4;
    let visibility_bitset_buf = harness
        .pool
        .create_storage_buffer(bitset_bytes, None)
        .expect("visibility_bitset_buf");
    let frustum_bitset_buf = harness
        .pool
        .create_storage_buffer(bitset_bytes, None)
        .expect("frustum_bitset_buf");

    harness
        .pool
        .update_storage_buffer(instances_buf, bytemuck::cast_slice(&mdi_plan.instances))
        .expect("upload instances");
    harness
        .pool
        .update_storage_buffer(templates_buf, bytemuck::cast_slice(&templates))
        .expect("upload templates");
    harness
        .pool
        .update_storage_buffer(buckets_buf, bytemuck::cast_slice(&mdi_plan.gpu_buckets))
        .expect("upload buckets");
    harness
        .pool
        .update_storage_buffer(indirect_cmds_buf, &vec![0_u8; indirect_cmds_size as usize])
        .expect("zero indirect_cmds_buf");
    harness
        .pool
        .update_storage_buffer(
            batch_counters_buf,
            &vec![0_u8; batch_counters_size as usize],
        )
        .expect("zero batch_counters_buf");
    harness
        .pool
        .update_storage_buffer(visible_meta_buf, &vec![0_u8; visible_meta_size as usize])
        .expect("zero visible_meta_buf");
    harness
        .pool
        .update_storage_buffer(visibility_bitset_buf, &vec![0_u8; bitset_bytes as usize])
        .expect("zero visibility_bitset_buf");
    harness
        .pool
        .update_storage_buffer(frustum_bitset_buf, &vec![0_u8; bitset_bytes as usize])
        .expect("zero frustum_bitset_buf");

    let params = MdiCompactionParamsGpu {
        hiz_view_proj: vp,
        frustum_view_proj: vp,
        viewport_width: width,
        viewport_height: height,
        hiz_mip_count: hiz_tex.mip_levels,
        instance_count,
        instances_buf_handle: instances_buf.raw(),
        templates_buf_handle: templates_buf.raw(),
        buckets_buf_handle: buckets_buf.raw(),
        indirect_cmds_buf_handle: indirect_cmds_buf.raw(),
        batch_counters_buf_handle: batch_counters_buf.raw(),
        visible_meta_buf_handle: visible_meta_buf.raw(),
        visibility_bitset_buf_handle: visibility_bitset_buf.raw(),
        frustum_bitset_buf_handle: frustum_bitset_buf.raw(),
        hiz_tex_handle: hiz_tex.bindless_handle.raw(),
        hiz_sampler_handle: harness.hiz_sampler.raw(),
        history_valid: 1,
        layer_mask_filter: 1,
        batch_count,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    harness
        .pool
        .update_storage_buffer(params_buf, bytemuck::bytes_of(&params))
        .expect("upload MdiCompactionParamsGpu");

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
    let hiz_canvas = plan.add_canvas(CanvasDesc {
        name: "external_hiz_pyramid".to_owned(),
        format: CanvasFormat::R32Float,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::FULL_VIEWPORT,
        msaa_samples: 1,
        mip_levels: hiz_tex.mip_levels,
        lifetime: CanvasLifetime::History,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
    });

    let cull_part =
        HiZOcclusionCullPart::new(HiZOcclusionCullConfig::standard()).expect("cull part");
    let buffer_set = MdiCompactionBufferSet {
        params_buf,
        instances_buf,
        templates_buf,
        buckets_buf,
        indirect_cmds_buf,
        batch_counters_buf,
        visible_meta_buf: Some(visible_meta_buf),
        visibility_bitset_buf: Some(visibility_bitset_buf),
        frustum_bitset_buf: Some(frustum_bitset_buf),
    };
    let mdi_out = cull_part
        .attach_mdi_compaction_pass(
            &mut plan,
            "r6_mdi_compact",
            &buffer_set,
            Some(hiz_canvas),
            instance_count,
        )
        .expect("attach mdi compaction pass")
        .expect("enabled mdi pass");
    assert_eq!(mdi_out.pass_name, "r6_mdi_compact");
    plan.validate().expect("plan validate");

    let bindless_set_layout = harness.pool.descriptor_set_layout();
    let bindless_set = harness.pool.descriptor_set();
    let mut pipeline_cache =
        ShaderPipelineCache::new(&harness.ctx.device).expect("ShaderPipelineCache");
    let mut compiled_pipes = Vec::with_capacity(plan.pipelines.len());
    let mut temp_layouts = Vec::with_capacity(plan.pipelines.len());
    for pdesc in &plan.pipelines {
        let ShaderPipelineDesc::Compute(c) = pdesc else {
            panic!("expected compute pipeline");
        };
        let pc_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: c.push_constant_size,
        };
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&bindless_set_layout))
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        // SAFETY: creating compute pipeline layout on valid device.
        let layout = unsafe {
            harness
                .ctx
                .device
                .create_pipeline_layout(&layout_info, None)
        }
        .expect("pipeline layout");
        temp_layouts.push(layout);
        compiled_pipes.push(
            pipeline_cache
                .get_or_create(&harness.ctx, pdesc, layout)
                .expect("create compute pipeline"),
        );
    }

    let all_handles = [
        params_buf,
        instances_buf,
        templates_buf,
        buckets_buf,
        indirect_cmds_buf,
        batch_counters_buf,
        visible_meta_buf,
        visibility_bitset_buf,
        frustum_bitset_buf,
    ];
    let buffer_bindings: Vec<(BindlessBufferHandle, vk::Buffer)> = all_handles
        .iter()
        .map(|&h| (h, harness.pool.storage_buffer_vk(h).expect("vk buf")))
        .collect();
    let external_bindings = vec![(hiz_canvas, hiz_tex.as_resolved_canvas())];
    let external_initial_states = BTreeMap::from([(hiz_canvas, ResourceState::ComputeShaderRead)]);

    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());
    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        executor.execute_plan_with_external_states(
            cmd,
            &plan,
            width,
            height,
            &external_bindings,
            &external_initial_states,
            &buffer_bindings,
            &[],
            |pass_ctx| {
                let pass_desc = plan
                    .passes
                    .iter()
                    .find(|p| p.name == pass_ctx.pass_name)
                    .expect("pass desc");
                for pcmd in &pass_desc.commands {
                    if let PassCommand::DispatchCompute(disp) = pcmd {
                        let info = compiled_pipes[disp.pipeline.raw() as usize];
                        // SAFETY: recording bindless compute dispatch for MDI compaction pass.
                        unsafe {
                            pass_ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                info.pipeline,
                            );
                            pass_ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                info.layout,
                                0,
                                &[bindless_set],
                                &[],
                            );
                            pass_ctx.device.cmd_push_constants(
                                pass_ctx.cmd,
                                info.layout,
                                info.push_constant_stages,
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
        Ok(())
    })
    .expect("execute MDI compaction pass on Lavapipe");

    let counters_bytes = readback_storage_buffer(
        &harness.ctx,
        harness.command_pool,
        harness
            .pool
            .storage_buffer_vk(batch_counters_buf)
            .expect("counters vk"),
        batch_counters_size,
    );
    let gpu_counters: &[GpuMdiBatchCounters] = bytemuck::cast_slice(&counters_bytes);
    assert_eq!(gpu_counters.len(), mdi_plan.batches.len());

    let cmds_bytes = readback_storage_buffer(
        &harness.ctx,
        harness.command_pool,
        harness
            .pool
            .storage_buffer_vk(indirect_cmds_buf)
            .expect("indirect cmds vk"),
        indirect_cmds_size,
    );
    let gpu_cmds: &[DrawIndexedIndirectCommand] = bytemuck::cast_slice(&cmds_bytes);

    let meta_bytes = readback_storage_buffer(
        &harness.ctx,
        harness.command_pool,
        harness
            .pool
            .storage_buffer_vk(visible_meta_buf)
            .expect("visible meta vk"),
        visible_meta_size,
    );
    let gpu_meta: &[GpuMdiVisibleInstanceMeta] = bytemuck::cast_slice(&meta_bytes);

    for (batch_idx, batch) in mdi_plan.batches.iter().enumerate() {
        let exp = &cpu_expected.batches[batch_idx];
        let got_counters = gpu_counters[batch_idx];
        assert_eq!(
            got_counters, exp.counters,
            "batch {batch_idx} counters mismatch: gpu={got_counters:?} cpu={:?}",
            exp.counters
        );

        let start = batch.cmd_offset as usize;
        let count = got_counters.effective_draw_count(batch.max_draws) as usize;
        let end = start + count;
        let cap_end = start + (batch.max_draws as usize);

        let mut got_map: BTreeMap<u32, (DrawIndexedIndirectCommand, GpuMdiVisibleInstanceMeta)> =
            BTreeMap::new();
        for slot in start..end {
            let cmd = gpu_cmds[slot];
            let meta = gpu_meta[slot];
            assert_eq!(cmd.first_instance, meta.instance_data_idx);
            assert_eq!(meta.bucket_idx, batch_idx as u32);
            assert!(
                got_map.insert(cmd.first_instance, (cmd, meta)).is_none(),
                "duplicate compacted instance_data_idx {}",
                cmd.first_instance
            );
        }

        let mut exp_map: BTreeMap<u32, (DrawIndexedIndirectCommand, GpuMdiVisibleInstanceMeta)> =
            BTreeMap::new();
        for (&cmd, &meta) in exp.commands.iter().zip(exp.visible_meta.iter()) {
            exp_map.insert(cmd.first_instance, (cmd, meta));
        }
        assert_eq!(
            got_map, exp_map,
            "batch {batch_idx} compacted indirect commands/metadata mismatch"
        );

        for (slot, &cmd) in gpu_cmds.iter().enumerate().take(cap_end).skip(end) {
            assert_eq!(
                cmd,
                DrawIndexedIndirectCommand {
                    index_count: 0,
                    instance_count: 0,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance: 0,
                },
                "unused tail slot {slot} in batch {batch_idx} should remain zero"
            );
        }
    }

    // SAFETY: waiting for device idle before cleanup.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
    }
    pipeline_cache.destroy(&harness.ctx.device);
    for layout in temp_layouts {
        // SAFETY: pipelines using layout have been destroyed.
        unsafe { harness.ctx.device.destroy_pipeline_layout(layout, None) };
    }
    executor.destroy();
    for h in all_handles {
        let _ = harness.pool.destroy_storage_buffer(h);
    }
    hiz_tex.destroy(&harness.ctx.device, &mut harness.pool);

    harness.assert_zero_vvl_errors("r6_mdi_compaction_frustum_hiz_and_multi_batch_lavapipe");
    harness.destroy();
}

#[test]
fn r6_mdi_compaction_feeds_indirect_count_draw_zero_vvl_lavapipe() {
    let Some(mut harness) = MdiValidatedHarness::try_new() else {
        return;
    };

    let width = 64_u32;
    let height = 64_u32;
    let mesh_data = make_unit_cube_mesh();
    let mut gpu_mesh = GpuMesh::upload(&harness.ctx, mesh_data).expect("upload unit cube mesh");
    let mesh_id = MeshId::new(1);

    let cam = CameraState {
        position: [0.0, 0.0, 5.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };
    let vp = camera_view_proj(&cam, 1.0);

    let (vis_inst, vis_cull) =
        make_cull_instance(Vec3::new(0.0, 0.0, 0.0), Vec3::splat(0.75), 0, 0, 0, 1, 0);
    let (culled_inst, culled_cull) = make_cull_instance(
        Vec3::new(100.0, 100.0, 0.0),
        Vec3::splat(0.5),
        0,
        1,
        0,
        1,
        0,
    );
    let gpu_instances = [vis_inst, culled_inst];
    let inputs = [
        HiZCullInstanceInput {
            mesh_id,
            pipeline: ShaderPipelineHandle::new(0),
            instance: vis_cull,
        },
        HiZCullInstanceInput {
            mesh_id,
            pipeline: ShaderPipelineHandle::new(0),
            instance: culled_cull,
        },
    ];
    let mdi_plan = build_mdi_compaction_plan(&inputs);
    let instance_count = mdi_plan.instances.len() as u32;
    let batch_count = mdi_plan.batches.len() as u32;
    let templates = [GpuMeshDrawTemplate {
        index_count: 36,
        instance_count: 1,
        first_index: 0,
        vertex_offset: 0,
        first_instance: 0,
    }];

    let params_buf = harness
        .pool
        .create_storage_buffer(core::mem::size_of::<MdiCompactionParamsGpu>() as u64, None)
        .expect("params_buf");
    let instances_buf = harness
        .pool
        .create_storage_buffer(
            (instance_count as u64) * (core::mem::size_of::<GpuCullInstance>() as u64),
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
            (batch_count as u64) * (core::mem::size_of::<GpuHiZCullBucket>() as u64),
            None,
        )
        .expect("buckets_buf");
    let indirect_cmds_size = (mdi_plan.total_cmd_capacity as u64)
        * (core::mem::size_of::<DrawIndexedIndirectCommand>() as u64);
    let indirect_cmds_buf = harness
        .pool
        .create_storage_buffer(indirect_cmds_size, None)
        .expect("indirect_cmds_buf");
    let batch_counters_size =
        (batch_count as u64) * (core::mem::size_of::<GpuMdiBatchCounters>() as u64);
    let batch_counters_buf = harness
        .pool
        .create_storage_buffer(batch_counters_size, None)
        .expect("batch_counters_buf");

    let instance_data_size =
        (gpu_instances.len() as u64) * (core::mem::size_of::<GpuInstanceData>() as u64);
    let mut instance_data_buf = GpuBuffer::new(
        &harness.ctx,
        instance_data_size,
        vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("instance_data_buf");
    instance_data_buf
        .write_bytes(&harness.ctx.device, bytemuck::cast_slice(&gpu_instances))
        .expect("upload instance_data_buf");
    let instance_data_handle = harness
        .pool
        .register_external_storage_buffer(instance_data_buf.buffer, instance_data_size)
        .expect("register instance_data_buf");

    harness
        .pool
        .update_storage_buffer(instances_buf, bytemuck::cast_slice(&mdi_plan.instances))
        .expect("upload instances");
    harness
        .pool
        .update_storage_buffer(templates_buf, bytemuck::cast_slice(&templates))
        .expect("upload templates");
    harness
        .pool
        .update_storage_buffer(buckets_buf, bytemuck::cast_slice(&mdi_plan.gpu_buckets))
        .expect("upload buckets");
    harness
        .pool
        .update_storage_buffer(indirect_cmds_buf, &vec![0_u8; indirect_cmds_size as usize])
        .expect("zero indirect_cmds_buf");
    harness
        .pool
        .update_storage_buffer(
            batch_counters_buf,
            &vec![0_u8; batch_counters_size as usize],
        )
        .expect("zero batch_counters_buf");

    let params = MdiCompactionParamsGpu {
        hiz_view_proj: vp,
        frustum_view_proj: vp,
        viewport_width: width,
        viewport_height: height,
        hiz_mip_count: 1,
        instance_count,
        instances_buf_handle: instances_buf.raw(),
        templates_buf_handle: templates_buf.raw(),
        buckets_buf_handle: buckets_buf.raw(),
        indirect_cmds_buf_handle: indirect_cmds_buf.raw(),
        batch_counters_buf_handle: batch_counters_buf.raw(),
        visible_meta_buf_handle: INVALID_HIZ_CULL_HANDLE,
        visibility_bitset_buf_handle: INVALID_HIZ_CULL_HANDLE,
        frustum_bitset_buf_handle: INVALID_HIZ_CULL_HANDLE,
        hiz_tex_handle: INVALID_HIZ_CULL_HANDLE,
        hiz_sampler_handle: harness.hiz_sampler.raw(),
        history_valid: 0,
        layer_mask_filter: u32::MAX,
        batch_count,
        _pad0: 0,
        _pad1: 0,
        _pad2: 0,
    };
    harness
        .pool
        .update_storage_buffer(params_buf, bytemuck::bytes_of(&params))
        .expect("upload params");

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
    let cull_part =
        HiZOcclusionCullPart::new(HiZOcclusionCullConfig::standard()).expect("cull part");
    let mut prepass_cfg = DepthNormalPrepassConfig::octahedral(
        RenderLayerMask::DEFAULT,
        0.5,
        SurfaceShadingFlags::DEFAULT_PBR,
    );
    prepass_cfg.side_effect = true;
    let prepass_part = DepthNormalPrepassPart::new(prepass_cfg).expect("prepass part");

    let buffer_set = MdiCompactionBufferSet {
        params_buf,
        instances_buf,
        templates_buf,
        buckets_buf,
        indirect_cmds_buf,
        batch_counters_buf,
        visible_meta_buf: None,
        visibility_bitset_buf: None,
        frustum_bitset_buf: None,
    };
    cull_part
        .attach_mdi_compaction_pass(&mut plan, "r6_mdi_cull", &buffer_set, None, instance_count)
        .expect("attach mdi cull")
        .expect("enabled mdi cull");

    let indirect_buckets: Vec<_> = mdi_plan
        .batches
        .iter()
        .map(|b| b.to_indirect_bucket(indirect_cmds_buf, batch_counters_buf))
        .collect();
    let prepass_out = prepass_part
        .attach_instanced_indirect_count(
            &mut plan,
            "r6_mdi_prepass",
            DepthNormalPrepassTarget::ClearNewCanvases,
            vp,
            instance_data_handle,
            &indirect_buckets,
            0.5,
            SurfaceShadingFlags::DEFAULT_PBR,
        )
        .expect("attach indirect count prepass");
    plan.validate()
        .expect("validate combined MDI + prepass plan");

    let bindless_set_layout = harness.pool.descriptor_set_layout();
    let bindless_set = harness.pool.descriptor_set();
    let mut pipeline_cache =
        ShaderPipelineCache::new(&harness.ctx.device).expect("ShaderPipelineCache");
    let mut compiled_pipes = Vec::with_capacity(plan.pipelines.len());
    let mut temp_layouts = Vec::with_capacity(plan.pipelines.len());
    for pdesc in &plan.pipelines {
        match pdesc {
            ShaderPipelineDesc::Compute(c) => {
                let pc_range = vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    offset: 0,
                    size: c.push_constant_size,
                };
                let layout_info = vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(std::slice::from_ref(&bindless_set_layout))
                    .push_constant_ranges(std::slice::from_ref(&pc_range));
                // SAFETY: creating compute pipeline layout on valid device.
                let layout = unsafe {
                    harness
                        .ctx
                        .device
                        .create_pipeline_layout(&layout_info, None)
                }
                .expect("compute pipeline layout");
                temp_layouts.push(layout);
                compiled_pipes.push(
                    pipeline_cache
                        .get_or_create(&harness.ctx, pdesc, layout)
                        .expect("compute pipeline"),
                );
            }
            ShaderPipelineDesc::Graphics(g) => {
                let pc_range = vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    offset: 0,
                    size: g.push_constant_size,
                };
                let layout_info = vk::PipelineLayoutCreateInfo::default()
                    .push_constant_ranges(std::slice::from_ref(&pc_range));
                // SAFETY: creating graphics pipeline layout on valid device.
                let layout = unsafe {
                    harness
                        .ctx
                        .device
                        .create_pipeline_layout(&layout_info, None)
                }
                .expect("graphics pipeline layout");
                temp_layouts.push(layout);
                compiled_pipes.push(
                    pipeline_cache
                        .get_or_create(&harness.ctx, pdesc, layout)
                        .expect("graphics pipeline"),
                );
            }
        }
    }

    let all_handles = [
        params_buf,
        instances_buf,
        templates_buf,
        buckets_buf,
        indirect_cmds_buf,
        batch_counters_buf,
        instance_data_handle,
    ];
    let mut buffer_bindings = Vec::with_capacity(all_handles.len());
    let mut resolver = SimpleDrawResourceTable::new();
    for h in all_handles {
        let vk_buf = harness.pool.storage_buffer_vk(h).expect("vk buf");
        buffer_bindings.push((h, vk_buf));
        resolver.insert_buffer(h, vk_buf);
    }
    let inst_vk_buf = instance_data_buf.buffer;
    resolver.insert_mesh(
        mesh_id,
        MeshDrawBinding {
            vertex_buffer: Some(gpu_mesh.active_vbo()),
            vertex_buffer_offset: 0,
            index_buffer: Some(gpu_mesh.ibo()),
            index_buffer_offset: 0,
            index_type: vk::IndexType::UINT32,
            index_count: 36,
            first_index: 0,
            vertex_offset: 0,
            vertex_count: 24,
        },
    );

    let mut depth_readback = GpuBuffer::new(
        &harness.ctx,
        u64::from(width) * u64::from(height) * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("depth_readback");

    let mut depth_image = vk::Image::null();
    let depth_canvas_id: CanvasId = prepass_out.depth_canvas;
    let mut executor = RenderGraphExecutor::new(harness.ctx.clone());

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        executor.execute_plan_with_buffers(
            cmd,
            &plan,
            width,
            height,
            &[],
            &buffer_bindings,
            |pass_ctx| {
                let pass_desc = plan
                    .passes
                    .iter()
                    .find(|p| p.name == pass_ctx.pass_name)
                    .expect("pass desc");
                if pass_ctx.pass_name == "r6_mdi_cull" {
                    for pcmd in &pass_desc.commands {
                        if let PassCommand::DispatchCompute(disp) = pcmd {
                            let info = compiled_pipes[disp.pipeline.raw() as usize];
                            // SAFETY: dispatching MDI cull compute pass.
                            unsafe {
                                pass_ctx.device.cmd_bind_pipeline(
                                    pass_ctx.cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    info.pipeline,
                                );
                                pass_ctx.device.cmd_bind_descriptor_sets(
                                    pass_ctx.cmd,
                                    vk::PipelineBindPoint::COMPUTE,
                                    info.layout,
                                    0,
                                    &[bindless_set],
                                    &[],
                                );
                                pass_ctx.device.cmd_push_constants(
                                    pass_ctx.cmd,
                                    info.layout,
                                    info.push_constant_stages,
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
                } else if pass_ctx.pass_name == "r6_mdi_prepass" {
                    if let Some(dc) = pass_ctx.canvas(depth_canvas_id) {
                        depth_image = dc.image;
                    }
                    for pcmd in &pass_desc.commands {
                        if let PassCommand::Draw(dc) = pcmd {
                            let info = compiled_pipes[dc.pipeline.raw() as usize];
                            // SAFETY: binding instance vertex buffer before indirect-count draw.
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
                }
                Ok(PassExecutionStats::default())
            },
        )?;

        assert_ne!(depth_image, vk::Image::null());
        let to_src = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(depth_image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let dep =
            vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_src));
        // SAFETY: transitioning depth attachment to TRANSFER_SRC_OPTIMAL for readback.
        unsafe { harness.ctx.device.cmd_pipeline_barrier2(cmd, &dep) };

        let region = vk::BufferImageCopy {
            buffer_offset: 0,
            buffer_row_length: 0,
            buffer_image_height: 0,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            image_extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        };
        // SAFETY: copying depth image to host-visible readback buffer.
        unsafe {
            harness.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                depth_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_readback.buffer,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    })
    .expect("execute MDI cull + indirect-count prepass on Lavapipe");

    let depth_bytes = depth_readback
        .read_bytes(&harness.ctx.device, (width * height * 4) as usize)
        .expect("read depth bytes");
    let depth_pixels: &[f32] = bytemuck::cast_slice(&depth_bytes);
    let center_depth =
        depth_pixels[(height as usize / 2) * (width as usize) + (width as usize / 2)];
    assert!(
        center_depth > 0.0 && center_depth < 1.0,
        "expected visible cube rendered via MDI indirect-count draw to write valid reverse-Z depth at center, got {center_depth}"
    );

    let counters_bytes = readback_storage_buffer(
        &harness.ctx,
        harness.command_pool,
        harness
            .pool
            .storage_buffer_vk(batch_counters_buf)
            .expect("counters vk"),
        batch_counters_size,
    );
    let gpu_counters: &[GpuMdiBatchCounters] = bytemuck::cast_slice(&counters_bytes);
    assert_eq!(gpu_counters[0].draw_count, 1);
    assert_eq!(gpu_counters[0].frustum_passed_count, 1);
    assert_eq!(gpu_counters[0].occluded_count, 0);

    // SAFETY: waiting for device idle before cleanup.
    unsafe {
        let _ = harness.ctx.device.device_wait_idle();
    }
    depth_readback.destroy(&harness.ctx.device);
    pipeline_cache.destroy(&harness.ctx.device);
    for layout in temp_layouts {
        // SAFETY: pipelines using layout have been destroyed.
        unsafe { harness.ctx.device.destroy_pipeline_layout(layout, None) };
    }
    executor.destroy();
    let _ = harness.pool.unregister_storage_buffer(instance_data_handle);
    instance_data_buf.destroy(&harness.ctx.device);
    for h in [
        params_buf,
        instances_buf,
        templates_buf,
        buckets_buf,
        indirect_cmds_buf,
        batch_counters_buf,
    ] {
        let _ = harness.pool.destroy_storage_buffer(h);
    }
    gpu_mesh.destroy(&harness.ctx.device);

    harness.assert_zero_vvl_errors("r6_mdi_compaction_feeds_indirect_count_draw_zero_vvl_lavapipe");
    harness.destroy();
}
