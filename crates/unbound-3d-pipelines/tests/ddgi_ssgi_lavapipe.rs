use core::mem::size_of;
use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::SurfaceShadingFlags;
use unbound_3d_pipelines::passes::{
    DdgiRayQueryConfig, DdgiRayQueryPipeline, SSGI_WORKGROUP_SIZE, SsgiBilateralPushConstants,
    SsgiCompositePushConstants, SsgiConfig, SsgiFrameParams, SsgiPart, SsgiTraceMode,
    SsgiTracePushConstants, encode_octahedral_normal, pack_surface_shading_flags,
    ssgi_bilateral_blur_comp_spv, ssgi_composite_comp_spv, ssgi_trace_comp_spv,
};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::{
    CAMERA_HISTORY_VALID, DdgiFallbackReason, DdgiTraceBackend, DeviceContext, RenderError,
    RenderResult,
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
                eprintln!("[ddgi_ssgi_lavapipe] skipping GPU test (no Vulkan driver): {err}");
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
            .application_name(c"unbound-3d-ddgi-ssgi-lavapipe")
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
            if props.api_version < vk::API_VERSION_1_3 {
                continue;
            }
            let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
            // SAFETY: Querying queue family properties on a valid physical device is safe.
            let qfamilies = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let qidx = qfamilies.iter().position(|qf| {
                qf.queue_count > 0
                    && qf
                        .queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            });
            if let Some(qidx) = qidx {
                if prefer_cpu && is_cpu {
                    chosen = Some((pd, qidx as u32));
                    break;
                }
                if chosen.is_none() {
                    chosen = Some((pd, qidx as u32));
                }
            }
        }

        let (physical_device, queue_family_index) = chosen.ok_or_else(|| {
            RenderError::NoSuitableDevice("no Vulkan 1.3 compute+graphics device found".to_owned())
        })?;

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&priorities);
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
        let device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .push_next(&mut vk13);
        // SAFETY: device_info and vk13 remain valid for create_device.
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }?;
        // SAFETY: queue_family_index and queue index 0 are valid.
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };
        // SAFETY: instance, physical_device, device, and queue are valid Vulkan handles.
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
        let guard = self.vvl_capture.lock().expect("vvl_capture lock");
        assert!(
            guard.errors.is_empty(),
            "Expected 0 VVL errors, got {}:\n{}",
            guard.errors.len(),
            guard.errors.join("\n---\n")
        );
    }
}

impl Drop for LavapipeHarness {
    fn drop(&mut self) {
        // SAFETY: All GPU work has finished before tearing down Vulkan handles.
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

fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (14 - unbiased);
        return sign | (m as u16);
    }
    sign | ((unbiased as u16) << 10) | ((mant >> 13) as u16)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn reverse_z_from_linear(lin_z: f32, near: f32, far: f32) -> f32 {
    (((near * far) / lin_z) - near) / (far - near)
}

fn upload_2d_image(
    harness: &LavapipeHarness,
    img: &GpuImage,
    bytes: &[u8],
    final_layout: vk::ImageLayout,
) -> RenderResult<()> {
    let mut staging = GpuBuffer::new(
        &harness.ctx,
        bytes.len() as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    staging.write_bytes(&harness.ctx.device, bytes)?;

    let res = submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: img.width,
                height: img.height,
                depth: 1,
            });
        // SAFETY: staging buffer and target image are valid and transitioned to TRANSFER_DST.
        unsafe {
            harness.ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_READ,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: final_layout,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    });
    staging.destroy(&harness.ctx.device);
    res
}

fn readback_rgba16f(
    harness: &LavapipeHarness,
    img: &GpuImage,
    current_layout: vk::ImageLayout,
) -> RenderResult<Vec<[f32; 4]>> {
    let pixel_count = (img.width as usize) * (img.height as usize);
    let byte_len = pixel_count * 8;
    let mut staging = GpuBuffer::new(
        &harness.ctx,
        byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;

    let res = submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
                old_layout: current_layout,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: img.width,
                height: img.height,
                depth: 1,
            });
        // SAFETY: source image and staging buffer are valid and sized for full image readback.
        unsafe {
            harness.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging.buffer,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    });
    let raw = match res {
        Ok(()) => staging.read_bytes(&harness.ctx.device, byte_len)?,
        Err(err) => {
            staging.destroy(&harness.ctx.device);
            return Err(err);
        }
    };
    staging.destroy(&harness.ctx.device);

    let mut out = Vec::with_capacity(pixel_count);
    for chunk in raw.as_chunks::<8>().0 {
        let r = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let g = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
        let b = f16_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
        let a = f16_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
        out.push([r, g, b, a]);
    }
    Ok(out)
}

struct ComputeStage {
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl ComputeStage {
    fn new(
        device: &ash::Device,
        spv_words: &[u32],
        bindings: &[vk::DescriptorSetLayoutBinding<'_>],
        push_constant_size: u32,
    ) -> RenderResult<Self> {
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
        // SAFETY: device and bindings slice are valid.
        let set_layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }?;
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_size);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&set_layout))
            .push_constant_ranges(std::slice::from_ref(&push_range));
        // SAFETY: device and set_layout are valid.
        let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }?;

        let mod_info = vk::ShaderModuleCreateInfo::default().code(spv_words);
        // SAFETY: spv_words is a valid SPIR-V word stream.
        let module = unsafe { device.create_shader_module(&mod_info, None) }?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        // SAFETY: module and pipeline_layout remain valid during pipeline creation.
        let pipes = unsafe {
            device.create_compute_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&pipe_info),
                None,
            )
        }
        .map_err(|(_, e)| RenderError::from(e))?;
        // SAFETY: shader module is no longer needed after pipeline creation.
        unsafe { device.destroy_shader_module(module, None) };

        Ok(Self {
            set_layout,
            pipeline_layout,
            pipeline: pipes[0],
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: Caller guarantees GPU work has completed before destroying pipeline objects.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

struct SsgiGpuScene {
    width: u32,
    height: u32,
    depth_r32f: Vec<f32>,
    normal_rgba16f: Vec<[f32; 4]>,
    motion_rg16f: Vec<[f32; 2]>,
    prev_hdr_rgba16f: Vec<[f32; 4]>,
    base_gi_rgba16f: Vec<[f32; 4]>,
}

struct SsgiGpuResult {
    filtered: Vec<[f32; 4]>,
    fused: Vec<[f32; 4]>,
    half_width: u32,
    half_height: u32,
}

fn run_ssgi_pipeline_on_lavapipe(
    harness: &LavapipeHarness,
    scene: &SsgiGpuScene,
    part: &SsgiPart,
    params: &SsgiFrameParams,
) -> RenderResult<SsgiGpuResult> {
    let w = scene.width;
    let h = scene.height;
    let (hw, hh) = part.config().half_res_dimensions(w, h);

    let make_img = |width, height, format, usage| {
        GpuImage::new(
            &harness.ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format,
                usage,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )
    };

    let mut depth_img = make_img(
        w,
        h,
        vk::Format::R32_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let mut normal_img = make_img(
        w,
        h,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let mut mv_img = make_img(
        w,
        h,
        vk::Format::R16G16_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let mut prev_hdr_img = make_img(
        w,
        h,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let mut base_gi_img = make_img(
        w,
        h,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
    )?;
    let mut raw_img = make_img(
        hw,
        hh,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
    )?;
    let mut filtered_img = make_img(
        hw,
        hh,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;
    let mut fused_img = make_img(
        w,
        h,
        vk::Format::R16G16B16A16_SFLOAT,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
    )?;

    let depth_bytes: &[u8] = bytemuck::cast_slice(&scene.depth_r32f);
    let pack_rgba16f = |src: &[[f32; 4]]| -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() * 8);
        for px in src {
            for &c in px {
                out.extend_from_slice(&f32_to_f16(c).to_le_bytes());
            }
        }
        out
    };
    let pack_rg16f = |src: &[[f32; 2]]| -> Vec<u8> {
        let mut out = Vec::with_capacity(src.len() * 4);
        for px in src {
            out.extend_from_slice(&f32_to_f16(px[0]).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(px[1]).to_le_bytes());
        }
        out
    };

    upload_2d_image(
        harness,
        &depth_img,
        depth_bytes,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    upload_2d_image(
        harness,
        &normal_img,
        &pack_rgba16f(&scene.normal_rgba16f),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    upload_2d_image(
        harness,
        &mv_img,
        &pack_rg16f(&scene.motion_rg16f),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    upload_2d_image(
        harness,
        &prev_hdr_img,
        &pack_rgba16f(&scene.prev_hdr_rgba16f),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    upload_2d_image(
        harness,
        &base_gi_img,
        &pack_rgba16f(&scene.base_gi_rgba16f),
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;

    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    // SAFETY: device and sampler_info are valid.
    let linear_sampler = unsafe { harness.ctx.device.create_sampler(&sampler_info, None) }?;

    let b = |binding, ty| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(binding)
            .descriptor_type(ty)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    };
    let trace_bindings = [
        b(0, vk::DescriptorType::SAMPLED_IMAGE),
        b(1, vk::DescriptorType::SAMPLED_IMAGE),
        b(2, vk::DescriptorType::SAMPLED_IMAGE),
        b(3, vk::DescriptorType::SAMPLED_IMAGE),
        b(4, vk::DescriptorType::SAMPLER),
        b(5, vk::DescriptorType::STORAGE_IMAGE),
    ];
    let blur_bindings = [
        b(0, vk::DescriptorType::SAMPLED_IMAGE),
        b(1, vk::DescriptorType::SAMPLED_IMAGE),
        b(2, vk::DescriptorType::SAMPLED_IMAGE),
        b(3, vk::DescriptorType::STORAGE_IMAGE),
    ];
    let comp_bindings = [
        b(0, vk::DescriptorType::SAMPLED_IMAGE),
        b(1, vk::DescriptorType::SAMPLED_IMAGE),
        b(2, vk::DescriptorType::SAMPLED_IMAGE),
        b(3, vk::DescriptorType::SAMPLER),
        b(4, vk::DescriptorType::STORAGE_IMAGE),
    ];

    let mut trace_stage = ComputeStage::new(
        &harness.ctx.device,
        ssgi_trace_comp_spv(),
        &trace_bindings,
        size_of::<SsgiTracePushConstants>() as u32,
    )?;
    let mut blur_stage = ComputeStage::new(
        &harness.ctx.device,
        ssgi_bilateral_blur_comp_spv(),
        &blur_bindings,
        size_of::<SsgiBilateralPushConstants>() as u32,
    )?;
    let mut comp_stage = ComputeStage::new(
        &harness.ctx.device,
        ssgi_composite_comp_spv(),
        &comp_bindings,
        size_of::<SsgiCompositePushConstants>() as u32,
    )?;

    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLED_IMAGE)
            .descriptor_count(12),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::SAMPLER)
            .descriptor_count(4),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(4),
    ];
    let dpool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(3)
        .pool_sizes(&pool_sizes);
    // SAFETY: device and pool_sizes are valid.
    let dpool = unsafe { harness.ctx.device.create_descriptor_pool(&dpool_info, None) }?;
    let set_layouts = [
        trace_stage.set_layout,
        blur_stage.set_layout,
        comp_stage.set_layout,
    ];
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(dpool)
        .set_layouts(&set_layouts);
    // SAFETY: dpool has capacity for 3 sets matching set_layouts.
    let sets = unsafe { harness.ctx.device.allocate_descriptor_sets(&alloc_info) }?;
    let (trace_set, blur_set, comp_set) = (sets[0], sets[1], sets[2]);

    let sampled = |view| {
        vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
    };
    let storage = |view| {
        vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL)
    };
    let samp_info = vk::DescriptorImageInfo::default().sampler(linear_sampler);

    let depth_i = sampled(depth_img.view);
    let normal_i = sampled(normal_img.view);
    let mv_i = sampled(mv_img.view);
    let prev_i = sampled(prev_hdr_img.view);
    let base_i = sampled(base_gi_img.view);
    let raw_storage = storage(raw_img.view);
    let raw_sampled = sampled(raw_img.view);
    let filt_storage = storage(filtered_img.view);
    let filt_sampled = sampled(filtered_img.view);
    let fused_storage = storage(fused_img.view);

    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(trace_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&depth_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(trace_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&normal_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(trace_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&mv_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(trace_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&prev_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(trace_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&samp_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(trace_set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&raw_storage)),
        vk::WriteDescriptorSet::default()
            .dst_set(blur_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&raw_sampled)),
        vk::WriteDescriptorSet::default()
            .dst_set(blur_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&depth_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(blur_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&normal_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(blur_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&filt_storage)),
        vk::WriteDescriptorSet::default()
            .dst_set(comp_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&base_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(comp_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&filt_sampled)),
        vk::WriteDescriptorSet::default()
            .dst_set(comp_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&normal_i)),
        vk::WriteDescriptorSet::default()
            .dst_set(comp_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&samp_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(comp_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&fused_storage)),
    ];
    // SAFETY: All referenced descriptor sets, views, and samplers remain alive.
    unsafe { harness.ctx.device.update_descriptor_sets(&writes, &[]) };

    let trace_pc = part.build_trace_push_constants(params, w, h);
    let blur_pc = part.build_bilateral_push_constants(params, w, h);
    let comp_pc = part.build_composite_push_constants(w, h);

    let gx_half = hw.div_ceil(SSGI_WORKGROUP_SIZE[0]);
    let gy_half = hh.div_ceil(SSGI_WORKGROUP_SIZE[1]);
    let gx_full = w.div_ceil(SSGI_WORKGROUP_SIZE[0]);
    let gy_full = h.div_ceil(SSGI_WORKGROUP_SIZE[1]);

    submit_one_time(&harness.ctx, harness.command_pool, |cmd| {
        for img in [raw_img.image, filtered_img.image, fused_img.image] {
            cmd_transition_image(
                &harness.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
        }

        // SAFETY: Trace pipeline, descriptor set, and push constants are valid.
        unsafe {
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                trace_stage.pipeline,
            );
            harness.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                trace_stage.pipeline_layout,
                0,
                &[trace_set],
                &[],
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                trace_stage.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&trace_pc),
            );
            harness.ctx.device.cmd_dispatch(cmd, gx_half, gy_half, 1);
        }

        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: raw_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        // SAFETY: Blur pipeline, descriptor set, and push constants are valid.
        unsafe {
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                blur_stage.pipeline,
            );
            harness.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                blur_stage.pipeline_layout,
                0,
                &[blur_set],
                &[],
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                blur_stage.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&blur_pc),
            );
            harness.ctx.device.cmd_dispatch(cmd, gx_half, gy_half, 1);
        }

        cmd_transition_image(
            &harness.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: filtered_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        // SAFETY: Composite pipeline, descriptor set, and push constants are valid.
        unsafe {
            harness.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                comp_stage.pipeline,
            );
            harness.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                comp_stage.pipeline_layout,
                0,
                &[comp_set],
                &[],
            );
            harness.ctx.device.cmd_push_constants(
                cmd,
                comp_stage.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&comp_pc),
            );
            harness.ctx.device.cmd_dispatch(cmd, gx_full, gy_full, 1);
        }
        Ok(())
    })?;

    let filtered = readback_rgba16f(
        harness,
        &filtered_img,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )?;
    let fused = readback_rgba16f(harness, &fused_img, vk::ImageLayout::GENERAL)?;

    // SAFETY: All GPU work has finished via submit_one_time fence wait.
    unsafe {
        harness.ctx.device.destroy_descriptor_pool(dpool, None);
        harness.ctx.device.destroy_sampler(linear_sampler, None);
    }
    trace_stage.destroy(&harness.ctx.device);
    blur_stage.destroy(&harness.ctx.device);
    comp_stage.destroy(&harness.ctx.device);
    depth_img.destroy(&harness.ctx.device);
    normal_img.destroy(&harness.ctx.device);
    mv_img.destroy(&harness.ctx.device);
    prev_hdr_img.destroy(&harness.ctx.device);
    base_gi_img.destroy(&harness.ctx.device);
    raw_img.destroy(&harness.ctx.device);
    filtered_img.destroy(&harness.ctx.device);
    fused_img.destroy(&harness.ctx.device);

    Ok(SsgiGpuResult {
        filtered,
        fused,
        half_width: hw,
        half_height: hh,
    })
}

fn build_camera_params(history_valid: bool) -> SsgiFrameParams {
    let view = Mat4::IDENTITY.to_cols_array_2d();
    let near = 0.1_f32;
    let far = 50.0_f32;
    let fov_y = std::f32::consts::FRAC_PI_2;
    let f = 1.0 / (fov_y * 0.5).tan();
    let proj = [
        [f, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, near / (far - near), -1.0],
        [0.0, 0.0, (near * far) / (far - near), 0.0],
    ];
    SsgiFrameParams {
        view,
        proj,
        near,
        far,
        hiz_mip_levels: 1,
        history_flags: if history_valid {
            CAMERA_HISTORY_VALID
        } else {
            0
        },
        frame_index: 1,
    }
}

#[test]
fn lavapipe_ray_query_silent_fallback_and_zero_as_allocation() {
    let Some(harness) = LavapipeHarness::try_new() else {
        return;
    };

    if harness.ctx.ray_query_caps.is_cpu_device {
        assert!(!harness.ctx.ray_query_caps.is_usable());
        let ctx_attempt = harness.ctx.clone().with_ray_query_enabled(true);
        assert!(!ctx_attempt.ray_query_enabled);

        let dummy_layout_info = vk::DescriptorSetLayoutCreateInfo::default();
        // SAFETY: Valid empty descriptor set layout for fallback verification.
        let dummy_layout = unsafe {
            harness
                .ctx
                .device
                .create_descriptor_set_layout(&dummy_layout_info, None)
        }
        .expect("create dummy layout");

        for requested in [DdgiTraceBackend::Auto, DdgiTraceBackend::HardwareRayQuery] {
            let mut rq_pipe = DdgiRayQueryPipeline::create(
                &ctx_attempt,
                dummy_layout,
                &DdgiRayQueryConfig {
                    requested_backend: requested,
                    enable_as_build: true,
                    allow_tlas_update: true,
                },
            )
            .expect("silent fallback must succeed without error");
            let diag = rq_pipe.diagnostics();
            assert_eq!(diag.active, DdgiTraceBackend::ComputeBvh);
            assert_eq!(
                diag.fallback_reason,
                Some(DdgiFallbackReason::CpuDeviceForcedFallback)
            );
            assert!(!diag.as_allocated);
            assert!(!rq_pipe.is_hardware_active());
            assert!(rq_pipe.pipeline().is_none());
            assert!(!rq_pipe.resources.is_allocated());
            assert_eq!(rq_pipe.resources.allocated_bytes(), 0);
            rq_pipe.destroy(&harness.ctx.device);
        }

        // SAFETY: dummy_layout is no longer used.
        unsafe {
            harness
                .ctx
                .device
                .destroy_descriptor_set_layout(dummy_layout, None);
        }
    }

    harness.assert_zero_vvl_errors();
}

#[test]
fn ssgi_near_field_bounce_and_energy_conservation_on_lavapipe() {
    let Some(harness) = LavapipeHarness::try_new() else {
        return;
    };

    let w = 64_u32;
    let h = 64_u32;
    let near = 0.1_f32;
    let far = 50.0_f32;
    let count = (w * h) as usize;

    let mut depth_r32f = vec![0.0_f32; count];
    let mut normal_rgba16f = vec![[0.0_f32; 4]; count];
    let motion_rg16f = vec![[0.0_f32, 0.0_f32]; count];
    let mut prev_hdr_rgba16f = vec![[0.0_f32; 4]; count];
    let base_color = [0.25_f32, 0.30_f32, 0.35_f32, 1.0_f32];
    let base_gi_rgba16f = vec![base_color; count];

    let pbr_flags = pack_surface_shading_flags(SurfaceShadingFlags::DEFAULT_PBR);
    let wall_normal_oct = encode_octahedral_normal(Vec3::new(0.0, 0.0, 1.0).to_array());
    let receiver_normal_oct =
        encode_octahedral_normal(Vec3::new(-0.85, 0.0, 0.52678).normalize().to_array());
    let far_normal_oct = encode_octahedral_normal(Vec3::new(0.0, 0.0, 1.0).to_array());

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if x < 24 {
                depth_r32f[idx] = reverse_z_from_linear(1.85, near, far);
                normal_rgba16f[idx] = [wall_normal_oct[0], wall_normal_oct[1], 0.8, pbr_flags];
                prev_hdr_rgba16f[idx] = [4.0, 0.1, 0.1, 1.0];
            } else if x < 44 {
                depth_r32f[idx] = reverse_z_from_linear(2.2, near, far);
                normal_rgba16f[idx] = [
                    receiver_normal_oct[0],
                    receiver_normal_oct[1],
                    0.8,
                    pbr_flags,
                ];
                prev_hdr_rgba16f[idx] = [0.2, 0.2, 0.2, 1.0];
            } else {
                depth_r32f[idx] = reverse_z_from_linear(6.0, near, far);
                normal_rgba16f[idx] = [far_normal_oct[0], far_normal_oct[1], 0.8, pbr_flags];
                prev_hdr_rgba16f[idx] = [0.2, 0.2, 0.2, 1.0];
            }
        }
    }

    let scene = SsgiGpuScene {
        width: w,
        height: h,
        depth_r32f,
        normal_rgba16f,
        motion_rg16f,
        prev_hdr_rgba16f,
        base_gi_rgba16f,
    };

    let mut cfg = SsgiConfig::standard();
    cfg.trace_mode = SsgiTraceMode::LinearFallback;
    cfg.near_radius_m = 1.5;
    cfg.thickness_m = 0.6;
    cfg.ray_count = 8;
    cfg.max_steps = 24;
    let part = SsgiPart::new(cfg).expect("valid ssgi config");
    let params = build_camera_params(true);

    let result =
        run_ssgi_pipeline_on_lavapipe(&harness, &scene, &part, &params).expect("run ssgi pipeline");

    let mut near_hit_pixels = 0_u32;
    let mut max_red_bounce = 0.0_f32;
    for y in 16..48 {
        for x in 26..36 {
            let px = result.fused[(y * w + x) as usize];
            assert!(px.iter().all(|v| v.is_finite()), "NaN/Inf in near-field GI");
            if px[3] > 0.05 {
                near_hit_pixels += 1;
                max_red_bounce = max_red_bounce.max(px[0] - px[2]);
            }
        }
    }
    assert!(
        near_hit_pixels > 0,
        "expected near-field (< 1.5 m) receiver pixels to capture red wall bounce"
    );
    assert!(
        max_red_bounce > 0.15,
        "expected clear red color bounce on near receiver, got delta {max_red_bounce}"
    );

    for y in 16..48 {
        for x in 50..60 {
            let px = result.fused[(y * w + x) as usize];
            assert!(px.iter().all(|v| v.is_finite()), "NaN/Inf in far-field GI");
            assert!(
                px[3] < 1e-3,
                "far-field (> 2.5 m) pixel must have w_ssgi_near == 0, got {}",
                px[3]
            );
            for c in 0..3 {
                assert!(
                    (px[c] - base_color[c]).abs() < 1e-2,
                    "far-field pixel must preserve base GI"
                );
            }
        }
    }

    for px in &result.fused {
        assert!(px.iter().all(|v| v.is_finite()), "NaN/Inf in fused GI");
        for &ch in px.iter().take(3) {
            assert!(
                (0.0..=4.1).contains(&ch),
                "energy-conserving fusion must stay within [0, max(base, ssgi)], got {ch}"
            );
        }
    }

    harness.assert_zero_vvl_errors();
}

#[test]
fn ssgi_toon_suppression_and_bilateral_boundary_isolation_on_lavapipe() {
    let Some(harness) = LavapipeHarness::try_new() else {
        return;
    };

    let w = 64_u32;
    let h = 64_u32;
    let near = 0.1_f32;
    let far = 50.0_f32;
    let count = (w * h) as usize;

    let mut depth_r32f = vec![0.0_f32; count];
    let mut normal_rgba16f = vec![[0.0_f32; 4]; count];
    let motion_rg16f = vec![[0.0_f32, 0.0_f32]; count];
    let mut prev_hdr_rgba16f = vec![[0.0_f32; 4]; count];
    let toon_base = [0.20_f32, 0.40_f32, 0.60_f32, 1.0_f32];
    let base_gi_rgba16f = vec![toon_base; count];

    let pbr_flags = pack_surface_shading_flags(SurfaceShadingFlags::DEFAULT_PBR);
    let toon_flags = pack_surface_shading_flags(SurfaceShadingFlags::DEFAULT_TOON);
    let wall_n = encode_octahedral_normal(Vec3::new(0.0, 0.0, 1.0).to_array());
    let recv_n = encode_octahedral_normal(Vec3::new(-0.85, 0.0, 0.52678).normalize().to_array());

    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            if x < 20 {
                depth_r32f[idx] = reverse_z_from_linear(1.85, near, far);
                normal_rgba16f[idx] = [wall_n[0], wall_n[1], 0.8, pbr_flags];
                prev_hdr_rgba16f[idx] = [5.0, 0.05, 0.05, 1.0];
            } else if x < 34 {
                depth_r32f[idx] = reverse_z_from_linear(2.2, near, far);
                normal_rgba16f[idx] = [recv_n[0], recv_n[1], 0.8, pbr_flags];
                prev_hdr_rgba16f[idx] = [0.2, 0.2, 0.2, 1.0];
            } else {
                depth_r32f[idx] = reverse_z_from_linear(2.2, near, far);
                normal_rgba16f[idx] = [recv_n[0], recv_n[1], 0.8, toon_flags];
                prev_hdr_rgba16f[idx] = [0.2, 0.2, 0.2, 1.0];
            }
        }
    }

    let scene = SsgiGpuScene {
        width: w,
        height: h,
        depth_r32f,
        normal_rgba16f,
        motion_rg16f,
        prev_hdr_rgba16f,
        base_gi_rgba16f,
    };

    let mut cfg = SsgiConfig::standard();
    cfg.trace_mode = SsgiTraceMode::LinearFallback;
    cfg.thickness_m = 0.6;
    cfg.ray_count = 8;
    cfg.max_steps = 24;
    let part = SsgiPart::new(cfg).expect("valid ssgi config");
    let params = build_camera_params(true);

    let result = run_ssgi_pipeline_on_lavapipe(&harness, &scene, &part, &params)
        .expect("run ssgi toon isolation");

    for y in 0..result.half_height {
        for x in (result.half_width / 2 + 2)..result.half_width {
            let fpx = result.filtered[(y * result.half_width + x) as usize];
            assert!(
                fpx[3] == 0.0,
                "Toon pixel in bilateral filtered SSGI must have w == 0, got {}",
                fpx[3]
            );
        }
    }

    for y in 0..h {
        for x in 34..w {
            let px = result.fused[(y * w + x) as usize];
            assert!(px.iter().all(|v| v.is_finite()), "NaN/Inf on Toon pixel");
            assert_eq!(px[3], 0.0, "Toon pixel must have w_ssgi_near == 0.0");
            for c in 0..3 {
                assert!(
                    (px[c] - toon_base[c]).abs() < 1e-2,
                    "Toon boundary pixel ({x},{y}) bled PBR color: got {:?}, expected {:?}",
                    px,
                    toon_base
                );
            }
        }
    }

    harness.assert_zero_vvl_errors();
}

#[test]
fn ssgi_standalone_sh9_mount_and_history_invalid_guard_on_lavapipe() {
    let Some(harness) = LavapipeHarness::try_new() else {
        return;
    };

    let w = 64_u32;
    let h = 64_u32;
    let near = 0.1_f32;
    let far = 50.0_f32;
    let count = (w * h) as usize;

    let sh9_base = [0.35_f32, 0.45_f32, 0.55_f32, 1.0_f32];
    let pbr_flags = pack_surface_shading_flags(SurfaceShadingFlags::DEFAULT_PBR);
    let n_oct = encode_octahedral_normal(Vec3::new(0.0, 1.0, 0.0).to_array());

    let scene = SsgiGpuScene {
        width: w,
        height: h,
        depth_r32f: vec![reverse_z_from_linear(2.0, near, far); count],
        normal_rgba16f: vec![[n_oct[0], n_oct[1], 0.5, pbr_flags]; count],
        motion_rg16f: vec![[0.0, 0.0]; count],
        prev_hdr_rgba16f: vec![[f32::NAN, f32::INFINITY, -f32::INFINITY, 1.0]; count],
        base_gi_rgba16f: vec![sh9_base; count],
    };

    let part = SsgiPart::new(SsgiConfig::standalone_sh9()).expect("valid standalone sh9 cfg");
    let params = build_camera_params(false);

    let result = run_ssgi_pipeline_on_lavapipe(&harness, &scene, &part, &params)
        .expect("run standalone sh9 ssgi with history invalid");

    for px in &result.fused {
        assert!(
            px.iter().all(|v| v.is_finite()),
            "HISTORY_VALID == 0 guard failed to prevent NaN/Inf"
        );
        assert_eq!(px[3], 0.0, "HISTORY_VALID == 0 must zero w_ssgi_near");
        for c in 0..3 {
            assert!(
                (px[c] - sh9_base[c]).abs() < 1e-2,
                "standalone SH9 fallback mismatch: got {:?}, expected {:?}",
                px,
                sh9_base
            );
        }
    }

    harness.assert_zero_vvl_errors();
}
