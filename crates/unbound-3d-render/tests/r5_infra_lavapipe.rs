use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex};

use ash::vk;
use unbound_3d_core::{MeshData, PbrMaterial, PbrVertex, Submesh};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageDesc, cmd_transition_image, create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessResourcePool, BindlessSamplerDesc,
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DeviceContext, DispatchComputeIndirectCommand, DrawPrimitive,
    FrameGeneration, GpuInstanceData, GpuMesh, ImageBarrierDesc, LoadOp, MeshDrawBinding,
    PassBufferAccess, PassBufferBinding, PassDesc, PassExecutionStats, PassKind,
    PassResourceAccess, PassResourceBinding, RenderGraphExecutor, ShaderPipelineHandle,
    SimpleDrawResourceTable, StoreOp, StrategyFramePlan, VulkanBindlessPool,
    record_dispatch_compute_indirect, record_draw_primitive, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};

const SHADER_RW3D_WRITE: &[u8] = include_bytes!("shaders/r5_rw3d_write.spv");
const SHADER_TEX3D_SAMPLE: &[u8] = include_bytes!("shaders/r5_tex3d_sample.spv");
const SHADER_MESH_SSBO_READ: &[u8] = include_bytes!("shaders/r5_mesh_ssbo_read.spv");
const SHADER_INDIRECT_PRODUCER: &[u8] = include_bytes!("shaders/r5_indirect_producer.spv");
const SHADER_INDIRECT_CONSUMER: &[u8] = include_bytes!("shaders/r5_indirect_consumer.spv");
const SHADER_INDIRECT_VERT: &[u8] = include_bytes!("shaders/r5_indirect_draw.vert.spv");
const SHADER_INDIRECT_FRAG: &[u8] = include_bytes!("shaders/r5_indirect_draw.frag.spv");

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

struct ValidatedLavapipeDevice {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<ash::ext::debug_utils::Instance>,
    debug_messenger: vk::DebugUtilsMessengerEXT,
    vvl_log: Arc<Mutex<VvlLog>>,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
}

impl ValidatedLavapipeDevice {
    fn new() -> Self {
        let entry = unsafe { ash::Entry::load() }.expect("load Vulkan entry");
        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let layer_props =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_vvl = layer_props.iter().any(|l| {
            let name = unsafe { CStr::from_ptr(l.layer_name.as_ptr()) };
            name == validation_layer
        });
        let ext_props =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let vvl_ext_props = if has_vvl {
            unsafe { entry.enumerate_instance_extension_properties(Some(validation_layer)) }
                .expect("enumerate validation layer extensions")
        } else {
            Vec::new()
        };
        let has_debug_utils = ext_props.iter().chain(vvl_ext_props.iter()).any(|e| {
            let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
            name == ash::ext::debug_utils::NAME
        });
        let has_val_features = ext_props.iter().chain(vvl_ext_props.iter()).any(|e| {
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
            .application_name(c"unbound-3d-r5-infra-vvl")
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

        let enabled_val_features = [
            vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION,
            vk::ValidationFeatureEnableEXT::BEST_PRACTICES,
        ];
        let sync_only_features = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let _ = enabled_val_features;
        let mut val_features_ext =
            vk::ValidationFeaturesEXT::default().enabled_validation_features(&sync_only_features);

        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions);
        if has_vvl && has_val_features {
            instance_info = instance_info.push_next(&mut val_features_ext);
        }

        let instance =
            unsafe { entry.create_instance(&instance_info, None) }.expect("create Vulkan instance");

        let vvl_log = Arc::new(Mutex::new(VvlLog::default()));
        let (debug_utils, debug_messenger) = if has_vvl && has_debug_utils {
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
                .pfn_user_callback(Some(vvl_debug_callback))
                .user_data(Arc::as_ptr(&vvl_log) as *mut c_void);
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .expect("create debug utils messenger");
            (Some(loader), messenger)
        } else {
            (None, vk::DebugUtilsMessengerEXT::null())
        };

        let physical_devices =
            unsafe { instance.enumerate_physical_devices() }.expect("enumerate physical devices");
        let force_cpu = std::env::var("UNBOUND_TEST_GPU")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(true);
        let mut chosen = None;
        for pdev in physical_devices {
            let props = unsafe { instance.get_physical_device_properties(pdev) };
            if props.api_version < vk::API_VERSION_1_3 {
                continue;
            }
            let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12);
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            if validate_bindless_vulkan12_features(&vk12).is_err() {
                continue;
            }
            let qfamilies = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
            let Some((q_idx, _)) = qfamilies.iter().enumerate().find(|(_, q)| {
                q.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            }) else {
                continue;
            };
            let is_cpu = props.device_type == vk::PhysicalDeviceType::CPU;
            if !force_cpu || is_cpu {
                chosen = Some((pdev, q_idx as u32));
                if is_cpu {
                    break;
                }
            }
        }
        let (physical_device, queue_family) = chosen.expect("suitable Vulkan 1.3 device");

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);
        let mut vk12_features = required_bindless_vulkan12_features();
        let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let device_info = vk::DeviceCreateInfo::default()
            .push_next(&mut vk12_features)
            .push_next(&mut vk13_features)
            .queue_create_infos(std::slice::from_ref(&queue_info));
        let device = unsafe { instance.create_device(physical_device, &device_info, None) }
            .expect("create logical device");
        let graphics_queue = unsafe { device.get_device_queue(queue_family, 0) };
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device,
                graphics_queue,
                queue_family,
            )
        };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let command_pool =
            unsafe { ctx.device.create_command_pool(&pool_info, None) }.expect("create cmd pool");

        Self {
            _entry: entry,
            instance,
            debug_utils,
            debug_messenger,
            vvl_log,
            ctx,
            command_pool,
        }
    }

    fn assert_zero_vvl_issues(&self) {
        let guard = self.vvl_log.lock().expect("lock vvl log");
        assert!(
            guard.errors.is_empty(),
            "expected 0 VVL errors, got {}:\n{}",
            guard.errors.len(),
            guard.errors.join("\n---\n")
        );
        assert!(
            guard.warnings.is_empty(),
            "expected 0 VVL warnings, got {}:\n{}",
            guard.warnings.len(),
            guard.warnings.join("\n---\n")
        );
    }
}

impl Drop for ValidatedLavapipeDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            if let Some(ref loader) = self.debug_utils
                && self.debug_messenger != vk::DebugUtilsMessengerEXT::null()
            {
                loader.destroy_debug_utils_messenger(self.debug_messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn create_compute_pipeline(
    device: &ash::Device,
    set0_layout: vk::DescriptorSetLayout,
    push_constant_size: u32,
    spv: &[u8],
) -> (vk::PipelineLayout, vk::Pipeline) {
    let pc_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&set0_layout))
        .push_constant_ranges(std::slice::from_ref(&pc_range));
    let layout =
        unsafe { device.create_pipeline_layout(&layout_info, None) }.expect("pipeline layout");
    let module = create_shader_module(device, spv).expect("shader module");
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let cp_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let pipeline =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None) }
            .expect("compute pipeline")[0];
    unsafe { device.destroy_shader_module(module, None) };
    (layout, pipeline)
}

#[test]
fn r5_bindless_3d_and_rw_images_cross_pass_roundtrip() {
    let dev = ValidatedLavapipeDevice::new();
    let mut pool = VulkanBindlessPool::new(dev.ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");

    let mut img_2d = GpuImage::new(
        &dev.ctx,
        ImageDesc {
            width: 4,
            height: 4,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create 2D storage image");

    let mut img_3d = GpuImage::new_3d(
        &dev.ctx,
        4,
        4,
        4,
        1,
        vk::Format::R8G8B8A8_UNORM,
        vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
    )
    .expect("create 3D storage+sampled image");

    let rw2d_handle = pool
        .register_external_storage_image_2d(img_2d.view)
        .expect("register RW2D");
    let rw3d_handle = pool
        .register_external_storage_image_3d(img_3d.view)
        .expect("register RW3D");
    let tex3d_handle = pool
        .register_external_texture_3d(img_3d.view)
        .expect("register Texture3D");
    let sampler_handle = pool
        .create_sampler(BindlessSamplerDesc::nearest_clamp())
        .expect("create sampler");
    let out_buf_handle = pool
        .create_storage_buffer(32, Some(&[0_u8; 32]))
        .expect("create output SSBO");

    assert!(pool.is_storage_image_2d_valid(rw2d_handle));
    assert!(pool.is_storage_image_3d_valid(rw3d_handle));
    assert!(pool.is_texture_3d_valid(tex3d_handle));

    let (write_layout, write_pipe) = create_compute_pipeline(
        &dev.ctx.device,
        pool.descriptor_set_layout(),
        16,
        SHADER_RW3D_WRITE,
    );
    let (sample_layout, sample_pipe) = create_compute_pipeline(
        &dev.ctx.device,
        pool.descriptor_set_layout(),
        16,
        SHADER_TEX3D_SAMPLE,
    );

    let set0 = pool.descriptor_set();
    submit_one_time(&dev.ctx, dev.command_pool, |cmd| {
        cmd_transition_image(
            &dev.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_2d.image,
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
        cmd_transition_image(
            &dev.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_3d.image,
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

        let write_pc: [u32; 4] = [rw2d_handle.raw(), rw3d_handle.raw(), 0, 0];
        unsafe {
            dev.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, write_pipe);
            dev.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                write_layout,
                0,
                &[set0],
                &[],
            );
            dev.ctx.device.cmd_push_constants(
                cmd,
                write_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&write_pc),
            );
            dev.ctx.device.cmd_dispatch(cmd, 4, 4, 4);
        }

        cmd_transition_image(
            &dev.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_3d.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        cmd_transition_image(
            &dev.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_2d.image,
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

        let sample_pc: [u32; 4] = [
            tex3d_handle.raw(),
            sampler_handle.raw(),
            rw2d_handle.raw(),
            out_buf_handle.raw(),
        ];
        unsafe {
            dev.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, sample_pipe);
            dev.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                sample_layout,
                0,
                &[set0],
                &[],
            );
            dev.ctx.device.cmd_push_constants(
                cmd,
                sample_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&sample_pc),
            );
            dev.ctx.device.cmd_dispatch(cmd, 1, 1, 1);
        }
        Ok(())
    })
    .expect("submit 3D/RW cross-pass test");

    let raw = pool
        .read_storage_buffer(out_buf_handle, 32)
        .expect("readback output SSBO");
    let floats: &[f32] = bytemuck::cast_slice(&raw);
    assert!((floats[0] - 2.0 / 3.0).abs() < 0.01, "3D R={}", floats[0]);
    assert!((floats[1] - 1.0 / 3.0).abs() < 0.01, "3D G={}", floats[1]);
    assert!((floats[2] - 1.0).abs() < 0.01, "3D B={}", floats[2]);
    assert!((floats[3] - 1.0).abs() < 0.01, "3D A={}", floats[3]);
    assert!((floats[4] - 0.25).abs() < 0.01, "2D R={}", floats[4]);
    assert!((floats[5] - 0.50).abs() < 0.01, "2D G={}", floats[5]);
    assert!((floats[6] - 0.75).abs() < 0.01, "2D B={}", floats[6]);
    assert!((floats[7] - 1.00).abs() < 0.01, "2D A={}", floats[7]);

    pool.unregister_texture_3d(tex3d_handle)
        .expect("unregister tex3d");
    pool.unregister_storage_image_2d(rw2d_handle)
        .expect("unregister rw2d");
    pool.unregister_storage_image_3d(rw3d_handle)
        .expect("unregister rw3d");
    assert!(!pool.is_texture_3d_valid(tex3d_handle));
    assert!(!pool.is_storage_image_2d_valid(rw2d_handle));
    assert!(!pool.is_storage_image_3d_valid(rw3d_handle));
    let reclaimed = pool.reclaim(FrameGeneration::ZERO).expect("reclaim");
    assert_eq!(reclaimed.textures_3d_reclaimed, 1);
    assert_eq!(reclaimed.storage_images_2d_reclaimed, 1);
    assert_eq!(reclaimed.storage_images_3d_reclaimed, 1);

    unsafe {
        dev.ctx.device.destroy_pipeline(write_pipe, None);
        dev.ctx.device.destroy_pipeline_layout(write_layout, None);
        dev.ctx.device.destroy_pipeline(sample_pipe, None);
        dev.ctx.device.destroy_pipeline_layout(sample_layout, None);
    }
    pool.destroy();
    img_2d.destroy(&dev.ctx.device);
    img_3d.destroy(&dev.ctx.device);
    dev.assert_zero_vvl_issues();
}

#[test]
fn r5_gpu_mesh_storage_buffer_byte_exact_readback() {
    let dev = ValidatedLavapipeDevice::new();
    let mut pool = VulkanBindlessPool::new(dev.ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");

    let vertices = vec![
        PbrVertex::new([-0.75, -0.5, 0.25], [0.0, 1.0, 0.0])
            .with_uv0([0.125, 0.875])
            .with_color([0.9, 0.2, 0.1]),
        PbrVertex::new([0.75, -0.25, 0.5], [1.0, 0.0, 0.0])
            .with_uv0([0.5, 0.25])
            .with_color([0.1, 0.8, 0.3]),
        PbrVertex::new([0.0, 0.85, 0.75], [0.0, 0.0, 1.0])
            .with_uv0([0.95, 0.05])
            .with_color([0.2, 0.4, 0.95]),
    ];
    let indices: Vec<u32> = vec![0, 1, 2];
    let mesh_data = MeshData::new(
        vertices.clone(),
        indices.clone(),
        vec![Submesh::new(0, 3, 0)],
        vec![PbrMaterial::default()],
    );

    let mut gpu_mesh = GpuMesh::upload(&dev.ctx, mesh_data).expect("upload GpuMesh");
    gpu_mesh
        .register_bindless_ssbos(&mut pool)
        .expect("register GpuMesh bindless SSBOs");

    let vbo_handle = gpu_mesh.active_vbo_ssbo_handle();
    let ibo_handle = gpu_mesh.ibo_ssbo_handle();
    assert!(vbo_handle.is_valid());
    assert!(ibo_handle.is_valid());

    let expected_vbo_bytes: &[u8] = bytemuck::cast_slice(&vertices);
    let expected_ibo_bytes: &[u8] = bytemuck::cast_slice(&indices);
    let total_bytes = expected_vbo_bytes.len() + expected_ibo_bytes.len();
    let vbo_words = (expected_vbo_bytes.len() / 4) as u32;
    let ibo_words = (expected_ibo_bytes.len() / 4) as u32;

    let out_handle = pool
        .create_storage_buffer(total_bytes as u64, Some(&vec![0_u8; total_bytes]))
        .expect("create readback SSBO");

    let (layout, pipe) = create_compute_pipeline(
        &dev.ctx.device,
        pool.descriptor_set_layout(),
        20,
        SHADER_MESH_SSBO_READ,
    );
    let pc: [u32; 5] = [
        vbo_handle.raw(),
        ibo_handle.raw(),
        out_handle.raw(),
        vbo_words,
        ibo_words,
    ];
    let set0 = pool.descriptor_set();

    submit_one_time(&dev.ctx, dev.command_pool, |cmd| {
        unsafe {
            dev.ctx
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            dev.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[set0],
                &[],
            );
            dev.ctx.device.cmd_push_constants(
                cmd,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            dev.ctx
                .device
                .cmd_dispatch(cmd, vbo_words.max(ibo_words), 1, 1);
        }
        Ok(())
    })
    .expect("submit GpuMesh SSBO readback");

    let actual = pool
        .read_storage_buffer(out_handle, total_bytes)
        .expect("readback GpuMesh bytes");
    assert_eq!(
        &actual[..expected_vbo_bytes.len()],
        expected_vbo_bytes,
        "VBO SSBO readback must match CPU PbrVertex bytes identically"
    );
    assert_eq!(
        &actual[expected_vbo_bytes.len()..],
        expected_ibo_bytes,
        "IBO SSBO readback must match CPU index bytes identically"
    );

    gpu_mesh
        .unregister_bindless_ssbos(&mut pool)
        .expect("unregister GpuMesh SSBOs");
    let _ = pool.reclaim(FrameGeneration::ZERO).expect("reclaim");

    unsafe {
        dev.ctx.device.destroy_pipeline(pipe, None);
        dev.ctx.device.destroy_pipeline_layout(layout, None);
    }
    pool.destroy();
    gpu_mesh.destroy(&dev.ctx.device);
    dev.assert_zero_vvl_issues();
}

#[test]
fn r5_render_graph_buffer_barriers_and_indirect_count_and_dispatch() {
    let legacy_pass_json = r#"{
        "name": "legacy_pass",
        "kind": "Compute",
        "accesses": [],
        "color_attachments": [],
        "depth_stencil_attachment": null,
        "side_effect": true,
        "capture_output": false,
        "commands": []
    }"#;
    let legacy_pass: PassDesc =
        serde_json::from_str(legacy_pass_json).expect("legacy PassDesc JSON must deserialize");
    assert!(legacy_pass.buffer_accesses.is_empty());

    let dev = ValidatedLavapipeDevice::new();
    let mut pool = VulkanBindlessPool::new(dev.ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");
    let mut executor = RenderGraphExecutor::new(dev.ctx.clone());

    let tri_mesh_data = MeshData::new(
        vec![
            PbrVertex::new([-1.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([3.0, -1.0, 0.0], [0.0, 0.0, 1.0]),
            PbrVertex::new([-1.0, 3.0, 0.0], [0.0, 0.0, 1.0]),
        ],
        vec![0, 1, 2],
        vec![Submesh::new(0, 3, 0)],
        vec![PbrMaterial::default()],
    );
    let mut gpu_mesh = GpuMesh::upload(&dev.ctx, tri_mesh_data).expect("upload tri mesh");

    assert_eq!(core::mem::size_of::<GpuInstanceData>(), 96);
    let mut inst_raw = [0_u8; 96];
    let green_rgba: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
    inst_raw[..16].copy_from_slice(bytemuck::bytes_of(&green_rgba));
    let mut inst_buf = GpuBuffer::new(
        &dev.ctx,
        96,
        vk::BufferUsageFlags::VERTEX_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create Binding 1 instance buffer");
    inst_buf
        .write_bytes(&dev.ctx.device, &inst_raw)
        .expect("write Binding 1 instance data");

    let draw_indirect_handle = pool
        .create_storage_buffer(32, Some(&[0_u8; 32]))
        .expect("draw indirect SSBO");
    let count_handle = pool
        .create_storage_buffer(16, Some(&[0_u8; 16]))
        .expect("count SSBO");
    let dispatch_indirect_handle = pool
        .create_storage_buffer(16, Some(&[0_u8; 16]))
        .expect("dispatch indirect SSBO");
    let dispatch_out_handle = pool
        .create_storage_buffer(16, Some(&[0_u8; 16]))
        .expect("dispatch out SSBO");

    let (prod_layout, prod_pipe) = create_compute_pipeline(
        &dev.ctx.device,
        pool.descriptor_set_layout(),
        16,
        SHADER_INDIRECT_PRODUCER,
    );
    let (cons_layout, cons_pipe) = create_compute_pipeline(
        &dev.ctx.device,
        pool.descriptor_set_layout(),
        8,
        SHADER_INDIRECT_CONSUMER,
    );

    let gfx_layout_info = vk::PipelineLayoutCreateInfo::default();
    let gfx_layout = unsafe {
        dev.ctx
            .device
            .create_pipeline_layout(&gfx_layout_info, None)
    }
    .expect("gfx layout");
    let vert_mod = create_shader_module(&dev.ctx.device, SHADER_INDIRECT_VERT).expect("vert mod");
    let frag_mod = create_shader_module(&dev.ctx.device, SHADER_INDIRECT_FRAG).expect("frag mod");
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
    let bindings = [
        vk::VertexInputBindingDescription::default()
            .binding(0)
            .stride(core::mem::size_of::<PbrVertex>() as u32)
            .input_rate(vk::VertexInputRate::VERTEX),
        vk::VertexInputBindingDescription::default()
            .binding(1)
            .stride(core::mem::size_of::<GpuInstanceData>() as u32)
            .input_rate(vk::VertexInputRate::INSTANCE),
    ];
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(0),
        vk::VertexInputAttributeDescription::default()
            .binding(1)
            .location(5)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(0),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let cb_att = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let cb =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(std::slice::from_ref(&cb_att));
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_formats = [vk::Format::R8G8B8A8_UNORM];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    let gp_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .color_blend_state(&cb)
        .dynamic_state(&ds)
        .layout(gfx_layout);
    let gfx_pipe = unsafe {
        dev.ctx
            .device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[gp_info], None)
    }
    .expect("gfx pipeline")[0];
    unsafe {
        dev.ctx.device.destroy_shader_module(vert_mod, None);
        dev.ctx.device.destroy_shader_module(frag_mod, None);
    }

    let mut readback_buf = GpuBuffer::new(
        &dev.ctx,
        16 * 16 * 4,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("readback buffer");

    let buffer_bindings: Vec<(BindlessBufferHandle, vk::Buffer)> = vec![
        (
            draw_indirect_handle,
            pool.storage_buffer_vk(draw_indirect_handle).unwrap(),
        ),
        (count_handle, pool.storage_buffer_vk(count_handle).unwrap()),
        (
            dispatch_indirect_handle,
            pool.storage_buffer_vk(dispatch_indirect_handle).unwrap(),
        ),
        (
            dispatch_out_handle,
            pool.storage_buffer_vk(dispatch_out_handle).unwrap(),
        ),
    ];

    let mut resolver = SimpleDrawResourceTable::default();
    let mesh_id = unbound_3d_render::MeshId::new(1);
    resolver.insert_mesh(
        mesh_id,
        MeshDrawBinding {
            vertex_buffer: Some(gpu_mesh.active_vbo()),
            vertex_buffer_offset: 0,
            index_buffer: Some(gpu_mesh.ibo()),
            index_buffer_offset: 0,
            index_type: vk::IndexType::UINT32,
            vertex_count: 3,
            index_count: 3,
            first_index: 0,
            vertex_offset: 0,
        },
    );
    for &(h, b) in &buffer_bindings {
        resolver.insert_buffer(h, b);
    }

    let cons_info = unbound_3d_render::CompiledPipelineInfo {
        pipeline: cons_pipe,
        layout: cons_layout,
        bind_point: vk::PipelineBindPoint::COMPUTE,
        push_constant_size: 8,
        push_constant_stages: vk::ShaderStageFlags::COMPUTE,
        cache_key: unbound_3d_render::ShaderPipelineCacheKey(0),
    };
    let gfx_info = unbound_3d_render::CompiledPipelineInfo {
        pipeline: gfx_pipe,
        layout: gfx_layout,
        bind_point: vk::PipelineBindPoint::GRAPHICS,
        push_constant_size: 0,
        push_constant_stages: vk::ShaderStageFlags::empty(),
        cache_key: unbound_3d_render::ShaderPipelineCacheKey(1),
    };
    let set0 = pool.descriptor_set();

    for (draw_count_val, marker, expected_rgba) in [
        (0_u32, 0x1122_3344_u32, [0_u8, 0, 0, 255]),
        (1_u32, 0x5566_7788_u32, [0_u8, 255, 0, 255]),
    ] {
        pool.update_storage_buffer(dispatch_out_handle, &[0_u8; 16])
            .expect("zero dispatch_out");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "out_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::Absolute {
                width: 16,
                height: 16,
            },
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let out_canvas = plan.output_canvas;

        plan.add_pass(PassDesc {
            name: "compute_producer".to_owned(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(draw_indirect_handle, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(count_handle, PassBufferAccess::ShaderWrite),
                PassBufferBinding::whole(dispatch_indirect_handle, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "compute_indirect_consumer".to_owned(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: vec![
                PassBufferBinding::whole(
                    dispatch_indirect_handle,
                    PassBufferAccess::IndirectCommandRead,
                ),
                PassBufferBinding::whole(dispatch_out_handle, PassBufferAccess::ShaderWrite),
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "graphics_indirect_count".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: out_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: vec![
                PassBufferBinding::whole(
                    draw_indirect_handle,
                    PassBufferAccess::IndirectCommandRead,
                ),
                PassBufferBinding::whole(count_handle, PassBufferAccess::IndirectCommandRead),
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: out_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        let mut out_image = vk::Image::null();
        submit_one_time(&dev.ctx, dev.command_pool, |cmd| {
            executor.execute_plan_with_buffers(
                cmd,
                &plan,
                16,
                16,
                &[],
                &buffer_bindings,
                |pass_ctx| match pass_ctx.pass_name {
                    "compute_producer" => {
                        let pc: [u32; 4] = [
                            draw_indirect_handle.raw(),
                            count_handle.raw(),
                            dispatch_indirect_handle.raw(),
                            draw_count_val,
                        ];
                        unsafe {
                            pass_ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                prod_pipe,
                            );
                            pass_ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                prod_layout,
                                0,
                                &[set0],
                                &[],
                            );
                            pass_ctx.device.cmd_push_constants(
                                pass_ctx.cmd,
                                prod_layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                bytemuck::bytes_of(&pc),
                            );
                            pass_ctx.device.cmd_dispatch(pass_ctx.cmd, 1, 1, 1);
                        }
                        Ok(PassExecutionStats::default())
                    }
                    "compute_indirect_consumer" => {
                        let pc: [u32; 2] = [dispatch_out_handle.raw(), marker];
                        let dispatch_cmd = DispatchComputeIndirectCommand {
                            pipeline: ShaderPipelineHandle::new(0),
                            push_constants: bytemuck::bytes_of(&pc).to_vec(),
                            indirect_buffer: dispatch_indirect_handle,
                            offset_bytes: 0,
                        };
                        unsafe {
                            pass_ctx.device.cmd_bind_descriptor_sets(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::COMPUTE,
                                cons_layout,
                                0,
                                &[set0],
                                &[],
                            );
                        }
                        record_dispatch_compute_indirect(
                            pass_ctx.device,
                            pass_ctx.cmd,
                            &cons_info,
                            &dispatch_cmd,
                            &resolver,
                        )?;
                        Ok(PassExecutionStats::default())
                    }
                    "graphics_indirect_count" => {
                        out_image = pass_ctx.canvas(out_canvas).expect("resolved canvas").image;
                        unsafe {
                            pass_ctx.device.cmd_bind_pipeline(
                                pass_ctx.cmd,
                                vk::PipelineBindPoint::GRAPHICS,
                                gfx_pipe,
                            );
                            pass_ctx.device.cmd_bind_vertex_buffers(
                                pass_ctx.cmd,
                                1,
                                &[inst_buf.buffer],
                                &[0],
                            );
                        }
                        let prim = DrawPrimitive::IndirectCount {
                            mesh_id,
                            indirect_buffer: draw_indirect_handle,
                            indirect_offset_bytes: 0,
                            count_buffer: count_handle,
                            count_offset_bytes: 0,
                            max_draw_count: 1,
                            stride_bytes: core::mem::size_of::<vk::DrawIndexedIndirectCommand>()
                                as u32,
                        };
                        record_draw_primitive(
                            pass_ctx.device,
                            pass_ctx.cmd,
                            &gfx_info,
                            &prim,
                            &[],
                            &resolver,
                        )?;
                        Ok(PassExecutionStats::default())
                    }
                    other => panic!("unexpected pass {other}"),
                },
            )?;

            cmd_transition_image(
                &dev.ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: out_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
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
                    width: 16,
                    height: 16,
                    depth: 1,
                });
            unsafe {
                dev.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    out_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf.buffer,
                    &[region],
                );
            }
            Ok(())
        })
        .expect("submit indirect count + dispatch graph");

        let out_bytes = pool
            .read_storage_buffer(dispatch_out_handle, 4)
            .expect("read dispatch_out");
        let got_marker = u32::from_le_bytes(out_bytes[..4].try_into().unwrap());
        assert_eq!(
            got_marker, marker,
            "DispatchComputeIndirect must execute GPU-written workgroup count"
        );

        let pixels = readback_buf
            .read_bytes(&dev.ctx.device, 16 * 16 * 4)
            .expect("readback pixels");
        let center_idx = (8 * 16 + 8) * 4;
        assert_eq!(
            &pixels[center_idx..center_idx + 4],
            &expected_rgba,
            "IndirectCount draw_count={draw_count_val} center pixel mismatch"
        );
    }

    unsafe {
        dev.ctx.device.destroy_pipeline(prod_pipe, None);
        dev.ctx.device.destroy_pipeline_layout(prod_layout, None);
        dev.ctx.device.destroy_pipeline(cons_pipe, None);
        dev.ctx.device.destroy_pipeline_layout(cons_layout, None);
        dev.ctx.device.destroy_pipeline(gfx_pipe, None);
        dev.ctx.device.destroy_pipeline_layout(gfx_layout, None);
    }
    readback_buf.destroy(&dev.ctx.device);
    inst_buf.destroy(&dev.ctx.device);
    executor.destroy();
    pool.destroy();
    gpu_mesh.destroy(&dev.ctx.device);
    dev.assert_zero_vvl_issues();
}
