//! 单轨 Vulkan 1.3 Bindless 资源池与安全延迟销毁 Lavapipe 端到端集成测试。
//!
//! 验证覆盖：
//! 1. `HeadlessDevice` 在 Mesa Lavapipe 软光栅下强制启用 Vulkan 1.3 Descriptor Indexing；
//! 2. 单次着色器执行通过 Bindless 句柄动态索引多张贴图、采样器、自定义 SSBO 与通用材质 SSBO；
//! 3. 高频创建/使用/延迟销毁循环在 `VK_LAYER_KHRONOS_validation`（可用时）下零验证层错误且零显存/槽位泄漏。

use std::ffi::{CStr, c_void};
use std::sync::Mutex;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessPoolConfig, BindlessResourcePool,
    BindlessSamplerDesc, BindlessSamplerHandle, BindlessTextureHandle, BindlessTextureUploadDesc,
    DeviceContext, FrameGeneration, HeadlessDevice, MaterialHandle, TextureRgba8,
    VulkanBindlessPool, query_bindless_support, required_bindless_vulkan12_features,
    validate_bindless_vulkan12_features,
};

const BINDLESS_E2E_COMP_SPV: &[u8] = include_bytes!("shaders/bindless_e2e.comp.spv");
const BINDLESS_CUBE_E2E_COMP_SPV: &[u8] = include_bytes!("shaders/bindless_cube_e2e.comp.spv");

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CubeSamplePushConstants {
    cubemap_handle: BindlessCubemapHandle,
    texture2d_handle: BindlessTextureHandle,
    sampler_handle: BindlessSamplerHandle,
    output_buffer_handle: BindlessBufferHandle,
    dir: [f32; 3],
    lod: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CustomStylizedMaterial {
    tex_a: BindlessTextureHandle,
    tex_b: BindlessTextureHandle,
    sampler: BindlessSamplerHandle,
    blend_factor: f32,
    tint: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BindlessPushConstants {
    material_handle: MaterialHandle,
    material_stride_words: u32,
    weights_buffer_handle: BindlessBufferHandle,
    output_buffer_handle: BindlessBufferHandle,
}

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
        let data = unsafe { &*callback_data };
        let msg = if data.p_message.is_null() {
            "<null validation message>".to_owned()
        } else {
            unsafe { CStr::from_ptr(data.p_message) }
                .to_string_lossy()
                .into_owned()
        };
        let capture = unsafe { &*(user_data.cast::<ValidationCapture>()) };
        if let Ok(mut guard) = capture.errors.lock() {
            guard.push(msg);
        }
    }
    vk::FALSE
}

/// 独立的 Vulkan 1.3 + Bindless 测试夹具（当系统安装 `VK_LAYER_KHRONOS_validation` 时自动启用）。
struct BindlessValidationHarness {
    _entry: ash::Entry,
    instance: ash::Instance,
    debug_utils: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    validation_capture: Box<ValidationCapture>,
    validation_enabled: bool,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    pipeline_layout: vk::PipelineLayout,
    compute_pipeline: vk::Pipeline,
    shader_module: vk::ShaderModule,
    destroyed: bool,
}

impl BindlessValidationHarness {
    fn new(
        bindless_set_layout_fn: impl FnOnce(&DeviceContext) -> VulkanBindlessPool,
    ) -> (Self, VulkanBindlessPool) {
        Self::new_with_shader(
            BINDLESS_E2E_COMP_SPV,
            std::mem::size_of::<BindlessPushConstants>() as u32,
            bindless_set_layout_fn,
        )
    }

    fn new_with_shader(
        spv_bytes: &[u8],
        push_constant_size: u32,
        bindless_set_layout_fn: impl FnOnce(&DeviceContext) -> VulkanBindlessPool,
    ) -> (Self, VulkanBindlessPool) {
        let entry = unsafe { ash::Entry::load() }.expect("load Vulkan entry");

        let validation_layer = c"VK_LAYER_KHRONOS_validation";
        let available_layers =
            unsafe { entry.enumerate_instance_layer_properties() }.unwrap_or_default();
        let has_validation_layer = available_layers.iter().any(|layer| {
            let name = unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) };
            name == validation_layer
        });

        let available_exts =
            unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        let has_debug_utils = available_exts.iter().any(|ext| {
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
            .application_name(c"unbound-3d-bindless-e2e")
            .api_version(vk::API_VERSION_1_3);
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&enabled_layers)
            .enabled_extension_names(&enabled_exts);
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .expect("create Vulkan 1.3 instance");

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
            let messenger = unsafe { loader.create_debug_utils_messenger(&messenger_info, None) }
                .expect("create debug utils messenger");
            Some((loader, messenger))
        } else {
            None
        };

        let force_cpu = std::env::var("UNBOUND_TEST_GPU")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);
        let devices =
            unsafe { instance.enumerate_physical_devices() }.expect("enumerate physical devices");
        let (physical_device, queue_family) = devices
            .into_iter()
            .filter_map(|pd| {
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
                unsafe { instance.get_physical_device_features2(pd, &mut features2) };
                if vk13.dynamic_rendering == vk::FALSE
                    || vk13.synchronization2 == vk::FALSE
                    || validate_bindless_vulkan12_features(&vk12).is_err()
                {
                    return None;
                }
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
            .map(|(_, pd, q)| (pd, q))
            .expect("select Vulkan 1.3 Bindless physical device");

        let caps = unsafe { query_bindless_support(&instance, physical_device) }
            .expect("physical device must support Vulkan 1.3 Bindless");
        assert!(caps.supported);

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
            .expect("create Vulkan 1.3 Bindless logical device");
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let ctx = unsafe {
            DeviceContext::from_vulkan(&instance, physical_device, device, queue, queue_family)
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None) }
            .expect("create command pool");

        let pool = bindless_set_layout_fn(&ctx);

        let words: Vec<u32> = spv_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&words);
        let shader_module = unsafe { ctx.device.create_shader_module(&shader_info, None) }
            .expect("create compute shader module");

        let push_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: push_constant_size,
        };
        let set_layouts = [pool.descriptor_set_layout()];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(std::slice::from_ref(&push_range));
        let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
            .expect("create compute pipeline layout");

        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout);
        let compute_pipeline = unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        }
        .expect("create compute pipeline")[0];

        (
            Self {
                _entry: entry,
                instance,
                debug_utils,
                validation_capture,
                validation_enabled: enable_validation,
                ctx,
                command_pool,
                pipeline_layout,
                compute_pipeline,
                shader_module,
                destroyed: false,
            },
            pool,
        )
    }

    fn dispatch_and_wait(&self, pool: &VulkanBindlessPool, pc: BindlessPushConstants, count: u32) {
        self.dispatch_bytes_and_wait(pool, bytemuck::bytes_of(&pc), count);
    }

    fn dispatch_bytes_and_wait(&self, pool: &VulkanBindlessPool, pc_bytes: &[u8], count: u32) {
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.ctx.device.allocate_command_buffers(&alloc_info) }
            .expect("allocate cmd")[0];
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.ctx
                .device
                .begin_command_buffer(cmd, &begin_info)
                .expect("begin cmd");
            self.ctx.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.compute_pipeline,
            );
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[pool.descriptor_set()],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                pc_bytes,
            );
            self.ctx.device.cmd_dispatch(cmd, count, 1, 1);

            let mem_barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            let dep =
                vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&mem_barrier));
            self.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
            self.ctx.device.end_command_buffer(cmd).expect("end cmd");
        }

        let fence = unsafe {
            self.ctx
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .expect("create fence");
        let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
        let submit_info =
            vk::SubmitInfo2::default().command_buffer_infos(std::slice::from_ref(&cmd_info));
        unsafe {
            self.ctx
                .device
                .queue_submit2(self.ctx.graphics_queue, &[submit_info], fence)
                .expect("submit compute");
            self.ctx
                .device
                .wait_for_fences(&[fence], true, u64::MAX)
                .expect("wait fence");
            self.ctx.device.destroy_fence(fence, None);
            self.ctx
                .device
                .free_command_buffers(self.command_pool, &[cmd]);
        }
    }

    fn validation_errors(&self) -> Vec<String> {
        self.validation_capture
            .errors
            .lock()
            .expect("lock validation errors")
            .clone()
    }
    fn destroy_device_and_assert_clean(mut self) {
        self.destroy_vulkan_objects();
        let validation_errors = self.validation_errors();
        assert!(
            validation_errors.is_empty(),
            "Vulkan Validation Layer reported errors (enabled={}):\n{}",
            self.validation_enabled,
            validation_errors.join("\n---\n")
        );
        eprintln!(
            "bindless e2e finished cleanly including vkDestroyDevice leak check (validation_enabled={})",
            self.validation_enabled
        );
    }

    fn destroy_vulkan_objects(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
            self.ctx
                .device
                .destroy_pipeline(self.compute_pipeline, None);
            self.ctx
                .device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.ctx
                .device
                .destroy_shader_module(self.shader_module, None);
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
        }
    }
}

impl Drop for BindlessValidationHarness {
    fn drop(&mut self) {
        self.destroy_vulkan_objects();
        unsafe {
            if let Some((ref loader, messenger)) = self.debug_utils {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);
        }
    }
}

fn solid_rgba8(r: u8, g: u8, b: u8, a: u8) -> TextureRgba8 {
    TextureRgba8::new(2, 2, [r, g, b, a].repeat(4)).expect("solid 2x2 texture")
}

#[test]
fn headless_renderer_enables_vulkan13_bindless_on_lavapipe() {
    let renderer = HeadlessDevice::new().expect("create HeadlessDevice with Bindless");
    let ctx = renderer.device_context();
    assert!(
        ctx.bindless_caps.supported,
        "HeadlessDevice must enforce Vulkan 1.3 Bindless Descriptor Indexing"
    );
    assert!(ctx.bindless_caps.effective_max_textures() >= 1024);
    assert!(ctx.bindless_caps.effective_max_storage_buffers() >= 64);

    // 验证通过 HeadlessDevice 的 DeviceContext 可直接实例化标准 Bindless 资源池。
    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool from HeadlessDevice context");
    let tex = pool
        .upload_texture_rgba8(renderer.command_pool(), &solid_rgba8(255, 64, 32, 255))
        .expect("upload bindless texture");
    assert!(pool.is_texture_valid(tex));
    pool.destroy();
    assert!(!pool.is_texture_valid(tex));
}

#[test]
fn bindless_e2e_multi_texture_material_and_custom_ssbo_with_validation_layer() {
    let config = BindlessPoolConfig {
        max_textures: 64,
        max_cubemaps: 16,
        max_samplers: 16,
        max_storage_buffers: 32,
        max_materials: 64,
        material_slot_bytes: 256,
    };
    let (harness, mut pool) = BindlessValidationHarness::new(|ctx| {
        VulkanBindlessPool::new(ctx.clone(), config).expect("create VulkanBindlessPool")
    });

    // 验证 Trait 契约支持 Arc/dyn 多态查询（不依赖私有字段）。
    let check_trait: &dyn BindlessResourcePool = &pool;
    assert_eq!(check_trait.current_generation(), FrameGeneration::ZERO);

    let red_tex = pool
        .upload_texture_rgba8(harness.command_pool, &solid_rgba8(255, 0, 0, 255))
        .expect("upload red texture");
    let green_tex = pool
        .upload_texture_rgba8(harness.command_pool, &solid_rgba8(0, 255, 0, 255))
        .expect("upload green texture");
    let blue_tex = pool
        .upload_texture_rgba8(harness.command_pool, &solid_rgba8(0, 0, 255, 255))
        .expect("upload blue texture");
    let sampler = pool
        .create_sampler(BindlessSamplerDesc::nearest_clamp())
        .expect("create nearest sampler");

    let weights: [[f32; 4]; 2] = [[1.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 1.0]];
    let weights_buf = pool
        .create_storage_buffer_from_slice(&weights)
        .expect("create weights SSBO");
    let output_buf = pool
        .create_storage_buffer((std::mem::size_of::<[f32; 4]>() * 2) as u64, None)
        .expect("create output SSBO");

    // 材质 0：50% 红 + 50% 绿，乘以 tint (1.0, 1.0, 1.0, 1.0)
    let mat_rg = pool
        .upload_material(&CustomStylizedMaterial {
            tex_a: red_tex,
            tex_b: green_tex,
            sampler,
            blend_factor: 0.5,
            tint: [1.0, 1.0, 1.0, 1.0],
        })
        .expect("upload mat_rg");
    // 材质 1：25% 绿 + 75% 蓝，乘以 tint (1.0, 0.8, 0.5, 1.0)
    let mat_gb = pool
        .upload_material(&CustomStylizedMaterial {
            tex_a: green_tex,
            tex_b: blue_tex,
            sampler,
            blend_factor: 0.75,
            tint: [1.0, 0.8, 0.5, 1.0],
        })
        .expect("upload mat_gb");

    assert!(pool.is_texture_valid(red_tex));
    assert!(pool.is_texture_valid(green_tex));
    assert!(pool.is_texture_valid(blue_tex));
    assert!(pool.is_sampler_valid(sampler));
    assert!(pool.is_buffer_valid(weights_buf));
    assert!(pool.is_buffer_valid(output_buf));
    assert!(pool.is_material_valid(mat_rg));
    assert!(pool.is_material_valid(mat_gb));

    // 执行材质 0：单次 Shader 动态索引 red_tex + green_tex + weights_buf + output_buf + mat_rg
    harness.dispatch_and_wait(
        &pool,
        BindlessPushConstants {
            material_handle: mat_rg,
            material_stride_words: pool.material_slot_bytes() / 4,
            weights_buffer_handle: weights_buf,
            output_buffer_handle: output_buf,
        },
        2,
    );

    let out_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO");
    let out_vec: &[[f32; 4]] = bytemuck::cast_slice(&out_bytes);
    assert!((out_vec[0][0] - 0.5).abs() < 0.02, "got {:?}", out_vec[0]);
    assert!((out_vec[0][1] - 0.5).abs() < 0.02, "got {:?}", out_vec[0]);
    assert!(out_vec[0][2].abs() < 0.02, "got {:?}", out_vec[0]);
    assert!((out_vec[1][0] - 0.25).abs() < 0.02, "got {:?}", out_vec[1]);
    assert!((out_vec[1][1] - 0.25).abs() < 0.02, "got {:?}", out_vec[1]);

    // 执行材质 1：仅切换 MaterialHandle，无需重绑任何描述符集！
    harness.dispatch_and_wait(
        &pool,
        BindlessPushConstants {
            material_handle: mat_gb,
            material_stride_words: pool.material_slot_bytes() / 4,
            weights_buffer_handle: weights_buf,
            output_buffer_handle: output_buf,
        },
        2,
    );
    let out_bytes_2 = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO for mat_gb");
    let out_vec_2: &[[f32; 4]] = bytemuck::cast_slice(&out_bytes_2);
    // mix(green, blue, 0.75) = (0, 0.25, 0.75, 1) * tint(1, 0.8, 0.5, 1) = (0, 0.2, 0.375, 1)
    assert!(out_vec_2[0][0].abs() < 0.02, "got {:?}", out_vec_2[0]);
    assert!(
        (out_vec_2[0][1] - 0.2).abs() < 0.02,
        "got {:?}",
        out_vec_2[0]
    );
    assert!(
        (out_vec_2[0][2] - 0.375).abs() < 0.02,
        "got {:?}",
        out_vec_2[0]
    );

    // 清理初始测试资源并推进一代，验证延迟销毁与高频创建/销毁压力循环。
    pool.destroy_texture(red_tex).expect("retire red_tex");
    pool.destroy_texture(green_tex).expect("retire green_tex");
    pool.destroy_texture(blue_tex).expect("retire blue_tex");
    pool.destroy_sampler(sampler).expect("retire sampler");
    pool.destroy_storage_buffer(weights_buf)
        .expect("retire weights_buf");
    pool.destroy_storage_buffer(output_buf)
        .expect("retire output_buf");
    pool.destroy_material(mat_rg).expect("retire mat_rg");
    pool.destroy_material(mat_gb).expect("retire mat_gb");

    assert!(!pool.is_texture_valid(red_tex));
    assert!(!pool.is_material_valid(mat_rg));
    assert_eq!(pool.stats().total_live(), 0);
    assert_eq!(pool.stats().total_pending_retire(), 8);

    let initial_done = pool.current_generation();
    // 传入未来世代必须 Fail-Fast 报错，防止提前释放 GPU 在途资源。
    assert!(pool.reclaim(initial_done.next()).is_err());
    let _ = pool.advance_generation();
    let reclaimed_init = pool.reclaim(initial_done).expect("reclaim initial gen");
    assert_eq!(reclaimed_init.total(), 8);
    assert_eq!(pool.stats().total_pending_retire(), 0);

    // 高频创建/调度/延迟销毁 24 轮（模拟双缓冲滞后 1 帧回收），验证槽位安全复用与零验证层报错。
    let mut prev_submitted_gen: Option<FrameGeneration> = None;
    for round in 0_u32..24 {
        let frame_gen = pool.current_generation();
        let val = ((round * 11) % 255) as u8;
        let t0 = pool
            .upload_texture_rgba8(harness.command_pool, &solid_rgba8(val, 255 - val, 128, 255))
            .expect("round upload t0");
        let t1 = pool
            .upload_texture_rgba8(harness.command_pool, &solid_rgba8(255 - val, val, 64, 255))
            .expect("round upload t1");
        let s = pool
            .create_sampler(BindlessSamplerDesc::nearest_clamp())
            .expect("round sampler");
        let w = pool
            .create_storage_buffer_from_slice(&[[1.0_f32, 1.0, 1.0, 1.0]])
            .expect("round weights");
        let o = pool
            .create_storage_buffer(std::mem::size_of::<[f32; 4]>() as u64, None)
            .expect("round output");
        let m = pool
            .upload_material(&CustomStylizedMaterial {
                tex_a: t0,
                tex_b: t1,
                sampler: s,
                blend_factor: 0.5,
                tint: [1.0, 1.0, 1.0, 1.0],
            })
            .expect("round material");

        // 槽位持续复用，句柄号应始终远小于容量上限（不发生单调耗尽）。
        assert!(t0.raw() < 8, "texture slot not reused: {}", t0.raw());
        assert!(t1.raw() < 8, "texture slot not reused: {}", t1.raw());
        assert!(s.raw() < 4, "sampler slot not reused: {}", s.raw());
        assert!(w.raw() < 8, "buffer slot not reused: {}", w.raw());
        assert!(m.raw() < 4, "material slot not reused: {}", m.raw());

        harness.dispatch_and_wait(
            &pool,
            BindlessPushConstants {
                material_handle: m,
                material_stride_words: pool.material_slot_bytes() / 4,
                weights_buffer_handle: w,
                output_buffer_handle: o,
            },
            1,
        );

        let res_bytes = pool
            .read_storage_buffer(o, std::mem::size_of::<[f32; 4]>())
            .expect("read round output");
        let res: &[f32; 4] = bytemuck::from_bytes(&res_bytes);
        // mix(val/255, (255-val)/255, 0.5) 恒等于 0.5
        assert!((res[0] - 0.5).abs() < 0.02, "round {round} got {res:?}");
        assert!((res[1] - 0.5).abs() < 0.02, "round {round} got {res:?}");

        // 在当前帧退场本轮全部资源，但只回收上一帧的退场队列（验证滞后回收不会提前释放）。
        pool.destroy_texture(t0).expect("retire round t0");
        pool.destroy_texture(t1).expect("retire round t1");
        pool.destroy_sampler(s).expect("retire round s");
        pool.destroy_storage_buffer(w).expect("retire round w");
        pool.destroy_storage_buffer(o).expect("retire round o");
        pool.destroy_material(m).expect("retire round m");

        let _ = pool.advance_generation();
        if let Some(done_gen) = prev_submitted_gen {
            let reclaimed = pool.reclaim(done_gen).expect("reclaim round gen");
            assert_eq!(reclaimed.total(), 6);
        }
        prev_submitted_gen = Some(frame_gen);
    }

    if let Some(last_gen) = prev_submitted_gen {
        let reclaimed = pool.reclaim(last_gen).expect("reclaim final gen");
        assert_eq!(reclaimed.total(), 6);
    }
    assert_eq!(pool.stats().total_live(), 0);
    assert_eq!(pool.stats().total_pending_retire(), 0);

    // 显式销毁资源池并验证零显存残留，随后执行 vkDestroyDevice 级验证层泄漏终检。
    pool.destroy();
    let final_stats = pool.stats();
    assert_eq!(final_stats.total_live(), 0);
    assert_eq!(final_stats.total_pending_retire(), 0);
    assert_eq!(final_stats.vram_bytes, 0);
    drop(pool);

    harness.destroy_device_and_assert_clean();
}

/// 将 f32 转为 IEEE 754 binary16（用于测试 `R16G16_SFLOAT` / `R16G16B16A16_SFLOAT` 上传）。
fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits >> 13) & 0x03ff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

/// 创建 2x2、2-mip、6 面 `R16G16B16A16_SFLOAT` Cubemap（mip 0 与 mip 1 使用不同纯色以便校验 LOD 采样）。
fn create_test_cubemap_rgba16f(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    mip0_rgba: [f32; 4],
    mip1_rgba: [f32; 4],
) -> GpuImage {
    let gpu_img = GpuImage::new(
        ctx,
        ImageDesc {
            width: 2,
            height: 2,
            mip_levels: 2,
            array_layers: 6,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
            view_type: vk::ImageViewType::CUBE,
            flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create test cubemap GpuImage");

    let px_bytes = |rgba: [f32; 4]| -> [u8; 8] {
        let mut out = [0_u8; 8];
        for (i, c) in rgba.iter().enumerate() {
            out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16_bits(*c).to_le_bytes());
        }
        out
    };
    // mip 0: 6 faces * 2x2 * 8B = 192B; mip 1: 6 faces * 1x1 * 8B = 48B
    let p0 = px_bytes(mip0_rgba);
    let p1 = px_bytes(mip1_rgba);
    let mut staging_bytes = Vec::with_capacity(192 + 48);
    for _ in 0..(6 * 4) {
        staging_bytes.extend_from_slice(&p0);
    }
    let mip1_offset = staging_bytes.len() as u64;
    for _ in 0..6 {
        staging_bytes.extend_from_slice(&p1);
    }

    let mut staging = GpuBuffer::new(
        ctx,
        staging_bytes.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create cubemap staging buffer");
    staging
        .write_bytes(&ctx.device, &staging_bytes)
        .expect("write cubemap staging bytes");

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: gpu_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::NONE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                mip_levels: 2,
                array_layers: 6,
            },
        );
        let regions = [
            vk::BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 6,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: 2,
                    height: 2,
                    depth: 1,
                },
            },
            vk::BufferImageCopy {
                buffer_offset: mip1_offset,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                },
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: vk::Extent3D {
                    width: 1,
                    height: 1,
                    depth: 1,
                },
            },
        ];
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                gpu_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: gpu_img.image,
                aspect: vk::ImageAspectFlags::COLOR,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                mip_levels: 2,
                array_layers: 6,
            },
        );
        Ok(())
    })
    .expect("upload test cubemap");

    staging.destroy(&ctx.device);
    gpu_img
}

#[test]
fn bindless_e2e_cubemap_sampling_replace_and_two_phase_reclaim_with_validation_layer() {
    let config = BindlessPoolConfig {
        max_textures: 64,
        max_cubemaps: 16,
        max_samplers: 16,
        max_storage_buffers: 32,
        max_materials: 64,
        material_slot_bytes: 256,
    };
    let (harness, mut pool) = BindlessValidationHarness::new_with_shader(
        BINDLESS_CUBE_E2E_COMP_SPV,
        std::mem::size_of::<CubeSamplePushConstants>() as u32,
        |ctx| VulkanBindlessPool::new(ctx.clone(), config).expect("create VulkanBindlessPool"),
    );

    // 1) 测试多 mip R16G16_SFLOAT 与 R16G16B16A16_SFLOAT 2D 纹理上传（如 BRDF LUT / IBL 贴图）
    let mut rg16f_mip0 = Vec::with_capacity(2 * 2 * 4);
    for _ in 0..4 {
        rg16f_mip0.extend_from_slice(&f32_to_f16_bits(0.75).to_le_bytes());
        rg16f_mip0.extend_from_slice(&f32_to_f16_bits(0.25).to_le_bytes());
    }
    let mut rg16f_mip1 = Vec::with_capacity(4);
    rg16f_mip1.extend_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
    rg16f_mip1.extend_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
    let rg16f_tex = pool
        .upload_texture_2d(
            harness.command_pool,
            &BindlessTextureUploadDesc {
                width: 2,
                height: 2,
                format: vk::Format::R16G16_SFLOAT,
                mip_data: &[&rg16f_mip0, &rg16f_mip1],
            },
        )
        .expect("upload multi-mip R16G16_SFLOAT texture");
    assert!(pool.is_texture_valid(rg16f_tex));

    let mut rgba16f_mip0 = Vec::with_capacity(2 * 2 * 8);
    for _ in 0..4 {
        for c in [0.25_f32, 0.5, 0.75, 1.0] {
            rgba16f_mip0.extend_from_slice(&f32_to_f16_bits(c).to_le_bytes());
        }
    }
    let rgba16f_tex = pool
        .upload_texture_2d(
            harness.command_pool,
            &BindlessTextureUploadDesc {
                width: 2,
                height: 2,
                format: vk::Format::R16G16B16A16_SFLOAT,
                mip_data: &[&rgba16f_mip0],
            },
        )
        .expect("upload R16G16B16A16_SFLOAT texture");
    assert!(pool.is_texture_valid(rgba16f_tex));

    // 2) 测试带完整 LOD / 各向异性 / address_mode_w / mipmap_mode 的采样器创建（自动兼容 Lavapipe）
    let sampler = pool
        .create_sampler(BindlessSamplerDesc {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            min_lod: 0.0,
            max_lod: 8.0,
            max_anisotropy: Some(8.0),
        })
        .expect("create mipmapped sampler");

    let output_buf = pool
        .create_storage_buffer((std::mem::size_of::<[f32; 4]>() * 2) as u64, None)
        .expect("create output SSBO");

    // 3) 创建两个 2-mip Cubemap 并通过 register_external_cubemap 注册到 binding = 4
    let cube_a_img = create_test_cubemap_rgba16f(
        &harness.ctx,
        harness.command_pool,
        [1.0, 0.25, 0.0, 1.0],
        [0.0, 0.5, 1.0, 1.0],
    );
    let cube_b_img = create_test_cubemap_rgba16f(
        &harness.ctx,
        harness.command_pool,
        [0.25, 1.0, 0.5, 1.0],
        [0.75, 0.0, 0.75, 1.0],
    );

    let cube_a_handle = pool
        .register_external_cubemap(cube_a_img.view)
        .expect("register external cubemap A");
    assert!(pool.is_cubemap_valid(cube_a_handle));

    // 验证 Trait 契约支持 cubemap 有效性查询
    let check_trait: &dyn BindlessResourcePool = &pool;
    assert!(check_trait.is_cubemap_valid(cube_a_handle));

    // 采样 Cubemap A (LOD 0) 与 rg16f_tex (LOD 0)
    harness.dispatch_bytes_and_wait(
        &pool,
        bytemuck::bytes_of(&CubeSamplePushConstants {
            cubemap_handle: cube_a_handle,
            texture2d_handle: rg16f_tex,
            sampler_handle: sampler,
            output_buffer_handle: output_buf,
            dir: [1.0, 0.0, 0.0],
            lod: 0.0,
        }),
        2,
    );
    let out0_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO mip0");
    let out0: &[[f32; 4]] = bytemuck::cast_slice(&out0_bytes);
    assert!(
        (out0[0][0] - 1.0).abs() < 0.02,
        "cube A mip0 got {:?}",
        out0[0]
    );
    assert!(
        (out0[0][1] - 0.25).abs() < 0.02,
        "cube A mip0 got {:?}",
        out0[0]
    );
    assert!(out0[0][2].abs() < 0.02, "cube A mip0 got {:?}", out0[0]);
    assert!(
        (out0[1][0] - 0.75).abs() < 0.02,
        "rg16f mip0 got {:?}",
        out0[1]
    );
    assert!(
        (out0[1][1] - 0.25).abs() < 0.02,
        "rg16f mip0 got {:?}",
        out0[1]
    );

    // 采样 Cubemap A (LOD 1) 与 rg16f_tex (LOD 1)，验证多 mip 采样正确
    harness.dispatch_bytes_and_wait(
        &pool,
        bytemuck::bytes_of(&CubeSamplePushConstants {
            cubemap_handle: cube_a_handle,
            texture2d_handle: rg16f_tex,
            sampler_handle: sampler,
            output_buffer_handle: output_buf,
            dir: [0.0, 1.0, 0.0],
            lod: 1.0,
        }),
        2,
    );
    let out1_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO mip1");
    let out1: &[[f32; 4]] = bytemuck::cast_slice(&out1_bytes);
    assert!(out1[0][0].abs() < 0.02, "cube A mip1 got {:?}", out1[0]);
    assert!(
        (out1[0][1] - 0.5).abs() < 0.02,
        "cube A mip1 got {:?}",
        out1[0]
    );
    assert!(
        (out1[0][2] - 1.0).abs() < 0.02,
        "cube A mip1 got {:?}",
        out1[0]
    );
    assert!(
        (out1[1][0] - 0.5).abs() < 0.02,
        "rg16f mip1 got {:?}",
        out1[1]
    );
    assert!(
        (out1[1][1] - 1.0).abs() < 0.02,
        "rg16f mip1 got {:?}",
        out1[1]
    );

    // 4) 测试 replace_cubemap + defer_destroy_image 双段延迟回收（新槽位分配 + 旧槽位冷却）
    let gen0 = pool.current_generation();
    let cube_b_handle = pool
        .replace_cubemap(cube_a_handle, cube_b_img.view)
        .expect("replace cubemap A with B");
    assert!(!pool.is_cubemap_valid(cube_a_handle));
    assert!(pool.is_cubemap_valid(cube_b_handle));
    assert_ne!(
        cube_a_handle, cube_b_handle,
        "replace_cubemap must allocate a fresh slot while old slot cools down"
    );
    // 将旧 Cubemap 底层 GpuImage 挂载到同一 FrameGeneration 延迟销毁队列
    pool.defer_destroy_image(cube_a_img)
        .expect("defer destroy cube A image");

    // 立即使用新句柄采样 Cubemap B
    harness.dispatch_bytes_and_wait(
        &pool,
        bytemuck::bytes_of(&CubeSamplePushConstants {
            cubemap_handle: cube_b_handle,
            texture2d_handle: rgba16f_tex,
            sampler_handle: sampler,
            output_buffer_handle: output_buf,
            dir: [0.0, 0.0, -1.0],
            lod: 0.0,
        }),
        2,
    );
    let out_b_bytes = pool
        .read_storage_buffer(output_buf, std::mem::size_of::<[f32; 4]>() * 2)
        .expect("read output SSBO cube B");
    let out_b: &[[f32; 4]] = bytemuck::cast_slice(&out_b_bytes);
    assert!(
        (out_b[0][0] - 0.25).abs() < 0.02,
        "cube B got {:?}",
        out_b[0]
    );
    assert!(
        (out_b[0][1] - 1.0).abs() < 0.02,
        "cube B got {:?}",
        out_b[0]
    );
    assert!(
        (out_b[0][2] - 0.5).abs() < 0.02,
        "cube B got {:?}",
        out_b[0]
    );
    assert!(
        (out_b[1][0] - 0.25).abs() < 0.02,
        "rgba16f got {:?}",
        out_b[1]
    );
    assert!(
        (out_b[1][1] - 0.5).abs() < 0.02,
        "rgba16f got {:?}",
        out_b[1]
    );
    assert!(
        (out_b[1][2] - 0.75).abs() < 0.02,
        "rgba16f got {:?}",
        out_b[1]
    );

    // 推进世代并回收 gen0：同时回收旧 cubemap 槽位与延迟销毁的 cube_a_img
    let _ = pool.advance_generation();
    let reclaimed0 = pool.reclaim(gen0).expect("reclaim gen0");
    assert_eq!(reclaimed0.cubemaps_reclaimed, 1);
    assert_eq!(reclaimed0.deferred_resources_reclaimed, 1);

    // 5) 测试非拥有式 2D 纹理注册与注销 + unregister_cubemap 完整回收
    let ext_2d_img = GpuImage::new(
        &harness.ctx,
        ImageDesc {
            width: 2,
            height: 2,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create external 2D image");
    let ext_2d_handle = pool
        .register_external_texture_2d(ext_2d_img.view)
        .expect("register external 2D texture");
    assert!(pool.is_texture_valid(ext_2d_handle));

    let gen1 = pool.current_generation();
    pool.unregister_texture_2d(ext_2d_handle)
        .expect("unregister external 2D texture");
    pool.defer_destroy_image(ext_2d_img)
        .expect("defer destroy external 2D image");
    pool.unregister_cubemap(cube_b_handle)
        .expect("unregister cubemap B");
    pool.defer_destroy_image(cube_b_img)
        .expect("defer destroy cube B image");
    pool.destroy_texture(rg16f_tex).expect("retire rg16f_tex");
    pool.destroy_texture(rgba16f_tex)
        .expect("retire rgba16f_tex");
    pool.destroy_sampler(sampler).expect("retire sampler");
    pool.destroy_storage_buffer(output_buf)
        .expect("retire output_buf");

    let _ = pool.advance_generation();
    let reclaimed1 = pool.reclaim(gen1).expect("reclaim gen1");
    assert_eq!(reclaimed1.textures_reclaimed, 3);
    assert_eq!(reclaimed1.cubemaps_reclaimed, 1);
    assert_eq!(reclaimed1.samplers_reclaimed, 1);
    assert_eq!(reclaimed1.storage_buffers_reclaimed, 1);
    assert_eq!(reclaimed1.deferred_resources_reclaimed, 2);

    assert_eq!(pool.stats().total_live(), 0);
    assert_eq!(pool.stats().total_pending_retire(), 0);

    pool.destroy();
    drop(pool);
    harness.destroy_device_and_assert_clean();
}
