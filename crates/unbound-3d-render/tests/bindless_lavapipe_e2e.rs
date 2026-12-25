//! 单轨 Vulkan 1.3 Bindless 资源池与安全延迟销毁 Lavapipe 端到端集成测试。
//!
//! 验证覆盖：
//! 1. `HeadlessRenderer` 在 Mesa Lavapipe 软光栅下强制启用 Vulkan 1.3 Descriptor Indexing；
//! 2. 单次着色器执行通过 Bindless 句柄动态索引多张贴图、采样器、自定义 SSBO 与通用材质 SSBO；
//! 3. 高频创建/使用/延迟销毁循环在 `VK_LAYER_KHRONOS_validation`（可用时）下零验证层错误且零显存/槽位泄漏。

use std::ffi::{CStr, c_void};
use std::sync::Mutex;

use ash::vk;
use bytemuck::{Pod, Zeroable};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, BindlessResourcePool, BindlessSamplerDesc,
    BindlessSamplerHandle, BindlessTextureHandle, DeviceContext, FrameGeneration, HeadlessRenderer,
    MaterialHandle, TextureRgba8, VulkanBindlessPool, query_bindless_support,
    required_bindless_vulkan12_features, validate_bindless_vulkan12_features,
};

const BINDLESS_E2E_COMP_SPV: &[u8] = include_bytes!("shaders/bindless_e2e.comp.spv");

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

        let words: Vec<u32> = BINDLESS_E2E_COMP_SPV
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
            size: std::mem::size_of::<BindlessPushConstants>() as u32,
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
                bytemuck::bytes_of(&pc),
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
    let renderer = HeadlessRenderer::new().expect("create HeadlessRenderer with Bindless");
    let ctx = renderer.device_context();
    assert!(
        ctx.bindless_caps.supported,
        "HeadlessRenderer must enforce Vulkan 1.3 Bindless Descriptor Indexing"
    );
    assert!(ctx.bindless_caps.effective_max_textures() >= 1024);
    assert!(ctx.bindless_caps.effective_max_storage_buffers() >= 64);

    // 验证通过 HeadlessRenderer 的 DeviceContext 可直接实例化标准 Bindless 资源池。
    let mut pool = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool from HeadlessRenderer context");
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
