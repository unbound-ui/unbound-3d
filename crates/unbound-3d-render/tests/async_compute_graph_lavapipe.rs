use std::collections::BTreeMap;

use ash::vk;
use unbound_3d_render::contract::bindless::BindlessBufferHandle;
use unbound_3d_render::contract::pass_desc::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, LoadOp, PassDesc, PassKind, PassQueueHint,
    PassQueueHintOverride, PassResourceAccess, PassResourceBinding, StoreOp,
};
use unbound_3d_render::contract::strategy::StrategyFramePlan;
use unbound_3d_render::render_graph::aliasing::{
    DomainAliasingInput, MemoryAliasingInput, QueueDomain, TransientResourceKind,
    domain_from_memory_pool_key, memory_pool_key_for_cross_queue, memory_pool_key_for_domain,
    plan_transient_memory_aliasing_by_domain,
};
use unbound_3d_render::render_graph::{
    BufferResourceState, CompiledRenderGraph, CompiledSubmissionSegment, HistoryInitPlacement,
    PassExecutionStats, PassId, PendingHistoryInitSpec, PlannedQfotBarrier, QfotResourceKind,
    QfotRole, RenderGraphBuilder, RenderGraphExecutor, ResourceId, ResourceState,
    SegmentedSubmitConfig, plan_history_init_submission,
};
use unbound_3d_render::vk_helpers::{
    AsyncComputeCapabilities, AsyncComputeFallbackReason, AsyncComputeMode, GpuBuffer,
    resolve_async_compute_mode,
};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};

#[rustfmt::skip]
const ACCUMULATE_COMP_SPV: &[u32] = &[
    0x0723_0203, 0x0001_0600, 0x000d_000b, 0x0000_0054, 0x0000_0000, 0x0002_0011, 0x0000_0001, 0x0002_0011,
    0x0000_0032, 0x0006_000b, 0x0000_0001, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0x0000_0000, 0x0003_000e,
    0x0000_0000, 0x0000_0001, 0x0009_000f, 0x0000_0005, 0x0000_0004, 0x6e69_616d, 0x0000_0000, 0x0000_000d,
    0x0000_0016, 0x0000_0031, 0x0000_0036, 0x0006_0010, 0x0000_0004, 0x0000_0011, 0x0000_0008, 0x0000_0008,
    0x0000_0001, 0x0004_0047, 0x0000_000d, 0x0000_000b, 0x0000_001c, 0x0004_0047, 0x0000_0016, 0x0000_0022,
    0x0000_0000, 0x0004_0047, 0x0000_0016, 0x0000_0021, 0x0000_0002, 0x0003_0047, 0x0000_0016, 0x0000_0019,
    0x0004_0047, 0x0000_0031, 0x0000_0022, 0x0000_0000, 0x0004_0047, 0x0000_0031, 0x0000_0021, 0x0000_0000,
    0x0003_0047, 0x0000_0031, 0x0000_0018, 0x0004_0047, 0x0000_0036, 0x0000_0022, 0x0000_0000, 0x0004_0047,
    0x0000_0036, 0x0000_0021, 0x0000_0001, 0x0003_0047, 0x0000_0036, 0x0000_0018, 0x0002_0013, 0x0000_0002,
    0x0003_0021, 0x0000_0003, 0x0000_0002, 0x0004_0015, 0x0000_0006, 0x0000_0020, 0x0000_0001, 0x0004_0017,
    0x0000_0007, 0x0000_0006, 0x0000_0002, 0x0004_0015, 0x0000_000a, 0x0000_0020, 0x0000_0000, 0x0004_0017,
    0x0000_000b, 0x0000_000a, 0x0000_0003, 0x0004_0020, 0x0000_000c, 0x0000_0001, 0x0000_000b, 0x0004_003b,
    0x0000_000c, 0x0000_000d, 0x0000_0001, 0x0004_0017, 0x0000_000e, 0x0000_000a, 0x0000_0002, 0x0003_0016,
    0x0000_0013, 0x0000_0020, 0x0009_0019, 0x0000_0014, 0x0000_0013, 0x0000_0001, 0x0000_0000, 0x0000_0000,
    0x0000_0000, 0x0000_0002, 0x0000_0004, 0x0004_0020, 0x0000_0015, 0x0000_0000, 0x0000_0014, 0x0004_003b,
    0x0000_0015, 0x0000_0016, 0x0000_0000, 0x0002_0014, 0x0000_0019, 0x0004_002b, 0x0000_000a, 0x0000_001a,
    0x0000_0000, 0x0004_0017, 0x0000_002e, 0x0000_0013, 0x0000_0004, 0x0004_003b, 0x0000_0015, 0x0000_0031,
    0x0000_0000, 0x0004_003b, 0x0000_0015, 0x0000_0036, 0x0000_0000, 0x0004_002b, 0x0000_0013, 0x0000_003e,
    0x0000_0000, 0x0004_002b, 0x0000_0013, 0x0000_003f, 0x3f80_0000, 0x0007_002c, 0x0000_002e, 0x0000_0052,
    0x0000_003e, 0x0000_003e, 0x0000_003e, 0x0000_003e, 0x0007_002c, 0x0000_002e, 0x0000_0053, 0x0000_003f,
    0x0000_003f, 0x0000_003f, 0x0000_003f, 0x0005_0036, 0x0000_0002, 0x0000_0004, 0x0000_0000, 0x0000_0003,
    0x0002_00f8, 0x0000_0005, 0x0003_00f7, 0x0000_0048, 0x0000_0000, 0x0003_00fb, 0x0000_001a, 0x0000_0049,
    0x0002_00f8, 0x0000_0049, 0x0004_003d, 0x0000_000b, 0x0000_000f, 0x0000_000d, 0x0007_004f, 0x0000_000e,
    0x0000_0010, 0x0000_000f, 0x0000_000f, 0x0000_0000, 0x0000_0001, 0x0004_007c, 0x0000_0007, 0x0000_0011,
    0x0000_0010, 0x0004_003d, 0x0000_0014, 0x0000_0017, 0x0000_0016, 0x0004_0068, 0x0000_0007, 0x0000_0018,
    0x0000_0017, 0x0005_0051, 0x0000_0006, 0x0000_001d, 0x0000_0011, 0x0000_0000, 0x0005_0051, 0x0000_0006,
    0x0000_001f, 0x0000_0018, 0x0000_0000, 0x0005_00af, 0x0000_0019, 0x0000_0020, 0x0000_001d, 0x0000_001f,
    0x0004_00a8, 0x0000_0019, 0x0000_0021, 0x0000_0020, 0x0003_00f7, 0x0000_0023, 0x0000_0000, 0x0004_00fa,
    0x0000_0021, 0x0000_0022, 0x0000_0023, 0x0002_00f8, 0x0000_0022, 0x0005_0051, 0x0000_0006, 0x0000_0026,
    0x0000_0011, 0x0000_0001, 0x0005_0051, 0x0000_0006, 0x0000_0028, 0x0000_0018, 0x0000_0001, 0x0005_00af,
    0x0000_0019, 0x0000_0029, 0x0000_0026, 0x0000_0028, 0x0002_00f9, 0x0000_0023, 0x0002_00f8, 0x0000_0023,
    0x0007_00f5, 0x0000_0019, 0x0000_002a, 0x0000_0020, 0x0000_0049, 0x0000_0029, 0x0000_0022, 0x0003_00f7,
    0x0000_002c, 0x0000_0000, 0x0004_00fa, 0x0000_002a, 0x0000_002b, 0x0000_002c, 0x0002_00f8, 0x0000_002b,
    0x0002_00f9, 0x0000_0048, 0x0002_00f8, 0x0000_002c, 0x0004_003d, 0x0000_0014, 0x0000_0032, 0x0000_0031,
    0x0005_0062, 0x0000_002e, 0x0000_0034, 0x0000_0032, 0x0000_0011, 0x0004_003d, 0x0000_0014, 0x0000_0037,
    0x0000_0036, 0x0005_0062, 0x0000_002e, 0x0000_0039, 0x0000_0037, 0x0000_0011, 0x0005_0081, 0x0000_002e,
    0x0000_003d, 0x0000_0039, 0x0000_0034, 0x0008_000c, 0x0000_002e, 0x0000_0042, 0x0000_0001, 0x0000_002b,
    0x0000_003d, 0x0000_0052, 0x0000_0053, 0x0004_003d, 0x0000_0014, 0x0000_0043, 0x0000_0016, 0x0004_0063,
    0x0000_0043, 0x0000_0011, 0x0000_0042, 0x0002_00f9, 0x0000_0048, 0x0002_00f8, 0x0000_0048, 0x0001_00fd,
    0x0001_0038,
];

struct AccumulateComputeHelper {
    device: ash::Device,
    shader: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl AccumulateComputeHelper {
    fn new(device: &ash::Device) -> Self {
        let shader_info = vk::ShaderModuleCreateInfo::default().code(ACCUMULATE_COMP_SPV);
        // SAFETY: Valid SPIR-V compute shader module on a live Vulkan device.
        let shader = unsafe {
            device
                .create_shader_module(&shader_info, None)
                .expect("create compute shader module")
        };

        let bindings = [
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
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: Creating descriptor set layout on a live Vulkan device.
        let set_layout = unsafe {
            device
                .create_descriptor_set_layout(&set_layout_info, None)
                .expect("create descriptor set layout")
        };

        let layout_info =
            vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&set_layout));
        // SAFETY: Creating pipeline layout on a live Vulkan device.
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&layout_info, None)
                .expect("create compute pipeline layout")
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        // SAFETY: Creating compute pipeline with valid shader and layout.
        let pipeline = unsafe {
            device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&pipe_info),
                    None,
                )
                .expect("create compute pipeline")[0]
        };

        let pool_size = vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: 3,
        };
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(std::slice::from_ref(&pool_size));
        // SAFETY: Creating descriptor pool on a live Vulkan device.
        let pool = unsafe {
            device
                .create_descriptor_pool(&pool_info, None)
                .expect("create descriptor pool")
        };
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&set_layout));
        // SAFETY: Allocating descriptor set from valid pool and layout.
        let set = unsafe {
            device
                .allocate_descriptor_sets(&alloc_info)
                .expect("allocate descriptor set")[0]
        };

        Self {
            device: device.clone(),
            shader,
            set_layout,
            pipeline_layout,
            pipeline,
            pool,
            set,
        }
    }

    fn update_and_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        src_view: vk::ImageView,
        bias_view: vk::ImageView,
        dst_view: vk::ImageView,
        width: u32,
        height: u32,
    ) {
        let img0 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: src_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let img1 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: bias_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let img2 = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: dst_view,
            image_layout: vk::ImageLayout::GENERAL,
        };
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img0)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img1)),
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img2)),
        ];
        // SAFETY: Recording compute dispatch on a live command buffer with valid views in GENERAL layout.
        unsafe {
            self.device.update_descriptor_sets(&writes, &[]);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                std::slice::from_ref(&self.set),
                &[],
            );
            self.device
                .cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
        }
    }

    fn destroy(self) {
        // SAFETY: Caller ensures GPU work referencing these resources has completed.
        unsafe {
            self.device.destroy_descriptor_pool(self.pool, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_set_layout(self.set_layout, None);
            self.device.destroy_shader_module(self.shader, None);
        }
    }
}

fn full_discrete_caps() -> AsyncComputeCapabilities {
    AsyncComputeCapabilities {
        is_cpu_device: false,
        graphics_queue_family: 0,
        compute_queue_family: Some(2),
        dedicated_compute_family: true,
        compute_queue_count: 1,
        timeline_semaphore_feature: true,
        synchronization2_feature: true,
    }
}

#[test]
fn async_compute_capabilities_and_mode_resolution_matrix() {
    let discrete = full_discrete_caps();
    assert!(discrete.is_usable());
    assert!(discrete.has_dedicated_compute_family());
    assert!(discrete.has_timeline_semaphore());

    let active = resolve_async_compute_mode(discrete, true, true, Some(2));
    assert_eq!(active.active_mode, AsyncComputeMode::DedicatedAsyncCompute);
    assert!(active.async_compute_active);
    assert_eq!(active.fallback_reason, None);
    assert_eq!(active.active_compute_queue_family, 2);
    assert!(active.requires_qfot);

    let disabled = resolve_async_compute_mode(discrete, false, true, Some(2));
    assert_eq!(disabled.active_mode, AsyncComputeMode::SingleQueueFallback);
    assert!(!disabled.async_compute_active);
    assert_eq!(
        disabled.fallback_reason,
        Some(AsyncComputeFallbackReason::DisabledByRequest)
    );
    assert!(!disabled.requires_qfot);

    let mut cpu_caps = discrete;
    cpu_caps.is_cpu_device = true;
    assert!(!cpu_caps.is_usable());
    let cpu_diag = resolve_async_compute_mode(cpu_caps, true, true, Some(2));
    assert_eq!(
        cpu_diag.fallback_reason,
        Some(AsyncComputeFallbackReason::CpuDeviceForcedFallback)
    );
    assert!(!cpu_diag.requires_qfot);

    let mut no_sync2 = discrete;
    no_sync2.synchronization2_feature = false;
    assert_eq!(
        resolve_async_compute_mode(no_sync2, true, true, Some(2)).fallback_reason,
        Some(AsyncComputeFallbackReason::MissingSynchronization2Feature)
    );

    let mut no_timeline = discrete;
    no_timeline.timeline_semaphore_feature = false;
    assert_eq!(
        resolve_async_compute_mode(no_timeline, true, true, Some(2)).fallback_reason,
        Some(AsyncComputeFallbackReason::MissingTimelineSemaphoreFeature)
    );

    let mut no_family = discrete;
    no_family.dedicated_compute_family = false;
    no_family.compute_queue_family = None;
    assert_eq!(
        resolve_async_compute_mode(no_family, true, true, None).fallback_reason,
        Some(AsyncComputeFallbackReason::NoDedicatedComputeFamily)
    );

    assert_eq!(
        resolve_async_compute_mode(discrete, true, false, Some(2)).fallback_reason,
        Some(AsyncComputeFallbackReason::MissingComputeQueueHandle)
    );

    let same_family = resolve_async_compute_mode(discrete, true, true, Some(0));
    assert_eq!(
        same_family.fallback_reason,
        Some(AsyncComputeFallbackReason::SameQueueFamilyAsGraphics)
    );
    assert!(!same_family.requires_qfot);
}

#[test]
fn pass_queue_hint_serde_defaults_and_kind_resolution() {
    assert_eq!(PassQueueHint::default(), PassQueueHint::Auto);

    let decoded: PassQueueHintOverride =
        serde_json::from_str(r#"{"pass_name":"gtao"}"#).expect("deserialize default queue_hint");
    assert_eq!(decoded.pass_name, "gtao");
    assert_eq!(decoded.queue_hint, PassQueueHint::Auto);

    let explicit = PassQueueHintOverride {
        pass_name: "hi_z_cull".to_owned(),
        queue_hint: PassQueueHint::AsyncCompute,
    };
    let json = serde_json::to_string(&explicit).expect("serialize PassQueueHintOverride");
    let roundtrip: PassQueueHintOverride =
        serde_json::from_str(&json).expect("roundtrip PassQueueHintOverride");
    assert_eq!(roundtrip, explicit);

    assert_eq!(
        PassQueueHint::AsyncCompute.resolve_for_kind(PassKind::Compute),
        PassQueueHint::AsyncCompute
    );
    assert_eq!(
        PassQueueHint::AsyncCompute.resolve_for_kind(PassKind::Graphics),
        PassQueueHint::Graphics
    );
    assert_eq!(
        PassQueueHint::Auto.resolve_for_kind(PassKind::Compute),
        PassQueueHint::Auto
    );
    assert!(PassQueueHint::AsyncCompute.prefers_async_compute(PassKind::Compute));
    assert!(!PassQueueHint::AsyncCompute.prefers_async_compute(PassKind::Graphics));

    let pass = PassDesc {
        name: "compute_pass".to_owned(),
        kind: PassKind::Compute,
        accesses: Vec::new(),
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    };
    assert_eq!(pass.default_queue_hint(), PassQueueHint::Auto);
    assert_eq!(
        pass.resolve_queue_hint(PassQueueHint::AsyncCompute),
        PassQueueHint::AsyncCompute
    );
}

#[test]
fn render_graph_compiler_emits_segments_sync_points_and_paired_qfot_barriers() {
    let mut builder = RenderGraphBuilder::new();
    let img_g_to_c = builder.create_transient_image("scene_hdr", vk::ImageAspectFlags::COLOR);
    let img_c_to_g = builder.create_transient_image("async_ao", vk::ImageAspectFlags::COLOR);
    let img_final = builder.import_image(
        "final_out",
        vk::ImageAspectFlags::COLOR,
        ResourceState::Undefined,
    );
    let buf_shared = builder.import_bindless_buffer(
        "cluster_grid",
        BindlessBufferHandle::new(7),
        4096,
        BufferResourceState::Undefined,
    );

    let p_graphics_pre = builder
        .add_pass("g_depth_prepass")
        .queue_hint(PassQueueHint::Graphics)
        .write(img_g_to_c, ResourceState::ColorAttachmentWrite)
        .write_buffer(buf_shared, BufferResourceState::TransferDst)
        .build();

    let p_async_compute = builder
        .add_compute_pass("c_async_ao")
        .queue_hint(PassQueueHint::AsyncCompute)
        .read(img_g_to_c, ResourceState::ComputeShaderRead)
        .write(img_c_to_g, ResourceState::ComputeStorageWrite)
        .write_buffer(buf_shared, BufferResourceState::ComputeShaderReadWrite)
        .build();

    let p_graphics_post = builder
        .add_pass("g_composite")
        .queue_hint(PassQueueHint::Graphics)
        .read(img_c_to_g, ResourceState::FragmentShaderRead)
        .read_buffer(buf_shared, BufferResourceState::GraphicsShaderRead)
        .write(img_final, ResourceState::ColorAttachmentWrite)
        .side_effect()
        .build();

    let compiled = builder
        .compile()
        .expect("multi-domain graph compilation must succeed");

    assert_eq!(
        compiled.pass_queue_domain(p_graphics_pre),
        QueueDomain::Graphics
    );
    assert_eq!(
        compiled.pass_queue_domain(p_async_compute),
        QueueDomain::AsyncCompute
    );
    assert_eq!(
        compiled.pass_queue_domain(p_graphics_post),
        QueueDomain::Graphics
    );

    let segments = compiled.submission_segments();
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[0].domain, QueueDomain::Graphics);
    assert_eq!(segments[0].signal_value, 1);
    assert_eq!(segments[1].domain, QueueDomain::AsyncCompute);
    assert_eq!(segments[1].signal_value, 1);
    assert_eq!(segments[2].domain, QueueDomain::Graphics);
    assert_eq!(segments[2].signal_value, 2);

    let sync_points = compiled.cross_queue_sync_points();
    assert!(sync_points.len() >= 2);
    assert!(sync_points.iter().any(|sp| {
        sp.signal_domain == QueueDomain::Graphics
            && sp.wait_domain == QueueDomain::AsyncCompute
            && sp.signal_value == 1
    }));
    assert!(sync_points.iter().any(|sp| {
        sp.signal_domain == QueueDomain::AsyncCompute
            && sp.wait_domain == QueueDomain::Graphics
            && sp.signal_value == 1
    }));

    let qfot = compiled.qfot_barriers();
    let img_releases = qfot
        .iter()
        .filter(|b| matches!(b.kind, QfotResourceKind::Image { .. }) && b.role == QfotRole::Release)
        .count();
    let img_acquires = qfot
        .iter()
        .filter(|b| matches!(b.kind, QfotResourceKind::Image { .. }) && b.role == QfotRole::Acquire)
        .count();
    let buf_releases = qfot
        .iter()
        .filter(|b| {
            matches!(b.kind, QfotResourceKind::Buffer { .. }) && b.role == QfotRole::Release
        })
        .count();
    let buf_acquires = qfot
        .iter()
        .filter(|b| {
            matches!(b.kind, QfotResourceKind::Buffer { .. }) && b.role == QfotRole::Acquire
        })
        .count();
    assert_eq!(img_releases, 2);
    assert_eq!(img_acquires, 2);
    assert_eq!(buf_releases, 2);
    assert_eq!(buf_acquires, 2);

    let sample_img_rel = qfot
        .iter()
        .copied()
        .find(|b| matches!(b.kind, QfotResourceKind::Image { .. }) && b.role == QfotRole::Release)
        .expect("expected image QFOT release barrier");
    let sample_img_acq = qfot
        .iter()
        .copied()
        .find(|b| b.pair_id == sample_img_rel.pair_id && b.role == QfotRole::Acquire)
        .expect("expected paired image QFOT acquire barrier");

    let raw_vk_img = sample_img_acq
        .to_vk_image_barrier2(vk::Image::null(), 1, 1, 0, 2)
        .expect("image QFOT converts to ImageMemoryBarrier2");
    assert_eq!(raw_vk_img.src_queue_family_index, 0);
    assert_eq!(raw_vk_img.dst_queue_family_index, 2);

    let folded_img = PlannedQfotBarrier::fold_same_queue_image_barrier2(
        sample_img_rel,
        sample_img_acq,
        vk::Image::null(),
        1,
        1,
        true,
    )
    .expect("folded image QFOT barrier");
    assert_eq!(folded_img.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
    assert_eq!(folded_img.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);

    let sample_buf_rel = qfot
        .iter()
        .copied()
        .find(|b| matches!(b.kind, QfotResourceKind::Buffer { .. }) && b.role == QfotRole::Release)
        .expect("expected buffer QFOT release barrier");
    let sample_buf_acq = qfot
        .iter()
        .copied()
        .find(|b| b.pair_id == sample_buf_rel.pair_id && b.role == QfotRole::Acquire)
        .expect("expected paired buffer QFOT acquire barrier");

    let folded_buf = PlannedQfotBarrier::fold_same_queue_buffer_barrier2(
        sample_buf_rel,
        sample_buf_acq,
        vk::Buffer::null(),
        true,
    )
    .expect("folded buffer QFOT barrier");
    assert_eq!(folded_buf.src_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
    assert_eq!(folded_buf.dst_queue_family_index, vk::QUEUE_FAMILY_IGNORED);
}

#[test]
fn transient_aliasing_isolates_pools_by_queue_domain() {
    let base_key = 3_u32;
    let gfx_key = memory_pool_key_for_domain(base_key, QueueDomain::Graphics);
    let async_key = memory_pool_key_for_domain(base_key, QueueDomain::AsyncCompute);
    let xq_key = memory_pool_key_for_cross_queue(base_key);
    assert_ne!(gfx_key, async_key);
    assert_ne!(gfx_key, xq_key);
    assert_ne!(async_key, xq_key);
    assert_eq!(
        domain_from_memory_pool_key(gfx_key),
        Some(QueueDomain::Graphics)
    );
    assert_eq!(
        domain_from_memory_pool_key(async_key),
        Some(QueueDomain::AsyncCompute)
    );
    assert_eq!(domain_from_memory_pool_key(xq_key), None);

    let inputs = vec![
        DomainAliasingInput {
            input: MemoryAliasingInput {
                resource: ResourceId(0),
                name: "gfx_a".to_owned(),
                kind: TransientResourceKind::Image,
                first_pass: 0,
                last_pass: 0,
                size_bytes: 65_536,
                alignment_bytes: 65_536,
                memory_type_bits: 0x1,
                memory_pool_key: 0,
            },
            domain: QueueDomain::Graphics,
            is_cross_queue: false,
        },
        DomainAliasingInput {
            input: MemoryAliasingInput {
                resource: ResourceId(1),
                name: "async_b".to_owned(),
                kind: TransientResourceKind::Image,
                first_pass: 1,
                last_pass: 1,
                size_bytes: 65_536,
                alignment_bytes: 65_536,
                memory_type_bits: 0x1,
                memory_pool_key: 0,
            },
            domain: QueueDomain::AsyncCompute,
            is_cross_queue: false,
        },
        DomainAliasingInput {
            input: MemoryAliasingInput {
                resource: ResourceId(2),
                name: "gfx_c".to_owned(),
                kind: TransientResourceKind::Image,
                first_pass: 2,
                last_pass: 2,
                size_bytes: 65_536,
                alignment_bytes: 65_536,
                memory_type_bits: 0x1,
                memory_pool_key: 0,
            },
            domain: QueueDomain::Graphics,
            is_cross_queue: false,
        },
    ];

    let plan = plan_transient_memory_aliasing_by_domain(&inputs);
    let a0 = plan
        .allocation_of(ResourceId(0))
        .expect("gfx res 0 allocated");
    let a1 = plan
        .allocation_of(ResourceId(1))
        .expect("async res 1 allocated");
    let a2 = plan
        .allocation_of(ResourceId(2))
        .expect("gfx res 2 allocated");

    assert_ne!(a0.heap_id, a1.heap_id);
    assert_eq!(a0.heap_id, a2.heap_id);
    assert_eq!(a0.offset_bytes, a2.offset_bytes);
}

fn make_rgba8_transient(name: &str, usage: CanvasUsage) -> CanvasDesc {
    CanvasDesc {
        name: name.to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        dimension: CanvasDimension::D2,
        extent: CanvasExtent::default(),
        mip_levels: 1,
        msaa_samples: 1,
        lifetime: CanvasLifetime::Transient,
        usage,
    }
}

fn build_async_compute_strategy_plan() -> (StrategyFramePlan, CanvasId, CanvasId, CanvasId) {
    let src_id = CanvasId::new(0);
    let bias_id = CanvasId::new(1);
    let out_id = CanvasId::new(2);

    let canvases = vec![
        make_rgba8_transient(
            "g_src",
            CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE,
        ),
        make_rgba8_transient(
            "g_bias",
            CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::STORAGE,
        ),
        make_rgba8_transient(
            "c_accum_out",
            CanvasUsage::STORAGE | CanvasUsage::TRANSFER_SRC,
        ),
    ];

    let p_seed = PassDesc {
        name: "g_seed_inputs".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![
            PassResourceBinding::new(src_id, PassResourceAccess::ColorAttachmentWrite),
            PassResourceBinding::new(bias_id, PassResourceAccess::ColorAttachmentWrite),
        ],
        buffer_accesses: Vec::new(),
        color_attachments: vec![
            ColorAttachmentDesc {
                canvas: src_id,
                load_op: LoadOp::Clear([0.25, 0.50, 0.75, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
            ColorAttachmentDesc {
                canvas: bias_id,
                load_op: LoadOp::Clear([0.25, 0.25, 0.0, 0.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            },
        ],
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    };

    let p_async = PassDesc {
        name: "c_async_accumulate".to_owned(),
        kind: PassKind::Compute,
        accesses: vec![
            PassResourceBinding::new(src_id, PassResourceAccess::StorageRead),
            PassResourceBinding::new(bias_id, PassResourceAccess::StorageRead),
            PassResourceBinding::new(out_id, PassResourceAccess::StorageWrite),
        ],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    };

    let p_readback = PassDesc {
        name: "g_copy_readback".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding::new(
            out_id,
            PassResourceAccess::TransferSrc,
        )],
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    };

    let plan = StrategyFramePlan {
        canvases,
        passes: vec![p_seed, p_async, p_readback],
        pipelines: Vec::new(),
        output_canvas: out_id,
        pass_queue_hints: BTreeMap::new(),
    };
    (plan, src_id, bias_id, out_id)
}

#[test]
fn lavapipe_vvl_sync2_async_compute_single_queue_fallback_and_timeline_segments() {
    let cfg = VvlHarnessConfig::new("r7_w1b_async_compute_lavapipe").with_timeline_semaphore(true);
    let Some(harness) = VvlLavapipeHarness::try_new(cfg) else {
        return;
    };

    let ctx = harness.device_context();
    assert!(ctx.timeline_semaphore_enabled);

    let diag = ctx.resolve_async_compute_mode(true);
    if ctx.async_compute_caps.is_cpu_device {
        assert_eq!(diag.active_mode, AsyncComputeMode::SingleQueueFallback);
        assert!(!diag.async_compute_active);
        assert_eq!(
            diag.fallback_reason,
            Some(AsyncComputeFallbackReason::CpuDeviceForcedFallback)
        );
        assert!(!diag.requires_qfot);
    }

    let width = 16_u32;
    let height = 16_u32;
    let pixel_bytes = (width * height * 4) as u64;
    let mut readback_buf = GpuBuffer::new(
        ctx,
        pixel_bytes,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create readback buffer");

    let compute_helper = AccumulateComputeHelper::new(&ctx.device);
    let (plan, src_id, bias_id, out_id) = build_async_compute_strategy_plan();

    let mut hints = BTreeMap::new();
    hints.insert("c_async_accumulate".to_owned(), PassQueueHint::AsyncCompute);
    let compiled_preview = CompiledRenderGraph::from_strategy_plan_with_queue_hints(
        &plan,
        width,
        height,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &hints,
    )
    .expect("compile strategy plan with async compute hint");
    assert_eq!(compiled_preview.submission_segments().len(), 3);
    assert!(compiled_preview.cross_queue_sync_points().len() >= 2);

    let mut executor = RenderGraphExecutor::new(ctx.clone());
    executor.set_pass_queue_hint("c_async_accumulate", PassQueueHint::AsyncCompute);

    let cmd_pool = harness.command_pool();
    let mut run_and_verify = |config: SegmentedSubmitConfig| {
        let report = executor
            .execute_plan_segmented(
                cmd_pool,
                None,
                &plan,
                width,
                height,
                &[],
                &BTreeMap::new(),
                &[],
                config,
                |pass_ctx| {
                    match pass_ctx.pass_name {
                        "g_seed_inputs" => {}
                        "c_async_accumulate" => {
                            let src = pass_ctx.canvas(src_id).expect("src canvas");
                            let bias = pass_ctx.canvas(bias_id).expect("bias canvas");
                            let dst = pass_ctx.canvas(out_id).expect("out canvas");
                            compute_helper.update_and_dispatch(
                                pass_ctx.cmd,
                                src.view,
                                bias.view,
                                dst.view,
                                width,
                                height,
                            );
                        }
                        "g_copy_readback" => {
                            let out = pass_ctx.canvas(out_id).expect("out canvas");
                            let region = vk::BufferImageCopy::default()
                                .buffer_offset(0)
                                .buffer_row_length(0)
                                .buffer_image_height(0)
                                .image_subresource(vk::ImageSubresourceLayers {
                                    aspect_mask: vk::ImageAspectFlags::COLOR,
                                    mip_level: 0,
                                    base_array_layer: 0,
                                    layer_count: 1,
                                })
                                .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                                .image_extent(vk::Extent3D {
                                    width,
                                    height,
                                    depth: 1,
                                });
                            // SAFETY: Recording copy from TRANSFER_SRC_OPTIMAL image to readback buffer.
                            unsafe {
                                pass_ctx.device.cmd_copy_image_to_buffer(
                                    pass_ctx.cmd,
                                    out.image,
                                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                                    readback_buf.buffer,
                                    std::slice::from_ref(&region),
                                );
                            }
                        }
                        other => panic!("unexpected pass {other}"),
                    }
                    Ok(PassExecutionStats::default())
                },
            )
            .expect("execute_plan_segmented must succeed");

        let bytes = readback_buf
            .read_bytes(&ctx.device, pixel_bytes as usize)
            .expect("readback pixels");
        for chunk in bytes.as_chunks::<4>().0 {
            assert!(
                (chunk[0] as i32 - 128).abs() <= 2,
                "unexpected R channel: {:?}",
                chunk
            );
            assert!(
                (chunk[1] as i32 - 191).abs() <= 2,
                "unexpected G channel: {:?}",
                chunk
            );
            assert!(
                (chunk[2] as i32 - 191).abs() <= 2,
                "unexpected B channel: {:?}",
                chunk
            );
            assert_eq!(chunk[3], 255, "unexpected A channel: {:?}", chunk);
        }
        report
    };

    let fallback_report = run_and_verify(SegmentedSubmitConfig {
        enable_async_compute: true,
        force_same_queue_timeline_segments: false,
    });
    harness.assert_zero_vvl_errors("async compute graceful single-queue fallback");
    if ctx.async_compute_caps.is_cpu_device {
        assert!(
            !fallback_report
                .async_compute_diagnostics
                .async_compute_active
        );
        assert_eq!(fallback_report.submitted_segment_count, 1);
        assert!(!fallback_report.used_timeline_semaphore);
        assert!(fallback_report.folded_same_queue_barriers >= 2);
    }

    let segmented_report = run_and_verify(SegmentedSubmitConfig {
        enable_async_compute: true,
        force_same_queue_timeline_segments: true,
    });
    harness.assert_zero_vvl_errors("same-queue timeline semaphore segmented submission");
    assert_eq!(segmented_report.submitted_segment_count, 3);
    assert!(segmented_report.used_timeline_semaphore);
    assert!(segmented_report.cross_queue_sync_count >= 2);
    assert!(segmented_report.final_graphics_timeline_value >= 2);
    assert!(segmented_report.final_compute_timeline_value >= 1);
    if !segmented_report.async_compute_diagnostics.requires_qfot {
        assert!(segmented_report.folded_same_queue_barriers >= 2);
    }

    executor.destroy();
    compute_helper.destroy();
    readback_buf.destroy(&ctx.device);

    let (errors, _warnings) = harness.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}

#[test]
fn history_init_planner_never_records_into_async_compute_segment() {
    let seg_async_0 = CompiledSubmissionSegment {
        segment_index: 0,
        domain: QueueDomain::AsyncCompute,
        passes: vec![PassId(0)],
        signal_value: 1,
        wait_sync_ids: Vec::new(),
        signal_sync_ids: vec![0],
    };
    let seg_gfx_1 = CompiledSubmissionSegment {
        segment_index: 1,
        domain: QueueDomain::Graphics,
        passes: vec![PassId(1)],
        signal_value: 1,
        wait_sync_ids: vec![0],
        signal_sync_ids: Vec::new(),
    };
    let segments = [seg_async_0.clone(), seg_gfx_1.clone()];

    let inits_consumed_by_seg0 = vec![
        PendingHistoryInitSpec {
            name: "hist_depth".to_owned(),
            resource: ResourceId(10),
            first_consumer_segment: 0,
            first_consumer_pass: PassId(0),
            first_consumer_domain: QueueDomain::AsyncCompute,
            target_state: ResourceState::ComputeShaderRead,
        },
        PendingHistoryInitSpec {
            name: "hist_color".to_owned(),
            resource: ResourceId(11),
            first_consumer_segment: 0,
            first_consumer_pass: PassId(0),
            first_consumer_domain: QueueDomain::AsyncCompute,
            target_state: ResourceState::ComputeShaderRead,
        },
    ];

    let dedicated_plan =
        plan_history_init_submission(&segments, &inits_consumed_by_seg0, true, 0, 2);
    assert_eq!(
        dedicated_plan.placement,
        HistoryInitPlacement::DedicatedGraphicsPreSubmit
    );
    assert_eq!(dedicated_plan.graphics_timeline_offset, 1);
    assert_eq!(
        dedicated_plan.extra_waits.get(&0),
        Some(&(1, vk::PipelineStageFlags2::COMPUTE_SHADER))
    );
    assert_eq!(dedicated_plan.qfot_transfers.len(), 2);
    for transfer in &dedicated_plan.qfot_transfers {
        assert_eq!(transfer.src_qf, 0);
        assert_eq!(transfer.dst_qf, 2);
        assert_eq!(transfer.first_consumer_pass, PassId(0));
        assert_eq!(transfer.target_state, ResourceState::ComputeShaderRead);
    }

    let same_queue_plan =
        plan_history_init_submission(&segments, &inits_consumed_by_seg0, false, 0, 0);
    assert_eq!(
        same_queue_plan.placement,
        HistoryInitPlacement::DedicatedGraphicsPreSubmit
    );
    assert_eq!(same_queue_plan.graphics_timeline_offset, 1);
    assert_eq!(
        same_queue_plan.extra_waits.get(&0),
        Some(&(1, vk::PipelineStageFlags2::COMPUTE_SHADER))
    );
    assert!(same_queue_plan.qfot_transfers.is_empty());

    let inits_consumed_by_gfx1 = vec![
        PendingHistoryInitSpec {
            name: "hist_depth".to_owned(),
            resource: ResourceId(10),
            first_consumer_segment: 1,
            first_consumer_pass: PassId(1),
            first_consumer_domain: QueueDomain::Graphics,
            target_state: ResourceState::FragmentShaderRead,
        },
        PendingHistoryInitSpec {
            name: "hist_color".to_owned(),
            resource: ResourceId(11),
            first_consumer_segment: 1,
            first_consumer_pass: PassId(1),
            first_consumer_domain: QueueDomain::Graphics,
            target_state: ResourceState::FragmentShaderRead,
        },
    ];
    let deferred_to_gfx1 =
        plan_history_init_submission(&segments, &inits_consumed_by_gfx1, true, 0, 2);
    assert_eq!(
        deferred_to_gfx1.placement,
        HistoryInitPlacement::BeforeGraphicsSegment(1)
    );
    assert_eq!(deferred_to_gfx1.graphics_timeline_offset, 0);
    assert!(deferred_to_gfx1.extra_waits.is_empty());
    assert!(deferred_to_gfx1.qfot_transfers.is_empty());

    let gfx_first_segments = [
        CompiledSubmissionSegment {
            segment_index: 0,
            domain: QueueDomain::Graphics,
            passes: vec![PassId(0)],
            signal_value: 1,
            wait_sync_ids: Vec::new(),
            signal_sync_ids: Vec::new(),
        },
        CompiledSubmissionSegment {
            segment_index: 1,
            domain: QueueDomain::AsyncCompute,
            passes: vec![PassId(1)],
            signal_value: 1,
            wait_sync_ids: Vec::new(),
            signal_sync_ids: Vec::new(),
        },
    ];
    let inits_gfx0_to_async1 = vec![PendingHistoryInitSpec {
        name: "hist_depth".to_owned(),
        resource: ResourceId(10),
        first_consumer_segment: 1,
        first_consumer_pass: PassId(1),
        first_consumer_domain: QueueDomain::AsyncCompute,
        target_state: ResourceState::ComputeShaderRead,
    }];
    let gfx0_to_async1 =
        plan_history_init_submission(&gfx_first_segments, &inits_gfx0_to_async1, true, 0, 2);
    assert_eq!(
        gfx0_to_async1.placement,
        HistoryInitPlacement::BeforeGraphicsSegment(0)
    );
    assert_eq!(gfx0_to_async1.graphics_timeline_offset, 0);
    assert_eq!(
        gfx0_to_async1.extra_waits.get(&1),
        Some(&(1, vk::PipelineStageFlags2::COMPUTE_SHADER))
    );
    assert_eq!(gfx0_to_async1.qfot_transfers.len(), 1);
    assert_eq!(gfx0_to_async1.qfot_transfers[0].src_qf, 0);
    assert_eq!(gfx0_to_async1.qfot_transfers[0].dst_qf, 2);

    let async_only_segments = [seg_async_0];
    let async_only_plan = plan_history_init_submission(
        &async_only_segments,
        &inits_consumed_by_seg0[..1],
        true,
        0,
        2,
    );
    assert_eq!(
        async_only_plan.placement,
        HistoryInitPlacement::DedicatedGraphicsPreSubmit
    );
    assert_eq!(async_only_plan.graphics_timeline_offset, 1);
    assert_eq!(
        async_only_plan.extra_waits.get(&0),
        Some(&(1, vk::PipelineStageFlags2::COMPUTE_SHADER))
    );
    assert_eq!(async_only_plan.qfot_transfers.len(), 1);
}

fn build_async_first_with_history_plan(
    async_reads_history: bool,
) -> (StrategyFramePlan, CanvasId, CanvasId, CanvasId) {
    let hist_depth_id = CanvasId::new(0);
    let hist_color_id = CanvasId::new(1);
    let async_out_id = CanvasId::new(2);

    let canvases = vec![
        CanvasDesc {
            name: "hist_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::default(),
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        },
        CanvasDesc {
            name: "hist_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::default(),
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        },
        make_rgba8_transient(
            "async_out",
            CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
        ),
    ];

    let mut async_accesses = vec![PassResourceBinding::new(
        async_out_id,
        PassResourceAccess::TransferDst,
    )];
    let mut gfx_accesses = vec![
        PassResourceBinding::new(async_out_id, PassResourceAccess::SampledRead),
        PassResourceBinding::new(hist_depth_id, PassResourceAccess::DepthStencilWrite),
        PassResourceBinding::new(hist_color_id, PassResourceAccess::ColorAttachmentWrite),
    ];
    if async_reads_history {
        async_accesses.push(PassResourceBinding::new(
            hist_depth_id,
            PassResourceAccess::HistoryPreviousRead,
        ));
        async_accesses.push(PassResourceBinding::new(
            hist_color_id,
            PassResourceAccess::HistoryPreviousRead,
        ));
    } else {
        gfx_accesses.push(PassResourceBinding::new(
            hist_depth_id,
            PassResourceAccess::HistoryPreviousRead,
        ));
        gfx_accesses.push(PassResourceBinding::new(
            hist_color_id,
            PassResourceAccess::HistoryPreviousRead,
        ));
    }

    let p_async = PassDesc {
        name: "c_async_first".to_owned(),
        kind: PassKind::Compute,
        accesses: async_accesses,
        buffer_accesses: Vec::new(),
        color_attachments: Vec::new(),
        depth_stencil_attachment: None,
        side_effect: false,
        capture_output: false,
        commands: Vec::new(),
    };

    let p_graphics = PassDesc {
        name: "g_update_history".to_owned(),
        kind: PassKind::Graphics,
        accesses: gfx_accesses,
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: hist_color_id,
            load_op: LoadOp::Clear([0.5, 0.25, 0.75, 1.0]),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
            canvas: hist_depth_id,
            depth_load_op: LoadOp::Clear(1.0),
            depth_store_op: StoreOp::Store,
            stencil_load_op: LoadOp::DontCare,
            stencil_store_op: StoreOp::DontCare,
            read_only: false,
        }),
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    };

    let plan = StrategyFramePlan {
        canvases,
        passes: vec![p_async, p_graphics],
        pipelines: Vec::new(),
        output_canvas: hist_color_id,
        pass_queue_hints: BTreeMap::new(),
    };
    (plan, hist_depth_id, hist_color_id, async_out_id)
}

#[test]
fn lavapipe_vvl_sync2_async_compute_first_segment_with_depth_and_color_history_init() {
    let cfg =
        VvlHarnessConfig::new("r8_fix2_async_first_history_init").with_timeline_semaphore(true);
    let Some(harness) = VvlLavapipeHarness::try_new(cfg) else {
        return;
    };

    let ctx = harness.device_context();
    assert!(ctx.timeline_semaphore_enabled);
    let cmd_pool = harness.command_pool();
    let width = 16_u32;
    let height = 16_u32;

    let (plan_async_reads, hist_depth_id, hist_color_id, async_out_id) =
        build_async_first_with_history_plan(true);

    let mut hints = BTreeMap::new();
    hints.insert("c_async_first".to_owned(), PassQueueHint::AsyncCompute);
    let mut initial_hist = BTreeMap::new();
    initial_hist.insert("hist_depth".to_owned(), ResourceState::TransferDst);
    initial_hist.insert("hist_color".to_owned(), ResourceState::TransferDst);
    let compiled_preview = CompiledRenderGraph::from_strategy_plan_with_queue_hints(
        &plan_async_reads,
        width,
        height,
        &initial_hist,
        &BTreeMap::new(),
        &hints,
    )
    .expect("compile async-first history plan");
    assert_eq!(compiled_preview.submission_segments().len(), 2);
    assert_eq!(
        compiled_preview.submission_segments()[0].domain,
        QueueDomain::AsyncCompute
    );
    assert_eq!(
        compiled_preview.submission_segments()[1].domain,
        QueueDomain::Graphics
    );

    let mut executor = RenderGraphExecutor::new(ctx.clone());
    executor.set_pass_queue_hint("c_async_first", PassQueueHint::AsyncCompute);

    let seg_cfg = SegmentedSubmitConfig {
        enable_async_compute: true,
        force_same_queue_timeline_segments: true,
    };

    let frame1 = executor
        .execute_plan_segmented(
            cmd_pool,
            None,
            &plan_async_reads,
            width,
            height,
            &[],
            &BTreeMap::new(),
            &[],
            seg_cfg,
            |pass_ctx| {
                if pass_ctx.pass_name == "c_async_first" {
                    assert!(pass_ctx.history_previous(hist_depth_id).is_some());
                    assert!(pass_ctx.history_previous(hist_color_id).is_some());
                    let out = pass_ctx.canvas(async_out_id).expect("async_out canvas");
                    let clear_val = vk::ClearColorValue {
                        float32: [0.1, 0.2, 0.3, 1.0],
                    };
                    let range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    // SAFETY: Clearing transient color image in TRANSFER_DST_OPTIMAL layout.
                    unsafe {
                        pass_ctx.device.cmd_clear_color_image(
                            pass_ctx.cmd,
                            out.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear_val,
                            std::slice::from_ref(&range),
                        );
                    }
                }
                Ok(PassExecutionStats::default())
            },
        )
        .expect("frame 1 async-first with depth+color history init must succeed");
    harness.assert_zero_vvl_errors("frame 1 async-first depth+color history pre-init");
    assert!(frame1.used_timeline_semaphore);
    assert_eq!(frame1.submitted_segment_count, 3);
    assert_eq!(frame1.final_graphics_timeline_value, 2);
    assert_eq!(frame1.final_compute_timeline_value, 1);
    assert!(frame1.cross_queue_sync_count >= 2);

    let frame2 = executor
        .execute_plan_segmented(
            cmd_pool,
            None,
            &plan_async_reads,
            width,
            height,
            &[],
            &BTreeMap::new(),
            &[],
            seg_cfg,
            |pass_ctx| {
                if pass_ctx.pass_name == "c_async_first" {
                    let out = pass_ctx.canvas(async_out_id).expect("async_out canvas");
                    let clear_val = vk::ClearColorValue {
                        float32: [0.2, 0.3, 0.4, 1.0],
                    };
                    let range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    // SAFETY: Clearing transient color image in TRANSFER_DST_OPTIMAL layout.
                    unsafe {
                        pass_ctx.device.cmd_clear_color_image(
                            pass_ctx.cmd,
                            out.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear_val,
                            std::slice::from_ref(&range),
                        );
                    }
                }
                Ok(PassExecutionStats::default())
            },
        )
        .expect("frame 2 steady-state history reuse must succeed");
    harness.assert_zero_vvl_errors("frame 2 steady-state async-first history reuse");
    assert!(frame2.used_timeline_semaphore);
    assert_eq!(frame2.submitted_segment_count, 2);
    assert_eq!(frame2.final_graphics_timeline_value, 1);
    assert_eq!(frame2.final_compute_timeline_value, 1);
    executor.destroy();

    let (plan_gfx_reads, _, _, async_out_id_b) = build_async_first_with_history_plan(false);
    let mut executor_b = RenderGraphExecutor::new(ctx.clone());
    executor_b.set_pass_queue_hint("c_async_first", PassQueueHint::AsyncCompute);
    let deferred_report = executor_b
        .execute_plan_segmented(
            cmd_pool,
            None,
            &plan_gfx_reads,
            width,
            height,
            &[],
            &BTreeMap::new(),
            &[],
            seg_cfg,
            |pass_ctx| {
                if pass_ctx.pass_name == "c_async_first" {
                    let out = pass_ctx.canvas(async_out_id_b).expect("async_out canvas");
                    let clear_val = vk::ClearColorValue {
                        float32: [0.4, 0.5, 0.6, 1.0],
                    };
                    let range = vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    // SAFETY: Clearing transient color image in TRANSFER_DST_OPTIMAL layout.
                    unsafe {
                        pass_ctx.device.cmd_clear_color_image(
                            pass_ctx.cmd,
                            out.image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &clear_val,
                            std::slice::from_ref(&range),
                        );
                    }
                }
                Ok(PassExecutionStats::default())
            },
        )
        .expect("deferred history init to first graphics segment must succeed");
    harness.assert_zero_vvl_errors("deferred history init to first graphics segment");
    assert!(deferred_report.used_timeline_semaphore);
    assert_eq!(deferred_report.submitted_segment_count, 2);
    assert_eq!(deferred_report.final_graphics_timeline_value, 1);
    assert_eq!(deferred_report.final_compute_timeline_value, 1);
    executor_b.destroy();

    let (errors, _warnings) = harness.destroy_device_and_assert_clean();
    assert_eq!(errors, 0);
}
