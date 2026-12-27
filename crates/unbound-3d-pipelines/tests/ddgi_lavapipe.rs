use core::mem::size_of;

use ash::vk;
use unbound_3d_core::CameraState;
use unbound_3d_pipelines::passes::ddgi::{
    DDGI_PROBE_STATE_ACTIVE, DdgiCascadeConfig, DdgiPassConfig, DdgiProbeMetadata,
    DdgiProbeRelocationConfig, DdgiRelocatePushConstants,
};
use unbound_3d_pipelines::strategy::{DefaultPbrConfig, DefaultPbrStrategy, R5DdgiRuntime};
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::vk_helpers::{GpuBuffer, submit_one_time};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessPoolConfig, CanvasFormat, PassCommand, RenderStrategy,
    ShaderPipelineDesc, StrategyFrameInput, VulkanBindlessPool,
};

fn sample_frame_input() -> StrategyFrameInput {
    let camera = CameraState {
        position: [0.0, 1.5, 4.0],
        target: [0.0, 0.5, 0.0],
        near: 0.1,
        far: 120.0,
        ..CameraState::default()
    };
    let mut input = StrategyFrameInput::new(320, 180);
    input.output_format = CanvasFormat::Rgba8Unorm;
    input.camera = camera;
    input.viewport_role = ViewportRole::Primary;
    input.frame_index = 0;
    input.history_valid = false;
    input
}

fn build_strategy_with_relocation(relocation: DdgiProbeRelocationConfig) -> DefaultPbrStrategy {
    let mut strategy = DefaultPbrStrategy::with_config(DefaultPbrConfig::default());
    let mut cascade = DdgiCascadeConfig::standard_preset();
    cascade.probe_counts = [4, 4, 4];
    cascade.rays_per_probe = 16;
    strategy
        .set_r5_ddgi(
            Some(DdgiPassConfig {
                enabled: true,
                cascades: vec![cascade],
            }),
            Some(R5DdgiRuntime {
                cascade_idx: 0,
                probe_meta_buf: BindlessBufferHandle::new(40),
                ray_payload_buf: BindlessBufferHandle::new(41),
                active_list_buf: BindlessBufferHandle::new(42),
                trace_args_buf: BindlessBufferHandle::new(43),
                update_args_buf: BindlessBufferHandle::new(44),
                irradiance_atlas_extent: (32, 32),
                visibility_atlas_extent: (64, 64),
                shared_secondary_ddgi: false,
            }),
        )
        .expect("valid ddgi runtime");
    strategy
        .set_r6_ddgi_relocation(Some(relocation))
        .expect("valid relocation config");
    strategy
}

#[test]
fn strategy_build_frame_plan_respects_r6_ddgi_relocation() {
    let input = sample_frame_input();

    let mut disabled_strategy = build_strategy_with_relocation(DdgiProbeRelocationConfig {
        enabled: false,
        ..DdgiProbeRelocationConfig::default()
    });
    let disabled_plan = disabled_strategy
        .build_frame_plan(&input)
        .expect("build plan with relocation disabled");
    assert!(
        !disabled_plan
            .passes
            .iter()
            .any(|p| p.name == "ddgi_c0_relocate"),
        "ddgi_c0_relocate must not be attached when enabled == false"
    );

    let custom = DdgiProbeRelocationConfig {
        enabled: true,
        min_frontface_distance_fraction: 0.2,
        max_offset_fraction: 0.3,
        relocation_lerp: 0.75,
        backface_sleep_ratio: 0.35,
    };
    let mut enabled_strategy = build_strategy_with_relocation(custom);
    let enabled_plan = enabled_strategy
        .build_frame_plan(&input)
        .expect("build plan with relocation enabled");
    let relocate_pass = enabled_plan
        .passes
        .iter()
        .find(|p| p.name == "ddgi_c0_relocate")
        .expect("ddgi_c0_relocate must be attached when enabled == true");
    let PassCommand::DispatchComputeIndirect(dispatch) = &relocate_pass.commands[0] else {
        panic!("expected DispatchComputeIndirect on ddgi_c0_relocate");
    };
    let pc: DdgiRelocatePushConstants = *bytemuck::from_bytes(&dispatch.push_constants);
    assert_eq!(pc.min_frontface_distance_fraction, 0.2);
    assert_eq!(pc.max_offset_fraction, 0.3);
    assert_eq!(pc.relocation_lerp, 0.75);
    assert_eq!(pc.backface_sleep_ratio, 0.35);
}

#[test]
fn ddgi_relocate_shader_responds_to_config_params_on_lavapipe() {
    let Some(harness) =
        VvlLavapipeHarness::try_new(VvlHarnessConfig::new("unbound-3d-ddgi-relocate-lavapipe"))
    else {
        return;
    };
    let ctx = harness.device_context().clone();
    let command_pool = harness.command_pool();

    let input = sample_frame_input();
    let mut strategy = build_strategy_with_relocation(DdgiProbeRelocationConfig::default());
    let plan = strategy
        .build_frame_plan(&input)
        .expect("build plan for relocate spirv");
    let relocate_pass = plan
        .passes
        .iter()
        .find(|p| p.name == "ddgi_c0_relocate")
        .expect("ddgi_c0_relocate pass");
    let PassCommand::DispatchComputeIndirect(dispatch) = &relocate_pass.commands[0] else {
        panic!("expected DispatchComputeIndirect");
    };
    let ShaderPipelineDesc::Compute(compute_desc) =
        &plan.pipelines[dispatch.pipeline.raw() as usize]
    else {
        panic!("expected compute pipeline desc");
    };
    let spirv_words = &compute_desc.compute_shader.spirv_words;

    let mut bindless = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool");

    let module_info = vk::ShaderModuleCreateInfo::default().code(spirv_words);
    // SAFETY: spirv_words is valid compiled SPIR-V from the frame plan.
    let module = unsafe { ctx.device.create_shader_module(&module_info, None) }
        .expect("create relocate shader module");
    let pc_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(size_of::<DdgiRelocatePushConstants>() as u32)];
    let set_layouts = [bindless.descriptor_set_layout()];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pc_ranges);
    // SAFETY: set_layouts and pc_ranges are valid.
    let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None) }
        .expect("create relocate pipeline layout");
    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let cp_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(pipeline_layout)];
    // SAFETY: module and layout are valid.
    let pipeline = unsafe {
        ctx.device
            .create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None)
    }
    .expect("create relocate compute pipeline")[0];

    let mut cascade = DdgiCascadeConfig::standard_preset();
    cascade.probe_counts = [1, 1, 1];
    cascade.probe_spacing_ws = [1.0, 1.0, 1.0];
    cascade.rays_per_probe = 16;
    let vol_params = cascade.build_volume_params(0, [0, 0, 0], 1, true, false);
    let vol_bytes = bytemuck::bytes_of(&vol_params);

    let storage_usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::TRANSFER_SRC;
    let host_props = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let mut vol_buf =
        GpuBuffer::new(&ctx, vol_bytes.len() as u64, storage_usage, host_props).expect("vol buf");
    vol_buf
        .write_bytes(&ctx.device, vol_bytes)
        .expect("write vol params");

    let active_indices = [0u32];
    let mut active_buf = GpuBuffer::new(&ctx, 16, storage_usage, host_props).expect("active buf");
    active_buf
        .write_bytes(&ctx.device, bytemuck::cast_slice(&active_indices))
        .expect("write active");

    let ray_count = cascade.rays_per_probe as usize;
    let mut meta_buf = GpuBuffer::new(
        &ctx,
        size_of::<DdgiProbeMetadata>() as u64,
        storage_usage,
        host_props,
    )
    .expect("meta buf");
    let mut ray_buf =
        GpuBuffer::new(&ctx, (ray_count * 16) as u64, storage_usage, host_props).expect("ray buf");

    let vol_handle = bindless
        .register_external_storage_buffer(vol_buf.buffer, vol_buf.size)
        .expect("reg vol");
    let meta_handle = bindless
        .register_external_storage_buffer(meta_buf.buffer, meta_buf.size)
        .expect("reg meta");
    let active_handle = bindless
        .register_external_storage_buffer(active_buf.buffer, active_buf.size)
        .expect("reg active");
    let ray_handle = bindless
        .register_external_storage_buffer(ray_buf.buffer, ray_buf.size)
        .expect("reg ray");

    let run_once = |initial_meta: DdgiProbeMetadata,
                    ray_dists: &[f32],
                    cfg: DdgiProbeRelocationConfig|
     -> DdgiProbeMetadata {
        meta_buf
            .write_bytes(&ctx.device, bytemuck::bytes_of(&initial_meta))
            .expect("write meta");
        let mut rays = vec![0u32; ray_count * 4];
        for (i, &d) in ray_dists.iter().enumerate() {
            rays[i * 4 + 3] = d.to_bits();
        }
        ray_buf
            .write_bytes(&ctx.device, bytemuck::cast_slice(&rays))
            .expect("write rays");

        let pc = DdgiRelocatePushConstants {
            volume_params_buf_handle: vol_handle.raw(),
            probe_meta_buf_handle: meta_handle.raw(),
            active_list_buf_handle: active_handle.raw(),
            ray_payload_buf_handle: ray_handle.raw(),
            min_frontface_distance_fraction: cfg.min_frontface_distance_fraction,
            max_offset_fraction: cfg.max_offset_fraction,
            relocation_lerp: cfg.relocation_lerp,
            backface_sleep_ratio: cfg.backface_sleep_ratio,
        };
        submit_one_time(&ctx, command_pool, |cmd| {
            // SAFETY: pipeline, descriptor set, and push constants are valid.
            unsafe {
                ctx.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    &[bindless.descriptor_set()],
                    &[],
                );
                ctx.device.cmd_push_constants(
                    cmd,
                    pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&pc),
                );
                ctx.device.cmd_dispatch(cmd, 1, 1, 1);
            }
            Ok(())
        })
        .expect("dispatch relocate");

        let raw = meta_buf
            .read_bytes(&ctx.device, size_of::<DdgiProbeMetadata>())
            .expect("read meta");
        *bytemuck::from_bytes(&raw)
    };

    let base_meta = DdgiProbeMetadata {
        offset_ws: [0.0, 0.0, 0.0],
        state_flags: DDGI_PROBE_STATE_ACTIVE,
    };
    let mut bf_rays = vec![2.0_f32; ray_count];
    for d in bf_rays.iter_mut().take(ray_count / 2) {
        *d = -0.2;
    }

    let cfg_lerp_low = DdgiProbeRelocationConfig {
        enabled: true,
        min_frontface_distance_fraction: 0.15,
        max_offset_fraction: 0.45,
        relocation_lerp: 0.2,
        backface_sleep_ratio: 0.25,
    };
    let cfg_lerp_high = DdgiProbeRelocationConfig {
        relocation_lerp: 0.8,
        ..cfg_lerp_low
    };
    let cfg_clamped = DdgiProbeRelocationConfig {
        max_offset_fraction: 0.10,
        relocation_lerp: 1.0,
        ..cfg_lerp_low
    };
    let cfg_high_bf_ratio = DdgiProbeRelocationConfig {
        backface_sleep_ratio: 0.90,
        ..cfg_lerp_high
    };

    let out_low = run_once(base_meta, &bf_rays, cfg_lerp_low);
    let out_high = run_once(base_meta, &bf_rays, cfg_lerp_high);
    let out_clamped = run_once(base_meta, &bf_rays, cfg_clamped);
    let out_skip_bf = run_once(base_meta, &bf_rays, cfg_high_bf_ratio);

    assert!(out_low.is_offset_finite());
    assert!(out_high.is_offset_finite());
    assert!(out_clamped.is_offset_finite());
    assert!(
        out_high.offset_length() > out_low.offset_length() + 0.05,
        "higher relocation_lerp must produce larger offset: low={} high={}",
        out_low.offset_length(),
        out_high.offset_length()
    );
    assert!(
        out_clamped.offset_length() <= 0.10 + 1e-4,
        "max_offset_fraction=0.10 must clamp offset: got {}",
        out_clamped.offset_length()
    );
    assert!(
        out_skip_bf.offset_length() < 1e-5,
        "backface_sleep_ratio=0.90 must skip backface push at 50% hits: got {}",
        out_skip_bf.offset_length()
    );

    // SAFETY: device is idle after submit_one_time.
    unsafe {
        ctx.device.destroy_pipeline(pipeline, None);
        ctx.device.destroy_pipeline_layout(pipeline_layout, None);
        ctx.device.destroy_shader_module(module, None);
    }
    bindless
        .unregister_storage_buffer(vol_handle)
        .expect("unreg vol");
    bindless
        .unregister_storage_buffer(meta_handle)
        .expect("unreg meta");
    bindless
        .unregister_storage_buffer(active_handle)
        .expect("unreg active");
    bindless
        .unregister_storage_buffer(ray_handle)
        .expect("unreg ray");
    bindless.destroy();
    vol_buf.destroy(&ctx.device);
    meta_buf.destroy(&ctx.device);
    active_buf.destroy(&ctx.device);
    ray_buf.destroy(&ctx.device);
    harness.assert_zero_vvl_errors("ddgi_relocate_shader_responds_to_config_params_on_lavapipe");
    let _ = harness.destroy_device_and_assert_clean();
}
