//! Mesa Lavapipe + Vulkan Validation Layers (VVL) regression suite for
//! Reflection Probes (`unbound-ui/unbound-3d#217`, Phase A core).
//!
//! Covers all 4 acceptance tests from the blueprint:
//! 1. `reflection_probe_layout_and_obb_cpu_gpu_parity`: 96-byte ABI layout,
//!    Fail-Fast validation, and CPU vs Lavapipe GPU parity for rotated OBB,
//!    parallel rays (`|d_L.axis| < 1e-6`), out-of-box fallback (`t_far <= 0`),
//!    degenerate half-extents, and `PROBE_FLAG_INFINITE`.
//! 2. `reflection_probe_single_indoor_vs_sky_energy_conservation`: pure red
//!    indoor probe vs pure blue sky IBL plus strict energy conservation (`< 1e-3`)
//!    across the entire fade band when probe and sky share uniform radiance.
//! 3. `reflection_probe_top2_priority_blend_smoothness`: low/high priority
//!    overlapping probes with smooth high-priority override, zero over-exposure
//!    when `w0 + w1 > 1`, and zero seam dark bands or `NaN/Inf`.
//! 4. `reflection_probe_hot_swap_and_deferred_reclaim`: runtime hot-swap from
//!    red to blue with `replace_cubemap`, fresh SSBO allocation, multi-frame
//!    `advance_generation` + `reclaim`, old handle invalidation, and zero leaks.

use std::mem::{align_of, offset_of, size_of};

use glam::{Quat, Vec3};
use unbound_3d_pipelines::passes::reflection_probe::{
    ComputeProbePrefilterBackend, ProbeCaptureFaces, ProbeEvalMode, ProbeEvalQueryGpu,
    ProbePrefilterBackend, ReflectionProbeBakeConfig, ReflectionProbeEvaluatorPass,
};
use unbound_3d_pipelines::reflection_probe::{
    GpuReflectionProbe, PROBE_FLAG_BOX_PROJECTION, PROBE_FLAG_ENABLED, PROBE_FLAG_INFINITE,
    ProbeState, ReflectionProbeDesc, ReflectionProbePool, blend_top2_probes_cpu,
    eval_probe_weight_cpu, project_reflection_dir_obb_cpu, safe_max_probes_for_pool,
    select_top2_probes_cpu,
};
use unbound_3d_render::{
    BindlessPoolConfig, BindlessResourcePool, HeadlessDevice, VulkanBindlessPool,
};

fn fast_bake_config() -> ReflectionProbeBakeConfig {
    ReflectionProbeBakeConfig {
        capture_face_size: 16,
        prefilter_face_size: 16,
        prefilter_mip_levels: 4,
        prefilter_sample_count: 32,
    }
}

#[test]
fn reflection_probe_layout_and_obb_cpu_gpu_parity() {
    // 1. Strict 96-byte std430 ABI layout assertions.
    assert_eq!(size_of::<GpuReflectionProbe>(), 96);
    assert_eq!(align_of::<GpuReflectionProbe>(), 16);
    assert_eq!(offset_of!(GpuReflectionProbe, inv_row0), 0x00);
    assert_eq!(offset_of!(GpuReflectionProbe, inv_row1), 0x10);
    assert_eq!(offset_of!(GpuReflectionProbe, inv_row2), 0x20);
    assert_eq!(offset_of!(GpuReflectionProbe, half_extents_blend), 0x30);
    assert_eq!(offset_of!(GpuReflectionProbe, intensity_lod), 0x40);
    assert_eq!(offset_of!(GpuReflectionProbe, cubemap_index), 0x50);
    assert_eq!(offset_of!(GpuReflectionProbe, sampler_index), 0x54);
    assert_eq!(offset_of!(GpuReflectionProbe, priority), 0x58);
    assert_eq!(offset_of!(GpuReflectionProbe, flags), 0x5C);

    // 2. Fail-Fast descriptor validation checks.
    let bad_extents = ReflectionProbeDesc {
        half_extents: [0.0, 2.0, 2.0],
        ..ReflectionProbeDesc::default()
    };
    assert!(bad_extents.validate().is_err());

    let bad_blend = ReflectionProbeDesc {
        blend_distance: -0.1,
        ..ReflectionProbeDesc::default()
    };
    assert!(bad_blend.validate().is_err());

    let bad_quat = ReflectionProbeDesc {
        rotation: [0.0, 0.0, 0.0, 0.0],
        ..ReflectionProbeDesc::default()
    };
    assert!(bad_quat.validate().is_err());

    let bad_nan = ReflectionProbeDesc {
        intensity: f32::NAN,
        ..ReflectionProbeDesc::default()
    };
    assert!(bad_nan.validate().is_err());

    // 3. Lavapipe GPU setup & budget check.
    let device = HeadlessDevice::new().expect("init headless Vulkan 1.3 Lavapipe device");
    let ctx = device.device_context().clone();
    let mut bindless = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool");

    let safe_budget = safe_max_probes_for_pool(&bindless);
    assert!(safe_budget > 0, "clamped Bindless pool must host probes");
    assert!(ReflectionProbePool::new(&bindless, safe_budget + 1).is_err());

    let mut probe_pool =
        ReflectionProbePool::with_auto_budget(&bindless).expect("create ReflectionProbePool");
    let mut backend =
        ComputeProbePrefilterBackend::new(&ctx).expect("create ComputeProbePrefilterBackend");
    let mut evaluator = ReflectionProbeEvaluatorPass::new(&ctx, &bindless)
        .expect("create ReflectionProbeEvaluatorPass");
    let bake_cfg = fast_bake_config();

    let faces = ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [0.5, 0.5, 0.5])
        .expect("uniform faces");

    // Probe 0: rotated OBB (45 deg around Y, 20 deg around X), off-origin position.
    let rot_q = (Quat::from_rotation_y(45.0_f32.to_radians())
        * Quat::from_rotation_x(20.0_f32.to_radians()))
    .normalize();
    let rot_desc = ReflectionProbeDesc {
        position: [2.0, 1.0, -3.0],
        rotation: rot_q.to_array(),
        half_extents: [4.0, 2.5, 3.0],
        blend_distance: 0.75,
        intensity: 1.0,
        max_lod: 3.0,
        priority: 10,
        box_projection: true,
        infinite: false,
        enabled: true,
    };
    let id_rot = probe_pool.insert(rot_desc).expect("insert rotated probe");
    let (img_rot, lod_rot) = backend
        .prefilter_faces(&ctx, &faces, &bake_cfg)
        .expect("prefilter rotated probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, id_rot, img_rot, lod_rot)
        .expect("attach rotated probe cubemap");

    // Probe 1: axis-aligned OBB for exact parallel-ray zero-division guard check.
    let aligned_desc = ReflectionProbeDesc {
        position: [0.0, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_extents: [3.0, 3.0, 3.0],
        blend_distance: 0.5,
        intensity: 1.0,
        max_lod: 3.0,
        priority: 5,
        box_projection: true,
        infinite: false,
        enabled: true,
    };
    let id_aligned = probe_pool
        .insert(aligned_desc)
        .expect("insert aligned probe");
    let (img_aligned, lod_aligned) = backend
        .prefilter_faces(&ctx, &faces, &bake_cfg)
        .expect("prefilter aligned probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, id_aligned, img_aligned, lod_aligned)
        .expect("attach aligned probe cubemap");

    // Probe 2: infinite probe (PROBE_FLAG_INFINITE, weight = 1.0 everywhere, no box projection).
    let inf_desc = ReflectionProbeDesc {
        position: [100.0, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_extents: [0.0, 0.0, 0.0],
        blend_distance: 0.0,
        intensity: 1.0,
        max_lod: 3.0,
        priority: 1,
        box_projection: true,
        infinite: true,
        enabled: true,
    };
    let id_inf = probe_pool.insert(inf_desc).expect("insert infinite probe");
    let (img_inf, lod_inf) = backend
        .prefilter_faces(&ctx, &faces, &bake_cfg)
        .expect("prefilter infinite probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, id_inf, img_inf, lod_inf)
        .expect("attach infinite probe cubemap");

    let _ssbo = probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync probe SSBO");
    let gpu_probes = probe_pool.active_gpu_probes().to_vec();
    assert_eq!(gpu_probes.len(), 3);
    // Probes are sorted by priority DESC: [0]=rot (10), [1]=aligned (5), [2]=inf (1).
    assert_eq!(gpu_probes[0].priority, 10);
    assert_eq!(gpu_probes[1].priority, 5);
    assert_eq!(gpu_probes[2].priority, 1);

    let queries = vec![
        // 0: Rotated OBB, interior off-center point, angled ray.
        ProbeEvalQueryGpu::new_single_obb([3.2, 1.4, -2.1], [0.4, 0.7, -0.58], 0),
        // 1: Rotated OBB, point inside fade zone.
        ProbeEvalQueryGpu::new_single_obb([4.3, 1.0, -3.0], [-0.8, 0.2, 0.5], 0),
        // 2: Axis-aligned OBB, strictly parallel ray along +X (|d_L.y| = |d_L.z| = 0 < 1e-6).
        ProbeEvalQueryGpu::new_single_obb([1.0, -0.5, 0.25], [1.0, 0.0, 0.0], 1),
        // 3: Axis-aligned OBB, strictly parallel ray along -Z with tiny epsilon noise.
        ProbeEvalQueryGpu::new_single_obb([-1.2, 0.8, 0.0], [1e-8, -1e-8, -1.0], 1),
        // 4: Out-of-box backward ray (t_far <= 0) -> must fall back cleanly to normalized world_R.
        ProbeEvalQueryGpu::new_single_obb([10.0, 0.0, 0.0], [1.0, 0.2, 0.0], 1),
        // 5: Infinite probe far away -> weight == 1.0 and unprojected direction.
        ProbeEvalQueryGpu::new_single_obb([-500.0, 42.0, 19.0], [0.3, -0.6, 0.7], 2),
    ];

    let gpu_out = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &queries,
            ProbeEvalMode::SingleProbeObbParity,
        )
        .expect("evaluate OBB parity on Lavapipe");
    assert_eq!(gpu_out.len(), queries.len());

    for (idx, (q, out)) in queries.iter().zip(gpu_out.iter()).enumerate() {
        let p_idx = q.world_r_probe_idx[3].to_bits() as usize;
        let probe = &gpu_probes[p_idx];
        let world_pos = Vec3::new(
            q.world_pos_roughness[0],
            q.world_pos_roughness[1],
            q.world_pos_roughness[2],
        );
        let world_r = Vec3::new(
            q.world_r_probe_idx[0],
            q.world_r_probe_idx[1],
            q.world_r_probe_idx[2],
        );

        let expected_w = eval_probe_weight_cpu(probe, world_pos);
        let expected_dir = project_reflection_dir_obb_cpu(probe, world_pos, world_r);

        let gpu_w = out.probe_ibl_weight[3];
        let gpu_dir = Vec3::new(
            out.projected_dir_pad[0],
            out.projected_dir_pad[1],
            out.projected_dir_pad[2],
        );

        assert!(
            gpu_w.is_finite() && gpu_dir.is_finite(),
            "query {idx} produced NaN/Inf: w={gpu_w}, dir={gpu_dir:?}"
        );
        assert!(
            (gpu_w - expected_w).abs() < 1e-4,
            "query {idx} weight mismatch: gpu={gpu_w} vs cpu={expected_w}"
        );
        assert!(
            (gpu_dir - expected_dir).length() < 1e-4,
            "query {idx} projected dir mismatch: gpu={gpu_dir:?} vs cpu={expected_dir:?}"
        );
    }

    // Verify out-of-box backward ray (query 4) fell back to normalized world_R.
    let q4_r = Vec3::new(1.0, 0.2, 0.0).normalize();
    let gpu_q4_dir = Vec3::new(
        gpu_out[4].projected_dir_pad[0],
        gpu_out[4].projected_dir_pad[1],
        gpu_out[4].projected_dir_pad[2],
    );
    assert!((gpu_q4_dir - q4_r).length() < 1e-4);
    assert_eq!(gpu_out[4].probe_ibl_weight[3], 0.0);

    // Verify infinite probe (query 5) has weight == 1.0 and unprojected direction.
    let q5_r = Vec3::new(0.3, -0.6, 0.7).normalize();
    let gpu_q5_dir = Vec3::new(
        gpu_out[5].projected_dir_pad[0],
        gpu_out[5].projected_dir_pad[1],
        gpu_out[5].projected_dir_pad[2],
    );
    assert!((gpu_out[5].probe_ibl_weight[3] - 1.0).abs() < 1e-5);
    assert!((gpu_q5_dir - q5_r).length() < 1e-4);

    // Verify degenerate zero half-extents CPU guard returns weight 0 and normalized world_R.
    let degenerate_probe = GpuReflectionProbe {
        inv_row0: [1.0, 0.0, 0.0, 0.0],
        inv_row1: [0.0, 1.0, 0.0, 0.0],
        inv_row2: [0.0, 0.0, 1.0, 0.0],
        half_extents_blend: [0.0, 0.0, 0.0, 0.5],
        intensity_lod: [1.0, 3.0, 0.0, 0.0],
        cubemap_index: 0,
        sampler_index: 0,
        priority: 0,
        flags: PROBE_FLAG_ENABLED | PROBE_FLAG_BOX_PROJECTION,
    };
    assert_eq!(eval_probe_weight_cpu(&degenerate_probe, Vec3::ZERO), 0.0);
    let deg_dir =
        project_reflection_dir_obb_cpu(&degenerate_probe, Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0));
    assert!((deg_dir - Vec3::X).length() < 1e-6);

    // Verify PROBE_FLAG_INFINITE CPU guard explicitly.
    let inf_raw = GpuReflectionProbe {
        flags: PROBE_FLAG_ENABLED | PROBE_FLAG_INFINITE,
        ..degenerate_probe
    };
    assert_eq!(
        eval_probe_weight_cpu(&inf_raw, Vec3::new(999.0, 0.0, 0.0)),
        1.0
    );

    evaluator.destroy(&ctx.device);
    backend.destroy(&ctx.device);
    probe_pool
        .destroy(&mut bindless)
        .expect("destroy probe pool");
    let done_gen = bindless.advance_generation();
    bindless.reclaim(done_gen).expect("reclaim bindless");
    bindless.destroy();
}

#[test]
fn reflection_probe_single_indoor_vs_sky_energy_conservation() {
    let device = HeadlessDevice::new().expect("init headless Vulkan 1.3 Lavapipe device");
    let ctx = device.device_context().clone();
    let mut bindless = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool");
    let mut probe_pool =
        ReflectionProbePool::with_auto_budget(&bindless).expect("create ReflectionProbePool");
    let mut backend =
        ComputeProbePrefilterBackend::new(&ctx).expect("create ComputeProbePrefilterBackend");
    let mut evaluator = ReflectionProbeEvaluatorPass::new(&ctx, &bindless)
        .expect("create ReflectionProbeEvaluatorPass");
    let bake_cfg = fast_bake_config();

    let probe_desc = ReflectionProbeDesc {
        position: [0.0, 0.0, 0.0],
        rotation: [0.0, 0.0, 0.0, 1.0],
        half_extents: [4.0, 4.0, 4.0],
        blend_distance: 1.0,
        intensity: 1.0,
        max_lod: 3.0,
        priority: 0,
        box_projection: true,
        infinite: false,
        enabled: true,
    };
    let probe_id = probe_pool.insert(probe_desc).expect("insert indoor probe");

    // Part A: pure red indoor probe vs pure blue Sky IBL.
    let red_faces =
        ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [1.0, 0.0, 0.0]).expect("red faces");
    let (red_img, red_lod) = backend
        .prefilter_faces(&ctx, &red_faces, &bake_cfg)
        .expect("prefilter red probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, probe_id, red_img, red_lod)
        .expect("attach red cubemap");
    probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync red SSBO");

    let sky_blue = [0.0_f32, 0.0, 1.0];
    let queries_a = vec![
        // Inside core (d_edge = 4.0 >= 1.0 -> w_probe = 1.0).
        ProbeEvalQueryGpu::new_full([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.35, sky_blue),
        // Mid fade zone (x = 3.5 -> d_edge = 0.5 -> smoothstep(0.5) = 0.5).
        ProbeEvalQueryGpu::new_full([3.5, 0.0, 0.0], [0.0, 0.0, 1.0], 0.35, sky_blue),
        // Outside box (x = 5.0 -> d_edge = -1.0 -> w_probe = 0.0 -> pure sky blue).
        ProbeEvalQueryGpu::new_full([5.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.35, sky_blue),
    ];

    let out_a = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &queries_a,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate red indoor vs blue sky");

    // Inside core: red dominant.
    assert!(out_a[0].final_ibl_w_probe[0] > 0.95);
    assert!(out_a[0].final_ibl_w_probe[2] < 0.05);
    assert!((out_a[0].final_ibl_w_probe[3] - 1.0).abs() < 1e-4);

    // Mid fade zone: balanced red/blue (~0.5 each).
    assert!((out_a[1].final_ibl_w_probe[0] - 0.5).abs() < 0.02);
    assert!((out_a[1].final_ibl_w_probe[2] - 0.5).abs() < 0.02);
    assert!((out_a[1].final_ibl_w_probe[3] - 0.5).abs() < 1e-3);

    // Outside box: pure sky blue fallback.
    assert!(out_a[2].final_ibl_w_probe[0] < 1e-4);
    assert!((out_a[2].final_ibl_w_probe[2] - 1.0).abs() < 1e-4);
    assert_eq!(out_a[2].final_ibl_w_probe[3], 0.0);

    // Part B: Energy conservation scan when indoor probe and sky are BOTH pure blue [0, 0, 1].
    let blue_faces = ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [0.0, 0.0, 1.0])
        .expect("blue faces");
    let (blue_img, blue_lod) = backend
        .prefilter_faces(&ctx, &blue_faces, &bake_cfg)
        .expect("prefilter blue probe");
    probe_pool
        .hot_swap_cubemap(&ctx, &mut bindless, probe_id, blue_img, blue_lod)
        .expect("hot-swap to blue probe");
    probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync blue SSBO");

    let mut scan_queries = Vec::with_capacity(21);
    for step in 0..=20 {
        // Scan x from 2.5 (core) through 3.0..4.0 (fade band) to 4.5 (outside).
        let x = 2.5 + (step as f32) * 0.1;
        scan_queries.push(ProbeEvalQueryGpu::new_full(
            [x, 0.0, 0.0],
            [0.3, 0.6, 0.74],
            0.5,
            sky_blue,
        ));
    }

    let out_b = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &scan_queries,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate energy conservation scan");

    for (idx, res) in out_b.iter().enumerate() {
        let rgb = [
            res.final_ibl_w_probe[0],
            res.final_ibl_w_probe[1],
            res.final_ibl_w_probe[2],
        ];
        assert!(rgb.iter().all(|v| v.is_finite()), "sample {idx} non-finite");
        assert!(
            rgb[0].abs() < 1e-3 && rgb[1].abs() < 1e-3 && (rgb[2] - 1.0).abs() < 1e-3,
            "energy conservation violation at sample {idx}: got {rgb:?}, expected [0, 0, 1]"
        );
    }

    evaluator.destroy(&ctx.device);
    backend.destroy(&ctx.device);
    probe_pool
        .destroy(&mut bindless)
        .expect("destroy probe pool");
    let done_gen = bindless.advance_generation();
    bindless.reclaim(done_gen).expect("reclaim bindless");
    bindless.destroy();
}

#[test]
fn reflection_probe_top2_priority_blend_smoothness() {
    let device = HeadlessDevice::new().expect("init headless Vulkan 1.3 Lavapipe device");
    let ctx = device.device_context().clone();
    let mut bindless = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool");
    let mut probe_pool =
        ReflectionProbePool::with_auto_budget(&bindless).expect("create ReflectionProbePool");
    let mut backend =
        ComputeProbePrefilterBackend::new(&ctx).expect("create ComputeProbePrefilterBackend");
    let mut evaluator = ReflectionProbeEvaluatorPass::new(&ctx, &bindless)
        .expect("create ReflectionProbeEvaluatorPass");
    let bake_cfg = fast_bake_config();

    // Wide low-priority probe (priority 0, green [0, 1, 0]): x in [-6, 6], blend 1.0.
    let low_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            half_extents: [6.0, 6.0, 6.0],
            blend_distance: 1.0,
            priority: 0,
            ..ReflectionProbeDesc::default()
        })
        .expect("insert low priority probe");
    let green_faces = ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [0.0, 1.0, 0.0])
        .expect("green faces");
    let (green_img, green_lod) = backend
        .prefilter_faces(&ctx, &green_faces, &bake_cfg)
        .expect("prefilter green probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, low_id, green_img, green_lod)
        .expect("attach green cubemap");

    // Inner high-priority probe (priority 10, red [1, 0, 0]): x in [-2, 2], blend 1.0.
    let high_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            half_extents: [2.0, 2.0, 2.0],
            blend_distance: 1.0,
            priority: 10,
            ..ReflectionProbeDesc::default()
        })
        .expect("insert high priority probe");
    let red_faces =
        ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [1.0, 0.0, 0.0]).expect("red faces");
    let (red_img, red_lod) = backend
        .prefilter_faces(&ctx, &red_faces, &bake_cfg)
        .expect("prefilter red probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, high_id, red_img, red_lod)
        .expect("attach red cubemap");

    // Third lower-priority probe (priority -5, blue [0, 0, 1]) covering everything to verify Top-2 cutoff.
    let third_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            half_extents: [10.0, 10.0, 10.0],
            blend_distance: 1.0,
            priority: -5,
            ..ReflectionProbeDesc::default()
        })
        .expect("insert third probe");
    let blue_faces = ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [0.0, 0.0, 1.0])
        .expect("blue faces");
    let (blue_img, blue_lod) = backend
        .prefilter_faces(&ctx, &blue_faces, &bake_cfg)
        .expect("prefilter blue probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, third_id, blue_img, blue_lod)
        .expect("attach blue cubemap");

    probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync 3-probe SSBO");
    let gpu_probes = probe_pool.active_gpu_probes().to_vec();

    // Scan x from 0.0 (high-priority core) through 1.0..2.0 (overlap fade where w0 + w1 > 1)
    // to 3.0 (low-priority core).
    let sky_black = [0.0_f32, 0.0, 0.0];
    let mut queries = Vec::with_capacity(31);
    for step in 0..=30 {
        let x = (step as f32) * 0.1;
        queries.push(ProbeEvalQueryGpu::new_full(
            [x, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            0.25,
            sky_black,
        ));
    }

    let gpu_out = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &queries,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate Top-2 priority blend scan");

    let mut prev_red = 1.0_f32;
    for (idx, (q, res)) in queries.iter().zip(gpu_out.iter()).enumerate() {
        let r = res.final_ibl_w_probe[0];
        let g = res.final_ibl_w_probe[1];
        let b = res.final_ibl_w_probe[2];
        let w_probe = res.final_ibl_w_probe[3];

        assert!(
            r.is_finite() && g.is_finite() && b.is_finite() && w_probe.is_finite(),
            "sample {idx} non-finite: {res:?}"
        );
        // Zero over-exposure and zero seam dark band: since both top-2 probes are at full
        // luminance (R=1 or G=1) and overlap fully inside the wide probe, R + G must equal 1.0!
        assert!(
            w_probe <= 1.0 + 1e-5,
            "sample {idx} w_probe exceeded 1.0: {w_probe}"
        );
        assert!(
            ((r + g) - 1.0).abs() < 0.015,
            "sample {idx} seam dark band or over-exposure: R={r:.4}, G={g:.4}, sum={:.4}",
            r + g
        );
        // Third probe (priority -5, blue) must not bleed into Top-2 overlap where two higher probes exist.
        assert!(
            b < 0.01,
            "sample {idx} third probe leaked into Top-2 blend: B={b:.4}"
        );
        // Monotonic decrease of red as we move out of the high-priority probe.
        assert!(
            r <= prev_red + 1e-4,
            "sample {idx} non-monotonic red transition: prev={prev_red:.4}, curr={r:.4}"
        );
        prev_red = r;

        // Cross-check CPU reference Top-2 selection & blending parity.
        let pos = Vec3::new(
            q.world_pos_roughness[0],
            q.world_pos_roughness[1],
            q.world_pos_roughness[2],
        );
        let cpu_sel = select_top2_probes_cpu(&gpu_probes, pos);
        assert_eq!(res.selection_info[0], cpu_sel.first.index);
        assert_eq!(res.selection_info[1], cpu_sel.second.index);
        let l0 = if cpu_sel.first.priority == 10 {
            Vec3::X
        } else {
            Vec3::Y
        };
        let l1 = if cpu_sel.second.priority == 0 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        let cpu_res = blend_top2_probes_cpu(cpu_sel, l0, l1, Vec3::ZERO);
        assert!(
            (Vec3::new(r, g, b) - cpu_res.final_ibl).length() < 0.015,
            "sample {idx} CPU/GPU Top-2 blend mismatch: gpu=({r},{g},{b}) vs cpu={:?}",
            cpu_res.final_ibl
        );
    }

    // Core of high-priority probe (x = 0.0): pure red override.
    assert!(gpu_out[0].final_ibl_w_probe[0] > 0.98);
    assert!(gpu_out[0].final_ibl_w_probe[1] < 0.02);
    // Outside high-priority probe, inside low-priority probe (x = 3.0): pure green.
    assert!(gpu_out[30].final_ibl_w_probe[0] < 0.02);
    assert!(gpu_out[30].final_ibl_w_probe[1] > 0.98);

    evaluator.destroy(&ctx.device);
    backend.destroy(&ctx.device);
    probe_pool
        .destroy(&mut bindless)
        .expect("destroy probe pool");
    let done_gen = bindless.advance_generation();
    bindless.reclaim(done_gen).expect("reclaim bindless");
    bindless.destroy();
}

#[test]
fn reflection_probe_hot_swap_and_deferred_reclaim() {
    let device = HeadlessDevice::new().expect("init headless Vulkan 1.3 Lavapipe device");
    let ctx = device.device_context().clone();
    let mut bindless = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create VulkanBindlessPool");
    let mut probe_pool =
        ReflectionProbePool::with_auto_budget(&bindless).expect("create ReflectionProbePool");
    let mut backend =
        ComputeProbePrefilterBackend::new(&ctx).expect("create ComputeProbePrefilterBackend");
    let mut evaluator = ReflectionProbeEvaluatorPass::new(&ctx, &bindless)
        .expect("create ReflectionProbeEvaluatorPass");
    let bake_cfg = fast_bake_config();

    let probe_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            half_extents: [5.0, 5.0, 5.0],
            blend_distance: 0.5,
            priority: 1,
            ..ReflectionProbeDesc::default()
        })
        .expect("insert probe");
    assert_eq!(
        probe_pool.probe_state(probe_id),
        Some(ProbeState::PendingBake)
    );

    // 1. Initial bake: red cubemap.
    let red_faces =
        ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [1.0, 0.0, 0.0]).expect("red faces");
    let (red_img, red_lod) = backend
        .prefilter_faces(&ctx, &red_faces, &bake_cfg)
        .expect("prefilter red");
    let red_handle = probe_pool
        .attach_cubemap(&ctx, &mut bindless, probe_id, red_img, red_lod)
        .expect("attach red cubemap");
    assert_eq!(probe_pool.probe_state(probe_id), Some(ProbeState::Ready));
    assert!(bindless.is_cubemap_valid(red_handle));

    let ssbo_v1 = probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync SSBO v1");
    assert!(bindless.is_buffer_valid(ssbo_v1));

    let query = [ProbeEvalQueryGpu::new_full(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        0.2,
        [0.0, 0.0, 0.0],
    )];
    let res_red = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &query,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate red probe");
    assert!(
        res_red[0].final_ibl_w_probe[0] > 0.95 && res_red[0].final_ibl_w_probe[2] < 0.05,
        "expected red probe before hot-swap, got {:?}",
        res_red[0].final_ibl_w_probe
    );

    // 2. Begin rebake -> hot-swap to blue cubemap -> allocate brand-new SSBO.
    probe_pool.begin_rebake(probe_id).expect("begin rebake");
    assert_eq!(probe_pool.probe_state(probe_id), Some(ProbeState::Rebaking));

    let blue_faces = ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [0.0, 0.0, 1.0])
        .expect("blue faces");
    let (blue_img, blue_lod) = backend
        .prefilter_faces(&ctx, &blue_faces, &bake_cfg)
        .expect("prefilter blue");
    let (old_handle, blue_handle) = probe_pool
        .hot_swap_cubemap(&ctx, &mut bindless, probe_id, blue_img, blue_lod)
        .expect("hot-swap red -> blue");

    assert_eq!(old_handle, red_handle);
    assert_ne!(
        old_handle, blue_handle,
        "hot-swap must allocate a brand-new cubemap slot"
    );
    assert!(
        !bindless.is_cubemap_valid(old_handle),
        "old cubemap handle must be logically invalidated immediately"
    );
    assert!(bindless.is_cubemap_valid(blue_handle));
    assert_eq!(probe_pool.probe_state(probe_id), Some(ProbeState::Ready));

    let ssbo_v2 = probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync SSBO v2");
    assert_ne!(
        ssbo_v1, ssbo_v2,
        "hot-swap SSBO sync must allocate a new buffer instead of overwriting in-flight SSBO"
    );
    assert!(!bindless.is_buffer_valid(ssbo_v1));
    assert!(bindless.is_buffer_valid(ssbo_v2));
    assert_eq!(probe_pool.pending_retired_ssbo_count(), 1);

    // 3. Evaluate on Lavapipe -> verify color switched cleanly to blue.
    let res_blue = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &query,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate blue probe");
    assert!(
        res_blue[0].final_ibl_w_probe[2] > 0.95 && res_blue[0].final_ibl_w_probe[0] < 0.05,
        "expected blue probe after hot-swap, got {:?}",
        res_blue[0].final_ibl_w_probe
    );

    // 4. Advance multiple FrameGenerations and reclaim retired resources.
    let gen1 = bindless.advance_generation();
    let gen2 = bindless.advance_generation();
    let reclaimed = bindless.reclaim(gen2).expect("reclaim retired resources");
    let pruned_ssbos = probe_pool.reclaim_retired_ssbos(gen2);
    assert!(gen2 > gen1);
    assert!(reclaimed.deferred_resources_reclaimed > 0);
    assert_eq!(pruned_ssbos, 1);
    assert_eq!(probe_pool.pending_retired_ssbo_count(), 0);

    let stats = bindless.stats();
    assert_eq!(stats.live_cubemaps, 1, "expected 1 live cubemap: {stats:?}");
    assert_eq!(
        stats.live_storage_buffers, 1,
        "expected 1 live probe SSBO: {stats:?}"
    );
    assert_eq!(
        stats.pending_deferred_resources, 0,
        "expected 0 pending deferred resources: {stats:?}"
    );
    assert_eq!(
        stats.total_pending_retire(),
        0,
        "expected 0 pending retired slots: {stats:?}"
    );

    // 5. Clean teardown and final reclaim.
    evaluator.destroy(&ctx.device);
    backend.destroy(&ctx.device);
    probe_pool
        .destroy(&mut bindless)
        .expect("destroy probe pool");
    let final_gen = bindless.advance_generation();
    bindless.reclaim(final_gen).expect("final reclaim");
    let _ = probe_pool.reclaim_retired_ssbos(final_gen);

    let final_stats = bindless.stats();
    assert_eq!(final_stats.live_cubemaps, 0);
    assert_eq!(final_stats.live_storage_buffers, 0);
    assert_eq!(final_stats.live_samplers, 0);
    assert_eq!(final_stats.pending_deferred_resources, 0);
    assert_eq!(final_stats.total_pending_retire(), 0);

    bindless.destroy();
}
