use std::f32::consts::PI;
use std::time::Instant;

use ash::vk;
use glam::Vec3;
use unbound_3d_core::{
    Aabb, CameraState, CullMode, DebugShadingMode, EnvironmentSource, LightingConfig, MeshData,
    PbrMaterial, PbrVertex, RenderQualityTier, Submesh, SurfaceShadingFlags, ToonMaterial,
};
use unbound_3d_pipelines::passes::reflection_probe::{
    ComputeProbePrefilterBackend, ProbeCaptureFaces, ProbeEvalMode, ProbeEvalQueryGpu,
    ProbePrefilterBackend, ReflectionProbeBakeConfig, ReflectionProbeEvaluatorPass,
};
use unbound_3d_pipelines::reflection_probe::{ReflectionProbeDesc, ReflectionProbePool};
use unbound_3d_pipelines::sh9::{
    GpuSh9Probe, SH9_VOLUME_FLAG_ENABLED, SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY, Sh9VolumeDescInput,
};
use unbound_3d_pipelines::sh9_bake::{
    bake_sh9_volume_cpu, sample_sh9_volume_cpu, upload_sh9_volume,
};
use unbound_3d_pipelines::{HdriImage, PbrRenderer, RenderPassInput};
use unbound_3d_render::vk_helpers::{GpuBuffer, ImageBarrierDesc, cmd_transition_image};
use unbound_3d_render::{BindlessPoolConfig, VulkanBindlessPool};

use crate::metrics::{Gate2ProbesMetrics, count_non_finite_rgba, f16_to_f32};
use crate::vvl_device::ValidatedLavapipeDevice;

fn fast_bake_config() -> ReflectionProbeBakeConfig {
    ReflectionProbeBakeConfig {
        capture_face_size: 32,
        prefilter_face_size: 32,
        prefilter_mip_levels: 4,
        prefilter_sample_count: 32,
    }
}

fn directional_colored_faces(size: u32) -> ProbeCaptureFaces {
    ProbeCaptureFaces::from_fn(size, |dir| {
        let ax = dir.x.abs();
        let ay = dir.y.abs();
        let az = dir.z.abs();
        if ax >= ay && ax >= az {
            if dir.x >= 0.0 {
                [1.0, 0.1, 0.1] // +X red
            } else {
                [0.1, 1.0, 1.0] // -X cyan
            }
        } else if ay >= ax && ay >= az {
            if dir.y >= 0.0 {
                [0.1, 1.0, 0.1] // +Y green
            } else {
                [1.0, 0.1, 1.0] // -Y magenta
            }
        } else if dir.z >= 0.0 {
            [0.1, 0.1, 1.0] // +Z blue
        } else {
            [1.0, 1.0, 0.1] // -Z yellow
        }
    })
    .expect("construct directional colored faces")
}

fn build_side_by_side_pbr_toon_mesh() -> MeshData {
    let pbr_mat = PbrMaterial {
        base_color: [0.95, 0.95, 0.95, 1.0],
        metallic: 0.0,
        roughness: 0.35,
        occlusion_strength: 1.0,
        ..PbrMaterial::default()
    };
    // Matte high-roughness partner material paired with ToonMaterial contract check.
    let toon_mat = PbrMaterial {
        base_color: [0.95, 0.95, 0.95, 1.0],
        metallic: 0.0,
        roughness: 0.95,
        occlusion_strength: 1.0,
        ..PbrMaterial::default()
    };
    let toon_contract = ToonMaterial::default();
    assert_eq!(
        toon_contract.shading_flags,
        SurfaceShadingFlags::DEFAULT_TOON
    );

    let left_quad = [
        [-1.8_f32, -1.0, 0.0],
        [-0.1, -1.0, 0.0],
        [-0.1, 1.0, 0.0],
        [-1.8, 1.0, 0.0],
    ];
    let right_quad = [
        [0.1_f32, -1.0, 0.0],
        [1.8, -1.0, 0.0],
        [1.8, 1.0, 0.0],
        [0.1, 1.0, 0.0],
    ];

    let mut vertices = Vec::with_capacity(8);
    for quad in [left_quad, right_quad] {
        for (i, pos) in quad.iter().enumerate() {
            let uv = match i {
                0 => [0.0, 1.0],
                1 => [1.0, 1.0],
                2 => [1.0, 0.0],
                _ => [0.0, 0.0],
            };
            vertices.push(PbrVertex {
                position: *pos,
                normal: [0.0, 0.0, 1.0],
                tangent: [1.0, 0.0, 0.0, 1.0],
                uv0: uv,
                color: [1.0, 1.0, 1.0],
                pad: 0.0,
            });
        }
    }
    let indices = vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];

    MeshData::new(
        vertices,
        indices,
        vec![
            Submesh {
                index_offset: 0,
                index_count: 6,
                material_index: 0,
                bounds: Some(Aabb {
                    min: [-1.8, -1.0, -0.01],
                    max: [-0.1, 1.0, 0.01],
                }),
            },
            Submesh {
                index_offset: 6,
                index_count: 6,
                material_index: 1,
                bounds: Some(Aabb {
                    min: [0.1, -1.0, -0.01],
                    max: [1.8, 1.0, 0.01],
                }),
            },
        ],
        vec![pbr_mat, toon_mat],
    )
}

fn render_hdr_linear_320x180(
    dev: &ValidatedLavapipeDevice,
    renderer: &mut PbrRenderer,
) -> Vec<[f32; 4]> {
    let mut input = RenderPassInput::new(320, 180);
    input.camera = CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        ..CameraState::default()
    };
    input.lighting = LightingConfig {
        key_light_intensity: 0.8,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: 1.0,
            rotation_rad: 0.0,
        },
        exposure: 1.0,
        ..LightingConfig::default()
    };
    input.quality_tier = RenderQualityTier::Preview;
    input.debug_mode = DebugShadingMode::SolidLit;
    input.cull_mode = CullMode::None;
    input.shadows_enabled = false;
    input.show_ground_grid = false;
    input.clear_color = [0.0, 0.0, 0.0, 1.0];

    dev.submit_one_time(|cmd| renderer.pre_render(cmd, &input))
        .expect("pre_render Gate 2 joint scene");

    let (hdr_image, hdr_w, hdr_h) = renderer
        .hdr_resolved_color_image()
        .expect("hdr resolved target");
    let byte_len = (hdr_w as usize) * (hdr_h as usize) * 8;
    let mut readback = GpuBuffer::new(
        &dev.ctx,
        byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("readback buffer");
    let readback_buf = readback.buffer;

    dev.submit_one_time(|cmd| {
        cmd_transition_image(
            &dev.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: hdr_image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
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
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: hdr_w,
                height: hdr_h,
                depth: 1,
            });
        unsafe {
            dev.ctx.device.cmd_copy_image_to_buffer(
                cmd,
                hdr_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback_buf,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &dev.ctx.device,
            cmd,
            ImageBarrierDesc {
                image: hdr_image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );
        Ok(())
    })
    .expect("copy Gate 2 HDR image");

    let raw = readback
        .read_bytes(&dev.ctx.device, byte_len)
        .expect("read Gate 2 HDR bytes");
    readback.destroy(&dev.ctx.device);

    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|px| {
            [
                f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
            ]
        })
        .collect()
}

pub fn run_gate2_probes(dev: &ValidatedLavapipeDevice) -> Gate2ProbesMetrics {
    let start = Instant::now();
    let ctx = dev.ctx.clone();
    let mut nan_inf_count = 0_usize;

    // 1. Reflection Probes: OBB Box Projection parallax delta + Top-2 priority fallback.
    let mut bindless = VulkanBindlessPool::new(ctx.clone(), BindlessPoolConfig::standard())
        .expect("create bindless pool for Gate 2");
    let mut probe_pool =
        ReflectionProbePool::with_auto_budget(&bindless).expect("create ReflectionProbePool");
    let mut backend =
        ComputeProbePrefilterBackend::new(&ctx).expect("create ComputeProbePrefilterBackend");
    let mut evaluator =
        ReflectionProbeEvaluatorPass::new(&ctx, &bindless).expect("create evaluator pass");
    let bake_cfg = fast_bake_config();

    let dir_faces = directional_colored_faces(bake_cfg.capture_face_size);
    let (img_box_on, lod_on) = backend
        .prefilter_faces(&ctx, &dir_faces, &bake_cfg)
        .expect("prefilter box-on probe");
    let box_on_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            half_extents: [4.0, 4.0, 4.0],
            blend_distance: 0.5,
            intensity: 1.0,
            max_lod: 3.0,
            priority: 10,
            box_projection: true,
            infinite: false,
            enabled: true,
        })
        .expect("insert box-on probe");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, box_on_id, img_box_on, lod_on)
        .expect("attach box-on cubemap");
    probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync box-on SSBO");

    let sky_blue = [0.0_f32, 0.0, 1.0];
    // Off-center query: without box projection (0.6, 0, -0.8) hits -Z (yellow);
    // with box projection from (3.5, 0, 2.0) it intersects +X wall (red) first.
    let parallax_query = [ProbeEvalQueryGpu::new_full(
        [3.5, 0.0, 2.0],
        [0.6, 0.0, -0.8],
        0.05,
        sky_blue,
    )];
    let out_box_on = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &parallax_query,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate box_projection=true");

    // Toggle box_projection = false and compare parallax shift.
    probe_pool
        .update_desc(
            box_on_id,
            ReflectionProbeDesc {
                position: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                half_extents: [4.0, 4.0, 4.0],
                blend_distance: 0.5,
                intensity: 1.0,
                max_lod: 3.0,
                priority: 10,
                box_projection: false,
                infinite: false,
                enabled: true,
            },
        )
        .expect("update box_projection=false");
    probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync box-off SSBO");
    let out_box_off = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &parallax_query,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate box_projection=false");

    let c_on = out_box_on[0].final_ibl_w_probe;
    let c_off = out_box_off[0].final_ibl_w_probe;
    let obb_parallax_delta = ((c_on[0] - c_off[0]).powi(2)
        + (c_on[1] - c_off[1]).powi(2)
        + (c_on[2] - c_off[2]).powi(2))
    .sqrt();
    assert!(
        obb_parallax_delta > 0.05,
        "OBB box projection should shift off-center reflection color significantly, delta={obb_parallax_delta}"
    );

    // 2. Top-2 overlapping priority & disable fallback to secondary probe / sky IBL.
    probe_pool
        .remove(&mut bindless, box_on_id)
        .expect("remove box-on probe");

    let red_faces =
        ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [1.0, 0.0, 0.0]).expect("red");
    let green_faces =
        ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [0.0, 1.0, 0.0]).expect("green");
    let yellow_faces =
        ProbeCaptureFaces::uniform(bake_cfg.capture_face_size, [1.0, 1.0, 0.0]).expect("yellow");

    let (red_img, red_lod) = backend
        .prefilter_faces(&ctx, &red_faces, &bake_cfg)
        .expect("prefilter red");
    let (green_img, green_lod) = backend
        .prefilter_faces(&ctx, &green_faces, &bake_cfg)
        .expect("prefilter green");
    let (yellow_img, yellow_lod) = backend
        .prefilter_faces(&ctx, &yellow_faces, &bake_cfg)
        .expect("prefilter yellow");

    let primary_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            half_extents: [2.0, 2.0, 2.0],
            blend_distance: 0.5,
            intensity: 1.0,
            max_lod: 3.0,
            priority: 20,
            box_projection: true,
            infinite: false,
            enabled: true,
        })
        .expect("insert primary");
    let secondary_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            half_extents: [4.0, 4.0, 4.0],
            blend_distance: 1.0,
            intensity: 1.0,
            max_lod: 3.0,
            priority: 10,
            box_projection: true,
            infinite: false,
            enabled: true,
        })
        .expect("insert secondary");
    let tertiary_id = probe_pool
        .insert(ReflectionProbeDesc {
            position: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            half_extents: [6.0, 6.0, 6.0],
            blend_distance: 1.0,
            intensity: 1.0,
            max_lod: 3.0,
            priority: 1,
            box_projection: false,
            infinite: false,
            enabled: true,
        })
        .expect("insert tertiary");

    probe_pool
        .attach_cubemap(&ctx, &mut bindless, primary_id, red_img, red_lod)
        .expect("attach primary");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, secondary_id, green_img, green_lod)
        .expect("attach secondary");
    probe_pool
        .attach_cubemap(&ctx, &mut bindless, tertiary_id, yellow_img, yellow_lod)
        .expect("attach tertiary");
    probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync 3 overlapping probes");

    let overlap_queries = vec![
        ProbeEvalQueryGpu::new_full([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.3, sky_blue),
        ProbeEvalQueryGpu::new_full([8.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.3, sky_blue),
    ];
    let out_active = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &overlap_queries,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate active primary");
    let primary_dom =
        out_active[0].final_ibl_w_probe[0] > 0.90 && out_active[0].final_ibl_w_probe[1] < 0.10;
    let sky_fallback_outside =
        out_active[1].final_ibl_w_probe[2] > 0.95 && out_active[1].final_ibl_w_probe[3] == 0.0;

    // Disable primary probe -> must smoothly fall back to secondary green probe.
    probe_pool
        .update_desc(
            primary_id,
            ReflectionProbeDesc {
                position: [0.0, 0.0, 0.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                half_extents: [2.0, 2.0, 2.0],
                blend_distance: 0.5,
                intensity: 1.0,
                max_lod: 3.0,
                priority: 20,
                box_projection: true,
                infinite: false,
                enabled: false,
            },
        )
        .expect("disable primary probe");
    probe_pool
        .sync_gpu_buffer(&mut bindless)
        .expect("sync disabled primary");
    let out_fallback = evaluator
        .evaluate_probes(
            &ctx,
            &bindless,
            &probe_pool,
            &overlap_queries,
            ProbeEvalMode::FullTop2Blend,
        )
        .expect("evaluate fallback");
    let secondary_dom =
        out_fallback[0].final_ibl_w_probe[1] > 0.90 && out_fallback[0].final_ibl_w_probe[0] < 0.10;
    let top2_fallback_ok = primary_dom && secondary_dom && sky_fallback_outside;
    assert!(
        top2_fallback_ok,
        "Top-2 priority fallback failed: active={:?}, fallback={:?}",
        out_active[0].final_ibl_w_probe, out_fallback[0].final_ibl_w_probe
    );

    evaluator.destroy(&ctx.device);
    backend.destroy(&ctx.device);
    probe_pool
        .destroy(&mut bindless)
        .expect("destroy reflection probe pool");
    bindless.destroy();

    // 3. SH9 3D Grid trilinear continuity across 17 sample points + GPU upload into PbrRenderer.
    let sh9_input = Sh9VolumeDescInput {
        aabb_min: [-2.0, -2.0, -2.0],
        aabb_max: [2.0, 2.0, 2.0],
        grid_dims: [2, 2, 2],
        blend_distance: 0.0,
        priority: 0,
        probe_offset: 0,
        probe_buffer_handle: 0,
        flags: SH9_VOLUME_FLAG_ENABLED | SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY,
    };
    let (sh9_desc, sh9_probes) = bake_sh9_volume_cpu(&sh9_input, |_pos, [ix, _iy, _iz]| {
        if ix == 0 {
            GpuSh9Probe::uniform_radiance([1.0, 0.15, 0.1])
        } else {
            GpuSh9Probe::uniform_radiance([0.1, 0.15, 1.0])
        }
    })
    .expect("bake 2x2x2 SH9 grid");
    let sky_probe = GpuSh9Probe::uniform_radiance([0.2, 0.4, 0.6]);

    let sample_steps = 17_usize;
    let mut prev_luma: Option<f32> = None;
    let mut sh9_trilinear_max_step = 0.0_f32;
    let mut prev_r = f32::INFINITY;
    let mut prev_b = f32::NEG_INFINITY;
    for i in 0..sample_steps {
        let t = i as f32 / (sample_steps - 1) as f32;
        let x = -2.0 + 4.0 * t;
        let sampled = sample_sh9_volume_cpu(
            &sh9_desc,
            &sh9_probes,
            Vec3::new(x, 0.0, 0.0),
            Vec3::Z,
            sky_probe,
        );
        assert!(sampled.is_finite(), "SH9 sample non-finite at x={x}");
        let diff = sampled.eval_irradiance(Vec3::Z) / PI;
        assert!(diff.x <= prev_r + 1e-4, "SH9 R must decrease monotonically");
        assert!(diff.z >= prev_b - 1e-4, "SH9 B must increase monotonically");
        prev_r = diff.x;
        prev_b = diff.z;

        let luma = 0.2126 * diff.x + 0.7152 * diff.y + 0.0722 * diff.z;
        if let Some(pl) = prev_luma {
            sh9_trilinear_max_step = sh9_trilinear_max_step.max((luma - pl).abs());
        }
        prev_luma = Some(luma);
    }
    assert!(
        sh9_trilinear_max_step < 0.15,
        "SH9 3D grid trilinear max luminance jump too large: {sh9_trilinear_max_step}"
    );

    // 4. Co-screen PBR + Toon sharing unbound/gi.slang with bound SH9 volume in PbrRenderer.
    let mut renderer = PbrRenderer::new(ctx.clone(), vk::Format::R8G8B8A8_UNORM)
        .expect("create PbrRenderer for Gate 2");
    let studio = HdriImage::uniform(32, 16, [0.8, 0.85, 0.9]);
    renderer.load_hdri_image(&studio).expect("load studio HDRI");

    let uploaded_sh9 = upload_sh9_volume(renderer.bindless_pool_mut(), &sh9_input, &sh9_probes)
        .expect("upload SH9 probe buffer");
    let vol_desc_buf = renderer
        .bindless_pool_mut()
        .create_storage_buffer_from_slice(&[uploaded_sh9.desc])
        .expect("upload SH9 volume descriptor SSBO");
    renderer
        .set_sh9_volume_buffer(vol_desc_buf, 1)
        .expect("bind SH9 volume SSBO");

    renderer
        .upload_mesh(build_side_by_side_pbr_toon_mesh())
        .expect("upload PBR+Toon mesh");
    let pixels = render_hdr_linear_320x180(dev, &mut renderer);
    nan_inf_count += count_non_finite_rgba(&pixels);

    // Left half (x=80, y=90) is PBR; right half (x=240, y=90) is Toon-flagged.
    let pbr_px = pixels[90 * 320 + 80];
    let toon_px = pixels[90 * 320 + 240];
    let pbr_luma = 0.2126 * pbr_px[0] + 0.7152 * pbr_px[1] + 0.0722 * pbr_px[2];
    let toon_luma = 0.2126 * toon_px[0] + 0.7152 * toon_px[1] + 0.0722 * toon_px[2];

    let mixed_pbr_toon_ok = nan_inf_count == 0 && pbr_luma > 0.05 && toon_luma > 0.05;
    assert!(
        mixed_pbr_toon_ok,
        "PBR + Toon co-screen check failed: pbr={pbr_px:?}, toon={toon_px:?}, nan_inf={nan_inf_count}"
    );

    renderer
        .clear_gi_probe_bindings()
        .expect("clear GI bindings");
    renderer
        .bindless_pool_mut()
        .destroy_storage_buffer(vol_desc_buf)
        .expect("destroy SH9 desc buffer");
    uploaded_sh9
        .destroy(renderer.bindless_pool_mut())
        .expect("destroy SH9 probe buffer");
    let _ = renderer.reclaim_bindless().expect("reclaim bindless");
    renderer.destroy();

    dev.assert_zero_vvl_errors("Gate 2 Reflection & Light Probe joint scene");

    Gate2ProbesMetrics {
        obb_parallax_delta,
        top2_fallback_ok,
        sh9_trilinear_max_step,
        mixed_pbr_toon_ok,
        nan_inf_count,
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}
