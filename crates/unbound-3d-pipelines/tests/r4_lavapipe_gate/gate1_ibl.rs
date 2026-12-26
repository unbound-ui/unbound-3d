use std::collections::BTreeMap;
use std::time::Instant;

use ash::vk;
use unbound_3d_core::{
    CameraState, CullMode, DebugShadingMode, EnvironmentSource, LightingConfig, PbrMaterial,
    RenderQualityTier,
};
use unbound_3d_pipelines::{
    HdriImage, PbrRenderer, RenderPassInput, encode_exr_f16_bytes, encode_hdr_bytes,
};
use unbound_3d_render::vk_helpers::{GpuBuffer, ImageBarrierDesc, cmd_transition_image};

use crate::metrics::{
    Gate1IblMetrics, build_front_quad_mesh, build_uv_sphere_mesh, count_non_finite_rgba, f16_to_f32,
};
use crate::vvl_device::ValidatedLavapipeDevice;

fn white_furnace_input(width: u32, height: u32) -> RenderPassInput {
    let mut input = RenderPassInput::new(width, height);
    input.camera = CameraState {
        position: [0.0, 0.0, 2.2],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        ..CameraState::default()
    };
    input.lighting = LightingConfig {
        key_light_intensity: 0.0,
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
    input
}

fn render_hdr_linear(
    dev: &ValidatedLavapipeDevice,
    renderer: &mut PbrRenderer,
    input: &RenderPassInput,
) -> Vec<[f32; 4]> {
    dev.submit_one_time(|cmd| renderer.pre_render(cmd, input))
        .expect("pre_render linear HDR");

    let (hdr_image, hdr_w, hdr_h) = renderer
        .hdr_resolved_color_image()
        .expect("hdr resolved target available");
    let byte_len = (hdr_w as usize) * (hdr_h as usize) * 8;
    let mut readback = GpuBuffer::new(
        &dev.ctx,
        byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create linear HDR readback buffer");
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
    .expect("copy linear HDR to readback buffer");

    let raw = readback
        .read_bytes(&dev.ctx.device, byte_len)
        .expect("read linear HDR bytes");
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

pub fn run_gate1_ibl(dev: &ValidatedLavapipeDevice) -> Gate1IblMetrics {
    let start = Instant::now();
    let mut renderer = PbrRenderer::new(dev.ctx.clone(), vk::Format::R8G8B8A8_UNORM)
        .expect("create PbrRenderer for Gate 1");
    let mut nan_inf_count = 0_usize;

    // 1. White furnace energy conservation across r in {0.04, 0.25, 0.50, 0.85, 1.00}.
    let exr_white =
        encode_exr_f16_bytes(64, 32, &vec![[1.0_f32, 1.0, 1.0]; 64 * 32]).expect("encode EXR");
    renderer
        .load_hdri_bytes(&exr_white)
        .expect("bake uniform white EXR");
    let _ = renderer.reclaim_bindless().expect("reclaim bindless");

    let (w, h) = (32_u32, 32_u32);
    let input = white_furnace_input(w, h);
    let roughness_samples = [0.04_f32, 0.25, 0.50, 0.85, 1.00];
    let mut white_furnace_means = BTreeMap::new();

    for &roughness in &roughness_samples {
        let mut combined_sum = 0.0_f64;
        let mut combined_count = 0_usize;

        for metallic in [0.0_f32, 1.0] {
            let mat = PbrMaterial {
                base_color: [1.0, 1.0, 1.0, 1.0],
                metallic,
                roughness,
                occlusion_strength: 1.0,
                ..PbrMaterial::default()
            };
            renderer
                .upload_mesh(build_front_quad_mesh(mat))
                .expect("upload white furnace quad");
            let pixels = render_hdr_linear(dev, &mut renderer, &input);
            nan_inf_count += count_non_finite_rgba(&pixels);

            // Sample center 8x8 ROI.
            let mut roi_sum = 0.0_f64;
            let mut roi_cnt = 0_usize;
            for y in 12..20 {
                for x in 12..20 {
                    let px = pixels[(y * w + x) as usize];
                    for (ch, &val) in px.iter().enumerate().take(3) {
                        assert!(
                            (0.95..=1.02).contains(&val),
                            "white furnace violation at r={roughness}, m={metallic}, ch={ch}: {val}"
                        );
                        roi_sum += f64::from(val);
                        roi_cnt += 1;
                    }
                }
            }
            combined_sum += roi_sum;
            combined_count += roi_cnt;
        }

        let mean = (combined_sum / combined_count as f64) as f32;
        assert!(
            (0.95..=1.02).contains(&mean),
            "white furnace ROI mean out of [0.95, 1.02] at r={roughness}: {mean}"
        );
        white_furnace_means.insert(format!("{roughness:.2}"), mean);
    }

    // 2. Prefilter mip variance monotonicity across 5 roughness levels on a high-contrast HDRI.
    let (hw, hh) = (64_usize, 32_usize);
    let mut high_contrast = vec![[0.05_f32, 0.05, 0.08, 1.0]; hw * hh];
    for y in 0..(hh / 5) {
        for x in (hw / 4)..(3 * hw / 4) {
            high_contrast[y * hw + x] = [8.0, 7.0, 5.0, 1.0];
        }
    }
    let dir_hdri =
        HdriImage::from_rgba_f32(hw as u32, hh as u32, high_contrast).expect("high-contrast HDRI");
    renderer
        .load_hdri_image(&dir_hdri)
        .expect("bake directional HDRI");
    let _ = renderer.reclaim_bindless().expect("reclaim after dir bake");

    let sphere_input = white_furnace_input(48, 48);
    let mip_roughnesses = [0.04_f32, 0.25, 0.50, 0.75, 1.00];
    let mut prefilter_mip_variances = Vec::with_capacity(mip_roughnesses.len());

    for &roughness in &mip_roughnesses {
        let mat = PbrMaterial {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 1.0,
            roughness,
            occlusion_strength: 1.0,
            ..PbrMaterial::default()
        };
        renderer
            .upload_mesh(build_uv_sphere_mesh(0.95, 16, 24, mat))
            .expect("upload sphere for mip variance");
        let pixels = render_hdr_linear(dev, &mut renderer, &sphere_input);
        nan_inf_count += count_non_finite_rgba(&pixels);

        let mut lumas = Vec::new();
        for y in 8..40 {
            for x in 8..40 {
                let px = pixels[(y * 48 + x) as usize];
                let luma = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
                if luma > 0.001 {
                    lumas.push(luma);
                }
            }
        }
        assert!(
            lumas.len() >= 100,
            "expected >= 100 lit sphere pixels for mip variance at r={roughness}, got {}",
            lumas.len()
        );
        let mean = lumas.iter().copied().sum::<f32>() / lumas.len() as f32;
        let var = lumas
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / lumas.len() as f32;
        prefilter_mip_variances.push(var);
    }

    for m in 0..(prefilter_mip_variances.len() - 1) {
        assert!(
            prefilter_mip_variances[m + 1] <= prefilter_mip_variances[m] + 1e-4,
            "prefilter mip variance must be monotonically non-increasing: mip {m}={} -> mip {}={}",
            prefilter_mip_variances[m],
            m + 1,
            prefilter_mip_variances[m + 1]
        );
    }

    // 3. Hot-swap 3 cycles of HDRI and verify zero leaks / UAF.
    let warm_hdr = encode_hdr_bytes(32, 16, &vec![[2.0_f32, 0.6, 0.2]; 32 * 16]);
    let cool_exr =
        encode_exr_f16_bytes(32, 16, &vec![[0.2_f32, 0.8, 1.8]; 32 * 16]).expect("cool EXR");
    let neutral_hdri = HdriImage::uniform(32, 16, [0.9, 0.95, 1.0]);

    let baseline_vram = renderer.ibl_runtime().vram_bytes();
    let hot_swap_cycles = 3_u32;
    for cycle in 0..hot_swap_cycles {
        match cycle % 3 {
            0 => {
                renderer.load_hdri_bytes(&warm_hdr).expect("hot-swap warm");
            }
            1 => {
                renderer.load_hdri_bytes(&cool_exr).expect("hot-swap cool");
            }
            _ => {
                renderer
                    .load_hdri_image(&neutral_hdri)
                    .expect("hot-swap neutral");
            }
        }
        let pixels = render_hdr_linear(dev, &mut renderer, &input);
        nan_inf_count += count_non_finite_rgba(&pixels);
        let _ = renderer.reclaim_bindless().expect("reclaim bindless");
        unsafe {
            dev.ctx
                .device
                .device_wait_idle()
                .expect("wait idle after hot-swap");
        }
    }

    assert_eq!(
        renderer.ibl_runtime().brdf_bake_count(),
        1,
        "BRDF LUT singleton must only be baked once"
    );
    let stats = renderer.bindless_pool_stats();
    assert_eq!(stats.live_cubemaps, 1, "expected 1 live prefilter cubemap");
    assert_eq!(stats.live_storage_buffers, 1, "expected 1 live SH9 SSBO");
    assert_eq!(
        stats.pending_deferred_resources, 0,
        "expected 0 pending deferred resources"
    );
    assert_eq!(
        stats.total_pending_retire(),
        0,
        "expected 0 pending retirements"
    );

    let final_vram = renderer.ibl_runtime().vram_bytes();
    let vram_leak_bytes = final_vram.saturating_sub(baseline_vram);
    assert_eq!(
        vram_leak_bytes, 0,
        "unexpected IBL VRAM growth across swaps"
    );
    assert_eq!(nan_inf_count, 0, "Gate 1 produced NaN/Inf pixels");

    renderer.destroy();
    dev.assert_zero_vvl_errors("Gate 1 IBL white furnace & hot-swap");

    Gate1IblMetrics {
        white_furnace_means,
        prefilter_mip_variances,
        hot_swap_cycles,
        vram_leak_bytes,
        nan_inf_count,
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}
