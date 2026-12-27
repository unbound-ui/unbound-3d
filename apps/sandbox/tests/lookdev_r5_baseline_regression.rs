use ash::vk;
use unbound_3d_core::{DebugShadingMode, RenderQualityTier};
use unbound_3d_pipelines::{PbrRenderer, RenderPassInput};
use unbound_3d_render::CanvasLifetime;
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::vk_helpers::{
    GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image, submit_one_time,
};
use unbound_3d_render::vvl_test_support::{
    VvlHarnessConfig, VvlLavapipeHarness, gpu_test_is_explicitly_requested,
    vvl_is_strictly_required,
};
use unbound_3d_sandbox::lookdev_r5::{
    LookDevR5Scene, build_lookdev_r5_scene, plan_contains_r5_feature,
};
use unbound_3d_sandbox::{SHOWCASE_VIEWPORT_ID, ShowcaseApp};
use unbound_3d_ui::{
    R5DiagnosticSnapshot, R5DiagnosticViewId, R5FeatureDiagnosticStatus, R5FeatureId,
    R5InspectorPresetId, R5InspectorSettings, Viewport3DDebugInspectorPanel,
};
use unbound_app::prelude::{OffscreenInitError, OffscreenTestHarness, Rect, RgbaImage};

fn render_rgba8_and_hdr(
    harness: &VvlLavapipeHarness,
    renderer: &mut PbrRenderer,
    input: &RenderPassInput,
) -> (Vec<u8>, Vec<[f32; 4]>) {
    let ctx = harness.device_context();
    let command_pool = harness.command_pool();
    let w = input.target_width;
    let h = input.target_height;
    let rgba_byte_len = (w as usize) * (h as usize) * 4;

    let mut target_image = GpuImage::new(
        ctx,
        ImageDesc {
            width: w,
            height: h,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R8G8B8A8_UNORM,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )
    .expect("create offscreen RGBA8 image");
    let mut rgba_readback = GpuBuffer::new(
        ctx,
        rgba_byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create offscreen RGBA8 readback buffer");

    let extent = vk::Extent2D {
        width: w,
        height: h,
    };
    let img_handle = target_image.image;
    let img_view = target_image.view;
    let buf_handle = rgba_readback.buffer;

    submit_one_time(ctx, command_pool, |cmd| {
        renderer.pre_render(cmd, input)?;

        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_handle,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        renderer.record_tonemap_pass(cmd, img_view, extent, input.lighting.exposure)?;

        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: img_handle,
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
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            });
        // SAFETY: Image is in TRANSFER_SRC_OPTIMAL and readback buffer has exact required size.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                img_handle,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buf_handle,
                std::slice::from_ref(&region),
            );
        }
        Ok(())
    })
    .expect("submit offscreen RGBA8 render");

    let rgba = rgba_readback
        .read_bytes(&ctx.device, rgba_byte_len)
        .expect("read RGBA8 pixels");

    target_image.destroy(&ctx.device);
    rgba_readback.destroy(&ctx.device);

    let (hdr_image, hdr_w, hdr_h) = renderer
        .hdr_resolved_color_image()
        .expect("HDR resolved color image must exist after pre_render");
    let hdr_byte_len = (hdr_w as usize) * (hdr_h as usize) * 8;
    let mut hdr_readback = GpuBuffer::new(
        ctx,
        hdr_byte_len as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )
    .expect("create HDR readback buffer");
    let hdr_buf_handle = hdr_readback.buffer;

    submit_one_time(ctx, command_pool, |cmd| {
        cmd_transition_image(
            &ctx.device,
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
        // SAFETY: HDR image is in TRANSFER_SRC_OPTIMAL and readback buffer holds all RGBA16F pixels.
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                hdr_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                hdr_buf_handle,
                std::slice::from_ref(&region),
            );
        }
        cmd_transition_image(
            &ctx.device,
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
    .expect("submit HDR readback");

    let hdr_raw = hdr_readback
        .read_bytes(&ctx.device, hdr_byte_len)
        .expect("read HDR bytes");
    hdr_readback.destroy(&ctx.device);

    let mut hdr_pixels = Vec::with_capacity((hdr_w as usize) * (hdr_h as usize));
    for chunk in hdr_raw.as_chunks::<8>().0 {
        let r = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let g = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
        let b = f16_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
        let a = f16_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
        hdr_pixels.push([r, g, b, a]);
    }

    (rgba, hdr_pixels)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = -14_i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            let mant = (m & 0x03FF) << 13;
            let biased = ((e + 127) as u32) << 23;
            sign | biased | mant
        }
    } else if exp == 31 {
        sign | (0xFF_u32 << 23) | (frac << 13)
    } else {
        let biased = (exp + 112) << 23;
        sign | biased | (frac << 13)
    };
    f32::from_bits(out_bits)
}

struct LumaStats {
    mean: f64,
    stddev: f64,
    non_zero_ratio: f64,
    saturated_ratio: f64,
}

fn analyze_rgba8_luma(rgba: &[u8]) -> LumaStats {
    let count = (rgba.len() / 4).max(1) as f64;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut non_zero = 0_u64;
    let mut saturated = 0_u64;

    for px in rgba.as_chunks::<4>().0 {
        let r = f64::from(px[0]) / 255.0;
        let g = f64::from(px[1]) / 255.0;
        let b = f64::from(px[2]) / 255.0;
        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        sum += luma;
        sum_sq += luma * luma;
        if px[0] > 0 || px[1] > 0 || px[2] > 0 {
            non_zero += 1;
        }
        if px[0] >= 254 && px[1] >= 254 && px[2] >= 254 {
            saturated += 1;
        }
    }

    let mean = sum / count;
    let variance = (sum_sq / count - mean * mean).max(0.0);
    LumaStats {
        mean,
        stddev: variance.sqrt(),
        non_zero_ratio: (non_zero as f64) / count,
        saturated_ratio: (saturated as f64) / count,
    }
}

fn mean_abs_rgb_diff(a: &[u8], b: &[u8]) -> f64 {
    let mut diff_sum = 0.0_f64;
    let mut channels = 0_u64;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        diff_sum += (f64::from(pa[0]) - f64::from(pb[0])).abs()
            + (f64::from(pa[1]) - f64::from(pb[1])).abs()
            + (f64::from(pa[2]) - f64::from(pb[2])).abs();
        channels += 3;
    }
    diff_sum / channels.max(1) as f64
}

fn find_pass_pos(plan: &unbound_3d_render::StrategyFramePlan, prefix: &str) -> usize {
    plan.passes
        .iter()
        .position(|p| p.name.starts_with(prefix))
        .unwrap_or_else(|| panic!("expected pass starting with '{prefix}'"))
}

fn init_showcase_harness() -> Option<OffscreenTestHarness<ShowcaseApp>> {
    match OffscreenTestHarness::try_new(ShowcaseApp::new(), 1120, 720) {
        Ok(harness) => Some(harness),
        Err(OffscreenInitError::NoVulkanDevice(reason)) => {
            if gpu_test_is_explicitly_requested() {
                panic!(
                    "UNBOUND_TEST_GPU is set but OffscreenTestHarness::try_new returned NoVulkanDevice: {reason}"
                );
            }
            eprintln!(
                "[lookdev_r5_baseline_regression] skipping showcase L3 (no Vulkan): {reason}"
            );
            None
        }
        Err(err) => panic!("OffscreenTestHarness::try_new failed: {err}"),
    }
}

fn render_until_showcase_ready(
    harness: &mut OffscreenTestHarness<ShowcaseApp>,
) -> (RgbaImage, Rect) {
    let mut latest = None;
    for _ in 0..8 {
        let frame = harness
            .render_frame(1.0 / 60.0)
            .expect("showcase offscreen render_frame should succeed");
        latest = Some(frame);
        let has_slot = harness
            .runtime()
            .viewport_slot(SHOWCASE_VIEWPORT_ID)
            .is_some();
        let vp_rect = harness.runtime().state().last_viewport_rect.get();
        if has_slot && vp_rect.width() > 64.0 && vp_rect.height() > 64.0 {
            break;
        }
        harness.runtime_mut().invalidate();
    }
    let frame = latest.expect("at least one rendered showcase frame");
    let vp_rect = harness.runtime().state().last_viewport_rect.get();
    assert!(vp_rect.width() > 100.0 && vp_rect.height() > 100.0);
    (frame, vp_rect)
}

#[test]
fn lookdev_r5_full_feature_set_render_graph_and_presets_contract() {
    for preset in R5InspectorPresetId::ALL {
        let scene = LookDevR5Scene::from_preset(preset);
        assert!(scene.mesh.bounds.is_some());
        assert_eq!(scene.mesh.submeshes.len(), 6);
        assert_eq!(scene.mesh.materials.len(), 6);

        let mut strategy = scene
            .build_strategy(RenderQualityTier::Studio, true, DebugShadingMode::SolidLit)
            .unwrap_or_else(|err| panic!("preset {preset:?} build_strategy failed: {err}"));
        let (plan, graph) = scene
            .compile_frame_plan(&mut strategy, 160, 96, ViewportRole::Primary, 1, true)
            .unwrap_or_else(|err| panic!("preset {preset:?} compile_frame_plan failed: {err}"));
        assert!(!graph.execution_order().is_empty());

        for feature in R5FeatureId::ALL {
            let expected = scene.r5_settings.feature_state(feature).enabled;
            let actual = plan_contains_r5_feature(&plan, feature);
            assert_eq!(
                actual, expected,
                "preset {preset:?} feature {feature:?} pass presence mismatch"
            );
        }
    }

    let ultra_scene = LookDevR5Scene::from_preset(R5InspectorPresetId::CinematicUltra);
    let mut ultra_strategy = ultra_scene
        .build_strategy(RenderQualityTier::Ultra, true, DebugShadingMode::SolidLit)
        .expect("build CinematicUltra R5 strategy");

    let (_, graph_f1) = ultra_scene
        .compile_frame_plan(
            &mut ultra_strategy,
            160,
            96,
            ViewportRole::Primary,
            0,
            false,
        )
        .expect("compile frame 0");
    assert!(graph_f1.execution_order().len() >= 14);

    let (plan_f2, graph_f2) = ultra_scene
        .compile_frame_plan(&mut ultra_strategy, 160, 96, ViewportRole::Primary, 1, true)
        .expect("compile frame 1");
    assert!(graph_f2.execution_order().len() >= 14);

    let p_decal = find_pass_pos(&plan_f2, "decal_cluster");
    let p_ddgi = find_pass_pos(&plan_f2, "ddgi_");
    let p_main = find_pass_pos(&plan_f2, "main_hdr_pbr");
    let p_ssgi = find_pass_pos(&plan_f2, "ssgi");
    let p_sky = find_pass_pos(&plan_f2, "sky_atmosphere");
    let p_cloud_trace = find_pass_pos(&plan_f2, "volumetric_cloud_trace");
    let p_cloud_comp = find_pass_pos(&plan_f2, "volumetric_cloud_composite");
    let p_fog_inj = find_pass_pos(&plan_f2, "volumetric_fog_inject");
    let p_fog_int = find_pass_pos(&plan_f2, "volumetric_fog_integrate");
    let p_fog_comp = find_pass_pos(&plan_f2, "volumetric_fog_composite");
    let p_vfx = find_pass_pos(&plan_f2, "vfx_");
    let p_tonemap = find_pass_pos(&plan_f2, "post_tonemap");

    assert!(p_decal < p_main);
    assert!(p_ddgi < p_main);
    assert!(p_main < p_ssgi);
    assert!(p_ssgi < p_sky);
    assert!(p_sky < p_cloud_trace);
    assert!(p_cloud_trace < p_cloud_comp);
    assert!(p_cloud_comp < p_fog_comp);
    assert!(p_fog_inj < p_fog_int);
    assert!(p_fog_int < p_fog_comp);
    assert!(p_fog_comp < p_vfx);
    assert!(p_vfx < p_tonemap);

    let (secondary_plan, _) = ultra_scene
        .compile_frame_plan(
            &mut ultra_strategy,
            160,
            96,
            ViewportRole::Secondary,
            1,
            true,
        )
        .expect("compile secondary viewport plan");
    assert!(!plan_contains_r5_feature(
        &secondary_plan,
        R5FeatureId::Ddgi
    ));
    assert!(!plan_contains_r5_feature(
        &secondary_plan,
        R5FeatureId::VolumetricFog
    ));
    assert!(!plan_contains_r5_feature(
        &secondary_plan,
        R5FeatureId::VolumetricCloud
    ));

    let (preview_plan, _) = ultra_scene
        .compile_frame_plan(&mut ultra_strategy, 160, 96, ViewportRole::Preview, 1, true)
        .expect("compile preview viewport plan");
    assert!(
        !preview_plan
            .canvases
            .iter()
            .any(|c| c.lifetime == CanvasLifetime::History)
    );

    for disabled_feature in R5FeatureId::ALL {
        let mut settings = R5InspectorSettings::from_preset(R5InspectorPresetId::CinematicUltra);
        settings.set_feature_enabled(disabled_feature, false);
        let toggled_scene = build_lookdev_r5_scene(settings);
        let mut toggled_strategy = toggled_scene
            .build_strategy(RenderQualityTier::Studio, true, DebugShadingMode::SolidLit)
            .expect("build toggled strategy");
        let (toggled_plan, _) = toggled_scene
            .compile_frame_plan(
                &mut toggled_strategy,
                160,
                96,
                ViewportRole::Primary,
                1,
                true,
            )
            .expect("compile toggled plan");
        assert!(
            !plan_contains_r5_feature(&toggled_plan, disabled_feature),
            "disabling {disabled_feature:?} must remove its passes"
        );
    }
}

#[test]
fn lookdev_r5_ui_diagnostic_snapshot_and_debug_panel_roundtrip() {
    let scene = LookDevR5Scene::from_preset(R5InspectorPresetId::CinematicUltra);
    let mut strategy = scene
        .build_strategy(RenderQualityTier::Ultra, true, DebugShadingMode::SolidLit)
        .expect("build strategy");
    let (plan, _) = scene
        .compile_frame_plan(&mut strategy, 160, 96, ViewportRole::Primary, 1, true)
        .expect("compile plan");

    let snapshot = scene.build_diagnostic_snapshot(&plan, 4.9);
    assert_eq!(snapshot.enabled_feature_count(), 7);
    assert!(snapshot.total_estimated_vram_mb().is_finite());
    assert!(snapshot.total_estimated_vram_mb() > 0.0);
    assert!(snapshot.total_gpu_time_ms().is_finite());
    assert!((snapshot.total_gpu_time_ms() - 4.9).abs() < 0.05);

    for feature in R5FeatureId::ALL {
        let entry = snapshot.entry(feature);
        assert!(entry.enabled);
        assert_eq!(entry.status, R5FeatureDiagnosticStatus::Active);
        assert!(entry.gpu_time_ms > 0.0 && entry.gpu_time_ms.is_finite());
        assert!(entry.estimated_vram_mb > 0.0 && entry.estimated_vram_mb.is_finite());
    }

    for view in R5DiagnosticViewId::ALL {
        assert!(
            snapshot.is_view_inspectable(view),
            "view {view:?} must be inspectable under CinematicUltra"
        );
    }

    let options = snapshot.build_debug_buffer_options();
    assert_eq!(options.len(), R5DiagnosticViewId::ALL.len() + 1);
    for opt in options.iter().skip(1) {
        assert!(
            R5DiagnosticSnapshot::find_view_for_buffer_option(opt).is_some(),
            "every R5 buffer option must reverse-map to R5DiagnosticViewId"
        );
    }

    let mut atmo_settings =
        R5InspectorSettings::from_preset(R5InspectorPresetId::AtmosphereShowcase);
    atmo_settings.set_feature_enabled(R5FeatureId::Ddgi, false);
    let serialized = atmo_settings.to_preset_text();
    let parsed = R5InspectorSettings::from_preset_text(&serialized)
        .expect("R5 preset text roundtrip must succeed");
    assert!(!parsed.ddgi.enabled);
    assert_eq!(
        parsed.active_diagnostic_view,
        Some(R5DiagnosticViewId::VolumetricFogScatter)
    );

    let atmo_scene = build_lookdev_r5_scene(parsed);
    let mut atmo_strategy = atmo_scene
        .build_strategy(RenderQualityTier::Studio, true, DebugShadingMode::SolidLit)
        .expect("build atmo strategy");
    let (atmo_plan, _) = atmo_scene
        .compile_frame_plan(&mut atmo_strategy, 160, 96, ViewportRole::Primary, 1, true)
        .expect("compile atmo plan");
    let atmo_snapshot = atmo_scene.build_diagnostic_snapshot(&atmo_plan, 3.0);

    assert_eq!(
        atmo_snapshot.entry(R5FeatureId::Ddgi).status,
        R5FeatureDiagnosticStatus::Disabled
    );
    assert!(!atmo_snapshot.is_view_inspectable(R5DiagnosticViewId::DdgiIrradianceAtlas));
    assert!(atmo_snapshot.is_view_inspectable(R5DiagnosticViewId::VolumetricFogScatter));

    let panel = Viewport3DDebugInspectorPanel::new().with_r5_diagnostic_snapshot(&atmo_snapshot);
    let selected = &panel.buffer_options[panel.selected_buffer_index];
    assert_eq!(
        R5DiagnosticSnapshot::find_view_for_buffer_option(selected),
        Some(R5DiagnosticViewId::VolumetricFogScatter)
    );
}

#[test]
fn lookdev_r5_lavapipe_vvl_offscreen_render_and_luminance_baseline() {
    let Some(harness) =
        VvlLavapipeHarness::try_new(VvlHarnessConfig::new("unbound-3d-sandbox-r5-baseline"))
    else {
        return;
    };
    if vvl_is_strictly_required() {
        assert!(
            harness.validation_enabled() && harness.sync_validation_enabled(),
            "UNBOUND_REQUIRE_VVL is set but VVL + SYNCHRONIZATION_VALIDATION was not active"
        );
    }

    let ultra_scene = LookDevR5Scene::from_preset(R5InspectorPresetId::CinematicUltra);
    let mut no_sky_settings = R5InspectorSettings::from_preset(R5InspectorPresetId::CinematicUltra);
    no_sky_settings.set_feature_enabled(R5FeatureId::SkyAtmosphere, false);
    let no_sky_scene = build_lookdev_r5_scene(no_sky_settings);

    {
        let mut renderer =
            PbrRenderer::new(harness.device_context().clone(), vk::Format::R8G8B8A8_UNORM)
                .expect("create PbrRenderer on VVL Lavapipe device");
        ultra_scene
            .apply_to_renderer(&mut renderer)
            .expect("apply LookDevR5Scene to PbrRenderer");

        let mut studio_rgba = Vec::new();
        for tier in [
            RenderQualityTier::Preview,
            RenderQualityTier::Studio,
            RenderQualityTier::Ultra,
        ] {
            let mut input = RenderPassInput::new(160, 96);
            input.camera = ultra_scene.camera;
            input.lighting = ultra_scene.lighting;
            input.quality_tier = tier;
            input.shadows_enabled = true;
            input.debug_mode = DebugShadingMode::SolidLit;

            let (rgba, hdr) = render_rgba8_and_hdr(&harness, &mut renderer, &input);
            let stats = analyze_rgba8_luma(&rgba);
            assert!(
                stats.mean.is_finite() && stats.stddev.is_finite(),
                "tier {tier:?} luminance statistics must be finite"
            );
            assert!(
                stats.non_zero_ratio > 0.50,
                "tier {tier:?} output frame must not be mostly black (non_zero_ratio={:.3})",
                stats.non_zero_ratio
            );
            assert!(
                stats.mean > 0.05 && stats.mean < 0.96,
                "tier {tier:?} mean luminance {:.4} outside valid baseline range",
                stats.mean
            );
            assert!(
                stats.stddev > 0.015,
                "tier {tier:?} luminance stddev {:.4} indicates collapsed uniform output",
                stats.stddev
            );
            assert!(
                stats.saturated_ratio < 0.90,
                "tier {tier:?} frame is over-saturated white (ratio={:.3})",
                stats.saturated_ratio
            );

            let mut positive_hdr = 0_usize;
            for (idx, px) in hdr.iter().enumerate() {
                assert!(
                    px[0].is_finite()
                        && px[1].is_finite()
                        && px[2].is_finite()
                        && px[3].is_finite(),
                    "tier {tier:?} HDR pixel {idx} contains NaN/Inf: {px:?}"
                );
                if px[0] > 0.0 || px[1] > 0.0 || px[2] > 0.0 {
                    positive_hdr += 1;
                }
            }
            assert!(
                positive_hdr > hdr.len() / 2,
                "tier {tier:?} HDR frame must carry positive radiance"
            );

            if tier == RenderQualityTier::Studio {
                studio_rgba = rgba;
            }
        }

        for mode in [
            DebugShadingMode::SolidLit,
            DebugShadingMode::Normals,
            DebugShadingMode::Depth,
        ] {
            let mut input = RenderPassInput::new(128, 72);
            input.camera = ultra_scene.camera;
            input.lighting = ultra_scene.lighting;
            input.quality_tier = RenderQualityTier::Studio;
            input.shadows_enabled = true;
            input.debug_mode = mode;

            let (rgba, hdr) = render_rgba8_and_hdr(&harness, &mut renderer, &input);
            assert!(
                rgba.iter().any(|&c| c > 0),
                "debug mode {mode:?} produced all-black frame"
            );
            assert!(
                hdr.iter()
                    .all(|px| px[0].is_finite() && px[1].is_finite() && px[2].is_finite()),
                "debug mode {mode:?} produced NaN/Inf in HDR target"
            );
        }

        no_sky_scene
            .apply_to_renderer(&mut renderer)
            .expect("apply no-sky R5 scene");
        let mut no_sky_input = RenderPassInput::new(160, 96);
        no_sky_input.camera = no_sky_scene.camera;
        no_sky_input.lighting = no_sky_scene.lighting;
        no_sky_input.quality_tier = RenderQualityTier::Studio;
        no_sky_input.shadows_enabled = true;
        no_sky_input.debug_mode = DebugShadingMode::SolidLit;

        let (no_sky_rgba, no_sky_hdr) =
            render_rgba8_and_hdr(&harness, &mut renderer, &no_sky_input);
        let no_sky_stats = analyze_rgba8_luma(&no_sky_rgba);
        assert!(no_sky_stats.non_zero_ratio > 0.40);
        assert!(
            no_sky_hdr
                .iter()
                .all(|px| px[0].is_finite() && px[1].is_finite() && px[2].is_finite()),
            "no-sky HDR frame must have 0 NaN/Inf"
        );
        let sky_diff = mean_abs_rgb_diff(&studio_rgba, &no_sky_rgba);
        assert!(
            sky_diff > 1.0,
            "toggling SkyAtmosphere must measurably alter rendered frame (diff={sky_diff:.3})"
        );
        renderer.destroy();
    }

    harness.assert_zero_vvl_errors("R5 offscreen baseline render");
    let _ = harness.destroy_device_and_assert_clean();
}

#[test]
fn lookdev_r5_showcase_offscreen_with_debug_inspector_snapshot() {
    let Some(mut harness) = init_showcase_harness() else {
        return;
    };

    let (frame, vp_rect) = render_until_showcase_ready(&mut harness);
    let stats = analyze_rgba8_luma(&frame.rgba);
    assert!(stats.mean.is_finite() && stats.stddev.is_finite());
    assert!(
        stats.non_zero_ratio > 0.50 && stats.mean > 0.04 && stats.mean < 0.96,
        "showcase offscreen baseline luminance out of range (mean={:.4}, nz={:.3})",
        stats.mean,
        stats.non_zero_ratio
    );
    assert!(
        stats.stddev > 0.015,
        "showcase offscreen baseline stddev too low ({:.4})",
        stats.stddev
    );

    let scene = LookDevR5Scene::from_preset(R5InspectorPresetId::GiDiagnostics);
    let mut strategy = scene
        .build_strategy(RenderQualityTier::Studio, true, DebugShadingMode::SolidLit)
        .expect("build GI diagnostics strategy");
    let (plan, _) = scene
        .compile_frame_plan(
            &mut strategy,
            vp_rect.width().max(64.0) as u32,
            vp_rect.height().max(64.0) as u32,
            ViewportRole::Primary,
            1,
            true,
        )
        .expect("compile GI diagnostics plan");
    let snapshot = scene.build_diagnostic_snapshot(&plan, 2.4);

    let panel = Viewport3DDebugInspectorPanel::new().with_r5_diagnostic_snapshot(&snapshot);
    let selected = &panel.buffer_options[panel.selected_buffer_index];
    assert_eq!(
        R5DiagnosticSnapshot::find_view_for_buffer_option(selected),
        Some(R5DiagnosticViewId::SsgiFusedDiffuseGi)
    );
    assert!(snapshot.is_view_inspectable(R5DiagnosticViewId::DdgiIrradianceAtlas));
    assert!(snapshot.is_view_inspectable(R5DiagnosticViewId::SsgiFusedDiffuseGi));
}
