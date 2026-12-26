use ash::vk;
use unbound_3d_core::{AntiAliasingMode, DebugShadingMode, RenderQualityTier};
use unbound_3d_pipelines::{
    PbrRenderer, RenderPassInput, compute_motion_vector_cpu, eval_height_fog_cpu,
    eval_sky_horizon_fog_cpu,
};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
};
use unbound_3d_render::{
    HeadlessDevice, OutputColorContract, RenderError, RenderResult, RenderStrategy,
    StrategyFrameInput,
};
use unbound_3d_sandbox::lookdev_r2::{LookDevR2Settings, build_lookdev_r2_scene};
use unbound_3d_sandbox::scenes::{GeometryPreset, build_preset_scene};
use unbound_i18n::Locale;

fn is_vulkan_unavailable(err: &RenderError) -> bool {
    matches!(
        err,
        RenderError::VulkanLoad(_)
            | RenderError::NoSuitableDevice(_)
            | RenderError::Vulkan(vk::Result::ERROR_INCOMPATIBLE_DRIVER)
    )
}

fn vulkan_required_by_env() -> bool {
    std::env::var("UNBOUND_TEST_GPU").is_ok_and(|value| {
        let normalized = value.trim();
        normalized.eq_ignore_ascii_case("cpu")
            || normalized.eq_ignore_ascii_case("gpu")
            || normalized.eq_ignore_ascii_case("vulkan")
    })
}

struct LookDevR2Harness {
    device: HeadlessDevice,
    renderer: PbrRenderer,
    target_image: Option<(u32, u32, GpuImage, GpuBuffer)>,
}

impl LookDevR2Harness {
    fn new() -> RenderResult<Self> {
        let device = HeadlessDevice::new()?;
        let renderer =
            PbrRenderer::new(device.device_context().clone(), vk::Format::R8G8B8A8_UNORM)?;
        Ok(Self {
            device,
            renderer,
            target_image: None,
        })
    }

    #[track_caller]
    fn try_new() -> Option<Self> {
        match Self::new() {
            Ok(harness) => Some(harness),
            Err(err) if is_vulkan_unavailable(&err) && !vulkan_required_by_env() => {
                eprintln!("[lookdev_r2_regression] skipping GPU test (no Vulkan driver): {err}");
                None
            }
            Err(err) => panic!("Lavapipe headless renderer init failed: {err}"),
        }
    }

    fn renderer_mut(&mut self) -> &mut PbrRenderer {
        &mut self.renderer
    }

    fn ensure_target(&mut self, width: u32, height: u32) -> RenderResult<()> {
        let needs_rebuild = match &self.target_image {
            Some((w, h, _, _)) => *w != width || *h != height,
            None => true,
        };
        if !needs_rebuild {
            return Ok(());
        }
        let ctx: &DeviceContext = self.device.device_context();
        if let Some((_, _, mut old_img, mut old_buf)) = self.target_image.take() {
            old_img.destroy(&ctx.device);
            old_buf.destroy(&ctx.device);
        }
        let byte_len = u64::from(width) * u64::from(height) * 4;
        let image = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R8G8B8A8_UNORM,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;
        let readback = GpuBuffer::new(
            ctx,
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        self.target_image = Some((width, height, image, readback));
        Ok(())
    }

    fn render_rgba8(&mut self, input: &RenderPassInput) -> RenderResult<Vec<u8>> {
        self.ensure_target(input.width, input.height)?;
        let (width, height, ref image, ref readback) =
            *self.target_image.as_ref().expect("target image allocated");
        let target_img = image.image;
        let target_view = image.view;
        let readback_buf = readback.buffer;
        let ctx = self.device.device_context().clone();
        let renderer = &mut self.renderer;

        self.device.submit_and_wait(|cmd| {
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: target_img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    src_access: vk::AccessFlags2::NONE,
                    dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            renderer.record_frame(cmd, target_view, input)?;
            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: target_img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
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
                    width,
                    height,
                    depth: 1,
                });
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    target_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf,
                    &[region],
                );
            }
            Ok(())
        })?;

        let mut bytes = vec![0u8; (width * height * 4) as usize];
        let (_, _, _, ref readback) = *self.target_image.as_ref().expect("target image allocated");
        readback.read_bytes(&ctx.device, &mut bytes)?;
        Ok(bytes)
    }
}

impl Drop for LookDevR2Harness {
    fn drop(&mut self) {
        let ctx = self.device.device_context();
        unsafe {
            let _ = ctx.device.device_wait_idle();
        }
        if let Some((_, _, mut img, mut buf)) = self.target_image.take() {
            img.destroy(&ctx.device);
            buf.destroy(&ctx.device);
        }
    }
}

fn mean_luma(rgba: &[u8]) -> f32 {
    let mut sum = 0.0_f64;
    let count = (rgba.len() / 4).max(1) as f64;
    for px in rgba.chunks_exact(4) {
        let r = f64::from(px[0]) / 255.0;
        let g = f64::from(px[1]) / 255.0;
        let b = f64::from(px[2]) / 255.0;
        sum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
    }
    (sum / count) as f32
}

#[test]
fn lookdev_r2_strategy_assembly_and_toggles_are_deterministic() {
    let scene = build_lookdev_r2_scene(LookDevR2Settings {
        gtao_enabled: true,
        height_fog_enabled: true,
        refraction_enabled: true,
        motion_vectors_enabled: true,
        aa_mode: AntiAliasingMode::Smaa,
    });
    let mut strategy = scene
        .build_strategy(RenderQualityTier::Studio, true, DebugShadingMode::SolidLit)
        .expect("build LookDevR2 strategy");
    assert_eq!(
        strategy.output_color_contract(),
        OutputColorContract::SrgbEncodedUnorm8
    );

    let mut frame_input = StrategyFrameInput::new(320, 180);
    frame_input.camera = scene.camera;
    let plan = strategy
        .build_frame_plan(&frame_input)
        .expect("full LookDevR2 frame plan should validate");
    let names: Vec<&str> = plan.passes.iter().map(|p| p.name.as_str()).collect();
    assert!(names.iter().any(|n| n.contains("depth_normal_prepass")));
    assert!(names.iter().any(|n| n.contains("gtao")));
    assert!(names.iter().any(|n| n.contains("motion_vectors")));
    assert!(names.iter().any(|n| n.contains("post_height_fog")));
    assert!(names.iter().any(|n| n.contains("scene_color_snapshot")));
    assert!(names.iter().any(|n| n.contains("transparent_refraction")));
    assert!(names.iter().any(|n| n.contains("smaa")));

    for mode in DebugShadingMode::ALL {
        let mut dbg_strategy = scene
            .build_strategy(RenderQualityTier::Studio, true, mode)
            .expect("debug strategy");
        let dbg_plan = dbg_strategy
            .build_frame_plan(&frame_input)
            .expect("debug frame plan must validate");
        let has_smaa = dbg_plan.passes.iter().any(|p| p.name.contains("smaa"));
        let expect_smaa = matches!(
            mode,
            DebugShadingMode::SolidLit | DebugShadingMode::SolidWithWireframe
        );
        assert_eq!(
            has_smaa, expect_smaa,
            "SMAA bypass mismatch for debug mode {mode:?}"
        );
    }
}

#[test]
fn lookdev_r2_height_fog_and_motion_vectors_math_invariants() {
    let scene = build_lookdev_r2_scene(LookDevR2Settings::default());
    let fog = scene.settings.to_height_fog_config();

    let valley = eval_height_fog_cpu(
        &fog,
        scene.camera.position,
        [0.0, -0.5, -10.0],
        scene.sky.sun_direction,
    );
    let ridge = eval_height_fog_cpu(
        &fog,
        scene.camera.position,
        [0.0, 4.0, -10.0],
        scene.sky.sun_direction,
    );
    assert!(
        valley.fog_factor > ridge.fog_factor,
        "valley floor must receive denser height fog than elevated ridge ({} vs {})",
        valley.fog_factor,
        ridge.fog_factor
    );
    assert!(valley.fog_factor.is_finite() && ridge.fog_factor.is_finite());

    let horizon = eval_sky_horizon_fog_cpu(&fog, [0.0, 0.02, -1.0], scene.sky.sun_direction);
    let zenith = eval_sky_horizon_fog_cpu(&fog, [0.0, 0.98, -0.1], scene.sky.sun_direction);
    assert!(
        horizon.fog_factor > zenith.fog_factor,
        "horizon sky must blend more strongly into fog than zenith ({} vs {})",
        horizon.fog_factor,
        zenith.fog_factor
    );

    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let static_mv = compute_motion_vector_cpu(
        [0.2, -0.1, 0.5],
        identity,
        Some(identity),
        [0.0, 0.0],
        [0.0, 0.0],
    );
    assert!(
        static_mv[0].abs() < 1e-5 && static_mv[1].abs() < 1e-5,
        "static camera must yield zero motion vector, got {static_mv:?}"
    );
}

#[test]
fn lookdev_r2_sandbox_preset_and_architectural_redlines() {
    assert!(GeometryPreset::ALL.contains(&GeometryPreset::LookDevR2));
    let mesh = build_preset_scene(GeometryPreset::LookDevR2);
    assert_eq!(mesh.submeshes.len(), 6);
    assert_eq!(mesh.materials.len(), 6);
    assert!(mesh.bounds.is_some());

    for locale in [
        Locale::EnUs,
        Locale::ZhCn,
        Locale::ZhTw,
        Locale::JaJp,
        Locale::KoKr,
        Locale::DeDe,
        Locale::FrFr,
    ] {
        let label = GeometryPreset::LookDevR2.label_for_locale(locale);
        assert!(
            !label.trim().is_empty(),
            "missing LookDevR2 label for {locale:?}"
        );
    }

    let sandbox_toml = include_str!("../Cargo.toml");
    assert!(
        !sandbox_toml.contains("unbound-engine"),
        "apps/sandbox must never depend on unbound-engine"
    );
    let pipelines_toml = include_str!("../../../crates/unbound-3d-pipelines/Cargo.toml");
    assert!(
        !pipelines_toml.contains("unbound-engine"),
        "unbound-3d-pipelines must never depend on unbound-engine"
    );
}

#[test]
fn lookdev_r2_renders_on_lavapipe_across_quality_tiers_and_debug_modes() {
    let Some(mut harness) = LookDevR2Harness::try_new() else {
        return;
    };

    let scene = build_lookdev_r2_scene(LookDevR2Settings::default());
    scene
        .apply_to_renderer(harness.renderer_mut())
        .expect("apply LookDevR2 scene to renderer");

    let synced = harness.renderer_mut().default_pbr_config(
        RenderQualityTier::Studio,
        true,
        DebugShadingMode::SolidLit,
    );
    assert!(synced.gtao.enabled);
    assert!(synced.height_fog.enabled);
    assert!(synced.transparent_refraction_enabled);
    assert!(synced.motion_vectors_enabled);
    assert_eq!(synced.anti_aliasing.mode, AntiAliasingMode::Fxaa);

    for tier in [
        RenderQualityTier::Preview,
        RenderQualityTier::Studio,
        RenderQualityTier::Ultra,
    ] {
        let mut input = RenderPassInput::new(160, 96);
        input.camera = scene.camera;
        input.lighting = scene.lighting;
        input.quality_tier = tier;
        input.shadows_enabled = true;
        input.debug_mode = DebugShadingMode::SolidLit;

        let rgba = harness
            .render_rgba8(&input)
            .expect("render LookDevR2 tier on Lavapipe");
        let luma = mean_luma(&rgba);
        assert!(
            luma > 0.05 && luma < 0.98,
            "tier {tier:?} produced degenerate luminance {luma}"
        );
    }

    for mode in DebugShadingMode::ALL {
        let mut input = RenderPassInput::new(128, 72);
        input.camera = scene.camera;
        input.lighting = scene.lighting;
        input.quality_tier = RenderQualityTier::Studio;
        input.shadows_enabled = true;
        input.debug_mode = mode;

        let rgba = harness
            .render_rgba8(&input)
            .expect("render LookDevR2 debug mode on Lavapipe");
        assert!(
            rgba.iter().any(|&c| c > 0),
            "debug mode {mode:?} produced an all-black frame"
        );
    }
}

#[test]
fn lookdev_r2_toggles_and_aa_modes_render_cleanly_on_lavapipe() {
    let Some(mut harness) = LookDevR2Harness::try_new() else {
        return;
    };

    for aa_mode in [
        AntiAliasingMode::Off,
        AntiAliasingMode::Fxaa,
        AntiAliasingMode::Smaa,
    ] {
        let settings = LookDevR2Settings {
            gtao_enabled: true,
            height_fog_enabled: true,
            refraction_enabled: true,
            motion_vectors_enabled: true,
            aa_mode,
        };
        let scene = build_lookdev_r2_scene(settings);
        scene
            .apply_to_renderer(harness.renderer_mut())
            .expect("apply R2 settings");
        assert_eq!(harness.renderer_mut().anti_aliasing_config().mode, aa_mode);

        let mut input = RenderPassInput::new(160, 96);
        input.camera = scene.camera;
        input.lighting = scene.lighting;
        input.quality_tier = RenderQualityTier::Studio;
        input.shadows_enabled = true;
        input.debug_mode = DebugShadingMode::SolidLit;

        let rgba = harness
            .render_rgba8(&input)
            .expect("render LookDevR2 with AA mode on Lavapipe");
        let luma = mean_luma(&rgba);
        assert!(
            luma > 0.05 && luma < 0.98,
            "AA mode {aa_mode:?} produced degenerate luminance {luma}"
        );
    }
}
