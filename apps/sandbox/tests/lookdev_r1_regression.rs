//! 独立 LookDev R1 渲染验收展厅 Lavapipe 无头多视角回归测试（零 `unbound-engine` 依赖）。
//!
//! 量化验证 `unbound-ui/unbound-3d#202` 全部 R1 装配验收指标：
//! 1. CSM 级联阴影：柱廊投影在哑光地面形成可量化明暗对比，无 NaN/黑屏退化；
//! 2. 多光源缓冲与着色：暖橙/冷青/洋红点光 + 翠绿聚光分别在对应地面区域产生显著色彩通道增益；
//! 3. 程序化天空盒与 IBL 太阳角联动：正午冷蓝晴空 vs 日落暖橙地平线色比显著漂移且不遮挡前景几何体；
//! 4. HDR Bloom + ACES Tonemap：强自发光灯带周边暗区在 Bloom 开启后产生可量化光晕亮度提升；
//! 5. `Preview` / `Studio` / `Ultra` 三档画质切换与全部 12 种 `DebugShadingMode` 完整出图，
//!    `DefaultPbrStrategy` 严格遵守 `OutputColorContract::SrgbEncodedUnorm8`；
//! 6. `apps/sandbox` 集成 `GeometryPreset::LookDevR1` 且全量清单零 `unbound-engine` 依赖。

use ash::vk;
use unbound_3d_core::{DebugShadingMode, LightingConfig, RenderQualityTier};
use unbound_3d_pipelines::{BloomTonemapConfig, DefaultPbrStrategy, PbrRenderer, RenderPassInput};
use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
};
use unbound_3d_render::{
    HeadlessDevice, OutputColorContract, RenderError, RenderResult, RenderStrategy,
    StrategyFrameInput,
};
use unbound_3d_sandbox::ShowcaseApp;
use unbound_3d_sandbox::scenes::{
    GeometryPreset, LookDevR1Scene, LookDevSunPreset, build_lookdev_r1_scene,
};
use unbound_app::prelude::{OffscreenInitError, OffscreenTestHarness};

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

struct LookDevHarness {
    device: HeadlessDevice,
    renderer: PbrRenderer,
    target_image: Option<(u32, u32, GpuImage, GpuBuffer)>,
}

impl LookDevHarness {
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

    /// 创建无头渲染测试宿主；当宿主机未安装 Vulkan 驱动（如无头 Windows CI）且未通过
    /// `UNBOUND_TEST_GPU` 强制要求时优雅跳过，Linux Lavapipe CI 下仍强断言初始化成功。
    #[track_caller]
    fn try_new() -> Option<Self> {
        match Self::new() {
            Ok(harness) => Some(harness),
            Err(err) if is_vulkan_unavailable(&err) && !vulkan_required_by_env() => {
                eprintln!("[lookdev_r1_regression] skipping GPU test (no Vulkan driver): {err}");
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
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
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
        self.ensure_target(input.target_width, input.target_height)?;
        let (target_img, target_view, readback_buf) = {
            let (_, _, img, buf) = self.target_image.as_ref().expect("offscreen target");
            (img.image, img.view, buf.buffer)
        };
        let extent = vk::Extent2D {
            width: input.target_width,
            height: input.target_height,
        };
        let device_ctx = self.device.device_context().clone();
        let renderer = &mut self.renderer;
        self.device.submit_one_time(|cmd| {
            renderer.pre_render(cmd, input)?;
            cmd_transition_image(
                &device_ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: target_img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::empty(),
                    dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                },
            );
            renderer.record_tonemap_pass(cmd, target_view, extent, input.lighting.exposure)?;
            cmd_transition_image(
                &device_ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: target_img,
                    aspect: vk::ImageAspectFlags::COLOR,
                    mip_levels: 1,
                    array_layers: 1,
                    old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                },
            );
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
                    width: input.target_width,
                    height: input.target_height,
                    depth: 1,
                });
            unsafe {
                device_ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    target_img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf,
                    &[region],
                );
            }
            Ok(())
        })?;
        let (_, _, _, readback) = self.target_image.as_ref().expect("offscreen target");
        let byte_len = (input.target_width as usize) * (input.target_height as usize) * 4;
        readback.read_bytes(&self.device.device_context().device, byte_len)
    }
}

impl Drop for LookDevHarness {
    fn drop(&mut self) {
        let device = &self.device.device_context().device;
        if let Some((_, _, mut img, mut buf)) = self.target_image.take() {
            img.destroy(device);
            buf.destroy(device);
        }
        self.renderer.destroy();
    }
}

fn region_mean_rgb(rgba: &[u8], width: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> [f32; 3] {
    let mut sum = [0.0_f64; 3];
    let mut count = 0_u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * width + x) * 4) as usize;
            sum[0] += f64::from(rgba[idx]);
            sum[1] += f64::from(rgba[idx + 1]);
            sum[2] += f64::from(rgba[idx + 2]);
            count += 1;
        }
    }
    if count == 0 {
        return [0.0; 3];
    }
    [
        (sum[0] / count as f64) as f32,
        (sum[1] / count as f64) as f32,
        (sum[2] / count as f64) as f32,
    ]
}

fn pixel_luma(px: &[u8]) -> f32 {
    0.2126 * f32::from(px[0]) + 0.7152 * f32::from(px[1]) + 0.0722 * f32::from(px[2])
}

#[test]
fn lookdev_r1_csm_shadow_contrast_and_zero_nan() {
    let Some(mut harness) = LookDevHarness::try_new() else {
        return;
    };
    let scene = build_lookdev_r1_scene(LookDevSunPreset::GoldenHour);
    scene
        .apply_to_renderer(harness.renderer_mut())
        .expect("apply LookDev R1 scene");
    // 关闭局部光与 Bloom，纯化 CSM 柱廊阴影对比。
    harness.renderer_mut().clear_local_lights();
    harness
        .renderer_mut()
        .set_bloom_config(BloomTonemapConfig::tonemap_only(1.0))
        .expect("disable bloom");

    let mut input = RenderPassInput::new(160, 120);
    input.camera = LookDevR1Scene::shadow_colonnade_camera();
    input.lighting = scene.lighting_config();
    input.quality_tier = RenderQualityTier::Studio;
    input.requested_msaa = 1;

    input.shadows_enabled = true;
    let shadowed = harness
        .render_rgba8(&input)
        .expect("render CSM shadowed colonnade");

    input.shadows_enabled = false;
    let unshadowed = harness
        .render_rgba8(&input)
        .expect("render unshadowed colonnade");

    let mut darkened_pixels = 0_u32;
    let mut total_luma_drop = 0.0_f64;
    let mut lit_floor_pixels = 0_u32;
    for y in 40..115 {
        for x in 10..150 {
            let idx = ((y * 160 + x) * 4) as usize;
            let l_on = pixel_luma(&shadowed[idx..idx + 4]);
            let l_off = pixel_luma(&unshadowed[idx..idx + 4]);
            if l_on > 45.0 {
                lit_floor_pixels += 1;
            }
            let drop = l_off - l_on;
            if drop > 12.0 {
                darkened_pixels += 1;
                total_luma_drop += f64::from(drop);
            }
        }
    }

    assert!(
        lit_floor_pixels > 500,
        "sunlit floor must remain bright (got {lit_floor_pixels} lit pixels)"
    );
    assert!(
        darkened_pixels >= 80,
        "CSM colonnade shadows must visibly darken floor (darkened={darkened_pixels}, total_drop={total_luma_drop:.1})"
    );
}

#[test]
fn lookdev_r1_multi_light_point_and_spot_coloring() {
    let Some(mut harness) = LookDevHarness::try_new() else {
        return;
    };
    let scene = build_lookdev_r1_scene(LookDevSunPreset::Noon);
    scene
        .apply_to_renderer(harness.renderer_mut())
        .expect("apply LookDev R1 scene");
    harness
        .renderer_mut()
        .set_sky_atmosphere(None)
        .expect("disable sky");
    harness
        .renderer_mut()
        .set_bloom_config(BloomTonemapConfig::tonemap_only(1.0))
        .expect("disable bloom");

    let mut input = RenderPassInput::new(160, 120);
    input.camera = LookDevR1Scene::multi_light_floor_camera();
    input.lighting = LightingConfig {
        key_light_intensity: 0.15,
        exposure: 1.0,
        ..LightingConfig::default()
    };
    input.quality_tier = RenderQualityTier::Studio;
    input.shadows_enabled = false;
    input.requested_msaa = 1;

    let lit_rgba = harness
        .render_rgba8(&input)
        .expect("render with multi-color local lights");

    harness.renderer_mut().clear_local_lights();
    let base_rgba = harness
        .render_rgba8(&input)
        .expect("render without local lights");

    let left_on = region_mean_rgb(&lit_rgba, 160, 10, 55, 55, 110);
    let left_off = region_mean_rgb(&base_rgba, 160, 10, 55, 55, 110);
    let right_on = region_mean_rgb(&lit_rgba, 160, 105, 55, 150, 110);
    let right_off = region_mean_rgb(&base_rgba, 160, 105, 55, 150, 110);
    let center_on = region_mean_rgb(&lit_rgba, 160, 62, 55, 98, 105);
    let center_off = region_mean_rgb(&base_rgba, 160, 62, 55, 98, 105);

    assert!(
        left_on[0] > left_off[0] + 12.0,
        "warm orange point light must boost red on left floor: on={left_on:?} off={left_off:?}"
    );
    assert!(
        right_on[2] > right_off[2] + 12.0,
        "cool cyan point light must boost blue on right floor: on={right_on:?} off={right_off:?}"
    );
    assert!(
        center_on[1] > center_off[1] + 12.0,
        "emerald spot light must boost green on center floor: on={center_on:?} off={center_off:?}"
    );
}

#[test]
fn lookdev_r1_sky_atmosphere_sun_angle_and_ibl_linkage() {
    let Some(mut harness) = LookDevHarness::try_new() else {
        return;
    };
    let noon_scene = build_lookdev_r1_scene(LookDevSunPreset::Noon);
    noon_scene
        .apply_to_renderer(harness.renderer_mut())
        .expect("apply noon LookDev R1 scene");
    harness.renderer_mut().clear_local_lights();
    harness
        .renderer_mut()
        .set_bloom_config(BloomTonemapConfig::tonemap_only(1.0))
        .expect("disable bloom");

    let mut input = RenderPassInput::new(160, 120);
    input.camera = LookDevR1Scene::sky_horizon_camera();
    input.lighting = noon_scene.lighting_config();
    input.quality_tier = RenderQualityTier::Studio;
    input.shadows_enabled = false;
    input.requested_msaa = 1;

    let noon_rgba = harness.render_rgba8(&input).expect("render noon sky");

    let sunset_scene = build_lookdev_r1_scene(LookDevSunPreset::Sunset);
    harness
        .renderer_mut()
        .set_sky_atmosphere(Some(sunset_scene.sun_preset.sky_config()))
        .expect("switch sky to sunset");
    input.lighting = sunset_scene.lighting_config();
    let sunset_rgba = harness.render_rgba8(&input).expect("render sunset sky");

    let noon_sky = region_mean_rgb(&noon_rgba, 160, 20, 4, 140, 42);
    let sunset_sky = region_mean_rgb(&sunset_rgba, 160, 20, 4, 140, 42);

    let noon_rb = noon_sky[0] / noon_sky[2].max(1.0);
    let sunset_rb = sunset_sky[0] / sunset_sky[2].max(1.0);

    assert!(
        noon_sky[2] > noon_sky[0],
        "noon sky upper band must be blue-dominant, got {noon_sky:?}"
    );
    assert!(
        sunset_rb > noon_rb + 0.15,
        "sunset sky must shift warmer than noon: noon={noon_sky:?} (R/B={noon_rb:.2}), sunset={sunset_sky:?} (R/B={sunset_rb:.2})"
    );
}

#[test]
fn lookdev_r1_hdr_bloom_halo_contrast_on_emissive_strips() {
    let Some(mut harness) = LookDevHarness::try_new() else {
        return;
    };
    let scene = build_lookdev_r1_scene(LookDevSunPreset::Noon);
    scene
        .apply_to_renderer(harness.renderer_mut())
        .expect("apply LookDev R1 scene");
    harness.renderer_mut().clear_local_lights();
    harness
        .renderer_mut()
        .set_sky_atmosphere(None)
        .expect("disable sky for clean bloom halo check");

    let mut input = RenderPassInput::new(160, 120);
    input.camera = LookDevR1Scene::emissive_bloom_camera();
    input.clear_color = [0.0, 0.0, 0.0, 1.0];
    input.lighting = LightingConfig {
        key_light_intensity: 0.05,
        exposure: 1.0,
        ..LightingConfig::default()
    };
    input.quality_tier = RenderQualityTier::Studio;
    input.shadows_enabled = false;
    input.requested_msaa = 1;

    harness
        .renderer_mut()
        .set_bloom_config(BloomTonemapConfig::tonemap_only(1.0))
        .expect("bloom off");
    let bloom_off = harness.render_rgba8(&input).expect("render bloom OFF");

    harness
        .renderer_mut()
        .set_bloom_config(BloomTonemapConfig::with_bloom(1.0, 0.65, 1.0))
        .expect("bloom on");
    let bloom_on = harness.render_rgba8(&input).expect("render bloom ON");

    // 统计灯带外部原本暗区像素（bloom_off 亮度 < 15）在开启 Bloom 后亮度显著抬升的数量。
    let mut halo_pixels = 0_u32;
    let mut max_halo_gain = 0.0_f32;
    for y in 10..110 {
        for x in 10..150 {
            let idx = ((y * 160 + x) * 4) as usize;
            let l_off = pixel_luma(&bloom_off[idx..idx + 4]);
            let l_on = pixel_luma(&bloom_on[idx..idx + 4]);
            if l_off < 15.0 {
                let gain = l_on - l_off;
                if gain > 5.0 {
                    halo_pixels += 1;
                }
                if gain > max_halo_gain {
                    max_halo_gain = gain;
                }
            }
        }
    }

    assert!(
        halo_pixels >= 120 && max_halo_gain > 15.0,
        "HDR Bloom must create visible halo around emissive strip (halo_pixels={halo_pixels}, max_gain={max_halo_gain:.1})"
    );
}

#[test]
fn lookdev_r1_quality_tiers_and_all_12_debug_modes() {
    let mut strategy = DefaultPbrStrategy::new();
    assert_eq!(
        strategy.output_color_contract(),
        OutputColorContract::SrgbEncodedUnorm8
    );
    let plan_input = StrategyFrameInput::new(320, 240);

    // 先在纯 CPU 侧校验全部三档画质与 12 种调试模式的帧计划契约，确保无 Vulkan 环境也覆盖。
    for tier in [
        RenderQualityTier::Preview,
        RenderQualityTier::Studio,
        RenderQualityTier::Ultra,
    ] {
        strategy.set_quality_tier(tier);
        let plan = strategy
            .build_frame_plan(&plan_input)
            .expect("R1 strategy plan must validate");
        assert!(plan.validate().is_ok());
    }
    strategy.set_quality_tier(RenderQualityTier::Studio);
    for mode in DebugShadingMode::ALL {
        strategy.set_debug_mode(mode);
        let plan = strategy
            .build_frame_plan(&plan_input)
            .expect("debug mode strategy plan");
        assert!(plan.validate().is_ok());
    }

    let Some(mut harness) = LookDevHarness::try_new() else {
        return;
    };
    let scene = build_lookdev_r1_scene(LookDevSunPreset::Noon);
    scene
        .apply_to_renderer(harness.renderer_mut())
        .expect("apply LookDev R1 scene");

    let mut input = RenderPassInput::new(128, 96);
    input.camera = LookDevR1Scene::hero_camera();
    input.lighting = scene.lighting_config();
    input.shadows_enabled = true;
    input.requested_msaa = 1;

    for tier in [
        RenderQualityTier::Preview,
        RenderQualityTier::Studio,
        RenderQualityTier::Ultra,
    ] {
        input.quality_tier = tier;
        input.debug_mode = DebugShadingMode::SolidLit;
        let rgba = harness
            .render_rgba8(&input)
            .expect("render LookDev R1 tier");
        let non_black = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 5 || px[1] > 5 || px[2] > 5)
            .count();
        assert!(
            non_black > 500,
            "tier {tier:?} must render visible LookDev R1 frame (non_black={non_black})"
        );
    }

    // 全部 12 种 DebugShadingMode 在 R1 展厅中均正常渲染且不破坏输出契约。
    input.quality_tier = RenderQualityTier::Studio;
    for mode in DebugShadingMode::ALL {
        input.debug_mode = mode;
        let rgba = harness
            .render_rgba8(&input)
            .expect("render LookDev R1 debug mode");
        assert_eq!(rgba.len(), 128 * 96 * 4);
    }
}

#[test]
fn lookdev_r1_sandbox_app_preset_integration_and_zero_engine_dep() {
    // 1. 静态断言 apps/sandbox/Cargo.toml 零 unbound-engine 依赖。
    let manifest = include_str!("../Cargo.toml");
    assert!(
        !manifest.contains("unbound-engine"),
        "apps/sandbox must remain zero unbound-engine dependency"
    );

    // 2. 验证 ShowcaseApp 可直接切换至 GeometryPreset::LookDevR1 并完成离屏首帧渲染。
    let mut harness = match OffscreenTestHarness::try_new(ShowcaseApp::new(), 1024, 640) {
        Ok(harness) => harness,
        Err(OffscreenInitError::NoVulkanDevice(reason)) => {
            eprintln!("[lookdev_r1_regression] skipping ShowcaseApp test (no Vulkan): {reason}");
            return;
        }
        Err(err) => panic!("OffscreenTestHarness::try_new failed: {err}"),
    };
    {
        let host = harness.runtime().app().host().clone();
        let state = harness.runtime_mut().state_mut();
        state.load_preset(GeometryPreset::LookDevR1, &host);
        assert_eq!(state.preset, GeometryPreset::LookDevR1);
        harness.runtime_mut().invalidate();
    }
    let _ = harness
        .render_frame(1.0 / 60.0)
        .expect("render LookDevR1 showcase frame");
    let diag = harness.runtime().app().host().diagnostics();
    assert!(
        diag.rendered_frames >= 1,
        "expected at least one rendered 3D frame for LookDevR1 preset"
    );
}
