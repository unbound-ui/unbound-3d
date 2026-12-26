//! Mesa Lavapipe 无头端到端集成测试：验证程序化天空盒 Pass（`SkyAtmospherePart`）与太阳方向 IBL 联动（Issue #201）。
//!
//! 本测试文件验证：
//! 1. `SkyAtmospherePart` 作为画风中立零件独立挂入 `RenderGraph`（零 `unbound-engine` 依赖），在 HDR 颜色画布上渲染无接缝程序化天空盒；
//! 2. 调整主光太阳高度角与方位角时，正午呈现冷蓝天顶、黄昏呈现暖色地平线，太阳亮斑质心随方位角准确移动，且全程无 NaN/Inf；
//! 3. 绑定 Reverse-Z 深度画布时，天空盒仅填充背景像素，绝不遮挡前景几何体；
//! 4. `ProceduralIblResources::create_from_sky` 与 `update_prefilter_from_sky` 在真实 Vulkan/Lavapipe 下完成 GPU 上传与原地刷新，且环境色温与主方向同步变化。

use glam::Mat4;
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, MaterialHandle, PbrVertex, RenderLayerMask,
};
use unbound_3d_pipelines::ibl::{
    ProceduralIblResources, SkyIblParams, evaluate_sky_ibl_radiance, sample_sky_ibl_summary,
};
use unbound_3d_pipelines::passes::{
    BloomTonemapConfig, BloomTonemapPart, DepthNormalPrepassConfig, DepthNormalPrepassPart,
    SkyAtmosphereConfig, SkyAtmospherePart,
};
use unbound_3d_pipelines::{IntermediateCaptureInspector, PassCaptureRequestSet};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, HeadlessDevice, LoadOp, MeshId, OutputColorContract, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, RenderResult, RenderStrategy, RenderableInstanceEntry,
    StoreOp, StrategyFrameInput, StrategyFramePlan, look_at_rh_glam,
    perspective_rh_zo_reverse_z_glam,
};

/// 构造面向 +Z 方向的单位正方形网格（局部坐标 `[-half, +half]`，位于 `z = 0` 平面）。
fn unit_front_quad(half_extent: f32) -> (Vec<PbrVertex>, Vec<u32>) {
    let normal = [0.0, 0.0, 1.0];
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let vertices = vec![
        PbrVertex {
            position: [-half_extent, -half_extent, 0.0],
            normal,
            uv0: [0.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [half_extent, -half_extent, 0.0],
            normal,
            uv0: [1.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [half_extent, half_extent, 0.0],
            normal,
            uv0: [1.0, 0.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [-half_extent, half_extent, 0.0],
            normal,
            uv0: [0.0, 0.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    (vertices, indices)
}

/// 仅挂载 `SkyAtmospherePart` + `BloomTonemapPart` 的独立天空盒测试策略。
struct StandaloneSkyStrategy {
    sky: SkyAtmospherePart,
    post: BloomTonemapPart,
}

impl RenderStrategy for StandaloneSkyStrategy {
    fn name(&self) -> &'static str {
        "custom_standalone_sky_atmosphere"
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let hdr_canvas = plan.add_canvas(CanvasDesc {
            name: "sky_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let _sky_out = self.sky.attach(
            &mut plan,
            hdr_canvas,
            None,
            &input.camera,
            input.viewport_width,
            input.viewport_height,
        )?;
        let output_canvas = plan.output_canvas;
        let _post_out = self.post.attach(
            &mut plan,
            hdr_canvas,
            output_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;
        plan.validate()?;
        Ok(plan)
    }
}

/// 前景 Reverse-Z 深度预通道 + 前景 HDR 颜色填充 + `SkyAtmospherePart` 远平面背景填充策略。
struct ForegroundWithSkyStrategy {
    prepass: DepthNormalPrepassPart,
    sky: SkyAtmospherePart,
    post: BloomTonemapPart,
    view_proj: [[f32; 4]; 4],
    foreground_hdr_color: [f32; 4],
}

impl RenderStrategy for ForegroundWithSkyStrategy {
    fn name(&self) -> &'static str {
        "custom_foreground_reverse_z_with_sky"
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let prepass_out =
            self.prepass
                .attach(&mut plan, self.view_proj, Mat4::IDENTITY.to_cols_array_2d())?;

        let hdr_canvas = plan.add_canvas(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        // 模拟前景主 Pass：写入明确的前景标记色；随后由 SkyAtmospherePart 借深度测试仅覆盖背景区域。
        plan.add_pass(PassDesc {
            name: "foreground_hdr_fill".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: hdr_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_canvas,
                load_op: LoadOp::Clear(self.foreground_hdr_color),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: Vec::new(),
        });

        let _sky_out = self.sky.attach(
            &mut plan,
            hdr_canvas,
            Some(prepass_out.depth_canvas),
            &input.camera,
            input.viewport_width,
            input.viewport_height,
        )?;
        let output_canvas = plan.output_canvas;
        let _post_out = self.post.attach(
            &mut plan,
            hdr_canvas,
            output_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;
        plan.validate()?;
        Ok(plan)
    }
}

/// 计算指定行区间 `[y_start, y_end)` 的 HDR RGB 均值。
fn mean_hdr_rgb_rows(pixels: &[[f32; 4]], width: u32, y_start: u32, y_end: u32) -> [f32; 3] {
    let mut sum = [0.0_f64; 3];
    let mut count = 0_u64;
    for y in y_start..y_end {
        for x in 0..width {
            let p = pixels[(y * width + x) as usize];
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
            count += 1;
        }
    }
    let inv = 1.0 / (count.max(1) as f64);
    [
        (sum[0] * inv) as f32,
        (sum[1] * inv) as f32,
        (sum[2] * inv) as f32,
    ]
}

/// 统计 HDR 帧中最大亮度像素的坐标与亮度值（用于验证太阳亮斑位置与能量）。
fn find_brightest_pixel(pixels: &[[f32; 4]], width: u32, height: u32) -> (u32, u32, f32) {
    let mut best_x = 0_u32;
    let mut best_y = 0_u32;
    let mut best_luma = -1.0_f32;
    for y in 0..height {
        for x in 0..width {
            let p = pixels[(y * width + x) as usize];
            let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            if luma > best_luma {
                best_luma = luma;
                best_x = x;
                best_y = y;
            }
        }
    }
    (best_x, best_y, best_luma)
}

#[test]
fn sky_atmosphere_noon_vs_sunset_and_sun_azimuth_regression_on_lavapipe() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let width = 96_u32;
    let height = 64_u32;
    // 相机沿 -Z 平视微仰，同时覆盖天顶、地平线与太阳盘区域。
    let camera = CameraState {
        position: [0.0, 0.0, 0.0],
        target: [0.0, 0.25, -1.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 100.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 70.0_f32.to_radians(),
        },
    };
    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;

    let requests = PassCaptureRequestSet::new()
        .with_canvas("sky_atmosphere", "sky_hdr")
        .with_primary("post_tonemap");

    // 场景 1：正午高太阳（偏蓝天顶 + 高亮太阳盘位于画面上半部）
    let mut noon_cfg = SkyAtmosphereConfig::from_sun_direction([0.0, 0.62, -0.78]);
    noon_cfg.load_existing_color = false;
    let mut noon_strategy = StandaloneSkyStrategy {
        sky: SkyAtmospherePart::new(noon_cfg).expect("valid noon sky"),
        post: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0)).expect("tonemap"),
    };
    let noon_report = inspector
        .capture_strategy(&mut noon_strategy, &input, &requests)
        .expect("render noon sky");
    let noon_hdr = noon_report
        .find_capture("sky_atmosphere", Some("sky_hdr"))
        .expect("noon sky hdr capture")
        .as_rgba16f_f32()
        .expect("decode noon rgba16f");

    assert!(
        noon_hdr
            .iter()
            .all(|px| px.iter().all(|c| c.is_finite() && *c >= 0.0)),
        "noon sky HDR pixels must be finite and non-negative"
    );

    // 顶部天区应明显呈蓝色（B > R）。
    let noon_upper = mean_hdr_rgb_rows(&noon_hdr, width, 0, 10);
    assert!(
        noon_upper[2] > noon_upper[0],
        "noon upper sky should be blue-dominant (B > R), got {noon_upper:?}"
    );
    let (_, noon_peak_y, noon_peak_luma) = find_brightest_pixel(&noon_hdr, width, height);
    let noon_avg_luma = 0.2126 * noon_upper[0] + 0.7152 * noon_upper[1] + 0.0722 * noon_upper[2];
    assert!(
        noon_peak_luma > noon_avg_luma * 2.5,
        "noon sun disc peak luminance ({noon_peak_luma}) must stand out above ambient sky ({noon_avg_luma})"
    );
    assert!(
        noon_peak_y < height / 2,
        "high-elevation noon sun should appear in upper half of frame, got y={noon_peak_y}"
    );

    // 场景 2：黄昏低太阳（地平线附近暖橙色温，R/B 显著高于正午）
    let mut sunset_cfg = SkyAtmosphereConfig::from_sun_direction([0.0, 0.06, -0.998]);
    sunset_cfg.load_existing_color = false;
    let mut sunset_strategy = StandaloneSkyStrategy {
        sky: SkyAtmospherePart::new(sunset_cfg).expect("valid sunset sky"),
        post: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0)).expect("tonemap"),
    };
    let sunset_report = inspector
        .capture_strategy(&mut sunset_strategy, &input, &requests)
        .expect("render sunset sky");
    let sunset_hdr = sunset_report
        .find_capture("sky_atmosphere", Some("sky_hdr"))
        .expect("sunset sky hdr capture")
        .as_rgba16f_f32()
        .expect("decode sunset rgba16f");

    assert!(
        sunset_hdr
            .iter()
            .all(|px| px.iter().all(|c| c.is_finite() && *c >= 0.0)),
        "sunset sky HDR pixels must be finite and non-negative"
    );

    let noon_mid = mean_hdr_rgb_rows(&noon_hdr, width, height / 2 - 4, height / 2 + 6);
    let sunset_mid = mean_hdr_rgb_rows(&sunset_hdr, width, height / 2 - 4, height / 2 + 6);
    let noon_rb = noon_mid[0] / noon_mid[2].max(1e-4);
    let sunset_rb = sunset_mid[0] / sunset_mid[2].max(1e-4);
    assert!(
        sunset_mid[0] > sunset_mid[2] && sunset_rb > noon_rb * 1.4,
        "sunset horizon should be warm (R > B) and warmer than noon: sunset={sunset_mid:?} (R/B={sunset_rb}), noon={noon_mid:?} (R/B={noon_rb})"
    );

    // 场景 3：水平方位角左右偏移，太阳盘亮斑质心随之从左半屏移动到右半屏。
    let mut left_cfg = SkyAtmosphereConfig::from_sun_direction([-0.42, 0.35, -0.84]);
    left_cfg.load_existing_color = false;
    let mut left_strategy = StandaloneSkyStrategy {
        sky: SkyAtmospherePart::new(left_cfg).expect("left sun"),
        post: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0)).expect("tonemap"),
    };
    let left_hdr = inspector
        .capture_strategy(&mut left_strategy, &input, &requests)
        .expect("render left sun")
        .find_capture("sky_atmosphere", Some("sky_hdr"))
        .expect("left sky hdr")
        .as_rgba16f_f32()
        .expect("decode left hdr");
    let (left_x, _, _) = find_brightest_pixel(&left_hdr, width, height);

    let mut right_cfg = SkyAtmosphereConfig::from_sun_direction([0.42, 0.35, -0.84]);
    right_cfg.load_existing_color = false;
    let mut right_strategy = StandaloneSkyStrategy {
        sky: SkyAtmospherePart::new(right_cfg).expect("right sun"),
        post: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0)).expect("tonemap"),
    };
    let right_hdr = inspector
        .capture_strategy(&mut right_strategy, &input, &requests)
        .expect("render right sun")
        .find_capture("sky_atmosphere", Some("sky_hdr"))
        .expect("right sky hdr")
        .as_rgba16f_f32()
        .expect("decode right hdr");
    let (right_x, _, _) = find_brightest_pixel(&right_hdr, width, height);

    assert!(
        left_x < width / 2 && right_x > width / 2,
        "sun disc bright peak must track azimuth from left ({left_x}) to right ({right_x}) across width={width}"
    );
}

#[test]
fn sky_atmosphere_respects_reverse_z_depth_without_occluding_foreground() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let width = 64_u32;
    let height = 64_u32;
    let (vertices, indices) = unit_front_quad(0.9);
    inspector
        .upload_mesh(MeshId(77), &vertices, &indices)
        .expect("upload foreground quad");
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 77,
        mesh_id: MeshId(77),
        layer_mask: RenderLayerMask::DEFAULT,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);

    let fov_y_rad = 60.0_f32.to_radians();
    let camera = CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::Perspective { fov_y_rad },
    };
    let view = look_at_rh_glam(
        glam::Vec3::from_array(camera.position),
        glam::Vec3::from_array(camera.target),
        glam::Vec3::from_array(camera.up),
    );
    let proj = perspective_rh_zo_reverse_z_glam(
        fov_y_rad,
        width as f32 / height as f32,
        camera.near,
        camera.far,
    );
    let view_proj = (proj * view).to_cols_array_2d();

    let mut prepass_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    prepass_cfg.cull_mode = CullMode::None;
    prepass_cfg.side_effect = true;

    let mut sky_cfg = SkyAtmosphereConfig::noon();
    sky_cfg.load_existing_color = true;
    sky_cfg.reverse_z = true;

    let fg_marker = [0.25_f32, 0.85_f32, 0.15_f32, 1.0_f32];
    let mut strategy = ForegroundWithSkyStrategy {
        prepass: DepthNormalPrepassPart::new(prepass_cfg).expect("prepass"),
        sky: SkyAtmospherePart::new(sky_cfg).expect("sky"),
        post: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0)).expect("tonemap"),
        view_proj,
        foreground_hdr_color: fg_marker,
    };

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;

    let requests = PassCaptureRequestSet::new()
        .with_canvas("sky_atmosphere", "scene_hdr")
        .with_primary("post_tonemap");
    let report = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("render foreground + reverse-z sky");

    let hdr = report
        .find_capture("sky_atmosphere", Some("scene_hdr"))
        .expect("scene_hdr capture")
        .as_rgba16f_f32()
        .expect("decode scene_hdr");

    // 中心前景像素（Reverse-Z 深度 > 0.0）必须保留前景标记色，不被天空盒覆盖。
    let center_px = hdr[((height / 2) * width + (width / 2)) as usize];
    assert!(
        (center_px[0] - fg_marker[0]).abs() < 0.02
            && (center_px[1] - fg_marker[1]).abs() < 0.02
            && (center_px[2] - fg_marker[2]).abs() < 0.02,
        "foreground center pixel must be preserved by Reverse-Z depth test, got {center_px:?}"
    );

    // 顶部角落背景像素（Reverse-Z 深度 == 0.0）必须由天空盒填充为蓝天（B > R 且明显偏离前景绿色）。
    let top_corner_px = hdr[0];
    assert!(
        top_corner_px.iter().all(|c| c.is_finite() && *c >= 0.0),
        "background sky pixel must be finite"
    );
    assert!(
        top_corner_px[2] > top_corner_px[0] && (top_corner_px[1] - fg_marker[1]).abs() > 0.1,
        "background corner pixel must be rendered by skybox instead of foreground marker, got {top_corner_px:?}"
    );
}

#[test]
fn procedural_ibl_syncs_and_updates_in_place_on_lavapipe() {
    let device = HeadlessDevice::new().expect("headless Lavapipe HeadlessDevice");
    let ctx = device.device_context();
    let command_pool = device.command_pool();

    let noon_sky = SkyAtmosphereConfig::noon();
    let sunset_sky = SkyAtmosphereConfig::sunset();
    let noon_ibl_params = noon_sky.to_ibl_params();
    let sunset_ibl_params = sunset_sky.to_ibl_params();

    let mut ibl = ProceduralIblResources::create_from_sky(ctx, command_pool, &noon_ibl_params)
        .expect("create sky-linked IBL resources");
    assert!(ibl.vram_bytes() > 0);
    let initial_image = ibl.prefilter_env.image;

    // 切换至黄昏太阳方向并原地刷新 GPU 预滤波 Cubemap，验证零句柄重建与零 Vulkan 报错。
    ibl.update_prefilter_from_sky(ctx, command_pool, &sunset_ibl_params)
        .expect("update sky-linked IBL cubemap in place");
    assert_eq!(ibl.prefilter_env.image, initial_image);

    // 同步验证 CPU 端辐射摘要与太阳方位角变化一致且无 NaN/Inf。
    let noon_summary = sample_sky_ibl_summary(&noon_ibl_params);
    let sunset_summary = sample_sky_ibl_summary(&sunset_ibl_params);
    assert!(noon_summary.zenith_radiance[2] > noon_summary.zenith_radiance[0]);
    assert!(sunset_summary.horizon_radiance[0] > sunset_summary.horizon_radiance[2]);

    let rotated = SkyIblParams::from_sun_direction([-0.75, 0.45, -0.48], 1.0);
    let toward_sun = evaluate_sky_ibl_radiance(&rotated, [-0.75, 0.45, -0.48]);
    let away_sun = evaluate_sky_ibl_radiance(&rotated, [0.75, 0.45, 0.48]);
    assert!(toward_sun[0] > away_sun[0]);

    unsafe {
        let _ = ctx.device.device_wait_idle();
    }
    ibl.destroy(&ctx.device);
}
