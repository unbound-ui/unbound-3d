//! Mesa Lavapipe 无头端到端量化回归测试：验证多级 HDR Bloom 降升采样链与 ACES Filmic Tonemap 后处理（Issue #200）。
//!
//! 全程仅依赖 `unbound-3d-core`、`unbound-3d-render` 公开原语与 `unbound-3d-pipelines`，
//! 零 `ash` 依赖，在 Lavapipe 上定量验证：
//! 1. 强发光点光源在暗背景上的光晕扩散半径、径向衰减、多级金字塔扩散宽度、`intensity` 线性缩放与暗角无污染；
//! 2. Soft Knee 软膝阈值在 `[threshold - knee, threshold]` 过渡带平滑提取亮部能量；
//! 3. `bloom_enabled = false` 时跳过所有 Bloom Pass、与 `intensity = 0.0` 逐像素零偏移一致，并精确满足 `SrgbEncodedUnorm8` 契约；
//! 4. 运行时 `set_config` 动态切换、`NaN`/`±Inf` 极端输入清洗与跨帧逐字节确定性（零闪烁）。

use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_pipelines::{
    BloomTonemapConfig, BloomTonemapPart, IntermediateCaptureInspector, PassCaptureRequestSet,
};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, DepthState, DrawCommand, DrawPrimitive, GraphicsPipelineDesc,
    LoadOp, OutputColorContract, PassCommand, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, PolygonMode, PrimitiveTopology, RenderResult, RenderStrategy,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderReflectionDesc, ShaderStage, StencilState, StoreOp,
    StrategyFrameInput, StrategyFramePlan, VertexInputLayout,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PatternPushConstants {
    bg_and_mode: [f32; 4],
    spot_and_radius: [f32; 4],
    center_and_mid: [f32; 4],
}

impl PatternPushConstants {
    fn point_source(bg: [f32; 3], spot: [f32; 3], radius: f32) -> Self {
        Self {
            bg_and_mode: [bg[0], bg[1], bg[2], 0.0],
            spot_and_radius: [spot[0], spot[1], spot[2], radius],
            center_and_mid: [0.5, 0.5, 0.0, 0.0],
        }
    }

    fn uniform_hdr(rgb: [f32; 3]) -> Self {
        Self {
            bg_and_mode: [rgb[0], rgb[1], rgb[2], 1.0],
            spot_and_radius: [0.0; 4],
            center_and_mid: [0.5, 0.5, 0.0, 0.0],
        }
    }

    fn poisoned_nan_inf(bg: [f32; 3], spot: [f32; 3], radius: f32) -> Self {
        Self {
            bg_and_mode: [bg[0], bg[1], bg[2], 2.0],
            spot_and_radius: [spot[0], spot[1], spot[2], radius],
            center_and_mid: [0.5, 0.5, 0.0, 0.0],
        }
    }
}

fn build_hdr_pattern_pipeline() -> ShaderPipelineDesc {
    let push_constant_size = core::mem::size_of::<PatternPushConstants>() as u32;
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: TEST_FULLSCREEN_VERT_SPV.to_vec(),
            source_label: "test_fullscreen.vert".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: TEST_HDR_PATTERN_FRAG_SPV.to_vec(),
            source_label: "test_hdr_pattern.frag".to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size,
                workgroup_size: [0, 0, 0],
                bindings: Vec::new(),
            },
        }),
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE],
        color_formats: vec![CanvasFormat::Rgba16Float],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size,
    })
}

/// 使用程序化全屏 HDR 图样驱动 `BloomTonemapPart` 的独立测试策略。
struct HdrPatternBloomStrategy {
    pattern: PatternPushConstants,
    part: BloomTonemapPart,
}

impl RenderStrategy for HdrPatternBloomStrategy {
    fn name(&self) -> &'static str {
        "test_hdr_pattern_bloom_tonemap"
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
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let pattern_pipeline = plan.add_pipeline(build_hdr_pattern_pipeline());
        plan.add_pass(PassDesc {
            name: "hdr_pattern_source".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: hdr_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: pattern_pipeline,
                push_constants: bytemuck::bytes_of(&self.pattern).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        let output_canvas = plan.output_canvas;
        let _outputs = self.part.attach(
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

/// 计算指定归一化半径环带内 RGBA8 图像的平均感知亮度（0..=255）。
fn ring_mean_luma(rgba: &[u8], width: u32, height: u32, r_min: f32, r_max: f32) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let dist = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            if dist >= r_min && dist <= r_max {
                let idx = ((y * width + x) * 4) as usize;
                let luma = 0.2126 * f64::from(rgba[idx])
                    + 0.7152 * f64::from(rgba[idx + 1])
                    + 0.0722 * f64::from(rgba[idx + 2]);
                sum += luma;
                count += 1;
            }
        }
    }
    assert!(count > 0, "ring [{r_min}, {r_max}] must contain pixels");
    (sum / count as f64) as f32
}

/// 计算左上角暗区（`10x10`）的平均感知亮度。
fn corner_mean_luma(rgba: &[u8], width: u32, patch_size: u32) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for y in 0..patch_size {
        for x in 0..patch_size {
            let idx = ((y * width + x) * 4) as usize;
            let luma = 0.2126 * f64::from(rgba[idx])
                + 0.7152 * f64::from(rgba[idx + 1])
                + 0.0722 * f64::from(rgba[idx + 2]);
            sum += luma;
            count += 1;
        }
    }
    (sum / count as f64) as f32
}

/// CPU 侧 ACES Filmic + sRGB 编码参考实现，用于校验 `SrgbEncodedUnorm8` 契约精度。
fn cpu_aces_srgb_u8(hdr: [f32; 3], exposure: f32) -> [u8; 3] {
    let mut out = [0_u8; 3];
    for (i, &c) in hdr.iter().enumerate() {
        let x = (c.max(0.0)) * exposure;
        let mapped = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0);
        let srgb = if mapped <= 0.0031308 {
            mapped * 12.92
        } else {
            1.055 * mapped.powf(1.0 / 2.4) - 0.055
        };
        out[i] = (srgb.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    out
}

#[test]
fn bloom_point_source_halo_diffusion_intensity_scaling_and_dark_corner_preservation() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let width = 128_u32;
    let height = 128_u32;
    let input = StrategyFrameInput::new(width, height);
    let pattern = PatternPushConstants::point_source([0.02, 0.02, 0.02], [16.0, 12.0, 6.0], 0.04);

    let mut strat_off = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0))
            .expect("valid tonemap-only config"),
    };
    let mut strat_low = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
            1.0, 0.5, 0.3, 4, 1.0,
        ))
        .expect("valid low bloom config"),
    };
    let mut strat_high = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
            1.0, 0.5, 0.9, 4, 1.0,
        ))
        .expect("valid high bloom config"),
    };
    let mut strat_mip1 = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
            1.0, 0.5, 0.9, 1, 1.0,
        ))
        .expect("valid single-mip bloom config"),
    };

    let req_final = PassCaptureRequestSet::new().with_primary("post_tonemap");
    let req_pyramid = PassCaptureRequestSet::new()
        .with_canvas("post_bloom_extract", "post_bloom_bright")
        .with_canvas("post_bloom_extract_downsample_1", "post_bloom_bright_mip_1")
        .with_canvas("post_bloom_blur", "post_bloom_blurred")
        .with_primary("post_tonemap");

    let rep_off = inspector
        .capture_strategy(&mut strat_off, &input, &req_final)
        .expect("capture bloom off");
    let rep_low = inspector
        .capture_strategy(&mut strat_low, &input, &req_final)
        .expect("capture bloom low");
    let rep_high = inspector
        .capture_strategy(&mut strat_high, &input, &req_pyramid)
        .expect("capture bloom high");
    let rep_mip1 = inspector
        .capture_strategy(&mut strat_mip1, &input, &req_final)
        .expect("capture bloom mip1");

    // 校验多级金字塔中间画布尺寸与有限性（半分辨率 64x64、四分之一分辨率 32x32）。
    let bright_cap = rep_high
        .find_capture("post_bloom_extract", Some("post_bloom_bright"))
        .expect("bloom bright capture");
    assert_eq!((bright_cap.width, bright_cap.height), (64, 64));
    let mip1_cap = rep_high
        .find_capture(
            "post_bloom_extract_downsample_1",
            Some("post_bloom_bright_mip_1"),
        )
        .expect("bloom downsample mip 1 capture");
    assert_eq!((mip1_cap.width, mip1_cap.height), (32, 32));
    let blurred_cap = rep_high
        .find_capture("post_bloom_blur", Some("post_bloom_blurred"))
        .expect("bloom blurred capture");
    assert_eq!((blurred_cap.width, blurred_cap.height), (64, 64));

    for cap in [bright_cap, mip1_cap, blurred_cap] {
        let pixels = cap.as_rgba16f_f32().expect("intermediate rgba16f");
        assert!(
            pixels
                .iter()
                .all(|px| px.iter().all(|c| c.is_finite() && *c >= 0.0)),
            "intermediate bloom canvas must contain finite non-negative values"
        );
    }

    let img_off = rep_off
        .find_capture("post_tonemap", Some("output_color"))
        .expect("off output");
    let img_low = rep_low
        .find_capture("post_tonemap", Some("output_color"))
        .expect("low output");
    let img_high = rep_high
        .find_capture("post_tonemap", Some("output_color"))
        .expect("high output");
    let img_mip1 = rep_mip1
        .find_capture("post_tonemap", Some("output_color"))
        .expect("mip1 output");

    // 1. 光晕扩散与强度缩放：点光源外围近环带 [0.06, 0.14] 满足 high > low > off。
    let ring_off = ring_mean_luma(&img_off.raw_bytes, width, height, 0.06, 0.14);
    let ring_low = ring_mean_luma(&img_low.raw_bytes, width, height, 0.06, 0.14);
    let ring_high = ring_mean_luma(&img_high.raw_bytes, width, height, 0.06, 0.14);
    assert!(
        ring_low > ring_off + 2.0,
        "bloom low ({ring_low}) must lift halo ring above tonemap-only ({ring_off})"
    );
    assert!(
        ring_high > ring_low + 2.0,
        "bloom high ({ring_high}) must scale halo ring above bloom low ({ring_low})"
    );

    // 2. 径向自然衰减：内环 > 外环 > 暗角。
    let inner_high = ring_mean_luma(&img_high.raw_bytes, width, height, 0.06, 0.11);
    let outer_high = ring_mean_luma(&img_high.raw_bytes, width, height, 0.16, 0.24);
    let corner_high = corner_mean_luma(&img_high.raw_bytes, width, 10);
    assert!(
        inner_high > outer_high && outer_high > corner_high,
        "halo must decay radially: inner={inner_high}, outer={outer_high}, corner={corner_high}"
    );

    // 3. 多级降升采样金字塔扩散半径：4 级金字塔在远环 [0.12, 0.24] 的扩散能量显著高于单级模糊。
    let far_mip4 = ring_mean_luma(&img_high.raw_bytes, width, height, 0.12, 0.24);
    let far_mip1 = ring_mean_luma(&img_mip1.raw_bytes, width, height, 0.12, 0.24);
    assert!(
        far_mip4 > far_mip1 + 1.0,
        "4-level bloom pyramid ({far_mip4}) must diffuse wider than 1-level blur ({far_mip1})"
    );

    // 4. 暗区无污染：远离点光源的左上暗角与关闭 Bloom 基线偏差 <= 2.0 u8。
    let corner_off = corner_mean_luma(&img_off.raw_bytes, width, 10);
    assert!(
        (corner_high - corner_off).abs() <= 2.0,
        "dark corner must not be polluted by bloom: high={corner_high}, off={corner_off}"
    );
}

#[test]
fn bloom_soft_knee_threshold_transitions_smoothly_below_threshold() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let input = StrategyFrameInput::new(64, 64);
    // 亮度 0.85 位于硬阈值 1.0 以下，但落在 soft knee 过渡带 [0.5, 1.5] 内。
    let pattern = PatternPushConstants::uniform_hdr([0.85, 0.85, 0.85]);

    let mut hard_knee = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
            1.0, 0.0, 0.6, 3, 1.0,
        ))
        .expect("valid hard-knee config"),
    };
    let mut soft_knee = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
            1.0, 0.5, 0.6, 3, 1.0,
        ))
        .expect("valid soft-knee config"),
    };

    let reqs = PassCaptureRequestSet::new()
        .with_canvas("post_bloom_extract", "post_bloom_bright")
        .with_primary("post_tonemap");

    let rep_hard = inspector
        .capture_strategy(&mut hard_knee, &input, &reqs)
        .expect("capture hard knee");
    let rep_soft = inspector
        .capture_strategy(&mut soft_knee, &input, &reqs)
        .expect("capture soft knee");

    let hard_bright = rep_hard
        .find_capture("post_bloom_extract", Some("post_bloom_bright"))
        .expect("hard bright")
        .as_rgba16f_f32()
        .expect("hard bright f32");
    let soft_bright = rep_soft
        .find_capture("post_bloom_extract", Some("post_bloom_bright"))
        .expect("soft bright")
        .as_rgba16f_f32()
        .expect("soft bright f32");

    assert!(
        hard_bright[0][0] < 1e-4,
        "hard knee (0.0) must extract zero below threshold, got {:?}",
        hard_bright[0]
    );
    assert!(
        soft_bright[0][0] > 0.02 && soft_bright[0][0] < 0.85,
        "soft knee (0.5) must smoothly extract partial energy below threshold, got {:?}",
        soft_bright[0]
    );

    let hard_out = rep_hard
        .find_capture("post_tonemap", Some("output_color"))
        .expect("hard output");
    let soft_out = rep_soft
        .find_capture("post_tonemap", Some("output_color"))
        .expect("soft output");
    assert!(
        soft_out.raw_bytes[0] > hard_out.raw_bytes[0],
        "soft knee output ({}) must exceed hard knee output ({}) in transition band",
        soft_out.raw_bytes[0],
        hard_out.raw_bytes[0]
    );
}

#[test]
fn bloom_disabled_matches_zero_intensity_and_cpu_aces_srgb_contract() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let input = StrategyFrameInput::new(64, 64);
    let hdr_rgb = [2.4_f32, 1.2_f32, 0.35_f32];
    let exposure = 0.8_f32;
    let pattern = PatternPushConstants::uniform_hdr(hdr_rgb);

    let mut disabled = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(exposure))
            .expect("valid tonemap-only config"),
    };
    let mut zero_intensity = HdrPatternBloomStrategy {
        pattern,
        part: BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
            0.5, 0.5, 0.0, 4, exposure,
        ))
        .expect("valid zero-intensity bloom config"),
    };

    let reqs = PassCaptureRequestSet::new().with_primary("post_tonemap");
    let rep_disabled = inspector
        .capture_strategy(&mut disabled, &input, &reqs)
        .expect("capture bloom disabled");
    let rep_zero = inspector
        .capture_strategy(&mut zero_intensity, &input, &reqs)
        .expect("capture zero-intensity bloom");

    // 确认关闭 Bloom 时未调度任何 Bloom Pass。
    let pass_names: Vec<&str> = rep_disabled
        .diagnostics
        .passes
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert!(
        pass_names.iter().all(|name| !name.contains("bloom")),
        "bloom_enabled=false must skip all bloom passes, got {pass_names:?}"
    );

    // 确认逐像素零偏移。
    let out_disabled = rep_disabled
        .find_capture("post_tonemap", Some("output_color"))
        .expect("disabled output");
    let out_zero = rep_zero
        .find_capture("post_tonemap", Some("output_color"))
        .expect("zero-intensity output");
    let max_delta = out_disabled
        .raw_bytes
        .iter()
        .zip(out_zero.raw_bytes.iter())
        .map(|(&a, &b)| a.abs_diff(b))
        .max()
        .unwrap_or(0);
    assert_eq!(
        max_delta, 0,
        "bloom_enabled=false must match bloom_intensity=0.0 with zero pixel drift"
    );

    // 校验 `OutputColorContract::SrgbEncodedUnorm8` ACES + sRGB 精度（误差 <= 1 u8）。
    let expected = cpu_aces_srgb_u8(hdr_rgb, exposure);
    for ch in 0..3 {
        let actual = out_disabled.raw_bytes[ch];
        assert!(
            actual.abs_diff(expected[ch]) <= 1,
            "channel {ch} mismatch: actual={actual}, expected={}",
            expected[ch]
        );
    }
    assert_eq!(out_disabled.raw_bytes[3], 255);
}

#[test]
fn bloom_runtime_toggle_and_nan_inf_sanitization_and_frame_determinism() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let input = StrategyFrameInput::new(64, 64);
    let mut strategy = HdrPatternBloomStrategy {
        pattern: PatternPushConstants::poisoned_nan_inf([0.03, 0.03, 0.03], [12.0, 8.0, 4.0], 0.05),
        part: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0))
            .expect("valid initial config"),
    };

    let req_final = PassCaptureRequestSet::new().with_primary("post_tonemap");
    let req_bloom = PassCaptureRequestSet::new()
        .with_canvas("post_bloom_extract", "post_bloom_bright")
        .with_canvas("post_bloom_blur", "post_bloom_blurred")
        .with_primary("post_tonemap");

    // 第 1 帧：关闭 Bloom（含 NaN/Inf 毒化输入，验证清洗与基线）。
    let rep_off_1 = inspector
        .capture_strategy(&mut strategy, &input, &req_final)
        .expect("capture off frame 1");
    let bytes_off_1 = rep_off_1
        .find_capture("post_tonemap", Some("output_color"))
        .expect("off frame 1 output")
        .raw_bytes
        .clone();

    // 运行时切换开启 4 级 Bloom：验证连续两帧逐字节一致且所有中间画布零 NaN/Inf。
    strategy
        .part
        .set_config(BloomTonemapConfig::with_bloom_pyramid(
            1.0, 0.5, 0.75, 4, 1.0,
        ))
        .expect("enable bloom at runtime");
    let rep_on_1 = inspector
        .capture_strategy(&mut strategy, &input, &req_bloom)
        .expect("capture on frame 1");
    let rep_on_2 = inspector
        .capture_strategy(&mut strategy, &input, &req_bloom)
        .expect("capture on frame 2");

    for canvas_pair in [
        ("post_bloom_extract", "post_bloom_bright"),
        ("post_bloom_blur", "post_bloom_blurred"),
    ] {
        let cap = rep_on_1
            .find_capture(canvas_pair.0, Some(canvas_pair.1))
            .expect("intermediate capture present");
        let pixels = cap.as_rgba16f_f32().expect("intermediate rgba16f");
        assert!(
            pixels
                .iter()
                .all(|px| px.iter().all(|c| c.is_finite() && *c >= 0.0)),
            "NaN/Inf poison must be sanitized in {}",
            canvas_pair.1
        );
    }

    let bytes_on_1 = &rep_on_1
        .find_capture("post_tonemap", Some("output_color"))
        .expect("on frame 1 output")
        .raw_bytes;
    let bytes_on_2 = &rep_on_2
        .find_capture("post_tonemap", Some("output_color"))
        .expect("on frame 2 output")
        .raw_bytes;
    assert_eq!(
        bytes_on_1, bytes_on_2,
        "repeated bloom frames must be bit-for-bit deterministic (zero flicker)"
    );
    assert_ne!(
        &bytes_off_1, bytes_on_1,
        "enabling bloom at runtime must alter bright point-source output"
    );

    // 运行时再次关闭 Bloom：必须逐字节还原基线。
    strategy
        .part
        .set_config(BloomTonemapConfig::tonemap_only(1.0))
        .expect("disable bloom at runtime");
    let rep_off_2 = inspector
        .capture_strategy(&mut strategy, &input, &req_final)
        .expect("capture off frame 2");
    let bytes_off_2 = &rep_off_2
        .find_capture("post_tonemap", Some("output_color"))
        .expect("off frame 2 output")
        .raw_bytes;
    assert_eq!(
        &bytes_off_1, bytes_off_2,
        "disabling bloom at runtime must restore exact tonemap-only baseline"
    );
}

/// 测试用全屏三角形顶点着色器 SPIR-V。
const TEST_FULLSCREEN_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000032, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000017, 0x0000001c, 0x00000027,
    0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
    0x0000000c, 0x00736f70, 0x00060005, 0x00000017, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865,
    0x00040005, 0x0000001c, 0x76755f76, 0x00000000, 0x00060005, 0x00000025, 0x505f6c67, 0x65567265,
    0x78657472, 0x00000000, 0x00060006, 0x00000025, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69,
    0x00070006, 0x00000025, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006,
    0x00000025, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000025,
    0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000027, 0x00000000,
    0x00040047, 0x00000017, 0x0000000b, 0x0000002a, 0x00040047, 0x0000001c, 0x0000001e, 0x00000000,
    0x00030047, 0x00000025, 0x00000002, 0x00050048, 0x00000025, 0x00000000, 0x0000000b, 0x00000000,
    0x00050048, 0x00000025, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000025, 0x00000002,
    0x0000000b, 0x00000003, 0x00050048, 0x00000025, 0x00000003, 0x0000000b, 0x00000004, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b,
    0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a, 0x00000007, 0x00000009, 0x00040020,
    0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006, 0x0000000d, 0xbf800000, 0x0005002c,
    0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x40400000,
    0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007, 0x00000011,
    0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012, 0x0000000e, 0x00000010, 0x00000011,
    0x00040020, 0x00000013, 0x00000007, 0x00000007, 0x00040015, 0x00000015, 0x00000020, 0x00000001,
    0x00040020, 0x00000016, 0x00000001, 0x00000015, 0x0004003b, 0x00000016, 0x00000017, 0x00000001,
    0x00040020, 0x0000001b, 0x00000003, 0x00000007, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000003,
    0x0004002b, 0x00000006, 0x0000001e, 0x3f000000, 0x00040017, 0x00000022, 0x00000006, 0x00000004,
    0x0004002b, 0x00000008, 0x00000023, 0x00000001, 0x0004001c, 0x00000024, 0x00000006, 0x00000023,
    0x0006001e, 0x00000025, 0x00000022, 0x00000006, 0x00000024, 0x00000024, 0x00040020, 0x00000026,
    0x00000003, 0x00000025, 0x0004003b, 0x00000026, 0x00000027, 0x00000003, 0x0004002b, 0x00000015,
    0x00000028, 0x00000000, 0x0004002b, 0x00000006, 0x0000002a, 0x00000000, 0x0004002b, 0x00000006,
    0x0000002b, 0x3f800000, 0x00040020, 0x0000002f, 0x00000003, 0x00000022, 0x0005002c, 0x00000007,
    0x00000031, 0x0000001e, 0x0000001e, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c,
    0x00000012, 0x0004003d, 0x00000015, 0x00000018, 0x00000017, 0x00050041, 0x00000013, 0x00000019,
    0x0000000c, 0x00000018, 0x0004003d, 0x00000007, 0x0000001a, 0x00000019, 0x0005008e, 0x00000007,
    0x0000001f, 0x0000001a, 0x0000001e, 0x00050081, 0x00000007, 0x00000021, 0x0000001f, 0x00000031,
    0x0003003e, 0x0000001c, 0x00000021, 0x00050051, 0x00000006, 0x0000002c, 0x0000001a, 0x00000000,
    0x00050051, 0x00000006, 0x0000002d, 0x0000001a, 0x00000001, 0x00070050, 0x00000022, 0x0000002e,
    0x0000002c, 0x0000002d, 0x0000002a, 0x0000002b, 0x00050041, 0x0000002f, 0x00000030, 0x00000027,
    0x00000028, 0x0003003e, 0x00000030, 0x0000002e, 0x000100fd, 0x00010038,
];

/// 测试用 HDR 点光源与异常值图样片元着色器 SPIR-V。
const TEST_HDR_PATTERN_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000093, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001c, 0x00000031,
    0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
    0x6e69616d, 0x00000000, 0x00050005, 0x0000000a, 0x74746150, 0x506e7265, 0x00687375, 0x00060006,
    0x0000000a, 0x00000000, 0x615f6762, 0x6d5f646e, 0x0065646f, 0x00070006, 0x0000000a, 0x00000001,
    0x746f7073, 0x646e615f, 0x6461725f, 0x00737569, 0x00070006, 0x0000000a, 0x00000002, 0x746e6563,
    0x615f7265, 0x6d5f646e, 0x00006469, 0x00030005, 0x0000000c, 0x00006370, 0x00040005, 0x0000001c,
    0x76755f76, 0x00000000, 0x00040005, 0x00000031, 0x6f635f6f, 0x00726f6c, 0x00030047, 0x0000000a,
    0x00000002, 0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000a,
    0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x0000000a, 0x00000002, 0x00000023, 0x00000020,
    0x00040047, 0x0000001c, 0x0000001e, 0x00000000, 0x00040047, 0x00000031, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000009, 0x00000006, 0x00000004, 0x0005001e, 0x0000000a, 0x00000009, 0x00000009,
    0x00000009, 0x00040020, 0x0000000b, 0x00000009, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
    0x00000009, 0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e,
    0x00000000, 0x00040015, 0x0000000f, 0x00000020, 0x00000000, 0x0004002b, 0x0000000f, 0x00000010,
    0x00000003, 0x00040020, 0x00000011, 0x00000009, 0x00000006, 0x00020014, 0x00000014, 0x0004002b,
    0x00000006, 0x00000016, 0x3fc00000, 0x00040017, 0x0000001a, 0x00000006, 0x00000002, 0x00040020,
    0x0000001b, 0x00000001, 0x0000001a, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b,
    0x0000000f, 0x0000001d, 0x00000000, 0x00040020, 0x0000001e, 0x00000001, 0x00000006, 0x0004002b,
    0x00000006, 0x00000021, 0x3f400000, 0x0004002b, 0x0000000f, 0x00000026, 0x00000001, 0x0004002b,
    0x00000006, 0x00000029, 0x3e800000, 0x0004002b, 0x00000006, 0x0000002f, 0x00000000, 0x00040020,
    0x00000030, 0x00000003, 0x00000009, 0x0004003b, 0x00000030, 0x00000031, 0x00000003, 0x0004002b,
    0x00000006, 0x00000035, 0x3f800000, 0x0004002b, 0x00000006, 0x0000003e, 0x3f000000, 0x00040020,
    0x00000046, 0x00000009, 0x00000009, 0x0004002b, 0x0000000d, 0x00000051, 0x00000002, 0x0004002b,
    0x0000000d, 0x00000056, 0x00000001, 0x0004002b, 0x00000006, 0x00000070, 0x3e4ccccd, 0x0004002b,
    0x00000006, 0x00000071, 0x3f4ccccd, 0x0005002c, 0x0000001a, 0x00000072, 0x00000070, 0x00000071,
    0x0004002b, 0x0000000f, 0x00000079, 0x00000002, 0x0004002b, 0x00000006, 0x0000008f, 0x7fc00000,
    0x0004002b, 0x00000006, 0x00000090, 0x7f800000, 0x0004002b, 0x00000006, 0x00000091, 0xff800000,
    0x0007002c, 0x00000009, 0x00000092, 0x0000008f, 0x00000090, 0x00000091, 0x00000035, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x000300f7, 0x00000089,
    0x00000000, 0x000300fb, 0x0000001d, 0x0000008a, 0x000200f8, 0x0000008a, 0x00060041, 0x00000011,
    0x00000012, 0x0000000c, 0x0000000e, 0x00000010, 0x0004003d, 0x00000006, 0x00000013, 0x00000012,
    0x000500ba, 0x00000014, 0x00000017, 0x00000013, 0x00000016, 0x000300f7, 0x00000019, 0x00000000,
    0x000400fa, 0x00000017, 0x00000018, 0x00000019, 0x000200f8, 0x00000018, 0x00050041, 0x0000001e,
    0x0000001f, 0x0000001c, 0x0000001d, 0x0004003d, 0x00000006, 0x00000020, 0x0000001f, 0x000500ba,
    0x00000014, 0x00000022, 0x00000020, 0x00000021, 0x000200f9, 0x00000019, 0x000200f8, 0x00000019,
    0x000700f5, 0x00000014, 0x00000023, 0x00000017, 0x0000008a, 0x00000022, 0x00000018, 0x000300f7,
    0x00000025, 0x00000000, 0x000400fa, 0x00000023, 0x00000024, 0x00000025, 0x000200f8, 0x00000024,
    0x00050041, 0x0000001e, 0x00000027, 0x0000001c, 0x00000026, 0x0004003d, 0x00000006, 0x00000028,
    0x00000027, 0x000500b8, 0x00000014, 0x0000002a, 0x00000028, 0x00000029, 0x000200f9, 0x00000025,
    0x000200f8, 0x00000025, 0x000700f5, 0x00000014, 0x0000002b, 0x00000023, 0x00000019, 0x0000002a,
    0x00000024, 0x000300f7, 0x0000002d, 0x00000000, 0x000400fa, 0x0000002b, 0x0000002c, 0x0000002d,
    0x000200f8, 0x0000002c, 0x0003003e, 0x00000031, 0x00000092, 0x000200f9, 0x00000089, 0x000200f8,
    0x0000002d, 0x000500ba, 0x00000014, 0x0000003f, 0x00000013, 0x0000003e, 0x000500b8, 0x00000014,
    0x00000041, 0x00000013, 0x00000016, 0x000500a7, 0x00000014, 0x00000042, 0x0000003f, 0x00000041,
    0x000300f7, 0x00000044, 0x00000000, 0x000400fa, 0x00000042, 0x00000043, 0x00000044, 0x000200f8,
    0x00000043, 0x00050041, 0x00000046, 0x00000047, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000009,
    0x00000048, 0x00000047, 0x00050051, 0x00000006, 0x0000004a, 0x00000048, 0x00000000, 0x00050051,
    0x00000006, 0x0000004b, 0x00000048, 0x00000001, 0x00050051, 0x00000006, 0x0000004c, 0x00000048,
    0x00000002, 0x00070050, 0x00000009, 0x0000004d, 0x0000004a, 0x0000004b, 0x0000004c, 0x00000035,
    0x0003003e, 0x00000031, 0x0000004d, 0x000200f9, 0x00000089, 0x000200f8, 0x00000044, 0x00050041,
    0x00000046, 0x00000052, 0x0000000c, 0x00000051, 0x0004003d, 0x00000009, 0x00000053, 0x00000052,
    0x0007004f, 0x0000001a, 0x00000054, 0x00000053, 0x00000053, 0x00000000, 0x00000001, 0x00060041,
    0x00000011, 0x00000057, 0x0000000c, 0x00000056, 0x00000010, 0x0004003d, 0x00000006, 0x00000058,
    0x00000057, 0x0004003d, 0x0000001a, 0x00000059, 0x0000001c, 0x0007000c, 0x00000006, 0x0000005b,
    0x00000001, 0x00000043, 0x00000059, 0x00000054, 0x000500bc, 0x00000014, 0x0000005d, 0x0000005b,
    0x00000058, 0x000300f7, 0x0000005f, 0x00000000, 0x000400fa, 0x0000005d, 0x0000005e, 0x0000005f,
    0x000200f8, 0x0000005e, 0x00050041, 0x00000046, 0x00000060, 0x0000000c, 0x00000056, 0x0004003d,
    0x00000009, 0x00000061, 0x00000060, 0x00050051, 0x00000006, 0x00000063, 0x00000061, 0x00000000,
    0x00050051, 0x00000006, 0x00000064, 0x00000061, 0x00000001, 0x00050051, 0x00000006, 0x00000065,
    0x00000061, 0x00000002, 0x00070050, 0x00000009, 0x00000066, 0x00000063, 0x00000064, 0x00000065,
    0x00000035, 0x0003003e, 0x00000031, 0x00000066, 0x000200f9, 0x00000089, 0x000200f8, 0x0000005f,
    0x00060041, 0x00000011, 0x00000069, 0x0000000c, 0x00000051, 0x00000010, 0x0004003d, 0x00000006,
    0x0000006a, 0x00000069, 0x000500ba, 0x00000014, 0x0000006c, 0x0000006a, 0x0000002f, 0x000300f7,
    0x0000006e, 0x00000000, 0x000400fa, 0x0000006c, 0x0000006d, 0x0000006e, 0x000200f8, 0x0000006d,
    0x0007000c, 0x00000006, 0x00000073, 0x00000001, 0x00000043, 0x00000059, 0x00000072, 0x000500bc,
    0x00000014, 0x00000075, 0x00000073, 0x0000006a, 0x000200f9, 0x0000006e, 0x000200f8, 0x0000006e,
    0x000700f5, 0x00000014, 0x00000076, 0x0000006c, 0x0000005f, 0x00000075, 0x0000006d, 0x000300f7,
    0x00000078, 0x00000000, 0x000400fa, 0x00000076, 0x00000077, 0x00000078, 0x000200f8, 0x00000077,
    0x00060041, 0x00000011, 0x0000007a, 0x0000000c, 0x00000051, 0x00000079, 0x0004003d, 0x00000006,
    0x0000007b, 0x0000007a, 0x00070050, 0x00000009, 0x00000080, 0x0000007b, 0x0000007b, 0x0000007b,
    0x00000035, 0x0003003e, 0x00000031, 0x00000080, 0x000200f9, 0x00000089, 0x000200f8, 0x00000078,
    0x00050041, 0x00000046, 0x00000082, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000009, 0x00000083,
    0x00000082, 0x00050051, 0x00000006, 0x00000085, 0x00000083, 0x00000000, 0x00050051, 0x00000006,
    0x00000086, 0x00000083, 0x00000001, 0x00050051, 0x00000006, 0x00000087, 0x00000083, 0x00000002,
    0x00070050, 0x00000009, 0x00000088, 0x00000085, 0x00000086, 0x00000087, 0x00000035, 0x0003003e,
    0x00000031, 0x00000088, 0x000200f9, 0x00000089, 0x000200f8, 0x00000089, 0x000100fd, 0x00010038,
];
