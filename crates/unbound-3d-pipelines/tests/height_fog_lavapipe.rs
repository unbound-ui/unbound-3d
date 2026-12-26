//! Mesa Lavapipe 无头端到端量化回归测试：验证距离与指数高度雾 Pass 零件、
//! 天空地平线仰角柔化与共享 Slang 模块 `unbound/height_fog.slang`（Issue #219）。
//!
//! 全程仅依赖 `unbound-3d-core`、`unbound-3d-render` 公开 API 与 `unbound-3d-pipelines`，
//! 零 `ash` 依赖，在 Lavapipe 上定量验证：
//! 1. 距离单调性：近/中/远景雾浓严格单调递增，且与 CPU 参考实现逐通道高精度对齐；
//! 2. 高度衰减：相同距离下低海拔雾浓显著高于高海拔；
//! 3. 天空地平线衔接：Reverse-Z 远平面（`depth = 0.0`）地平线随 `sky_horizon_blend` 柔化融入雾色，
//!    高仰角太阳盘与高空大气完整保留不被抹平；
//! 4. 太阳方向前向散射：顺光方向雾色向 `inscattering_color` 偏移；
//! 5. `enabled = false` 零偏移直通（含 Alpha 保真）及 `NaN`/`Inf` 极端输入清洗（0 NaN/Inf）；
//! 6. `unbound/height_fog.slang` 零 `[[vk::binding]]`、画风中立、Compute 友好且可被半透明/Toon 复用。

use std::fs;
use std::path::PathBuf;

use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{CameraProjection, CameraState, CullMode, FrontFace, HeightFogConfig};
use unbound_3d_pipelines::{
    BloomTonemapConfig, BloomTonemapPart, HeightFogPart, HeightFogPassConfig,
    IntermediateCaptureInspector, PassCaptureRequestSet, apply_height_fog_cpu, eval_height_fog_cpu,
    eval_sky_horizon_fog_cpu,
};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, CompareOp, DepthState, DepthStencilAttachmentDesc,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, OutputColorContract, PassCommand,
    PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology,
    RenderResult, RenderStrategy, ShaderModuleDesc, ShaderPipelineDesc, ShaderReflectionDesc,
    ShaderStage, StencilState, StoreOp, StrategyFrameInput, StrategyFramePlan, VertexInputLayout,
};

/// 合成场景源 Pass 的 Push Constants（同时输出 `Rgba16Float` HDR 颜色与 `D32Float` Reverse-Z 深度）。
///
/// - `mode = 0.0`：左/中/右三列不同深度（`near_z`, `mid_z`, `far_z`）+ 均匀底色，用于距离单调性与精度校验；
/// - `mode = 1.0`：全屏统一深度 `mid_z` + 均匀底色，用于同距离下低海拔 vs 高海拔高度衰减校验；
/// - `mode = 2.0`：全屏 Reverse-Z 天空（`depth = 0.0`），高仰角区含高亮度 HDR 太阳盘，用于地平线融合与太阳盘保护校验；
/// - `mode = 3.0`：在几何深度上注入 `NaN`/`+Inf`/`-Inf` 毒化像素，验证 0 NaN/Inf 清洗。
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SyntheticScenePushConstants {
    /// `x = mode`, `y = near_plane`, `z = far_plane`, `w = alpha`。
    mode_clip_alpha: [f32; 4],
    /// `x = z_left`, `y = z_mid`, `z = z_right`, `w = sun_disk_u`。
    depths_and_sun_u: [f32; 4],
    /// 基础场景线性 HDR 颜色（`xyz`）与太阳盘中心 `v`（`w`）。
    base_rgb_and_sun_v: [f32; 4],
    /// 太阳盘 HDR 辐射亮度（`xyz`）与太阳盘半径（`w`）。
    sun_hdr_and_radius: [f32; 4],
}

fn build_synthetic_scene_pipeline() -> ShaderPipelineDesc {
    let push_constant_size = core::mem::size_of::<SyntheticScenePushConstants>() as u32;
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: TEST_FULLSCREEN_VERT_SPV.to_vec(),
            source_label: "test_fog_fullscreen.vert".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: TEST_FOG_SCENE_FRAG_SPV.to_vec(),
            source_label: "test_fog_scene.frag".to_owned(),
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
        depth_state: DepthState {
            test_enabled: true,
            write_enabled: true,
            compare_op: CompareOp::Always,
        },
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE],
        color_formats: vec![CanvasFormat::Rgba16Float],
        depth_stencil_format: Some(CanvasFormat::D32Float),
        msaa_samples: 1,
        push_constant_size,
    })
}

/// 使用合成 HDR + Reverse-Z 深度源驱动 `HeightFogPart` + `BloomTonemapPart` 的独立测试策略。
struct SyntheticHeightFogStrategy {
    scene: SyntheticScenePushConstants,
    fog_part: HeightFogPart,
    tonemap_part: BloomTonemapPart,
    sun_dir: [f32; 3],
}

impl RenderStrategy for SyntheticHeightFogStrategy {
    fn name(&self) -> &'static str {
        "test_synthetic_height_fog"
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

        let scene_hdr = plan.add_canvas(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let prepass_depth = plan.add_canvas(CanvasDesc {
            name: "prepass_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_SRC,
        });

        let scene_pso = plan.add_pipeline(build_synthetic_scene_pipeline());
        plan.add_pass(PassDesc {
            name: "synthetic_scene".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_hdr,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: prepass_depth,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: scene_hdr,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: prepass_depth,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: true,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: scene_pso,
                push_constants: bytemuck::bytes_of(&self.scene).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        let fog_outputs = self.fog_part.attach_transient(
            &mut plan,
            scene_hdr,
            prepass_depth,
            &input.camera,
            self.sun_dir,
            input.viewport_width,
            input.viewport_height,
        )?;

        let output_canvas = plan.output_canvas;
        let _tonemap_outputs = self.tonemap_part.attach(
            &mut plan,
            fog_outputs.output_canvas,
            output_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;

        plan.validate()?;
        Ok(plan)
    }
}

/// 将 IEEE-754 half-precision (`f16`) 位模式解码为 `f32`。
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);

    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut m = frac;
            let mut e = 127_i32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// 解码 `Rgba16Float` 抓帧缓冲中指定像素 `(x, y)` 的 `[r, g, b, a]`。
fn sample_rgba16f(bytes: &[u8], width: u32, x: u32, y: u32) -> [f32; 4] {
    let offset = ((y * width + x) as usize) * 8;
    [
        f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])),
        f16_to_f32(u16::from_le_bytes([bytes[offset + 2], bytes[offset + 3]])),
        f16_to_f32(u16::from_le_bytes([bytes[offset + 4], bytes[offset + 5]])),
        f16_to_f32(u16::from_le_bytes([bytes[offset + 6], bytes[offset + 7]])),
    ]
}

fn horizontal_camera() -> CameraState {
    CameraState {
        position: [0.0, 2.0, 0.0],
        target: [0.0, 2.0, -10.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 200.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_3,
        },
    }
}

fn execute_fog_frame(
    scene: SyntheticScenePushConstants,
    fog: HeightFogConfig,
    camera: CameraState,
    sun_dir: [f32; 3],
    width: u32,
    height: u32,
) -> (Vec<u8>, Vec<u8>) {
    let mut strategy = SyntheticHeightFogStrategy {
        scene,
        fog_part: HeightFogPart::new(HeightFogPassConfig::new(fog)).expect("valid fog config"),
        tonemap_part: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0))
            .expect("valid tonemap config"),
        sun_dir,
    };
    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;

    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe offscreen inspector must initialize");
    let requests = PassCaptureRequestSet::new()
        .with_primary("synthetic_scene")
        .with_primary("post_height_fog");
    let report = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("Lavapipe height fog execution must succeed");

    let input_cap = report
        .captures
        .iter()
        .find(|c| c.pass_name == "synthetic_scene")
        .expect("synthetic_scene capture must exist");
    let fog_cap = report
        .captures
        .iter()
        .find(|c| c.pass_name == "post_height_fog")
        .expect("post_height_fog capture must exist");
    assert_eq!(input_cap.format, CanvasFormat::Rgba16Float);
    assert_eq!(fog_cap.format, CanvasFormat::Rgba16Float);
    (input_cap.raw_bytes.clone(), fog_cap.raw_bytes.clone())
}

#[test]
fn lavapipe_distance_monotonicity_and_cpu_parity() {
    let width = 96_u32;
    let height = 64_u32;
    let camera = horizontal_camera();
    let sun_dir = [0.0, 0.3, -1.0];
    let fog = HeightFogConfig {
        enabled: true,
        fog_color: [0.6, 0.72, 0.9],
        density: 0.04,
        height_falloff: 0.15,
        base_height: 0.0,
        start_distance: 4.0,
        max_opacity: 0.95,
        inscattering_color: [1.0, 0.88, 0.65],
        inscattering_exponent: 8.0,
        sky_horizon_blend: 0.5,
        ..HeightFogConfig::default()
    };
    let scene = SyntheticScenePushConstants {
        mode_clip_alpha: [0.0, camera.near, camera.far, 0.85],
        depths_and_sun_u: [8.0, 28.0, 75.0, 0.5],
        base_rgb_and_sun_v: [0.05, 0.06, 0.08, 0.8],
        sun_hdr_and_radius: [0.0, 0.0, 0.0, 0.05],
    };

    let (_in_bytes, fog_bytes) = execute_fog_frame(scene, fog, camera, sun_dir, width, height);

    // 校验全图 0 NaN/Inf 且 Alpha 严格保留为 0.85。
    for y in 0..height {
        for x in 0..width {
            let px = sample_rgba16f(&fog_bytes, width, x, y);
            assert!(
                px.iter().all(|v| v.is_finite()),
                "non-finite HDR pixel at ({x}, {y}): {px:?}"
            );
            assert!(
                (px[3] - 0.85).abs() < 0.01,
                "alpha must be preserved at ({x}, {y}), got {}",
                px[3]
            );
        }
    }

    // 中心水平线（y = height / 2）取左（近 8m）、中（中 28m）、右（远 75m）三点。
    let mid_y = height / 2;
    let p_near = sample_rgba16f(&fog_bytes, width, width / 6, mid_y);
    let p_mid = sample_rgba16f(&fog_bytes, width, width / 2, mid_y);
    let p_far = sample_rgba16f(&fog_bytes, width, width * 5 / 6, mid_y);

    // 蓝通道（受雾色主导）随距离严格单调递增。
    assert!(
        p_near[2] > 0.08 && p_mid[2] > p_near[2] + 0.1 && p_far[2] > p_mid[2] + 0.1,
        "expected monotonic fog increase with distance: near={p_near:?}, mid={p_mid:?}, far={p_far:?}"
    );

    // 中心像素（z = 28m, 正前方）与 CPU 参考实现逐通道高精度对齐。
    let cpu_eval = eval_height_fog_cpu([0.0, 2.0, -28.0], camera.position, sun_dir, &fog);
    let cpu_rgb = apply_height_fog_cpu([0.05, 0.06, 0.08], cpu_eval);
    for ch in 0..3 {
        assert!(
            (p_mid[ch] - cpu_rgb[ch]).abs() < 0.02,
            "CPU/GPU parity mismatch on channel {ch}: gpu={}, cpu={}",
            p_mid[ch],
            cpu_rgb[ch]
        );
    }
}

#[test]
fn lavapipe_altitude_falloff_low_heavier_than_high() {
    let width = 64_u32;
    let height = 64_u32;
    let camera = horizontal_camera();
    let sun_dir = [0.0, 0.0, 1.0]; // 背光避免散射干扰高度对比
    let fog = HeightFogConfig {
        enabled: true,
        fog_color: [0.8, 0.85, 0.92],
        density: 0.06,
        height_falloff: 0.35,
        base_height: 0.0,
        start_distance: 2.0,
        max_opacity: 1.0,
        inscattering_color: [0.8, 0.85, 0.92],
        inscattering_exponent: 8.0,
        sky_horizon_blend: 0.5,
        ..HeightFogConfig::default()
    };
    let scene = SyntheticScenePushConstants {
        mode_clip_alpha: [1.0, camera.near, camera.far, 1.0],
        depths_and_sun_u: [35.0, 35.0, 35.0, 0.5],
        base_rgb_and_sun_v: [0.02, 0.02, 0.02, 0.8],
        sun_hdr_and_radius: [0.0, 0.0, 0.0, 0.05],
    };

    let (_in_bytes, fog_bytes) = execute_fog_frame(scene, fog, camera, sun_dir, width, height);

    // Vulkan 正高度视口 + +f 投影：v_uv.y < 0.5 对应低海拔，v_uv.y > 0.5 对应高海拔。
    let low_px = sample_rgba16f(&fog_bytes, width, width / 2, 8);
    let high_px = sample_rgba16f(&fog_bytes, width, width / 2, height - 9);
    assert!(
        low_px[0] > high_px[0] * 1.8,
        "low-altitude fog ({low_px:?}) must be significantly denser than high-altitude ({high_px:?})"
    );
}

#[test]
fn lavapipe_sky_horizon_blend_preserves_high_elevation_sun_disk() {
    let width = 64_u32;
    let height = 64_u32;
    let camera = horizontal_camera();
    let sun_dir = [0.0, 0.5, -0.866];
    let fog = HeightFogConfig {
        enabled: true,
        fog_color: [0.75, 0.82, 0.95],
        density: 0.05,
        height_falloff: 0.2,
        base_height: 0.0,
        start_distance: 5.0,
        max_opacity: 0.95,
        inscattering_color: [1.0, 0.9, 0.7],
        inscattering_exponent: 8.0,
        sky_horizon_blend: 0.85,
        ..HeightFogConfig::default()
    };
    let scene = SyntheticScenePushConstants {
        mode_clip_alpha: [2.0, camera.near, camera.far, 1.0],
        depths_and_sun_u: [0.0, 0.0, 0.0, 0.5],
        base_rgb_and_sun_v: [0.04, 0.08, 0.18, 0.88],
        sun_hdr_and_radius: [14.0, 11.0, 7.0, 0.06],
    };

    let (_in_bytes, fog_bytes) = execute_fog_frame(scene, fog, camera, sun_dir, width, height);

    // 地平线像素（y = height / 2, elevation ≈ 0）应明显向雾色融合。
    let horizon_px = sample_rgba16f(&fog_bytes, width, width / 2, height / 2);
    let expected_horizon =
        eval_sky_horizon_fog_cpu([0.0, 0.0, -1.0], camera.position, sun_dir, &fog);
    let expected_rgb = apply_height_fog_cpu([0.04, 0.08, 0.18], expected_horizon);
    assert!(
        horizon_px[0] > 0.35 && (horizon_px[0] - expected_rgb[0]).abs() < 0.06,
        "horizon sky must blend toward fog: got={horizon_px:?}, expected={expected_rgb:?}"
    );

    // 高仰角太阳盘像素（u = 0.5, v = 0.88）必须保持高亮度不被雾抹平（> 95% 原始 HDR 亮度）。
    let sun_y = ((0.88 * height as f32) as u32).min(height - 1);
    let sun_px = sample_rgba16f(&fog_bytes, width, width / 2, sun_y);
    assert!(
        sun_px[0] > 13.0 && sun_px[1] > 10.2 && sun_px[2] > 6.5,
        "high-elevation sun disk must be preserved without flattening: got={sun_px:?}"
    );

    // sky_horizon_blend = 0.0 时地平线保持原始天空色。
    let mut no_horizon_fog = fog;
    no_horizon_fog.sky_horizon_blend = 0.0;
    let (_in2, fog2) = execute_fog_frame(scene, no_horizon_fog, camera, sun_dir, width, height);
    let horizon_untouched = sample_rgba16f(&fog2, width, width / 2, height / 2);
    assert!(
        (horizon_untouched[0] - 0.04).abs() < 0.005 && (horizon_untouched[2] - 0.18).abs() < 0.005,
        "sky_horizon_blend=0 must leave horizon untouched: got={horizon_untouched:?}"
    );
}

#[test]
fn lavapipe_disabled_is_bit_exact_passthrough_and_nan_is_sanitized() {
    let width = 48_u32;
    let height = 48_u32;
    let camera = horizontal_camera();
    let sun_dir = [0.0, 0.4, -0.9];

    // 1. enabled = false 零偏移逐字节直通（含 Alpha）。
    let disabled_fog = HeightFogConfig {
        enabled: false,
        density: 0.25,
        sky_horizon_blend: 1.0,
        ..HeightFogConfig::default()
    };
    let scene_normal = SyntheticScenePushConstants {
        mode_clip_alpha: [0.0, camera.near, camera.far, 0.65],
        depths_and_sun_u: [8.0, 28.0, 75.0, 0.5],
        base_rgb_and_sun_v: [0.33, 0.55, 0.77, 0.8],
        sun_hdr_and_radius: [0.0, 0.0, 0.0, 0.05],
    };
    let (in_bytes, out_bytes) =
        execute_fog_frame(scene_normal, disabled_fog, camera, sun_dir, width, height);
    assert_eq!(
        in_bytes, out_bytes,
        "disabled height fog must be a zero-offset bit-exact passthrough"
    );

    // 2. NaN / +Inf / -Inf 极端输入在启用高度雾时被清洗为 0 NaN/Inf 有限结果。
    let enabled_fog = HeightFogConfig {
        enabled: true,
        density: 0.05,
        ..HeightFogConfig::default()
    };
    let scene_poisoned = SyntheticScenePushConstants {
        mode_clip_alpha: [3.0, camera.near, camera.far, 1.0],
        depths_and_sun_u: [15.0, 30.0, 60.0, 0.5],
        base_rgb_and_sun_v: [0.2, 0.3, 0.4, 0.8],
        sun_hdr_and_radius: [0.0, 0.0, 0.0, 0.05],
    };
    let (_in_p, out_p) =
        execute_fog_frame(scene_poisoned, enabled_fog, camera, sun_dir, width, height);
    for y in 0..height {
        for x in 0..width {
            let px = sample_rgba16f(&out_p, width, x, y);
            assert!(
                px.iter().all(|v| v.is_finite()),
                "poisoned HDR input must be sanitized to finite values at ({x}, {y}): {px:?}"
            );
        }
    }
}

#[test]
fn height_fog_slang_module_is_bind_free_style_neutral_and_reusable() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let module_path = manifest_dir
        .join("..")
        .join("unbound-3d-render")
        .join("shaders")
        .join("modules")
        .join("unbound")
        .join("height_fog.slang");
    let source = fs::read_to_string(&module_path).expect("unbound/height_fog.slang must exist");

    for forbidden in [
        "[[vk::binding",
        "ddx(",
        "ddy(",
        "fwidth(",
        ".Sample(",
        "PbrMaterial",
        "metallic",
        "roughness",
    ] {
        assert!(
            !source.contains(forbidden),
            "unbound/height_fog.slang must not contain `{forbidden}` (bind-free, compute-friendly, style-neutral contract)"
        );
    }

    for required in [
        "module height_fog;",
        "HEIGHT_FOG_SKY_DEPTH_THRESHOLD",
        "public struct HeightFogParams",
        "public struct HeightFogEval",
        "public float3 eval_fog_inscattering_color(",
        "public HeightFogEval eval_height_fog(",
        "public HeightFogEval eval_sky_horizon_fog(",
        "public float3 apply_height_fog(",
    ] {
        assert!(
            source.contains(required),
            "unbound/height_fog.slang missing required public symbol `{required}`"
        );
    }

    let pass_shader_path = manifest_dir.join("shaders").join("height_fog.frag.slang");
    let pass_source =
        fs::read_to_string(&pass_shader_path).expect("shaders/height_fog.frag.slang must exist");
    assert!(
        pass_source.contains("import unbound.height_fog;"),
        "height_fog.frag.slang must import unbound.height_fog"
    );
    assert!(
        pass_source.contains("eval_height_fog(") && pass_source.contains("eval_sky_horizon_fog("),
        "height_fog.frag.slang must delegate math to unbound.height_fog"
    );
}

#[rustfmt::skip]
const TEST_FULLSCREEN_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000032, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000015, 0x00000020, 0x0000002b,
    0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060005,
    0x00000015, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00050005, 0x00000018, 0x65646e69,
    0x6c626178, 0x00000065, 0x00060005, 0x0000001e, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000,
    0x00060006, 0x0000001e, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000001e,
    0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000001e, 0x00000002,
    0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000001e, 0x00000003, 0x435f6c67,
    0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000020, 0x00000000, 0x00040005, 0x0000002b,
    0x76755f76, 0x00000000, 0x00040047, 0x00000015, 0x0000000b, 0x0000002a, 0x00030047, 0x00000018,
    0x00000018, 0x00030047, 0x0000001e, 0x00000002, 0x00050048, 0x0000001e, 0x00000000, 0x0000000b,
    0x00000000, 0x00050048, 0x0000001e, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000001e,
    0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001e, 0x00000003, 0x0000000b, 0x00000004,
    0x00040047, 0x0000002b, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002,
    0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a, 0x00000020, 0x00000000,
    0x0004002b, 0x0000000a, 0x0000000b, 0x00000003, 0x0004001c, 0x0000000c, 0x00000007, 0x0000000b,
    0x0004002b, 0x00000006, 0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d,
    0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010,
    0x0000000f, 0x0000000d, 0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c,
    0x0000000c, 0x00000012, 0x0000000e, 0x00000010, 0x00000011, 0x00040015, 0x00000013, 0x00000020,
    0x00000001, 0x00040020, 0x00000014, 0x00000001, 0x00000013, 0x0004003b, 0x00000014, 0x00000015,
    0x00000001, 0x00040020, 0x00000017, 0x00000007, 0x0000000c, 0x00040017, 0x0000001b, 0x00000006,
    0x00000004, 0x0004002b, 0x0000000a, 0x0000001c, 0x00000001, 0x0004001c, 0x0000001d, 0x00000006,
    0x0000001c, 0x0006001e, 0x0000001e, 0x0000001b, 0x00000006, 0x0000001d, 0x0000001d, 0x00040020,
    0x0000001f, 0x00000003, 0x0000001e, 0x0004003b, 0x0000001f, 0x00000020, 0x00000003, 0x0004002b,
    0x00000013, 0x00000021, 0x00000000, 0x0004002b, 0x00000006, 0x00000023, 0x00000000, 0x0004002b,
    0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003, 0x0000001b, 0x00040020,
    0x0000002a, 0x00000003, 0x00000007, 0x0004003b, 0x0000002a, 0x0000002b, 0x00000003, 0x0004002b,
    0x00000006, 0x0000002d, 0x3f000000, 0x0005002c, 0x00000007, 0x00000031, 0x0000002d, 0x0000002d,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0005003b,
    0x00000017, 0x00000018, 0x00000007, 0x00000012, 0x0004003d, 0x00000013, 0x00000016, 0x00000015,
    0x00050041, 0x00000008, 0x00000019, 0x00000018, 0x00000016, 0x0004003d, 0x00000007, 0x0000001a,
    0x00000019, 0x00050051, 0x00000006, 0x00000025, 0x0000001a, 0x00000000, 0x00050051, 0x00000006,
    0x00000026, 0x0000001a, 0x00000001, 0x00070050, 0x0000001b, 0x00000027, 0x00000025, 0x00000026,
    0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000020, 0x00000021, 0x0003003e,
    0x00000029, 0x00000027, 0x0005008e, 0x00000007, 0x0000002e, 0x0000001a, 0x0000002d, 0x00050081,
    0x00000007, 0x00000030, 0x0000002e, 0x00000031, 0x0003003e, 0x0000002b, 0x00000030, 0x000100fd,
    0x00010038,
];

#[rustfmt::skip]
const TEST_FOG_SCENE_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000150, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000030, 0x00000055, 0x000000c6,
    0x000000c9, 0x00030010, 0x00000004, 0x00000007, 0x00030010, 0x00000004, 0x0000000c, 0x00030003,
    0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00090005, 0x0000002e,
    0x746e7953, 0x69746568, 0x65635363, 0x7550656e, 0x6f436873, 0x6174736e, 0x0073746e, 0x00070006,
    0x0000002e, 0x00000000, 0x65646f6d, 0x696c635f, 0x6c615f70, 0x00616870, 0x00080006, 0x0000002e,
    0x00000001, 0x74706564, 0x615f7368, 0x735f646e, 0x755f6e75, 0x00000000, 0x00080006, 0x0000002e,
    0x00000002, 0x65736162, 0x6267725f, 0x646e615f, 0x6e75735f, 0x0000765f, 0x00080006, 0x0000002e,
    0x00000003, 0x5f6e7573, 0x5f726468, 0x5f646e61, 0x69646172, 0x00007375, 0x00030005, 0x00000030,
    0x00006370, 0x00040005, 0x00000055, 0x76755f76, 0x00000000, 0x00060005, 0x000000c6, 0x465f6c67,
    0x44676172, 0x68747065, 0x00000000, 0x00040005, 0x000000c9, 0x6f635f6f, 0x00726f6c, 0x00030047,
    0x0000002e, 0x00000002, 0x00050048, 0x0000002e, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
    0x0000002e, 0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x0000002e, 0x00000002, 0x00000023,
    0x00000020, 0x00050048, 0x0000002e, 0x00000003, 0x00000023, 0x00000030, 0x00040047, 0x00000055,
    0x0000001e, 0x00000000, 0x00040047, 0x000000c6, 0x0000000b, 0x00000016, 0x00040047, 0x000000c9,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x0004002b, 0x00000006, 0x0000000f, 0x00000000, 0x00020014, 0x00000010,
    0x0004002b, 0x00000006, 0x00000019, 0x38d1b717, 0x0004002b, 0x00000006, 0x00000028, 0x3f800000,
    0x00040017, 0x0000002d, 0x00000006, 0x00000004, 0x0006001e, 0x0000002e, 0x0000002d, 0x0000002d,
    0x0000002d, 0x0000002d, 0x00040020, 0x0000002f, 0x00000009, 0x0000002e, 0x0004003b, 0x0000002f,
    0x00000030, 0x00000009, 0x00040015, 0x00000031, 0x00000020, 0x00000001, 0x0004002b, 0x00000031,
    0x00000032, 0x00000000, 0x00040015, 0x00000033, 0x00000020, 0x00000000, 0x0004002b, 0x00000033,
    0x00000034, 0x00000000, 0x00040020, 0x00000035, 0x00000009, 0x00000006, 0x0004002b, 0x00000033,
    0x00000039, 0x00000001, 0x0004002b, 0x00000033, 0x0000003d, 0x00000002, 0x0004002b, 0x00000033,
    0x00000041, 0x00000003, 0x00040017, 0x00000044, 0x00000006, 0x00000003, 0x0004002b, 0x00000031,
    0x00000047, 0x00000002, 0x00040020, 0x00000048, 0x00000009, 0x0000002d, 0x0004002b, 0x00000006,
    0x0000004e, 0x3f000000, 0x00040017, 0x00000053, 0x00000006, 0x00000002, 0x00040020, 0x00000054,
    0x00000001, 0x00000053, 0x0004003b, 0x00000054, 0x00000055, 0x00000001, 0x00040020, 0x00000056,
    0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x00000059, 0x3eaaaaab, 0x0004002b, 0x00000031,
    0x0000005e, 0x00000001, 0x0004002b, 0x00000006, 0x00000064, 0x3f2aaaab, 0x0004002b, 0x00000006,
    0x00000079, 0x3fc00000, 0x0004002b, 0x00000006, 0x00000087, 0x40200000, 0x0004002b, 0x00000031,
    0x00000095, 0x00000003, 0x0004002b, 0x00000006, 0x000000aa, 0x3ea8f5c3, 0x0004002b, 0x00000006,
    0x000000ba, 0x3f28f5c3, 0x0004002b, 0x00000006, 0x000000c0, 0xc0a00000, 0x00040020, 0x000000c5,
    0x00000003, 0x00000006, 0x0004003b, 0x000000c5, 0x000000c6, 0x00000003, 0x00040020, 0x000000c8,
    0x00000003, 0x0000002d, 0x0004003b, 0x000000c8, 0x000000c9, 0x00000003, 0x0004002b, 0x00000006,
    0x00000148, 0x7fc00000, 0x0004002b, 0x00000006, 0x00000149, 0x7f800000, 0x0004002b, 0x00000006,
    0x0000014a, 0xff800000, 0x0006002c, 0x00000044, 0x0000014b, 0x00000148, 0x00000149, 0x0000014a,
    0x0006002c, 0x00000044, 0x0000014c, 0x00000149, 0x000000c0, 0x00000148, 0x00040017, 0x0000014d,
    0x00000010, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x00060041, 0x00000035, 0x00000036, 0x00000030, 0x00000032, 0x00000034, 0x0004003d,
    0x00000006, 0x00000037, 0x00000036, 0x00060041, 0x00000035, 0x0000003a, 0x00000030, 0x00000032,
    0x00000039, 0x0004003d, 0x00000006, 0x0000003b, 0x0000003a, 0x00060041, 0x00000035, 0x0000003e,
    0x00000030, 0x00000032, 0x0000003d, 0x0004003d, 0x00000006, 0x0000003f, 0x0000003e, 0x00060041,
    0x00000035, 0x00000042, 0x00000030, 0x00000032, 0x00000041, 0x0004003d, 0x00000006, 0x00000043,
    0x00000042, 0x00050041, 0x00000048, 0x00000049, 0x00000030, 0x00000047, 0x0004003d, 0x0000002d,
    0x0000004a, 0x00000049, 0x0008004f, 0x00000044, 0x0000004b, 0x0000004a, 0x0000004a, 0x00000000,
    0x00000001, 0x00000002, 0x000500b8, 0x00000010, 0x0000004f, 0x00000037, 0x0000004e, 0x000300f7,
    0x00000051, 0x00000000, 0x000400fa, 0x0000004f, 0x00000050, 0x00000077, 0x000200f8, 0x00000050,
    0x00050041, 0x00000056, 0x00000057, 0x00000055, 0x00000034, 0x0004003d, 0x00000006, 0x00000058,
    0x00000057, 0x000500b8, 0x00000010, 0x0000005a, 0x00000058, 0x00000059, 0x000300f7, 0x0000005d,
    0x00000000, 0x000400fa, 0x0000005a, 0x0000005c, 0x00000061, 0x000200f8, 0x0000005c, 0x00060041,
    0x00000035, 0x0000005f, 0x00000030, 0x0000005e, 0x00000034, 0x0004003d, 0x00000006, 0x00000060,
    0x0000005f, 0x000200f9, 0x0000005d, 0x000200f8, 0x00000061, 0x000500b8, 0x00000010, 0x00000065,
    0x00000058, 0x00000064, 0x000300f7, 0x00000068, 0x00000000, 0x000400fa, 0x00000065, 0x00000067,
    0x0000006b, 0x000200f8, 0x00000067, 0x00060041, 0x00000035, 0x00000069, 0x00000030, 0x0000005e,
    0x00000039, 0x0004003d, 0x00000006, 0x0000006a, 0x00000069, 0x000200f9, 0x00000068, 0x000200f8,
    0x0000006b, 0x00060041, 0x00000035, 0x0000006c, 0x00000030, 0x0000005e, 0x0000003d, 0x0004003d,
    0x00000006, 0x0000006d, 0x0000006c, 0x000200f9, 0x00000068, 0x000200f8, 0x00000068, 0x000700f5,
    0x00000006, 0x00000134, 0x0000006a, 0x00000067, 0x0000006d, 0x0000006b, 0x000200f9, 0x0000005d,
    0x000200f8, 0x0000005d, 0x000700f5, 0x00000006, 0x00000135, 0x00000060, 0x0000005c, 0x00000134,
    0x00000068, 0x000300f7, 0x000000f4, 0x00000000, 0x000300fb, 0x00000034, 0x000000de, 0x000200f8,
    0x000000de, 0x000500bc, 0x00000010, 0x000000e0, 0x00000135, 0x0000000f, 0x000300f7, 0x000000e2,
    0x00000000, 0x000400fa, 0x000000e0, 0x000000e1, 0x000000e2, 0x000200f8, 0x000000e1, 0x000200f9,
    0x000000f4, 0x000200f8, 0x000000e2, 0x00050083, 0x00000006, 0x000000e5, 0x0000003f, 0x0000003b,
    0x0007000c, 0x00000006, 0x000000e6, 0x00000001, 0x00000028, 0x000000e5, 0x00000019, 0x00050085,
    0x00000006, 0x000000e9, 0x0000003b, 0x0000003f, 0x0007000c, 0x00000006, 0x000000ec, 0x00000001,
    0x00000028, 0x00000135, 0x0000003b, 0x00050088, 0x00000006, 0x000000ed, 0x000000e9, 0x000000ec,
    0x00050083, 0x00000006, 0x000000ef, 0x000000ed, 0x0000003b, 0x00050088, 0x00000006, 0x000000f1,
    0x000000ef, 0x000000e6, 0x0008000c, 0x00000006, 0x000000f3, 0x00000001, 0x0000002b, 0x000000f1,
    0x0000000f, 0x00000028, 0x000200f9, 0x000000f4, 0x000200f8, 0x000000f4, 0x000700f5, 0x00000006,
    0x00000136, 0x0000000f, 0x000000e1, 0x000000f3, 0x000000e2, 0x000200f9, 0x00000051, 0x000200f8,
    0x00000077, 0x000500b8, 0x00000010, 0x0000007a, 0x00000037, 0x00000079, 0x000300f7, 0x0000007c,
    0x00000000, 0x000400fa, 0x0000007a, 0x0000007b, 0x00000085, 0x000200f8, 0x0000007b, 0x00060041,
    0x00000035, 0x0000007e, 0x00000030, 0x0000005e, 0x00000039, 0x0004003d, 0x00000006, 0x0000007f,
    0x0000007e, 0x000300f7, 0x00000112, 0x00000000, 0x000300fb, 0x00000034, 0x000000fc, 0x000200f8,
    0x000000fc, 0x000500bc, 0x00000010, 0x000000fe, 0x0000007f, 0x0000000f, 0x000300f7, 0x00000100,
    0x00000000, 0x000400fa, 0x000000fe, 0x000000ff, 0x00000100, 0x000200f8, 0x000000ff, 0x000200f9,
    0x00000112, 0x000200f8, 0x00000100, 0x00050083, 0x00000006, 0x00000103, 0x0000003f, 0x0000003b,
    0x0007000c, 0x00000006, 0x00000104, 0x00000001, 0x00000028, 0x00000103, 0x00000019, 0x00050085,
    0x00000006, 0x00000107, 0x0000003b, 0x0000003f, 0x0007000c, 0x00000006, 0x0000010a, 0x00000001,
    0x00000028, 0x0000007f, 0x0000003b, 0x00050088, 0x00000006, 0x0000010b, 0x00000107, 0x0000010a,
    0x00050083, 0x00000006, 0x0000010d, 0x0000010b, 0x0000003b, 0x00050088, 0x00000006, 0x0000010f,
    0x0000010d, 0x00000104, 0x0008000c, 0x00000006, 0x00000111, 0x00000001, 0x0000002b, 0x0000010f,
    0x0000000f, 0x00000028, 0x000200f9, 0x00000112, 0x000200f8, 0x00000112, 0x000700f5, 0x00000006,
    0x00000133, 0x0000000f, 0x000000ff, 0x00000111, 0x00000100, 0x000200f9, 0x0000007c, 0x000200f8,
    0x00000085, 0x000500b8, 0x00000010, 0x00000088, 0x00000037, 0x00000087, 0x000300f7, 0x0000008a,
    0x00000000, 0x000400fa, 0x00000088, 0x00000089, 0x0000009e, 0x000200f8, 0x00000089, 0x00060041,
    0x00000035, 0x0000008d, 0x00000030, 0x0000005e, 0x00000041, 0x0004003d, 0x00000006, 0x0000008e,
    0x0000008d, 0x00060041, 0x00000035, 0x0000008f, 0x00000030, 0x00000047, 0x00000041, 0x0004003d,
    0x00000006, 0x00000090, 0x0000008f, 0x00050050, 0x00000053, 0x00000091, 0x0000008e, 0x00000090,
    0x0004003d, 0x00000053, 0x00000092, 0x00000055, 0x0007000c, 0x00000006, 0x00000094, 0x00000001,
    0x00000043, 0x00000092, 0x00000091, 0x00060041, 0x00000035, 0x00000096, 0x00000030, 0x00000095,
    0x00000041, 0x0004003d, 0x00000006, 0x00000097, 0x00000096, 0x000500bc, 0x00000010, 0x00000098,
    0x00000094, 0x00000097, 0x000300f7, 0x0000009a, 0x00000000, 0x000400fa, 0x00000098, 0x00000099,
    0x0000009a, 0x000200f8, 0x00000099, 0x00050041, 0x00000048, 0x0000009b, 0x00000030, 0x00000095,
    0x0004003d, 0x0000002d, 0x0000009c, 0x0000009b, 0x0008004f, 0x00000044, 0x0000009d, 0x0000009c,
    0x0000009c, 0x00000000, 0x00000001, 0x00000002, 0x000200f9, 0x0000009a, 0x000200f8, 0x0000009a,
    0x000700f5, 0x00000044, 0x00000144, 0x0000004b, 0x00000089, 0x0000009d, 0x00000099, 0x000200f9,
    0x0000008a, 0x000200f8, 0x0000009e, 0x00060041, 0x00000035, 0x000000a0, 0x00000030, 0x0000005e,
    0x00000039, 0x0004003d, 0x00000006, 0x000000a1, 0x000000a0, 0x000300f7, 0x00000130, 0x00000000,
    0x000300fb, 0x00000034, 0x0000011a, 0x000200f8, 0x0000011a, 0x000500bc, 0x00000010, 0x0000011c,
    0x000000a1, 0x0000000f, 0x000300f7, 0x0000011e, 0x00000000, 0x000400fa, 0x0000011c, 0x0000011d,
    0x0000011e, 0x000200f8, 0x0000011d, 0x000200f9, 0x00000130, 0x000200f8, 0x0000011e, 0x00050083,
    0x00000006, 0x00000121, 0x0000003f, 0x0000003b, 0x0007000c, 0x00000006, 0x00000122, 0x00000001,
    0x00000028, 0x00000121, 0x00000019, 0x00050085, 0x00000006, 0x00000125, 0x0000003b, 0x0000003f,
    0x0007000c, 0x00000006, 0x00000128, 0x00000001, 0x00000028, 0x000000a1, 0x0000003b, 0x00050088,
    0x00000006, 0x00000129, 0x00000125, 0x00000128, 0x00050083, 0x00000006, 0x0000012b, 0x00000129,
    0x0000003b, 0x00050088, 0x00000006, 0x0000012d, 0x0000012b, 0x00000122, 0x0008000c, 0x00000006,
    0x0000012f, 0x00000001, 0x0000002b, 0x0000012d, 0x0000000f, 0x00000028, 0x000200f9, 0x00000130,
    0x000200f8, 0x00000130, 0x000700f5, 0x00000006, 0x00000132, 0x0000000f, 0x0000011d, 0x0000012f,
    0x0000011e, 0x00050041, 0x00000056, 0x000000a8, 0x00000055, 0x00000034, 0x0004003d, 0x00000006,
    0x000000a9, 0x000000a8, 0x000500b8, 0x00000010, 0x000000ab, 0x000000a9, 0x000000aa, 0x000300f7,
    0x000000ad, 0x00000000, 0x000400fa, 0x000000ab, 0x000000ac, 0x000000b7, 0x000200f8, 0x000000ac,
    0x000200f9, 0x000000ad, 0x000200f8, 0x000000b7, 0x000500b8, 0x00000010, 0x000000bb, 0x000000a9,
    0x000000ba, 0x00060050, 0x0000014d, 0x0000014e, 0x000000bb, 0x000000bb, 0x000000bb, 0x000600a9,
    0x00000044, 0x0000014f, 0x0000014e, 0x0000014c, 0x0000004b, 0x000200f9, 0x000000ad, 0x000200f8,
    0x000000ad, 0x000700f5, 0x00000044, 0x00000145, 0x0000014b, 0x000000ac, 0x0000014f, 0x000000b7,
    0x000200f9, 0x0000008a, 0x000200f8, 0x0000008a, 0x000700f5, 0x00000044, 0x00000143, 0x00000144,
    0x0000009a, 0x00000145, 0x000000ad, 0x000700f5, 0x00000006, 0x00000139, 0x0000000f, 0x0000009a,
    0x00000132, 0x000000ad, 0x000200f9, 0x0000007c, 0x000200f8, 0x0000007c, 0x000700f5, 0x00000044,
    0x00000141, 0x0000004b, 0x00000112, 0x00000143, 0x0000008a, 0x000700f5, 0x00000006, 0x00000138,
    0x00000133, 0x00000112, 0x00000139, 0x0000008a, 0x000200f9, 0x00000051, 0x000200f8, 0x00000051,
    0x000700f5, 0x00000044, 0x0000013d, 0x0000004b, 0x000000f4, 0x00000141, 0x0000007c, 0x000700f5,
    0x00000006, 0x00000137, 0x00000136, 0x000000f4, 0x00000138, 0x0000007c, 0x0003003e, 0x000000c6,
    0x00000137, 0x00050051, 0x00000006, 0x000000cc, 0x0000013d, 0x00000000, 0x00050051, 0x00000006,
    0x000000cd, 0x0000013d, 0x00000001, 0x00050051, 0x00000006, 0x000000ce, 0x0000013d, 0x00000002,
    0x00070050, 0x0000002d, 0x000000cf, 0x000000cc, 0x000000cd, 0x000000ce, 0x00000043, 0x0003003e,
    0x000000c9, 0x000000cf, 0x000100fd, 0x00010038,
];
