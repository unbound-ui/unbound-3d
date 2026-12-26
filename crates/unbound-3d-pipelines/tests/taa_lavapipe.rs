//! Mesa Lavapipe 无头端到端量化回归测试：验证线性 HDR 空间 `TaaPart`（Issue #223）。
//!
//! 全程仅依赖 `unbound-3d-core`、`unbound-3d-render` 公开原语与 `unbound-3d-pipelines`，
//! 零 `ash` 依赖，在 Lavapipe + Vulkan Validation Layers 下定量验证：
//! 1. **16 帧确定性 Halton(2,3) 抖动收敛 + 静止相机零速度契约 + 5 级历史 Mip 金字塔 + 后置 AA 跳过**：
//!    - 静止相机渲染倾斜高对比 HDR 几何体，验证 `MotionVectorsPart` 输出全屏最大绝对值 `< 1e-5`；
//!    - 首帧（`HISTORY_VALID == 0`）严格直通输出 `curr_hdr`，无黑闪；
//!    - 16 帧积累后 `RMSE(frame_16, gt) < 0.75 * RMSE(frame_1, gt)`，且末两帧差异显著小于前两帧差异；
//!    - `HistoryColorMipGen` 生成的 5 级 `curr_taa_hdr` Mip 链尺寸严格对齐且数值有限、能量守恒；
//!    - `AntiAliasingMode::Taa` 自动跳过后置 FXAA/SMAA Pass；
//! 2. **`CAMERA_CUT` 历史失效契约**：
//!    - 连续积累高亮红 HDR 场景 A 后，于第 5 帧调用 `invalidate_history(HistoryResetReason::CAMERA_CUT)`
//!      切换至高亮绿 HDR 场景 B，验证当帧即刻无黑闪、无场景 A 残影，且后续帧平滑恢复积累；
//! 3. **`ReactiveMask`（`R8Unorm`）防半透明 / Toon 描边拖影契约**：
//!    - 在暗背景稳定积累 4 帧后，于第 5 帧以 `mv = (0, 0)` 注入两条 1px 高亮竖线（`x=16` 标记
//!      `reactive=0.9`，`x=48` 标记 `reactive=0.0`），验证标记区域即刻收敛至高亮度而未标记区域存在明显历史拖影。

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use unbound_3d_core::{
    AntiAliasingMode, CameraProjection, CameraState, CullMode, FrontFace, MaterialHandle,
    PbrVertex, RenderLayerMask,
};
use unbound_3d_pipelines::passes::standard_pbr_vertex_layout;
use unbound_3d_pipelines::{
    AntiAliasingPart, AntiAliasingPassConfig, BloomTonemapConfig, BloomTonemapPart,
    DepthNormalPrepassConfig, DepthNormalPrepassPart, IntermediateCaptureInspector,
    MotionVectorsConfig, MotionVectorsPart, PassCaptureRequestSet, TaaCameraMatrices,
    TaaJitterPeriod, TaaPart, TaaPassConfig, TaaTemporalState,
};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, DepthState, DrawCommand, DrawPrimitive, GraphicsPipelineDesc,
    HistoryResetReason, LoadOp, MeshId, OutputColorContract, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology, RenderResult,
    RenderStrategy, RenderableInstanceEntry, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderReflectionDesc, ShaderStage, StencilState, StoreOp, StrategyFrameInput,
    StrategyFramePlan, VertexInputLayout, look_at_rh_glam, perspective_rh_zo_reverse_z_glam,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct MeshPush {
    jittered_mvp: [[f32; 4]; 4],
    hdr_color: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct PatternPush {
    color_a: [f32; 4],
    params: [f32; 4],
}

/// 将 IEEE-754 half-float（`u16`）解码为 `f32`。
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = -14_i32;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// 读取 `Rg16Float` 原始字节中 `(x, y)` 像素的 `[mv_x, mv_y]`。
fn read_rg16f_pixel(raw: &[u8], width: u32, x: u32, y: u32) -> [f32; 2] {
    let idx = ((y * width + x) as usize) * 4;
    let x_bits = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
    let y_bits = u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]);
    [f16_to_f32(x_bits), f16_to_f32(y_bits)]
}

/// 读取 `Rgba16Float` 原始字节中 `(x, y)` 像素的线性 HDR `[r, g, b, a]`。
fn read_rgba16f_pixel(raw: &[u8], width: u32, x: u32, y: u32) -> [f32; 4] {
    let idx = ((y * width + x) as usize) * 8;
    let r = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
    let g = u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]);
    let b = u16::from_le_bytes([raw[idx + 4], raw[idx + 5]]);
    let a = u16::from_le_bytes([raw[idx + 6], raw[idx + 7]]);
    [f16_to_f32(r), f16_to_f32(g), f16_to_f32(b), f16_to_f32(a)]
}

/// 将整幅 `Rgba16Float` 抓图解码为线性 RGB 数组。
fn decode_rgba16f_rgb(raw: &[u8]) -> Vec<[f32; 3]> {
    let pixel_count = raw.len() / 8;
    let mut out = Vec::with_capacity(pixel_count);
    for i in 0..pixel_count {
        let base = i * 8;
        let r = f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]]));
        let g = f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]]));
        let b = f16_to_f32(u16::from_le_bytes([raw[base + 4], raw[base + 5]]));
        out.push([r, g, b]);
    }
    out
}

/// 计算两幅线性 HDR RGB 图像之间的均方根误差（RMSE）。
fn rgb_rmse(a: &[[f32; 3]], b: &[[f32; 3]]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut sum_sq = 0.0_f64;
    for (pa, pb) in a.iter().zip(b.iter()) {
        for c in 0..3 {
            let d = f64::from(pa[c] - pb[c]);
            sum_sq += d * d;
        }
    }
    (sum_sq / (a.len() as f64 * 3.0)).sqrt() as f32
}

fn camera_vp(eye: Vec3, target: Vec3, width: u32, height: u32) -> [[f32; 4]; 4] {
    let fov_y_rad = 60.0_f32.to_radians();
    let camera = CameraState {
        position: eye.to_array(),
        target: target.to_array(),
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::Perspective { fov_y_rad },
    };
    let aspect = width as f32 / height as f32;
    let view = look_at_rh_glam(
        Vec3::from_array(camera.position),
        Vec3::from_array(camera.target),
        Vec3::from_array(camera.up),
    );
    let proj = perspective_rh_zo_reverse_z_glam(fov_y_rad, aspect, camera.near, camera.far);
    (proj * view).to_cols_array_2d()
}

/// 构造高对比度旋转矩形（倾斜约 21 度，四条边均产生亚像素锯齿）。
fn tilted_quad_mesh(half_extent: f32) -> (Vec<PbrVertex>, Vec<u32>) {
    let normal = [0.0, 0.0, 1.0];
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let angle = 21.0_f32.to_radians();
    let (s, c) = angle.sin_cos();
    let rot = |x: f32, y: f32| [x * c - y * s, x * s + y * c, 0.0];
    let vertices = vec![
        PbrVertex {
            position: rot(-half_extent, -half_extent),
            normal,
            uv0: [0.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: rot(half_extent, -half_extent),
            normal,
            uv0: [1.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: rot(half_extent, half_extent),
            normal,
            uv0: [1.0, 0.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: rot(-half_extent, half_extent),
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

fn build_hdr_mesh_pipeline() -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: TEST_MESH_VERT_SPV.to_vec(),
            source_label: "test_taa_mesh.vert".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: TEST_MESH_FRAG_SPV.to_vec(),
            source_label: "test_taa_mesh.frag".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        }),
        vertex_layout: standard_pbr_vertex_layout(),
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
        push_constant_size: core::mem::size_of::<MeshPush>() as u32,
    })
}

fn build_pattern_pipeline(color_format: CanvasFormat) -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: TEST_FULLSCREEN_VERT_SPV.to_vec(),
            source_label: "test_taa_pattern.vert".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: TEST_PATTERN_FRAG_SPV.to_vec(),
            source_label: "test_taa_pattern.frag".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        }),
        vertex_layout: VertexInputLayout::default(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode: CullMode::None,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::DISABLED,
        stencil_state: StencilState::default(),
        blend_states: vec![BlendState::OPAQUE],
        color_formats: vec![color_format],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size: core::mem::size_of::<PatternPush>() as u32,
    })
}

/// 端到端 3D HDR + MotionVectors + TAA + HistoryColorMipGen + Tonemap + AA(Taa) 测试策略。
struct TaaConvergenceStrategy {
    prepass: DepthNormalPrepassPart,
    mv_part: MotionVectorsPart,
    taa_part: TaaPart,
    tonemap_part: BloomTonemapPart,
    aa_part: AntiAliasingPart,
    matrices: Option<TaaCameraMatrices>,
    model: [[f32; 4]; 4],
    quad_hdr_color: [f32; 4],
    last_aa_pass_names: Vec<String>,
    last_history_mip_levels: u32,
}

impl RenderStrategy for TaaConvergenceStrategy {
    fn name(&self) -> &'static str {
        "test_taa_convergence_strategy"
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let matrices = self
            .matrices
            .expect("test must populate TaaCameraMatrices before capture");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        // 1. Jittered Depth/Normal Prepass
        let prepass_out =
            self.prepass
                .attach(&mut plan, matrices.jittered_view_proj, self.model)?;

        // 2. Jittered Linear HDR Scene Pass（与 Prepass 共享完全一致的 jittered_vp）
        let curr_hdr_canvas = plan.add_canvas(CanvasDesc {
            name: "curr_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let mesh_pso = plan.add_pipeline(build_hdr_mesh_pipeline());
        let jittered_mvp = (Mat4::from_cols_array_2d(&matrices.jittered_view_proj)
            * Mat4::from_cols_array_2d(&self.model))
        .to_cols_array_2d();
        let mesh_pc = MeshPush {
            jittered_mvp,
            hdr_color: self.quad_hdr_color,
        };
        plan.add_pass(PassDesc {
            name: "scene_hdr_mesh".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: curr_hdr_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: curr_hdr_canvas,
                load_op: LoadOp::Clear([0.05, 0.05, 0.08, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: mesh_pso,
                push_constants: bytemuck::bytes_of(&mesh_pc).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: RenderLayerMask::DEFAULT,
                    material_override: None,
                },
            })],
        });

        // 3. Motion Vectors（使用未抖动 curr/prev 矩阵 + curr_jitter_ndc 解抖动）
        let mv_params = matrices.to_motion_vectors_params();
        let mv_out = self
            .mv_part
            .attach(&mut plan, prepass_out.depth_canvas, &mv_params, &[])?;

        // 4. Linear HDR TAA Resolve + 5 级 HistoryColorMipGen
        let taa_out = self.taa_part.attach(
            &mut plan,
            curr_hdr_canvas,
            mv_out.motion_canvas,
            None,
            matrices.to_taa_frame_params(),
            input.viewport_width,
            input.viewport_height,
        )?;
        self.last_history_mip_levels = taa_out.effective_mip_levels;

        // 5. Bloom / Tonemap（在线性 HDR TAA 之后）直接输出至最终 LDR 画布
        let output_canvas = plan.output_canvas;
        self.tonemap_part.attach(
            &mut plan,
            taa_out.resolved_hdr_canvas,
            output_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;

        // 6. AntiAliasingMode::Taa -> 自动跳过后置 FXAA/SMAA（同画布 0 Pass）
        let aa_out = self.aa_part.attach(
            &mut plan,
            output_canvas,
            output_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;
        self.last_aa_pass_names = aa_out.pass_names;

        Ok(plan)
    }
}

#[test]
fn taa_static_camera_motion_vectors_exact_zero_and_halton_16frame_convergence() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession");
    let (verts, indices) = tilted_quad_mesh(1.35);
    inspector
        .upload_mesh(MeshId(1), &verts, &indices)
        .expect("upload tilted quad");
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 1,
        mesh_id: MeshId(1),
        layer_mask: RenderLayerMask::DEFAULT,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);

    let w = 64_u32;
    let h = 64_u32;
    let unjittered_vp = camera_vp(Vec3::new(0.0, 0.0, 3.8), Vec3::ZERO, w, h);

    let mut taa_cfg = TaaPassConfig::standard();
    taa_cfg.history_mip_levels = 5;
    taa_cfg.side_effect = true;

    let mut tonemap_cfg = BloomTonemapConfig::tonemap_only(1.0);
    tonemap_cfg.side_effect = true;

    let mut strategy = TaaConvergenceStrategy {
        prepass: DepthNormalPrepassPart::new(DepthNormalPrepassConfig::standard(
            RenderLayerMask::DEFAULT,
        ))
        .expect("prepass"),
        mv_part: MotionVectorsPart::new(MotionVectorsConfig::standard()).expect("mv"),
        taa_part: TaaPart::new(taa_cfg).expect("taa"),
        tonemap_part: BloomTonemapPart::new(tonemap_cfg).expect("tonemap"),
        aa_part: AntiAliasingPart::new(AntiAliasingPassConfig::taa()).expect("aa taa"),
        matrices: None,
        model: Mat4::IDENTITY.to_cols_array_2d(),
        quad_hdr_color: [2.0, 1.5, 0.5, 1.0],
        last_aa_pass_names: Vec::new(),
        last_history_mip_levels: 0,
    };

    let mut temporal = TaaTemporalState::new(TaaJitterPeriod::Period16);
    let mut curr_hdr_frames: Vec<Vec<[f32; 3]>> = Vec::with_capacity(16);
    let mut taa_hdr_frames: Vec<Vec<[f32; 3]>> = Vec::with_capacity(16);

    for frame in 0..16_usize {
        let matrices = temporal.begin_frame(unjittered_vp, w, h, true);
        if frame == 0 {
            assert!(
                !matrices.is_history_valid(),
                "frame 0 must invalidate history"
            );
        } else {
            assert!(
                matrices.is_history_valid(),
                "frame {frame} must have valid history"
            );
        }
        strategy.matrices = Some(matrices);

        let mut input = StrategyFrameInput::new(w, h);
        input.frame_index = u64::from(matrices.frame_index);
        input.jitter_ndc = matrices.jitter_ndc;
        input.prev_jitter_ndc = matrices.prev_jitter_ndc;

        let req = if frame == 15 {
            PassCaptureRequestSet::new()
                .with_canvas("scene_hdr_mesh", "curr_hdr")
                .with_canvas("motion_vectors_camera", "motion_vectors")
                .with_canvas("taa_resolve", "curr_taa_hdr")
                .with_canvas("history_color_mip_gen_mip1", "curr_taa_hdr_mip1")
                .with_canvas("history_color_mip_gen_mip2", "curr_taa_hdr_mip2")
                .with_canvas("history_color_mip_gen_mip3", "curr_taa_hdr_mip3")
                .with_canvas("history_color_mip_gen_mip4", "curr_taa_hdr_mip4")
        } else {
            PassCaptureRequestSet::new()
                .with_canvas("scene_hdr_mesh", "curr_hdr")
                .with_canvas("motion_vectors_camera", "motion_vectors")
                .with_canvas("taa_resolve", "curr_taa_hdr")
        };

        let exec = inspector
            .capture_strategy(&mut strategy, &input, &req)
            .expect("taa frame execution");

        // 验证 AntiAliasingMode::Taa 自动跳过后置 FXAA/SMAA
        assert_eq!(strategy.aa_part.config().aa.mode, AntiAliasingMode::Taa);
        assert!(
            strategy.last_aa_pass_names.is_empty(),
            "AntiAliasingMode::Taa must skip post-tonemap FXAA/SMAA passes, got {:?}",
            strategy.last_aa_pass_names
        );
        assert_eq!(strategy.last_history_mip_levels, 5);

        // 验证静止相机下静止物体 Motion Vector 全屏精确为 (0, 0)（误差 < 1e-5）
        let mv_cap = &exec.captures[1];
        assert_eq!(mv_cap.format, CanvasFormat::Rg16Float);
        let mut max_mv = 0.0_f32;
        for y in 0..h {
            for x in 0..w {
                let mv = read_rg16f_pixel(&mv_cap.raw_bytes, w, x, y);
                max_mv = max_mv.max(mv[0].abs()).max(mv[1].abs());
            }
        }
        assert!(
            max_mv < 1e-5,
            "frame {frame} static camera motion vector must be < 1e-5, got {max_mv}"
        );

        let curr_rgb = decode_rgba16f_rgb(&exec.captures[0].raw_bytes);
        let taa_rgb = decode_rgba16f_rgb(&exec.captures[2].raw_bytes);

        // 首帧（HISTORY_VALID == 0）必须直通 curr_hdr，杜绝黑闪
        if frame == 0 {
            let f0_diff = rgb_rmse(&curr_rgb, &taa_rgb);
            assert!(
                f0_diff < 1e-3,
                "frame 0 with HISTORY_VALID=0 must bypass history cleanly (no black flash), diff={f0_diff}"
            );
        }

        // 末帧额外校验 5 级 HistoryColorMipGen 金字塔尺寸与 HDR 能量有限性
        if frame == 15 {
            let expected_dims = [(32_u32, 32_u32), (16, 16), (8, 8), (4, 4)];
            for (i, &(ew, eh)) in expected_dims.iter().enumerate() {
                let mip_cap = &exec.captures[3 + i];
                assert_eq!(
                    (mip_cap.width, mip_cap.height),
                    (ew, eh),
                    "mip{} extent mismatch",
                    i + 1
                );
                assert_eq!(mip_cap.format, CanvasFormat::Rgba16Float);
                let mip_rgb = decode_rgba16f_rgb(&mip_cap.raw_bytes);
                let mut energy = 0.0_f32;
                for px in &mip_rgb {
                    for &c in px {
                        assert!(
                            c.is_finite() && c >= 0.0,
                            "mip{} non-finite value {c}",
                            i + 1
                        );
                        energy += c;
                    }
                }
                assert!(energy > 0.1, "mip{} HDR energy unexpectedly zero", i + 1);
            }
        }

        curr_hdr_frames.push(curr_rgb);
        taa_hdr_frames.push(taa_rgb);
    }

    // 构造 16 样本 Halton 精确超采样线性 HDR 真值（16 帧 jittered curr_hdr 的均值）
    let pixel_count = (w * h) as usize;
    let mut gt = vec![[0.0_f32; 3]; pixel_count];
    for frame_rgb in &curr_hdr_frames {
        for (dst, src) in gt.iter_mut().zip(frame_rgb.iter()) {
            dst[0] += src[0] / 16.0;
            dst[1] += src[1] / 16.0;
            dst[2] += src[2] / 16.0;
        }
    }

    let rmse_f1 = rgb_rmse(&taa_hdr_frames[0], &gt);
    let rmse_f16 = rgb_rmse(&taa_hdr_frames[15], &gt);
    let diff_early = rgb_rmse(&taa_hdr_frames[1], &taa_hdr_frames[0]);
    let diff_late = rgb_rmse(&taa_hdr_frames[15], &taa_hdr_frames[14]);

    // 验证线性 HDR 值（> 1.0）在 TAA 后完整保留（未提前被钳制到 [0, 1]）
    let center_hdr = taa_hdr_frames[15][((h / 2) * w + (w / 2)) as usize];
    assert!(
        center_hdr[0] > 1.8 && center_hdr[1] > 1.3,
        "TAA must run in linear HDR space (> 1.0 preserved), got center={center_hdr:?}"
    );

    assert!(
        rmse_f1 > 0.01,
        "tilted high-contrast quad must exhibit measurable frame-1 aliasing, rmse_f1={rmse_f1}"
    );
    assert!(
        rmse_f16 < 0.75 * rmse_f1,
        "16-frame Halton TAA must converge: rmse_f16={rmse_f16} must be < 0.75 * rmse_f1={}",
        0.75 * rmse_f1
    );
    assert!(
        diff_late < diff_early && diff_late < 0.02,
        "last-two-frame temporal delta must converge and stay below 1% of peak HDR (2.0): diff_late={diff_late}, diff_early={diff_early}"
    );
}

/// 模式化线性 HDR + 零速度 + 可选 ReactiveMask 的纯 TAA 契约测试策略（用于 CAMERA_CUT 与 ReactiveMask 验证）。
struct SyntheticTaaStrategy {
    taa_part: TaaPart,
    hdr_push: PatternPush,
    reactive_push: Option<PatternPush>,
    history_flags: u32,
    reset_reason: HistoryResetReason,
}

impl RenderStrategy for SyntheticTaaStrategy {
    fn name(&self) -> &'static str {
        "test_synthetic_taa_strategy"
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

        let curr_hdr = plan.add_canvas(CanvasDesc {
            name: "synthetic_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let hdr_pso = plan.add_pipeline(build_pattern_pipeline(CanvasFormat::Rgba16Float));
        plan.add_pass(PassDesc {
            name: "synthetic_hdr_gen".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: curr_hdr,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: curr_hdr,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: hdr_pso,
                push_constants: bytemuck::bytes_of(&self.hdr_push).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        let mv_canvas = plan.add_canvas(CanvasDesc {
            name: "zero_mv".to_owned(),
            format: CanvasFormat::Rg16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        plan.add_pass(PassDesc {
            name: "clear_zero_mv".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: mv_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: mv_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let reactive_canvas = if let Some(reactive_push) = self.reactive_push {
            let canvas = plan.add_canvas(CanvasDesc {
                name: "reactive_mask".to_owned(),
                format: CanvasFormat::R8Unorm,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            });
            let r_pso = plan.add_pipeline(build_pattern_pipeline(CanvasFormat::R8Unorm));
            plan.add_pass(PassDesc {
                name: "reactive_mask_gen".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: false,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: r_pso,
                    push_constants: bytemuck::bytes_of(&reactive_push).to_vec(),
                    primitive: DrawPrimitive::FullscreenTriangle,
                })],
            });
            Some(canvas)
        } else {
            None
        };

        let frame_params = unbound_3d_pipelines::TaaFrameParams {
            history_flags: self.history_flags,
            reset_reason: self.reset_reason,
        };
        self.taa_part.attach(
            &mut plan,
            curr_hdr,
            mv_canvas,
            reactive_canvas,
            frame_params,
            input.viewport_width,
            input.viewport_height,
        )?;

        let output_canvas = plan.output_canvas;
        plan.add_pass(PassDesc {
            name: "clear_output".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: output_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: output_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        Ok(plan)
    }
}

#[test]
fn taa_camera_cut_invalidation_prevents_black_flash_and_ghosting() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession");
    let mut taa_cfg = TaaPassConfig::standard();
    taa_cfg.history_mip_levels = 1;
    taa_cfg.side_effect = true;

    let scene_a = [2.4_f32, 0.15, 0.10, 1.0];
    let scene_b = [0.12_f32, 2.2, 0.25, 1.0];

    let mut strategy = SyntheticTaaStrategy {
        taa_part: TaaPart::new(taa_cfg).expect("taa"),
        hdr_push: PatternPush {
            color_a: scene_a,
            params: [0.0, 0.0, 0.0, 0.0],
        },
        reactive_push: None,
        history_flags: 0,
        reset_reason: HistoryResetReason::FIRST_FRAME,
    };

    let w = 64_u32;
    let h = 64_u32;
    let vp = Mat4::IDENTITY.to_cols_array_2d();
    let mut temporal = TaaTemporalState::new(TaaJitterPeriod::Period8);
    let input = StrategyFrameInput::new(w, h);
    let req = PassCaptureRequestSet::new().with_canvas("taa_resolve", "curr_taa_hdr");

    // 帧 0..3：积累高亮红 HDR 场景 A
    for frame in 0..4 {
        let m = temporal.begin_frame(vp, w, h, true);
        strategy.history_flags = m.history_flags;
        strategy.reset_reason = m.reset_reason;
        let exec = inspector
            .capture_strategy(&mut strategy, &input, &req)
            .expect("scene A frame");
        let px = read_rgba16f_pixel(&exec.captures[0].raw_bytes, w, 32, 32);
        assert!(
            (px[0] - scene_a[0]).abs() < 0.05 && (px[1] - scene_a[1]).abs() < 0.05,
            "frame {frame} should match scene A cleanly, got {px:?}"
        );
    }

    // 帧 4：触发 CAMERA_CUT 历史失效并瞬间切至高亮绿 HDR 场景 B
    temporal.invalidate_history(HistoryResetReason::CAMERA_CUT);
    let m_cut = temporal.begin_frame(vp, w, h, true);
    assert!(!m_cut.is_history_valid());
    assert!(m_cut.reset_reason.contains(HistoryResetReason::CAMERA_CUT));
    strategy.hdr_push.color_a = scene_b;
    strategy.history_flags = m_cut.history_flags;
    strategy.reset_reason = m_cut.reset_reason;

    let cut_exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("camera cut frame");
    let cut_px = read_rgba16f_pixel(&cut_exec.captures[0].raw_bytes, w, 32, 32);
    assert!(
        (cut_px[0] - scene_b[0]).abs() < 0.02
            && (cut_px[1] - scene_b[1]).abs() < 0.02
            && (cut_px[2] - scene_b[2]).abs() < 0.02,
        "CAMERA_CUT frame must immediately match scene B with zero black flash and zero scene A ghosting, got {cut_px:?}"
    );

    // 帧 5：历史恢复有效，继续稳定输出场景 B
    let m_next = temporal.begin_frame(vp, w, h, true);
    assert!(m_next.is_history_valid());
    strategy.history_flags = m_next.history_flags;
    strategy.reset_reason = m_next.reset_reason;
    let next_exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("post-cut frame");
    let next_px = read_rgba16f_pixel(&next_exec.captures[0].raw_bytes, w, 32, 32);
    assert!(
        (next_px[1] - scene_b[1]).abs() < 0.05 && next_px[0] < 0.2,
        "post-cut frame must cleanly accumulate scene B, got {next_px:?}"
    );
}

#[test]
fn taa_reactive_mask_suppresses_ghosting_for_translucent_and_toon_outline() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession");
    let mut taa_cfg = TaaPassConfig::standard();
    taa_cfg.history_mip_levels = 1;
    taa_cfg.history_blend_max = 0.90;
    taa_cfg.reactive_strength = 1.0;
    taa_cfg.side_effect = true;

    let dark_bg = [0.1_f32, 0.1, 0.1, 1.0];
    let mut strategy = SyntheticTaaStrategy {
        taa_part: TaaPart::new(taa_cfg).expect("taa"),
        hdr_push: PatternPush {
            color_a: dark_bg,
            params: [0.0, 0.0, 0.0, 0.0],
        },
        reactive_push: Some(PatternPush {
            color_a: [0.0; 4],
            params: [2.0, 0.0, 0.0, 0.0],
        }),
        history_flags: 0,
        reset_reason: HistoryResetReason::FIRST_FRAME,
    };

    let w = 64_u32;
    let h = 64_u32;
    let vp = Mat4::IDENTITY.to_cols_array_2d();
    let mut temporal = TaaTemporalState::new(TaaJitterPeriod::Period8);
    let input = StrategyFrameInput::new(w, h);
    let req = PassCaptureRequestSet::new().with_canvas("taa_resolve", "curr_taa_hdr");

    // 帧 0..3：积累暗背景
    for _ in 0..4 {
        let m = temporal.begin_frame(vp, w, h, true);
        strategy.history_flags = m.history_flags;
        strategy.reset_reason = m.reset_reason;
        inspector
            .capture_strategy(&mut strategy, &input, &req)
            .expect("dark background warm-up");
    }

    // 帧 4：在 x=16（reactive=0.9）与 x=48（reactive=0.0）同时出现 1px 亮色线条（1.5, 0.2, 0.8），mv=(0,0)
    let m4 = temporal.begin_frame(vp, w, h, true);
    assert!(m4.is_history_valid());
    strategy.hdr_push.params[0] = 1.0;
    strategy.history_flags = m4.history_flags;
    strategy.reset_reason = m4.reset_reason;

    let exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("reactive stripe frame");
    let reactive_px = read_rgba16f_pixel(&exec.captures[0].raw_bytes, w, 16, 32);
    let unmasked_px = read_rgba16f_pixel(&exec.captures[0].raw_bytes, w, 48, 32);

    assert!(
        reactive_px[0] > 1.0,
        "ReactiveMask (0.9) pixel at x=16 must immediately follow new bright stripe (> 1.0), got {reactive_px:?}"
    );
    assert!(
        unmasked_px[0] < 0.65,
        "Unmasked (reactive=0.0) pixel at x=48 should be heavily temporally damped by history, got {unmasked_px:?}"
    );
    assert!(
        reactive_px[0] > unmasked_px[0] * 2.0,
        "ReactiveMask must suppress temporal ghosting by > 2x vs unmasked: reactive={reactive_px:?}, unmasked={unmasked_px:?}"
    );
}

#[rustfmt::skip]
const TEST_FULLSCREEN_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000030, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001a, 0x00000026,
    0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
    0x00000009, 0x00736f70, 0x00060005, 0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865,
    0x00040005, 0x0000001a, 0x76755f76, 0x00000000, 0x00060005, 0x00000024, 0x505f6c67, 0x65567265,
    0x78657472, 0x00000000, 0x00060006, 0x00000024, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69,
    0x00070006, 0x00000024, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006,
    0x00000024, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000024,
    0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000026, 0x00000000,
    0x00040047, 0x0000000c, 0x0000000b, 0x0000002a, 0x00040047, 0x0000001a, 0x0000001e, 0x00000000,
    0x00030047, 0x00000024, 0x00000002, 0x00050048, 0x00000024, 0x00000000, 0x0000000b, 0x00000000,
    0x00050048, 0x00000024, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000024, 0x00000002,
    0x0000000b, 0x00000003, 0x00050048, 0x00000024, 0x00000003, 0x0000000b, 0x00000004, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015,
    0x0000000a, 0x00000020, 0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b,
    0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001, 0x00020014,
    0x0000000f, 0x0004002b, 0x00000006, 0x00000011, 0x40400000, 0x0004002b, 0x00000006, 0x00000012,
    0xbf800000, 0x0004002b, 0x0000000a, 0x00000015, 0x00000002, 0x00040020, 0x00000019, 0x00000003,
    0x00000007, 0x0004003b, 0x00000019, 0x0000001a, 0x00000003, 0x0004002b, 0x00000006, 0x0000001c,
    0x3f000000, 0x00040017, 0x00000020, 0x00000006, 0x00000004, 0x00040015, 0x00000021, 0x00000020,
    0x00000000, 0x0004002b, 0x00000021, 0x00000022, 0x00000001, 0x0004001c, 0x00000023, 0x00000006,
    0x00000022, 0x0006001e, 0x00000024, 0x00000020, 0x00000006, 0x00000023, 0x00000023, 0x00040020,
    0x00000025, 0x00000003, 0x00000024, 0x0004003b, 0x00000025, 0x00000026, 0x00000003, 0x0004002b,
    0x0000000a, 0x00000027, 0x00000000, 0x0004002b, 0x00000006, 0x00000029, 0x00000000, 0x0004002b,
    0x00000006, 0x0000002a, 0x3f800000, 0x00040020, 0x0000002e, 0x00000003, 0x00000020, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000008,
    0x00000009, 0x00000007, 0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c, 0x000500aa, 0x0000000f,
    0x00000010, 0x0000000d, 0x0000000e, 0x000600a9, 0x00000006, 0x00000013, 0x00000010, 0x00000011,
    0x00000012, 0x0004003d, 0x0000000a, 0x00000014, 0x0000000c, 0x000500aa, 0x0000000f, 0x00000016,
    0x00000014, 0x00000015, 0x000600a9, 0x00000006, 0x00000017, 0x00000016, 0x00000011, 0x00000012,
    0x00050050, 0x00000007, 0x00000018, 0x00000013, 0x00000017, 0x0003003e, 0x00000009, 0x00000018,
    0x0004003d, 0x00000007, 0x0000001b, 0x00000009, 0x0005008e, 0x00000007, 0x0000001d, 0x0000001b,
    0x0000001c, 0x00050050, 0x00000007, 0x0000001e, 0x0000001c, 0x0000001c, 0x00050081, 0x00000007,
    0x0000001f, 0x0000001d, 0x0000001e, 0x0003003e, 0x0000001a, 0x0000001f, 0x0004003d, 0x00000007,
    0x00000028, 0x00000009, 0x00050051, 0x00000006, 0x0000002b, 0x00000028, 0x00000000, 0x00050051,
    0x00000006, 0x0000002c, 0x00000028, 0x00000001, 0x00070050, 0x00000020, 0x0000002d, 0x0000002b,
    0x0000002c, 0x00000029, 0x0000002a, 0x00050041, 0x0000002e, 0x0000002f, 0x00000026, 0x00000027,
    0x0003003e, 0x0000002f, 0x0000002d, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const TEST_MESH_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000002b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000a000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000013, 0x00000019,
    0x00000024, 0x0000002a, 0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00060005, 0x0000000b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006,
    0x0000000b, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000000b, 0x00000001,
    0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000000b, 0x00000002, 0x435f6c67,
    0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000000b, 0x00000003, 0x435f6c67, 0x446c6c75,
    0x61747369, 0x0065636e, 0x00030005, 0x0000000d, 0x00000000, 0x00050005, 0x00000011, 0x6873654d,
    0x68737550, 0x00000000, 0x00070006, 0x00000011, 0x00000000, 0x7474696a, 0x64657265, 0x70766d5f,
    0x00000000, 0x00060006, 0x00000011, 0x00000001, 0x5f726468, 0x6f6c6f63, 0x00000072, 0x00030005,
    0x00000013, 0x00006370, 0x00040005, 0x00000019, 0x705f6e69, 0x0000736f, 0x00040005, 0x00000024,
    0x6f635f76, 0x00726f6c, 0x00050005, 0x0000002a, 0x6e5f6e69, 0x616d726f, 0x0000006c, 0x00030047,
    0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x00000011,
    0x00000002, 0x00040048, 0x00000011, 0x00000000, 0x00000005, 0x00050048, 0x00000011, 0x00000000,
    0x00000007, 0x00000010, 0x00050048, 0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
    0x00000011, 0x00000001, 0x00000023, 0x00000040, 0x00040047, 0x00000019, 0x0000001e, 0x00000000,
    0x00040047, 0x00000024, 0x0000001e, 0x00000000, 0x00040047, 0x0000002a, 0x0000001e, 0x00000001,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000,
    0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a, 0x00000006, 0x00000009,
    0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c,
    0x00000003, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e,
    0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x00040018, 0x00000010,
    0x00000007, 0x00000004, 0x0004001e, 0x00000011, 0x00000010, 0x00000007, 0x00040020, 0x00000012,
    0x00000009, 0x00000011, 0x0004003b, 0x00000012, 0x00000013, 0x00000009, 0x00040020, 0x00000014,
    0x00000009, 0x00000010, 0x00040017, 0x00000017, 0x00000006, 0x00000003, 0x00040020, 0x00000018,
    0x00000001, 0x00000017, 0x0004003b, 0x00000018, 0x00000019, 0x00000001, 0x0004002b, 0x00000006,
    0x0000001b, 0x3f800000, 0x00040020, 0x00000021, 0x00000003, 0x00000007, 0x00040020, 0x00000023,
    0x00000003, 0x00000017, 0x0004003b, 0x00000023, 0x00000024, 0x00000003, 0x0004002b, 0x0000000e,
    0x00000025, 0x00000001, 0x00040020, 0x00000026, 0x00000009, 0x00000007, 0x0004003b, 0x00000018,
    0x0000002a, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x00050041, 0x00000014, 0x00000015, 0x00000013, 0x0000000f, 0x0004003d, 0x00000010,
    0x00000016, 0x00000015, 0x0004003d, 0x00000017, 0x0000001a, 0x00000019, 0x00050051, 0x00000006,
    0x0000001c, 0x0000001a, 0x00000000, 0x00050051, 0x00000006, 0x0000001d, 0x0000001a, 0x00000001,
    0x00050051, 0x00000006, 0x0000001e, 0x0000001a, 0x00000002, 0x00070050, 0x00000007, 0x0000001f,
    0x0000001c, 0x0000001d, 0x0000001e, 0x0000001b, 0x00050091, 0x00000007, 0x00000020, 0x00000016,
    0x0000001f, 0x00050041, 0x00000021, 0x00000022, 0x0000000d, 0x0000000f, 0x0003003e, 0x00000022,
    0x00000020, 0x00050041, 0x00000026, 0x00000027, 0x00000013, 0x00000025, 0x0004003d, 0x00000007,
    0x00000028, 0x00000027, 0x0008004f, 0x00000017, 0x00000029, 0x00000028, 0x00000028, 0x00000000,
    0x00000001, 0x00000002, 0x0003003e, 0x00000024, 0x00000029, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const TEST_MESH_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000013, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00040005, 0x00000009, 0x5f74756f, 0x00726468, 0x00040005, 0x0000000c, 0x6f635f76,
    0x00726f6c, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000c, 0x0000001e,
    0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
    0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003,
    0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040017, 0x0000000a, 0x00000006,
    0x00000003, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
    0x00000001, 0x0004002b, 0x00000006, 0x0000000e, 0x3f800000, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c,
    0x00050051, 0x00000006, 0x0000000f, 0x0000000d, 0x00000000, 0x00050051, 0x00000006, 0x00000010,
    0x0000000d, 0x00000001, 0x00050051, 0x00000006, 0x00000011, 0x0000000d, 0x00000002, 0x00070050,
    0x00000007, 0x00000012, 0x0000000f, 0x00000010, 0x00000011, 0x0000000e, 0x0003003e, 0x00000009,
    0x00000012, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const TEST_PATTERN_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000004d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000019, 0x00000025,
    0x0000004c, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001cc, 0x00040005,
    0x00000004, 0x6e69616d, 0x00000000, 0x00040005, 0x00000008, 0x65646f6d, 0x00000000, 0x00050005,
    0x0000000b, 0x74746150, 0x506e7265, 0x00687375, 0x00050006, 0x0000000b, 0x00000000, 0x6f6c6f63,
    0x00615f72, 0x00050006, 0x0000000b, 0x00000001, 0x61726170, 0x0000736d, 0x00030005, 0x0000000d,
    0x00006370, 0x00030005, 0x00000017, 0x00007870, 0x00060005, 0x00000019, 0x465f6c67, 0x43676172,
    0x64726f6f, 0x00000000, 0x00040005, 0x00000025, 0x5f74756f, 0x006c6176, 0x00030005, 0x00000041,
    0x00000072, 0x00040005, 0x0000004c, 0x76755f76, 0x00000000, 0x00030047, 0x0000000b, 0x00000002,
    0x00050048, 0x0000000b, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000b, 0x00000001,
    0x00000023, 0x00000010, 0x00040047, 0x00000019, 0x0000000b, 0x0000000f, 0x00040047, 0x00000025,
    0x0000001e, 0x00000000, 0x00040047, 0x0000004c, 0x0000001e, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000001, 0x00040020,
    0x00000007, 0x00000007, 0x00000006, 0x00030016, 0x00000009, 0x00000020, 0x00040017, 0x0000000a,
    0x00000009, 0x00000004, 0x0004001e, 0x0000000b, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c,
    0x00000009, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000009, 0x0004002b, 0x00000006,
    0x0000000e, 0x00000001, 0x00040015, 0x0000000f, 0x00000020, 0x00000000, 0x0004002b, 0x0000000f,
    0x00000010, 0x00000000, 0x00040020, 0x00000011, 0x00000009, 0x00000009, 0x0004002b, 0x00000009,
    0x00000014, 0x3f000000, 0x00040020, 0x00000018, 0x00000001, 0x0000000a, 0x0004003b, 0x00000018,
    0x00000019, 0x00000001, 0x00040020, 0x0000001a, 0x00000001, 0x00000009, 0x0004002b, 0x00000006,
    0x0000001f, 0x00000000, 0x00020014, 0x00000020, 0x00040020, 0x00000024, 0x00000003, 0x0000000a,
    0x0004003b, 0x00000024, 0x00000025, 0x00000003, 0x00040020, 0x00000026, 0x00000009, 0x0000000a,
    0x0004002b, 0x00000006, 0x0000002f, 0x00000010, 0x0004002b, 0x00000006, 0x00000032, 0x00000030,
    0x0004002b, 0x00000009, 0x00000037, 0x3fc00000, 0x0004002b, 0x00000009, 0x00000038, 0x3e4ccccd,
    0x0004002b, 0x00000009, 0x00000039, 0x3f4ccccd, 0x0004002b, 0x00000009, 0x0000003a, 0x3f800000,
    0x0007002c, 0x0000000a, 0x0000003b, 0x00000037, 0x00000038, 0x00000039, 0x0000003a, 0x0004002b,
    0x00000009, 0x0000003d, 0x3dcccccd, 0x0007002c, 0x0000000a, 0x0000003e, 0x0000003d, 0x0000003d,
    0x0000003d, 0x0000003a, 0x00040020, 0x00000040, 0x00000007, 0x00000009, 0x0004002b, 0x00000006,
    0x00000043, 0x00000020, 0x0004002b, 0x00000009, 0x00000045, 0x3f666666, 0x0004002b, 0x00000009,
    0x00000046, 0x00000000, 0x00040017, 0x0000004a, 0x00000009, 0x00000002, 0x00040020, 0x0000004b,
    0x00000001, 0x0000004a, 0x0004003b, 0x0000004b, 0x0000004c, 0x00000001, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000007, 0x00000008,
    0x00000007, 0x0004003b, 0x00000007, 0x00000017, 0x00000007, 0x0004003b, 0x00000040, 0x00000041,
    0x00000007, 0x00060041, 0x00000011, 0x00000012, 0x0000000d, 0x0000000e, 0x00000010, 0x0004003d,
    0x00000009, 0x00000013, 0x00000012, 0x00050081, 0x00000009, 0x00000015, 0x00000013, 0x00000014,
    0x0004006e, 0x00000006, 0x00000016, 0x00000015, 0x0003003e, 0x00000008, 0x00000016, 0x00050041,
    0x0000001a, 0x0000001b, 0x00000019, 0x00000010, 0x0004003d, 0x00000009, 0x0000001c, 0x0000001b,
    0x0004006e, 0x00000006, 0x0000001d, 0x0000001c, 0x0003003e, 0x00000017, 0x0000001d, 0x0004003d,
    0x00000006, 0x0000001e, 0x00000008, 0x000500aa, 0x00000020, 0x00000021, 0x0000001e, 0x0000001f,
    0x000300f7, 0x00000023, 0x00000000, 0x000400fa, 0x00000021, 0x00000022, 0x00000029, 0x000200f8,
    0x00000022, 0x00050041, 0x00000026, 0x00000027, 0x0000000d, 0x0000001f, 0x0004003d, 0x0000000a,
    0x00000028, 0x00000027, 0x0003003e, 0x00000025, 0x00000028, 0x000200f9, 0x00000023, 0x000200f8,
    0x00000029, 0x0004003d, 0x00000006, 0x0000002a, 0x00000008, 0x000500aa, 0x00000020, 0x0000002b,
    0x0000002a, 0x0000000e, 0x000300f7, 0x0000002d, 0x00000000, 0x000400fa, 0x0000002b, 0x0000002c,
    0x0000003f, 0x000200f8, 0x0000002c, 0x0004003d, 0x00000006, 0x0000002e, 0x00000017, 0x000500aa,
    0x00000020, 0x00000030, 0x0000002e, 0x0000002f, 0x0004003d, 0x00000006, 0x00000031, 0x00000017,
    0x000500aa, 0x00000020, 0x00000033, 0x00000031, 0x00000032, 0x000500a6, 0x00000020, 0x00000034,
    0x00000030, 0x00000033, 0x000300f7, 0x00000036, 0x00000000, 0x000400fa, 0x00000034, 0x00000035,
    0x0000003c, 0x000200f8, 0x00000035, 0x0003003e, 0x00000025, 0x0000003b, 0x000200f9, 0x00000036,
    0x000200f8, 0x0000003c, 0x0003003e, 0x00000025, 0x0000003e, 0x000200f9, 0x00000036, 0x000200f8,
    0x00000036, 0x000200f9, 0x0000002d, 0x000200f8, 0x0000003f, 0x0004003d, 0x00000006, 0x00000042,
    0x00000017, 0x000500b1, 0x00000020, 0x00000044, 0x00000042, 0x00000043, 0x000600a9, 0x00000009,
    0x00000047, 0x00000044, 0x00000045, 0x00000046, 0x0003003e, 0x00000041, 0x00000047, 0x0004003d,
    0x00000009, 0x00000048, 0x00000041, 0x00070050, 0x0000000a, 0x00000049, 0x00000048, 0x00000046,
    0x00000046, 0x0000003a, 0x0003003e, 0x00000025, 0x00000049, 0x000200f9, 0x0000002d, 0x000200f8,
    0x0000002d, 0x000200f9, 0x00000023, 0x000200f8, 0x00000023, 0x000100fd, 0x00010038,
];
