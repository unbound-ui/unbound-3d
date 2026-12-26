//! Mesa Lavapipe 无头端到端量化回归测试：验证 `AntiAliasingPart`（Off/FXAA/SMAA）与
//! `MotionVectorsPart`（R4 前置 `Rg16Float` 速度图，Issue #226）。
//!
//! 全程仅依赖 `unbound-3d-core`、`unbound-3d-render` 公开原语与 `unbound-3d-pipelines`，
//! 零 `ash` 依赖，在 Lavapipe 上定量验证：
//! 1. `AntiAliasingPart` 的 `Off` / `Fxaa` / `Smaa` 运行时切换，对高对比细斜线的锯齿平滑收敛，
//!    `OutputColorContract::SrgbEncodedUnorm8` 契约遵守与四象限 Alpha 通道逐像素零破坏；
//! 2. `MotionVectorsPart` 在首帧（无历史）与静止帧输出误差 `< 1e-5` 的零速度图；
//! 3. 相机平移、相机旋转与动态移动物体在 `Rg16Float` 抓图中的速度方向与幅度严格对齐
//!    `mv = curr_uv - prev_uv`（`prev_uv = curr_uv - mv`）跨阶段冻结契约。

use glam::{Mat4, Vec3};
use unbound_3d_core::{
    AntiAliasingConfig, AntiAliasingMode, CameraProjection, CameraState, CullMode, FrontFace,
    MaterialHandle, PbrVertex, RenderLayerMask,
};
use unbound_3d_pipelines::{
    AntiAliasingPart, AntiAliasingPassConfig, DepthNormalPrepassConfig, DepthNormalPrepassPart,
    DynamicMotionDraw, IntermediateCaptureInspector, MotionVectorsConfig, MotionVectorsFrameParams,
    MotionVectorsPart, PassCaptureRequestSet, compute_motion_vector_cpu,
};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, DepthState, DrawCommand, DrawPrimitive, GraphicsPipelineDesc,
    LoadOp, MeshId, OutputColorContract, PassCommand, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, PolygonMode, PrimitiveTopology, RenderResult, RenderStrategy,
    RenderableInstanceEntry, ShaderModuleDesc, ShaderPipelineDesc, ShaderReflectionDesc,
    ShaderStage, StencilState, StoreOp, StrategyFrameInput, StrategyFramePlan, VertexInputLayout,
    look_at_rh_glam, perspective_rh_zo_reverse_z_glam,
};

/// 将 IEEE-754 half-float（`u16`）解码为 `f32`，用于校验 `Rg16Float` 速度图原始字节。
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

/// 从 `Rg16Float` 抓图原始字节中读取指定像素 `(x, y)` 的 `[mv_x, mv_y]`。
fn read_rg16f_pixel(raw: &[u8], width: u32, x: u32, y: u32) -> [f32; 2] {
    let idx = ((y * width + x) as usize) * 4;
    let x_bits = u16::from_le_bytes([raw[idx], raw[idx + 1]]);
    let y_bits = u16::from_le_bytes([raw[idx + 2], raw[idx + 3]]);
    [f16_to_f32(x_bits), f16_to_f32(y_bits)]
}

fn build_diagonal_pattern_pipeline() -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: TEST_FULLSCREEN_VERT_SPV.to_vec(),
            source_label: "test_aa_fullscreen.vert".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: TEST_DIAGONAL_LDR_FRAG_SPV.to_vec(),
            source_label: "test_aa_diagonal_ldr.frag".to_owned(),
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
        color_formats: vec![CanvasFormat::Rgba8Unorm],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size: 0,
    })
}

struct DiagonalAntiAliasingStrategy {
    aa_part: AntiAliasingPart,
}

impl RenderStrategy for DiagonalAntiAliasingStrategy {
    fn name(&self) -> &'static str {
        "test_diagonal_anti_aliasing"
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
        let ldr_canvas = plan.add_canvas(CanvasDesc {
            name: "scene_ldr".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let pat_pso = plan.add_pipeline(build_diagonal_pattern_pipeline());
        plan.add_pass(PassDesc {
            name: "diagonal_ldr_pattern".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: ldr_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: ldr_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: pat_pso,
                push_constants: Vec::new(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        let output_canvas = plan.output_canvas;
        self.aa_part.attach(
            &mut plan,
            ldr_canvas,
            output_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;
        Ok(plan)
    }
}

fn count_intermediate_aa_pixels(rgba: &[u8]) -> usize {
    rgba.as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            let luma =
                (u32::from(px[0]) * 299 + u32::from(px[1]) * 587 + u32::from(px[2]) * 114) / 1000;
            (30..=225).contains(&luma)
        })
        .count()
}

#[test]
fn aa_fxaa_and_smaa_smooth_high_contrast_diagonal_and_preserve_alpha() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession");
    let mut strategy = DiagonalAntiAliasingStrategy {
        aa_part: AntiAliasingPart::new(AntiAliasingPassConfig::off()).expect("valid off"),
    };
    let input = StrategyFrameInput::new(128, 128);

    // 1. Off 模式基线
    let off_exec = inspector
        .capture_strategy(
            &mut strategy,
            &input,
            &PassCaptureRequestSet::new().with_canvas("post_aa_passthrough", "output_color"),
        )
        .expect("off execution");
    let off_rgba = &off_exec.captures[0].raw_bytes;
    let off_mid = count_intermediate_aa_pixels(off_rgba);
    assert_eq!(
        off_mid, 0,
        "binary diagonal input under Off mode should have zero intermediate gray pixels"
    );

    // 2. 运行时切换至 FXAA
    strategy
        .aa_part
        .set_aa_config(AntiAliasingConfig {
            mode: AntiAliasingMode::Fxaa,
            fxaa_subpixel_quality: 0.75,
            smaa_edge_threshold: 0.1,
        })
        .expect("switch to fxaa");
    let fxaa_exec = inspector
        .capture_strategy(
            &mut strategy,
            &input,
            &PassCaptureRequestSet::new().with_canvas("post_aa_fxaa", "output_color"),
        )
        .expect("fxaa execution");
    let fxaa_rgba = &fxaa_exec.captures[0].raw_bytes;
    let fxaa_mid = count_intermediate_aa_pixels(fxaa_rgba);
    assert!(
        fxaa_mid >= 120,
        "FXAA should produce substantial smooth anti-aliased edge pixels along diagonals, got {fxaa_mid}"
    );
    // 严格验证 Alpha 通道逐像素零破坏
    for (i, (off_px, fxaa_px)) in off_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(fxaa_rgba.as_chunks::<4>().0.iter())
        .enumerate()
    {
        assert_eq!(
            fxaa_px[3], off_px[3],
            "FXAA must never overwrite alpha at pixel {i}: expected {}, got {}",
            off_px[3], fxaa_px[3]
        );
    }
    // 远离斜线的平坦背景角点保持原值
    assert_eq!(
        &fxaa_rgba[0..4],
        &off_rgba[0..4],
        "FXAA must not blur flat background corner"
    );

    // 3. 运行时切换至 SMAA
    strategy
        .aa_part
        .set_aa_config(AntiAliasingConfig {
            mode: AntiAliasingMode::Smaa,
            fxaa_subpixel_quality: 0.75,
            smaa_edge_threshold: 0.1,
        })
        .expect("switch to smaa");
    let smaa_exec = inspector
        .capture_strategy(
            &mut strategy,
            &input,
            &PassCaptureRequestSet::new()
                .with_canvas("post_aa_smaa_edges", "post_aa_smaa_edges_tex")
                .with_canvas("post_aa_smaa_weights", "post_aa_smaa_weights_tex")
                .with_canvas("post_aa_smaa_blend", "output_color"),
        )
        .expect("smaa execution");
    assert_eq!(smaa_exec.captures.len(), 3);
    let smaa_rgba = &smaa_exec.captures[2].raw_bytes;
    let smaa_mid = count_intermediate_aa_pixels(smaa_rgba);
    assert!(
        smaa_mid >= 80,
        "SMAA should produce substantial smooth anti-aliased edge pixels along diagonals, got {smaa_mid}"
    );
    // 严格验证 Alpha 通道逐像素零破坏
    for (i, (off_px, smaa_px)) in off_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(smaa_rgba.as_chunks::<4>().0.iter())
        .enumerate()
    {
        assert_eq!(
            smaa_px[3], off_px[3],
            "SMAA must never overwrite alpha at pixel {i}: expected {}, got {}",
            off_px[3], smaa_px[3]
        );
    }
    assert_eq!(
        &smaa_rgba[0..4],
        &off_rgba[0..4],
        "SMAA must not blur flat background corner"
    );

    // 4. 运行时切回 Off，输出与初始 Off 逐字节完全一致
    strategy
        .aa_part
        .set_aa_config(AntiAliasingConfig {
            mode: AntiAliasingMode::Off,
            ..AntiAliasingConfig::default()
        })
        .expect("switch back to off");
    let off_again = inspector
        .capture_strategy(
            &mut strategy,
            &input,
            &PassCaptureRequestSet::new().with_canvas("post_aa_passthrough", "output_color"),
        )
        .expect("off again execution");
    assert_eq!(off_again.captures[0].raw_bytes, *off_rgba);
}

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

struct MotionVectorsTestStrategy {
    prepass: DepthNormalPrepassPart,
    mv_part: MotionVectorsPart,
    curr_vp: [[f32; 4]; 4],
    prev_vp: Option<[[f32; 4]; 4]>,
    static_model: [[f32; 4]; 4],
    dynamic_draws: Vec<DynamicMotionDraw>,
    extra_prepass_draws: Vec<(RenderLayerMask, [[f32; 4]; 4])>,
}

impl RenderStrategy for MotionVectorsTestStrategy {
    fn name(&self) -> &'static str {
        "test_motion_vectors_strategy"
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

        let prepass_out = self
            .prepass
            .attach(&mut plan, self.curr_vp, self.static_model)?;

        // 若场景中存在不同模型矩阵的动态前景物体，补充写入同一深度缓冲以便只读深度测试精确匹配。
        if !self.extra_prepass_draws.is_empty() {
            let mut cmds = Vec::with_capacity(self.extra_prepass_draws.len());
            for &(mask, model) in &self.extra_prepass_draws {
                let mut pc = Vec::with_capacity(128);
                pc.extend_from_slice(bytemuck::bytes_of(&self.curr_vp));
                pc.extend_from_slice(bytemuck::bytes_of(&model));
                cmds.push(PassCommand::Draw(DrawCommand {
                    pipeline: prepass_out.pipeline,
                    push_constants: pc,
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: mask,
                        material_override: None,
                    },
                }));
            }
            plan.add_pass(PassDesc {
                name: "prepass_dynamic_depth".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: prepass_out.normal_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                    PassResourceBinding {
                        canvas: prepass_out.depth_canvas,
                        access: PassResourceAccess::DepthStencilWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: prepass_out.normal_canvas,
                    load_op: LoadOp::Load,
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: Some(unbound_3d_render::DepthStencilAttachmentDesc {
                    canvas: prepass_out.depth_canvas,
                    depth_load_op: LoadOp::Load,
                    depth_store_op: StoreOp::Store,
                    stencil_load_op: LoadOp::Load,
                    stencil_store_op: StoreOp::Store,
                    read_only: false,
                }),
                side_effect: false,
                capture_output: false,
                commands: cmds,
            });
        }

        let params = MotionVectorsFrameParams::new(self.curr_vp, self.prev_vp)
            .with_jitter_ndc(input.jitter_ndc);
        self.mv_part.attach(
            &mut plan,
            prepass_out.depth_canvas,
            &params,
            &self.dynamic_draws,
        )?;

        // 最小清屏写入最终输出画布以满足 StrategyFramePlan 契约。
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
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        Ok(plan)
    }
}

#[test]
fn motion_vectors_first_frame_and_stationary_are_zero_within_1e_5() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession");
    let (verts, indices) = unit_front_quad(4.0);
    inspector
        .upload_mesh(MeshId(1), &verts, &indices)
        .expect("upload background quad");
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
    let vp = camera_vp(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, w, h);
    let mut mv_cfg = MotionVectorsConfig::standard();
    mv_cfg.side_effect = true;

    let mut strategy = MotionVectorsTestStrategy {
        prepass: DepthNormalPrepassPart::new(DepthNormalPrepassConfig::standard(
            RenderLayerMask::DEFAULT,
        ))
        .expect("prepass"),
        mv_part: MotionVectorsPart::new(mv_cfg).expect("mv_part"),
        curr_vp: vp,
        prev_vp: None,
        static_model: Mat4::IDENTITY.to_cols_array_2d(),
        dynamic_draws: Vec::new(),
        extra_prepass_draws: Vec::new(),
    };

    let input = StrategyFrameInput::new(w, h);
    let req = PassCaptureRequestSet::new().with_canvas("motion_vectors_camera", "motion_vectors");

    // 1. 首帧无历史矩阵 -> 全屏严格零速度 (< 1e-5)
    let first_exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("first frame mv");
    let cap = &first_exec.captures[0];
    assert_eq!(cap.format, CanvasFormat::Rg16Float);
    for y in 0..h {
        for x in 0..w {
            let mv = read_rg16f_pixel(&cap.raw_bytes, w, x, y);
            assert!(
                mv[0].abs() < 1e-5 && mv[1].abs() < 1e-5,
                "first frame mv at ({x},{y}) must be < 1e-5, got {mv:?}"
            );
        }
    }

    // 2. 静止帧（curr_vp == prev_vp）-> 全屏严格零速度 (< 1e-5)
    strategy.prev_vp = Some(vp);
    let still_exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("stationary frame mv");
    let cap_still = &still_exec.captures[0];
    for y in 0..h {
        for x in 0..w {
            let mv = read_rg16f_pixel(&cap_still.raw_bytes, w, x, y);
            assert!(
                mv[0].abs() < 1e-5 && mv[1].abs() < 1e-5,
                "stationary frame mv at ({x},{y}) must be < 1e-5, got {mv:?}"
            );
        }
    }
}

#[test]
fn motion_vectors_camera_translation_and_rotation_match_cpu_contract() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession");
    let (verts, indices) = unit_front_quad(6.0);
    inspector
        .upload_mesh(MeshId(1), &verts, &indices)
        .expect("upload quad");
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
    let mut prepass_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    prepass_cfg.cull_mode = CullMode::None;
    let mut mv_cfg = MotionVectorsConfig::standard();
    mv_cfg.side_effect = true;
    mv_cfg.cull_mode = CullMode::None;

    // 子用例 A：相机向右(+X)向下(-Y)平移
    let prev_vp = camera_vp(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.0, 0.0, 0.0), w, h);
    let curr_vp = camera_vp(Vec3::new(0.4, -0.2, 5.0), Vec3::new(0.4, -0.2, 0.0), w, h);

    let mut strategy = MotionVectorsTestStrategy {
        prepass: DepthNormalPrepassPart::new(prepass_cfg).expect("prepass"),
        mv_part: MotionVectorsPart::new(mv_cfg).expect("mv_part"),
        curr_vp,
        prev_vp: Some(prev_vp),
        static_model: Mat4::IDENTITY.to_cols_array_2d(),
        dynamic_draws: Vec::new(),
        extra_prepass_draws: Vec::new(),
    };

    let input = StrategyFrameInput::new(w, h);
    let req = PassCaptureRequestSet::new().with_canvas("motion_vectors_camera", "motion_vectors");

    let trans_exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("camera translation mv");
    let cap = &trans_exec.captures[0];
    // 屏幕中心像素 (32, 32) 在 z=0 平面上对应的世界点位于当前相机视线中心 (0.4, -0.2, 0.0)
    let gpu_mv = read_rg16f_pixel(&cap.raw_bytes, w, 32, 32);
    let expected_mv =
        compute_motion_vector_cpu(curr_vp, prev_vp, [0.4, -0.2, 0.0], [0.4, -0.2, 0.0]);
    assert!(
        gpu_mv[0] < -0.02,
        "camera moving +X shifts static scene -X in UV (mv.x < 0), got {gpu_mv:?}"
    );
    assert!(
        (gpu_mv[0] - expected_mv[0]).abs() < 3e-3 && (gpu_mv[1] - expected_mv[1]).abs() < 3e-3,
        "camera translation mv mismatch: gpu={gpu_mv:?}, expected={expected_mv:?}"
    );

    // 子用例 B：相机绕 Y 轴向右偏航旋转（look target 从 x=0 偏至 x=+0.5）
    let rot_curr_vp = camera_vp(Vec3::new(0.0, 0.0, 5.0), Vec3::new(0.5, 0.0, 0.0), w, h);
    strategy.curr_vp = rot_curr_vp;
    let rot_exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("camera rotation mv");
    let rot_gpu_mv = read_rg16f_pixel(&rot_exec.captures[0].raw_bytes, w, 32, 32);
    let rot_expected_mv =
        compute_motion_vector_cpu(rot_curr_vp, prev_vp, [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]);
    assert!(
        rot_gpu_mv[0] < -0.02,
        "camera yawing right shifts static scene left in UV (mv.x < 0), got {rot_gpu_mv:?}"
    );
    assert!(
        (rot_gpu_mv[0] - rot_expected_mv[0]).abs() < 3e-3
            && (rot_gpu_mv[1] - rot_expected_mv[1]).abs() < 3e-3,
        "camera rotation mv mismatch: gpu={rot_gpu_mv:?}, expected={rot_expected_mv:?}"
    );
}

#[test]
fn motion_vectors_dynamic_object_overrides_static_background_accurately() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Lavapipe OffscreenGraphSession");
    let (bg_verts, bg_indices) = unit_front_quad(6.0);
    let (fg_verts, fg_indices) = unit_front_quad(0.6);
    inspector
        .upload_mesh(MeshId(1), &bg_verts, &bg_indices)
        .expect("upload bg");
    inspector
        .upload_mesh(MeshId(2), &fg_verts, &fg_indices)
        .expect("upload fg");

    let bg_mask = RenderLayerMask::from_raw(1 << 0);
    let fg_mask = RenderLayerMask::from_raw(1 << 1);
    inspector.set_instances(vec![
        RenderableInstanceEntry {
            instance_id: 1,
            mesh_id: MeshId(1),
            layer_mask: bg_mask,
            material: MaterialHandle::default(),
            visible: true,
            buffer_slot: 0,
        },
        RenderableInstanceEntry {
            instance_id: 2,
            mesh_id: MeshId(2),
            layer_mask: fg_mask,
            material: MaterialHandle::default(),
            visible: true,
            buffer_slot: 0,
        },
    ]);

    let w = 64_u32;
    let h = 64_u32;
    let vp = camera_vp(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, w, h);

    // 静止相机；前景动态物体从 (-0.4, 0.0, 1.0) 移动到 (+0.2, 0.0, 1.0)
    let prev_model = Mat4::from_translation(Vec3::new(-0.4, 0.0, 1.0)).to_cols_array_2d();
    let curr_model = Mat4::from_translation(Vec3::new(0.2, 0.0, 1.0)).to_cols_array_2d();

    let mut prepass_cfg = DepthNormalPrepassConfig::standard(bg_mask);
    prepass_cfg.cull_mode = CullMode::None;
    let mut mv_cfg = MotionVectorsConfig::standard();
    mv_cfg.side_effect = true;
    mv_cfg.cull_mode = CullMode::None;

    let mut strategy = MotionVectorsTestStrategy {
        prepass: DepthNormalPrepassPart::new(prepass_cfg).expect("prepass"),
        mv_part: MotionVectorsPart::new(mv_cfg).expect("mv_part"),
        curr_vp: vp,
        prev_vp: Some(vp),
        static_model: Mat4::IDENTITY.to_cols_array_2d(),
        dynamic_draws: vec![DynamicMotionDraw::new(fg_mask, curr_model, prev_model)],
        extra_prepass_draws: vec![(fg_mask, curr_model)],
    };

    let input = StrategyFrameInput::new(w, h);
    let req = PassCaptureRequestSet::new().with_canvas("motion_vectors_dynamic", "motion_vectors");

    let exec = inspector
        .capture_strategy(&mut strategy, &input, &req)
        .expect("dynamic object mv");
    let cap = &exec.captures[0];

    // 1. 静态背景角落像素 (4, 4) 保持严格零速度 (< 1e-5)
    let bg_mv = read_rg16f_pixel(&cap.raw_bytes, w, 4, 4);
    assert!(
        bg_mv[0].abs() < 1e-5 && bg_mv[1].abs() < 1e-5,
        "static background must remain zero velocity, got {bg_mv:?}"
    );

    // 2. 动态前景物体中心在世界坐标 (0.2, 0.0, 1.0)，对应屏幕中心偏右像素
    //    物体向右(+X)移动 -> curr_uv.x > prev_uv.x -> mv.x > 0
    let fg_mv = read_rg16f_pixel(&cap.raw_bytes, w, 34, 32);
    let expected_fg_mv = compute_motion_vector_cpu(vp, vp, [0.2, 0.0, 1.0], [-0.4, 0.0, 1.0]);
    assert!(
        fg_mv[0] > 0.05,
        "dynamic object moving +X must produce positive mv.x, got {fg_mv:?}"
    );
    assert!(
        (fg_mv[0] - expected_fg_mv[0]).abs() < 3e-3 && (fg_mv[1] - expected_fg_mv[1]).abs() < 3e-3,
        "dynamic object mv mismatch: gpu={fg_mv:?}, expected={expected_fg_mv:?}"
    );
}

#[rustfmt::skip]
const TEST_FULLSCREEN_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000031, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00000029,
    0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005,
    0x0000000c, 0x00736f70, 0x00060005, 0x00000016, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000,
    0x00060006, 0x00000016, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x00000016,
    0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x00000016, 0x00000002,
    0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000016, 0x00000003, 0x435f6c67,
    0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x00000018, 0x00000000, 0x00060005, 0x0000001c,
    0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00040005, 0x00000029, 0x76755f76, 0x00000000,
    0x00030047, 0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000,
    0x00050048, 0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016, 0x00000002,
    0x0000000b, 0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047,
    0x0000001c, 0x0000000b, 0x0000002a, 0x00040047, 0x00000029, 0x0000001e, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b,
    0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a, 0x00000007, 0x00000009, 0x00040020,
    0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006, 0x0000000d, 0xbf800000, 0x0005002c,
    0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x40400000,
    0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d, 0x0005002c, 0x00000007, 0x00000011,
    0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012, 0x0000000e, 0x00000010, 0x00000011,
    0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b, 0x00000008, 0x00000014, 0x00000001,
    0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e, 0x00000016, 0x00000013, 0x00000006,
    0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003, 0x00000016, 0x0004003b, 0x00000017,
    0x00000018, 0x00000003, 0x00040015, 0x00000019, 0x00000020, 0x00000001, 0x0004002b, 0x00000019,
    0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001, 0x00000019, 0x0004003b, 0x0000001b,
    0x0000001c, 0x00000001, 0x00040020, 0x0000001e, 0x00000007, 0x00000007, 0x0004002b, 0x00000006,
    0x00000021, 0x00000000, 0x0004002b, 0x00000006, 0x00000022, 0x3f800000, 0x00040020, 0x00000026,
    0x00000003, 0x00000013, 0x00040020, 0x00000028, 0x00000003, 0x00000007, 0x0004003b, 0x00000028,
    0x00000029, 0x00000003, 0x0004002b, 0x00000006, 0x0000002d, 0x3f000000, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x0000000b, 0x0000000c,
    0x00000007, 0x0003003e, 0x0000000c, 0x00000012, 0x0004003d, 0x00000019, 0x0000001d, 0x0000001c,
    0x00050041, 0x0000001e, 0x0000001f, 0x0000000c, 0x0000001d, 0x0004003d, 0x00000007, 0x00000020,
    0x0000001f, 0x00050051, 0x00000006, 0x00000023, 0x00000020, 0x00000000, 0x00050051, 0x00000006,
    0x00000024, 0x00000020, 0x00000001, 0x00070050, 0x00000013, 0x00000025, 0x00000023, 0x00000024,
    0x00000021, 0x00000022, 0x00050041, 0x00000026, 0x00000027, 0x00000018, 0x0000001a, 0x0003003e,
    0x00000027, 0x00000025, 0x0004003d, 0x00000019, 0x0000002a, 0x0000001c, 0x00050041, 0x0000001e,
    0x0000002b, 0x0000000c, 0x0000002a, 0x0004003d, 0x00000007, 0x0000002c, 0x0000002b, 0x0005008e,
    0x00000007, 0x0000002e, 0x0000002c, 0x0000002d, 0x00050050, 0x00000007, 0x0000002f, 0x0000002d,
    0x0000002d, 0x00050081, 0x00000007, 0x00000030, 0x0000002e, 0x0000002f, 0x0003003e, 0x00000029,
    0x00000030, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const TEST_DIAGONAL_LDR_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000006a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000063, 0x00030010,
    0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00030005, 0x00000008, 0x00003164, 0x00040005, 0x0000000b, 0x76755f76, 0x00000000,
    0x00030005, 0x0000001b, 0x00003264, 0x00040005, 0x00000028, 0x6c5f6e6f, 0x00656e69, 0x00030005,
    0x00000031, 0x00626772, 0x00040005, 0x00000039, 0x68706c61, 0x00000061, 0x00050005, 0x00000063,
    0x5f74756f, 0x6f6c6f63, 0x00000072, 0x00040047, 0x0000000b, 0x0000001e, 0x00000000, 0x00040047,
    0x00000063, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040017,
    0x00000009, 0x00000006, 0x00000002, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b,
    0x0000000a, 0x0000000b, 0x00000001, 0x00040015, 0x0000000c, 0x00000020, 0x00000000, 0x0004002b,
    0x0000000c, 0x0000000d, 0x00000001, 0x00040020, 0x0000000e, 0x00000001, 0x00000006, 0x0004002b,
    0x00000006, 0x00000011, 0x3f000000, 0x0004002b, 0x00000006, 0x00000013, 0x3eb33333, 0x0004002b,
    0x0000000c, 0x00000014, 0x00000000, 0x0004002b, 0x00000006, 0x0000001f, 0x3e99999a, 0x00020014,
    0x00000026, 0x00040020, 0x00000027, 0x00000007, 0x00000026, 0x0004002b, 0x00000006, 0x0000002a,
    0x3c656042, 0x00040017, 0x0000002f, 0x00000006, 0x00000003, 0x00040020, 0x00000030, 0x00000007,
    0x0000002f, 0x0004002b, 0x00000006, 0x00000033, 0x3f75c28f, 0x0006002c, 0x0000002f, 0x00000034,
    0x00000033, 0x00000033, 0x00000033, 0x0004002b, 0x00000006, 0x00000035, 0x3d75c28f, 0x0004002b,
    0x00000006, 0x00000036, 0x3da3d70a, 0x0006002c, 0x0000002f, 0x00000037, 0x00000035, 0x00000035,
    0x00000036, 0x0004002b, 0x00000006, 0x0000003a, 0x3f800000, 0x0004002b, 0x00000006, 0x00000046,
    0x3e800000, 0x0004002b, 0x00000006, 0x0000005f, 0x3f400000, 0x00040017, 0x00000061, 0x00000006,
    0x00000004, 0x00040020, 0x00000062, 0x00000003, 0x00000061, 0x0004003b, 0x00000062, 0x00000063,
    0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x00000007, 0x00000008, 0x00000007, 0x0004003b, 0x00000007, 0x0000001b, 0x00000007,
    0x0004003b, 0x00000027, 0x00000028, 0x00000007, 0x0004003b, 0x00000030, 0x00000031, 0x00000007,
    0x0004003b, 0x00000007, 0x00000039, 0x00000007, 0x00050041, 0x0000000e, 0x0000000f, 0x0000000b,
    0x0000000d, 0x0004003d, 0x00000006, 0x00000010, 0x0000000f, 0x00050083, 0x00000006, 0x00000012,
    0x00000010, 0x00000011, 0x00050041, 0x0000000e, 0x00000015, 0x0000000b, 0x00000014, 0x0004003d,
    0x00000006, 0x00000016, 0x00000015, 0x00050083, 0x00000006, 0x00000017, 0x00000016, 0x00000011,
    0x00050085, 0x00000006, 0x00000018, 0x00000013, 0x00000017, 0x00050083, 0x00000006, 0x00000019,
    0x00000012, 0x00000018, 0x0006000c, 0x00000006, 0x0000001a, 0x00000001, 0x00000004, 0x00000019,
    0x0003003e, 0x00000008, 0x0000001a, 0x00050041, 0x0000000e, 0x0000001c, 0x0000000b, 0x00000014,
    0x0004003d, 0x00000006, 0x0000001d, 0x0000001c, 0x00050083, 0x00000006, 0x0000001e, 0x0000001d,
    0x00000011, 0x00050041, 0x0000000e, 0x00000020, 0x0000000b, 0x0000000d, 0x0004003d, 0x00000006,
    0x00000021, 0x00000020, 0x00050083, 0x00000006, 0x00000022, 0x00000021, 0x00000011, 0x00050085,
    0x00000006, 0x00000023, 0x0000001f, 0x00000022, 0x00050081, 0x00000006, 0x00000024, 0x0000001e,
    0x00000023, 0x0006000c, 0x00000006, 0x00000025, 0x00000001, 0x00000004, 0x00000024, 0x0003003e,
    0x0000001b, 0x00000025, 0x0004003d, 0x00000006, 0x00000029, 0x00000008, 0x000500b8, 0x00000026,
    0x0000002b, 0x00000029, 0x0000002a, 0x0004003d, 0x00000006, 0x0000002c, 0x0000001b, 0x000500b8,
    0x00000026, 0x0000002d, 0x0000002c, 0x0000002a, 0x000500a6, 0x00000026, 0x0000002e, 0x0000002b,
    0x0000002d, 0x0003003e, 0x00000028, 0x0000002e, 0x0004003d, 0x00000026, 0x00000032, 0x00000028,
    0x000600a9, 0x0000002f, 0x00000038, 0x00000032, 0x00000034, 0x00000037, 0x0003003e, 0x00000031,
    0x00000038, 0x0003003e, 0x00000039, 0x0000003a, 0x00050041, 0x0000000e, 0x0000003b, 0x0000000b,
    0x00000014, 0x0004003d, 0x00000006, 0x0000003c, 0x0000003b, 0x000500b8, 0x00000026, 0x0000003d,
    0x0000003c, 0x00000011, 0x000300f7, 0x0000003f, 0x00000000, 0x000400fa, 0x0000003d, 0x0000003e,
    0x0000003f, 0x000200f8, 0x0000003e, 0x00050041, 0x0000000e, 0x00000040, 0x0000000b, 0x0000000d,
    0x0004003d, 0x00000006, 0x00000041, 0x00000040, 0x000500b8, 0x00000026, 0x00000042, 0x00000041,
    0x00000011, 0x000200f9, 0x0000003f, 0x000200f8, 0x0000003f, 0x000700f5, 0x00000026, 0x00000043,
    0x0000003d, 0x00000005, 0x00000042, 0x0000003e, 0x000300f7, 0x00000045, 0x00000000, 0x000400fa,
    0x00000043, 0x00000044, 0x00000047, 0x000200f8, 0x00000044, 0x0003003e, 0x00000039, 0x00000046,
    0x000200f9, 0x00000045, 0x000200f8, 0x00000047, 0x00050041, 0x0000000e, 0x00000048, 0x0000000b,
    0x00000014, 0x0004003d, 0x00000006, 0x00000049, 0x00000048, 0x000500be, 0x00000026, 0x0000004a,
    0x00000049, 0x00000011, 0x000300f7, 0x0000004c, 0x00000000, 0x000400fa, 0x0000004a, 0x0000004b,
    0x0000004c, 0x000200f8, 0x0000004b, 0x00050041, 0x0000000e, 0x0000004d, 0x0000000b, 0x0000000d,
    0x0004003d, 0x00000006, 0x0000004e, 0x0000004d, 0x000500b8, 0x00000026, 0x0000004f, 0x0000004e,
    0x00000011, 0x000200f9, 0x0000004c, 0x000200f8, 0x0000004c, 0x000700f5, 0x00000026, 0x00000050,
    0x0000004a, 0x00000047, 0x0000004f, 0x0000004b, 0x000300f7, 0x00000052, 0x00000000, 0x000400fa,
    0x00000050, 0x00000051, 0x00000053, 0x000200f8, 0x00000051, 0x0003003e, 0x00000039, 0x00000011,
    0x000200f9, 0x00000052, 0x000200f8, 0x00000053, 0x00050041, 0x0000000e, 0x00000054, 0x0000000b,
    0x00000014, 0x0004003d, 0x00000006, 0x00000055, 0x00000054, 0x000500b8, 0x00000026, 0x00000056,
    0x00000055, 0x00000011, 0x000300f7, 0x00000058, 0x00000000, 0x000400fa, 0x00000056, 0x00000057,
    0x00000058, 0x000200f8, 0x00000057, 0x00050041, 0x0000000e, 0x00000059, 0x0000000b, 0x0000000d,
    0x0004003d, 0x00000006, 0x0000005a, 0x00000059, 0x000500be, 0x00000026, 0x0000005b, 0x0000005a,
    0x00000011, 0x000200f9, 0x00000058, 0x000200f8, 0x00000058, 0x000700f5, 0x00000026, 0x0000005c,
    0x00000056, 0x00000053, 0x0000005b, 0x00000057, 0x000300f7, 0x0000005e, 0x00000000, 0x000400fa,
    0x0000005c, 0x0000005d, 0x00000060, 0x000200f8, 0x0000005d, 0x0003003e, 0x00000039, 0x0000005f,
    0x000200f9, 0x0000005e, 0x000200f8, 0x00000060, 0x0003003e, 0x00000039, 0x0000003a, 0x000200f9,
    0x0000005e, 0x000200f8, 0x0000005e, 0x000200f9, 0x00000052, 0x000200f8, 0x00000052, 0x000200f9,
    0x00000045, 0x000200f8, 0x00000045, 0x0004003d, 0x0000002f, 0x00000064, 0x00000031, 0x0004003d,
    0x00000006, 0x00000065, 0x00000039, 0x00050051, 0x00000006, 0x00000066, 0x00000064, 0x00000000,
    0x00050051, 0x00000006, 0x00000067, 0x00000064, 0x00000001, 0x00050051, 0x00000006, 0x00000068,
    0x00000064, 0x00000002, 0x00070050, 0x00000061, 0x00000069, 0x00000066, 0x00000067, 0x00000068,
    0x00000065, 0x0003003e, 0x00000063, 0x00000069, 0x000100fd, 0x00010038,
];
