use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use unbound_3d_core::{
    AntiAliasingConfig, AntiAliasingMode, CullMode, FrontFace, MaterialHandle, PbrVertex,
    RenderLayerMask,
};
use unbound_3d_pipelines::passes::standard_pbr_vertex_layout;
use unbound_3d_pipelines::{
    AntiAliasingPart, AntiAliasingPassConfig, BloomTonemapConfig, BloomTonemapPart,
    DefaultPbrStrategy, DepthNormalPrepassConfig, DepthNormalPrepassPart,
    IntermediateCaptureInspector, MotionVectorsConfig, MotionVectorsFrameParams, MotionVectorsPart,
    PassCaptureRequestSet, TaaCameraMatrices, TaaFrameParams, TaaJitterPeriod, TaaPart,
    TaaPassConfig, TaaTemporalState,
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

use crate::metrics::{
    Gate4TaaMetrics, count_non_finite_rgb, decode_rgba16f_rgb, f16_to_f32, rgb_rmse,
};
use crate::spv_helpers::{
    TEST_FULLSCREEN_VERT_SPV, TEST_MESH_FRAG_SPV, TEST_MESH_VERT_SPV, TEST_PATTERN_FRAG_SPV,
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

fn read_rgba16f_pixel(raw: &[u8], width: u32, x: u32, y: u32) -> [f32; 4] {
    let base = ((y * width + x) as usize) * 8;
    [
        f16_to_f32(u16::from_le_bytes([raw[base], raw[base + 1]])),
        f16_to_f32(u16::from_le_bytes([raw[base + 2], raw[base + 3]])),
        f16_to_f32(u16::from_le_bytes([raw[base + 4], raw[base + 5]])),
        f16_to_f32(u16::from_le_bytes([raw[base + 6], raw[base + 7]])),
    ]
}

fn camera_vp(eye: Vec3, target: Vec3, width: u32, height: u32) -> [[f32; 4]; 4] {
    let view = look_at_rh_glam(eye, target, Vec3::Y);
    let proj = perspective_rh_zo_reverse_z_glam(
        45.0_f32.to_radians(),
        width as f32 / height as f32,
        0.1,
        50.0,
    );
    (proj * view).to_cols_array_2d()
}

fn tilted_quad_mesh(half_extent: f32) -> (Vec<PbrVertex>, Vec<u32>) {
    let angle = 22.0_f32.to_radians();
    let (s, c) = angle.sin_cos();
    let rot = |x: f32, y: f32| [x * c - y * s, x * s + y * c, 0.0];
    let verts = vec![
        PbrVertex {
            position: rot(-half_extent, -half_extent),
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: rot(half_extent, -half_extent),
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 1.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: rot(half_extent, half_extent),
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: rot(-half_extent, half_extent),
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0, 1.0],
            uv0: [0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    (verts, vec![0, 1, 2, 0, 2, 3])
}

fn build_hdr_mesh_pipeline() -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: TEST_MESH_VERT_SPV.to_vec(),
            source_label: "r4_gate_taa_mesh.vert".to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size: core::mem::size_of::<MeshPush>() as u32,
                workgroup_size: [0, 0, 0],
                bindings: Vec::new(),
            },
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: TEST_MESH_FRAG_SPV.to_vec(),
            source_label: "r4_gate_taa_mesh.frag".to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size: core::mem::size_of::<MeshPush>() as u32,
                workgroup_size: [0, 0, 0],
                bindings: Vec::new(),
            },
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
            source_label: "r4_gate_fullscreen.vert".to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size: core::mem::size_of::<PatternPush>() as u32,
                workgroup_size: [0, 0, 0],
                bindings: Vec::new(),
            },
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: TEST_PATTERN_FRAG_SPV.to_vec(),
            source_label: "r4_gate_pattern.frag".to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size: core::mem::size_of::<PatternPush>() as u32,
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
        color_formats: vec![color_format],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size: core::mem::size_of::<PatternPush>() as u32,
    })
}

struct TaaConvergenceStrategy {
    prepass: DepthNormalPrepassPart,
    mv_part: MotionVectorsPart,
    taa_part: TaaPart,
    tonemap_part: BloomTonemapPart,
    aa_part: AntiAliasingPart,
    matrices: Option<TaaCameraMatrices>,
    model: [[f32; 4]; 4],
    quad_hdr_color: [f32; 4],
}

impl RenderStrategy for TaaConvergenceStrategy {
    fn name(&self) -> &'static str {
        "r4_gate_taa_convergence"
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

        let m = self.matrices.expect("matrices must be set");
        let pre = self
            .prepass
            .attach(&mut plan, m.jittered_view_proj, self.model)?;

        let mut mv_params =
            MotionVectorsFrameParams::new(m.unjittered_view_proj, Some(m.unjittered_view_proj));
        mv_params.curr_jitter_ndc = m.jitter_ndc;
        let mv_out = self
            .mv_part
            .attach(&mut plan, pre.depth_canvas, &mv_params, &[])?;

        let curr_hdr = plan.add_canvas(CanvasDesc {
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
        let mesh_push = MeshPush {
            jittered_mvp: (Mat4::from_cols_array_2d(&m.jittered_view_proj)
                * Mat4::from_cols_array_2d(&self.model))
            .to_cols_array_2d(),
            hdr_color: self.quad_hdr_color,
        };
        plan.add_pass(PassDesc {
            name: "scene_hdr_mesh".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: curr_hdr,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: curr_hdr,
                load_op: LoadOp::Clear([0.05, 0.05, 0.08, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: mesh_pso,
                push_constants: bytemuck::bytes_of(&mesh_push).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: RenderLayerMask::DEFAULT,
                    material_override: None,
                },
            })],
        });

        let taa_out = self.taa_part.attach(
            &mut plan,
            curr_hdr,
            mv_out.motion_canvas,
            None,
            TaaFrameParams {
                history_flags: m.history_flags,
                reset_reason: m.reset_reason,
            },
            input.viewport_width,
            input.viewport_height,
        )?;

        let out_canvas = plan.output_canvas;
        let _tonemap = self.tonemap_part.attach(
            &mut plan,
            taa_out.resolved_hdr_canvas,
            out_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;
        let _aa = self.aa_part.attach(
            &mut plan,
            out_canvas,
            out_canvas,
            input.viewport_width,
            input.viewport_height,
        )?;
        Ok(plan)
    }
}

struct SyntheticTaaStrategy {
    taa_part: TaaPart,
    hdr_push: PatternPush,
    reactive_push: Option<PatternPush>,
    history_flags: u32,
    reset_reason: HistoryResetReason,
}

impl RenderStrategy for SyntheticTaaStrategy {
    fn name(&self) -> &'static str {
        "r4_gate_synthetic_taa"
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
            name: "curr_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let depth = plan.add_canvas(CanvasDesc {
            name: "synth_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let mv = plan.add_canvas(CanvasDesc {
            name: "synth_mv".to_owned(),
            format: CanvasFormat::Rg16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        let hdr_pso = plan.add_pipeline(build_pattern_pipeline(CanvasFormat::Rgba16Float));
        plan.add_pass(PassDesc {
            name: "synth_hdr".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: curr_hdr,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: Vec::new(),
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

        plan.add_pass(PassDesc {
            name: "synth_depth_mv_clear".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: mv,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: mv,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(unbound_3d_render::DepthStencilAttachmentDesc {
                canvas: depth,
                depth_load_op: LoadOp::Clear(0.5),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let reactive_canvas = if let Some(reactive_push) = self.reactive_push {
            let r_id = plan.add_canvas(CanvasDesc {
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
                name: "synth_reactive".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: r_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: r_id,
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
            Some(r_id)
        } else {
            None
        };

        let _taa = self.taa_part.attach(
            &mut plan,
            curr_hdr,
            mv,
            reactive_canvas,
            TaaFrameParams {
                history_flags: self.history_flags,
                reset_reason: self.reset_reason,
            },
            input.viewport_width,
            input.viewport_height,
        )?;

        let out_canvas = plan.output_canvas;
        plan.add_pass(PassDesc {
            name: "clear_out".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: out_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: out_canvas,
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

pub fn run_gate4_taa() -> Gate4TaaMetrics {
    let start = Instant::now();
    let frames: usize = std::env::var("UNBOUND_TAA_FRAMES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(8, 16))
        .unwrap_or(8);

    let (w, h) = (320_u32, 180_u32);
    let mut nan_inf_count = 0_usize;

    // 1. Halton(2,3) N-frame convergence at 320x180.
    let mut inspector =
        IntermediateCaptureInspector::new().expect("create inspector for TAA convergence");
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
    };

    let period = if frames <= 8 {
        TaaJitterPeriod::Period8
    } else {
        TaaJitterPeriod::Period16
    };
    let mut temporal = TaaTemporalState::new(period);
    let mut curr_hdr_frames: Vec<Vec<[f32; 3]>> = Vec::with_capacity(frames);
    let mut taa_hdr_frames: Vec<Vec<[f32; 3]>> = Vec::with_capacity(frames);

    let req = PassCaptureRequestSet::new()
        .with_canvas("scene_hdr_mesh", "curr_hdr")
        .with_canvas("taa_resolve", "curr_taa_hdr");

    for frame in 0..frames {
        let matrices = temporal.begin_frame(unjittered_vp, w, h, true);
        if frame == 0 {
            assert!(!matrices.is_history_valid(), "frame 0 must bypass history");
        } else {
            assert!(
                matrices.is_history_valid(),
                "frame {frame} must use history"
            );
        }
        strategy.matrices = Some(matrices);

        let mut input = StrategyFrameInput::new(w, h);
        input.frame_index = u64::from(matrices.frame_index);
        input.jitter_ndc = matrices.jitter_ndc;
        input.prev_jitter_ndc = matrices.prev_jitter_ndc;

        let exec = inspector
            .capture_strategy(&mut strategy, &input, &req)
            .expect("execute TAA frame");

        let curr_rgb = decode_rgba16f_rgb(&exec.captures[0].raw_bytes);
        let taa_rgb = decode_rgba16f_rgb(&exec.captures[1].raw_bytes);
        nan_inf_count += count_non_finite_rgb(&curr_rgb);
        nan_inf_count += count_non_finite_rgb(&taa_rgb);

        if frame == 0 {
            let f0_diff = rgb_rmse(&curr_rgb, &taa_rgb);
            assert!(
                f0_diff < 1e-3,
                "frame 0 must bypass history cleanly without black flash, diff={f0_diff}"
            );
        }

        curr_hdr_frames.push(curr_rgb);
        taa_hdr_frames.push(taa_rgb);
    }

    let pixel_count = (w * h) as usize;
    let mut gt = vec![[0.0_f32; 3]; pixel_count];
    for f_rgb in &curr_hdr_frames {
        for (dst, src) in gt.iter_mut().zip(f_rgb.iter()) {
            dst[0] += src[0] / frames as f32;
            dst[1] += src[1] / frames as f32;
            dst[2] += src[2] / frames as f32;
        }
    }

    let taa_rmse_frame_1 = rgb_rmse(&taa_hdr_frames[0], &gt);
    let taa_rmse_frame_n = rgb_rmse(&taa_hdr_frames[frames - 1], &gt);
    let taa_rmse_ratio = if taa_rmse_frame_1 > 1e-6 {
        taa_rmse_frame_n / taa_rmse_frame_1
    } else {
        0.0
    };
    let last_two_frame_delta = rgb_rmse(&taa_hdr_frames[frames - 1], &taa_hdr_frames[frames - 2]);

    assert!(
        taa_rmse_frame_1 > 0.01,
        "expected measurable aliasing in frame 1 RMSE, got {taa_rmse_frame_1}"
    );
    assert!(
        taa_rmse_ratio < 0.75,
        "TAA frame {frames} RMSE ({taa_rmse_frame_n}) must be < 0.75x frame 1 ({taa_rmse_frame_1}), ratio={taa_rmse_ratio}"
    );
    drop(inspector);

    // 2. CAMERA_CUT reset prevents ghosting from old view.
    let mut cut_inspector =
        IntermediateCaptureInspector::new().expect("create inspector for CAMERA_CUT");
    let mut cut_taa_cfg = TaaPassConfig::standard();
    cut_taa_cfg.history_mip_levels = 1;
    cut_taa_cfg.side_effect = true;
    let scene_a = [2.4_f32, 0.15, 0.10, 1.0];
    let scene_b = [0.12_f32, 2.2, 0.25, 1.0];
    let mut cut_strat = SyntheticTaaStrategy {
        taa_part: TaaPart::new(cut_taa_cfg).expect("cut taa"),
        hdr_push: PatternPush {
            color_a: scene_a,
            params: [0.0; 4],
        },
        reactive_push: None,
        history_flags: 0,
        reset_reason: HistoryResetReason::FIRST_FRAME,
    };
    let mut cut_temporal = TaaTemporalState::new(TaaJitterPeriod::Period8);
    let cut_input = StrategyFrameInput::new(64, 64);
    let cut_req = PassCaptureRequestSet::new().with_canvas("taa_resolve", "curr_taa_hdr");
    let id_vp = Mat4::IDENTITY.to_cols_array_2d();

    for _ in 0..3 {
        let m = cut_temporal.begin_frame(id_vp, 64, 64, true);
        cut_strat.history_flags = m.history_flags;
        cut_strat.reset_reason = m.reset_reason;
        let _ = cut_inspector
            .capture_strategy(&mut cut_strat, &cut_input, &cut_req)
            .expect("scene A");
    }
    cut_temporal.invalidate_history(HistoryResetReason::CAMERA_CUT);
    let m_cut = cut_temporal.begin_frame(id_vp, 64, 64, true);
    cut_strat.hdr_push.color_a = scene_b;
    cut_strat.history_flags = m_cut.history_flags;
    cut_strat.reset_reason = m_cut.reset_reason;
    let cut_exec = cut_inspector
        .capture_strategy(&mut cut_strat, &cut_input, &cut_req)
        .expect("camera cut frame");
    let cut_px = read_rgba16f_pixel(&cut_exec.captures[0].raw_bytes, 64, 32, 32);
    let camera_cut_ghost_delta = ((cut_px[0] - scene_b[0]).powi(2)
        + (cut_px[1] - scene_b[1]).powi(2)
        + (cut_px[2] - scene_b[2]).powi(2))
    .sqrt();
    assert!(
        camera_cut_ghost_delta < 0.03,
        "CAMERA_CUT frame must show zero scene A ghosting, delta={camera_cut_ghost_delta}"
    );
    drop(cut_inspector);

    // 3. ReactiveMask suppresses ghosting compared to unmasked control on a bright stripe.
    let mut r_insp = IntermediateCaptureInspector::new().expect("reactive inspector");
    let mut r_cfg = TaaPassConfig::standard();
    r_cfg.history_mip_levels = 1;
    r_cfg.history_blend_max = 0.90;
    r_cfg.reactive_strength = 1.0;
    r_cfg.side_effect = true;
    let dark_bg = [0.1_f32, 0.1, 0.1, 1.0];
    let mut r_strat = SyntheticTaaStrategy {
        taa_part: TaaPart::new(r_cfg).expect("r taa"),
        hdr_push: PatternPush {
            color_a: dark_bg,
            params: [0.0; 4],
        },
        reactive_push: Some(PatternPush {
            color_a: [0.0; 4],
            params: [2.0, 0.0, 0.0, 0.0],
        }),
        history_flags: 0,
        reset_reason: HistoryResetReason::FIRST_FRAME,
    };
    let mut r_temp = TaaTemporalState::new(TaaJitterPeriod::Period8);
    for _ in 0..4 {
        let m = r_temp.begin_frame(id_vp, 64, 64, true);
        r_strat.history_flags = m.history_flags;
        r_strat.reset_reason = m.reset_reason;
        let _ = r_insp
            .capture_strategy(&mut r_strat, &cut_input, &cut_req)
            .expect("dark background warmup");
    }
    let m4 = r_temp.begin_frame(id_vp, 64, 64, true);
    r_strat.hdr_push.params[0] = 1.0;
    r_strat.history_flags = m4.history_flags;
    r_strat.reset_reason = m4.reset_reason;
    let r_exec = r_insp
        .capture_strategy(&mut r_strat, &cut_input, &cut_req)
        .expect("reactive stripe frame");
    let reactive_px = read_rgba16f_pixel(&r_exec.captures[0].raw_bytes, 64, 16, 32);
    let unmasked_px = read_rgba16f_pixel(&r_exec.captures[0].raw_bytes, 64, 48, 32);
    let reactive_mask_ghost_reduction = reactive_px[0] - unmasked_px[0];
    assert!(
        reactive_px[0] > 1.0 && unmasked_px[0] < 0.65 && reactive_px[0] > unmasked_px[0] * 2.0,
        "ReactiveMask must suppress ghosting: reactive={reactive_px:?}, unmasked={unmasked_px:?}"
    );
    drop(r_insp);

    // 4. Verify DefaultPbrStrategy under AntiAliasingMode::Taa skips FXAA/SMAA passes.
    let mut default_pbr = DefaultPbrStrategy::new();
    let aa_cfg = AntiAliasingConfig {
        mode: AntiAliasingMode::Taa,
        ..AntiAliasingConfig::default()
    };
    default_pbr
        .set_anti_aliasing_config(aa_cfg)
        .expect("set TAA on DefaultPbrStrategy");
    let plan = default_pbr
        .build_frame_plan(&StrategyFrameInput::new(w, h))
        .expect("build DefaultPbrStrategy plan with TAA");
    let fxaa_smaa_skipped = plan.passes.iter().all(|p| {
        let lower = p.name.to_ascii_lowercase();
        !lower.contains("fxaa") && !lower.contains("smaa")
    });
    assert!(
        fxaa_smaa_skipped,
        "AntiAliasingMode::Taa must not emit FXAA/SMAA passes in StrategyFramePlan"
    );
    assert_eq!(nan_inf_count, 0, "Gate 4 produced NaN/Inf");

    Gate4TaaMetrics {
        frames,
        taa_rmse_frame_1,
        taa_rmse_frame_n,
        taa_rmse_ratio,
        last_two_frame_delta,
        camera_cut_ghost_delta,
        reactive_mask_ghost_reduction,
        fxaa_smaa_skipped,
        nan_inf_count,
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}
