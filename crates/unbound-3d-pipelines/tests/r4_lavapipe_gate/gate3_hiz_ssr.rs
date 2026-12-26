use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, FrontFace, MaterialHandle, RenderLayerMask,
    SurfaceShadingFlags,
};
use unbound_3d_pipelines::passes::{
    DepthNormalPrepassConfig, DepthNormalPrepassPart, HiZPyramidConfig, HiZPyramidPart, SsrConfig,
    SsrFrameParams, SsrInputs, SsrPart, SsrTraceMode, composite_ssr_energy_conserving_cpu,
    standard_pbr_vertex_layout,
};
use unbound_3d_pipelines::{IntermediateCaptureInspector, PassCaptureRequestSet};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, ComputePipelineDesc, DepthState, DepthStencilAttachmentDesc,
    DispatchComputeCommand, DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, MeshId,
    OutputColorContract, PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding,
    PolygonMode, PrimitiveTopology, RenderResult, RenderStrategy, RenderableInstanceEntry,
    ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderReflectionDesc, ShaderStage, StencilState, StoreOp, StrategyFrameInput,
    StrategyFramePlan, camera_view_and_proj, viewport_aspect,
};

use crate::metrics::{Gate3HizSsrMetrics, build_quad_verts, count_non_finite_rgba};
use crate::spv_helpers::{TEST_HIZ_MIP_EXTRACT_SPV, TEST_SOLID_FRAG_SPV, TEST_SOLID_VERT_SPV};

const LAYER_FLOOR: RenderLayerMask = RenderLayerMask(1 << 0);
const LAYER_BLOCK: RenderLayerMask = RenderLayerMask(1 << 1);

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MipExtractPush {
    width: u32,
    height: u32,
    mip_level: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SolidPush {
    mvp: [[f32; 4]; 4],
    color: [f32; 4],
}

fn ssr_test_camera() -> CameraState {
    CameraState {
        position: [0.0, 0.65, 2.6],
        target: [0.0, -0.15, -0.5],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 40.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 50.0_f32.to_radians(),
        },
    }
}

fn append_clear_output_pass(plan: &mut StrategyFramePlan, clear_rgba: [f32; 4]) {
    let output_canvas = plan.output_canvas;
    plan.add_pass(PassDesc {
        name: "clear_output".to_owned(),
        kind: PassKind::Graphics,
        accesses: vec![PassResourceBinding {
            canvas: output_canvas,
            access: PassResourceAccess::ColorAttachmentWrite,
        }],
        buffer_accesses: Vec::new(),
        color_attachments: vec![ColorAttachmentDesc {
            canvas: output_canvas,
            load_op: LoadOp::Clear(clear_rgba),
            store_op: StoreOp::Store,
            resolve_target: None,
        }],
        depth_stencil_attachment: None,
        side_effect: true,
        capture_output: false,
        commands: Vec::new(),
    });
}

struct HiZReadbackStrategy {
    prepass: DepthNormalPrepassPart,
    hiz: HiZPyramidPart,
}

impl RenderStrategy for HiZReadbackStrategy {
    fn name(&self) -> &'static str {
        "r4_gate_hiz_readback"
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

        let aspect = viewport_aspect(input.viewport_width as f32, input.viewport_height as f32);
        let (view, proj) = camera_view_and_proj(&input.camera, aspect);
        let vp =
            (Mat4::from_cols_array_2d(&proj) * Mat4::from_cols_array_2d(&view)).to_cols_array_2d();

        let pre = self
            .prepass
            .attach(&mut plan, vp, Mat4::IDENTITY.to_cols_array_2d())?;
        let hiz_out = self
            .hiz
            .attach(
                &mut plan,
                pre.depth_canvas,
                input.viewport_width,
                input.viewport_height,
            )?
            .expect("hiz enabled");

        let push_size = core::mem::size_of::<MipExtractPush>() as u32;
        let extract_pso = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: TEST_HIZ_MIP_EXTRACT_SPV.to_vec(),
                source_label: "r4_gate_hiz_mip_extract.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [8, 8, 1],
                    bindings: vec![
                        ShaderBindingDesc {
                            set: 0,
                            binding: 0,
                            kind: ShaderBindingKind::SampledImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 1,
                            kind: ShaderBindingKind::StorageImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                    ],
                },
            },
            push_constant_size: push_size,
            workgroup_size: [8, 8, 1],
        }));

        for (mip, &(mw, mh)) in hiz_out.mip_extents.iter().enumerate() {
            let mip_canvas = plan.add_canvas(CanvasDesc {
                name: format!("hiz_mip_{mip}"),
                format: CanvasFormat::R32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: mw,
                    height: mh,
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::STORAGE | CanvasUsage::TRANSFER_SRC,
            });
            let pc = MipExtractPush {
                width: mw,
                height: mh,
                mip_level: mip as u32,
                _pad: 0,
            };
            plan.add_pass(PassDesc {
                name: format!("extract_hiz_mip_{mip}"),
                kind: PassKind::Compute,
                accesses: vec![
                    PassResourceBinding {
                        canvas: hiz_out.hiz_canvas,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: mip_canvas,
                        access: PassResourceAccess::StorageWrite,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: Vec::new(),
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: true,
                commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                    pipeline: extract_pso,
                    push_constants: bytemuck::bytes_of(&pc).to_vec(),
                    group_count: [mw.div_ceil(8), mh.div_ceil(8), 1],
                })],
            });
        }

        append_clear_output_pass(&mut plan, [0.0, 0.0, 0.0, 1.0]);
        Ok(plan)
    }
}

struct SsrMirrorSceneStrategy {
    trace_mode: SsrTraceMode,
    history_valid: bool,
    black_history: bool,
    floor_roughness: f32,
    floor_flags: SurfaceShadingFlags,
}

impl RenderStrategy for SsrMirrorSceneStrategy {
    fn name(&self) -> &'static str {
        "r4_gate_ssr_mirror_scene"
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

        let aspect = viewport_aspect(input.viewport_width as f32, input.viewport_height as f32);
        let (view, proj) = camera_view_and_proj(&input.camera, aspect);
        let vp =
            (Mat4::from_cols_array_2d(&proj) * Mat4::from_cols_array_2d(&view)).to_cols_array_2d();

        let mut pre_cfg = DepthNormalPrepassConfig::octahedral(
            LAYER_FLOOR | LAYER_BLOCK,
            self.floor_roughness,
            self.floor_flags,
        );
        pre_cfg.cull_mode = CullMode::None;
        let pre = DepthNormalPrepassPart::new(pre_cfg)?.attach(
            &mut plan,
            vp,
            Mat4::IDENTITY.to_cols_array_2d(),
        )?;

        let mut hiz_cfg = HiZPyramidConfig::standard();
        hiz_cfg.is_history = false;
        let hiz_out = HiZPyramidPart::new(hiz_cfg)?
            .attach(
                &mut plan,
                pre.depth_canvas,
                input.viewport_width,
                input.viewport_height,
            )?
            .expect("hiz enabled");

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
        let spec_ibl = plan.add_canvas(CanvasDesc {
            name: "spec_ibl_after_probe".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let prev_hdr = plan.add_canvas(CanvasDesc {
            name: "prev_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let motion_vectors = plan.add_canvas(CanvasDesc {
            name: "motion_vectors".to_owned(),
            format: CanvasFormat::Rg16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        let solid_push_size = core::mem::size_of::<SolidPush>() as u32;
        let solid_pso = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: TEST_SOLID_VERT_SPV.to_vec(),
                source_label: "r4_gate_solid.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: solid_push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "main".to_owned(),
                spirv_words: TEST_SOLID_FRAG_SPV.to_vec(),
                source_label: "r4_gate_solid.frag".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: solid_push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            }),
            vertex_layout: standard_pbr_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            depth_state: DepthState::REVERSE_Z_READ_ONLY,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::OPAQUE],
            color_formats: vec![CanvasFormat::Rgba16Float],
            depth_stencil_format: Some(CanvasFormat::D32Float),
            msaa_samples: 1,
            push_constant_size: solid_push_size,
        }));

        let floor_scene_push = SolidPush {
            mvp: vp,
            color: [0.30, 0.40, 0.60, 1.0],
        };
        let block_scene_push = SolidPush {
            mvp: vp,
            color: [8.0, 1.2, 0.4, 1.0],
        };
        plan.add_pass(PassDesc {
            name: "synthetic_scene_hdr".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_hdr,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: pre.depth_canvas,
                    access: PassResourceAccess::DepthStencilRead,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: scene_hdr,
                load_op: LoadOp::Clear([0.05, 0.08, 0.14, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: pre.depth_canvas,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: true,
            }),
            side_effect: false,
            capture_output: true,
            commands: vec![
                PassCommand::Draw(DrawCommand {
                    pipeline: solid_pso,
                    push_constants: bytemuck::bytes_of(&floor_scene_push).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: LAYER_FLOOR,
                        material_override: None,
                    },
                }),
                PassCommand::Draw(DrawCommand {
                    pipeline: solid_pso,
                    push_constants: bytemuck::bytes_of(&block_scene_push).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: LAYER_BLOCK,
                        material_override: None,
                    },
                }),
            ],
        });

        let floor_spec_push = SolidPush {
            mvp: vp,
            color: [0.10, 0.20, 0.40, 1.0],
        };
        let block_spec_push = SolidPush {
            mvp: vp,
            color: [0.0, 0.0, 0.0, 1.0],
        };
        plan.add_pass(PassDesc {
            name: "synthetic_spec_ibl".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: spec_ibl,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: pre.depth_canvas,
                    access: PassResourceAccess::DepthStencilRead,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: spec_ibl,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: pre.depth_canvas,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: true,
            }),
            side_effect: false,
            capture_output: true,
            commands: vec![
                PassCommand::Draw(DrawCommand {
                    pipeline: solid_pso,
                    push_constants: bytemuck::bytes_of(&floor_spec_push).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: LAYER_FLOOR,
                        material_override: None,
                    },
                }),
                PassCommand::Draw(DrawCommand {
                    pipeline: solid_pso,
                    push_constants: bytemuck::bytes_of(&block_spec_push).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: LAYER_BLOCK,
                        material_override: None,
                    },
                }),
            ],
        });

        let prev_commands = if self.black_history {
            Vec::new()
        } else {
            vec![
                PassCommand::Draw(DrawCommand {
                    pipeline: solid_pso,
                    push_constants: bytemuck::bytes_of(&floor_scene_push).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: LAYER_FLOOR,
                        material_override: None,
                    },
                }),
                PassCommand::Draw(DrawCommand {
                    pipeline: solid_pso,
                    push_constants: bytemuck::bytes_of(&block_scene_push).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: LAYER_BLOCK,
                        material_override: None,
                    },
                }),
            ]
        };
        plan.add_pass(PassDesc {
            name: "synthetic_prev_hdr".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: prev_hdr,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: pre.depth_canvas,
                    access: PassResourceAccess::DepthStencilRead,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: prev_hdr,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: pre.depth_canvas,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: true,
            }),
            side_effect: false,
            capture_output: false,
            commands: prev_commands,
        });

        plan.add_pass(PassDesc {
            name: "synthetic_zero_mv".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: motion_vectors,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: motion_vectors,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let mut ssr_cfg = SsrConfig::standard();
        ssr_cfg.trace_mode = self.trace_mode;
        ssr_cfg.resolution_scale = 1.0;
        ssr_cfg.max_steps = 48;
        ssr_cfg.thickness = 0.6;
        ssr_cfg.prev_hdr_max_mip = 0.0;
        ssr_cfg.side_effect = true;
        ssr_cfg.capture_output = true;
        let ssr_frame = SsrFrameParams::from_camera(
            &input.camera,
            input.viewport_width,
            input.viewport_height,
            hiz_out.mip_levels,
            self.history_valid,
        );
        let ssr_inputs = SsrInputs {
            hiz_depth: hiz_out.hiz_canvas,
            prepass_normal: pre.normal_canvas,
            motion_vectors,
            prev_hdr: Some(prev_hdr),
            prev_hdr_is_history: false,
            scene_hdr,
            spec_ibl_after_probe: spec_ibl,
        };
        let ssr_out = SsrPart::new(ssr_cfg)?
            .attach(
                &mut plan,
                ssr_inputs,
                ssr_frame,
                input.viewport_width,
                input.viewport_height,
            )?
            .expect("ssr enabled");

        let output_canvas = plan.output_canvas;
        plan.add_pass(PassDesc {
            name: "clear_output".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: ssr_out.output_hdr_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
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

pub fn run_gate3_hiz_ssr() -> Gate3HizSsrMetrics {
    let start = Instant::now();
    let (width, height) = (320_u32, 180_u32);
    let mut nan_inf_count = 0_usize;

    // 1. Hi-Z 320x180 9-level conservative lower bound verification.
    let mut hiz_inspector = IntermediateCaptureInspector::new().expect("create inspector for Hi-Z");
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut push_quad = |q: (Vec<unbound_3d_core::PbrVertex>, Vec<u32>)| {
        let base = verts.len() as u32;
        verts.extend(q.0);
        indices.extend(q.1.into_iter().map(|i| i + base));
    };
    push_quad(build_quad_verts(
        [-5.0, -3.0, -3.0],
        [5.0, -3.0, -3.0],
        [5.0, 3.0, -3.0],
        [-5.0, 3.0, -3.0],
        [0.0, 0.0, 1.0],
    ));
    push_quad(build_quad_verts(
        [-1.2, -0.8, -0.6],
        [-0.2, -0.8, -0.6],
        [-0.2, 0.8, -0.6],
        [-1.2, 0.8, -0.6],
        [0.0, 0.0, 1.0],
    ));
    push_quad(build_quad_verts(
        [0.4, -0.6, -1.6],
        [1.6, -0.6, -1.6],
        [1.6, 0.6, -1.6],
        [0.4, 0.6, -1.6],
        [0.0, 0.0, 1.0],
    ));
    hiz_inspector
        .upload_mesh(MeshId(1), &verts, &indices)
        .expect("upload Hi-Z test mesh");
    hiz_inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 1,
        mesh_id: MeshId(1),
        material: MaterialHandle::DEFAULT,
        layer_mask: RenderLayerMask::DEFAULT,
        visible: true,
        buffer_slot: 0,
    }]);

    let mut pre_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    pre_cfg.cull_mode = CullMode::None;
    let mut hiz_cfg = HiZPyramidConfig::standard();
    hiz_cfg.is_history = true;
    let mut hiz_strategy = HiZReadbackStrategy {
        prepass: DepthNormalPrepassPart::new(pre_cfg).expect("prepass"),
        hiz: HiZPyramidPart::new(hiz_cfg).expect("hiz"),
    };

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = ssr_test_camera();
    let mut hiz_reqs = PassCaptureRequestSet::new();
    for mip in 0..9 {
        hiz_reqs = hiz_reqs.with_canvas(format!("extract_hiz_mip_{mip}"), format!("hiz_mip_{mip}"));
    }
    let _f0 = hiz_inspector
        .capture_strategy(&mut hiz_strategy, &input, &hiz_reqs)
        .expect("Hi-Z frame 0");
    input.frame_index = 1;
    let hiz_report = hiz_inspector
        .capture_strategy(&mut hiz_strategy, &input, &hiz_reqs)
        .expect("Hi-Z frame 1");

    let mut mip_levels: Vec<(u32, u32, Vec<f32>)> = Vec::with_capacity(9);
    for mip in 0..9 {
        let cap = hiz_report
            .find_capture(
                &format!("extract_hiz_mip_{mip}"),
                Some(&format!("hiz_mip_{mip}")),
            )
            .expect("hiz mip capture");
        let floats: Vec<f32> = cap
            .raw_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            floats.iter().all(|v| v.is_finite()),
            "Hi-Z mip {mip} contains NaN/Inf"
        );
        mip_levels.push((cap.width, cap.height, floats));
    }

    let mut hiz_conservative_violations = 0_usize;
    for m in 0..8 {
        let (pw, ph, ref prev) = mip_levels[m];
        let (cw, ch, ref curr) = mip_levels[m + 1];
        let extra_x = usize::from(pw > 1 && (pw & 1) == 1);
        let extra_y = usize::from(ph > 1 && (ph & 1) == 1);
        for y in 0..ch {
            for x in 0..cw {
                let mut expected_min = f32::INFINITY;
                let max_dx = if (x + 1 == cw) && extra_x == 1 { 2 } else { 1 };
                let max_dy = if (y + 1 == ch) && extra_y == 1 { 2 } else { 1 };
                for dy in 0..=max_dy {
                    for dx in 0..=max_dx {
                        let sx = (x * 2 + dx).min(pw - 1);
                        let sy = (y * 2 + dy).min(ph - 1);
                        let v = prev[(sy * pw + sx) as usize];
                        if v < expected_min {
                            expected_min = v;
                        }
                    }
                }
                let got = curr[(y * cw + x) as usize];
                if got > expected_min + 1e-5 {
                    hiz_conservative_violations += 1;
                }
            }
        }
    }
    assert_eq!(
        hiz_conservative_violations, 0,
        "Hi-Z 9-level pyramid violated conservative Reverse-Z min-depth bound"
    );
    drop(hiz_inspector);

    // 2. SSR mirror floor + bright block at 320x180: HiZ vs LinearBinary, hit rate, energy conservation.
    let mut ssr_inspector = IntermediateCaptureInspector::new().expect("create inspector for SSR");
    let (floor_v, floor_i) = build_quad_verts(
        [-3.0, -0.5, 2.0],
        [3.0, -0.5, 2.0],
        [3.0, -0.5, -3.5],
        [-3.0, -0.5, -3.5],
        [0.0, 1.0, 0.0],
    );
    let (block_v, block_i) = build_quad_verts(
        [-0.9, -0.5, -1.2],
        [0.9, -0.5, -1.2],
        [0.9, 1.2, -1.2],
        [-0.9, 1.2, -1.2],
        [0.0, 0.0, 1.0],
    );
    ssr_inspector
        .upload_mesh(MeshId(10), &floor_v, &floor_i)
        .expect("upload mirror floor");
    ssr_inspector
        .upload_mesh(MeshId(11), &block_v, &block_i)
        .expect("upload bright block");
    ssr_inspector.set_instances(vec![
        RenderableInstanceEntry {
            instance_id: 10,
            mesh_id: MeshId(10),
            material: MaterialHandle::DEFAULT,
            layer_mask: LAYER_FLOOR,
            visible: true,
            buffer_slot: 0,
        },
        RenderableInstanceEntry {
            instance_id: 11,
            mesh_id: MeshId(11),
            material: MaterialHandle::DEFAULT,
            layer_mask: LAYER_BLOCK,
            visible: true,
            buffer_slot: 1,
        },
    ]);

    let ssr_reqs = PassCaptureRequestSet::new()
        .with_canvas("synthetic_scene_hdr", "scene_hdr")
        .with_canvas("synthetic_spec_ibl", "spec_ibl_after_probe")
        .with_canvas("ssr_trace", "ssr_radiance")
        .with_canvas("ssr_composite", "scene_hdr_ssr");

    let mut hiz_out_pixels: Option<Vec<[f32; 4]>> = None;
    let mut lin_out_pixels: Option<Vec<[f32; 4]>> = None;
    let mut ssr_roi_hit_rate = 0.0_f32;
    let mut ssr_roi_color_delta = 0.0_f32;

    for mode in [SsrTraceMode::HiZ, SsrTraceMode::LinearBinary] {
        let mut strat = SsrMirrorSceneStrategy {
            trace_mode: mode,
            history_valid: true,
            black_history: false,
            floor_roughness: 0.05,
            floor_flags: SurfaceShadingFlags::DEFAULT_PBR,
        };
        let rep = ssr_inspector
            .capture_strategy(&mut strat, &input, &ssr_reqs)
            .expect("capture SSR mirror scene");
        let scene = rep
            .find_capture("synthetic_scene_hdr", Some("scene_hdr"))
            .expect("scene_hdr")
            .as_rgba16f_f32()
            .expect("decode scene_hdr");
        let spec = rep
            .find_capture("synthetic_spec_ibl", Some("spec_ibl_after_probe"))
            .expect("spec_ibl")
            .as_rgba16f_f32()
            .expect("decode spec_ibl");
        let ssr = rep
            .find_capture("ssr_trace", Some("ssr_radiance"))
            .expect("ssr_radiance")
            .as_rgba16f_f32()
            .expect("decode ssr_radiance");
        let out = rep
            .find_capture("ssr_composite", Some("scene_hdr_ssr"))
            .expect("scene_hdr_ssr")
            .as_rgba16f_f32()
            .expect("decode scene_hdr_ssr");

        nan_inf_count += count_non_finite_rgba(&ssr);
        nan_inf_count += count_non_finite_rgba(&out);

        let mut floor_roi_total = 0_u32;
        let mut floor_roi_hits = 0_u32;
        let mut color_delta_sum = 0.0_f64;

        for y in (height / 2)..height {
            for x in (width / 4)..(3 * width / 4) {
                let idx = (y * width + x) as usize;
                let s = scene[idx];
                let sp = spec[idx];
                let sr = ssr[idx];
                let o = out[idx];

                let expected = composite_ssr_energy_conserving_cpu(
                    [s[0], s[1], s[2]],
                    [sp[0], sp[1], sp[2]],
                    [sr[0], sr[1], sr[2]],
                    sr[3],
                );
                for c in 0..3 {
                    assert!(
                        (o[c] - expected[c]).abs() < 0.03,
                        "SSR energy conservation mismatch ({mode:?}) at ({x},{y}) ch {c}: got {}, expected {}",
                        o[c],
                        expected[c]
                    );
                }
                if sp[2] > 0.3 {
                    floor_roi_total += 1;
                    let delta =
                        ((o[0] - s[0]).powi(2) + (o[1] - s[1]).powi(2) + (o[2] - s[2]).powi(2))
                            .sqrt();
                    color_delta_sum += f64::from(delta);
                    if sr[3] > 0.35 && sr[0] > 2.5 && o[0] > 2.0 && o[0] > o[2] * 2.0 {
                        floor_roi_hits += 1;
                    }
                }
            }
        }
        assert!(
            floor_roi_hits >= 40,
            "mode {mode:?} expected >= 40 bright reflected floor pixels, got {floor_roi_hits}"
        );

        if mode == SsrTraceMode::HiZ {
            ssr_roi_hit_rate = if floor_roi_total > 0 {
                floor_roi_hits as f32 / floor_roi_total as f32
            } else {
                0.0
            };
            ssr_roi_color_delta = if floor_roi_total > 0 {
                (color_delta_sum / f64::from(floor_roi_total)) as f32
            } else {
                0.0
            };
            hiz_out_pixels = Some(out);
        } else {
            lin_out_pixels = Some(out);
        }
    }

    let hiz_px = hiz_out_pixels.expect("HiZ output");
    let lin_px = lin_out_pixels.expect("LinearBinary output");
    let mut mae_sum = 0.0_f64;
    let mut mae_cnt = 0_usize;
    for y in (height / 2)..height {
        for x in (width / 4)..(3 * width / 4) {
            let idx = (y * width + x) as usize;
            for c in 0..3 {
                mae_sum += f64::from((hiz_px[idx][c] - lin_px[idx][c]).abs());
                mae_cnt += 1;
            }
        }
    }
    let hiz_vs_linear_binary_mae = (mae_sum / mae_cnt.max(1) as f64) as f32;
    assert!(
        hiz_vs_linear_binary_mae < 0.75,
        "HiZ vs LinearBinary ROI MAE unexpectedly high: {hiz_vs_linear_binary_mae}"
    );
    assert!(
        ssr_roi_color_delta > 0.05,
        "SSR reflection should produce measurable floor color delta, got {ssr_roi_color_delta}"
    );

    // 3. HISTORY_VALID == 0 first-frame guard (must not sample black history).
    let mut guard_strat = SsrMirrorSceneStrategy {
        trace_mode: SsrTraceMode::HiZ,
        history_valid: false,
        black_history: true,
        floor_roughness: 0.05,
        floor_flags: SurfaceShadingFlags::DEFAULT_PBR,
    };
    let guard_rep = ssr_inspector
        .capture_strategy(&mut guard_strat, &input, &ssr_reqs)
        .expect("capture SSR history-invalid guard");
    let guard_scene = guard_rep
        .find_capture("synthetic_scene_hdr", Some("scene_hdr"))
        .expect("scene_hdr")
        .as_rgba16f_f32()
        .expect("decode");
    let guard_out = guard_rep
        .find_capture("ssr_composite", Some("scene_hdr_ssr"))
        .expect("scene_hdr_ssr")
        .as_rgba16f_f32()
        .expect("decode");
    nan_inf_count += count_non_finite_rgba(&guard_out);

    let mut max_guard_diff = 0.0_f32;
    for (s, o) in guard_scene.iter().zip(guard_out.iter()) {
        for c in 0..3 {
            max_guard_diff = max_guard_diff.max((s[c] - o[c]).abs());
        }
    }
    let first_frame_history_invalid_ok = max_guard_diff < 0.02;
    assert!(
        first_frame_history_invalid_ok,
        "HISTORY_VALID=0 must fall back to IBL without black flash, max_diff={max_guard_diff}"
    );

    // 4. High roughness (r = 0.85) smooth fadeout to IBL.
    let mut rough_strat = SsrMirrorSceneStrategy {
        trace_mode: SsrTraceMode::HiZ,
        history_valid: true,
        black_history: false,
        floor_roughness: 0.85,
        floor_flags: SurfaceShadingFlags::DEFAULT_PBR,
    };
    let rough_rep = ssr_inspector
        .capture_strategy(&mut rough_strat, &input, &ssr_reqs)
        .expect("capture SSR high-roughness fallback");
    let rough_ssr = rough_rep
        .find_capture("ssr_trace", Some("ssr_radiance"))
        .expect("ssr_radiance")
        .as_rgba16f_f32()
        .expect("decode");
    nan_inf_count += count_non_finite_rgba(&rough_ssr);
    let max_rough_conf = rough_ssr.iter().map(|p| p[3]).fold(0.0_f32, f32::max);
    assert!(
        max_rough_conf < 0.05,
        "high roughness r=0.85 must fade out SSR confidence to ~0, got {max_rough_conf}"
    );
    assert_eq!(nan_inf_count, 0, "Gate 3 produced NaN/Inf");

    Gate3HizSsrMetrics {
        hiz_conservative_violations,
        ssr_roi_hit_rate,
        ssr_roi_color_delta,
        first_frame_history_invalid_ok,
        hiz_vs_linear_binary_mae,
        nan_inf_count,
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}
