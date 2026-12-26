//! Headless Mesa Lavapipe + Vulkan Validation Layers (VVL) acceptance tests for
//! `#221` Hi-Z conservative min-depth pyramid & Screen-Space Reflections (SSR).
//!
//! Covers:
//! 1. 320x180 full 9-level Hi-Z pyramid CPU readback verification (exact conservative min-depth
//!    lower bound across all even and odd-dimension 3-tap mip levels, plus `is_history = true`);
//! 2. Mirror-floor SSR reflection in both `SsrTraceMode::HiZ` and `SsrTraceMode::LinearBinary`,
//!    verifying bright target reflection in floor ROI, zero NaN/Inf, and Split-Specular-IBL
//!    energy conservation (no additive double-counting);
//! 3. `HISTORY_VALID == 0` guard preventing black flash on first frame / camera cut;
//! 4. Toon `SurfaceShadingFlags::DEFAULT_TOON` (`RECEIVE_IBL == 0`) exemption and high-roughness
//!    (`roughness > 0.60`) smooth fallback to IBL.

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, FrontFace, MaterialHandle, PbrVertex, RenderLayerMask,
    SurfaceShadingFlags,
};
use unbound_3d_pipelines::passes::{
    DepthNormalPrepassConfig, DepthNormalPrepassPart, HiZPyramidConfig, HiZPyramidPart, SsrConfig,
    SsrFrameParams, SsrInputs, SsrPart, SsrTraceMode, composite_ssr_energy_conserving_cpu,
    downsample_hiz_min_cpu, standard_pbr_vertex_layout,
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
    StrategyFramePlan,
    math::{camera_view_and_proj, viewport_aspect},
};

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

fn build_quad(
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
) -> (Vec<PbrVertex>, Vec<u32>) {
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let make_v = |position: [f32; 3], uv0: [f32; 2]| PbrVertex {
        position,
        normal,
        uv0,
        tangent,
        color: [1.0, 1.0, 1.0],
        pad: 0.0,
    };
    (
        vec![
            make_v(p0, [0.0, 0.0]),
            make_v(p1, [1.0, 0.0]),
            make_v(p2, [1.0, 1.0]),
            make_v(p3, [0.0, 1.0]),
        ],
        vec![0, 1, 2, 0, 2, 3],
    )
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

struct HiZReadbackStrategy {
    prepass: DepthNormalPrepassPart,
    hiz: HiZPyramidPart,
}

impl RenderStrategy for HiZReadbackStrategy {
    fn name(&self) -> &'static str {
        "hiz_readback_test_strategy"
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
                source_label: "test_hiz_mip_extract.comp".to_owned(),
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

#[test]
fn hiz_pyramid_320x180_nine_levels_satisfy_conservative_lower_bound() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Mesa Lavapipe headless inspector");

    // Multi-depth scene spanning odd and even edges so all 9 levels including 80x45, 20x11, 10x5, 5x2 are tested.
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let mut push = |quad: (Vec<PbrVertex>, Vec<u32>)| {
        let base = verts.len() as u32;
        verts.extend(quad.0);
        indices.extend(quad.1.into_iter().map(|i| i + base));
    };
    // Back wall covering entire viewport at z = -3.0.
    push(build_quad(
        [-5.0, -3.0, -3.0],
        [5.0, -3.0, -3.0],
        [5.0, 3.0, -3.0],
        [-5.0, 3.0, -3.0],
        [0.0, 0.0, 1.0],
    ));
    // Closer pillar on the left at z = -0.6.
    push(build_quad(
        [-1.2, -0.8, -0.6],
        [-0.2, -0.8, -0.6],
        [-0.2, 0.8, -0.6],
        [-1.2, 0.8, -0.6],
        [0.0, 0.0, 1.0],
    ));
    // Mid-depth right block at z = -1.6.
    push(build_quad(
        [0.4, -0.6, -1.6],
        [1.6, -0.6, -1.6],
        [1.6, 0.6, -1.6],
        [0.4, 0.6, -1.6],
        [0.0, 0.0, 1.0],
    ));

    inspector
        .upload_mesh(MeshId(1), &verts, &indices)
        .expect("upload hiz test mesh");
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 1,
        mesh_id: MeshId(1),
        material: MaterialHandle::DEFAULT,
        layer_mask: RenderLayerMask::DEFAULT,
        visible: true,
        buffer_slot: 0,
    }]);

    let (width, height) = (320_u32, 180_u32);
    let mut pre_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    pre_cfg.cull_mode = CullMode::None;
    let mut hiz_cfg = HiZPyramidConfig::standard();
    hiz_cfg.is_history = true; // Also validates History lifetime (R5 #248 reuse) across 2 frames.

    let mut strategy = HiZReadbackStrategy {
        prepass: DepthNormalPrepassPart::new(pre_cfg).expect("prepass"),
        hiz: HiZPyramidPart::new(hiz_cfg).expect("hiz"),
    };

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = ssr_test_camera();

    let mut requests = PassCaptureRequestSet::new();
    for mip in 0..9 {
        requests = requests.with_canvas(format!("extract_hiz_mip_{mip}"), format!("hiz_mip_{mip}"));
    }

    // Run two frames so History ping-pong transitions are also exercised under VVL.
    let _frame0 = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute frame 0");
    input.frame_index = 1;
    let report = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute frame 1");

    let expected_extents = [
        (320_u32, 180_u32),
        (160, 90),
        (80, 45),
        (40, 22),
        (20, 11),
        (10, 5),
        (5, 2),
        (2, 1),
        (1, 1),
    ];

    let mip0_cap = report
        .find_capture("extract_hiz_mip_0", Some("hiz_mip_0"))
        .expect("mip 0 capture");
    let mut cpu_prev = mip0_cap
        .as_f32_samples()
        .expect("mip 0 f32 samples")
        .to_vec();
    let (mut prev_w, mut prev_h) = (width, height);

    assert_eq!(cpu_prev.len(), (width * height) as usize);
    assert!(
        cpu_prev.iter().all(|v| v.is_finite()),
        "mip 0 must contain no NaN/Inf"
    );
    let global_min = cpu_prev.iter().copied().fold(f32::INFINITY, f32::min);
    let global_max = cpu_prev.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        global_max > global_min + 0.01,
        "test scene must have non-trivial depth variation (min={global_min}, max={global_max})"
    );

    for (mip, &(ew, eh)) in expected_extents.iter().enumerate().skip(1) {
        let cap = report
            .find_capture(
                &format!("extract_hiz_mip_{mip}"),
                Some(&format!("hiz_mip_{mip}")),
            )
            .expect("mip capture present");
        assert_eq!((cap.width, cap.height), (ew, eh));
        let gpu_samples = cap.as_f32_samples().expect("r32f samples");
        let (cw, ch, cpu_cur) = downsample_hiz_min_cpu(&cpu_prev, prev_w, prev_h);
        assert_eq!((cw, ch), (ew, eh));

        for (idx, (&g, &c)) in gpu_samples.iter().zip(cpu_cur.iter()).enumerate() {
            assert!(g.is_finite(), "mip {mip} texel {idx} is non-finite: {g}");
            assert!(
                (g - c).abs() < 1e-6,
                "mip {mip} texel {idx} mismatch: gpu={g} vs cpu={c}"
            );
        }
        cpu_prev = cpu_cur;
        prev_w = cw;
        prev_h = ch;
    }

    // Top 1x1 mip must equal the exact global minimum Reverse-Z depth of mip 0.
    assert!(
        (cpu_prev[0] - global_min).abs() < 1e-6,
        "1x1 top mip ({}) must equal global min ({global_min})",
        cpu_prev[0]
    );
}

struct SsrMirrorSceneStrategy {
    trace_mode: SsrTraceMode,
    history_valid: bool,
    black_history: bool,
    floor_roughness: f32,
    floor_flags: SurfaceShadingFlags,
}

const LAYER_FLOOR: RenderLayerMask = RenderLayerMask::from_raw(1 << 0);
const LAYER_BLOCK: RenderLayerMask = RenderLayerMask::from_raw(1 << 1);

impl RenderStrategy for SsrMirrorSceneStrategy {
    fn name(&self) -> &'static str {
        "ssr_mirror_scene_test_strategy"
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

        // 1. Octahedral Depth/Normal Prepass (floor + bright block).
        let mut pre_cfg = DepthNormalPrepassConfig::octahedral(
            LAYER_FLOOR | LAYER_BLOCK,
            self.floor_roughness,
            self.floor_flags,
        );
        pre_cfg.cull_mode = CullMode::None;
        let prepass = DepthNormalPrepassPart::new(pre_cfg)?;
        let pre = prepass.attach(&mut plan, vp, Mat4::IDENTITY.to_cols_array_2d())?;

        // 2. Hi-Z Min-Depth Pyramid.
        let hiz_part = HiZPyramidPart::new(HiZPyramidConfig::standard())?;
        let hiz = hiz_part
            .attach(
                &mut plan,
                pre.depth_canvas,
                input.viewport_width,
                input.viewport_height,
            )?
            .expect("hiz enabled");

        // 3. Synthetic HDR scene_hdr, spec_ibl_after_probe, prev_taa_hdr, and zero motion_vectors.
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
            name: "prev_taa_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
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
                source_label: "test_solid.vert".to_owned(),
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
                source_label: "test_solid.frag".to_owned(),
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

        // Floor scene_hdr = base(0.20, 0.20, 0.20) + spec_ibl(0.10, 0.20, 0.40) = (0.30, 0.40, 0.60).
        // Bright block = (8.0, 1.2, 0.4).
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

        // 4. SSR Trace + Energy-Conserving Composite.
        let mut ssr_cfg = SsrConfig::standard();
        ssr_cfg.trace_mode = self.trace_mode;
        ssr_cfg.resolution_scale = 1.0;
        ssr_cfg.max_steps = 48;
        ssr_cfg.thickness = 0.6;
        ssr_cfg.prev_hdr_canvas = Some("prev_taa_hdr".to_owned());
        ssr_cfg.prev_hdr_max_mip = 0.0;
        ssr_cfg.side_effect = true;
        ssr_cfg.capture_output = true;

        let ssr_part = SsrPart::new(ssr_cfg)?;
        let frame_params = SsrFrameParams::from_camera(
            &input.camera,
            input.viewport_width,
            input.viewport_height,
            hiz.mip_levels,
            self.history_valid,
        );
        ssr_part.attach(
            &mut plan,
            SsrInputs {
                hiz_depth: hiz.hiz_canvas,
                prepass_normal: pre.normal_canvas,
                motion_vectors,
                prev_hdr: Some(prev_hdr),
                prev_hdr_is_history: false,
                scene_hdr,
                spec_ibl_after_probe: spec_ibl,
            },
            frame_params,
            input.viewport_width,
            input.viewport_height,
        )?;

        append_clear_output_pass(&mut plan, [0.0, 0.0, 0.0, 1.0]);
        Ok(plan)
    }
}

fn setup_mirror_floor_inspector() -> IntermediateCaptureInspector {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("Mesa Lavapipe headless inspector");

    // Horizontal mirror floor at y = -0.5, spanning x in [-3, 3], z in [-3.5, 2.0].
    let (floor_v, floor_i) = build_quad(
        [-3.0, -0.5, 2.0],
        [3.0, -0.5, 2.0],
        [3.0, -0.5, -3.5],
        [-3.0, -0.5, -3.5],
        [0.0, 1.0, 0.0],
    );
    // Tall bright red-orange wall standing on the floor at z = -1.2.
    let (block_v, block_i) = build_quad(
        [-0.9, -0.5, -1.2],
        [0.9, -0.5, -1.2],
        [0.9, 1.2, -1.2],
        [-0.9, 1.2, -1.2],
        [0.0, 0.0, 1.0],
    );

    inspector
        .upload_mesh(MeshId(10), &floor_v, &floor_i)
        .expect("upload floor");
    inspector
        .upload_mesh(MeshId(11), &block_v, &block_i)
        .expect("upload bright block");
    inspector.set_instances(vec![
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
    inspector
}

#[test]
fn ssr_mirror_floor_hiz_and_linear_binary_reflect_bright_block_with_energy_conservation() {
    let mut inspector = setup_mirror_floor_inspector();
    let (width, height) = (240_u32, 180_u32);
    let mut input = StrategyFrameInput::new(width, height);
    input.camera = ssr_test_camera();

    let requests = PassCaptureRequestSet::new()
        .with_canvas("synthetic_scene_hdr", "scene_hdr")
        .with_canvas("synthetic_spec_ibl", "spec_ibl_after_probe")
        .with_canvas("ssr_trace", "ssr_radiance")
        .with_canvas("ssr_composite", "scene_hdr_ssr");

    for mode in [SsrTraceMode::HiZ, SsrTraceMode::LinearBinary] {
        let mut strategy = SsrMirrorSceneStrategy {
            trace_mode: mode,
            history_valid: true,
            black_history: false,
            floor_roughness: 0.05,
            floor_flags: SurfaceShadingFlags::DEFAULT_PBR,
        };
        let report = inspector
            .capture_strategy(&mut strategy, &input, &requests)
            .expect("capture ssr mirror scene");

        let scene = report
            .find_capture("synthetic_scene_hdr", Some("scene_hdr"))
            .expect("scene_hdr")
            .as_rgba16f_f32()
            .expect("decode scene_hdr");
        let spec = report
            .find_capture("synthetic_spec_ibl", Some("spec_ibl_after_probe"))
            .expect("spec_ibl")
            .as_rgba16f_f32()
            .expect("decode spec_ibl");
        let ssr = report
            .find_capture("ssr_trace", Some("ssr_radiance"))
            .expect("ssr_radiance")
            .as_rgba16f_f32()
            .expect("decode ssr_radiance");
        let out = report
            .find_capture("ssr_composite", Some("scene_hdr_ssr"))
            .expect("scene_hdr_ssr")
            .as_rgba16f_f32()
            .expect("decode scene_hdr_ssr");

        assert!(
            ssr.iter().all(|p| p.iter().all(|v| v.is_finite()))
                && out.iter().all(|p| p.iter().all(|v| v.is_finite())),
            "mode {mode:?} produced NaN or Inf"
        );

        let mut reflected_floor_pixels = 0_u32;
        for y in (height / 2)..height {
            for x in (width / 4)..(3 * width / 4) {
                let idx = (y * width + x) as usize;
                let s = scene[idx];
                let sp = spec[idx];
                let sr = ssr[idx];
                let o = out[idx];

                // Verify strict Split-Specular-IBL energy conservation on every floor pixel.
                let expected = composite_ssr_energy_conserving_cpu(
                    [s[0], s[1], s[2]],
                    [sp[0], sp[1], sp[2]],
                    [sr[0], sr[1], sr[2]],
                    sr[3],
                );
                for c in 0..3 {
                    assert!(
                        (o[c] - expected[c]).abs() < 0.03,
                        "mode {mode:?} energy conservation mismatch at ({x},{y}) ch {c}: got {}, expected {}",
                        o[c],
                        expected[c]
                    );
                }

                // Bright red-orange block reflection in mirror floor ROI.
                if sp[2] > 0.3 && sr[3] > 0.35 && sr[0] > 2.5 && o[0] > 2.0 && o[0] > o[2] * 2.0 {
                    reflected_floor_pixels += 1;
                }
            }
        }

        assert!(
            reflected_floor_pixels >= 40,
            "mode {mode:?} expected >= 40 bright reflected floor pixels, got {reflected_floor_pixels}"
        );
    }
}

#[test]
fn ssr_history_invalid_guard_prevents_black_flash_and_falls_back_to_ibl() {
    let mut inspector = setup_mirror_floor_inspector();
    let (width, height) = (160_u32, 120_u32);
    let mut input = StrategyFrameInput::new(width, height);
    input.camera = ssr_test_camera();

    let mut strategy = SsrMirrorSceneStrategy {
        trace_mode: SsrTraceMode::HiZ,
        history_valid: false,
        black_history: true,
        floor_roughness: 0.05,
        floor_flags: SurfaceShadingFlags::DEFAULT_PBR,
    };

    let requests = PassCaptureRequestSet::new()
        .with_canvas("synthetic_scene_hdr", "scene_hdr")
        .with_canvas("ssr_trace", "ssr_radiance")
        .with_canvas("ssr_composite", "scene_hdr_ssr");

    let report = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("capture history-invalid frame");

    let scene = report
        .find_capture("synthetic_scene_hdr", Some("scene_hdr"))
        .expect("scene_hdr")
        .as_rgba16f_f32()
        .expect("decode scene_hdr");
    let ssr = report
        .find_capture("ssr_trace", Some("ssr_radiance"))
        .expect("ssr_radiance")
        .as_rgba16f_f32()
        .expect("decode ssr_radiance");
    let out = report
        .find_capture("ssr_composite", Some("scene_hdr_ssr"))
        .expect("scene_hdr_ssr")
        .as_rgba16f_f32()
        .expect("decode scene_hdr_ssr");

    for (idx, ((s, sr), o)) in scene.iter().zip(ssr.iter()).zip(out.iter()).enumerate() {
        assert!(
            sr[3].abs() < 1e-5,
            "HISTORY_VALID == 0 must force w_ssr = 0 at pixel {idx}, got {}",
            sr[3]
        );
        for c in 0..3 {
            assert!(
                (o[c] - s[c]).abs() < 0.01,
                "HISTORY_VALID == 0 must preserve IBL scene_hdr at pixel {idx} ch {c}: got {}, expected {}",
                o[c],
                s[c]
            );
        }
    }
}

#[test]
fn ssr_toon_receive_ibl_exemption_and_high_roughness_fadeout() {
    let mut inspector = setup_mirror_floor_inspector();
    let (width, height) = (160_u32, 120_u32);
    let mut input = StrategyFrameInput::new(width, height);
    input.camera = ssr_test_camera();

    let requests = PassCaptureRequestSet::new()
        .with_canvas("synthetic_scene_hdr", "scene_hdr")
        .with_canvas("ssr_trace", "ssr_radiance")
        .with_canvas("ssr_composite", "scene_hdr_ssr");

    let cases = [
        (
            "toon_exemption",
            0.05_f32,
            SurfaceShadingFlags::DEFAULT_TOON,
        ),
        ("high_roughness", 0.75_f32, SurfaceShadingFlags::DEFAULT_PBR),
    ];

    for (label, roughness, flags) in cases {
        let mut strategy = SsrMirrorSceneStrategy {
            trace_mode: SsrTraceMode::HiZ,
            history_valid: true,
            black_history: false,
            floor_roughness: roughness,
            floor_flags: flags,
        };
        let report = inspector
            .capture_strategy(&mut strategy, &input, &requests)
            .expect("capture exemption case");

        let scene = report
            .find_capture("synthetic_scene_hdr", Some("scene_hdr"))
            .expect("scene_hdr")
            .as_rgba16f_f32()
            .expect("decode scene_hdr");
        let ssr = report
            .find_capture("ssr_trace", Some("ssr_radiance"))
            .expect("ssr_radiance")
            .as_rgba16f_f32()
            .expect("decode ssr_radiance");
        let out = report
            .find_capture("ssr_composite", Some("scene_hdr_ssr"))
            .expect("scene_hdr_ssr")
            .as_rgba16f_f32()
            .expect("decode scene_hdr_ssr");

        for (idx, ((s, sr), o)) in scene.iter().zip(ssr.iter()).zip(out.iter()).enumerate() {
            assert!(
                sr[3].abs() < 1e-5,
                "case {label} must suppress SSR (w_ssr == 0) at pixel {idx}, got {}",
                sr[3]
            );
            for c in 0..3 {
                assert!(
                    (o[c] - s[c]).abs() < 0.01,
                    "case {label} must fall back to scene_hdr at pixel {idx} ch {c}: got {}, expected {}",
                    o[c],
                    s[c]
                );
            }
        }
    }
}

#[rustfmt::skip]
const TEST_HIZ_MIP_EXTRACT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000047, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x00000016, 0x00000030,
    0x0000003e, 0x00060010, 0x00000004, 0x00000011, 0x00000008, 0x00000008, 0x00000001, 0x00030003,
    0x00000002, 0x000001cc, 0x000b0004, 0x455f4c47, 0x735f5458, 0x6c706d61, 0x656c7265, 0x745f7373,
    0x75747865, 0x665f6572, 0x74636e75, 0x736e6f69, 0x00000000, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00030005, 0x00000009, 0x00646967, 0x00080005, 0x0000000c, 0x475f6c67, 0x61626f6c,
    0x766e496c, 0x7461636f, 0x496e6f69, 0x00000044, 0x00060005, 0x00000014, 0x4570694d, 0x61727478,
    0x75507463, 0x00006873, 0x00050006, 0x00000014, 0x00000000, 0x74646977, 0x00000068, 0x00050006,
    0x00000014, 0x00000001, 0x67696568, 0x00007468, 0x00060006, 0x00000014, 0x00000002, 0x5f70696d,
    0x6576656c, 0x0000006c, 0x00050006, 0x00000014, 0x00000003, 0x6461705f, 0x00000000, 0x00030005,
    0x00000016, 0x00006370, 0x00030005, 0x0000002d, 0x00000064, 0x00050005, 0x00000030, 0x69685f75,
    0x65645f7a, 0x00687470, 0x00050005, 0x0000003e, 0x756f5f75, 0x696d5f74, 0x00000070, 0x00040047,
    0x0000000c, 0x0000000b, 0x0000001c, 0x00030047, 0x00000014, 0x00000002, 0x00050048, 0x00000014,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000014, 0x00000001, 0x00000023, 0x00000004,
    0x00050048, 0x00000014, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x00000014, 0x00000003,
    0x00000023, 0x0000000c, 0x00040047, 0x00000030, 0x00000021, 0x00000000, 0x00040047, 0x00000030,
    0x00000022, 0x00000000, 0x00030047, 0x0000003e, 0x00000019, 0x00040047, 0x0000003e, 0x00000021,
    0x00000001, 0x00040047, 0x0000003e, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000007,
    0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040017, 0x0000000a,
    0x00000006, 0x00000003, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b,
    0x0000000c, 0x00000001, 0x00020014, 0x0000000f, 0x0004002b, 0x00000006, 0x00000010, 0x00000000,
    0x00040020, 0x00000011, 0x00000007, 0x00000006, 0x0006001e, 0x00000014, 0x00000006, 0x00000006,
    0x00000006, 0x00000006, 0x00040020, 0x00000015, 0x00000009, 0x00000014, 0x0004003b, 0x00000015,
    0x00000016, 0x00000009, 0x00040015, 0x00000017, 0x00000020, 0x00000001, 0x0004002b, 0x00000017,
    0x00000018, 0x00000000, 0x00040020, 0x00000019, 0x00000009, 0x00000006, 0x0004002b, 0x00000006,
    0x00000020, 0x00000001, 0x0004002b, 0x00000017, 0x00000023, 0x00000001, 0x00030016, 0x0000002b,
    0x00000020, 0x00040020, 0x0000002c, 0x00000007, 0x0000002b, 0x00090019, 0x0000002e, 0x0000002b,
    0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00040020, 0x0000002f,
    0x00000000, 0x0000002e, 0x0004003b, 0x0000002f, 0x00000030, 0x00000000, 0x00040017, 0x00000033,
    0x00000017, 0x00000002, 0x0004002b, 0x00000017, 0x00000035, 0x00000002, 0x00040017, 0x00000039,
    0x0000002b, 0x00000004, 0x00090019, 0x0000003c, 0x0000002b, 0x00000001, 0x00000000, 0x00000000,
    0x00000000, 0x00000002, 0x00000003, 0x00040020, 0x0000003d, 0x00000000, 0x0000003c, 0x0004003b,
    0x0000003d, 0x0000003e, 0x00000000, 0x0004002b, 0x0000002b, 0x00000043, 0x00000000, 0x0004002b,
    0x00000006, 0x00000045, 0x00000008, 0x0006002c, 0x0000000a, 0x00000046, 0x00000045, 0x00000045,
    0x00000020, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003b, 0x0000002c, 0x0000002d, 0x00000007,
    0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c, 0x0007004f, 0x00000007, 0x0000000e, 0x0000000d,
    0x0000000d, 0x00000000, 0x00000001, 0x0003003e, 0x00000009, 0x0000000e, 0x00050041, 0x00000011,
    0x00000012, 0x00000009, 0x00000010, 0x0004003d, 0x00000006, 0x00000013, 0x00000012, 0x00050041,
    0x00000019, 0x0000001a, 0x00000016, 0x00000018, 0x0004003d, 0x00000006, 0x0000001b, 0x0000001a,
    0x000500ae, 0x0000000f, 0x0000001c, 0x00000013, 0x0000001b, 0x000400a8, 0x0000000f, 0x0000001d,
    0x0000001c, 0x000300f7, 0x0000001f, 0x00000000, 0x000400fa, 0x0000001d, 0x0000001e, 0x0000001f,
    0x000200f8, 0x0000001e, 0x00050041, 0x00000011, 0x00000021, 0x00000009, 0x00000020, 0x0004003d,
    0x00000006, 0x00000022, 0x00000021, 0x00050041, 0x00000019, 0x00000024, 0x00000016, 0x00000023,
    0x0004003d, 0x00000006, 0x00000025, 0x00000024, 0x000500ae, 0x0000000f, 0x00000026, 0x00000022,
    0x00000025, 0x000200f9, 0x0000001f, 0x000200f8, 0x0000001f, 0x000700f5, 0x0000000f, 0x00000027,
    0x0000001c, 0x00000005, 0x00000026, 0x0000001e, 0x000300f7, 0x00000029, 0x00000000, 0x000400fa,
    0x00000027, 0x00000028, 0x00000029, 0x000200f8, 0x00000028, 0x000100fd, 0x000200f8, 0x00000029,
    0x0004003d, 0x0000002e, 0x00000031, 0x00000030, 0x0004003d, 0x00000007, 0x00000032, 0x00000009,
    0x0004007c, 0x00000033, 0x00000034, 0x00000032, 0x00050041, 0x00000019, 0x00000036, 0x00000016,
    0x00000035, 0x0004003d, 0x00000006, 0x00000037, 0x00000036, 0x0004007c, 0x00000017, 0x00000038,
    0x00000037, 0x0007005f, 0x00000039, 0x0000003a, 0x00000031, 0x00000034, 0x00000002, 0x00000038,
    0x00050051, 0x0000002b, 0x0000003b, 0x0000003a, 0x00000000, 0x0003003e, 0x0000002d, 0x0000003b,
    0x0004003d, 0x0000003c, 0x0000003f, 0x0000003e, 0x0004003d, 0x00000007, 0x00000040, 0x00000009,
    0x0004007c, 0x00000033, 0x00000041, 0x00000040, 0x0004003d, 0x0000002b, 0x00000042, 0x0000002d,
    0x00070050, 0x00000039, 0x00000044, 0x00000042, 0x00000043, 0x00000043, 0x00000043, 0x00040063,
    0x0000003f, 0x00000041, 0x00000044, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const TEST_SOLID_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000024, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000013, 0x00000019,
    0x00000023, 0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
    0x00060005, 0x0000000b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000000b,
    0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000000b, 0x00000001, 0x505f6c67,
    0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000000b, 0x00000002, 0x435f6c67, 0x4470696c,
    0x61747369, 0x0065636e, 0x00070006, 0x0000000b, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369,
    0x0065636e, 0x00030005, 0x0000000d, 0x00000000, 0x00050005, 0x00000011, 0x696c6f53, 0x73755064,
    0x00000068, 0x00040006, 0x00000011, 0x00000000, 0x0070766d, 0x00050006, 0x00000011, 0x00000001,
    0x6f6c6f63, 0x00000072, 0x00030005, 0x00000013, 0x00006370, 0x00050005, 0x00000019, 0x705f6e69,
    0x7469736f, 0x006e6f69, 0x00050005, 0x00000023, 0x6e5f6e69, 0x616d726f, 0x0000006c, 0x00030047,
    0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00030047, 0x00000011,
    0x00000002, 0x00040048, 0x00000011, 0x00000000, 0x00000005, 0x00050048, 0x00000011, 0x00000000,
    0x00000007, 0x00000010, 0x00050048, 0x00000011, 0x00000000, 0x00000023, 0x00000000, 0x00050048,
    0x00000011, 0x00000001, 0x00000023, 0x00000040, 0x00040047, 0x00000019, 0x0000001e, 0x00000000,
    0x00040047, 0x00000023, 0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001,
    0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006,
    0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c,
    0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e,
    0x0000000f, 0x00000000, 0x00040018, 0x00000010, 0x00000007, 0x00000004, 0x0004001e, 0x00000011,
    0x00000010, 0x00000007, 0x00040020, 0x00000012, 0x00000009, 0x00000011, 0x0004003b, 0x00000012,
    0x00000013, 0x00000009, 0x00040020, 0x00000014, 0x00000009, 0x00000010, 0x00040017, 0x00000017,
    0x00000006, 0x00000003, 0x00040020, 0x00000018, 0x00000001, 0x00000017, 0x0004003b, 0x00000018,
    0x00000019, 0x00000001, 0x0004002b, 0x00000006, 0x0000001b, 0x3f800000, 0x00040020, 0x00000021,
    0x00000003, 0x00000007, 0x0004003b, 0x00000018, 0x00000023, 0x00000001, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x00000014, 0x00000015,
    0x00000013, 0x0000000f, 0x0004003d, 0x00000010, 0x00000016, 0x00000015, 0x0004003d, 0x00000017,
    0x0000001a, 0x00000019, 0x00050051, 0x00000006, 0x0000001c, 0x0000001a, 0x00000000, 0x00050051,
    0x00000006, 0x0000001d, 0x0000001a, 0x00000001, 0x00050051, 0x00000006, 0x0000001e, 0x0000001a,
    0x00000002, 0x00070050, 0x00000007, 0x0000001f, 0x0000001c, 0x0000001d, 0x0000001e, 0x0000001b,
    0x00050091, 0x00000007, 0x00000020, 0x00000016, 0x0000001f, 0x00050041, 0x00000021, 0x00000022,
    0x0000000d, 0x0000000f, 0x0003003e, 0x00000022, 0x00000020, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const TEST_SOLID_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000013, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000d, 0x00030010,
    0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00050005, 0x00000009, 0x5f74756f, 0x6f6c6f63, 0x00000072, 0x00050005, 0x0000000b,
    0x696c6f53, 0x73755064, 0x00000068, 0x00040006, 0x0000000b, 0x00000000, 0x0070766d, 0x00050006,
    0x0000000b, 0x00000001, 0x6f6c6f63, 0x00000072, 0x00030005, 0x0000000d, 0x00006370, 0x00040047,
    0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000b, 0x00000002, 0x00040048, 0x0000000b,
    0x00000000, 0x00000005, 0x00050048, 0x0000000b, 0x00000000, 0x00000007, 0x00000010, 0x00050048,
    0x0000000b, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x00000023,
    0x00000040, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
    0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003,
    0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040018, 0x0000000a, 0x00000007,
    0x00000004, 0x0004001e, 0x0000000b, 0x0000000a, 0x00000007, 0x00040020, 0x0000000c, 0x00000009,
    0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000009, 0x00040015, 0x0000000e, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000001, 0x00040020, 0x00000010, 0x00000009,
    0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00050041, 0x00000010, 0x00000011, 0x0000000d, 0x0000000f, 0x0004003d, 0x00000007, 0x00000012,
    0x00000011, 0x0003003e, 0x00000009, 0x00000012, 0x000100fd, 0x00010038,
];
