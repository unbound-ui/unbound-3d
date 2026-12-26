use std::collections::BTreeMap;
use std::path::PathBuf;

use ash::vk;
use ash::vk::Handle;
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_host::strategy::{CustomStrategyRunner, ViewportTransientCanvases};
use unbound_3d_host::{
    MAX_HOST_VIEWPORT_DIMENSION, OutputColorContract, RenderStrategy, SharedHostAssetPool,
    SharedWorldStatePool, StrategyExecutionRouting, StrategyFrameInput, StrategyFramePlan,
    Viewport3DHostController, ViewportRole,
};
use unbound_3d_render::vk_helpers::{ImageBarrierDesc, cmd_transition_image};
use unbound_3d_render::vvl_test_support::{VvlHarnessConfig, VvlLavapipeHarness};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, ComputePipelineDesc, DepthState, DispatchComputeCommand,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, PassCaptureTarget, PassCommand,
    PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology,
    RenderResult, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderReflectionDesc, ShaderStage, SimpleDrawResourceTable, StencilState, StoreOp,
    VertexInputLayout, load_spirv_module_from_files,
};
use unbound_gpu::ViewportId;

fn require_vvl_harness() -> Option<VvlLavapipeHarness> {
    VvlLavapipeHarness::require_or_skip(
        VvlHarnessConfig::new("r5_multi_viewport_routing_lavapipe").with_image_cube_array(true),
    )
}

fn shader_spv_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("shaders")
        .join("spv")
}

fn load_prebuilt_shader(name: &str, stage: ShaderStage) -> ShaderModuleDesc {
    let dir = shader_spv_dir();
    load_spirv_module_from_files(
        stage,
        "main",
        name,
        &dir.join(format!("{name}.spv")),
        &dir.join(format!("{name}.refl.json")),
    )
    .unwrap_or_else(|err| panic!("failed to load shader {name}: {err}"))
}

struct MultiViewportProbeStrategy {
    fullscreen_vert: ShaderModuleDesc,
    tint_frag: ShaderModuleDesc,
    post_comp: ShaderModuleDesc,
    fill_rgba: [f32; 4],
}

impl MultiViewportProbeStrategy {
    fn new(fill_rgba: [f32; 4]) -> Self {
        Self {
            fullscreen_vert: load_prebuilt_shader("stylized_fullscreen.vert", ShaderStage::Vertex),
            tint_frag: load_prebuilt_shader("stylized_tint.frag", ShaderStage::Fragment),
            post_comp: load_prebuilt_shader("stylized_post.comp", ShaderStage::Compute),
            fill_rgba,
        }
    }
}

impl RenderStrategy for MultiViewportProbeStrategy {
    fn name(&self) -> &'static str {
        "r5_multi_viewport_probe"
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: CanvasFormat::Rgba8Unorm,
            extent: CanvasExtent::FULL_VIEWPORT,
            dimension: CanvasDimension::D2,
            mip_levels: 1,
            msaa_samples: 1,
            usage: CanvasUsage::COLOR_ATTACHMENT
                | CanvasUsage::STORAGE
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_SRC,
            lifetime: CanvasLifetime::Transient,
        });

        let ddgi_atlas = plan.add_canvas(CanvasDesc {
            name: "ddgi_atlas".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            extent: CanvasExtent::Absolute {
                width: input.viewport_width.max(1),
                height: input.viewport_height.max(1),
            },
            dimension: CanvasDimension::D2,
            mip_levels: 1,
            msaa_samples: 1,
            usage: CanvasUsage::COLOR_ATTACHMENT
                | CanvasUsage::STORAGE
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_DST,
            lifetime: CanvasLifetime::History,
        });

        let p_fill = plan.add_pipeline(ShaderPipelineDesc::Graphics(Box::new(
            GraphicsPipelineDesc {
                vertex_shader: self.fullscreen_vert.clone(),
                fragment_shader: Some(self.tint_frag.clone()),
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
                push_constant_size: 16,
            },
        )));
        let mut tint_bytes = Vec::with_capacity(16);
        for c in self.fill_rgba {
            tint_bytes.extend_from_slice(&c.to_le_bytes());
        }

        if input.viewport_role.is_secondary() {
            plan.add_pass(PassDesc {
                name: "compose_secondary".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: ddgi_atlas,
                        access: PassResourceAccess::HistoryPreviousRead,
                    },
                    PassResourceBinding {
                        canvas: plan.output_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: plan.output_canvas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: true,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: p_fill,
                    primitive: DrawPrimitive::FullscreenTriangle,
                    push_constants: tint_bytes,
                })],
            });
        } else {
            let p_compute = plan.add_pipeline(ShaderPipelineDesc::Compute(ComputePipelineDesc {
                compute_shader: self.post_comp.clone(),
                workgroup_size: [8, 8, 1],
                push_constant_size: 16,
            }));

            plan.add_pass(PassDesc {
                name: "ddgi_recompute".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: ddgi_atlas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: ddgi_atlas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: false,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: p_fill,
                    primitive: DrawPrimitive::FullscreenTriangle,
                    push_constants: tint_bytes,
                })],
            });

            let mut post_bytes = Vec::with_capacity(16);
            post_bytes.extend_from_slice(&input.viewport_width.max(1).to_le_bytes());
            post_bytes.extend_from_slice(&input.viewport_height.max(1).to_le_bytes());
            post_bytes.extend_from_slice(&10.0f32.to_le_bytes());
            post_bytes.extend_from_slice(&0.0f32.to_le_bytes());

            plan.add_pass(PassDesc {
                name: "compose_output".to_owned(),
                kind: PassKind::Compute,
                accesses: vec![
                    PassResourceBinding {
                        canvas: ddgi_atlas,
                        access: PassResourceAccess::StorageRead,
                    },
                    PassResourceBinding {
                        canvas: plan.output_canvas,
                        access: PassResourceAccess::StorageWrite,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: Vec::new(),
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: true,
                commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                    pipeline: p_compute,
                    group_count: [
                        input.viewport_width.max(1).div_ceil(8),
                        input.viewport_height.max(1).div_ceil(8),
                        1,
                    ],
                    push_constants: post_bytes,
                })],
            });
        }

        plan.validate()?;
        Ok(plan)
    }
}

#[test]
fn d3_and_cube_array_transient_canvas_allocation_zero_vvl() {
    let Some(harness) = require_vvl_harness() else {
        eprintln!(
            "skipping d3_and_cube_array_transient_canvas_allocation_zero_vvl (no UNBOUND_TEST_GPU / Vulkan ICD)"
        );
        return;
    };

    let mut plan = StrategyFramePlan::new(CanvasDesc {
        name: "output_color".to_owned(),
        format: CanvasFormat::Rgba8Unorm,
        extent: CanvasExtent::FULL_VIEWPORT,
        dimension: CanvasDimension::D2,
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        lifetime: CanvasLifetime::Transient,
    });
    let _froxel = plan.add_canvas(CanvasDesc {
        name: "froxel_volume".to_owned(),
        format: CanvasFormat::Rgba16Float,
        extent: CanvasExtent::Absolute {
            width: 32,
            height: 18,
        },
        dimension: CanvasDimension::D3 { depth: 8 },
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
        lifetime: CanvasLifetime::Transient,
    });
    let _probes = plan.add_canvas(CanvasDesc {
        name: "probe_cube_array".to_owned(),
        format: CanvasFormat::Rgba16Float,
        extent: CanvasExtent::Absolute {
            width: 16,
            height: 16,
        },
        dimension: CanvasDimension::CubeArray { layers: 2 },
        mip_levels: 1,
        msaa_samples: 1,
        usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
        lifetime: CanvasLifetime::Transient,
    });

    let mut canvases = ViewportTransientCanvases::default();
    canvases
        .sync_plan(harness.device_context(), &plan, (64, 64), 1.0, 1, 0)
        .expect("D3 and CubeArray transient allocation must succeed");
    assert_eq!(canvases.len(), 2);
    assert!(canvases.vram_bytes() > 0);
    canvases.destroy(&harness.device_context().device);

    harness.assert_zero_vvl_errors("D3 + CubeArray allocation");
    let _ = harness.destroy_device_and_assert_clean();
}

#[test]
fn primary_and_secondary_share_external_bindings_and_skip_recompute_pass_zero_vvl() {
    let Some(harness) = require_vvl_harness() else {
        eprintln!(
            "skipping primary_and_secondary_share_external_bindings_and_skip_recompute_pass_zero_vvl (no UNBOUND_TEST_GPU / Vulkan ICD)"
        );
        return;
    };

    let extent = (32u32, 32u32);
    let scene_domain_id = 77u64;
    let vp_primary = ViewportId::new(101);
    let vp_secondary = ViewportId::new(202);
    let device_raw = harness.device_context().device.handle().as_raw();

    let world_state = SharedWorldStatePool::new();
    assert_eq!(
        world_state.register_viewport(
            device_raw,
            scene_domain_id,
            vp_primary,
            ViewportRole::Primary
        ),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.register_viewport(
            device_raw,
            scene_domain_id,
            vp_secondary,
            ViewportRole::Secondary
        ),
        ViewportRole::Secondary
    );

    let mut strategy = MultiViewportProbeStrategy::new([0.25, 0.75, 0.50, 1.0]);
    let primary_input = StrategyFrameInput::new(extent.0, extent.1)
        .with_viewport_role(ViewportRole::Primary)
        .with_scene_domain_id(scene_domain_id);
    let secondary_input = StrategyFrameInput::new(extent.0, extent.1)
        .with_viewport_role(ViewportRole::Secondary)
        .with_scene_domain_id(scene_domain_id);

    let primary_plan = strategy
        .build_frame_plan(&primary_input)
        .expect("primary plan");
    let secondary_plan = strategy
        .build_frame_plan(&secondary_input)
        .expect("secondary plan");

    assert_eq!(primary_plan.passes.len(), 2);
    assert_eq!(secondary_plan.passes.len(), 1);
    assert_eq!(secondary_plan.passes[0].name, "compose_secondary");

    let mut runner_primary =
        CustomStrategyRunner::new(harness.device_context().clone()).expect("primary runner");
    let mut runner_secondary =
        CustomStrategyRunner::new(harness.device_context().clone()).expect("secondary runner");
    let resource_table = SimpleDrawResourceTable::default();
    let empty_overrides = BTreeMap::new();

    let mut primary_diag = None;
    harness
        .submit_one_time(|cmd| {
            let (diag, _) = runner_primary.execute_plan(
                cmd,
                &primary_plan,
                extent,
                &resource_table,
                &[],
                &empty_overrides,
                1,
                0,
                Some(StrategyExecutionRouting::primary(
                    vp_primary,
                    scene_domain_id,
                    Some(&world_state),
                )),
            )?;
            primary_diag = Some(diag);
            Ok(())
        })
        .expect("primary submit");
    let primary_diag = primary_diag.expect("primary diagnostics");

    assert_eq!(primary_diag.passes.len(), 2);
    let published = world_state.lookup_bindings(device_raw, scene_domain_id);
    let published_ddgi = published
        .iter()
        .find(|b| b.canvas_name == "ddgi_atlas")
        .expect("primary must publish ddgi_atlas to SharedWorldStatePool");
    assert_eq!(published_ddgi.publisher_viewport_id, Some(vp_primary));
    let published_ddgi_image = published_ddgi.image;

    let secondary_captures = vec![(
        1u64,
        PassCaptureTarget::pass_canvas("compose_secondary", "output_color"),
    )];
    let mut secondary_diag = None;
    harness
        .submit_one_time(|cmd| {
            cmd_transition_image(
                &harness.device_context().device,
                cmd,
                ImageBarrierDesc {
                    image: published_ddgi_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ,
                    dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                    dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );
            let (diag, _) = runner_secondary.execute_plan(
                cmd,
                &secondary_plan,
                extent,
                &resource_table,
                &secondary_captures,
                &empty_overrides,
                1,
                0,
                Some(StrategyExecutionRouting::secondary(
                    vp_secondary,
                    scene_domain_id,
                    Some(&world_state),
                )),
            )?;
            secondary_diag = Some(diag);
            Ok(())
        })
        .expect("secondary submit");
    let secondary_diag = secondary_diag.expect("secondary diagnostics");

    assert_eq!(secondary_diag.passes.len(), 1);
    assert_eq!(secondary_diag.passes[0].name, "compose_secondary");
    assert!(
        runner_secondary.vram_bytes() < runner_primary.vram_bytes(),
        "secondary must skip local ddgi_atlas allocation (secondary={} vs primary={})",
        runner_secondary.vram_bytes(),
        runner_primary.vram_bytes()
    );

    let captures = runner_secondary.drain_all_captures_idle();
    assert_eq!(captures.len(), 1);
    let captured = captures
        .into_iter()
        .next()
        .expect("capture")
        .2
        .expect("capture readback");
    assert_eq!(captured.width, extent.0);
    assert_eq!(captured.height, extent.1);
    let center_idx = (((extent.1 / 2) * extent.0 + (extent.0 / 2)) * 4) as usize;
    let px = &captured.raw_bytes[center_idx..center_idx + 4];
    assert!(
        px[0].abs_diff(64) <= 2 && px[1].abs_diff(191) <= 2 && px[2].abs_diff(128) <= 2,
        "secondary output pixel must match primary ddgi_atlas value (expected ~(64,191,128), got {px:?})"
    );

    runner_secondary.destroy();
    runner_primary.destroy();

    harness.assert_zero_vvl_errors("multi-viewport routing");
    let _ = harness.destroy_device_and_assert_clean();
}

#[test]
fn controller_and_pool_route_roles_domains_and_promotion() {
    let assets = SharedHostAssetPool::new();
    let world_state = SharedWorldStatePool::new();
    let vp1 = ViewportId::new(1);
    let vp2 = ViewportId::new(2);
    let vp3 = ViewportId::new(3);

    let c1 = Viewport3DHostController::with_shared_pools(vp1, assets.clone(), world_state.clone());
    let c2 = Viewport3DHostController::with_shared_pools(vp2, assets.clone(), world_state.clone());
    let c3 = Viewport3DHostController::with_shared_pools(vp3, assets, world_state.clone());

    c1.set_viewport_role(ViewportRole::Primary);
    c1.set_scene_domain_id(5);
    c2.set_viewport_role(ViewportRole::Secondary);
    c2.set_scene_domain_id(5);
    c3.set_viewport_role(ViewportRole::Preview);
    c3.set_scene_domain_id(5);

    assert_eq!(c1.viewport_role(), ViewportRole::Primary);
    assert_eq!(c2.viewport_role(), ViewportRole::Secondary);
    assert_eq!(c3.viewport_role(), ViewportRole::Preview);
    assert_eq!(c1.scene_domain_id(), 5);

    assert_eq!(
        world_state.register_viewport(99, 5, vp1, c1.viewport_role()),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.register_viewport(99, 5, vp2, c2.viewport_role()),
        ViewportRole::Secondary
    );
    assert_eq!(
        world_state.register_viewport(99, 5, vp3, c3.viewport_role()),
        ViewportRole::Preview
    );

    let promoted = world_state.unregister_viewport(99, vp1);
    assert_eq!(promoted, Some(vp2));
    assert_eq!(
        world_state.effective_role(99, 5, vp2, ViewportRole::Secondary),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.effective_role(99, 5, vp3, ViewportRole::Preview),
        ViewportRole::Preview
    );
}

#[test]
fn three_roles_primary_secondary_preview_isolation_and_failover_zero_vvl() {
    let Some(harness) = require_vvl_harness() else {
        return;
    };

    let extent = (32u32, 32u32);
    let domain_a = 88u64;
    let domain_b = 99u64;
    let vp_primary_a = ViewportId::new(401);
    let vp_secondary_a = ViewportId::new(402);
    let vp_preview_a = ViewportId::new(403);
    let vp_primary_b = ViewportId::new(404);
    let device_raw = harness.device_context().device.handle().as_raw();

    let world_state = SharedWorldStatePool::new();
    assert_eq!(
        world_state.register_viewport(device_raw, domain_a, vp_primary_a, ViewportRole::Primary),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.register_viewport(
            device_raw,
            domain_a,
            vp_secondary_a,
            ViewportRole::Secondary
        ),
        ViewportRole::Secondary
    );
    assert_eq!(
        world_state.register_viewport(device_raw, domain_a, vp_preview_a, ViewportRole::Preview),
        ViewportRole::Preview
    );
    assert_eq!(
        world_state.register_viewport(device_raw, domain_b, vp_primary_b, ViewportRole::Primary),
        ViewportRole::Primary
    );

    let mut strategy_primary_a = MultiViewportProbeStrategy::new([0.20, 0.80, 0.40, 1.0]);
    let mut strategy_preview_a = MultiViewportProbeStrategy::new([0.85, 0.15, 0.25, 1.0]);
    let mut strategy_primary_b = MultiViewportProbeStrategy::new([0.10, 0.25, 0.90, 1.0]);
    let mut strategy_secondary_promoted = MultiViewportProbeStrategy::new([0.50, 0.50, 0.90, 1.0]);

    let plan_primary_a = strategy_primary_a
        .build_frame_plan(
            &StrategyFrameInput::new(extent.0, extent.1)
                .with_viewport_role(ViewportRole::Primary)
                .with_scene_domain_id(domain_a),
        )
        .expect("primary_a plan");
    let plan_secondary_a = strategy_primary_a
        .build_frame_plan(
            &StrategyFrameInput::new(extent.0, extent.1)
                .with_viewport_role(ViewportRole::Secondary)
                .with_scene_domain_id(domain_a),
        )
        .expect("secondary_a plan");
    let plan_preview_a = strategy_preview_a
        .build_frame_plan(
            &StrategyFrameInput::new(extent.0, extent.1)
                .with_viewport_role(ViewportRole::Preview)
                .with_scene_domain_id(domain_a),
        )
        .expect("preview_a plan");
    let plan_primary_b = strategy_primary_b
        .build_frame_plan(
            &StrategyFrameInput::new(extent.0, extent.1)
                .with_viewport_role(ViewportRole::Primary)
                .with_scene_domain_id(domain_b),
        )
        .expect("primary_b plan");

    let mut runner_primary_a =
        CustomStrategyRunner::new(harness.device_context().clone()).expect("runner pa");
    let mut runner_secondary_a =
        CustomStrategyRunner::new(harness.device_context().clone()).expect("runner sa");
    let mut runner_preview_a =
        CustomStrategyRunner::new(harness.device_context().clone()).expect("runner pra");
    let mut runner_primary_b =
        CustomStrategyRunner::new(harness.device_context().clone()).expect("runner pb");
    let resource_table = SimpleDrawResourceTable::default();
    let empty_overrides = BTreeMap::new();

    harness
        .submit_one_time(|cmd| {
            let _ = runner_primary_a.execute_plan(
                cmd,
                &plan_primary_a,
                extent,
                &resource_table,
                &[],
                &empty_overrides,
                1,
                0,
                Some(StrategyExecutionRouting::primary(
                    vp_primary_a,
                    domain_a,
                    Some(&world_state),
                )),
            )?;
            let _ = runner_primary_b.execute_plan(
                cmd,
                &plan_primary_b,
                extent,
                &resource_table,
                &[(
                    2u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &empty_overrides,
                1,
                0,
                Some(StrategyExecutionRouting::primary(
                    vp_primary_b,
                    domain_b,
                    Some(&world_state),
                )),
            )?;
            let _ = runner_preview_a.execute_plan(
                cmd,
                &plan_preview_a,
                extent,
                &resource_table,
                &[(
                    3u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &empty_overrides,
                1,
                0,
                Some(StrategyExecutionRouting::preview(
                    vp_preview_a,
                    domain_a,
                    Some(&world_state),
                )),
            )?;
            Ok(())
        })
        .expect("initial multi-domain submit");

    let preview_cap = runner_preview_a
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("preview capture")
        .2
        .expect("preview readback");
    let domain_b_cap = runner_primary_b
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("domain_b capture")
        .2
        .expect("domain_b readback");

    let center_idx = (((extent.1 / 2) * extent.0 + (extent.0 / 2)) * 4) as usize;
    let preview_px = &preview_cap.raw_bytes[center_idx..center_idx + 4];
    let domain_b_px = &domain_b_cap.raw_bytes[center_idx..center_idx + 4];
    assert!(
        preview_px[0] > preview_px[1] && preview_px[0] > 180,
        "preview viewport must render isolated red-dominant color, got {preview_px:?}"
    );
    assert!(
        domain_b_px[2] > domain_b_px[0] && domain_b_px[2] > 180,
        "domain_b primary must render isolated blue-dominant color, got {domain_b_px:?}"
    );

    let published_a = world_state.lookup_bindings(device_raw, domain_a);
    assert_eq!(published_a.len(), 1);
    assert_eq!(published_a[0].publisher_viewport_id, Some(vp_primary_a));
    let published_b = world_state.lookup_bindings(device_raw, domain_b);
    assert_eq!(published_b.len(), 1);
    assert_eq!(published_b[0].publisher_viewport_id, Some(vp_primary_b));

    let promoted = world_state.unregister_viewport(device_raw, vp_primary_a);
    assert_eq!(promoted, Some(vp_secondary_a));
    assert!(world_state.lookup_bindings(device_raw, domain_a).is_empty());
    assert_eq!(world_state.lookup_bindings(device_raw, domain_b).len(), 1);
    assert_eq!(
        world_state.effective_role(
            device_raw,
            domain_a,
            vp_secondary_a,
            ViewportRole::Secondary
        ),
        ViewportRole::Primary
    );
    assert_eq!(
        world_state.effective_role(device_raw, domain_a, vp_preview_a, ViewportRole::Preview),
        ViewportRole::Preview
    );

    runner_primary_a.destroy();

    let plan_promoted = strategy_secondary_promoted
        .build_frame_plan(
            &StrategyFrameInput::new(extent.0, extent.1)
                .with_viewport_role(ViewportRole::Primary)
                .with_scene_domain_id(domain_a),
        )
        .expect("promoted primary plan");
    harness
        .submit_one_time(|cmd| {
            let _ = runner_secondary_a.execute_plan(
                cmd,
                &plan_promoted,
                extent,
                &resource_table,
                &[],
                &empty_overrides,
                2,
                1,
                Some(StrategyExecutionRouting::primary(
                    vp_secondary_a,
                    domain_a,
                    Some(&world_state),
                )),
            )?;
            Ok(())
        })
        .expect("promoted secondary-as-primary submit");

    let republished = world_state.lookup_bindings(device_raw, domain_a);
    assert_eq!(republished.len(), 1);
    assert_eq!(republished[0].publisher_viewport_id, Some(vp_secondary_a));

    let _ = plan_secondary_a;
    runner_secondary_a.destroy();
    runner_preview_a.destroy();
    runner_primary_b.destroy();

    harness.assert_zero_vvl_errors("three-role isolation and failover");
    let _ = harness.destroy_device_and_assert_clean();
}

#[test]
fn viewport_resize_and_extent_boundary_protection_zero_vvl() {
    let Some(harness) = require_vvl_harness() else {
        return;
    };

    let mut strategy = MultiViewportProbeStrategy::new([0.30, 0.70, 0.50, 1.0]);
    let mut runner = CustomStrategyRunner::new(harness.device_context().clone()).expect("runner");
    let resource_table = SimpleDrawResourceTable::default();
    let empty_overrides = BTreeMap::new();

    let plan_32 = strategy
        .build_frame_plan(&StrategyFrameInput::new(32, 32))
        .expect("32x32 plan");
    harness
        .submit_one_time(|cmd| {
            let _ = runner.execute_plan(
                cmd,
                &plan_32,
                (32, 32),
                &resource_table,
                &[],
                &empty_overrides,
                1,
                0,
                None,
            )?;
            Ok(())
        })
        .expect("32x32 submit");

    let plan_64x48 = strategy
        .build_frame_plan(&StrategyFrameInput::new(64, 48))
        .expect("64x48 plan");
    harness
        .submit_one_time(|cmd| {
            let _ = runner.execute_plan(
                cmd,
                &plan_64x48,
                (64, 48),
                &resource_table,
                &[(
                    10u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &empty_overrides,
                2,
                1,
                None,
            )?;
            Ok(())
        })
        .expect("64x48 resize submit");

    let resized_cap = runner
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("resized capture")
        .2
        .expect("resized readback");
    assert_eq!((resized_cap.width, resized_cap.height), (64, 48));

    harness
        .submit_one_time(|cmd| {
            let zero_w = runner.execute_plan(
                cmd,
                &plan_64x48,
                (0, 48),
                &resource_table,
                &[],
                &empty_overrides,
                3,
                2,
                None,
            );
            assert!(zero_w.is_err(), "zero width must be rejected");

            let zero_h = runner.execute_plan(
                cmd,
                &plan_64x48,
                (64, 0),
                &resource_table,
                &[],
                &empty_overrides,
                3,
                2,
                None,
            );
            assert!(zero_h.is_err(), "zero height must be rejected");

            let oversized = runner.execute_plan(
                cmd,
                &plan_64x48,
                (MAX_HOST_VIEWPORT_DIMENSION + 1, 48),
                &resource_table,
                &[],
                &empty_overrides,
                3,
                2,
                None,
            );
            assert!(oversized.is_err(), "oversized extent must be rejected");

            let plan_48x32 = strategy
                .build_frame_plan(&StrategyFrameInput::new(48, 32))
                .expect("48x32 recovery plan");
            let _ = runner.execute_plan(
                cmd,
                &plan_48x32,
                (48, 32),
                &resource_table,
                &[(
                    11u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &empty_overrides,
                4,
                2,
                None,
            )?;
            Ok(())
        })
        .expect("boundary rejection and recovery submit");

    let recovery_cap = runner
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("recovery capture")
        .2
        .expect("recovery readback");
    assert_eq!((recovery_cap.width, recovery_cap.height), (48, 32));

    let mut transient = ViewportTransientCanvases::default();
    assert!(
        transient
            .sync_plan(harness.device_context(), &plan_32, (0, 32), 1.0, 1, 0)
            .is_err()
    );
    assert!(
        transient
            .sync_plan(
                harness.device_context(),
                &plan_32,
                (MAX_HOST_VIEWPORT_DIMENSION + 1, 32),
                1.0,
                1,
                0,
            )
            .is_err()
    );
    transient.destroy(&harness.device_context().device);

    runner.destroy();

    harness.assert_zero_vvl_errors("resize and boundary protection");
    let _ = harness.destroy_device_and_assert_clean();
}

#[test]
fn pipeline_hot_reload_failure_graceful_fallback_and_recovery_zero_vvl() {
    let Some(harness) = require_vvl_harness() else {
        return;
    };

    let extent = (32u32, 32u32);
    let mut strategy = MultiViewportProbeStrategy::new([0.20, 0.80, 0.30, 1.0]);
    let plan = strategy
        .build_frame_plan(&StrategyFrameInput::new(extent.0, extent.1))
        .expect("base plan");

    let mut runner = CustomStrategyRunner::new(harness.device_context().clone()).expect("runner");
    let resource_table = SimpleDrawResourceTable::default();
    let empty_overrides = BTreeMap::new();

    harness
        .submit_one_time(|cmd| {
            let (_, warn) = runner.execute_plan(
                cmd,
                &plan,
                extent,
                &resource_table,
                &[(
                    20u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &empty_overrides,
                1,
                0,
                None,
            )?;
            assert!(
                warn.is_none(),
                "baseline frame must have no hot-swap warning"
            );
            Ok(())
        })
        .expect("baseline submit");
    let baseline_cap = runner
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("baseline capture")
        .2
        .expect("baseline readback");

    let mut broken_spirv_overrides = BTreeMap::new();
    broken_spirv_overrides.insert(
        "stylized_tint.frag".to_owned(),
        ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: vec![0xDEAD_BEEF, 0x1234_5678],
            source_label: "stylized_tint.frag".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
    );

    let mut warn_broken_spirv = None;
    harness
        .submit_one_time(|cmd| {
            let (_, warn) = runner.execute_plan(
                cmd,
                &plan,
                extent,
                &resource_table,
                &[(
                    21u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &broken_spirv_overrides,
                2,
                1,
                None,
            )?;
            warn_broken_spirv = warn;
            Ok(())
        })
        .expect("broken spirv hot-reload must fall back cleanly");
    assert!(
        warn_broken_spirv.is_some(),
        "corrupted SPIR-V hot-reload must surface a hot-swap warning"
    );
    let fallback_spirv_cap = runner
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("fallback capture")
        .2
        .expect("fallback readback");
    assert_eq!(
        fallback_spirv_cap.raw_bytes, baseline_cap.raw_bytes,
        "retained PSO after corrupted SPIR-V hot-reload must produce identical pixels"
    );

    let mut bad_reflection_overrides = BTreeMap::new();
    bad_reflection_overrides.insert(
        "stylized_tint.frag".to_owned(),
        ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: vec![0x0723_0203, 0x0001_0000, 0, 0, 0],
            source_label: "stylized_tint.frag".to_owned(),
            reflection: ShaderReflectionDesc {
                bindings: vec![ShaderBindingDesc {
                    set: 2,
                    binding: 0,
                    kind: ShaderBindingKind::SampledImage,
                    count: 1,
                    stage_mask: 0b010,
                }],
                push_constant_size: 16,
                ..ShaderReflectionDesc::default()
            },
        },
    );

    let mut warn_bad_refl = None;
    harness
        .submit_one_time(|cmd| {
            let (_, warn) = runner.execute_plan(
                cmd,
                &plan,
                extent,
                &resource_table,
                &[(
                    22u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &bad_reflection_overrides,
                3,
                2,
                None,
            )?;
            warn_bad_refl = warn;
            Ok(())
        })
        .expect("invalid set reflection hot-reload must fall back cleanly");
    assert!(
        warn_bad_refl.is_some(),
        "invalid reflection hot-reload must surface a warning"
    );
    let fallback_refl_cap = runner
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("refl fallback capture")
        .2
        .expect("refl fallback readback");
    assert_eq!(
        fallback_refl_cap.raw_bytes, baseline_cap.raw_bytes,
        "retained PSO after reflection failure must preserve identical pixels"
    );

    let mut stage_mismatch_overrides = BTreeMap::new();
    stage_mismatch_overrides.insert(
        "stylized_tint.frag".to_owned(),
        load_prebuilt_shader("stylized_fullscreen.vert", ShaderStage::Vertex),
    );
    let mut warn_stage = None;
    harness
        .submit_one_time(|cmd| {
            let (_, warn) = runner.execute_plan(
                cmd,
                &plan,
                extent,
                &resource_table,
                &[],
                &stage_mismatch_overrides,
                4,
                3,
                None,
            )?;
            warn_stage = warn;
            Ok(())
        })
        .expect("stage mismatch override must fall back cleanly");
    assert!(
        warn_stage
            .as_deref()
            .is_some_and(|msg| msg.contains("stage mismatch")),
        "stage mismatch override must report stage mismatch warning, got {warn_stage:?}"
    );

    harness
        .submit_one_time(|cmd| {
            let (_, warn) = runner.execute_plan(
                cmd,
                &plan,
                extent,
                &resource_table,
                &[],
                &empty_overrides,
                5,
                4,
                None,
            )?;
            assert!(
                warn.is_none(),
                "recovery frame must clear hot-swap warnings"
            );
            Ok(())
        })
        .expect("recovery submit");

    let mut cold_runner =
        CustomStrategyRunner::new(harness.device_context().clone()).expect("cold runner");
    let mut warn_cold = None;
    harness
        .submit_one_time(|cmd| {
            let (_, warn) = cold_runner.execute_plan(
                cmd,
                &plan,
                extent,
                &resource_table,
                &[(
                    23u64,
                    PassCaptureTarget::pass_canvas("compose_output", "output_color"),
                )],
                &broken_spirv_overrides,
                1,
                0,
                None,
            )?;
            warn_cold = warn;
            Ok(())
        })
        .expect("cold-start broken override must fall back to base PSO");
    assert!(
        warn_cold.is_some(),
        "cold-start broken override must emit fallback warning"
    );
    let cold_cap = cold_runner
        .drain_all_captures_idle()
        .into_iter()
        .next()
        .expect("cold capture")
        .2
        .expect("cold readback");
    assert_eq!(
        cold_cap.raw_bytes, baseline_cap.raw_bytes,
        "cold-start fallback must render identical baseline pixels"
    );

    cold_runner.destroy();
    runner.destroy();

    harness.assert_zero_vvl_errors("hot-reload fallback and recovery");
    let _ = harness.destroy_device_and_assert_clean();
}
