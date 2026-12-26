use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use unbound_3d_core::Mat4;
use unbound_3d_host::{
    MeshId, PassCaptureTarget, PassChannelRemap, PassInspectionTarget, RenderLayerMask,
    RenderResult, RenderStrategy, SceneInstance, ShaderReloadEvent, ShaderReloadPolicy,
    ShaderStage, ShaderWatchSpec, SlangOptimizationLevel, SlangcToolchain, StrategyFrameInput,
    StrategyFramePlan, Viewport3DHostController,
};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasLifetime, CanvasUsage, ColorAttachmentDesc,
    DepthStencilAttachmentDesc, LoadOp, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, StoreOp,
};
use unbound_gpu::ViewportId;

struct MultiBufferCustomStrategy;

impl RenderStrategy for MultiBufferCustomStrategy {
    fn name(&self) -> &str {
        "custom_lookdev_graph"
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let output_desc = CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        };
        let mut plan = StrategyFramePlan::new(output_desc);
        let out_id = plan.output_canvas;

        let depth_id = plan.add_canvas(CanvasDesc {
            name: "scene_depth_z".to_owned(),
            format: unbound_3d_render::CanvasFormat::D32FloatS8Uint,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let normal_id = plan.add_canvas(CanvasDesc {
            name: "world_normal_buf".to_owned(),
            format: unbound_3d_render::CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let csm_id = plan.add_canvas(CanvasDesc {
            name: "sun_csm_cascades".to_owned(),
            format: unbound_3d_render::CanvasFormat::D32Float,
            dimension: CanvasDimension::D2Array { layers: 3 },
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let gtao_id = plan.add_canvas(CanvasDesc {
            name: "gtao_occlusion".to_owned(),
            format: unbound_3d_render::CanvasFormat::R8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
        });
        let hdr_id = plan.add_canvas(CanvasDesc {
            name: "lit_hdr_scene".to_owned(),
            format: unbound_3d_render::CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let bloom_id = plan.add_canvas(CanvasDesc {
            name: "bloom_glow".to_owned(),
            format: unbound_3d_render::CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        plan.add_pass(PassDesc {
            name: "stage_prepass".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: normal_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth_id,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: normal_id,
                load_op: LoadOp::Clear([0.0, 0.0, 1.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_id,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::Clear(0),
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "stage_sun_shadow".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: csm_id,
                access: PassResourceAccess::DepthStencilWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: csm_id,
                depth_load_op: LoadOp::Clear(1.0),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "stage_gtao".to_owned(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: depth_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: normal_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: gtao_id,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "stage_lighting".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: depth_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: csm_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: gtao_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: hdr_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_id,
                load_op: LoadOp::Clear([0.05, 0.05, 0.08, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "stage_bloom".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: hdr_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: bloom_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: bloom_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "stage_tonemap".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: hdr_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: bloom_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: out_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: out_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: true,
            commands: Vec::new(),
        });

        plan.validate()?;
        Ok(plan)
    }
}

#[test]
fn list_inspectable_passes_enumerates_custom_strategy_buffers_without_hardcoded_pbr_names() {
    let host = Viewport3DHostController::new(ViewportId::new(21401));
    host.set_render_strategy(MultiBufferCustomStrategy);

    let entries = host.list_inspectable_passes();
    assert!(
        entries.len() >= 7,
        "expected all 7 custom strategy buffers to be enumerated, got {}",
        entries.len()
    );

    let find = |canvas: &str| {
        entries
            .iter()
            .find(|e| e.canvas_name == canvas)
            .unwrap_or_else(|| panic!("missing enumerated canvas '{canvas}'"))
    };

    assert_eq!(
        find("scene_depth_z").default_remap,
        PassChannelRemap::LinearDepth
    );
    assert_eq!(
        find("world_normal_buf").default_remap,
        PassChannelRemap::WorldNormal
    );
    let csm = find("sun_csm_cascades");
    assert_eq!(
        csm.default_remap,
        PassChannelRemap::ShadowCascade { layer: 0 }
    );
    assert_eq!(csm.array_layers, 3);
    assert_eq!(
        find("gtao_occlusion").default_remap,
        PassChannelRemap::AoGrayscale
    );
    assert_eq!(
        find("lit_hdr_scene").default_remap,
        PassChannelRemap::HdrFalseColor
    );
    assert_eq!(
        find("bloom_glow").default_remap,
        PassChannelRemap::HdrFalseColor
    );
    assert_eq!(find("output_color").default_remap, PassChannelRemap::Rgb);
}

#[test]
fn pass_inspection_and_capture_request_validation_and_state_transitions() {
    let host = Viewport3DHostController::new(ViewportId::new(21402));
    assert_eq!(host.active_pass_inspection(), None);
    assert_eq!(host.pending_capture_count(), 0);
    assert!(host.last_captured_snapshot().is_none());

    let valid_target = PassInspectionTarget::pass_canvas(
        "stage_prepass",
        "scene_depth_z",
        PassChannelRemap::LinearDepth,
    )
    .with_depth_range(0.1, 250.0);
    host.set_pass_inspection(Some(valid_target.clone()))
        .expect("valid inspection target must succeed");
    assert_eq!(host.active_pass_inspection(), Some(valid_target.clone()));
    assert_eq!(
        host.scene_snapshot().active_pass_inspection,
        Some(valid_target.clone())
    );

    let invalid_empty =
        PassInspectionTarget::pass_canvas("", "scene_depth_z", PassChannelRemap::Rgb);
    assert!(host.set_pass_inspection(Some(invalid_empty)).is_err());
    assert_eq!(host.active_pass_inspection(), Some(valid_target.clone()));

    let invalid_depth = PassInspectionTarget::pass_canvas(
        "stage_prepass",
        "scene_depth_z",
        PassChannelRemap::LinearDepth,
    )
    .with_depth_range(10.0, 5.0);
    assert!(host.set_pass_inspection(Some(invalid_depth)).is_err());
    assert_eq!(host.active_pass_inspection(), Some(valid_target));

    host.set_pass_inspection(None)
        .expect("clearing pass inspection must succeed");
    assert_eq!(host.active_pass_inspection(), None);

    assert!(
        host.capture_pass_snapshot(PassCaptureTarget::primary_output("   "))
            .is_err()
    );
    assert!(
        host.capture_pass_snapshot(PassCaptureTarget::pass_canvas("stage_lighting", ""))
            .is_err()
    );
    let req1 = host
        .capture_pass_snapshot(PassCaptureTarget::pass_canvas(
            "stage_lighting",
            "lit_hdr_scene",
        ))
        .expect("valid capture request 1");
    let req2 = host
        .capture_pass_snapshot(
            PassCaptureTarget::pass_canvas("stage_sun_shadow", "sun_csm_cascades")
                .with_array_layer(1),
        )
        .expect("valid capture request 2");
    assert!(req2 > req1);
    assert_eq!(host.pending_capture_count(), 2);
}

#[test]
fn debug_layer_visibility_mask_filters_instances_deterministically() {
    let host = Viewport3DHostController::new(ViewportId::new(21403));
    assert_eq!(host.debug_layer_visibility_mask(), RenderLayerMask::ALL);

    let layer_pbr = RenderLayerMask::from_layer_index(0).expect("layer 0");
    let layer_toon = RenderLayerMask::from_layer_index(1).expect("layer 1");
    let layer_outline = RenderLayerMask::from_layer_index(2).expect("layer 2");

    let mut inst_pbr = SceneInstance::new(1, MeshId::new(1), Mat4::IDENTITY);
    inst_pbr.layer_mask = layer_pbr;
    let mut inst_toon = SceneInstance::new(2, MeshId::new(2), Mat4::IDENTITY);
    inst_toon.layer_mask = layer_toon;
    let mut inst_outline = SceneInstance::new(3, MeshId::new(3), Mat4::IDENTITY);
    inst_outline.layer_mask = layer_outline;

    host.set_instances(vec![inst_pbr, inst_toon, inst_outline]);
    let rev0 = host.scene_snapshot().instances_revision;
    assert_eq!(host.visible_instances_for_debug_mask().len(), 3);

    host.set_debug_layer_visibility_mask(layer_pbr);
    let rev1 = host.scene_snapshot().instances_revision;
    assert!(rev1 > rev0);
    let visible_pbr = host.visible_instances_for_debug_mask();
    assert_eq!(visible_pbr.len(), 1);
    assert_eq!(visible_pbr[0].instance_id, 1);

    let toon_and_outline = RenderLayerMask::from_raw(layer_toon.raw() | layer_outline.raw());
    host.set_debug_layer_visibility_mask(toon_and_outline);
    let visible_stylized = host.visible_instances_for_debug_mask();
    let ids: Vec<u32> = visible_stylized.iter().map(|i| i.instance_id).collect();
    assert_eq!(ids, vec![2, 3]);

    host.set_debug_layer_visibility_mask(RenderLayerMask::EMPTY);
    assert!(host.visible_instances_for_debug_mask().is_empty());

    host.set_debug_layer_visibility_mask(RenderLayerMask::ALL);
    assert_eq!(host.visible_instances_for_debug_mask().len(), 3);
}

#[test]
fn shader_hot_reload_without_attached_reloader_is_host_neutral_and_non_panicking() {
    let host = Viewport3DHostController::new(ViewportId::new(21404));
    let status = host.shader_reload_status();
    assert_eq!(status.watched_count, 0);
    assert_eq!(status.pending_compilations, 0);
    assert_eq!(status.total_reloads_succeeded, 0);
    assert_eq!(status.total_reloads_failed, 0);
    assert!(status.last_error.is_none());

    assert!(
        host.notify_shader_paths_changed(&[PathBuf::from("nonexistent.slang")])
            .is_empty()
    );
    assert!(host.poll_shader_hot_reload().is_empty());
    assert!(host.trigger_shader_reload_all().is_empty());
    assert!(host.trigger_shader_reload("missing").is_err());
}

fn slangc_is_strictly_required() -> bool {
    std::env::var("UNBOUND_REQUIRE_SLANGC")
        .map(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "YES"))
        .unwrap_or(false)
}

#[test]
fn shader_hot_reload_async_dependency_graph_and_error_retention_via_host_controller() {
    let toolchain = match SlangcToolchain::discover() {
        Ok(toolchain) => toolchain,
        Err(err) if slangc_is_strictly_required() => {
            panic!("UNBOUND_REQUIRE_SLANGC is set but SlangcToolchain::discover() failed: {err}");
        }
        Err(_) => return,
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "unbound_3d_host_reload_test_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp shader dir");

    let shared_path = tmp_dir.join("shared_tint.slang");
    let entry_path = tmp_dir.join("demo_entry.frag.slang");
    let unrelated_path = tmp_dir.join("unrelated.slang");

    fs::write(
        &shared_path,
        "module shared_tint;\npublic float4 tintColor() { return float4(0.2, 0.6, 0.9, 1.0); }\n",
    )
    .expect("write shared_tint.slang");
    fs::write(
        &entry_path,
        "import shared_tint;\n[shader(\"fragment\")]\nfloat4 fsMain() : SV_Target0 { return tintColor(); }\n",
    )
    .expect("write demo_entry.frag.slang");
    fs::write(&unrelated_path, "module unrelated;\n").expect("write unrelated.slang");

    let host = Viewport3DHostController::new(ViewportId::new(21405));
    host.configure_shader_hot_reload(toolchain);

    let spec = ShaderWatchSpec {
        id: "demo_entry_fs".to_owned(),
        source_path: entry_path.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "fsMain".to_owned(),
        policy: ShaderReloadPolicy {
            include_dirs: vec![tmp_dir.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::None,
            validate_spirv: false,
        },
    };
    let initial_ver = host
        .register_watched_shader(spec)
        .expect("initial slang compile must succeed");
    assert_eq!(initial_ver, 1);
    assert_eq!(host.shader_reload_status().watched_count, 1);

    assert!(
        host.notify_shader_paths_changed(&[unrelated_path])
            .is_empty()
    );

    fs::write(
        &shared_path,
        "module shared_tint;\npublic float4 tintColor() { return float4(0.9, 0.3, 0.2, 1.0); }\n",
    )
    .expect("update shared_tint.slang");
    let queued = host.notify_shader_paths_changed(std::slice::from_ref(&shared_path));
    assert_eq!(queued, vec!["demo_entry_fs".to_owned()]);

    let deadline = Instant::now() + Duration::from_secs(20);
    let mut updated_ver = None;
    while Instant::now() < deadline {
        for ev in host.poll_shader_hot_reload() {
            if let ShaderReloadEvent::Updated { id, version, .. } = ev {
                assert_eq!(id, "demo_entry_fs");
                updated_ver = Some(version);
            }
        }
        if updated_ver.is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(updated_ver, Some(2));
    let status_ok = host.shader_reload_status();
    assert_eq!(status_ok.total_reloads_succeeded, 1);
    assert!(status_ok.last_error.is_none());

    fs::write(
        &shared_path,
        "module shared_tint;\npublic float4 tintColor() { return INVALID_TOKEN_SYNTAX_ERROR }\n",
    )
    .expect("inject syntax error");
    let queued_err = host.notify_shader_paths_changed(std::slice::from_ref(&shared_path));
    assert_eq!(queued_err, vec!["demo_entry_fs".to_owned()]);

    let deadline = Instant::now() + Duration::from_secs(20);
    let mut failed_retained = None;
    while Instant::now() < deadline {
        for ev in host.poll_shader_hot_reload() {
            if let ShaderReloadEvent::Failed {
                id,
                retained_version,
                ..
            } = ev
            {
                assert_eq!(id, "demo_entry_fs");
                failed_retained = Some(retained_version);
            }
        }
        if failed_retained.is_some() {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(failed_retained, Some(2));
    let status_err = host.shader_reload_status();
    assert_eq!(status_err.total_reloads_failed, 1);
    assert!(status_err.last_error.is_some());

    host.detach_shader_hot_reloader();
    let _ = fs::remove_dir_all(&tmp_dir);
}
