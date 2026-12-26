//! Mesa Lavapipe 无头端到端集成测试：验证可插拔通用 Pass 零件库与中间 Pass 抓图能力（Issue #177）。
//!
//! 本测试文件全程仅依赖 `unbound-3d-core`、`unbound-3d-render` 公开原语与 `unbound-3d-pipelines`，
//! 零 `ash` 依赖、零裸 Vulkan 句柄操作，验证外部自定义非 PBR [`RenderStrategy`] 可以：
//! 1. 按需单独挂载 `DepthNormalPrepassPart`、`CsmShadowPart` 或 `BloomTonemapPart`；
//! 2. 自由组合多个零件并在单帧中抓取任意命名中间 Pass 的深度、法线、阴影与后处理画布；
//! 3. 产出确定性 [`RenderDiagnosticsSnapshot`] 与可导出的 PPM P6 视觉调试图像；
//! 4. 对非法抓图目标（未知 Pass、未写入画布、越界数组层、被剔除死 Pass）执行 Fail-Fast 拦截。

use glam::Mat4;
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, MaterialHandle, PbrVertex, RenderLayerMask,
};
use unbound_3d_pipelines::{
    BloomTonemapConfig, BloomTonemapPart, CsmShadowConfig, CsmShadowPart, DepthNormalPrepassConfig,
    DepthNormalPrepassPart, IntermediateCaptureInspector, PassCaptureRequestSet,
    compute_rgba8_channel_stats,
};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, LoadOp, MeshId, OutputColorContract, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, RenderError, RenderPassStatus, RenderResult,
    RenderStrategy, RenderableInstanceEntry, StoreOp, StrategyFrameInput, StrategyFramePlan,
    look_at_rh_glam, perspective_rh_zo_reverse_z_glam,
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

/// 构造位于 `+Z` 轴看向原点的标准测试相机与 Reverse-Z 视图投影矩阵。
fn front_camera_and_vp(width: u32, height: u32) -> (CameraState, [[f32; 4]; 4]) {
    let fov_y_rad = 60.0_f32.to_radians();
    let camera = CameraState {
        position: [0.0, 0.0, 3.0],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 50.0,
        projection: CameraProjection::Perspective { fov_y_rad },
    };
    let aspect = width as f32 / height as f32;
    let view = look_at_rh_glam(
        glam::Vec3::from_array(camera.position),
        glam::Vec3::from_array(camera.target),
        glam::Vec3::from_array(camera.up),
    );
    let proj = perspective_rh_zo_reverse_z_glam(fov_y_rad, aspect, camera.near, camera.far);
    (camera, (proj * view).to_cols_array_2d())
}

/// 为空白输出画布追加最小清屏 Pass，满足 `StrategyFramePlan` 输出画布必须被写入的契约。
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
        side_effect: false,
        capture_output: true,
        commands: Vec::new(),
    });
}

/// 仅挂载 `DepthNormalPrepassPart` 的最小非 PBR 自定义策略。
struct PrepassOnlyStrategy {
    part: DepthNormalPrepassPart,
    view_proj: [[f32; 4]; 4],
}

impl RenderStrategy for PrepassOnlyStrategy {
    fn name(&self) -> &'static str {
        "custom_prepass_only_non_pbr"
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
        let _outputs =
            self.part
                .attach(&mut plan, self.view_proj, Mat4::IDENTITY.to_cols_array_2d())?;
        append_clear_output_pass(&mut plan, [0.0, 0.0, 0.0, 1.0]);
        plan.validate()?;
        Ok(plan)
    }
}

/// 仅挂载 `CsmShadowPart` 的最小非 PBR 自定义策略。
struct CsmOnlyStrategy {
    part: CsmShadowPart,
}

impl RenderStrategy for CsmOnlyStrategy {
    fn name(&self) -> &'static str {
        "custom_csm_only_non_pbr"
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
        let _outputs =
            self.part
                .attach(&mut plan, &input.camera, Mat4::IDENTITY.to_cols_array_2d())?;
        append_clear_output_pass(&mut plan, [0.0, 0.0, 0.0, 1.0]);
        plan.validate()?;
        Ok(plan)
    }
}

/// 仅挂载 `BloomTonemapPart` 的最小非 PBR 自定义策略（使用 HDR 清屏源替代完整 PBR 光照）。
struct HdrBloomOnlyStrategy {
    hdr_clear: [f32; 4],
    part: BloomTonemapPart,
}

impl RenderStrategy for HdrBloomOnlyStrategy {
    fn name(&self) -> &'static str {
        "custom_hdr_bloom_only_non_pbr"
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
        plan.add_pass(PassDesc {
            name: "stylized_hdr_source".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: hdr_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_canvas,
                load_op: LoadOp::Clear(self.hdr_clear),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: Vec::new(),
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

/// 同时组合 Depth/Normal Prepass + CSM Shadow + HDR + Bloom/Tonemap 的非 PBR 自定义策略。
struct CombinedNonPbrStrategy {
    prepass: DepthNormalPrepassPart,
    csm: CsmShadowPart,
    post: BloomTonemapPart,
    view_proj: [[f32; 4]; 4],
    include_dead_pass: bool,
}

impl RenderStrategy for CombinedNonPbrStrategy {
    fn name(&self) -> &'static str {
        "custom_combined_stylized_non_pbr"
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
        let _prepass_out =
            self.prepass
                .attach(&mut plan, self.view_proj, Mat4::IDENTITY.to_cols_array_2d())?;
        let _csm_out =
            self.csm
                .attach(&mut plan, &input.camera, Mat4::IDENTITY.to_cols_array_2d())?;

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
        plan.add_pass(PassDesc {
            name: "stylized_hdr_source".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: hdr_canvas,
                access: PassResourceAccess::ColorAttachmentWrite,
            }],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_canvas,
                load_op: LoadOp::Clear([3.5, 0.4, 0.2, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: false,
            capture_output: true,
            commands: Vec::new(),
        });

        if self.include_dead_pass {
            let unused_mask = plan.add_canvas(CanvasDesc {
                name: "unused_mask".to_owned(),
                format: CanvasFormat::Rgba8Unorm,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
            });
            plan.add_pass(PassDesc {
                name: "dead_unused_pass".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: unused_mask,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: unused_mask,
                    load_op: LoadOp::Clear([1.0, 0.0, 1.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: false,
                commands: Vec::new(),
            });
        }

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

#[test]
fn independent_depth_normal_prepass_renders_valid_depth_and_encoded_normal() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let width = 64_u32;
    let height = 64_u32;
    let (vertices, indices) = unit_front_quad(1.0);
    inspector
        .upload_mesh(MeshId(1), &vertices, &indices)
        .expect("upload quad mesh");
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 1,
        mesh_id: MeshId(1),
        layer_mask: RenderLayerMask::DEFAULT,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);

    let (camera, view_proj) = front_camera_and_vp(width, height);
    let mut cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    cfg.cull_mode = CullMode::None;
    cfg.side_effect = true;
    let part = DepthNormalPrepassPart::new(cfg).expect("valid prepass config");
    let mut strategy = PrepassOnlyStrategy { part, view_proj };

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;

    let requests = PassCaptureRequestSet::new()
        .with_canvas("depth_normal_prepass", "prepass_depth")
        .with_canvas("depth_normal_prepass", "prepass_normal");

    let report = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute prepass-only strategy with intermediate captures");

    let depth_cap = report
        .find_capture("depth_normal_prepass", Some("prepass_depth"))
        .expect("depth capture present");
    let normal_cap = report
        .find_capture("depth_normal_prepass", Some("prepass_normal"))
        .expect("normal capture present");

    assert_eq!(depth_cap.format, CanvasFormat::D32Float);
    assert_eq!(normal_cap.format, CanvasFormat::Rgba16Float);

    let depth_samples = depth_cap
        .as_f32_samples()
        .expect("D32Float depth must decode to f32 samples");
    assert_eq!(depth_samples.len(), (width * height) as usize);

    let center_idx = ((height / 2) * width + (width / 2)) as usize;
    let corner_depth = depth_samples[0];
    let center_depth = depth_samples[center_idx];
    assert!(
        corner_depth.abs() < 1e-5,
        "Reverse-Z corner background depth should stay cleared at 0.0, got {corner_depth}"
    );
    assert!(
        center_depth > 0.01 && center_depth < 1.0,
        "Reverse-Z center quad depth should be in (0.01, 1.0), got {center_depth}"
    );

    let normal_samples = normal_cap
        .as_rgba16f_f32()
        .expect("Rgba16Float normal must decode to [f32; 4]");
    let center_n = normal_samples[center_idx];
    assert!(
        (center_n[0] - 0.5).abs() < 0.02
            && (center_n[1] - 0.5).abs() < 0.02
            && (center_n[2] - 1.0).abs() < 0.02
            && (center_n[3] - 1.0).abs() < 0.02,
        "encoded +Z normal at center should be ~(0.5, 0.5, 1.0, 1.0), got {center_n:?}"
    );

    let normal_stats = compute_rgba8_channel_stats(normal_cap);
    assert!(
        normal_stats.non_zero_rgb_pixels > 0,
        "encoded normal debug image must have non-zero covered pixels"
    );
    assert!(normal_stats.max_rgba[2] >= 250);
}

#[test]
fn independent_csm_shadow_part_filters_instances_by_layer_mask_and_writes_depth() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let (vertices, indices) = unit_front_quad(4.0);
    inspector
        .upload_mesh(MeshId(10), &vertices, &indices)
        .expect("upload shadow caster quad");

    let shadow_layer = RenderLayerMask::layer(1);
    let mut cfg = CsmShadowConfig::standard([0.0, 0.0, -1.0], shadow_layer);
    cfg.cascade_count = 2;
    cfg.resolution = 64;
    cfg.scene_radius = 10.0;
    cfg.cull_mode = CullMode::None;
    cfg.side_effect = true;
    let part = CsmShadowPart::new(cfg).expect("valid csm config");
    let mut strategy = CsmOnlyStrategy { part };

    let (camera, _) = front_camera_and_vp(64, 64);
    let mut input = StrategyFrameInput::new(64, 64);
    input.camera = camera;

    let requests = PassCaptureRequestSet::new()
        .with_canvas("csm_shadow_cascade_0", "csm_shadow_depth_cascade_0")
        .with_canvas("csm_shadow_cascade_1", "csm_shadow_depth_cascade_1");

    // 仅挂载未命中 shadow_layer 的实例：阴影深度图应保持全 1.0 清屏值。
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 10,
        mesh_id: MeshId(10),
        layer_mask: RenderLayerMask::layer(0),
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);
    let report_empty = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute csm with filtered-out instance");
    let c0_empty = report_empty
        .find_capture("csm_shadow_cascade_0", Some("csm_shadow_depth_cascade_0"))
        .expect("cascade 0 capture");
    let empty_depths = c0_empty.as_f32_samples().expect("csm depth f32");
    assert!(
        empty_depths.iter().all(|&d| (d - 1.0).abs() < 1e-5),
        "instance outside shadow_layer must not write shadow depth"
    );

    // 切换为命中 shadow_layer 的实例：两级级联均应写入严格小于 1.0 的阴影深度。
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 11,
        mesh_id: MeshId(10),
        layer_mask: shadow_layer,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);
    let report_hit = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute csm with shadow caster instance");

    for cascade_idx in 0..2 {
        let pass_name = format!("csm_shadow_cascade_{cascade_idx}");
        let canvas_name = format!("csm_shadow_depth_cascade_{cascade_idx}");
        let cap = report_hit
            .find_capture(&pass_name, Some(&canvas_name))
            .expect("cascade capture present");
        let depths = cap.as_f32_samples().expect("cascade depth f32");
        let written_pixels = depths.iter().filter(|&&d| d < 0.999).count();
        assert!(
            written_pixels > 0,
            "cascade {cascade_idx} should contain written shadow depth pixels (< 0.999), got 0"
        );
    }
}

#[test]
fn independent_bloom_tonemap_part_supports_bloom_enabled_and_tonemap_only_modes() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let input = StrategyFrameInput::new(64, 64);
    let hdr_clear = [4.0, 4.0, 2.0, 1.0];

    // 模式 A：启用 Bloom + ACES Tonemap（使用较温和曝光便于验证 Bloom 能量叠加增益）
    let mut with_bloom = HdrBloomOnlyStrategy {
        hdr_clear,
        part: BloomTonemapPart::new(BloomTonemapConfig::with_bloom(1.0, 0.8, 0.4))
            .expect("valid bloom config"),
    };
    let reqs_bloom = PassCaptureRequestSet::new()
        .with_canvas("post_bloom_extract", "post_bloom_bright")
        .with_canvas("post_bloom_blur", "post_bloom_blurred")
        .with_primary("post_tonemap");
    let report_bloom = inspector
        .capture_strategy(&mut with_bloom, &input, &reqs_bloom)
        .expect("execute bloom+tonemap");

    let bright_cap = report_bloom
        .find_capture("post_bloom_extract", Some("post_bloom_bright"))
        .expect("bloom_bright capture");
    let bright_px = bright_cap.as_rgba16f_f32().expect("bloom_bright rgba16f");
    assert!(
        bright_px[0][0] > 1.5,
        "bloom extract should preserve super-threshold red energy, got {:?}",
        bright_px[0]
    );

    let blur_cap = report_bloom
        .find_capture("post_bloom_blur", Some("post_bloom_blurred"))
        .expect("bloom_blurred capture");
    let blur_px = blur_cap.as_rgba16f_f32().expect("bloom_blurred rgba16f");
    assert!(
        blur_px[0][0] > 1.0,
        "bloom blur should preserve bright energy, got {:?}",
        blur_px[0]
    );

    let final_bloom = report_bloom
        .find_capture("post_tonemap", Some("output_color"))
        .expect("tonemap output capture");
    let stats_bloom = compute_rgba8_channel_stats(final_bloom);
    assert!(stats_bloom.mean_rgba[0] > 200.0);

    // 模式 B：关闭 Bloom，仅保留 ACES Tonemap
    let mut tonemap_only = HdrBloomOnlyStrategy {
        hdr_clear,
        part: BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(0.4))
            .expect("valid tonemap-only config"),
    };
    let reqs_only = PassCaptureRequestSet::new().with_primary("post_tonemap");
    let report_only = inspector
        .capture_strategy(&mut tonemap_only, &input, &reqs_only)
        .expect("execute tonemap-only");

    let pass_names: Vec<&str> = report_only
        .diagnostics
        .passes
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert!(
        !pass_names.contains(&"post_bloom_extract") && !pass_names.contains(&"post_bloom_blur"),
        "tonemap-only mode must not schedule bloom passes, got {pass_names:?}"
    );

    let final_only = report_only
        .find_capture("post_tonemap", Some("output_color"))
        .expect("tonemap-only output capture");
    let stats_only = compute_rgba8_channel_stats(final_only);
    assert!(
        stats_bloom.mean_rgba[0] > stats_only.mean_rgba[0],
        "bloom-enabled output red mean ({}) should be strictly > tonemap-only ({})",
        stats_bloom.mean_rgba[0],
        stats_only.mean_rgba[0]
    );
}

#[test]
fn combined_non_pbr_strategy_multi_pass_capture_determinism_ppm_and_fail_fast() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    let width = 64_u32;
    let height = 64_u32;
    let (vertices, indices) = unit_front_quad(1.5);
    inspector
        .upload_mesh(MeshId(42), &vertices, &indices)
        .expect("upload mesh");
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 42,
        mesh_id: MeshId(42),
        layer_mask: RenderLayerMask::DEFAULT,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);

    let (camera, view_proj) = front_camera_and_vp(width, height);
    let mut prepass_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    prepass_cfg.cull_mode = CullMode::None;
    prepass_cfg.side_effect = true;

    let mut csm_cfg = CsmShadowConfig::standard([0.0, 0.0, -1.0], RenderLayerMask::DEFAULT);
    csm_cfg.cascade_count = 2;
    csm_cfg.resolution = 64;
    csm_cfg.cull_mode = CullMode::None;
    csm_cfg.side_effect = true;

    let mut strategy = CombinedNonPbrStrategy {
        prepass: DepthNormalPrepassPart::new(prepass_cfg).expect("prepass"),
        csm: CsmShadowPart::new(csm_cfg).expect("csm"),
        post: BloomTonemapPart::new(BloomTonemapConfig::with_bloom(1.0, 0.5, 1.0)).expect("post"),
        view_proj,
        include_dead_pass: true,
    };

    let mut input = StrategyFrameInput::new(width, height);
    input.camera = camera;

    let requests = PassCaptureRequestSet::new()
        .with_canvas("depth_normal_prepass", "prepass_depth")
        .with_canvas("depth_normal_prepass", "prepass_normal")
        .with_canvas("csm_shadow_cascade_0", "csm_shadow_depth_cascade_0")
        .with_canvas("post_bloom_extract", "post_bloom_bright")
        .with_primary("post_tonemap");

    // 连续执行两帧完全相同输入，验证确定性诊断快照与抓图摘要哈希逐位一致。
    let report_a = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("frame A must succeed");
    let report_b = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("frame B must succeed");

    assert_eq!(report_a.captures.len(), 5);
    assert!(
        report_a.diagnostics.eq_deterministic(&report_b.diagnostics),
        "RenderDiagnosticsSnapshot must be deterministic across identical frames"
    );
    assert_eq!(
        report_a.deterministic_summary(),
        report_b.deterministic_summary(),
        "CapturedFrameSummary (including FNV-1a hashes) must be deterministic across identical frames"
    );
    assert!(
        report_a.diagnostics.culled_pass_count >= 1
            && report_a
                .diagnostics
                .passes
                .iter()
                .any(|p| p.name == "dead_unused_pass" && p.status == RenderPassStatus::Culled),
        "dead_unused_pass should be culled and reported in diagnostics"
    );

    // 验证中间 Pass 抓图可导出标准 PPM P6 二进制流供 Agent 视觉调试消费。
    let normal_cap = report_a
        .find_capture("depth_normal_prepass", Some("prepass_normal"))
        .expect("normal capture");
    let ppm = normal_cap.encode_ppm_p6();
    let expected_header = format!("P6\n{width} {height}\n255\n");
    assert!(ppm.starts_with(expected_header.as_bytes()));
    assert_eq!(
        ppm.len(),
        expected_header.len() + (width * height * 3) as usize
    );

    // Fail-Fast 1：抓取不存在的 Pass 名称
    let bad_pass = PassCaptureRequestSet::new().with_primary("non_existent_pass");
    let err = inspector
        .capture_strategy(&mut strategy, &input, &bad_pass)
        .expect_err("unknown pass capture must fail fast");
    assert!(matches!(err, RenderError::InvalidInput(_)));

    // Fail-Fast 2：抓取被 RenderGraph 剔除的死 Pass
    let culled_pass = PassCaptureRequestSet::new().with_primary("dead_unused_pass");
    let err = inspector
        .capture_strategy(&mut strategy, &input, &culled_pass)
        .expect_err("culled pass capture must fail fast");
    assert!(matches!(err, RenderError::InvalidInput(_)));

    // Fail-Fast 3：抓取该 Pass 未写入的画布名
    let unwritten_canvas =
        PassCaptureRequestSet::new().with_canvas("depth_normal_prepass", "output_color");
    let err = inspector
        .capture_strategy(&mut strategy, &input, &unwritten_canvas)
        .expect_err("unwritten canvas capture must fail fast");
    assert!(matches!(err, RenderError::InvalidInput(_)));

    // Fail-Fast 4：抓取越界的 array_layer
    let bad_layer =
        PassCaptureRequestSet::new().with_canvas_layer("depth_normal_prepass", "prepass_normal", 1);
    let err = inspector
        .capture_strategy(&mut strategy, &input, &bad_layer)
        .expect_err("out-of-bounds array_layer capture must fail fast");
    assert!(matches!(err, RenderError::InvalidInput(_)));
}
