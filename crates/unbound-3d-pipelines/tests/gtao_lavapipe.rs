//! Mesa Lavapipe 无头端到端量化回归测试：验证画风中立 GTAO Compute Pass 与降噪模块（Issue #218）。
//!
//! 全程仅依赖 `unbound-3d-core`、`unbound-3d-render` 公开 API 与 `unbound-3d-pipelines`，
//! 零 `ash` 依赖、零 PBR 硬编码，在 Lavapipe 上定量验证：
//! 1. 凹角/接触面遮蔽显著压暗，开放平坦面保持高亮度，天空/无有效深度像素恒回退 `1.0` 且 0 NaN/Inf；
//! 2. `half_res` / `full_res`、`bilateral_blur_enabled`、`enabled = false` 与 64 位 `RenderLayerMask` 按层生效；
//! 3. 外部非 PBR 策略可独立挂载 `DepthNormalPrepassPart` + `GtaoPart` 并抓图；
//! 4. `unbound/gtao.slang` 无 `[[vk::binding]]`、画风中立、Compute 友好，在有 `slangc` 环境下全量编译通过 `spirv-val`。

use std::fs;
use std::path::PathBuf;

use glam::Mat4;
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, GtaoConfig, MaterialHandle, PbrVertex, RenderLayerMask,
};
use unbound_3d_pipelines::{
    DepthNormalPrepassConfig, DepthNormalPrepassPart, GtaoCameraParams, GtaoPart, GtaoPassConfig,
    IntermediateCaptureInspector, PassCaptureRequestSet,
};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, LoadOp, MeshId, OutputColorContract, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, RenderResult, RenderStrategy, RenderableInstanceEntry,
    ShaderStage, SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain, StoreOp,
    StrategyFrameInput, StrategyFramePlan, builtin_slang_module_root,
    math::{camera_view_and_proj, viewport_aspect},
};

/// 构造单个双面可见的轴对齐矩形面片（用于拼装凹角房间与平坦对照墙面）。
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
    let vertices = vec![
        make_v(p0, [0.0, 0.0]),
        make_v(p1, [1.0, 0.0]),
        make_v(p2, [1.0, 1.0]),
        make_v(p3, [0.0, 1.0]),
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    (vertices, indices)
}

/// 拼装包含 90 度凹角（左侧垂直折墙 + 底板接触缝）与右侧开放平坦墙面的测试网格。
fn build_concave_corner_and_flat_wall_mesh() -> (Vec<PbrVertex>, Vec<u32>) {
    let mut all_verts = Vec::new();
    let mut all_indices = Vec::new();

    let mut push_quad = |quad: (Vec<PbrVertex>, Vec<u32>)| {
        let base = all_verts.len() as u32;
        all_verts.extend(quad.0);
        all_indices.extend(quad.1.into_iter().map(|i| i + base));
    };

    // 后墙（+Z）
    push_quad(build_quad(
        [-1.4, -0.45, 0.0],
        [1.4, -0.45, 0.0],
        [1.4, 0.45, 0.0],
        [-1.4, 0.45, 0.0],
        [0.0, 0.0, 1.0],
    ));

    // 左侧垂直凸出墙（+X），在 x = -0.35, z = 0.0 形成 90° 内凹角
    push_quad(build_quad(
        [-0.35, -0.45, 1.0],
        [-0.35, -0.45, 0.0],
        [-0.35, 0.45, 0.0],
        [-0.35, 0.45, 1.0],
        [1.0, 0.0, 0.0],
    ));

    // 底板（+Y），在 y = -0.45, z = 0.0 与左墙交汇形成三面凹角
    push_quad(build_quad(
        [-0.35, -0.45, 1.0],
        [0.35, -0.45, 1.0],
        [0.35, -0.45, 0.0],
        [-0.35, -0.45, 0.0],
        [0.0, 1.0, 0.0],
    ));

    (all_verts, all_indices)
}

fn test_camera() -> CameraState {
    CameraState {
        position: [0.0, 0.12, 2.35],
        target: [0.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        near: 0.1,
        far: 30.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 55.0_f32.to_radians(),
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

/// 外部非 PBR 自定义策略：仅装配 `DepthNormalPrepassPart` + `GtaoPart`（零 PBR 耦合）。
struct StandaloneGtaoStrategy {
    prepass: DepthNormalPrepassPart,
    gtao: GtaoPart,
    camera: CameraState,
    active_layers: RenderLayerMask,
    last_active: bool,
    last_dispatch_extent: (u32, u32),
    last_has_blur: bool,
}

impl RenderStrategy for StandaloneGtaoStrategy {
    fn name(&self) -> &'static str {
        "test_non_pbr_standalone_gtao"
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
        let (_view, view_proj) = camera_view_and_proj(&self.camera, aspect);
        let prepass_out =
            self.prepass
                .attach(&mut plan, view_proj, Mat4::IDENTITY.to_cols_array_2d())?;

        let gtao_cam = GtaoCameraParams::from_camera_state(
            &self.camera,
            input.viewport_width,
            input.viewport_height,
        );
        let gtao_out = self.gtao.attach(
            &mut plan,
            prepass_out.depth_canvas,
            prepass_out.normal_canvas,
            &gtao_cam,
            input.viewport_width,
            input.viewport_height,
            self.active_layers,
        )?;
        self.last_active = gtao_out.active;
        self.last_dispatch_extent = gtao_out.dispatch_extent;
        self.last_has_blur = gtao_out.blur_pass_name.is_some();

        append_clear_output_pass(&mut plan, [0.1, 0.1, 0.1, 1.0]);
        plan.validate()?;
        Ok(plan)
    }
}

/// 计算 R8Unorm 抓图（1 字节/像素）在归一化矩形区域 `[u0, u1] x [v0, v1]` 内的平均 AO 值（`[0.0, 1.0]`）。
fn region_mean_ao_r8(
    r8: &[u8],
    width: u32,
    height: u32,
    u0: f32,
    u1: f32,
    v0: f32,
    v1: f32,
) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    for y in 0..height {
        let v = (y as f32 + 0.5) / height as f32;
        if v < v0 || v > v1 {
            continue;
        }
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            if u < u0 || u > u1 {
                continue;
            }
            let idx = (y * width + x) as usize;
            sum += f64::from(r8[idx]) / 255.0;
            count += 1;
        }
    }
    assert!(
        count > 0,
        "region [{u0}, {u1}] x [{v0}, {v1}] must contain at least one pixel"
    );
    (sum / count as f64) as f32
}

#[test]
fn gtao_lavapipe_darkens_concave_corner_preserves_flat_and_sky() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("create headless Lavapipe inspector");
    let (verts, indices) = build_concave_corner_and_flat_wall_mesh();
    inspector
        .upload_mesh(MeshId(1), &verts, &indices)
        .expect("upload concave corner mesh");
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 1,
        mesh_id: MeshId(1),
        layer_mask: RenderLayerMask::DEFAULT,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);

    let mut prepass_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    prepass_cfg.cull_mode = CullMode::None;
    prepass_cfg.side_effect = true;
    let prepass = DepthNormalPrepassPart::new(prepass_cfg).expect("valid prepass");

    let mut gtao_pass_cfg = GtaoPassConfig::standard(GtaoConfig {
        enabled: true,
        layer_mask: RenderLayerMask::DEFAULT,
        half_res: false,
        radius: 0.75,
        slice_count: 4,
        steps_per_slice: 4,
        falloff: 0.65,
        intensity: 1.4,
        bilateral_blur_enabled: true,
    });
    gtao_pass_cfg.side_effect = true;
    let gtao = GtaoPart::new(gtao_pass_cfg).expect("valid gtao");

    let camera = test_camera();
    let mut strategy = StandaloneGtaoStrategy {
        prepass,
        gtao,
        camera,
        active_layers: RenderLayerMask::DEFAULT,
        last_active: false,
        last_dispatch_extent: (0, 0),
        last_has_blur: false,
    };

    let mut input = StrategyFrameInput::new(160, 120);
    input.camera = camera;
    let requests = PassCaptureRequestSet::new().with_canvas("gtao_bilateral_blur", "gtao_ao");
    let report = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute GTAO full-res + bilateral blur on Lavapipe");

    assert!(strategy.last_active);
    assert!(strategy.last_has_blur);
    assert_eq!(strategy.last_dispatch_extent, (160, 120));

    let ao_capture = report
        .find_capture("gtao_bilateral_blur", Some("gtao_ao"))
        .expect("gtao_ao capture must be present");
    assert_eq!(ao_capture.format, CanvasFormat::R8Unorm);
    assert_eq!(ao_capture.width, 160);
    assert_eq!(ao_capture.height, 120);
    assert_eq!(ao_capture.raw_bytes.len(), (160 * 120) as usize);

    // 1. 顶部无几何体的天空背景带（Reverse-Z depth == 0.0）必须恒回退 1.0（>= 0.99）。
    let sky_ao = region_mean_ao_r8(
        &ao_capture.raw_bytes,
        ao_capture.width,
        ao_capture.height,
        0.10,
        0.90,
        0.01,
        0.08,
    );
    assert!(
        sky_ao >= 0.99,
        "sky/empty depth pixels must fall back to 1.0, got {sky_ao:.4}"
    );

    // 2. 右侧开放平坦墙面保持高亮度（无虚假自遮蔽）。
    let flat_ao = region_mean_ao_r8(
        &ao_capture.raw_bytes,
        ao_capture.width,
        ao_capture.height,
        0.70,
        0.88,
        0.35,
        0.60,
    );
    assert!(
        flat_ao >= 0.85,
        "open flat wall must remain bright (>= 0.85), got {flat_ao:.4}"
    );

    // 3. 左侧 90° 内凹角接触带显著压暗，低于开放平坦面。
    let corner_ao = region_mean_ao_r8(
        &ao_capture.raw_bytes,
        ao_capture.width,
        ao_capture.height,
        0.36,
        0.44,
        0.35,
        0.65,
    );
    eprintln!("GTAO Lavapipe metrics: sky={sky_ao:.4}, flat={flat_ao:.4}, corner={corner_ao:.4}");
    assert!(
        corner_ao < flat_ao - 0.12 && corner_ao < 0.78,
        "concave corner AO ({corner_ao:.4}) must be significantly darker than open flat wall ({flat_ao:.4})"
    );
}

#[test]
fn gtao_lavapipe_supports_half_res_blur_toggle_layer_mask_and_empty_depth_fallback() {
    let mut inspector =
        IntermediateCaptureInspector::new().expect("create headless Lavapipe inspector");
    let (verts, indices) = build_concave_corner_and_flat_wall_mesh();
    inspector
        .upload_mesh(MeshId(1), &verts, &indices)
        .expect("upload mesh");

    let mut prepass_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
    prepass_cfg.cull_mode = CullMode::None;
    prepass_cfg.side_effect = true;

    // 1. 无几何体（全空深度）-> 半分辨率无降噪模式输出全屏 1.0（255）。
    inspector.set_instances(Vec::new());
    let mut gtao_cfg_half = GtaoPassConfig::standard(GtaoConfig {
        enabled: true,
        layer_mask: RenderLayerMask::DEFAULT,
        half_res: true,
        bilateral_blur_enabled: false,
        ..GtaoConfig::default()
    });
    gtao_cfg_half.side_effect = true;
    let camera = test_camera();
    let mut strategy = StandaloneGtaoStrategy {
        prepass: DepthNormalPrepassPart::new(prepass_cfg).expect("prepass"),
        gtao: GtaoPart::new(gtao_cfg_half).expect("gtao half"),
        camera,
        active_layers: RenderLayerMask::DEFAULT,
        last_active: false,
        last_dispatch_extent: (0, 0),
        last_has_blur: false,
    };

    let mut input = StrategyFrameInput::new(160, 120);
    input.camera = camera;
    let req_compute_only = PassCaptureRequestSet::new().with_canvas("gtao_compute", "gtao_ao");
    let empty_report = inspector
        .capture_strategy(&mut strategy, &input, &req_compute_only)
        .expect("execute half-res GTAO on empty scene");
    assert!(strategy.last_active);
    assert!(!strategy.last_has_blur);
    assert_eq!(strategy.last_dispatch_extent, (80, 60));
    let empty_cap = empty_report
        .find_capture("gtao_compute", Some("gtao_ao"))
        .expect("capture gtao_ao from gtao_compute");
    assert_eq!(empty_cap.format, CanvasFormat::R8Unorm);
    assert_eq!(empty_cap.width, 80);
    assert_eq!(empty_cap.height, 60);
    assert!(
        empty_cap.raw_bytes.iter().all(|&b| b == 255),
        "empty depth scene must output 1.0 (255) for all pixels"
    );

    // 2. 运行时关闭 enabled = false -> 零 GTAO 分配且帧正常完成。
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 1,
        mesh_id: MeshId(1),
        layer_mask: RenderLayerMask::DEFAULT,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);
    strategy
        .gtao
        .set_gtao_config(GtaoConfig {
            enabled: false,
            ..GtaoConfig::default()
        })
        .expect("disable gtao at runtime");
    let _off_report = inspector
        .capture_strategy(&mut strategy, &input, &PassCaptureRequestSet::new())
        .expect("execute frame with GTAO disabled");
    assert!(!strategy.last_active);
    assert_eq!(strategy.last_dispatch_extent, (0, 0));

    // 3. RenderLayerMask 按层过滤：仅对 layer(3) 启用，对 DEFAULT 层自动旁路；切到 layer(3) 时生效。
    strategy
        .gtao
        .set_gtao_config(GtaoConfig {
            enabled: true,
            layer_mask: RenderLayerMask::layer(3),
            half_res: true,
            bilateral_blur_enabled: true,
            ..GtaoConfig::default()
        })
        .expect("set layer 3 mask");
    strategy.active_layers = RenderLayerMask::DEFAULT;
    let _skip_report = inspector
        .capture_strategy(&mut strategy, &input, &PassCaptureRequestSet::new())
        .expect("execute frame with disjoint layer mask");
    assert!(!strategy.last_active);

    strategy.active_layers = RenderLayerMask::layer(3);
    let req_blur = PassCaptureRequestSet::new().with_canvas("gtao_bilateral_blur", "gtao_ao");
    let layer_report = inspector
        .capture_strategy(&mut strategy, &input, &req_blur)
        .expect("execute frame with matching layer mask");
    assert!(strategy.last_active);
    assert!(strategy.last_has_blur);
    let cap = layer_report
        .find_capture("gtao_bilateral_blur", Some("gtao_ao"))
        .expect("capture gtao_ao on matching layer");
    assert_eq!((cap.width, cap.height), (80, 60));
}

#[test]
fn gtao_slang_module_is_style_neutral_binding_free_and_compiles() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_module_root = manifest_dir
        .join("..")
        .join("unbound-3d-render")
        .join("shaders")
        .join("modules");
    let module_root = if workspace_module_root
        .join("unbound")
        .join("gtao.slang")
        .is_file()
    {
        workspace_module_root
    } else {
        builtin_slang_module_root()
    };

    let gtao_module_path = module_root.join("unbound").join("gtao.slang");
    let gtao_src = fs::read_to_string(&gtao_module_path).expect("unbound/gtao.slang must exist");

    // 1. 静态红线：零 `[[vk::binding]]`、画风中立（零 PBR BRDF）、Compute 友好（零隐式导数与隐式 LOD 采样）。
    for forbidden in [
        "[[vk::binding",
        "ddx(",
        "ddy(",
        "fwidth(",
        ".Sample(",
        ".SampleCmp(",
        "distribution_ggx",
        "fresnel_schlick",
        "MaterialUniform",
    ] {
        assert!(
            !gtao_src.contains(forbidden),
            "unbound/gtao.slang must not contain `{forbidden}`"
        );
    }

    for required in [
        "module gtao;",
        "SampleLevel(",
        "sample_screen_ao(",
        "sample_screen_ao_weighted(",
        "gtao_apply_ambient_occlusion(",
        "gtao_multi_bounce_ao(",
        "gtao_apply_stylized_ao(",
        "gtao_sanitize_ao(",
        "gtao_integrate_arc(",
    ] {
        assert!(
            gtao_src.contains(required),
            "unbound/gtao.slang missing required symbol `{required}`"
        );
    }

    // 2. 验证 GTAO Compute 源码文件存在且显式 import `unbound.gtao`。
    let gtao_comp_path = manifest_dir.join("shaders").join("gtao.comp.slang");
    let gtao_blur_path = manifest_dir
        .join("shaders")
        .join("gtao_bilateral_blur.comp.slang");
    let comp_src = fs::read_to_string(&gtao_comp_path).expect("shaders/gtao.comp.slang must exist");
    let blur_src = fs::read_to_string(&gtao_blur_path)
        .expect("shaders/gtao_bilateral_blur.comp.slang must exist");
    assert!(comp_src.contains("import unbound.gtao;"));
    assert!(blur_src.contains("import unbound.gtao;"));

    // 3. 若环境存在 `slangc`，实机编译 Fragment 风格化消费者、Compute 消费者与两份 GTAO Compute 着色器并通过 `spirv-val`。
    let Ok(compiler) = SlangcToolchain::discover() else {
        return;
    };

    let tmp_dir = std::env::temp_dir().join(format!(
        "unbound_3d_gtao_slang_check_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp dir for gtao slang compile test");

    // 风格化 Fragment 消费者（非 PBR，独立决定绑定槽位）
    let toon_frag_path = tmp_dir.join("toon_gtao_consumer.frag.slang");
    fs::write(
        &toon_frag_path,
        r#"
import unbound.gtao;

[[vk::binding(0, 0)]] Texture2D u_ao_tex;
[[vk::binding(1, 0)]] SamplerState u_ao_sampler;

[shader("fragment")]
float4 fs_main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float ao = sample_screen_ao(u_ao_tex, u_ao_sampler, uv);
    float3 ambient = gtao_apply_stylized_ao(float3(0.4, 0.5, 0.6), float3(0.2, 0.15, 0.35), ao, 0.8);
    return float4(ambient, 1.0);
}
"#,
    )
    .expect("write toon frag consumer");

    let frag_art = compiler
        .compile_to_module(&SlangcCompileRequest {
            source_path: toon_frag_path,
            entry_point: "fs_main".to_owned(),
            stage: ShaderStage::Fragment,
            source_label: "toon_gtao_consumer.frag".to_owned(),
            include_dirs: vec![module_root.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv: true,
        })
        .expect("toon fragment consumer importing unbound.gtao must compile and pass spirv-val");
    assert!(!frag_art.module.spirv_words.is_empty());

    // 编译两份内置 GTAO Compute 着色器
    for (path, label) in [
        (gtao_comp_path, "gtao.comp"),
        (gtao_blur_path, "gtao_bilateral_blur.comp"),
    ] {
        let art = compiler
            .compile_to_module(&SlangcCompileRequest {
                source_path: path,
                entry_point: "main".to_owned(),
                stage: ShaderStage::Compute,
                source_label: label.to_owned(),
                include_dirs: vec![module_root.clone()],
                defines: Vec::new(),
                optimization: SlangOptimizationLevel::Default,
                validate_spirv: true,
            })
            .expect("GTAO compute shader must compile and pass spirv-val");
        assert_eq!(art.module.reflection.workgroup_size, [8, 8, 1]);
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}
