//! 独立 Mesa Lavapipe 无头 CSM 级联阴影回归测试（Issue #198）。
//!
//! 覆盖验收项：
//! 1. 1..=4 级联深度 Pass 在 Lavapipe 下稳定渲染，验证近/远级联深度覆盖与确定性摘要哈希；
//! 2. 结合 [`CsmShadowUniform`] 投影与 3x3/5x5 PCF 阴影深度对比，验证遮挡区（阴影）与未遮挡区（受光）的显著对比；
//! 3. 验证 `unbound/csm_shadow.slang` 画风中立且 Compute 友好（严禁 `ddx`/`ddy`/`fwidth`/隐式 `Sample`），
//!    并在环境存在 `slangc` 时实机编译 Fragment（PBR/Toon）与 Compute（R5 体积雾/动态 GI）消费者以及
//!    `shadow.vert.slang` / `shadow_skinned.vert.slang` 的 `main` 与 `main_csm` 入口。

use std::fs;
use std::path::PathBuf;

use glam::{Mat4, Vec3, Vec4};
use unbound_3d_core::{
    CameraProjection, CameraState, CullMode, MaterialHandle, PbrVertex, RenderLayerMask,
};
use unbound_3d_pipelines::passes::csm_shadow::{
    CsmCasterBounds, CsmPcfKernel, CsmShadowConfig, CsmShadowOutputs, CsmShadowPart,
    CsmShadowUniform, compute_csm_atlas_tiles,
};
use unbound_3d_pipelines::{IntermediateCaptureInspector, PassCaptureRequestSet};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasLifetime, CanvasUsage, ColorAttachmentDesc,
    LoadOp, MeshId, OutputColorContract, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, RenderResult, RenderStrategy, RenderableInstanceEntry, ShaderStage,
    SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain, StoreOp, StrategyFrameInput,
    StrategyFramePlan, builtin_slang_module_root,
};

/// 构造位于水平面 `y = height`、边长 `2 * half_extent` 的水平正方形网格（法线 `+Y`）。
fn horizontal_quad(half_extent: f32, y_height: f32, z_center: f32) -> (Vec<PbrVertex>, Vec<u32>) {
    let normal = [0.0, 1.0, 0.0];
    let tangent = [1.0, 0.0, 0.0, 1.0];
    let vertices = vec![
        PbrVertex {
            position: [-half_extent, y_height, z_center - half_extent],
            normal,
            uv0: [0.0, 0.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [half_extent, y_height, z_center - half_extent],
            normal,
            uv0: [1.0, 0.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [half_extent, y_height, z_center + half_extent],
            normal,
            uv0: [1.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
        PbrVertex {
            position: [-half_extent, y_height, z_center + half_extent],
            normal,
            uv0: [0.0, 1.0],
            tangent,
            color: [1.0, 1.0, 1.0],
            pad: 0.0,
        },
    ];
    let indices = vec![0, 2, 1, 0, 3, 2];
    (vertices, indices)
}

/// 合并两个网格以便通过单实例渲染包含近处与远处遮挡体的测试场景。
fn merge_meshes(
    a: (Vec<PbrVertex>, Vec<u32>),
    b: (Vec<PbrVertex>, Vec<u32>),
) -> (Vec<PbrVertex>, Vec<u32>) {
    let (mut verts, mut indices) = a;
    let base = verts.len() as u32;
    verts.extend(b.0);
    indices.extend(b.1.into_iter().map(|i| i + base));
    (verts, indices)
}

/// 最小非 PBR 独立 CSM 渲染策略，在构建帧计划时记录最近一次 [`CsmShadowOutputs`]。
struct StandaloneCsmStrategy {
    part: CsmShadowPart,
    last_outputs: Option<CsmShadowOutputs>,
}

impl RenderStrategy for StandaloneCsmStrategy {
    fn name(&self) -> &'static str {
        "standalone_csm_shadow_regression"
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
        let aspect = (input.viewport_width.max(1) as f32) / (input.viewport_height.max(1) as f32);
        let outputs = self.part.attach_with_aspect(
            &mut plan,
            &input.camera,
            aspect,
            Mat4::IDENTITY.to_cols_array_2d(),
        )?;
        self.last_outputs = Some(outputs);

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
            capture_output: true,
            commands: Vec::new(),
        });
        plan.validate()?;
        Ok(plan)
    }
}

/// 在 CPU 侧复现 `unbound.csm_shadow::csm_sample_cascade_pcf_array` 采样数学，
/// 直接校验 Lavapipe 抓回的 `D32Float` 深度缓冲中的遮挡与受光对比。
fn evaluate_csm_pcf_on_captured_depth(
    ubo: &CsmShadowUniform,
    cascade_idx: usize,
    depth_samples: &[f32],
    resolution: u32,
    world_pos: Vec3,
    world_normal: Vec3,
    ndotl: f32,
) -> f32 {
    let normal_bias = ubo.bias_params[2].max(0.0);
    let texel_world = ubo.cascade_texel_sizes[cascade_idx].max(1e-4);
    let slope_scale = 0.25 + 0.75 * (1.0 - ndotl.clamp(0.0, 1.0));
    let biased_pos =
        world_pos + world_normal.normalize_or(Vec3::Y) * (normal_bias * texel_world * slope_scale);

    let vp = Mat4::from_cols_array_2d(&ubo.light_view_proj[cascade_idx]);
    let clip = vp * Vec4::new(biased_pos.x, biased_pos.y, biased_pos.z, 1.0);
    let inv_w = if clip.w.abs() > 1e-6 {
        1.0 / clip.w
    } else {
        1.0
    };
    let ndc = Vec3::new(clip.x * inv_w, clip.y * inv_w, clip.z * inv_w);
    let uv = [ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5];
    if uv[0] < 0.0 || uv[0] > 1.0 || uv[1] < 0.0 || uv[1] > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0 {
        return 1.0;
    }

    let depth_bias =
        ubo.bias_params[0].max(0.0) + ubo.bias_params[1].max(0.0) * (1.0 - ndotl.clamp(0.0, 1.0));
    let compare_depth = ndc.z - depth_bias;
    let mode = (ubo.filter_params[3] + 0.5) as u32;
    let half_w: i32 = match mode {
        0 => 0,
        1 => 1,
        _ => 2,
    };
    let step_uv = ubo.filter_params[0].max(0.0) * ubo.filter_params[1].max(0.0);
    let res_f = resolution as f32;
    let max_idx = (resolution - 1) as i32;

    let mut lit = 0.0_f32;
    let mut total = 0.0_f32;
    for dy in -half_w..=half_w {
        for dx in -half_w..=half_w {
            let su = (uv[0] + (dx as f32) * step_uv).clamp(0.0, 1.0);
            let sv = (uv[1] + (dy as f32) * step_uv).clamp(0.0, 1.0);
            let px = ((su * res_f).floor() as i32).clamp(0, max_idx) as u32;
            let py = ((sv * res_f).floor() as i32).clamp(0, max_idx) as u32;
            let map_depth = depth_samples[(py * resolution + px) as usize];
            if compare_depth <= map_depth {
                lit += 1.0;
            }
            total += 1.0;
        }
    }
    lit / total.max(1.0)
}

#[test]
fn csm_multi_cascade_lavapipe_renders_near_and_far_depth_and_occlusion_contrast() {
    let mut inspector = IntermediateCaptureInspector::new()
        .expect("Mesa Lavapipe headless inspector must initialize");

    // 构造双层场景：近处遮挡顶板（z = -4, y = 4）与远处遮挡顶板（z = -24, y = 4），
    // 方向光垂直向下（[0, -1, 0]），验证近/远级联深度覆盖以及阴影遮挡区 vs 受光区对比。
    let near_occluder = horizontal_quad(2.0, 4.0, -4.0);
    let far_occluder = horizontal_quad(4.0, 4.0, -24.0);
    let (vertices, indices) = merge_meshes(near_occluder, far_occluder);

    inspector
        .upload_mesh(MeshId(101), &vertices, &indices)
        .expect("upload csm occluder mesh");
    inspector.set_instances(vec![RenderableInstanceEntry {
        instance_id: 101,
        mesh_id: MeshId(101),
        layer_mask: RenderLayerMask::DEFAULT,
        material: MaterialHandle::default(),
        visible: true,
        buffer_slot: 0,
    }]);

    let resolution = 128_u32;
    let mut cfg = CsmShadowConfig::standard([0.0, -1.0, 0.0], RenderLayerMask::DEFAULT);
    cfg.cascade_count = 4;
    cfg.resolution = resolution;
    cfg.near_plane = 0.5;
    cfg.far_plane = 48.0;
    cfg.split_lambda = 0.65;
    cfg.cull_mode = CullMode::None;
    cfg.side_effect = true;
    cfg.pcf_kernel = CsmPcfKernel::Pcf3x3;
    cfg.pcf_radius_texels = 1.0;
    cfg.depth_bias = 0.0005;
    cfg.slope_bias = 0.001;
    cfg.normal_bias = 0.25;
    cfg.cascade_blend_fraction = 0.1;

    let part = CsmShadowPart::new(cfg).expect("valid 4-cascade csm config");
    let mut strategy = StandaloneCsmStrategy {
        part,
        last_outputs: None,
    };

    let mut input = StrategyFrameInput::new(128, 128);
    input.camera = CameraState {
        position: [0.0, 2.0, 0.0],
        target: [0.0, 2.0, -10.0],
        up: [0.0, 1.0, 0.0],
        near: 0.5,
        far: 48.0,
        projection: CameraProjection::Perspective {
            fov_y_rad: 60.0_f32.to_radians(),
        },
    };

    let requests = PassCaptureRequestSet::new()
        .with_canvas("csm_shadow_cascade_0", "csm_shadow_depth_cascade_0")
        .with_canvas("csm_shadow_cascade_1", "csm_shadow_depth_cascade_1")
        .with_canvas("csm_shadow_cascade_2", "csm_shadow_depth_cascade_2")
        .with_canvas("csm_shadow_cascade_3", "csm_shadow_depth_cascade_3");

    let report_a = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute 4-cascade csm strategy frame A");
    let report_b = inspector
        .capture_strategy(&mut strategy, &input, &requests)
        .expect("execute 4-cascade csm strategy frame B");

    // 连续两帧确定性校验。
    assert_eq!(
        report_a.deterministic_summary(),
        report_b.deterministic_summary(),
        "4-cascade CSM captures must be bit-identical across identical frames"
    );

    let outputs = strategy
        .last_outputs
        .as_ref()
        .expect("strategy must record csm outputs");
    assert_eq!(outputs.cascade_plan.cascades.len(), 4);
    assert_eq!(outputs.shadow_canvases.len(), 4);

    // 验证近级联（cascade 0）与远级联（cascade 2/3）均写入有效深度像素。
    let c0_cap = report_a
        .find_capture("csm_shadow_cascade_0", Some("csm_shadow_depth_cascade_0"))
        .expect("cascade 0 capture");
    let c0_depths = c0_cap.as_f32_samples().expect("cascade 0 f32 depth");
    let c0_written = c0_depths.iter().filter(|&&d| d < 0.999).count();
    assert!(
        c0_written > 0,
        "near cascade 0 must capture near occluder depth"
    );

    let far_written_total: usize = (1..4)
        .map(|idx| {
            let pass = format!("csm_shadow_cascade_{idx}");
            let canvas = format!("csm_shadow_depth_cascade_{idx}");
            let cap = report_a
                .find_capture(&pass, Some(&canvas))
                .expect("far cascade capture");
            cap.as_f32_samples()
                .expect("far cascade f32 depth")
                .iter()
                .filter(|&&d| d < 0.999)
                .count()
        })
        .sum();
    assert!(
        far_written_total > 0,
        "far cascades (1..3) must capture distant occluder depth"
    );

    // 验证近级联阴影遮挡对比：
    // - (0, 0, -4) 位于近处遮挡顶板 (y=4) 正下方 -> 应处于阴影区（visibility < 0.2）；
    // - (3.5, 0, -4) 位于遮挡顶板外侧 -> 应完全受光（visibility > 0.8）。
    let ubo = &outputs.shadow_uniform;
    let vis_shadowed = evaluate_csm_pcf_on_captured_depth(
        ubo,
        0,
        &c0_depths,
        resolution,
        Vec3::new(0.0, 0.0, -4.0),
        Vec3::Y,
        1.0,
    );
    let vis_lit = evaluate_csm_pcf_on_captured_depth(
        ubo,
        0,
        &c0_depths,
        resolution,
        Vec3::new(3.5, 0.0, -4.0),
        Vec3::Y,
        1.0,
    );
    assert!(
        vis_shadowed < 0.2,
        "point directly under near occluder must be shadowed, got visibility={vis_shadowed}"
    );
    assert!(
        vis_lit > 0.8,
        "unoccluded point beside near occluder must be lit, got visibility={vis_lit}"
    );
    assert!(
        vis_lit - vis_shadowed > 0.7,
        "shadow contrast must be clear: lit={vis_lit}, shadowed={vis_shadowed}"
    );

    // 验证视锥剔除过滤与 2x2 Atlas 布局契约。
    let casters = [
        CsmCasterBounds {
            instance_id: 1,
            center: [0.0, 4.0, -4.0],
            radius: 2.0,
            layer_mask: RenderLayerMask::DEFAULT,
        },
        CsmCasterBounds {
            instance_id: 2,
            center: [0.0, 4.0, -24.0],
            radius: 4.0,
            layer_mask: RenderLayerMask::DEFAULT,
        },
        CsmCasterBounds {
            instance_id: 3,
            center: [400.0, 0.0, 400.0],
            radius: 1.0,
            layer_mask: RenderLayerMask::DEFAULT,
        },
    ];
    let culled = outputs
        .cascade_plan
        .cull_casters(&casters, RenderLayerMask::DEFAULT);
    assert!(culled[0].visible_instance_ids.contains(&1));
    assert!(!culled[0].visible_instance_ids.contains(&3));

    let atlas_tiles = compute_csm_atlas_tiles(4, resolution, true);
    assert_eq!(atlas_tiles.len(), 4);
    assert_eq!(
        atlas_tiles[3].pixel_viewport,
        [resolution, resolution, resolution, resolution]
    );
}

#[test]
fn csm_slang_module_and_shadow_shaders_are_style_neutral_and_compute_friendly() {
    // 优先相对于当前 crate 定位 `unbound-3d-render/shaders/modules`，避免多 worktree 共享
    // `CARGO_TARGET_DIR` 时 `builtin_slang_module_root()` 缓存的 `CARGO_MANIFEST_DIR` 指向旧目录。
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_module_root = manifest_dir
        .join("..")
        .join("unbound-3d-render")
        .join("shaders")
        .join("modules");
    let module_root = if workspace_module_root
        .join("unbound")
        .join("csm_shadow.slang")
        .is_file()
    {
        workspace_module_root
    } else {
        builtin_slang_module_root()
    };
    let csm_module_path = module_root.join("unbound").join("csm_shadow.slang");
    let csm_src =
        fs::read_to_string(&csm_module_path).expect("unbound/csm_shadow.slang must exist");

    // 1. 静态源码红线校验：画风中立（不绑定 PBR BRDF）且 Compute 友好（严禁隐式导数与隐式 LOD 采样）。
    for forbidden in [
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
            !csm_src.contains(forbidden),
            "unbound/csm_shadow.slang must not contain `{forbidden}` (compute-friendly & style-neutral contract)"
        );
    }
    assert!(csm_src.contains("SampleLevel("));
    assert!(csm_src.contains("csm_sample_visibility_array"));
    assert!(csm_src.contains("csm_sample_visibility_atlas"));

    // 2. 验证 shadow.vert.slang 与 shadow_skinned.vert.slang 同时提供向后兼容 `main` 与多级联 `main_csm`。
    let shadow_vert = manifest_dir.join("shaders").join("shadow.vert.slang");
    let shadow_skinned_vert = manifest_dir
        .join("shaders")
        .join("shadow_skinned.vert.slang");
    let shadow_vert_src = fs::read_to_string(&shadow_vert).expect("shadow.vert.slang");
    let shadow_skinned_src =
        fs::read_to_string(&shadow_skinned_vert).expect("shadow_skinned.vert.slang");
    assert!(shadow_vert_src.contains("VsOutput main("));
    assert!(shadow_vert_src.contains("VsOutput main_csm("));
    assert!(shadow_skinned_src.contains("VsOutput main("));
    assert!(shadow_skinned_src.contains("VsOutput main_csm("));

    // 3. 若环境存在 `slangc`，实机编译 Fragment（Toon/PBR 消费者）、Compute（R5 体积雾/GI 消费者）
    //    以及 shadow*.vert.slang 的 `main` / `main_csm` 入口并通过 `spirv-val`。
    let Ok(compiler) = SlangcToolchain::discover() else {
        return;
    };

    let tmp_dir =
        std::env::temp_dir().join(format!("unbound_3d_csm_slang_check_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp dir for slang compile test");

    // Fragment 消费者（模拟画风中立 Toon 着色器直接 import unbound.csm_shadow）
    let frag_path = tmp_dir.join("toon_csm_consumer.frag.slang");
    fs::write(
        &frag_path,
        r#"
import unbound.csm_shadow;

[[vk::binding(0, 0)]] ConstantBuffer<CsmShadowUniform> u_csm;
[[vk::binding(1, 0)]] Texture2DArray u_shadow_maps;
[[vk::binding(2, 0)]] SamplerState u_shadow_sampler;

[shader("fragment")]
float4 fs_main(
    [[vk::location(0)]] float3 world_pos : TEXCOORD0,
    [[vk::location(1)]] float3 world_normal : TEXCOORD1,
    [[vk::location(2)]] float view_depth : TEXCOORD2
) : SV_Target0 {
    float vis = csm_sample_visibility_array(
        u_csm, u_shadow_maps, u_shadow_sampler, world_pos, world_normal, 0.8, view_depth
    );
    float band = (vis > 0.5) ? 1.0 : 0.35;
    return float4(band, band, band, 1.0);
}
"#,
    )
    .expect("write toon frag consumer");

    let frag_art = compiler
        .compile_to_module(&SlangcCompileRequest {
            source_path: frag_path,
            entry_point: "fs_main".to_owned(),
            stage: ShaderStage::Fragment,
            include_dirs: vec![module_root.clone()],
            defines: Vec::new(),
            source_label: "toon_csm_consumer.frag".to_owned(),
            optimization: SlangOptimizationLevel::Maximal,
            validate_spirv: true,
        })
        .expect("fragment consumer importing unbound.csm_shadow must compile");
    assert!(!frag_art.module.spirv_words.is_empty());

    // Compute 消费者（模拟 R5 体积雾 / 动态 GI 在 Compute Shader 中直接采样 CSM）
    let comp_path = tmp_dir.join("volumetric_csm_consumer.comp.slang");
    fs::write(
        &comp_path,
        r#"
import unbound.csm_shadow;

[[vk::binding(0, 0)]] ConstantBuffer<CsmShadowUniform> u_csm;
[[vk::binding(1, 0)]] Texture2D u_shadow_atlas;
[[vk::binding(2, 0)]] SamplerState u_shadow_sampler;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> u_out_vis;

[shader("compute")]
[numthreads(8, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    float3 world_pos = float3(float(tid.x) * 0.5, 1.0, -5.0);
    float vis = csm_sample_visibility_atlas(
        u_csm, u_shadow_atlas, u_shadow_sampler, world_pos, float3(0.0, 1.0, 0.0), 0.7, 5.0
    );
    u_out_vis[tid.x] = vis;
}
"#,
    )
    .expect("write compute consumer");

    let comp_art = compiler
        .compile_to_module(&SlangcCompileRequest {
            source_path: comp_path,
            entry_point: "cs_main".to_owned(),
            stage: ShaderStage::Compute,
            include_dirs: vec![module_root.clone()],
            defines: Vec::new(),
            source_label: "volumetric_csm_consumer.comp".to_owned(),
            optimization: SlangOptimizationLevel::Maximal,
            validate_spirv: true,
        })
        .expect("compute consumer importing unbound.csm_shadow must compile without ddx/ddy");
    assert!(!comp_art.module.spirv_words.is_empty());

    // 验证 shadow.vert.slang 与 shadow_skinned.vert.slang 的 main / main_csm 四个入口全部编译通过。
    for (path, label) in [
        (shadow_vert, "shadow.vert"),
        (shadow_skinned_vert, "shadow_skinned.vert"),
    ] {
        for entry in ["main", "main_csm"] {
            let art = compiler
                .compile_to_module(&SlangcCompileRequest {
                    source_path: path.clone(),
                    entry_point: entry.to_owned(),
                    stage: ShaderStage::Vertex,
                    include_dirs: vec![module_root.clone()],
                    defines: Vec::new(),
                    source_label: format!("{label}::{entry}"),
                    optimization: SlangOptimizationLevel::Maximal,
                    validate_spirv: true,
                })
                .unwrap_or_else(|err| panic!("{label}::{entry} failed to compile: {err}"));
            assert!(!art.module.spirv_words.is_empty());
        }
    }

    let _ = fs::remove_dir_all(&tmp_dir);
}
