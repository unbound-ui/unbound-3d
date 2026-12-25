//! Wave-5 渲染层纯 CPU 无头确定性与内存布局集成测试。
//!
//! 覆盖：
//! 1. 全部公开 GPU Uniform / Push-Constant / 实例 / 顶点结构体的 std140/std430 对齐、偏移与零隐式填充校验；
//! 2. 浮点 `-0.0` 规范化与极端非有限（`NaN`/`±Inf`）、极大/极小数值下的零 panic 清洗与有限值输出；
//! 3. 零尺寸视口、非有限缩放系数、剪裁矩形与 MSAA 采样回退的确定性状态构造；
//! 4. 渲染批次/管线/透明子网格/辅助线框排序键与 Render Graph 在正序/反序/乱序输入下的逐比特一致；
//! 5. 完整纯 CPU 帧准备管线的双跑逐比特确定性校验（零 `HashMap`/`HashSet`/`Instant::now`/`SystemTime`，零 GPU 依赖）。

use std::collections::BTreeMap;
use std::mem::{align_of, offset_of, size_of};

use ash::vk;
use glam::{Mat4, Vec3};
use unbound_3d_core::{
    Aabb, AlphaMode, BoundsMode, CameraProjection, CameraState, CullMode, DebugShadingMode,
    EnvironmentSource, FrontFace, Frustum, LightingConfig, Mat3x4, MeshData, PbrMaterial,
    PbrVertex, RenderQualityTier, SkinVertex, Submesh,
};
use unbound_3d_pipelines::{
    FrameUniform, HelperLinesKey, MaterialUniform, PbrPipelineKey, PbrPipelineVariant,
    PbrPushConstants, RenderPassInput, TonemapPushConstants, build_main_viewport_and_scissor,
    build_standard_viewport_and_scissor, compute_light_view_proj, compute_shadow_normal_bias,
    f32_to_f16, resolve_hdr_extent, resolve_pbr_pipeline_key, sanitize_clear_color,
};
use unbound_3d_render::helpers::{append_aabb_wireframe, append_ground_grid};
use unbound_3d_render::math::{
    linearize_reverse_z_depth, look_at_rh, mul_mat4, normalize3, orthographic_rh_zo,
    orthographic_rh_zo_reverse_z, perspective_rh_zo, perspective_rh_zo_reverse_z,
};
use unbound_3d_render::{
    CullingDiagnostics, GpuInstanceData, GpuMesh, GroundGridConfig, InstanceSortKey, LineVertex,
    MeshId, PassExecutionStats, RenderGraphBuilder, ResourceState, SceneInstance, UpAxis,
    build_scene_bvh, compute_submesh_draw_order, cull_and_batch_view, look_at_rh_glam,
    orthographic_rh_zo_glam, resolve_msaa_sample_count, skin_vertex_input_descriptions,
    viewport_aspect,
};

const NEG_ZERO_BITS: u32 = (-0.0_f32).to_bits();

fn assert_all_f32_finite_and_no_neg_zero(bytes: &[u8], label: &str) {
    assert_eq!(
        bytes.len() % 4,
        0,
        "{label}: byte length {} must be 4-byte aligned",
        bytes.len()
    );
    for (idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let bits = u32::from_ne_bytes(*chunk);
        let val = f32::from_bits(bits);
        assert!(
            val.is_finite(),
            "{label}: f32 slot {idx} must be finite, got {val:?} (bits=0x{bits:08x})"
        );
        assert_ne!(
            bits, NEG_ZERO_BITS,
            "{label}: f32 slot {idx} must canonicalize -0.0 to +0.0"
        );
    }
}

fn assert_mat4_finite_and_no_neg_zero(m: [[f32; 4]; 4], label: &str) {
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&m), label);
}

#[test]
fn gpu_uniform_push_constant_and_vertex_layout_invariants() {
    // FrameUniform: 320 字节，16 字节 std140 倍数，无隐式填充。
    assert_eq!(size_of::<FrameUniform>(), 320);
    assert_eq!(size_of::<FrameUniform>() % 16, 0);
    assert_eq!(align_of::<FrameUniform>(), 4);
    assert_eq!(offset_of!(FrameUniform, view_proj), 0);
    assert_eq!(offset_of!(FrameUniform, view), 64);
    assert_eq!(offset_of!(FrameUniform, light_view_proj), 128);
    assert_eq!(offset_of!(FrameUniform, camera_pos_exposure), 192);
    assert_eq!(offset_of!(FrameUniform, light_dir_intensity), 208);
    assert_eq!(offset_of!(FrameUniform, light_color_env_intensity), 224);
    assert_eq!(offset_of!(FrameUniform, env_params), 240);
    assert_eq!(offset_of!(FrameUniform, shadow_params), 256);
    assert_eq!(offset_of!(FrameUniform, debug_params), 272);
    assert_eq!(offset_of!(FrameUniform, wireframe_color_opacity), 288);
    assert_eq!(offset_of!(FrameUniform, material_override_params), 304);

    // MaterialUniform: 80 字节，16 字节 std140 倍数，无隐式填充。
    assert_eq!(size_of::<MaterialUniform>(), 80);
    assert_eq!(size_of::<MaterialUniform>() % 16, 0);
    assert_eq!(align_of::<MaterialUniform>(), 4);
    assert_eq!(offset_of!(MaterialUniform, base_color), 0);
    assert_eq!(offset_of!(MaterialUniform, emissive_strength), 16);
    assert_eq!(offset_of!(MaterialUniform, pbr_params), 32);
    assert_eq!(offset_of!(MaterialUniform, alpha_flags), 48);
    assert_eq!(offset_of!(MaterialUniform, extra_flags), 64);

    // GpuInstanceData: 96 字节，16 字节 std430 倍数，无隐式填充。
    assert_eq!(size_of::<GpuInstanceData>(), 96);
    assert_eq!(size_of::<GpuInstanceData>() % 16, 0);
    assert_eq!(align_of::<GpuInstanceData>(), 4);
    assert_eq!(offset_of!(GpuInstanceData, model_col0), 0);
    assert_eq!(offset_of!(GpuInstanceData, model_col1), 16);
    assert_eq!(offset_of!(GpuInstanceData, model_col2), 32);
    assert_eq!(offset_of!(GpuInstanceData, model_col3), 48);
    assert_eq!(offset_of!(GpuInstanceData, color_tint), 64);
    assert_eq!(offset_of!(GpuInstanceData, material_params), 80);

    // Push constants: 4 字节紧凑布局。
    assert_eq!(size_of::<PbrPushConstants>(), 4);
    assert_eq!(align_of::<PbrPushConstants>(), 4);
    assert_eq!(offset_of!(PbrPushConstants, debug_mode), 0);
    assert_eq!(size_of::<TonemapPushConstants>(), 4);
    assert_eq!(align_of::<TonemapPushConstants>(), 4);
    assert_eq!(offset_of!(TonemapPushConstants, exposure), 0);

    // 顶点与蒙皮矩阵缓冲结构布局。
    assert_eq!(size_of::<LineVertex>(), 28);
    assert_eq!(align_of::<LineVertex>(), 4);
    assert_eq!(offset_of!(LineVertex, position), 0);
    assert_eq!(offset_of!(LineVertex, color), 12);

    assert_eq!(size_of::<PbrVertex>(), 64);
    assert_eq!(size_of::<PbrVertex>() % 16, 0);
    assert_eq!(align_of::<PbrVertex>(), 4);

    assert_eq!(size_of::<SkinVertex>(), 24);
    assert_eq!(align_of::<SkinVertex>(), 4);
    assert_eq!(offset_of!(SkinVertex, joints), 0);
    assert_eq!(offset_of!(SkinVertex, weights), 8);

    assert_eq!(size_of::<Mat3x4>(), 48);
    assert_eq!(size_of::<Mat3x4>() % 16, 0);
    assert_eq!(align_of::<Mat3x4>(), 16);
    assert_eq!(offset_of!(Mat3x4, row0), 0);
    assert_eq!(offset_of!(Mat3x4, row1), 16);
    assert_eq!(offset_of!(Mat3x4, row2), 32);

    // Vulkan 顶点输入描述符步长与偏移校验。
    let (mesh_binding, mesh_attrs) = GpuMesh::vertex_input_descriptions();
    assert_eq!(mesh_binding.binding, 0);
    assert_eq!(mesh_binding.stride, size_of::<PbrVertex>() as u32);
    assert_eq!(mesh_attrs.len(), 5);

    let (pbr_inst_binding, pbr_inst_attrs) = GpuInstanceData::pbr_vertex_input_descriptions();
    assert_eq!(pbr_inst_binding.stride, size_of::<GpuInstanceData>() as u32);
    assert_eq!(pbr_inst_attrs.len(), 6);

    let (shadow_inst_binding, shadow_inst_attrs) =
        GpuInstanceData::shadow_vertex_input_descriptions();
    assert_eq!(
        shadow_inst_binding.stride,
        size_of::<GpuInstanceData>() as u32
    );
    assert_eq!(shadow_inst_attrs.len(), 4);

    let (skinned_inst_binding, skinned_inst_attrs) =
        GpuInstanceData::pbr_skinned_vertex_input_descriptions();
    assert_eq!(
        skinned_inst_binding.stride,
        size_of::<GpuInstanceData>() as u32
    );
    assert_eq!(skinned_inst_attrs.len(), 7);

    let (shadow_skinned_binding, shadow_skinned_attrs) =
        GpuInstanceData::shadow_skinned_vertex_input_descriptions();
    assert_eq!(
        shadow_skinned_binding.stride,
        size_of::<GpuInstanceData>() as u32
    );
    assert_eq!(shadow_skinned_attrs.len(), 5);

    let (skin_binding, skin_attrs) = skin_vertex_input_descriptions();
    assert_eq!(skin_binding.stride, size_of::<SkinVertex>() as u32);
    assert_eq!(skin_attrs[0].offset, offset_of!(SkinVertex, joints) as u32);
    assert_eq!(skin_attrs[1].offset, offset_of!(SkinVertex, weights) as u32);

    // Zeroed Pod 字节确定性校验。
    let zero_frame: FrameUniform = bytemuck::Zeroable::zeroed();
    assert!(bytemuck::bytes_of(&zero_frame).iter().all(|&b| b == 0));
    let zero_mat: MaterialUniform = bytemuck::Zeroable::zeroed();
    assert!(bytemuck::bytes_of(&zero_mat).iter().all(|&b| b == 0));
    let zero_inst: GpuInstanceData = bytemuck::Zeroable::zeroed();
    assert!(bytemuck::bytes_of(&zero_inst).iter().all(|&b| b == 0));
}

#[test]
fn non_finite_and_negative_zero_sanitization_never_panics() {
    // 1. FrameUniform：-0.0 与 +0.0 等价输入必须生成逐比特一致的字节流。
    let mut pos_input = RenderPassInput::new(640, 360);
    pos_input.camera.position = [0.0, 0.0, 3.0];
    pos_input.lighting.exposure = 0.0;
    pos_input.lighting.key_light_intensity = 0.0;
    pos_input.lighting.key_light_color = [0.0, 0.0, 0.0];
    pos_input.lighting.environment = EnvironmentSource::ProceduralStudio {
        intensity: 0.0,
        rotation_rad: 0.0,
    };
    pos_input.wireframe_color = [0.0, 0.0, 0.0, 0.0];
    pos_input.wireframe_opacity = 0.0;
    pos_input.roughness_override = Some(0.04);
    pos_input.metallic_override = Some(0.0);

    let mut neg_input = pos_input.clone();
    neg_input.camera.position = [-0.0, -0.0, 3.0];
    neg_input.lighting.exposure = -0.0;
    neg_input.lighting.key_light_intensity = -0.0;
    neg_input.lighting.key_light_color = [-0.0, -0.0, -0.0];
    neg_input.lighting.environment = EnvironmentSource::ProceduralStudio {
        intensity: -0.0,
        rotation_rad: -0.0,
    };
    neg_input.wireframe_color = [-0.0, -0.0, -0.0, -0.0];
    neg_input.wireframe_opacity = -0.0;
    neg_input.metallic_override = Some(-0.0);

    let mat_pos = Mat4::IDENTITY.to_cols_array_2d();
    let mut mat_neg = mat_pos;
    mat_neg[0][1] = -0.0;
    mat_neg[3][0] = -0.0;

    let aabb = Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
    let u_pos = FrameUniform::from_render_input(
        &pos_input,
        mat_pos,
        mat_pos,
        mat_pos,
        [0.0, 1.0, 0.0],
        aabb,
        true,
        false,
    );
    let u_neg = FrameUniform::from_render_input(
        &neg_input,
        mat_neg,
        mat_neg,
        mat_neg,
        [-0.0, 1.0, -0.0],
        aabb,
        true,
        false,
    );
    assert_eq!(bytemuck::bytes_of(&u_pos), bytemuck::bytes_of(&u_neg));
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&u_pos), "FrameUniform(pos)");

    // 2. FrameUniform：极端 NaN / ±Inf / 负值 / 无效 AABB 清洗后全有限且无 -0.0。
    let mut extreme_input = RenderPassInput::new(0, 0);
    extreme_input.camera = CameraState {
        position: [f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        target: [f32::NAN, -0.0, f32::MAX],
        up: [0.0, 0.0, 0.0],
        near: f32::NAN,
        far: f32::NEG_INFINITY,
        projection: CameraProjection::Perspective {
            fov_y_rad: f32::INFINITY,
        },
    };
    extreme_input.lighting = LightingConfig {
        key_light_direction: [f32::NAN, f32::INFINITY, -0.0],
        key_light_color: [f32::NAN, -5.0, f32::INFINITY],
        key_light_intensity: f32::NEG_INFINITY,
        environment: EnvironmentSource::ProceduralStudio {
            intensity: f32::NAN,
            rotation_rad: f32::INFINITY,
        },
        exposure: f32::NAN,
    };
    extreme_input.wireframe_color = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0];
    extreme_input.wireframe_opacity = f32::NAN;
    extreme_input.roughness_override = Some(f32::NAN);
    extreme_input.metallic_override = Some(f32::NEG_INFINITY);

    let nan_mat = [[f32::NAN; 4]; 4];
    let inf_mat = [[f32::INFINITY; 4]; 4];
    let invalid_aabb = Aabb::new([f32::NAN, 10.0, 0.0], [f32::INFINITY, -10.0, 0.0]);
    let u_extreme = FrameUniform::from_render_input(
        &extreme_input,
        nan_mat,
        inf_mat,
        nan_mat,
        [f32::NAN, f32::NEG_INFINITY, 0.0],
        invalid_aabb,
        true,
        true,
    );
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&u_extreme), "FrameUniform(extreme)");
    assert_eq!(u_extreme.view, Mat4::IDENTITY.to_cols_array_2d());
    assert_eq!(u_extreme.view_proj, Mat4::IDENTITY.to_cols_array_2d());
    assert_eq!(u_extreme.light_view_proj, Mat4::IDENTITY.to_cols_array_2d());

    // 3. MaterialUniform：非有限与 -0.0 清洗。
    let mat_a = PbrMaterial {
        base_color: [-0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY],
        emissive: [f32::NAN, -1.0, -0.0],
        emissive_strength: f32::INFINITY,
        metallic: f32::NAN,
        roughness: f32::NEG_INFINITY,
        normal_scale: f32::NAN,
        occlusion_strength: f32::INFINITY,
        alpha_mode: AlphaMode::Mask { cutoff: -0.0 },
        ..Default::default()
    };
    let mu_a = MaterialUniform::from_pbr_material(&mat_a, true, false, true, false);
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&mu_a), "MaterialUniform(extreme)");
    assert_eq!(mu_a.alpha_flags[0].to_bits(), 0.0_f32.to_bits());

    let mat_b = PbrMaterial {
        alpha_mode: AlphaMode::Mask { cutoff: f32::NAN },
        ..Default::default()
    };
    let mu_b = MaterialUniform::from_pbr_material(&mat_b, false, true, false, true);
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&mu_b), "MaterialUniform(nan_cutoff)");
    assert_eq!(mu_b.alpha_flags[0], 0.5);

    // 4. Push constants 清洗。
    assert_eq!(
        TonemapPushConstants::from_exposure(-0.0).exposure.to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(TonemapPushConstants::from_exposure(f32::NAN).exposure, 1.0);
    assert_eq!(
        TonemapPushConstants::from_exposure(f32::INFINITY).exposure,
        1.0
    );
    assert_eq!(
        TonemapPushConstants::from_exposure(-3.5).exposure.to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(PbrPushConstants::new(7).debug_mode, 7);

    // 5. GpuInstanceData 清洗与蒙皮偏移位重解释保真。
    let mut raw_cols = Mat4::IDENTITY.to_cols_array_2d();
    raw_cols[0][1] = -0.0;
    raw_cols[1][0] = f32::NAN;
    raw_cols[2][3] = f32::INFINITY;
    let inst_skinned = SceneInstance::from_cols_array_2d(1, MeshId::new(2), raw_cols)
        .with_color_tint([-0.0, f32::NAN, f32::NEG_INFINITY, 2.5])
        .with_material_params(f32::NAN, -0.0, f32::INFINITY)
        .with_skin_palette_offset(Some(42));
    let gpu_skinned = inst_skinned.to_gpu_instance();
    assert_all_f32_finite_and_no_neg_zero(
        bytemuck::bytes_of(&gpu_skinned.model_col0),
        "GpuInstanceData.model_col0",
    );
    assert_all_f32_finite_and_no_neg_zero(
        bytemuck::bytes_of(&gpu_skinned.model_col1),
        "GpuInstanceData.model_col1",
    );
    assert_all_f32_finite_and_no_neg_zero(
        bytemuck::bytes_of(&gpu_skinned.model_col2),
        "GpuInstanceData.model_col2",
    );
    assert_all_f32_finite_and_no_neg_zero(
        bytemuck::bytes_of(&gpu_skinned.model_col3),
        "GpuInstanceData.model_col3",
    );
    assert_all_f32_finite_and_no_neg_zero(
        bytemuck::bytes_of(&gpu_skinned.color_tint),
        "GpuInstanceData.color_tint",
    );
    assert_all_f32_finite_and_no_neg_zero(
        bytemuck::cast_slice(&gpu_skinned.material_params[0..3]),
        "GpuInstanceData.material_params[0..3]",
    );
    assert_eq!(gpu_skinned.material_params[3].to_bits(), 42_u32);

    let inst_unskinned =
        SceneInstance::from_cols_array_2d(2, MeshId::new(2), Mat4::IDENTITY.to_cols_array_2d())
            .with_skin_palette_offset(None);
    assert_eq!(
        inst_unskinned.to_gpu_instance().material_params[3].to_bits(),
        0_u32
    );

    // 6. LineVertex / 地面网格 / AABB 框线清洗。
    let dirty_v = LineVertex::new([-0.0, f32::NAN, f32::INFINITY], [f32::NAN, -0.0, 2.0, -1.0]);
    let clean_v = dirty_v.sanitized();
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&clean_v), "LineVertex.sanitized");

    let mut grid_verts = Vec::new();
    append_ground_grid(
        &mut grid_verts,
        &GroundGridConfig {
            up_axis: UpAxis::YUp,
            half_extent: 2,
            step: f32::NAN,
            elevation: -0.0,
        },
    );
    assert!(!grid_verts.is_empty());
    assert_all_f32_finite_and_no_neg_zero(bytemuck::cast_slice(&grid_verts), "ground_grid");

    let mut aabb_verts = Vec::new();
    append_aabb_wireframe(&mut aabb_verts, invalid_aabb, [1.0, 1.0, 1.0, 1.0]);
    assert!(aabb_verts.is_empty(), "invalid AABB must emit zero lines");
    append_aabb_wireframe(
        &mut aabb_verts,
        Aabb::new([-0.0, -1.0, -0.0], [1.0, -0.0, 1.0]),
        [-0.0, f32::NAN, 0.5, 1.0],
    );
    assert_eq!(aabb_verts.len(), 24);
    assert_all_f32_finite_and_no_neg_zero(bytemuck::cast_slice(&aabb_verts), "aabb_wireframe");

    // 7. f32_to_f16：-0.0 规范化、NaN 载荷无关与边界舍入进位。
    assert_eq!(f32_to_f16(0.0), 0x0000);
    assert_eq!(f32_to_f16(-0.0), 0x0000);
    assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
    assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
    let qnan_a = f32::from_bits(0x7fc0_0001);
    let qnan_b = f32::from_bits(0xffc0_1234);
    assert_eq!(f32_to_f16(qnan_a), 0x7e00);
    assert_eq!(f32_to_f16(qnan_b), 0x7e00);
    assert_eq!(f32_to_f16(1.0), 0x3c00);
    assert_eq!(f32_to_f16(65504.0), 0x7bff);
    assert_eq!(f32_to_f16(65520.0), 0x7c00);

    // 8. 阴影、清屏色与数学投影函数清洗。
    let clear = sanitize_clear_color([-0.0, f32::NAN, f32::NEG_INFINITY, f32::INFINITY]);
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&clear), "sanitize_clear_color");

    let bias_invalid = compute_shadow_normal_bias(invalid_aabb);
    let bias_tiny = compute_shadow_normal_bias(Aabb::new([0.0, 0.0, 0.0], [1e-9, 1e-9, 1e-9]));
    let bias_huge =
        compute_shadow_normal_bias(Aabb::new([-1e12, -1e12, -1e12], [1e12, 1e12, 1e12]));
    assert!(bias_invalid.is_finite() && bias_invalid > 0.0);
    assert!(bias_tiny.is_finite() && bias_tiny >= 1e-6);
    assert!(bias_huge.is_finite() && bias_huge <= 0.05);

    let light_vp = compute_light_view_proj(invalid_aabb, [f32::NAN, f32::INFINITY, -0.0]);
    assert_mat4_finite_and_no_neg_zero(light_vp, "compute_light_view_proj(invalid)");

    assert_mat4_finite_and_no_neg_zero(
        look_at_rh([f32::NAN, -0.0, 0.0], [0.0, -0.0, 0.0], [0.0, 0.0, 0.0]),
        "look_at_rh(degenerate)",
    );
    assert_mat4_finite_and_no_neg_zero(
        perspective_rh_zo(f32::NAN, -0.0, f32::NEG_INFINITY, f32::INFINITY),
        "perspective_rh_zo(extreme)",
    );
    assert_mat4_finite_and_no_neg_zero(
        perspective_rh_zo_reverse_z(0.0, f32::NAN, -1.0, 0.0),
        "perspective_rh_zo_reverse_z(extreme)",
    );
    assert_mat4_finite_and_no_neg_zero(
        orthographic_rh_zo(f32::NAN, f32::INFINITY, -5.0, -10.0),
        "orthographic_rh_zo(extreme)",
    );
    assert_mat4_finite_and_no_neg_zero(
        orthographic_rh_zo_reverse_z(-0.0, -0.0, f32::NAN, f32::NAN),
        "orthographic_rh_zo_reverse_z(extreme)",
    );
    assert_mat4_finite_and_no_neg_zero(mul_mat4(mat_neg, mat_neg), "mul_mat4(-0.0)");
    let n = normalize3([-0.0, -0.0, -0.0], [0.0, 1.0, 0.0]);
    assert_all_f32_finite_and_no_neg_zero(bytemuck::bytes_of(&n), "normalize3(zero)");
    let lin_depth = linearize_reverse_z_depth(f32::NAN, f32::NEG_INFINITY, f32::INFINITY);
    assert!(lin_depth.is_finite());
    assert_ne!(lin_depth.to_bits(), NEG_ZERO_BITS);
}

#[test]
fn zero_viewport_render_scale_and_msaa_state_invariants() {
    // 零尺寸输出必须安全返回 None，绝不 panic。
    assert_eq!(resolve_hdr_extent(0, 0, 1.0, 4096), None);
    assert_eq!(resolve_hdr_extent(0, 720, 1.0, 4096), None);
    assert_eq!(resolve_hdr_extent(1280, 0, 1.0, 4096), None);

    // 非有限与越界 render_scale 清洗并钳制在有效范围。
    assert_eq!(
        resolve_hdr_extent(1000, 500, f32::NAN, 4096),
        Some((1000, 500))
    );
    assert_eq!(
        resolve_hdr_extent(1000, 500, f32::INFINITY, 4096),
        Some((1000, 500))
    );
    assert_eq!(
        resolve_hdr_extent(1000, 500, f32::NEG_INFINITY, 4096),
        Some((1000, 500))
    );
    assert_eq!(resolve_hdr_extent(1000, 500, -2.0, 4096), Some((250, 125)));
    assert_eq!(resolve_hdr_extent(1000, 500, 8.0, 1024), Some((1024, 1000)));
    assert_eq!(resolve_hdr_extent(64, 64, 1.0, 0), Some((1, 1)));

    // 零尺寸视口与剪裁矩形安全钳制至 1x1。
    for (w, h) in [(0, 0), (0, 1080), (1920, 0), (1280, 720)] {
        let expected_w = w.max(1);
        let expected_h = h.max(1);

        let (main_vp, main_sc) = build_main_viewport_and_scissor(w, h);
        assert_eq!(main_vp.x, 0.0);
        assert_eq!(main_vp.y, expected_h as f32);
        assert_eq!(main_vp.width, expected_w as f32);
        assert_eq!(main_vp.height, -(expected_h as f32));
        assert_eq!(main_vp.min_depth, 0.0);
        assert_eq!(main_vp.max_depth, 1.0);
        assert_eq!(main_sc.offset, vk::Offset2D { x: 0, y: 0 });
        assert_eq!(
            main_sc.extent,
            vk::Extent2D {
                width: expected_w,
                height: expected_h,
            }
        );

        let (std_vp, std_sc) = build_standard_viewport_and_scissor(w, h);
        assert_eq!(std_vp.x, 0.0);
        assert_eq!(std_vp.y, 0.0);
        assert_eq!(std_vp.width, expected_w as f32);
        assert_eq!(std_vp.height, expected_h as f32);
        assert_eq!(std_vp.min_depth, 0.0);
        assert_eq!(std_vp.max_depth, 1.0);
        assert_eq!(std_sc.extent, main_sc.extent);
    }

    // 纵横比对零/负/非有限尺寸安全回退 1.0。
    assert_eq!(viewport_aspect(0.0, 0.0), 1.0);
    assert_eq!(viewport_aspect(-0.0, 100.0), 1.0);
    assert_eq!(viewport_aspect(100.0, -0.0), 1.0);
    assert_eq!(viewport_aspect(f32::NAN, 100.0), 1.0);
    assert_eq!(viewport_aspect(100.0, f32::INFINITY), 1.0);
    assert_eq!(viewport_aspect(1920.0, 1080.0), 1920.0 / 1080.0);

    // MSAA 采样回退确定性。
    let only_1x = vk::SampleCountFlags::TYPE_1;
    let has_1x_4x = vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
    assert_eq!(
        resolve_msaa_sample_count(0, has_1x_4x, has_1x_4x),
        vk::SampleCountFlags::TYPE_1
    );
    assert_eq!(
        resolve_msaa_sample_count(1, has_1x_4x, has_1x_4x),
        vk::SampleCountFlags::TYPE_1
    );
    assert_eq!(
        resolve_msaa_sample_count(4, has_1x_4x, has_1x_4x),
        vk::SampleCountFlags::TYPE_4
    );
    assert_eq!(
        resolve_msaa_sample_count(8, has_1x_4x, has_1x_4x),
        vk::SampleCountFlags::TYPE_4
    );
    assert_eq!(
        resolve_msaa_sample_count(4, has_1x_4x, only_1x),
        vk::SampleCountFlags::TYPE_1
    );
    assert_eq!(
        resolve_msaa_sample_count(4, only_1x, has_1x_4x),
        vk::SampleCountFlags::TYPE_1
    );
}

#[test]
fn batch_pipeline_submesh_helper_and_render_graph_order_determinism() {
    // 1. 实例 BVH 与裁剪合批：正序、反序、乱序输入必须产出逐比特一致的批次与 GPU 实例字节流。
    let mut mesh_bounds = BTreeMap::new();
    mesh_bounds.insert(
        MeshId::new(1),
        Aabb::new([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
    );
    mesh_bounds.insert(
        MeshId::new(2),
        Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]),
    );

    let base_instances = vec![
        SceneInstance::new(
            10,
            MeshId::new(2),
            Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0)),
        )
        .with_color_tint([1.0, 0.5, 0.25, 1.0]),
        SceneInstance::new(
            10,
            MeshId::new(2),
            Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.0)),
        )
        .with_color_tint([0.25, 0.5, 1.0, 1.0])
        .with_cast_shadow(false),
        SceneInstance::new(
            3,
            MeshId::new(1),
            Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0)),
        )
        .with_bounds_mode(BoundsMode::ConservativeStatic { padding: 0.25 }),
        SceneInstance::new(
            7,
            MeshId::new(1),
            Mat4::from_translation(Vec3::new(0.0, -0.5, 0.0)),
        )
        .with_bounds_mode(BoundsMode::PerJointUnion {
            world_bounds: Some(Aabb::new([-0.8, -1.2, -0.8], [0.8, 0.2, 0.8])),
        }),
        SceneInstance::new(
            99,
            MeshId::new(1),
            Mat4::from_translation(Vec3::new(50.0, 0.0, 0.0)),
        )
        .with_bounds_mode(BoundsMode::Disabled),
        SceneInstance::new(5, MeshId::new(2), Mat4::IDENTITY).with_visible(false),
    ];

    let mut reversed_instances = base_instances.clone();
    reversed_instances.reverse();

    let mut rotated_instances = base_instances.clone();
    rotated_instances.rotate_left(3);

    let view = look_at_rh_glam(Vec3::new(0.0, 0.0, 10.0), Vec3::ZERO, Vec3::Y);
    let proj = orthographic_rh_zo_glam(5.0, 1.0, 0.1, 30.0);
    let frustum = Frustum::from_view_proj(proj * view);

    let run_cull = |input: &[SceneInstance], shadow_only: bool| {
        let (resolved, bvh, unbounded) = build_scene_bvh(input, &mesh_bounds);
        let mut scratch = Vec::new();
        let mut gpu_out = Vec::new();
        let (batches, visible_count, bounds) = cull_and_batch_view(
            &resolved,
            &bvh,
            &unbounded,
            &frustum,
            shadow_only,
            &mut scratch,
            &mut gpu_out,
        );
        let gpu_bytes: Vec<u8> = bytemuck::cast_slice(&gpu_out).to_vec();
        (batches, visible_count, bounds, gpu_bytes)
    };

    for shadow_only in [false, true] {
        let res_fwd = run_cull(&base_instances, shadow_only);
        let res_rev = run_cull(&reversed_instances, shadow_only);
        let res_rot = run_cull(&rotated_instances, shadow_only);
        assert_eq!(res_fwd, res_rev);
        assert_eq!(res_fwd, res_rot);
        assert!(res_fwd.1 > 0);
    }

    // InstanceSortKey 全序单调校验。
    let k1 = InstanceSortKey::from_instance(&base_instances[2]);
    let k2 = InstanceSortKey::from_instance(&base_instances[3]);
    let k3 = InstanceSortKey::from_instance(&base_instances[0]);
    assert!(k1 < k2 && k2 < k3);

    // 2. 透明子网格排序：大坐标（f32 平方会溢出至 Inf）下 f64 距离排序仍确定。
    let verts = vec![
        PbrVertex::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, 0.0, -2e20], [0.0, 0.0, 1.0]),
        PbrVertex::new([1.0, 0.0, -2e20], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, 1.0, -2e20], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, 0.0, -1e20], [0.0, 0.0, 1.0]),
        PbrVertex::new([1.0, 0.0, -1e20], [0.0, 0.0, 1.0]),
        PbrVertex::new([0.0, 1.0, -1e20], [0.0, 0.0, 1.0]),
    ];
    let indices = vec![0, 1, 2, 3, 4, 5, 6, 7, 8];
    let opaque_mat = PbrMaterial::default();
    let blend_mat = PbrMaterial {
        alpha_mode: AlphaMode::Blend,
        ..Default::default()
    };
    let mesh = MeshData::new(
        verts,
        indices,
        vec![
            Submesh {
                index_offset: 6,
                index_count: 3,
                material_index: 1,
                bounds: Some(Aabb::new([0.0, 0.0, -1e20], [1.0, 1.0, -1e20])),
            },
            Submesh::new(0, 3, 0),
            Submesh {
                index_offset: 3,
                index_count: 3,
                material_index: 1,
                bounds: Some(Aabb::new([0.0, 0.0, -2e20], [1.0, 1.0, -2e20])),
            },
        ],
        vec![opaque_mat, blend_mat],
    );
    let draw_order = compute_submesh_draw_order(&mesh, [0.0, 0.0, 0.0]);
    assert_eq!(draw_order, vec![1, 2, 0]);

    // 3. HelperLinesKey：-0.0、NaN 高程、无效 AABB 均规范化。
    let mut h_in_a = RenderPassInput::new(320, 240);
    h_in_a.show_ground_grid = true;
    h_in_a.show_aabb_bounds = true;
    h_in_a.ground_elevation = -0.0;
    let mut h_in_b = h_in_a.clone();
    h_in_b.ground_elevation = f32::NAN;
    let key_a = HelperLinesKey::from_input(
        &h_in_a,
        Some(Aabb::new([-0.0, -1.0, 0.0], [1.0, -0.0, 1.0])),
    );
    let key_b =
        HelperLinesKey::from_input(&h_in_b, Some(Aabb::new([0.0, -1.0, -0.0], [1.0, 0.0, 1.0])));
    assert_eq!(key_a, key_b);
    let key_invalid = HelperLinesKey::from_input(
        &h_in_a,
        Some(Aabb::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0])),
    );
    let key_none = HelperLinesKey::from_input(&h_in_a, None);
    assert_eq!(key_invalid, key_none);

    // 4. PbrPipelineKey 正序/反序排序完全一致。
    let mut keys_fwd = Vec::new();
    for skinned in [false, true] {
        for mode in [
            DebugShadingMode::SolidLit,
            DebugShadingMode::Wireframe,
            DebugShadingMode::PointCloud,
            DebugShadingMode::Overdraw,
        ] {
            for alpha in [
                AlphaMode::Opaque,
                AlphaMode::Mask { cutoff: 0.5 },
                AlphaMode::Blend,
            ] {
                for double_sided in [false, true] {
                    for cull in [CullMode::None, CullMode::Front, CullMode::Back] {
                        for front in [FrontFace::CounterClockwise, FrontFace::Clockwise] {
                            for msaa in [1, 4] {
                                keys_fwd.push(resolve_pbr_pipeline_key(
                                    skinned,
                                    mode,
                                    alpha,
                                    double_sided,
                                    cull,
                                    front,
                                    msaa,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    let mut keys_rev = keys_fwd.clone();
    keys_rev.reverse();
    keys_fwd.sort();
    keys_rev.sort();
    assert_eq!(keys_fwd, keys_rev);
    assert_eq!(
        resolve_pbr_pipeline_key(
            false,
            DebugShadingMode::SolidLit,
            AlphaMode::Blend,
            false,
            CullMode::Back,
            FrontFace::CounterClockwise,
            8,
        ),
        PbrPipelineKey {
            skinned: false,
            variant: PbrPipelineVariant::BlendFill,
            msaa_samples: 4,
            effective_cull_mode: 2,
            front_face_ccw: true,
        }
    );

    // 5. Render Graph：前向与反序 Pass 声明必须编译出一致拓扑。
    let build_graph = |reverse_passes: bool| {
        let mut builder = RenderGraphBuilder::new();
        let shadow = builder.create_transient_image("shadow_map", vk::ImageAspectFlags::DEPTH);
        let hdr = builder.create_transient_image("hdr_color", vk::ImageAspectFlags::COLOR);
        let output = builder.import_externally_managed_image(
            "output_color",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );
        if !reverse_passes {
            builder
                .add_pass("shadow_pass")
                .write(shadow, ResourceState::DepthAttachmentWrite)
                .build();
            builder
                .add_pass("pbr_pass")
                .read(shadow, ResourceState::FragmentShaderRead)
                .write(hdr, ResourceState::ColorAttachmentWrite)
                .build();
            builder
                .add_pass("tonemap_pass")
                .read(hdr, ResourceState::FragmentShaderRead)
                .write(output, ResourceState::ColorAttachmentWrite)
                .side_effect()
                .build();
        } else {
            builder
                .add_pass("tonemap_pass")
                .read(hdr, ResourceState::FragmentShaderRead)
                .write(output, ResourceState::ColorAttachmentWrite)
                .side_effect()
                .build();
            builder
                .add_pass("pbr_pass")
                .read(shadow, ResourceState::FragmentShaderRead)
                .write(hdr, ResourceState::ColorAttachmentWrite)
                .build();
            builder
                .add_pass("shadow_pass")
                .write(shadow, ResourceState::DepthAttachmentWrite)
                .build();
        }
        builder.compile().expect("render graph must compile")
    };

    let g_fwd = build_graph(false);
    let g_rev = build_graph(true);
    assert_eq!(g_fwd.executed_pass_names(), g_rev.executed_pass_names());
    assert_eq!(
        g_fwd.executed_pass_names(),
        vec!["shadow_pass", "pbr_pass", "tonemap_pass"]
    );
}

#[test]
fn double_run_bit_for_bit_determinism_across_full_cpu_frame_prep() {
    let run_once = || {
        let mut input = RenderPassInput::new(1280, 720);
        input.quality_tier = RenderQualityTier::Studio;
        input.debug_mode = DebugShadingMode::SolidLit;
        input.show_ground_grid = true;
        input.show_aabb_bounds = true;
        input.ground_elevation = -0.0;
        input.camera.position = [2.5, 1.8, 4.2];
        input.camera.target = [0.0, 0.2, 0.0];

        let aspect = viewport_aspect(input.target_width as f32, input.target_height as f32);
        let view = look_at_rh(input.camera.position, input.camera.target, input.camera.up);
        let proj = perspective_rh_zo_reverse_z(
            45.0_f32.to_radians(),
            aspect,
            input.camera.near,
            input.camera.far,
        );
        let view_proj = mul_mat4(proj, view);
        let scene_aabb = Aabb::new([-2.0, -1.0, -2.0], [2.0, 2.0, 2.0]);
        let light_vp = compute_light_view_proj(scene_aabb, input.lighting.key_light_direction);

        let frame_ubo = FrameUniform::from_render_input(
            &input,
            view,
            view_proj,
            light_vp,
            input.lighting.key_light_direction,
            scene_aabb,
            true,
            false,
        );
        let mat_ubo = MaterialUniform::from_pbr_material(
            &PbrMaterial::default()
                .with_base_color([0.72, 0.41, 0.19, 1.0])
                .with_metallic(0.35)
                .with_roughness(0.45),
            true,
            true,
            false,
            false,
        );
        let pbr_pc = PbrPushConstants::new(input.debug_mode.shader_mode_id());
        let tonemap_pc = TonemapPushConstants::from_exposure(input.lighting.exposure);

        let mut mesh_bounds = BTreeMap::new();
        mesh_bounds.insert(
            MeshId::new(1),
            Aabb::new([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]),
        );
        mesh_bounds.insert(
            MeshId::new(2),
            Aabb::new([-1.0, -0.5, -1.0], [1.0, 0.5, 1.0]),
        );
        let instances = vec![
            SceneInstance::new(
                4,
                MeshId::new(2),
                Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0)),
            ),
            SceneInstance::new(
                1,
                MeshId::new(1),
                Mat4::from_translation(Vec3::new(-0.5, 0.2, 0.0)),
            ),
            SceneInstance::new(
                2,
                MeshId::new(1),
                Mat4::from_translation(Vec3::new(0.0, -0.1, 0.3)),
            )
            .with_skin_palette_offset(Some(16)),
        ];
        let (resolved, bvh, unbounded) = build_scene_bvh(&instances, &mesh_bounds);
        let frustum = Frustum::from_view_proj(Mat4::from_cols_array_2d(&light_vp));
        let mut scratch = Vec::new();
        let mut gpu_instances = Vec::new();
        let (batches, visible_count, visible_bounds) = cull_and_batch_view(
            &resolved,
            &bvh,
            &unbounded,
            &frustum,
            false,
            &mut scratch,
            &mut gpu_instances,
        );

        let mut builder = RenderGraphBuilder::new();
        let hdr = builder.create_transient_image("hdr", vk::ImageAspectFlags::COLOR);
        let out = builder.import_externally_managed_image(
            "out",
            vk::ImageAspectFlags::COLOR,
            ResourceState::Undefined,
        );
        let p0 = builder
            .add_pass("pbr")
            .write(hdr, ResourceState::ColorAttachmentWrite)
            .build();
        let p1 = builder
            .add_pass("tonemap")
            .read(hdr, ResourceState::FragmentShaderRead)
            .write(out, ResourceState::ColorAttachmentWrite)
            .side_effect()
            .build();
        let compiled = builder.compile().expect("compile graph");
        let snapshot = compiled.build_diagnostics_snapshot(
            &[
                (
                    p0,
                    PassExecutionStats {
                        draw_calls: batches.len() as u32,
                        triangles: 128,
                        cpu_record_time_us: 0,
                    },
                ),
                (
                    p1,
                    PassExecutionStats {
                        draw_calls: 1,
                        triangles: 1,
                        cpu_record_time_us: 0,
                    },
                ),
            ],
            1024 * 1024,
            1024,
            resolve_hdr_extent(input.target_width, input.target_height, 1.0, 4096),
            Some((input.target_width, input.target_height)),
            4,
            CullingDiagnostics {
                total_batches: batches.len() as u32,
                total_instances: instances.len() as u32,
                visible_instances: visible_count,
                main_view_culled_instances: instances.len() as u32 - visible_count,
                shadow_view_culled_instances: 0,
            },
            0,
        );

        let mut packed = Vec::new();
        packed.extend_from_slice(bytemuck::bytes_of(&frame_ubo));
        packed.extend_from_slice(bytemuck::bytes_of(&mat_ubo));
        packed.extend_from_slice(bytemuck::bytes_of(&pbr_pc));
        packed.extend_from_slice(bytemuck::bytes_of(&tonemap_pc));
        packed.extend_from_slice(bytemuck::cast_slice(&gpu_instances));

        let helper_key = HelperLinesKey::from_input(&input, visible_bounds);
        let pipeline_key = resolve_pbr_pipeline_key(
            true,
            input.debug_mode,
            AlphaMode::Opaque,
            false,
            input.cull_mode,
            input.front_face,
            4,
        );
        let snapshot_json = serde_json::to_string(&snapshot).expect("serialize diagnostics");
        (packed, batches, helper_key, pipeline_key, snapshot_json)
    };

    let run_a = run_once();
    let run_b = run_once();
    assert_eq!(run_a, run_b);
}
