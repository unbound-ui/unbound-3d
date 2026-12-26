//! 多光源数据契约、确定性裁剪、GPU 缓冲布局对齐、能量守恒/零光退化及 `unbound.lighting` Slang 模块校验。

use core::f32::consts::{FRAC_PI_2, FRAC_PI_4};
use core::mem::{align_of, offset_of, size_of};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use unbound_3d_core::{
    GpuDirectionalLight, GpuLightBuffer, GpuLightBufferHeader, GpuPointLight, GpuSpotLight,
    LightValidationError, MAX_GPU_DIRECTIONAL_LIGHTS, MAX_GPU_POINT_LIGHTS, MAX_GPU_SPOT_LIGHTS,
    PointLightDesc, SpotLightDesc, Vec3, ViewFrustumPlanes, point_light_attenuation,
    smooth_distance_attenuation, spot_cone_attenuation, spot_light_attenuation,
};
use unbound_3d_pipelines::{
    LightCullingConfig, LightCullingPipeline, LightInput, pack_gpu_light_buffer_from_culled,
};
use unbound_3d_render::{
    ShaderStage, SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain,
    builtin_slang_module_root, look_at_rh_glam, perspective_rh_zo_glam,
};

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn build_test_frustum(camera_pos: Vec3) -> ViewFrustumPlanes {
    let view = look_at_rh_glam(camera_pos, Vec3::ZERO, Vec3::Y);
    let proj = perspective_rh_zo_glam(FRAC_PI_4, 16.0 / 9.0, 0.1, 200.0);
    ViewFrustumPlanes::from_view_proj(proj * view)
}

#[test]
fn point_and_spot_desc_validation_and_deterministic_sanitization() {
    let valid_point = PointLightDesc::new([1.0, 2.0, -3.0], [1.0, 0.8, 0.5], 4.0, 12.0);
    assert!(valid_point.is_valid());
    assert_eq!(valid_point.sanitized(), Some(valid_point));

    let nan_point = PointLightDesc::new([f32::NAN, 0.0, 0.0], [1.0, 1.0, 1.0], 2.0, 5.0);
    assert_eq!(
        nan_point.validate(),
        Err(LightValidationError::NonFinitePosition)
    );
    assert!(nan_point.sanitized().is_none());

    let neg_radius_point = PointLightDesc::new([0.0, 1.0, 0.0], [1.0, 1.0, 1.0], 2.0, -3.0);
    assert_eq!(
        neg_radius_point.validate(),
        Err(LightValidationError::InvalidRange)
    );
    assert!(neg_radius_point.sanitized().is_none());

    let disabled_point = valid_point.with_enabled(false);
    assert!(disabled_point.sanitized().is_none());
    assert!(disabled_point.to_gpu().is_none());

    let valid_spot = SpotLightDesc::new(
        [0.0, 5.0, 0.0],
        [0.0, -2.0, 0.0],
        [0.9, 0.95, 1.0],
        6.0,
        20.0,
        0.25,
        0.55,
    );
    assert!(valid_spot.is_valid());
    let clean_spot = valid_spot
        .sanitized()
        .expect("valid spot light must sanitize cleanly");
    assert!((Vec3::from_array(clean_spot.direction).length() - 1.0).abs() < 1e-5);
    let (cos_in, cos_out) = clean_spot.cone_cosines();
    assert!(cos_in >= cos_out);

    // 内外锥角反转：validate 显式报错，sanitized 确定性钳制 inner <= outer。
    let inverted_spot = SpotLightDesc::new(
        [0.0, 4.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 1.0, 1.0],
        3.0,
        15.0,
        0.9,
        0.4,
    );
    assert_eq!(
        inverted_spot.validate(),
        Err(LightValidationError::InvertedConeAngles)
    );
    let sanitized_inverted = inverted_spot
        .sanitized()
        .expect("inverted cone angles must clamp deterministically");
    assert!(sanitized_inverted.inner_cone_angle_rad <= sanitized_inverted.outer_cone_angle_rad);
    assert!((sanitized_inverted.inner_cone_angle_rad - 0.4).abs() < 1e-6);

    let gpu_spot = inverted_spot
        .to_gpu()
        .expect("sanitized inverted spot must produce finite gpu payload");
    assert!(gpu_spot.cone_params.iter().all(|v| v.is_finite()));
    assert!(gpu_spot.dir_inner_cos[3] >= gpu_spot.cone_params[0] - 1e-6);

    // 零长度方向向量与非有限锥角必须拒绝。
    let zero_dir_spot = SpotLightDesc::new(
        [0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        3.0,
        10.0,
        0.2,
        0.5,
    );
    assert_eq!(
        zero_dir_spot.validate(),
        Err(LightValidationError::ZeroLengthDirection)
    );
    assert!(zero_dir_spot.sanitized().is_none());

    let nan_cone_spot = SpotLightDesc::new(
        [0.0, 4.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 1.0, 1.0],
        3.0,
        10.0,
        0.2,
        f32::NAN,
    );
    assert_eq!(
        nan_cone_spot.validate(),
        Err(LightValidationError::InvalidConeAngle)
    );
    assert!(nan_cone_spot.sanitized().is_none());
}

#[test]
fn gpu_light_buffer_std140_std430_layout_alignment_and_pod_roundtrip() {
    assert_eq!(size_of::<GpuLightBufferHeader>(), 16);
    assert_eq!(offset_of!(GpuLightBufferHeader, directional_count), 0);
    assert_eq!(offset_of!(GpuLightBufferHeader, point_count), 4);
    assert_eq!(offset_of!(GpuLightBufferHeader, spot_count), 8);
    assert_eq!(offset_of!(GpuLightBufferHeader, flags), 12);

    assert_eq!(size_of::<GpuDirectionalLight>(), 32);
    assert_eq!(offset_of!(GpuDirectionalLight, dir_intensity), 0);
    assert_eq!(offset_of!(GpuDirectionalLight, color_ambient), 16);

    assert_eq!(size_of::<GpuPointLight>(), 32);
    assert_eq!(offset_of!(GpuPointLight, pos_radius), 0);
    assert_eq!(offset_of!(GpuPointLight, color_intensity), 16);

    assert_eq!(size_of::<GpuSpotLight>(), 64);
    assert_eq!(offset_of!(GpuSpotLight, pos_radius), 0);
    assert_eq!(offset_of!(GpuSpotLight, dir_inner_cos), 16);
    assert_eq!(offset_of!(GpuSpotLight, color_intensity), 32);
    assert_eq!(offset_of!(GpuSpotLight, cone_params), 48);

    let expected_total =
        16 + MAX_GPU_DIRECTIONAL_LIGHTS * 32 + MAX_GPU_POINT_LIGHTS * 32 + MAX_GPU_SPOT_LIGHTS * 64;
    assert_eq!(size_of::<GpuLightBuffer>(), expected_total);
    assert_eq!(expected_total, 6288);
    assert_eq!(expected_total % 16, 0);
    assert!(
        expected_total <= 16_384,
        "GpuLightBuffer must stay within Vulkan minimum maxUniformBufferRange (16 KiB)"
    );
    assert_eq!(align_of::<GpuLightBuffer>(), 4);
    assert_eq!(offset_of!(GpuLightBuffer, header), 0);
    assert_eq!(offset_of!(GpuLightBuffer, directional_lights), 16);
    assert_eq!(offset_of!(GpuLightBuffer, point_lights), 144);
    assert_eq!(offset_of!(GpuLightBuffer, spot_lights), 2192);

    let mut buf = GpuLightBuffer::empty();
    assert!(buf.push_directional(GpuDirectionalLight::new(
        [0.0, 1.0, 0.0],
        2.5,
        [1.0, 0.95, 0.9],
        0.1,
    )));
    assert!(buf.push_point(GpuPointLight::from_sanitized(
        [1.0, 2.0, 3.0],
        8.0,
        [1.0, 0.5, 0.2],
        4.0,
    )));
    assert!(buf.push_spot(GpuSpotLight::from_sanitized(
        [-2.0, 4.0, 1.0],
        [0.0, -1.0, 0.0],
        12.0,
        [0.3, 0.7, 1.0],
        6.0,
        0.2,
        0.5,
        true,
    )));

    let raw_bytes = buf.as_bytes();
    assert_eq!(raw_bytes.len(), expected_total);
    let roundtrip: &GpuLightBuffer = bytemuck::from_bytes(raw_bytes);
    assert_eq!(*roundtrip, buf);
}

#[test]
fn culling_pipeline_filters_frustum_distance_budget_and_packs_deterministically() {
    let camera_pos = Vec3::new(0.0, 2.0, 12.0);
    let frustum = build_test_frustum(camera_pos);

    let visible_point = PointLightDesc::new([0.0, 1.5, 0.0], [1.0, 0.6, 0.2], 5.0, 8.0);
    let visible_spot = SpotLightDesc::new(
        [1.5, 4.0, -1.0],
        [0.0, -1.0, 0.0],
        [0.4, 0.8, 1.0],
        8.0,
        12.0,
        0.25,
        0.6,
    )
    .with_cast_shadows(true);
    let behind_camera_point = PointLightDesc::new([0.0, 1.0, 60.0], [1.0, 1.0, 1.0], 5.0, 3.0);
    let far_distance_point = PointLightDesc::new([0.0, 1.0, -180.0], [1.0, 1.0, 1.0], 5.0, 2.0);
    let invalid_point = PointLightDesc::new([0.0, 1.0, 0.0], [1.0, 1.0, 1.0], 4.0, -5.0);
    let disabled_spot = visible_spot.with_enabled(false);
    let extra_budget_point = PointLightDesc::new([0.5, 1.0, 1.0], [0.8, 0.8, 0.8], 0.5, 4.0);

    let candidates = vec![
        LightInput::directional(10, Vec3::new(-0.3, -1.0, -0.4), [1.0, 0.96, 0.9], 3.0),
        LightInput::from_point_desc(20, visible_point),
        LightInput::from_spot_desc(30, visible_spot),
        LightInput::from_point_desc(40, behind_camera_point),
        LightInput::from_point_desc(50, far_distance_point),
        LightInput::from_point_desc(60, invalid_point),
        LightInput::from_spot_desc(70, disabled_spot),
        LightInput::from_point_desc(80, extra_budget_point),
    ];

    let config = LightCullingConfig::default()
        .with_max_local_lights(2)
        .with_max_cull_distance(100.0);

    let mut pipe_a = LightCullingPipeline::new(config);
    let stats_a = pipe_a.cull_and_sort(&frustum, camera_pos, &candidates);
    let (gpu_a, pack_stats_a) = pipe_a.pack_gpu_light_buffer_with_stats();

    assert_eq!(stats_a.total_candidates, 8);
    assert_eq!(stats_a.culled_by_disabled, 1);
    assert_eq!(stats_a.culled_by_invalid_input, 1);
    assert_eq!(stats_a.culled_by_frustum, 1);
    assert_eq!(stats_a.culled_by_distance, 1);
    assert_eq!(stats_a.culled_by_budget, 1);
    assert_eq!(stats_a.active_directional_lights, 1);
    assert_eq!(stats_a.active_point_lights, 1);
    assert_eq!(stats_a.active_spot_lights, 1);
    assert_eq!(stats_a.active_total_lights, 3);

    assert_eq!(pack_stats_a.packed_directional_lights, 1);
    assert_eq!(pack_stats_a.packed_point_lights, 1);
    assert_eq!(pack_stats_a.packed_spot_lights, 1);
    assert_eq!(pack_stats_a.dropped_by_gpu_capacity, 0);
    assert_eq!(gpu_a.total_active_lights(), 3);
    assert_eq!(gpu_a.point_lights().len(), 1);
    assert_eq!(gpu_a.spot_lights().len(), 1);

    // 反转候选光源顺序，结果哈希与 GPU 缓冲字节必须严格一致。
    let mut reversed = candidates.clone();
    reversed.reverse();
    let mut pipe_b = LightCullingPipeline::new(config);
    let stats_b = pipe_b.cull_and_sort(&frustum, camera_pos, &reversed);
    let gpu_b = pipe_b.pack_gpu_light_buffer();

    assert_eq!(stats_a, stats_b);
    assert_eq!(pipe_a.state_hash(), pipe_b.state_hash());
    assert_eq!(gpu_a.as_bytes(), gpu_b.as_bytes());

    // 验证 GPU 固定容量上限保护（超过 MAX_GPU_POINT_LIGHTS 时统计截断，不 panic）。
    let many_points: Vec<LightInput> = (0..(MAX_GPU_POINT_LIGHTS + 10) as u32)
        .map(|idx| {
            LightInput::from_point_desc(
                idx,
                PointLightDesc::new([0.0, 1.0, 0.0], [1.0, 1.0, 1.0], 2.0, 10.0),
            )
        })
        .collect();
    let mut wide_pipe = LightCullingPipeline::new(
        LightCullingConfig::default()
            .with_max_local_lights(MAX_GPU_POINT_LIGHTS + 10)
            .with_max_total_lights(MAX_GPU_POINT_LIGHTS + 16),
    );
    wide_pipe.cull_and_sort(&frustum, camera_pos, &many_points);
    let (packed, pack_stats) = pack_gpu_light_buffer_from_culled(wide_pipe.active_lights());
    assert_eq!(packed.point_lights().len(), MAX_GPU_POINT_LIGHTS);
    assert_eq!(pack_stats.packed_point_lights, MAX_GPU_POINT_LIGHTS);
    assert_eq!(pack_stats.dropped_by_gpu_capacity, 10);
}

#[test]
fn attenuation_energy_conservation_and_zero_light_degradation() {
    // 1. 零光源退化：空缓冲全零且贡献零辐射率。
    let empty = GpuLightBuffer::empty();
    assert_eq!(empty.total_active_lights(), 0);
    assert!(empty.as_bytes().iter().all(|&b| b == 0));

    // 2. 点光源平滑窗函数衰减：单调递减、半径外严格归零、重合点有限无 NaN。
    let point = PointLightDesc::new([0.0, 2.0, 0.0], [1.0, 0.5, 0.25], 4.0, 10.0)
        .to_gpu()
        .expect("valid point light");
    let at_origin = point_light_attenuation(&point, [0.0, 2.0, 0.0]);
    let at_2m = point_light_attenuation(&point, [0.0, 0.0, 0.0]);
    let at_5m = point_light_attenuation(&point, [5.0, 2.0, 0.0]);
    let at_9m = point_light_attenuation(&point, [9.0, 2.0, 0.0]);
    let at_boundary = point_light_attenuation(&point, [10.0, 2.0, 0.0]);
    let outside = point_light_attenuation(&point, [12.0, 2.0, 0.0]);

    assert!(at_origin.is_finite() && at_origin > 0.0);
    assert!(at_origin > at_2m && at_2m > at_5m && at_5m > at_9m && at_9m > 0.0);
    assert_eq!(at_boundary, 0.0);
    assert_eq!(outside, 0.0);
    assert_eq!(smooth_distance_attenuation(1.0, 0.0), 0.0);
    assert_eq!(smooth_distance_attenuation(f32::NAN, 10.0), 0.0);

    // 3. 聚光灯圆锥衰减与能量上界：内锥内 == 1.0，过渡带单调，外锥外 == 0.0，且永不超过同参数点光。
    let spot = SpotLightDesc::new(
        [0.0, 2.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.5, 0.25],
        4.0,
        10.0,
        0.2,
        0.6,
    )
    .to_gpu()
    .expect("valid spot light");

    let cone_center = spot_cone_attenuation(&spot, [0.0, -1.0, 0.0]);
    let mid_angle = 0.4_f32;
    let cone_mid = spot_cone_attenuation(&spot, [mid_angle.sin(), -mid_angle.cos(), 0.0]);
    let out_angle = 0.7_f32;
    let cone_out = spot_cone_attenuation(&spot, [out_angle.sin(), -out_angle.cos(), 0.0]);
    assert!((cone_center - 1.0).abs() < 1e-5);
    assert!(cone_mid > 0.0 && cone_mid < 1.0);
    assert_eq!(cone_out, 0.0);

    for angle in [0.0_f32, 0.15, 0.35, 0.55, 0.8, FRAC_PI_2] {
        let sample_pos = [3.0 * angle.sin(), 2.0 - 3.0 * angle.cos(), 0.0];
        let p_atten = point_light_attenuation(&point, sample_pos);
        let s_atten = spot_light_attenuation(&spot, sample_pos);
        assert!(s_atten >= 0.0 && s_atten.is_finite());
        assert!(
            s_atten <= p_atten + 1e-6,
            "spot attenuation {s_atten} must never exceed equivalent point attenuation {p_atten}"
        );
    }

    // 4. 多光源线性叠加能量守恒：N 盏相同点光累加辐射率严格等于单盏的 N 倍。
    let probe = [1.5, 0.0, 2.0];
    let mut multi_buf = GpuLightBuffer::empty();
    for _ in 0..4 {
        assert!(multi_buf.push_point(point));
    }
    let single_r = point_light_attenuation(&point, probe)
        * point.color_intensity[0]
        * point.color_intensity[3];
    let sum_r: f32 = multi_buf
        .point_lights()
        .iter()
        .map(|l| point_light_attenuation(l, probe) * l.color_intensity[0] * l.color_intensity[3])
        .sum();
    assert!((sum_r - single_r * 4.0).abs() < 1e-5);
}

#[test]
fn lighting_slang_module_is_style_neutral_compute_friendly_and_compiles() {
    let modules_root = builtin_slang_module_root();
    let lighting_path = modules_root.join("unbound").join("lighting.slang");
    let source = fs::read_to_string(&lighting_path).expect("read unbound/lighting.slang");

    // 硬守卫：严禁使用隐式屏幕导数（确保 Compute 友好，供 R5 体积雾/动态 GI 复用）。
    for forbidden in [
        "ddx(",
        "ddy(",
        "fwidth(",
        "ddx_coarse(",
        "ddx_fine(",
        "ddy_coarse(",
        "ddy_fine(",
    ] {
        assert!(
            !source.contains(forbidden),
            "unbound/lighting.slang must remain compute-friendly and not call `{forbidden}`"
        );
    }

    // 画风中立守卫：不得硬编码 PBR 专有项。
    for pbr_only in [
        "distribution_ggx",
        "geometry_smith",
        "metallic",
        "roughness",
    ] {
        assert!(
            !source.contains(pbr_only),
            "unbound/lighting.slang must remain style-neutral and not embed `{pbr_only}`"
        );
    }

    // 必要接口存在性校验。
    for required in [
        "public struct SpotLight",
        "public struct LightBufferHeader",
        "public struct LightBuffer",
        "public struct LightSample",
        "public float smooth_distance_attenuation(",
        "public float spot_cone_attenuation(",
        "public float spot_light_attenuation(",
        "public LightSample sample_point_light(",
        "public LightSample sample_spot_light(",
        "public float3 accumulate_local_radiance(",
        "public float3 accumulate_local_lambert(",
        "public float3 accumulate_local_cel(",
    ] {
        assert!(
            source.contains(required),
            "unbound/lighting.slang missing expected symbol `{required}`"
        );
    }

    // 若环境安装了 `slangc`，同时验证 Fragment（Toon/PBR）与 Compute（体积雾/GI）真实编译与 SPIR-V 校验。
    let Ok(toolchain) = SlangcToolchain::discover() else {
        return;
    };

    let seq = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let temp_dir: PathBuf = std::env::temp_dir().join(format!(
        "unbound_3d_multi_light_slang_{}_{}",
        std::process::id(),
        seq
    ));
    fs::create_dir_all(&temp_dir).expect("create temp dir for slang compile test");
    let validate_spirv = toolchain.spirv_val_path().is_some();

    let frag_path = temp_dir.join("multi_light_toon.frag.slang");
    fs::write(
        &frag_path,
        r#"
import unbound.lighting;

[[vk::binding(0, 0)]] ConstantBuffer<LightBuffer> u_lights;

[shader("fragment")]
float4 fs_main(
    [[vk::location(0)]] float3 world_pos : TEXCOORD0,
    [[vk::location(1)]] float3 world_normal : TEXCOORD1
) : SV_Target0 {
    float3 cel = accumulate_local_cel(u_lights, world_pos, world_normal, 0.45, 0.08);
    float3 lambert = accumulate_all_lambert(u_lights, world_pos, world_normal);
    return float4(cel * 0.5 + lambert * 0.5, 1.0);
}
"#,
    )
    .expect("write fragment shader");

    let comp_path = temp_dir.join("multi_light_volume.comp.slang");
    fs::write(
        &comp_path,
        r#"
import unbound.lighting;

[[vk::binding(0, 0)]] ConstantBuffer<LightBuffer> u_lights;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> out_radiance;

[shader("compute")]
[numthreads(8, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    float3 world_pos = float3(float(tid.x) * 0.5, 1.0, 0.0);
    float3 rad = accumulate_local_radiance(u_lights, world_pos);
    float3 dir_lit = accumulate_all_lambert(u_lights, world_pos, float3(0.0, 1.0, 0.0));
    out_radiance[tid.x] = float4(rad + dir_lit, 1.0);
}
"#,
    )
    .expect("write compute shader");

    let frag_art = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: frag_path,
            stage: ShaderStage::Fragment,
            entry_point: "fs_main".to_owned(),
            source_label: "multi_light_toon.frag".to_owned(),
            include_dirs: vec![modules_root.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv,
        })
        .expect("compile fragment shader importing unbound.lighting");
    assert!(!frag_art.module.spirv_words.is_empty());

    let comp_art = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: comp_path,
            stage: ShaderStage::Compute,
            entry_point: "cs_main".to_owned(),
            source_label: "multi_light_volume.comp".to_owned(),
            include_dirs: vec![modules_root],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv,
        })
        .expect("compile compute shader importing unbound.lighting");
    assert!(!comp_art.module.spirv_words.is_empty());

    let _ = fs::remove_dir_all(&temp_dir);
}
