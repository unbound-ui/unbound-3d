//! 同屏多风格混搭底层契约集成测试：
//! 1. `SurfaceShadingFlags`、`MaterialReceptionWeights`、`ToonMaterial` 确定性默认值、安全钳制与零膨胀 96B `GpuInstanceData`；
//! 2. `DrawPrimitive` 联合 `RenderLayerMask` + `cast_shadow_only` + `AlphaModeFilter` 过滤与确定性合批；
//! 3. `unbound/toon_shading.slang` 纯数学、零绑定红线校验，以及配合 `unbound.lighting` / `unbound.camera` 的 `slangc` 编译校验。

use core::mem::{align_of, size_of};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use unbound_3d_core::{
    AlphaMode, Mat4, MaterialHandle, MaterialReceptionWeights, RenderLayerMask,
    SurfaceShadingFlags, TextureColorSpace, TextureSlot, ToonMaterial, Vec3,
};
use unbound_3d_render::batching::RenderPassBucket;
use unbound_3d_render::contract::pass_desc::{AlphaModeFilter, DrawPrimitive, DrawSortMode};
use unbound_3d_render::contract::shader_pipeline::ShaderStage;
use unbound_3d_render::draw_primitives::{
    DrawResourceResolver, InstanceFilterCriteria, RenderableInstanceEntry, SimpleDrawResourceTable,
    SortedInstanceMetadata, filter_and_sort_instances_with_criteria,
    filter_scene_instances_by_layer_and_shadow,
};
use unbound_3d_render::instancing::{GpuInstanceData, MeshId, SceneInstance};
use unbound_3d_render::shader_toolchain::{
    SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain, builtin_slang_module_root,
};

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("unbound3d_{prefix}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn surface_shading_flags_reception_weights_and_toon_material_sanitize_deterministically() {
    // 1. GpuInstanceData 严格维持 96 字节布局，绝不因材质着色标记膨胀。
    assert_eq!(size_of::<GpuInstanceData>(), 96);
    assert_eq!(align_of::<GpuInstanceData>(), 4);
    assert_eq!(size_of::<SurfaceShadingFlags>(), 4);
    assert_eq!(size_of::<MaterialReceptionWeights>(), 12);

    // 2. SurfaceShadingFlags 默认值、位操作与未知位清理。
    assert_eq!(
        SurfaceShadingFlags::default(),
        SurfaceShadingFlags::DEFAULT_PBR
    );
    assert!(SurfaceShadingFlags::DEFAULT_TOON.contains(SurfaceShadingFlags::CAST_OUTLINE));
    assert!(!SurfaceShadingFlags::DEFAULT_PBR.contains(SurfaceShadingFlags::CAST_OUTLINE));
    let dirty_flags = SurfaceShadingFlags(u32::MAX);
    assert_eq!(dirty_flags.sanitized(), SurfaceShadingFlags::ALL);
    let no_ao = SurfaceShadingFlags::DEFAULT_TOON.without(SurfaceShadingFlags::RECEIVE_AO);
    assert!(!no_ao.contains(SurfaceShadingFlags::RECEIVE_AO));
    assert!(no_ao.contains(SurfaceShadingFlags::RECEIVE_SHADOWS));

    // 3. MaterialReceptionWeights 默认值、预设、钳制与标志位门控。
    let def_w = MaterialReceptionWeights::default();
    assert_eq!(def_w, MaterialReceptionWeights::FULL);
    assert!(def_w.is_valid());
    assert_eq!(MaterialReceptionWeights::TOON_FACE.shadow, 0.0);
    assert_eq!(MaterialReceptionWeights::TOON_FACE.ao, 0.0);
    assert_eq!(MaterialReceptionWeights::TOON_FACE.fog, 1.0);
    assert_eq!(MaterialReceptionWeights::TOON_CLOTH.shadow, 0.7);
    assert_eq!(MaterialReceptionWeights::TOON_CLOTH.ao, 0.25);

    let dirty_w = MaterialReceptionWeights::new(f32::NAN, -0.5, 2.5);
    assert!(!dirty_w.is_valid());
    let clean_w = dirty_w.sanitized();
    assert!(clean_w.is_valid());
    assert_eq!(clean_w, MaterialReceptionWeights::new(1.0, 0.0, 1.0));
    assert_eq!(clean_w.ao.to_bits(), 0.0_f32.to_bits());

    let eff = MaterialReceptionWeights::FULL.effective_with_flags(no_ao);
    assert_eq!(eff.shadow, 1.0);
    assert_eq!(eff.ao, 0.0);
    assert_eq!(eff.fog, 1.0);
    let packed = MaterialReceptionWeights::TOON_CLOTH.pack_gpu_vec4(no_ao);
    assert_eq!(packed[0], 0.7);
    assert_eq!(packed[1], 0.0);
    assert_eq!(packed[2], 1.0);
    assert_eq!(packed[3].to_bits(), no_ao.bits());

    // 4. ToonMaterial 确定性默认值、全字段消毒与贴图色彩空间强制规范。
    let def_toon = ToonMaterial::default();
    assert!(def_toon.is_valid());
    assert_eq!(def_toon.cel_bands, 2);
    assert_eq!(def_toon.shading_flags, SurfaceShadingFlags::DEFAULT_TOON);
    assert_eq!(def_toon.reception_weights, MaterialReceptionWeights::FULL);

    let dirty_toon = ToonMaterial {
        base_color: [-1.0, f32::NAN, f32::INFINITY, 2.0],
        shadow_tint: [-0.2, 1.8, f32::NAN],
        cel_bands: 99,
        cel_threshold: f32::NEG_INFINITY,
        cel_smoothness: -0.1,
        specular_color: [-1.0, f32::NAN, 0.5],
        specular_size: 4.0,
        specular_smoothness: f32::NAN,
        specular_intensity: -2.0,
        rim_color: [f32::INFINITY, -0.5, 1.0],
        rim_power: 0.0,
        rim_threshold: 1.5,
        rim_smoothness: -0.3,
        rim_intensity: f32::NAN,
        outline_color: [-0.1, 0.2, f32::NAN, 5.0],
        outline_width: -0.5,
        outline_min_distance: 10.0,
        outline_max_distance: 2.0,
        shading_flags: SurfaceShadingFlags(u32::MAX),
        reception_weights: MaterialReceptionWeights::new(-1.0, f32::INFINITY, -0.0),
        alpha_mode: AlphaMode::Mask { cutoff: f32::NAN },
        double_sided: true,
        base_color_texture: Some(TextureSlot::linear(10)),
        ramp_texture: Some(TextureSlot::linear(11)),
        normal_texture: Some(TextureSlot::srgb(12)),
    };
    assert!(!dirty_toon.is_valid());

    let sanitized_a = dirty_toon.sanitized();
    let sanitized_b = dirty_toon.sanitized();
    assert!(sanitized_a.is_valid());
    assert_eq!(sanitized_a, sanitized_b);
    assert_eq!(sanitized_a.cel_bands, ToonMaterial::MAX_CEL_BANDS);
    assert_eq!(sanitized_a.cel_threshold, 0.5);
    assert_eq!(sanitized_a.cel_smoothness, 0.0);
    assert_eq!(sanitized_a.rim_power, 0.1);
    assert_eq!(sanitized_a.outline_min_distance, 10.0);
    assert_eq!(sanitized_a.outline_max_distance, 10.0);
    assert_eq!(sanitized_a.shading_flags, SurfaceShadingFlags::ALL);
    assert_eq!(
        sanitized_a.reception_weights,
        MaterialReceptionWeights::new(0.0, 1.0, 0.0)
    );
    assert_eq!(sanitized_a.alpha_mode, AlphaMode::Mask { cutoff: 0.5 });
    assert_eq!(
        sanitized_a
            .base_color_texture
            .expect("base color")
            .color_space,
        TextureColorSpace::Srgb
    );
    assert_eq!(
        sanitized_a.ramp_texture.expect("ramp").color_space,
        TextureColorSpace::Srgb
    );
    assert_eq!(
        sanitized_a.normal_texture.expect("normal").color_space,
        TextureColorSpace::Linear
    );

    // JSON 缺省字段反序列化向后兼容。
    let decoded: ToonMaterial =
        serde_json::from_str(r#"{"cel_bands":3}"#).expect("deserialize partial toon material");
    assert_eq!(decoded.cel_bands, 3);
    assert_eq!(decoded.reception_weights, MaterialReceptionWeights::FULL);
    assert!(decoded.is_valid());
}

#[test]
fn filtered_instances_jointly_filter_layer_mask_cast_shadow_and_alpha_mode() {
    let pbr_layer = RenderLayerMask::layer(0);
    let toon_layer = RenderLayerMask::layer(1);
    let combined_layer = pbr_layer | toon_layer;

    let scene_instances = vec![
        // id 1: PBR, Opaque, cast_shadow = true
        SceneInstance::new(
            1,
            MeshId::new(10),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0)),
        )
        .with_layer_mask(pbr_layer)
        .with_pass_bucket(RenderPassBucket::Opaque)
        .with_cast_shadow(true)
        .with_material_handle(MaterialHandle::new(1)),
        // id 2: PBR, Opaque, cast_shadow = false（不应出现在阴影 Pass 中）
        SceneInstance::new(
            2,
            MeshId::new(10),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -8.0)),
        )
        .with_layer_mask(pbr_layer)
        .with_pass_bucket(RenderPassBucket::Opaque)
        .with_cast_shadow(false)
        .with_material_handle(MaterialHandle::new(1)),
        // id 3: Toon, AlphaTest(Mask), cast_shadow = true
        SceneInstance::new(
            3,
            MeshId::new(20),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -4.0)),
        )
        .with_layer_mask(toon_layer)
        .with_pass_bucket(RenderPassBucket::AlphaTest)
        .with_cast_shadow(true)
        .with_material_handle(MaterialHandle::new(2)),
        // id 4: Toon, Transparent(Blend), cast_shadow = true（OpaqueOrMask 阴影过滤应排除）
        SceneInstance::new(
            4,
            MeshId::new(30),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -3.0)),
        )
        .with_layer_mask(toon_layer)
        .with_pass_bucket(RenderPassBucket::Transparent)
        .with_cast_shadow(true)
        .with_material_handle(MaterialHandle::new(3)),
        // id 5: Toon, Opaque, cast_shadow = true, visible = false（不可见必须排除）
        SceneInstance::new(
            5,
            MeshId::new(20),
            Mat4::from_translation(Vec3::new(0.0, 0.0, -6.0)),
        )
        .with_layer_mask(toon_layer)
        .with_pass_bucket(RenderPassBucket::Opaque)
        .with_cast_shadow(true)
        .with_visible(false)
        .with_material_handle(MaterialHandle::new(2)),
    ];

    let mut table = SimpleDrawResourceTable::new();
    table.set_scene_instances(&scene_instances, [0.0, 0.0, 0.0], 100.0, None, 1);
    let src = table.filtered_instances().expect("source");
    let meta = table.filtered_instance_metadata().expect("metadata");

    // 1. 阴影 Pass：combined_layer + cast_shadow_only = true + OpaqueOrMask
    //    命中 id 1 (PBR Opaque) 与 id 3 (Toon Mask)；排除 id 2 (cast_shadow=false)、id 4 (Blend)、id 5 (hidden)。
    let shadow_criteria = InstanceFilterCriteria::new(combined_layer)
        .with_cast_shadow_only(true)
        .with_alpha_filter(Some(AlphaModeFilter::OpaqueOrMask));
    let shadow_plan =
        filter_and_sort_instances_with_criteria(src.entries, Some(meta), &shadow_criteria);
    let shadow_ids: Vec<u32> = shadow_plan
        .matched_entries
        .iter()
        .map(|e| e.instance_id)
        .collect();
    assert_eq!(shadow_ids, vec![1, 3]);
    assert_eq!(shadow_plan.filtered_out_count, 3);
    assert_eq!(shadow_plan.batches.len(), 2);

    // 与 SceneInstance 直接联合过滤结果 100% 一致。
    let direct_shadow = filter_scene_instances_by_layer_and_shadow(
        &scene_instances,
        combined_layer,
        true,
        Some(AlphaModeFilter::OpaqueOrMask),
    );
    let direct_ids: Vec<u32> = direct_shadow.iter().map(|i| i.instance_id).collect();
    assert_eq!(direct_ids, shadow_ids);

    // 2. 反序输入必须产出逐项一致的合批结果（确定性全序）。
    let rev_entries: Vec<RenderableInstanceEntry> = src.entries.iter().copied().rev().collect();
    let rev_meta: Vec<SortedInstanceMetadata> = meta.iter().copied().rev().collect();
    let shadow_plan_rev =
        filter_and_sort_instances_with_criteria(&rev_entries, Some(&rev_meta), &shadow_criteria);
    assert_eq!(shadow_plan_rev, shadow_plan);

    // 3. PBR 不透明 Pass（不要求投射阴影）：命中 id 1 与 id 2 并合并为 1 个同 mesh 同材质批次。
    let pbr_opaque = InstanceFilterCriteria::new(pbr_layer)
        .with_cast_shadow_only(false)
        .with_alpha_filter(Some(AlphaModeFilter::Opaque));
    let pbr_plan = filter_and_sort_instances_with_criteria(src.entries, Some(meta), &pbr_opaque);
    assert_eq!(pbr_plan.matched_entries.len(), 2);
    assert_eq!(pbr_plan.batches.len(), 1);
    assert_eq!(pbr_plan.batches[0].instance_count, 2);

    // 4. 半透明 Blend 过滤：仅命中 id 4。
    let blend_criteria =
        InstanceFilterCriteria::new(combined_layer).with_alpha_filter(Some(AlphaModeFilter::Blend));
    let blend_plan =
        filter_and_sort_instances_with_criteria(src.entries, Some(meta), &blend_criteria);
    let blend_ids: Vec<u32> = blend_plan
        .matched_entries
        .iter()
        .map(|e| e.instance_id)
        .collect();
    assert_eq!(blend_ids, vec![4]);

    // 5. DrawPrimitive 构造器与 serde 往返兼容。
    let prim = DrawPrimitive::shadow_caster_instances(
        combined_layer,
        None,
        Some(AlphaModeFilter::OpaqueOrMask),
    );
    let json = serde_json::to_string(&prim).expect("serialize shadow caster primitive");
    let decoded: DrawPrimitive = serde_json::from_str(&json).expect("deserialize primitive");
    assert_eq!(decoded, prim);

    // 省略新字段的旧版 FilteredSortedInstances JSON 必须默认 cast_shadow_only = false, alpha_filter = None。
    let legacy_json = r#"{"FilteredSortedInstances":{"layer_mask":1,"material_override":null,"pass_bucket":"Opaque","sort_mode":"FrontToBack"}}"#;
    let legacy_decoded: DrawPrimitive =
        serde_json::from_str(legacy_json).expect("deserialize legacy FilteredSortedInstances");
    assert_eq!(
        legacy_decoded,
        DrawPrimitive::filtered_sorted_instances(
            RenderLayerMask::DEFAULT,
            None,
            Some(RenderPassBucket::Opaque),
            DrawSortMode::FrontToBack,
        )
    );
}

#[test]
fn toon_shading_slang_module_is_pure_math_zero_binding_and_compiles_with_lighting_and_camera() {
    let modules_root = builtin_slang_module_root();
    let toon_path = modules_root.join("unbound").join("toon_shading.slang");
    assert!(
        toon_path.is_file(),
        "missing shared module: {}",
        toon_path.display()
    );

    let source = fs::read_to_string(&toon_path).expect("read toon_shading.slang");
    let code_only: String = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(code_only.contains("module toon_shading;"));
    assert!(
        !source.contains("[[vk::binding") && !code_only.contains("vk::binding"),
        "shared module must not declare [[vk::binding]]"
    );
    assert!(
        !source.contains("[[vk::push_constant") && !code_only.contains("vk::push_constant"),
        "shared module must not declare [[vk::push_constant]]"
    );
    assert!(
        !code_only.contains("ddx(")
            && !code_only.contains("ddy(")
            && !code_only.contains("fwidth(")
    );
    for symbol in [
        "struct ToonMaterialParams",
        "toon_cel_ramp_multiband",
        "toon_stepped_specular",
        "toon_rim_light",
        "toon_clamped_outline_width",
        "toon_extrude_outline_world_pos",
        "toon_shade_directional",
    ] {
        assert!(
            source.contains(symbol),
            "toon_shading.slang must export `{symbol}`"
        );
    }

    let Ok(toolchain) = SlangcToolchain::discover() else {
        // 离线环境未安装 slangc 时跳过真实编译步骤，静态纯数学与零绑定校验已完成。
        return;
    };

    let dir = TempTestDir::new("toon_slang_contract");

    // 1. 独立片元着色器同时 import unbound.toon_shading、unbound.lighting 与 unbound.camera。
    let frag_path = dir.path.join("mixed_toon_test.frag.slang");
    fs::write(
        &frag_path,
        r#"
import unbound.camera;
import unbound.lighting;
import unbound.toon_shading;

[[vk::binding(0, 0)]] ConstantBuffer<CameraUniform> g_camera;
[[vk::binding(1, 0)]] ConstantBuffer<LightBuffer> g_lights;
[[vk::binding(0, 1)]] ConstantBuffer<ToonMaterialParams> g_toon_mat;

struct FsIn {
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 world_normal : TEXCOORD1;
};

[shader("fragment")]
float4 fs_main(FsIn input) : SV_Target0 {
    float3 v = view_direction(g_camera, input.world_pos);
    LightSample sun = sample_directional_light(g_lights.directional_lights[0]);
    float3 shaded = toon_shade_directional(
        g_toon_mat,
        input.world_normal,
        v,
        sun.dir_to_light,
        sun.radiance,
        float3(0.15, 0.16, 0.2),
        0.5,
        0.6
    );
    uint flags = asuint(g_toon_mat.reception_weights.w);
    float fog = toon_apply_fog_reception(0.25, g_toon_mat.reception_weights.z, flags);
    float3 final_rgb = lerp(shaded, float3(0.6, 0.7, 0.8), fog);
    return float4(final_rgb, g_toon_mat.base_color.w);
}
"#,
    )
    .expect("write toon frag shader");

    let frag_out = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: frag_path,
            stage: ShaderStage::Fragment,
            entry_point: "fs_main".to_owned(),
            source_label: "mixed_toon_test.frag.slang".to_owned(),
            include_dirs: vec![modules_root.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv: false,
        })
        .expect("compile toon fragment shader with unbound.toon_shading + lighting + camera");
    assert!(!frag_out.module.spirv_words.is_empty());

    // 2. 独立描边顶点着色器同时 import unbound.toon_shading 与 unbound.camera。
    let vert_path = dir.path.join("mixed_toon_outline_test.vert.slang");
    fs::write(
        &vert_path,
        r#"
import unbound.camera;
import unbound.toon_shading;

[[vk::binding(0, 0)]] ConstantBuffer<CameraUniform> g_camera;
[[vk::binding(0, 1)]] ConstantBuffer<ToonMaterialParams> g_toon_mat;

struct VsIn {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 smooth_normal : NORMAL;
};

struct VsOut {
    float4 clip_pos : SV_Position;
};

[shader("vertex")]
VsOut vs_outline(VsIn input) {
    VsOut out_v;
    float3 cam_pos = camera_position(g_camera);
    float3 extruded = toon_extrude_outline_world_pos(
        input.position,
        input.smooth_normal,
        cam_pos,
        g_toon_mat.outline_params.x,
        g_toon_mat.outline_params.y,
        g_toon_mat.outline_params.z
    );
    out_v.clip_pos = world_to_clip(g_camera, extruded);
    return out_v;
}
"#,
    )
    .expect("write toon outline vert shader");

    let vert_out = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: vert_path,
            stage: ShaderStage::Vertex,
            entry_point: "vs_outline".to_owned(),
            source_label: "mixed_toon_outline_test.vert.slang".to_owned(),
            include_dirs: vec![modules_root],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv: false,
        })
        .expect("compile toon outline vertex shader with unbound.toon_shading + camera");
    assert!(!vert_out.module.spirv_words.is_empty());
}
