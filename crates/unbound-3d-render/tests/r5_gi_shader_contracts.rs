use core::mem::{align_of, offset_of, size_of};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;
use unbound_3d_render::contract::shader_pipeline::ShaderStage;
use unbound_3d_render::sh9::{GpuSh9Probe, GpuSh9VolumeDesc};
use unbound_3d_render::shader_toolchain::{
    SlangOptimizationLevel, SlangcCompileRequest, SlangcToolchain, builtin_slang_module_root,
};

fn slangc_is_required() -> bool {
    std::env::var("UNBOUND_REQUIRE_SLANGC")
        .map(|value| {
            let trimmed = value.trim();
            !trimmed.is_empty() && trimmed != "0"
        })
        .unwrap_or(false)
}

fn discover_slangc_or_skip() -> Option<SlangcToolchain> {
    match SlangcToolchain::discover() {
        Ok(toolchain) => Some(toolchain),
        Err(err) if slangc_is_required() => {
            panic!("UNBOUND_REQUIRE_SLANGC is set, but SlangcToolchain::discover() failed: {err}");
        }
        Err(_) => None,
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct ContractGpuBvhNode {
    aabb_min: [f32; 3],
    left_or_first: u32,
    aabb_max: [f32; 3],
    count_or_right: u32,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct ContractGpuBvhTri {
    v0: [f32; 3],
    material_id: u32,
    e1: [f32; 3],
    flags: u32,
    e2: [f32; 3],
    _pad: u32,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct ContractGpuBvhInstance {
    world_to_local: [[f32; 4]; 4],
    local_to_world: [[f32; 4]; 4],
    blas_root_node: u32,
    vbo_ssbo_handle: u32,
    ibo_ssbo_handle: u32,
    index_offset: u32,
    material_slot: u32,
    flags: u32,
    vertex_offset: u32,
    prim_count: u32,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct ContractDdgiShadeParams {
    sun_dir: [f32; 3],
    sun_intensity: f32,
    sun_color: [f32; 3],
    sky_intensity: f32,
    sky_zenith: [f32; 3],
    _pad0: f32,
    sky_horizon: [f32; 3],
    back_face_weight: f32,
}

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

fn find_parameter<'a>(root: &'a Value, name: &str) -> &'a Value {
    root["parameters"]
        .as_array()
        .expect("reflection parameters array")
        .iter()
        .find(|p| p["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("missing reflection parameter `{name}`"))
}

fn assert_buffer_struct_layout(
    param: &Value,
    expected_stride: u64,
    expected_alignment: u64,
    expected_fields: &[(&str, u64)],
) {
    let type_obj = &param["type"];
    let struct_type = if type_obj["resultType"]["fields"].is_array() {
        &type_obj["resultType"]
    } else if type_obj["elementVarLayout"]["type"]["fields"].is_array() {
        &type_obj["elementVarLayout"]["type"]
    } else if type_obj["elementType"]["fields"].is_array() {
        &type_obj["elementType"]
    } else {
        panic!("missing struct reflection layout for parameter: {param}");
    };

    let uniform_size_entry = struct_type["sizes"]
        .as_array()
        .and_then(|arr| arr.iter().find(|s| s["kind"].as_str() == Some("uniform")));

    let actual_stride = uniform_size_entry
        .and_then(|s| s["value"].as_u64())
        .or_else(|| type_obj["elementVarLayout"]["binding"]["size"].as_u64())
        .unwrap_or_else(|| panic!("missing struct byte size in reflection: {param}"));
    assert_eq!(
        actual_stride, expected_stride,
        "unexpected byte size for parameter `{}`",
        param["name"]
    );

    if let Some(actual_alignment) = uniform_size_entry.and_then(|s| s["alignment"].as_u64()) {
        assert_eq!(
            actual_alignment, expected_alignment,
            "unexpected alignment for parameter `{}`",
            param["name"]
        );
    }

    let fields = struct_type["fields"]
        .as_array()
        .unwrap_or_else(|| panic!("missing struct fields in reflection: {param}"));
    for &(field_name, expected_offset) in expected_fields {
        let field = fields
            .iter()
            .find(|f| f["name"].as_str() == Some(field_name))
            .unwrap_or_else(|| panic!("missing field `{field_name}` in reflection: {param}"));
        let actual_offset = field["binding"]["offset"]
            .as_u64()
            .unwrap_or_else(|| panic!("missing offset for field `{field_name}`: {field}"));
        assert_eq!(
            actual_offset, expected_offset,
            "unexpected offset for `{}.{field_name}`",
            param["name"]
        );
    }
}

#[test]
fn frozen_gpu_struct_layouts_match_rust_abi_contracts() {
    assert_eq!(size_of::<ContractGpuBvhNode>(), 32);
    assert_eq!(align_of::<ContractGpuBvhNode>(), 16);
    assert_eq!(offset_of!(ContractGpuBvhNode, aabb_min), 0x00);
    assert_eq!(offset_of!(ContractGpuBvhNode, left_or_first), 0x0C);
    assert_eq!(offset_of!(ContractGpuBvhNode, aabb_max), 0x10);
    assert_eq!(offset_of!(ContractGpuBvhNode, count_or_right), 0x1C);

    assert_eq!(size_of::<ContractGpuBvhTri>(), 48);
    assert_eq!(align_of::<ContractGpuBvhTri>(), 16);
    assert_eq!(offset_of!(ContractGpuBvhTri, v0), 0x00);
    assert_eq!(offset_of!(ContractGpuBvhTri, material_id), 0x0C);
    assert_eq!(offset_of!(ContractGpuBvhTri, e1), 0x10);
    assert_eq!(offset_of!(ContractGpuBvhTri, flags), 0x1C);
    assert_eq!(offset_of!(ContractGpuBvhTri, e2), 0x20);
    assert_eq!(offset_of!(ContractGpuBvhTri, _pad), 0x2C);

    assert_eq!(size_of::<ContractGpuBvhInstance>(), 160);
    assert_eq!(align_of::<ContractGpuBvhInstance>(), 16);
    assert_eq!(offset_of!(ContractGpuBvhInstance, world_to_local), 0x00);
    assert_eq!(offset_of!(ContractGpuBvhInstance, local_to_world), 0x40);
    assert_eq!(offset_of!(ContractGpuBvhInstance, blas_root_node), 0x80);
    assert_eq!(offset_of!(ContractGpuBvhInstance, vbo_ssbo_handle), 0x84);
    assert_eq!(offset_of!(ContractGpuBvhInstance, ibo_ssbo_handle), 0x88);
    assert_eq!(offset_of!(ContractGpuBvhInstance, index_offset), 0x8C);
    assert_eq!(offset_of!(ContractGpuBvhInstance, material_slot), 0x90);
    assert_eq!(offset_of!(ContractGpuBvhInstance, flags), 0x94);
    assert_eq!(offset_of!(ContractGpuBvhInstance, vertex_offset), 0x98);
    assert_eq!(offset_of!(ContractGpuBvhInstance, prim_count), 0x9C);

    assert_eq!(size_of::<ContractDdgiShadeParams>(), 64);
    assert_eq!(align_of::<ContractDdgiShadeParams>(), 16);
    assert_eq!(offset_of!(ContractDdgiShadeParams, sun_dir), 0x00);
    assert_eq!(offset_of!(ContractDdgiShadeParams, sun_intensity), 0x0C);
    assert_eq!(offset_of!(ContractDdgiShadeParams, sun_color), 0x10);
    assert_eq!(offset_of!(ContractDdgiShadeParams, sky_intensity), 0x1C);
    assert_eq!(offset_of!(ContractDdgiShadeParams, sky_zenith), 0x20);
    assert_eq!(offset_of!(ContractDdgiShadeParams, _pad0), 0x2C);
    assert_eq!(offset_of!(ContractDdgiShadeParams, sky_horizon), 0x30);
    assert_eq!(offset_of!(ContractDdgiShadeParams, back_face_weight), 0x3C);

    assert_eq!(size_of::<GpuSh9Probe>(), 112);
    assert_eq!(align_of::<GpuSh9Probe>(), 16);
    assert_eq!(size_of::<GpuSh9VolumeDesc>(), 64);
    assert_eq!(align_of::<GpuSh9VolumeDesc>(), 16);
}

#[test]
fn r5_gi_slang_modules_are_binding_agnostic_and_export_frozen_symbols() {
    let modules_root = builtin_slang_module_root();
    let unbound_dir = modules_root.join("unbound");

    let module_checks: &[(&str, &str, &[&str])] = &[
        (
            "sw_bvh.slang",
            "module sw_bvh;",
            &[
                "public struct GpuBvhNode",
                "public struct GpuBvhTri",
                "public struct GpuBvhInstance",
                "public struct SwBvhHit",
                "public SwBvhHit sw_bvh_trace_ray(",
                "public bool trace_sw_bvh(",
            ],
        ),
        (
            "ddgi_shade.slang",
            "module ddgi_shade;",
            &[
                "public struct DdgiHitInfo",
                "public struct DdgiShadeParams",
                "public float4 ddgi_shade_hit(",
            ],
        ),
        (
            "gi.slang",
            "module gi;",
            &[
                "public struct GpuSh9Probe",
                "public struct EnvironmentConstants",
                "public float3 eval_sh9_irradiance(",
                "public float3 eval_sh9_ambient_l0(",
                "public float3 eval_sh9_dominant_direction(",
                "public float3 eval_ibl_multiscatter_brdf(",
                "public struct GpuSh9VolumeDesc",
                "public struct IndirectDiffuseSample",
                "public float sh9_volume_edge_weight(",
                "public DdgiIndirectDiffuseDetail eval_ddgi_indirect_diffuse_detailed(",
                "public IndirectDiffuseSample eval_ddgi_indirect_diffuse(",
                "public float3 blend_ssgi_energy_conserving(",
            ],
        ),
    ];

    for &(file_name, module_decl, symbols) in module_checks {
        let path = unbound_dir.join(file_name);
        assert!(path.is_file(), "missing module: {}", path.display());
        let source = fs::read_to_string(&path).expect("read slang module");
        let code_only: String = source
            .lines()
            .map(|line| line.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            code_only.contains(module_decl),
            "{file_name} must declare `{module_decl}`"
        );
        assert!(
            !source.contains("[[vk::binding") && !code_only.contains("vk::binding"),
            "{file_name} must not declare [[vk::binding]]"
        );
        assert!(
            !source.contains("[[vk::push_constant") && !code_only.contains("vk::push_constant"),
            "{file_name} must not declare [[vk::push_constant]]"
        );
        for &symbol in symbols {
            assert!(
                code_only.contains(symbol),
                "{file_name} must export `{symbol}`"
            );
        }
        if file_name == "gi.slang" {
            assert!(
                !code_only.contains("GiSh9VolumeDesc"),
                "gi.slang must not export deprecated `GiSh9VolumeDesc`"
            );
            assert!(
                !code_only.contains("eval_sh9_volume_indirect_diffuse"),
                "gi.slang must not export deprecated `eval_sh9_volume_indirect_diffuse`"
            );
        }
    }
}

#[test]
fn r5_gi_slang_contracts_compile_validate_spirv_and_match_reflection_layout() {
    let Some(toolchain) = discover_slangc_or_skip() else {
        return;
    };

    let modules_root = builtin_slang_module_root();
    let validate_spirv = toolchain.spirv_val_path().is_some();
    let dir = TempTestDir::new("r5_gi_contracts");

    let comp_path = dir.path.join("r5_gi_contract_probe.comp.slang");
    fs::write(
        &comp_path,
        r#"
import unbound.sw_bvh;
import unbound.ddgi_shade;
import unbound.gi;
import unbound.gi_sh9_volume;

[[vk::binding(0, 0)]] StructuredBuffer<GpuBvhNode> g_nodes;
[[vk::binding(1, 0)]] StructuredBuffer<GpuBvhTri> g_tris;
[[vk::binding(2, 0)]] ConstantBuffer<DdgiShadeParams> g_ddgi_params;
[[vk::binding(3, 0)]] ConstantBuffer<GpuSh9VolumeDesc> g_gi_sh9_vol;
[[vk::binding(4, 0)]] StructuredBuffer<GpuSh9Probe> g_sh9_probes;
[[vk::binding(5, 0)]] ConstantBuffer<EnvironmentConstants> g_env;
[[vk::binding(6, 0)]] RWStructuredBuffer<float4> g_out;
[[vk::binding(0, 1)]] Texture2D g_textures[];
[[vk::binding(1, 1)]] SamplerState g_samplers[];
[[vk::binding(2, 1)]] RWByteAddressBuffer g_storage_buffers[];

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    GpuBvhNode n0 = g_nodes[0];
    GpuBvhTri t0 = g_tris[0];
    SwBvhHit hit = sw_bvh_trace_ray(
        0u,
        1u,
        n0.left_or_first,
        n0.aabb_min,
        normalize(t0.e1 + float3(0.0, 1.0, 0.0)),
        0.001,
        100.0
    );

    DdgiHitInfo hit_info;
    hit_info.hit = hit.hit;
    hit_info.t = hit.t;
    hit_info.world_pos = t0.v0;
    hit_info.world_normal = hit.world_normal;
    hit_info.albedo = float3(0.5, 0.5, 0.5);
    hit_info.emissive = float3(0.0, 0.0, 0.0);
    hit_info.material_id = hit.material_id;
    hit_info.back_face = false;
    float4 shaded = ddgi_shade_hit(hit_info, float3(0.0, 1.0, 0.0), g_ddgi_params);

    GpuSh9Probe probe = sample_sh9_volume(
        g_gi_sh9_vol,
        g_sh9_probes,
        t0.v0,
        hit.world_normal,
        g_sh9_probes[0]
    );
    float edge_w = sh9_volume_edge_weight(g_gi_sh9_vol, t0.v0);
    float3 sh9_irr = eval_sh9_irradiance(probe, hit.world_normal);
    float3 sh9_l0 = eval_sh9_ambient_l0(probe);
    float3 sh9_dom = eval_sh9_dominant_direction(probe);
    float3 ibl = eval_ibl_multiscatter_brdf(
        float3(0.04),
        0.0,
        float3(0.8),
        float2(0.5, 0.5),
        sh9_irr,
        sh9_l0
    );

    IndirectDiffuseSample ddgi_sample = eval_ddgi_indirect_diffuse(
        g_textures,
        g_samplers,
        g_storage_buffers,
        g_env.env_id_a,
        g_env.env_id_b,
        g_env.env_sampler_id,
        g_env.probe_buffer_handle,
        t0.v0,
        sh9_dom,
        float3(0.0, 0.0, 1.0),
        float3(0.0, 0.0, 0.0),
        float3(2.0, 2.0, 2.0),
        uint3(4u, 4u, 4u),
        uint3(0u, 0u, 0u),
        0.05,
        0.15
    );
    float3 blended = blend_ssgi_energy_conserving(
        ibl + ddgi_sample.irradiance * edge_w,
        shaded.rgb,
        0.5
    );

    g_out[tid.x] = float4(
        blended,
        shaded.w + float(ddgi_sample.source_kind)
    );
}
"#,
    )
    .expect("write compute contract shader");

    let comp_out = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: comp_path,
            stage: ShaderStage::Compute,
            entry_point: "cs_main".to_owned(),
            source_label: "r5_gi_contract_probe.comp.slang".to_owned(),
            include_dirs: vec![modules_root.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv,
        })
        .expect("compile compute shader against R5 GI contracts");
    assert!(!comp_out.module.spirv_words.is_empty());

    let refl: Value =
        serde_json::from_str(&comp_out.raw_reflection_json).expect("parse slang reflection json");

    assert_buffer_struct_layout(
        find_parameter(&refl, "g_nodes"),
        32,
        16,
        &[
            ("aabb_min", 0),
            ("left_or_first", 12),
            ("aabb_max", 16),
            ("count_or_right", 28),
        ],
    );
    assert_buffer_struct_layout(
        find_parameter(&refl, "g_tris"),
        48,
        16,
        &[
            ("v0", 0),
            ("material_id", 12),
            ("e1", 16),
            ("flags", 28),
            ("e2", 32),
            ("_pad", 44),
        ],
    );
    assert_buffer_struct_layout(
        find_parameter(&refl, "g_ddgi_params"),
        64,
        16,
        &[
            ("sun_dir", 0),
            ("sun_intensity", 12),
            ("sun_color", 16),
            ("sky_intensity", 28),
            ("sky_zenith", 32),
            ("_pad0", 44),
            ("sky_horizon", 48),
            ("back_face_weight", 60),
        ],
    );
    assert_buffer_struct_layout(
        find_parameter(&refl, "g_gi_sh9_vol"),
        64,
        16,
        &[
            ("aabb_min", 0),
            ("blend_distance", 12),
            ("inv_cell_size", 16),
            ("priority", 28),
            ("grid_dims", 32),
            ("probe_offset", 44),
            ("probe_buffer_handle", 48),
            ("flags", 52),
            ("reserved", 56),
        ],
    );
    assert_buffer_struct_layout(
        find_parameter(&refl, "g_sh9_probes"),
        112,
        16,
        &[
            ("r_l0_l1", 0),
            ("r_l2_a", 16),
            ("g_l0_l1", 32),
            ("g_l2_a", 48),
            ("b_l0_l1", 64),
            ("b_l2_a", 80),
            ("rgb_l2_8_validity", 96),
        ],
    );
    assert_buffer_struct_layout(
        find_parameter(&refl, "g_env"),
        64,
        16,
        &[
            ("env_id_a", 0),
            ("env_id_b", 4),
            ("sh9_id_a", 8),
            ("sh9_id_b", 12),
            ("brdf_lut_id", 16),
            ("brdf_sampler_id", 20),
            ("env_sampler_id", 24),
            ("flags", 28),
            ("env_blend", 32),
            ("max_prefilter_lod", 36),
            ("probe_buffer_handle", 40),
            ("probe_count", 44),
            ("sh9_volume_buffer_handle", 48),
            ("sh9_volume_count", 52),
            ("_pad0", 56),
            ("_pad1", 60),
        ],
    );

    let frag_path = dir.path.join("r5_gi_contract_probe.frag.slang");
    fs::write(
        &frag_path,
        r#"
import unbound.ddgi_shade;
import unbound.gi;
import unbound.gi_sh9_volume;

[[vk::binding(0, 0)]] ConstantBuffer<DdgiShadeParams> g_ddgi_params;
[[vk::binding(1, 0)]] ConstantBuffer<GpuSh9VolumeDesc> g_gi_sh9_vol;
[[vk::binding(2, 0)]] StructuredBuffer<GpuSh9Probe> g_sh9_probes;
[[vk::binding(0, 1)]] Texture2D g_textures[];
[[vk::binding(1, 1)]] SamplerState g_samplers[];
[[vk::binding(2, 1)]] ByteAddressBuffer g_storage_buffers[];

struct FsIn {
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 world_normal : TEXCOORD1;
};

[shader("fragment")]
float4 fs_main(FsIn input) : SV_Target0 {
    GpuSh9Probe vol_probe = sample_sh9_volume(
        g_gi_sh9_vol,
        g_sh9_probes,
        input.world_pos,
        input.world_normal,
        g_sh9_probes[0]
    );
    float3 vol_irr = eval_sh9_irradiance(vol_probe, input.world_normal);
    IndirectDiffuseSample ddgi_s = eval_ddgi_indirect_diffuse(
        g_textures,
        g_samplers,
        g_storage_buffers,
        1u,
        2u,
        3u,
        4u,
        input.world_pos,
        input.world_normal,
        float3(0.0, 0.0, 1.0),
        float3(0.0, 0.0, 0.0),
        float3(1.0, 1.0, 1.0),
        uint3(2u, 2u, 2u),
        uint3(0u, 0u, 0u),
        0.02,
        0.1
    );
    DdgiHitInfo hit;
    hit.hit = true;
    hit.t = 3.0;
    hit.world_pos = input.world_pos;
    hit.world_normal = input.world_normal;
    hit.albedo = float3(0.6, 0.5, 0.4);
    hit.emissive = float3(0.0);
    hit.material_id = 0u;
    hit.back_face = true;
    float4 back_shaded = ddgi_shade_hit(hit, float3(0.0, -1.0, 0.0), g_ddgi_params);
    float3 blended = blend_ssgi_energy_conserving(
        vol_irr + ddgi_s.irradiance,
        back_shaded.rgb,
        0.25
    );
    return float4(blended, back_shaded.w);
}
"#,
    )
    .expect("write fragment contract shader");

    let frag_out = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: frag_path,
            stage: ShaderStage::Fragment,
            entry_point: "fs_main".to_owned(),
            source_label: "r5_gi_contract_probe.frag.slang".to_owned(),
            include_dirs: vec![modules_root],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv,
        })
        .expect("compile fragment shader against R5 GI contracts");
    assert!(!frag_out.module.spirv_words.is_empty());
}
