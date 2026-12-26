use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use unbound_3d_core::{CullMode, FrontFace};

use crate::contract::{
    BlendState, CanvasFormat, ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PolygonMode,
    PrimitiveTopology, ShaderBindingKind, ShaderPipelineDesc, ShaderReflectionDesc, ShaderStage,
    StencilState, VertexInputLayout,
};
use crate::shader_toolchain::{
    DiagnosticSeverity, SPIRV_MAGIC_NUMBER, ShaderHotReloader, ShaderReloadEvent,
    ShaderReloadPolicy, ShaderToolchainError, ShaderWatchSpec, SlangOptimizationLevel,
    SlangcCompileRequest, SlangcToolchain, builtin_slang_module_root, load_spirv_module_from_files,
    save_reflection_desc_to_file, spirv_words_to_bytes, stage_mask_for,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn parse_require_slangc_env(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .is_some_and(|trimmed| !trimmed.is_empty() && trimmed != "0")
}

fn slangc_is_required() -> bool {
    parse_require_slangc_env(std::env::var("UNBOUND_REQUIRE_SLANGC").ok().as_deref())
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

#[test]
fn parse_require_slangc_env_accepts_non_empty_non_zero_values() {
    assert!(!parse_require_slangc_env(None));
    assert!(!parse_require_slangc_env(Some("")));
    assert!(!parse_require_slangc_env(Some("   ")));
    assert!(!parse_require_slangc_env(Some("0")));
    assert!(!parse_require_slangc_env(Some(" 0 ")));
    assert!(parse_require_slangc_env(Some("1")));
    assert!(parse_require_slangc_env(Some(" 1 ")));
    assert!(parse_require_slangc_env(Some("true")));
}

struct TestTempDir {
    path: PathBuf,
}

impl TestTempDir {
    fn new(prefix: &str) -> Self {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "unbound_3d_{prefix}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&path).expect("create test temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn runtime_loads_prebuilt_spirv_and_reflection_without_slangc() {
    let dir = TestTempDir::new("prebuilt_spirv_load");
    let comp_spv = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("shaders")
        .join("bindless_e2e.comp.spv");
    let comp_refl_path = dir.path().join("bindless_e2e.comp.refl.json");
    let refl = ShaderReflectionDesc {
        push_constant_size: 16,
        workgroup_size: [1, 1, 1],
        bindings: vec![
            crate::contract::ShaderBindingDesc {
                set: 0,
                binding: 0,
                kind: ShaderBindingKind::StorageBuffer,
                count: 1,
                stage_mask: stage_mask_for(ShaderStage::Compute),
            },
            crate::contract::ShaderBindingDesc {
                set: 1,
                binding: 0,
                kind: ShaderBindingKind::SampledImage,
                count: 0,
                stage_mask: stage_mask_for(ShaderStage::Compute),
            },
        ],
    };
    save_reflection_desc_to_file(&comp_refl_path, &refl).expect("save reflection fixture");

    let comp = load_spirv_module_from_files(
        ShaderStage::Compute,
        "main",
        "bindless_e2e.comp",
        &comp_spv,
        &comp_refl_path,
    )
    .expect("load prebuilt bindless_e2e.comp SPIR-V and reflection");

    assert_eq!(comp.spirv_words[0], SPIRV_MAGIC_NUMBER);
    assert_eq!(comp.reflection.push_constant_size, 16);
    assert_eq!(comp.reflection.workgroup_size, [1, 1, 1]);
    assert!(
        comp.reflection
            .bindings
            .iter()
            .any(|b| b.set == 0 && b.binding == 0 && b.kind == ShaderBindingKind::StorageBuffer)
    );
    assert!(
        comp.reflection
            .bindings
            .iter()
            .any(|b| b.set == 1 && b.binding == 0 && b.kind == ShaderBindingKind::SampledImage)
    );

    let pipeline = ShaderPipelineDesc::Compute(ComputePipelineDesc {
        compute_shader: comp,
        workgroup_size: [1, 1, 1],
        push_constant_size: 16,
    });
    assert!(pipeline.validate().is_ok());
}

#[test]
fn roundtrips_spirv_and_reflection_files_deterministically() {
    let dir = TestTempDir::new("spirv_roundtrip");
    let spv_path = dir.path().join("custom.comp.spv");
    let refl_path = dir.path().join("custom.comp.refl.json");

    let words = vec![SPIRV_MAGIC_NUMBER, 0x0001_0600, 0, 32, 0];
    fs::write(&spv_path, spirv_words_to_bytes(&words)).expect("write spv");
    let refl = ShaderReflectionDesc {
        push_constant_size: 16,
        workgroup_size: [8, 8, 1],
        bindings: Vec::new(),
    };
    save_reflection_desc_to_file(&refl_path, &refl).expect("write reflection");

    let loaded = load_spirv_module_from_files(
        ShaderStage::Compute,
        "cs_main",
        "custom.comp",
        &spv_path,
        &refl_path,
    )
    .expect("load compute module");
    assert_eq!(loaded.spirv_words, words);
    assert_eq!(loaded.reflection, refl);
}

#[test]
fn end_to_end_compiles_scratch_and_unbound_module_shaders_when_slangc_available() {
    let Some(toolchain) = discover_slangc_or_skip() else {
        return;
    };

    let dir = TestTempDir::new("slangc_e2e");
    let modules_root = builtin_slang_module_root();
    assert!(modules_root.join("unbound").join("camera.slang").is_file());
    assert!(
        modules_root
            .join("unbound")
            .join("lighting.slang")
            .is_file()
    );
    assert!(
        modules_root
            .join("unbound")
            .join("skinning.slang")
            .is_file()
    );
    assert!(
        modules_root
            .join("unbound")
            .join("bindless.slang")
            .is_file()
    );

    let scratch_vert = dir.path().join("scratch.vert.slang");
    fs::write(
        &scratch_vert,
        r#"
struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut vs_main(uint vid : SV_VertexID) {
    VsOut out_v;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    out_v.uv = uv;
    out_v.pos = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return out_v;
}
"#,
    )
    .expect("write scratch vert");

    let scratch_frag = dir.path().join("scratch.frag.slang");
    fs::write(
        &scratch_frag,
        r#"
struct ScratchPc {
    float4 tint;
};

[[vk::push_constant]]
ScratchPc pc;

[shader("fragment")]
float4 fs_main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    return float4(uv, 0.5, 1.0) * pc.tint;
}
"#,
    )
    .expect("write scratch frag");

    let scratch_comp = dir.path().join("scratch.comp.slang");
    fs::write(
        &scratch_comp,
        r#"
struct CompPc {
    uint count;
    float scale;
};

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> out_buf;
[[vk::push_constant]] CompPc pc;

[shader("compute")]
[numthreads(8, 4, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x < pc.count) {
        out_buf[tid.x] = float4(float(tid.x) * pc.scale, 1.0, 0.0, 1.0);
    }
}
"#,
    )
    .expect("write scratch comp");

    let validate = toolchain.spirv_val_path().is_some();
    let vert_art = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: scratch_vert,
            stage: ShaderStage::Vertex,
            entry_point: "vs_main".to_owned(),
            source_label: "scratch.vert".to_owned(),
            include_dirs: Vec::new(),
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::None,
            validate_spirv: validate,
        })
        .expect("compile scratch vertex");
    let frag_art = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: scratch_frag,
            stage: ShaderStage::Fragment,
            entry_point: "fs_main".to_owned(),
            source_label: "scratch.frag".to_owned(),
            include_dirs: Vec::new(),
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::None,
            validate_spirv: validate,
        })
        .expect("compile scratch fragment");
    let comp_art = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: scratch_comp,
            stage: ShaderStage::Compute,
            entry_point: "cs_main".to_owned(),
            source_label: "scratch.comp".to_owned(),
            include_dirs: Vec::new(),
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::None,
            validate_spirv: validate,
        })
        .expect("compile scratch compute");

    assert_eq!(frag_art.module.reflection.push_constant_size, 16);
    assert_eq!(comp_art.module.reflection.workgroup_size, [8, 4, 1]);
    assert_eq!(comp_art.module.reflection.push_constant_size, 8);
    assert_eq!(comp_art.module.reflection.bindings.len(), 1);
    assert_eq!(
        comp_art.module.reflection.bindings[0].kind,
        ShaderBindingKind::StorageBuffer
    );

    let scratch_gfx = ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: vert_art.module,
        fragment_shader: Some(frag_art.module),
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
    });
    assert!(scratch_gfx.validate().is_ok());

    let scratch_cmp = ShaderPipelineDesc::compute(ComputePipelineDesc {
        workgroup_size: comp_art.module.reflection.workgroup_size,
        push_constant_size: comp_art.module.reflection.push_constant_size,
        compute_shader: comp_art.module,
    });
    assert!(scratch_cmp.validate().is_ok());

    let modular_vert = dir.path().join("modular_skinned.vert.slang");
    fs::write(
        &modular_vert,
        r#"
import unbound.camera;
import unbound.skinning;

[[vk::binding(0, 0)]] ConstantBuffer<CameraUniform> u_cam;
[[vk::binding(1, 0)]] StructuredBuffer<SkinMat3x4> u_skin;

struct VsIn {
    [[vk::location(0)]] float3 pos : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float4 tangent : TANGENT;
    [[vk::location(3)]] uint4 joints : BLENDINDICES0;
    [[vk::location(4)]] float4 weights : BLENDWEIGHT0;
};

struct VsOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 world_normal : TEXCOORD1;
};

[shader("vertex")]
VsOut vs_main(VsIn input) {
    SkinnedPose pose = skin_vertex_pose(
        u_skin, 0, input.joints, input.weights,
        input.pos, input.normal, input.tangent
    );
    VsOut out_v;
    out_v.world_pos = pose.position;
    out_v.world_normal = pose.normal;
    out_v.pos = world_to_clip(u_cam, pose.position);
    return out_v;
}
"#,
    )
    .expect("write modular vert");

    let modular_frag = dir.path().join("modular_toon.frag.slang");
    fs::write(
        &modular_frag,
        r#"
import unbound.camera;
import unbound.lighting;
import unbound.bindless;

struct ToonMaterial {
    float4 base_color;
    uint albedo_tex;
    uint sampler_id;
    float cel_threshold;
    float rim_power;
};

struct ToonPc {
    uint material_handle;
};

[[vk::binding(0, 0)]] ConstantBuffer<CameraUniform> u_cam;
[[vk::binding(1, 0)]] ConstantBuffer<DirectionalLight> u_sun;
[[vk::binding(2, 0)]] StructuredBuffer<ToonMaterial> u_materials;
[[vk::binding(0, 1)]] Texture2D u_textures[];
[[vk::binding(1, 1)]] SamplerState u_samplers[];
[[vk::push_constant]] ToonPc pc;

[shader("fragment")]
float4 fs_main(
    [[vk::location(0)]] float3 world_pos : TEXCOORD0,
    [[vk::location(1)]] float3 world_normal : TEXCOORD1
) : SV_Target0 {
    ToonMaterial fallback_mat = { float4(1.0, 1.0, 1.0, 1.0), INVALID_BINDLESS_HANDLE, INVALID_BINDLESS_HANDLE, 0.45, 3.0 };
    ToonMaterial mat = load_bindless_material(u_materials, pc.material_handle, fallback_mat);
    float3 n = safe_normalize(world_normal, float3(0.0, 1.0, 0.0));
    float3 v = view_direction(u_cam, world_pos);
    float3 l = safe_normalize(u_sun.dir_intensity.xyz, float3(0.0, 1.0, 0.0));
    float band = cel_ramp_2band(half_lambert_diffuse(n, l), mat.cel_threshold, 0.06);
    float rim = rim_light(n, v, mat.rim_power);
    float4 tex = sample_bindless_2d(u_textures, u_samplers, mat.albedo_tex, mat.sampler_id, world_pos.xy, mat.base_color);
    return float4(tex.rgb * (0.25 + 0.75 * band) + rim * 0.2, tex.a);
}
"#,
    )
    .expect("write modular frag");

    let mod_vert_art = toolchain
        .compile_to_module(&SlangcCompileRequest {
            source_path: modular_vert,
            stage: ShaderStage::Vertex,
            entry_point: "vs_main".to_owned(),
            source_label: "modular_skinned.vert".to_owned(),
            include_dirs: vec![modules_root.clone()],
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::Default,
            validate_spirv: validate,
        })
        .expect("compile modular skinned vertex");

    let spv_out = dir.path().join("exported").join("modular_toon.frag.spv");
    let refl_out = dir
        .path()
        .join("exported")
        .join("modular_toon.frag.refl.json");
    let mod_frag_art = toolchain
        .compile_to_files(
            &SlangcCompileRequest {
                source_path: modular_frag,
                stage: ShaderStage::Fragment,
                entry_point: "fs_main".to_owned(),
                source_label: "modular_toon.frag".to_owned(),
                include_dirs: vec![modules_root],
                defines: Vec::new(),
                optimization: SlangOptimizationLevel::Default,
                validate_spirv: validate,
            },
            &spv_out,
            &refl_out,
        )
        .expect("compile and export modular toon fragment");

    assert_eq!(mod_vert_art.module.reflection.bindings.len(), 2);
    assert_eq!(mod_frag_art.module.reflection.push_constant_size, 4);
    assert!(mod_frag_art.module.reflection.bindings.iter().any(|b| {
        b.set == 1
            && b.binding == 0
            && b.kind == ShaderBindingKind::SampledImage
            && b.count == 0
            && b.stage_mask == stage_mask_for(ShaderStage::Fragment)
    }));
    assert!(mod_frag_art.module.reflection.bindings.iter().any(|b| {
        b.set == 1 && b.binding == 1 && b.kind == ShaderBindingKind::Sampler && b.count == 0
    }));

    let reloaded = load_spirv_module_from_files(
        ShaderStage::Fragment,
        "fs_main",
        "modular_toon.frag",
        &spv_out,
        &refl_out,
    )
    .expect("reload exported SPIR-V and reflection");
    assert_eq!(reloaded, mod_frag_art.module);
}

#[test]
fn end_to_end_hot_reloader_retains_last_good_module_and_reports_exact_line_on_error() {
    let Some(toolchain) = discover_slangc_or_skip() else {
        return;
    };

    let dir = TestTempDir::new("hot_reload_e2e");
    let custom_inc = dir.path().join("inc");
    fs::create_dir_all(&custom_inc).expect("create custom include dir");
    let helper_path = custom_inc.join("palette.slang");
    fs::write(
        &helper_path,
        "module palette;\npublic float3 accent_color() { return float3(0.2, 0.6, 1.0); }\n",
    )
    .expect("write palette module");

    let shader_path = dir.path().join("live_toon.frag.slang");
    let valid_v1 = "\
import palette;

[shader(\"fragment\")]
float4 fs_main() : SV_Target0 {
    float3 c = accent_color();
    return float4(c, 1.0);
}
";
    fs::write(&shader_path, valid_v1).expect("write v1");

    let mut reloader = ShaderHotReloader::new(toolchain);
    let initial = reloader
        .register_and_compile(ShaderWatchSpec {
            id: "live_toon.frag".to_owned(),
            source_path: shader_path.clone(),
            stage: ShaderStage::Fragment,
            entry_point: "fs_main".to_owned(),
            policy: ShaderReloadPolicy {
                include_dirs: vec![custom_inc],
                defines: Vec::new(),
                optimization: SlangOptimizationLevel::None,
                validate_spirv: false,
            },
        })
        .expect("initial compile must succeed")
        .clone();
    assert_eq!(reloader.current_version("live_toon.frag"), Some(1));
    assert!(reloader.poll_changes().is_empty());

    let broken_v2 = "\
import palette;

[shader(\"fragment\")]
float4 fs_main() : SV_Target0 {
    float3 c = accent_color();
    return float4(undeclared_symbol, 1.0);
}
";
    fs::write(&shader_path, broken_v2).expect("write broken v2");
    let events = reloader.poll_changes();
    assert_eq!(events.len(), 1);
    match &events[0] {
        ShaderReloadEvent::Failed {
            id,
            error,
            retained_version,
        } => {
            assert_eq!(id, "live_toon.frag");
            assert_eq!(*retained_version, 1);
            match error {
                ShaderToolchainError::CompileFailed { diagnostics, .. } => {
                    assert!(
                        diagnostics.iter().any(|d| {
                            d.severity == DiagnosticSeverity::Error && d.line == Some(6)
                        }),
                        "expected diagnostic pointing to line 6, got {diagnostics:?}"
                    );
                }
                other => panic!("expected CompileFailed, got {other:?}"),
            }
        }
        ShaderReloadEvent::Updated { .. } => panic!("broken shader must not succeed"),
    }
    assert_eq!(reloader.current_module("live_toon.frag"), Some(&initial));
    assert_eq!(reloader.current_version("live_toon.frag"), Some(1));

    assert!(reloader.poll_changes().is_empty());

    let valid_v2 = "\
import palette;

[shader(\"fragment\")]
float4 fs_main() : SV_Target0 {
    float3 c = accent_color() * 0.5;
    return float4(c, 1.0);
}
";
    fs::write(&shader_path, valid_v2).expect("write fixed v2");
    let recovered = reloader.poll_changes();
    assert_eq!(recovered.len(), 1);
    assert!(matches!(
        recovered[0],
        ShaderReloadEvent::Updated { version: 2, .. }
    ));
    assert_eq!(reloader.current_version("live_toon.frag"), Some(2));

    fs::write(
        &helper_path,
        "module palette;\npublic float3 accent_color() { return float3(1.0, 0.3, 0.2); }\n",
    )
    .expect("update palette module");
    let dep_events = reloader.poll_changes();
    assert_eq!(dep_events.len(), 1);
    assert!(matches!(
        dep_events[0],
        ShaderReloadEvent::Updated { version: 3, .. }
    ));
}

#[cfg(unix)]
#[test]
fn hot_reloader_shim_verifies_cli_plumbing_and_rollback_without_external_slangc() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TestTempDir::new("slangc_shim");
    let shim_path = dir.path().join("mock_slangc.sh");
    let shader_path = dir.path().join("shim_test.frag.slang");

    let shim_script = r#"#!/bin/sh
set -eu
REFL_OUT=""
SPV_OUT=""
SRC=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -reflection-json) REFL_OUT="$2"; shift 2 ;;
    -o) SPV_OUT="$2"; shift 2 ;;
    -target|-profile|-entry|-stage|-I) shift 2 ;;
    -*) shift ;;
    *) SRC="$1"; shift ;;
  esac
done
if grep -q "TRIGGER_ERROR" "$SRC"; then
  echo "error[E30015]: undefined identifier" >&2
  echo " --> ${SRC}:4:12" >&2
  exit 1
fi
printf '\003\002\043\007\000\006\001\000\000\000\000\000\020\000\000\000\000\000\000\000' > "$SPV_OUT"
cat > "$REFL_OUT" << 'JSON'
{
  "version": "1.1",
  "parameters": [],
  "entryPoints": [{ "name": "fs_main", "stage": "fragment" }]
}
JSON
"#;
    let tmp_shim_path = dir.path().join("mock_slangc.sh.tmp");
    fs::write(&tmp_shim_path, shim_script).expect("write mock slangc shim");
    fs::set_permissions(&tmp_shim_path, fs::Permissions::from_mode(0o755)).expect("chmod shim");
    fs::rename(&tmp_shim_path, &shim_path).expect("rename mock slangc shim");
    fs::write(&shader_path, "// ok v1\n").expect("write ok v1");

    let toolchain = SlangcToolchain::new(shim_path, None);
    let mut reloader = ShaderHotReloader::new(toolchain);
    let spec = ShaderWatchSpec {
        id: "shim_test.frag".to_owned(),
        source_path: shader_path.clone(),
        stage: ShaderStage::Fragment,
        entry_point: "fs_main".to_owned(),
        policy: ShaderReloadPolicy {
            include_dirs: Vec::new(),
            defines: Vec::new(),
            optimization: SlangOptimizationLevel::None,
            validate_spirv: false,
        },
    };
    let mut last_err = None;
    for _ in 0..5 {
        match reloader.register_and_compile(spec.clone()) {
            Ok(_) => {
                last_err = None;
                break;
            }
            Err(ShaderToolchainError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::ExecutableFileBusy =>
            {
                std::thread::sleep(std::time::Duration::from_millis(10));
                last_err = Some("ExecutableFileBusy");
            }
            Err(other) => panic!("shim initial compile failed unexpectedly: {other:?}"),
        }
    }
    assert!(
        last_err.is_none(),
        "shim initial compile kept hitting ETXTBSY"
    );

    fs::write(
        &shader_path,
        "// line 1\n// line 2\n// line 3\nTRIGGER_ERROR\n",
    )
    .expect("write broken shim shader");
    let events = reloader.poll_changes();
    assert_eq!(events.len(), 1);
    match &events[0] {
        ShaderReloadEvent::Failed {
            error: ShaderToolchainError::CompileFailed { diagnostics, .. },
            retained_version,
            ..
        } => {
            assert_eq!(*retained_version, 1);
            assert_eq!(diagnostics.len(), 1);
            assert_eq!(diagnostics[0].line, Some(4));
            assert_eq!(diagnostics[0].column, Some(12));
        }
        other => panic!("expected Failed with line 4 diagnostic, got {other:?}"),
    }
    assert_eq!(reloader.current_version("shim_test.frag"), Some(1));
}

#[test]
fn reflection_merges_entry_point_parameters_and_multiplies_nested_array_counts() {
    let json = r#"{
        "version": "1.1",
        "parameters": [
            {
                "name": "g_textures",
                "binding": { "kind": "descriptorTableSlot", "space": 0, "index": 0 },
                "type": {
                    "kind": "array",
                    "elementCount": 2,
                    "elementType": {
                        "kind": "array",
                        "elementCount": 3,
                        "elementType": { "kind": "resource", "baseShape": "texture2D", "access": "read" }
                    }
                }
            }
        ],
        "entryPoints": [
            {
                "name": "fs_main",
                "stage": "fragment",
                "parameters": [
                    {
                        "name": "g_textures_dup",
                        "binding": { "kind": "descriptorTableSlot", "space": 0, "index": 0 },
                        "type": { "kind": "resource", "baseShape": "texture2D", "access": "read" }
                    },
                    {
                        "name": "g_unbounded_nested",
                        "binding": { "kind": "descriptorTableSlot", "space": 1, "index": 0 },
                        "type": {
                            "kind": "array",
                            "elementCount": 4,
                            "elementType": {
                                "kind": "array",
                                "elementCount": 0,
                                "elementType": { "kind": "resource", "baseShape": "texture2D", "access": "read" }
                            }
                        }
                    }
                ]
            }
        ]
    }"#;

    let desc = super::parse_slang_reflection_json(json, ShaderStage::Fragment, "fs_main")
        .expect("parse nested array and entry-point parameters");
    assert_eq!(desc.bindings.len(), 2);
    assert_eq!(desc.bindings[0].set, 0);
    assert_eq!(desc.bindings[0].binding, 0);
    assert_eq!(desc.bindings[0].count, 6);
    assert_eq!(desc.bindings[1].set, 1);
    assert_eq!(desc.bindings[1].binding, 0);
    assert_eq!(desc.bindings[1].count, 0);
}

#[test]
fn diagnostics_parser_handles_blank_line_before_arrow_and_classic_code() {
    let stderr = "\
error[E30015]: undefined identifier 'foo'

  --> shaders/custom.slang:12:8
shaders/legacy.slang:42:5: error[E20001]: type mismatch
";
    let diags = super::parse_slangc_diagnostics(stderr);
    assert_eq!(diags.len(), 2);
    assert_eq!(diags[0].code.as_deref(), Some("E30015"));
    assert_eq!(diags[0].file.as_deref(), Some("shaders/custom.slang"));
    assert_eq!(diags[0].line, Some(12));
    assert_eq!(diags[0].column, Some(8));
    assert_eq!(diags[1].file.as_deref(), Some("shaders/legacy.slang"));
    assert_eq!(diags[1].line, Some(42));
    assert_eq!(diags[1].column, Some(5));
    assert_eq!(diags[1].message, "type mismatch");
}
