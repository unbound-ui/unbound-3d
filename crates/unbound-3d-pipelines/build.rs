//! 着色器构建脚本：优先通过 `slangc` 将 `.slang` 编译为 SPIR-V 1.6、导出伴随反射 JSON，
//! 并使用 `spirv-val` 校验；无 `slangc` 环境时自动回退至签入仓库的 `shaders/spv/*.spv` 与
//! `shaders/spv/*.refl.json` 预编译产物。

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Value, json};

struct ShaderSpec {
    /// 着色器基础名称（对应 `shaders/<name>.slang` 与 `shaders/spv/<name>.spv`）。
    name: &'static str,
    /// Slang 管线阶段参数（`vertex`、`fragment` 或 `compute`）。
    stage: &'static str,
}

const SHADERS: &[ShaderSpec] = &[
    ShaderSpec {
        name: "pbr.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "pbr_skinned.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "pbr.frag",
        stage: "fragment",
    },
    ShaderSpec {
        name: "shadow.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "shadow_skinned.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "line.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "line.frag",
        stage: "fragment",
    },
    ShaderSpec {
        name: "tonemap.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "tonemap.frag",
        stage: "fragment",
    },
    ShaderSpec {
        name: "toon.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "toon.frag",
        stage: "fragment",
    },
    ShaderSpec {
        name: "toon_outline.vert",
        stage: "vertex",
    },
    ShaderSpec {
        name: "toon_outline.frag",
        stage: "fragment",
    },
    ShaderSpec {
        name: "ibl_brdf_lut.comp",
        stage: "compute",
    },
    ShaderSpec {
        name: "ibl_equirect_to_cube.comp",
        stage: "compute",
    },
    ShaderSpec {
        name: "ibl_sh9_reduce.comp",
        stage: "compute",
    },
    ShaderSpec {
        name: "ibl_prefilter_specular.comp",
        stage: "compute",
    },
];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let shader_dir = manifest_dir.join("shaders");
    let modules_dir = manifest_dir
        .join("..")
        .join("unbound-3d-render")
        .join("shaders")
        .join("modules");
    let prebuilt_dir = shader_dir.join("spv");

    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed={}", modules_dir.display());
    println!("cargo:rerun-if-env-changed=SLANGC");
    println!("cargo:rerun-if-env-changed=SPIRV_VAL");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let slangc = find_tool("SLANGC", "slangc", "-v");
    let spirv_val = find_tool("SPIRV_VAL", "spirv-val", "--version");

    for spec in SHADERS {
        let src_path = shader_dir.join(format!("{}.slang", spec.name));
        let prebuilt_spv_path = prebuilt_dir.join(format!("{}.spv", spec.name));
        let prebuilt_refl_path = prebuilt_dir.join(format!("{}.refl.json", spec.name));
        let out_spv_path = out_dir.join(format!("{}.spv", spec.name));
        let out_raw_refl_path = out_dir.join(format!("{}.slang_refl.json", spec.name));
        let out_refl_path = out_dir.join(format!("{}.refl.json", spec.name));

        println!("cargo:rerun-if-changed={}", src_path.display());
        println!("cargo:rerun-if-changed={}", prebuilt_spv_path.display());
        println!("cargo:rerun-if-changed={}", prebuilt_refl_path.display());

        if let Some(ref slangc_bin) = slangc {
            compile_with_slangc(
                slangc_bin,
                &src_path,
                &modules_dir,
                spec.stage,
                &out_spv_path,
                &out_raw_refl_path,
            );
            if let Some(ref spirv_val_bin) = spirv_val {
                validate_with_spirv_val(spirv_val_bin, &out_spv_path);
            }
            export_normalized_reflection(&out_raw_refl_path, &out_refl_path, spec.stage, "main");
        } else {
            fs::copy(&prebuilt_spv_path, &out_spv_path).unwrap_or_else(|err| {
                panic!(
                    "slangc unavailable and failed to copy prebuilt SPIR-V {} -> {}: {err}",
                    prebuilt_spv_path.display(),
                    out_spv_path.display()
                )
            });
            if prebuilt_refl_path.is_file() {
                fs::copy(&prebuilt_refl_path, &out_refl_path).unwrap_or_else(|err| {
                    panic!(
                        "slangc unavailable and failed to copy prebuilt reflection {} -> {}: {err}",
                        prebuilt_refl_path.display(),
                        out_refl_path.display()
                    )
                });
            }
        }
    }
}

/// 优先检查显式环境变量，其次 `$VULKAN_SDK/bin`，最后回退至 `PATH`。
fn find_tool(env_override: &str, program: &str, probe_flag: &str) -> Option<PathBuf> {
    if let Ok(explicit) = env::var(env_override) {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let candidate = PathBuf::from(trimmed);
            if tool_available(&candidate, probe_flag) {
                return Some(candidate);
            }
        }
    }
    if let Ok(sdk_dir) = env::var("VULKAN_SDK") {
        let bin_dir = PathBuf::from(sdk_dir).join("bin");
        let candidate_name = if cfg!(windows) {
            format!("{program}.exe")
        } else {
            program.to_owned()
        };
        let sdk_bin = bin_dir.join(candidate_name);
        if sdk_bin.is_file() && tool_available(&sdk_bin, probe_flag) {
            return Some(sdk_bin);
        }
    }
    let path_bin = PathBuf::from(program);
    if tool_available(&path_bin, probe_flag) {
        Some(path_bin)
    } else {
        None
    }
}

fn tool_available(program: &Path, flag: &str) -> bool {
    Command::new(program)
        .arg(flag)
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

fn compile_with_slangc(
    slangc: &Path,
    src: &Path,
    modules_dir: &Path,
    stage: &str,
    dst: &Path,
    refl_dst: &Path,
) {
    let mut cmd = Command::new(slangc);
    cmd.arg("-target")
        .arg("spirv")
        .arg("-profile")
        .arg("spirv_1_6")
        .arg("-entry")
        .arg("main")
        .arg("-stage")
        .arg(stage)
        .arg("-matrix-layout-column-major")
        .arg("-O3")
        .arg("-reflection-json")
        .arg(refl_dst)
        .arg("-o")
        .arg(dst);
    if modules_dir.is_dir() {
        cmd.arg("-I").arg(modules_dir);
    }
    cmd.arg(src);

    let output = cmd
        .output()
        .unwrap_or_else(|err| panic!("failed to invoke slangc for {}: {err}", src.display()));
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        panic!("slangc failed for {}:\n{stderr}{stdout}", src.display());
    }
}

fn validate_with_spirv_val(spirv_val: &Path, spv: &Path) {
    let output = Command::new(spirv_val)
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(spv)
        .output()
        .unwrap_or_else(|err| panic!("failed to invoke spirv-val for {}: {err}", spv.display()));
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!("spirv-val failed for {}: {stderr}", spv.display());
    }
}

/// 将 `slangc -reflection-json` 原始输出实时归一化为标准 `ShaderReflectionDesc` JSON 写入 `OUT_DIR`。
fn export_normalized_reflection(raw_path: &Path, out_path: &Path, stage: &str, entry_point: &str) {
    let raw_text = fs::read_to_string(raw_path).unwrap_or_else(|err| {
        panic!(
            "failed to read slangc reflection {}: {err}",
            raw_path.display()
        )
    });
    let root: Value = serde_json::from_str(&raw_text).unwrap_or_else(|err| {
        panic!(
            "invalid slangc reflection JSON {}: {err}",
            raw_path.display()
        )
    });

    let stage_mask: u32 = match stage {
        "vertex" => 1 << 0,
        "fragment" => 1 << 1,
        "compute" => 1 << 2,
        other => panic!("unsupported shader stage in build.rs: {other}"),
    };

    let matched_entry = root
        .get("entryPoints")
        .and_then(Value::as_array)
        .and_then(|arr| {
            arr.iter()
                .find(|e| e.get("name").and_then(Value::as_str) == Some(entry_point))
        })
        .unwrap_or_else(|| {
            panic!(
                "entry point `{entry_point}` missing in reflection JSON {}",
                raw_path.display()
            )
        });

    let workgroup_size: [u32; 3] = if stage == "compute" {
        let dims = matched_entry
            .get("threadGroupSize")
            .and_then(Value::as_array)
            .expect("compute shader missing threadGroupSize");
        [
            u32::try_from(dims[0].as_u64().expect("wg x")).expect("wg x u32"),
            u32::try_from(dims[1].as_u64().expect("wg y")).expect("wg y u32"),
            u32::try_from(dims[2].as_u64().expect("wg z")).expect("wg z u32"),
        ]
    } else {
        [0, 0, 0]
    };

    let mut push_constant_size: u32 = 0;
    let mut bindings: Vec<(u32, u32, &'static str, u32)> = Vec::new();
    if let Some(params) = root.get("parameters").and_then(Value::as_array) {
        for param in params {
            let Some(binding) = param.get("binding") else {
                continue;
            };
            match binding.get("kind").and_then(Value::as_str).unwrap_or("") {
                "pushConstantBuffer" => {
                    let size = param
                        .pointer("/type/elementVarLayout/binding/size")
                        .and_then(Value::as_u64)
                        .or_else(|| {
                            param
                                .pointer("/type/elementType/sizes")
                                .and_then(Value::as_array)
                                .and_then(|sizes| {
                                    sizes.iter().find_map(|s| {
                                        (s.get("kind").and_then(Value::as_str) == Some("uniform"))
                                            .then(|| s.get("value").and_then(Value::as_u64))
                                            .flatten()
                                    })
                                })
                        })
                        .expect("push constant byte size");
                    push_constant_size =
                        push_constant_size.max(u32::try_from(size).expect("pc u32"));
                }
                "descriptorTableSlot" => {
                    let set =
                        u32::try_from(binding.get("space").and_then(Value::as_u64).unwrap_or(0))
                            .expect("set u32");
                    let slot = u32::try_from(
                        binding
                            .get("index")
                            .and_then(Value::as_u64)
                            .expect("slot index"),
                    )
                    .expect("slot u32");
                    let (kind_str, count) =
                        classify_build_param(param.get("type").expect("descriptor param type"));
                    bindings.push((set, slot, kind_str, count));
                }
                _ => {}
            }
        }
    }
    bindings.sort_by_key(|(set, slot, _, _)| (*set, *slot));

    let binding_values: Vec<Value> = bindings
        .into_iter()
        .map(|(set, binding, kind, count)| {
            json!({
                "set": set,
                "binding": binding,
                "kind": kind,
                "count": count,
                "stage_mask": stage_mask,
            })
        })
        .collect();
    let normalized = json!({
        "push_constant_size": push_constant_size,
        "workgroup_size": workgroup_size,
        "bindings": binding_values,
    });
    let pretty = serde_json::to_string_pretty(&normalized).expect("serialize reflection");
    fs::write(out_path, format!("{pretty}\n")).unwrap_or_else(|err| {
        panic!(
            "failed to write normalized reflection {}: {err}",
            out_path.display()
        )
    });
}

fn classify_build_param(type_node: &Value) -> (&'static str, u32) {
    let kind = type_node.get("kind").and_then(Value::as_str).unwrap_or("");
    if kind == "array" {
        let outer = u32::try_from(
            type_node
                .get("elementCount")
                .and_then(Value::as_u64)
                .unwrap_or(0),
        )
        .expect("array count u32");
        let (inner_kind, inner_count) =
            classify_build_param(type_node.get("elementType").expect("array elementType"));
        let total = if outer == 0 || inner_count == 0 {
            0
        } else {
            outer
                .checked_mul(inner_count)
                .expect("array count overflow")
        };
        return (inner_kind, total);
    }
    let kind_str = match kind {
        "constantBuffer" | "parameterBlock" => "UniformBuffer",
        "samplerState" => "Sampler",
        "resource" => {
            let shape = type_node
                .get("baseShape")
                .and_then(Value::as_str)
                .unwrap_or("");
            let access = type_node
                .get("access")
                .and_then(Value::as_str)
                .unwrap_or("read");
            match shape {
                "structuredBuffer" | "byteAddressBuffer" => "StorageBuffer",
                s if s.starts_with("texture") => {
                    if matches!(access, "readWrite" | "write" | "rasterOrdered") {
                        "StorageImage"
                    } else {
                        "SampledImage"
                    }
                }
                other => panic!("unsupported resource baseShape in build.rs: {other}"),
            }
        }
        other => panic!("unsupported parameter kind in build.rs: {other}"),
    };
    (kind_str, 1)
}
