//! 着色器构建脚本：优先通过 `slangc` 将 `.slang` 编译为 SPIR-V 1.6、导出伴随反射 JSON，
//! 并使用 `spirv-val` 校验；无 `slangc` 环境时自动回退至签入仓库的 `shaders/spv/*.spv` 与
//! `shaders/spv/*.refl.json` 预编译产物。

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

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
];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let shader_dir = manifest_dir.join("shaders");
    let modules_dir = shader_dir.join("modules");
    let prebuilt_dir = shader_dir.join("spv");

    println!("cargo:rerun-if-changed=shaders");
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
            if prebuilt_refl_path.is_file() {
                fs::copy(&prebuilt_refl_path, &out_refl_path).unwrap_or_else(|err| {
                    panic!(
                        "failed to copy prebuilt reflection {} -> {}: {err}",
                        prebuilt_refl_path.display(),
                        out_refl_path.display()
                    )
                });
            }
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
