//! 着色器构建脚本：优先通过 `slangc` 将 `.slang` 编译为 SPIR-V 1.6 并使用 `spirv-val` 校验，
//! 无 `slangc` 环境时自动回退至签入仓库的 `shaders/spv/*.spv` 预编译二进制。

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct ShaderSpec {
    /// 着色器基础名称（对应 `shaders/<name>.slang` 与 `shaders/spv/<name>.spv`）。
    name: &'static str,
    /// Slang 管线阶段参数（`vertex` 或 `fragment`）。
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
    let prebuilt_dir = shader_dir.join("spv");

    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let slangc = find_tool("slangc", "-v");
    let spirv_val = find_tool("spirv-val", "--version");

    for spec in SHADERS {
        let src_path = shader_dir.join(format!("{}.slang", spec.name));
        let prebuilt_path = prebuilt_dir.join(format!("{}.spv", spec.name));
        let out_path = out_dir.join(format!("{}.spv", spec.name));

        println!("cargo:rerun-if-changed={}", src_path.display());
        println!("cargo:rerun-if-changed={}", prebuilt_path.display());

        if let Some(ref slangc_bin) = slangc {
            compile_with_slangc(slangc_bin, &src_path, spec.stage, &out_path);
            if let Some(ref spirv_val_bin) = spirv_val {
                validate_with_spirv_val(spirv_val_bin, &out_path);
            }
        } else {
            fs::copy(&prebuilt_path, &out_path).unwrap_or_else(|err| {
                panic!(
                    "slangc unavailable and failed to copy prebuilt SPIR-V {} -> {}: {err}",
                    prebuilt_path.display(),
                    out_path.display()
                )
            });
        }
    }
}

/// 优先在 `$VULKAN_SDK/bin` 中查找工具，其次回退至 `PATH`。
fn find_tool(program: &str, probe_flag: &str) -> Option<PathBuf> {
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

fn compile_with_slangc(slangc: &Path, src: &Path, stage: &str, dst: &Path) {
    let output = Command::new(slangc)
        .arg("-target")
        .arg("spirv")
        .arg("-profile")
        .arg("spirv_1_6")
        .arg("-entry")
        .arg("main")
        .arg("-stage")
        .arg(stage)
        .arg("-matrix-layout-column-major")
        .arg("-O3")
        .arg("-o")
        .arg(dst)
        .arg(src)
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
