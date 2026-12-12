//! 着色器构建脚本：优先通过 `glslc --target-env=vulkan1.3 -O` 编译 GLSL 460 并使用 `spirv-val` 校验，
//! 无 `glslc` 环境时自动回退至签入仓库的 `shaders/spv/*.spv` 预编译二进制。

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[&str] = &[
    "pbr.vert",
    "pbr.frag",
    "shadow.vert",
    "line.vert",
    "line.frag",
    "tonemap.vert",
    "tonemap.frag",
];

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let shader_dir = manifest_dir.join("shaders");
    let prebuilt_dir = shader_dir.join("spv");

    println!("cargo:rerun-if-changed=shaders");

    let has_glslc = tool_available("glslc", "--version");
    let has_spirv_val = tool_available("spirv-val", "--version");

    for name in SHADERS {
        let src_path = shader_dir.join(name);
        let prebuilt_path = prebuilt_dir.join(format!("{name}.spv"));
        let out_path = out_dir.join(format!("{name}.spv"));

        println!("cargo:rerun-if-changed={}", src_path.display());
        println!("cargo:rerun-if-changed={}", prebuilt_path.display());

        if has_glslc {
            compile_with_glslc(&src_path, &out_path);
            if has_spirv_val {
                validate_with_spirv_val(&out_path);
            }
        } else {
            fs::copy(&prebuilt_path, &out_path).unwrap_or_else(|err| {
                panic!(
                    "glslc unavailable and failed to copy prebuilt SPIR-V {} -> {}: {err}",
                    prebuilt_path.display(),
                    out_path.display()
                )
            });
        }
    }
}

fn tool_available(program: &str, flag: &str) -> bool {
    Command::new(program)
        .arg(flag)
        .output()
        .map(|out| out.status.success())
        .unwrap_or(false)
}

fn compile_with_glslc(src: &Path, dst: &Path) {
    let output = Command::new("glslc")
        .arg("--target-env=vulkan1.3")
        .arg("-O")
        .arg(src)
        .arg("-o")
        .arg(dst)
        .output()
        .unwrap_or_else(|err| panic!("failed to invoke glslc for {}: {err}", src.display()));
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!("glslc failed for {}: {stderr}", src.display());
    }
}

fn validate_with_spirv_val(spv: &Path) {
    let output = Command::new("spirv-val")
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
