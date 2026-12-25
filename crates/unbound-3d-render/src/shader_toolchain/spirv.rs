//! 纯 SPIR-V 运行时加载与格式校验器（零 C++ `libslang` FFI 依赖）。
//!
//! 运行时仅消费构建期离线产出或开发期热重载生成的 `.spv` 字节码与伴随 `ShaderReflectionDesc` 元数据。

use std::fs;
use std::path::Path;

use crate::contract::{ShaderModuleDesc, ShaderReflectionDesc, ShaderStage};
use crate::shader_toolchain::error::ShaderToolchainError;
use crate::shader_toolchain::reflection::load_reflection_desc_from_file;

/// SPIR-V 二进制小端魔数（`0x0723_0203`）。
pub const SPIRV_MAGIC_NUMBER: u32 = 0x0723_0203;

/// SPIR-V 头部最小指令字数量（Magic、Version、Generator、Bound、Schema）。
pub const SPIRV_MIN_WORD_COUNT: usize = 5;

/// 校验 SPIR-V 32 位指令字序列的基础合法性（长度与头部魔数）。
pub fn validate_spirv_words(words: &[u32]) -> Result<(), ShaderToolchainError> {
    if words.len() < SPIRV_MIN_WORD_COUNT {
        return Err(ShaderToolchainError::InvalidSpirv(format!(
            "SPIR-V binary too short: expected at least {SPIRV_MIN_WORD_COUNT} words, got {}",
            words.len()
        )));
    }
    if words[0] != SPIRV_MAGIC_NUMBER {
        return Err(ShaderToolchainError::InvalidSpirv(format!(
            "unexpected SPIR-V magic word 0x{:08x} (expected 0x{:08x})",
            words[0], SPIRV_MAGIC_NUMBER
        )));
    }
    Ok(())
}

/// 将小端字节切片解码并校验为 SPIR-V `Vec<u32>` 指令字序列。
pub fn spirv_bytes_to_words(bytes: &[u8]) -> Result<Vec<u32>, ShaderToolchainError> {
    if bytes.is_empty() {
        return Err(ShaderToolchainError::InvalidSpirv(
            "SPIR-V byte buffer must not be empty".to_owned(),
        ));
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(ShaderToolchainError::InvalidSpirv(format!(
            "SPIR-V byte length ({}) must be a multiple of 4",
            bytes.len()
        )));
    }

    let (chunks, _) = bytes.as_chunks::<4>();
    let mut words = Vec::with_capacity(chunks.len());
    for &chunk in chunks {
        words.push(u32::from_le_bytes(chunk));
    }
    validate_spirv_words(&words)?;
    Ok(words)
}

/// 将 SPIR-V 指令字序列编码为小端字节数组。
#[must_use]
pub fn spirv_words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// 从内存纯 SPIR-V 字节码与反射描述符构造 [`ShaderModuleDesc`]（零编译器运行时依赖）。
pub fn load_spirv_module_from_bytes(
    stage: ShaderStage,
    entry_point: impl Into<String>,
    source_label: impl Into<String>,
    spirv_bytes: &[u8],
    reflection: ShaderReflectionDesc,
) -> Result<ShaderModuleDesc, ShaderToolchainError> {
    let entry_point = entry_point.into();
    let source_label = source_label.into();

    if entry_point.trim().is_empty() {
        return Err(ShaderToolchainError::InvalidRequest(
            "shader entry_point must not be empty".to_owned(),
        ));
    }
    if source_label.trim().is_empty() {
        return Err(ShaderToolchainError::InvalidRequest(
            "shader source_label must not be empty".to_owned(),
        ));
    }

    let spirv_words = spirv_bytes_to_words(spirv_bytes)?;
    validate_reflection_stage_consistency(stage, &reflection)?;

    Ok(ShaderModuleDesc {
        stage,
        entry_point,
        spirv_words,
        source_label,
        reflection,
    })
}

/// 从磁盘纯 `.spv` 字节码文件与伴随 `.refl.json` 反射元数据文件加载 [`ShaderModuleDesc`]。
pub fn load_spirv_module_from_files(
    stage: ShaderStage,
    entry_point: impl Into<String>,
    source_label: impl Into<String>,
    spirv_path: &Path,
    reflection_path: &Path,
) -> Result<ShaderModuleDesc, ShaderToolchainError> {
    let spirv_bytes = fs::read(spirv_path).map_err(|source| ShaderToolchainError::Io {
        context: format!("reading SPIR-V binary {}", spirv_path.display()),
        source,
    })?;
    let reflection = load_reflection_desc_from_file(reflection_path)?;
    load_spirv_module_from_bytes(stage, entry_point, source_label, &spirv_bytes, reflection)
}

fn validate_reflection_stage_consistency(
    stage: ShaderStage,
    reflection: &ShaderReflectionDesc,
) -> Result<(), ShaderToolchainError> {
    match stage {
        ShaderStage::Compute => {
            if reflection.workgroup_size.contains(&0) {
                return Err(ShaderToolchainError::ReflectionParse(
                    "compute shader reflection must specify non-zero workgroup_size dimensions"
                        .to_owned(),
                ));
            }
        }
        ShaderStage::Vertex | ShaderStage::Fragment => {
            if reflection.workgroup_size != [0, 0, 0] {
                return Err(ShaderToolchainError::ReflectionParse(format!(
                    "graphics shader reflection must have [0, 0, 0] workgroup_size, got {:?}",
                    reflection.workgroup_size
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        SPIRV_MAGIC_NUMBER, load_spirv_module_from_bytes, spirv_bytes_to_words,
        spirv_words_to_bytes,
    };
    use crate::contract::{ShaderReflectionDesc, ShaderStage};

    #[test]
    fn validates_spirv_header_alignment_and_stage_consistency() {
        let valid_words = vec![SPIRV_MAGIC_NUMBER, 0x0001_0600, 0, 16, 0];
        let bytes = spirv_words_to_bytes(&valid_words);
        assert_eq!(
            spirv_bytes_to_words(&bytes).expect("decode valid SPIR-V"),
            valid_words
        );

        let module = load_spirv_module_from_bytes(
            ShaderStage::Vertex,
            "vs_main",
            "scratch.vert",
            &bytes,
            ShaderReflectionDesc::default(),
        )
        .expect("load valid vertex module");
        assert_eq!(module.spirv_words, valid_words);
        assert_eq!(module.entry_point, "vs_main");

        // 非 4 字节对齐与错误魔数必须报错。
        assert!(spirv_bytes_to_words(&[1, 2, 3]).is_err());
        let bad_magic = spirv_words_to_bytes(&[0xdead_beef, 0, 0, 0, 0]);
        assert!(spirv_bytes_to_words(&bad_magic).is_err());

        // Compute 阶段缺失工作组尺寸必须显式报错。
        assert!(
            load_spirv_module_from_bytes(
                ShaderStage::Compute,
                "cs_main",
                "bad.comp",
                &bytes,
                ShaderReflectionDesc::default(),
            )
            .is_err()
        );
    }
}
