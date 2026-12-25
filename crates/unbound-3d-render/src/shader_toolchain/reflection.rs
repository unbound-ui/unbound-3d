//! `slangc -reflection-json` 反射元数据解析器与标准化 `.refl.json` 读写工具。
//!
//! 将 `slangc` 导出的官方 JSON 反射格式收敛为平台中立、确定性排序的 [`ShaderReflectionDesc`]。

use std::fs;
use std::path::Path;

use serde_json::Value;

use crate::contract::{ShaderBindingDesc, ShaderBindingKind, ShaderReflectionDesc, ShaderStage};
use crate::shader_toolchain::error::ShaderToolchainError;

/// 返回单个着色器阶段在 [`ShaderBindingDesc::stage_mask`] 中对应的位掩码。
///
/// 约定：bit 0 = Vertex，bit 1 = Fragment，bit 2 = Compute。
#[inline]
#[must_use]
pub const fn stage_mask_for(stage: ShaderStage) -> u32 {
    match stage {
        ShaderStage::Vertex => 1 << 0,
        ShaderStage::Fragment => 1 << 1,
        ShaderStage::Compute => 1 << 2,
    }
}

/// 将 `slangc -reflection-json` 生成的原始 JSON 文本解析为 [`ShaderReflectionDesc`]。
///
/// 校验入口函数名与阶段一致性，提取 Push Constant 字节大小、Compute 局部工作组尺寸与
/// 按 `(set, binding)` 确定性排序的 Descriptor 绑定表（含 `count == 0` 的未定长 Bindless 数组）。
pub fn parse_slang_reflection_json(
    raw_json: &str,
    expected_stage: ShaderStage,
    expected_entry_point: &str,
) -> Result<ShaderReflectionDesc, ShaderToolchainError> {
    let root: Value = serde_json::from_str(raw_json).map_err(|err| {
        ShaderToolchainError::ReflectionParse(format!("invalid JSON syntax: {err}"))
    })?;

    let entry_points = root
        .get("entryPoints")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ShaderToolchainError::ReflectionParse(
                "slang reflection JSON missing `entryPoints` array".to_owned(),
            )
        })?;

    let matched_entry = entry_points
        .iter()
        .find(|entry| entry.get("name").and_then(Value::as_str) == Some(expected_entry_point))
        .ok_or_else(|| {
            ShaderToolchainError::ReflectionParse(format!(
                "entry point `{expected_entry_point}` not found in slang reflection JSON"
            ))
        })?;

    let reflected_stage = matched_entry
        .get("stage")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            ShaderToolchainError::ReflectionParse(format!(
                "entry point `{expected_entry_point}` missing `stage` field"
            ))
        })?;
    let expected_stage_str = stage_to_slang_name(expected_stage);
    if !reflected_stage.eq_ignore_ascii_case(expected_stage_str) {
        return Err(ShaderToolchainError::ReflectionParse(format!(
            "entry point `{expected_entry_point}` stage mismatch: expected `{expected_stage_str}`, got `{reflected_stage}`"
        )));
    }

    let workgroup_size = match expected_stage {
        ShaderStage::Compute => parse_workgroup_size(matched_entry, expected_entry_point)?,
        ShaderStage::Vertex | ShaderStage::Fragment => [0, 0, 0],
    };

    let stage_mask = stage_mask_for(expected_stage);
    let mut push_constant_size: u32 = 0;
    let mut bindings_map = std::collections::BTreeMap::new();

    for param in [root.get("parameters"), matched_entry.get("parameters")]
        .into_iter()
        .flatten()
        .filter_map(Value::as_array)
        .flatten()
    {
        let Some(binding) = param.get("binding") else {
            continue;
        };
        let kind = binding.get("kind").and_then(Value::as_str).unwrap_or("");
        match kind {
            "pushConstantBuffer" => {
                let size = extract_push_constant_size(param)?;
                push_constant_size = push_constant_size.max(size);
            }
            "descriptorTableSlot" => {
                let set = binding.get("space").and_then(Value::as_u64).unwrap_or(0);
                let slot = binding
                    .get("index")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| {
                        ShaderToolchainError::ReflectionParse(
                            "descriptorTableSlot binding missing `index`".to_owned(),
                        )
                    })?;
                let set_u32 = u32::try_from(set).map_err(|_| {
                    ShaderToolchainError::ReflectionParse(format!(
                        "descriptor set index out of u32 range: {set}"
                    ))
                })?;
                let slot_u32 = u32::try_from(slot).map_err(|_| {
                    ShaderToolchainError::ReflectionParse(format!(
                        "descriptor binding index out of u32 range: {slot}"
                    ))
                })?;

                let type_node = param.get("type").ok_or_else(|| {
                    ShaderToolchainError::ReflectionParse(format!(
                        "parameter at set={set_u32}, binding={slot_u32} missing `type`"
                    ))
                })?;
                let (binding_kind, count) = classify_parameter_type(type_node)?;
                bindings_map
                    .entry((set_u32, slot_u32))
                    .or_insert(ShaderBindingDesc {
                        set: set_u32,
                        binding: slot_u32,
                        kind: binding_kind,
                        count,
                        stage_mask,
                    });
            }
            _ => {}
        }
    }

    // `BTreeMap` 按 `(set, binding)` 确定性去重排序，避免不同版本 `slangc` 参数顺序差异引起 PSO 缓存键漂移。
    let bindings = bindings_map.into_values().collect();

    Ok(ShaderReflectionDesc {
        push_constant_size,
        workgroup_size,
        bindings,
    })
}

/// 从标准化 `.refl.json` 文件反序列化 [`ShaderReflectionDesc`]。
pub fn load_reflection_desc_from_file(
    path: &Path,
) -> Result<ShaderReflectionDesc, ShaderToolchainError> {
    let text = fs::read_to_string(path).map_err(|source| ShaderToolchainError::Io {
        context: format!("reading shader reflection file {}", path.display()),
        source,
    })?;
    serde_json::from_str(&text).map_err(|err| {
        ShaderToolchainError::ReflectionParse(format!(
            "invalid ShaderReflectionDesc JSON in {}: {err}",
            path.display()
        ))
    })
}

/// 将 [`ShaderReflectionDesc`] 以格式化 JSON 写入磁盘（供离线构建与运行时只读加载复用）。
pub fn save_reflection_desc_to_file(
    path: &Path,
    reflection: &ShaderReflectionDesc,
) -> Result<(), ShaderToolchainError> {
    let json = serde_json::to_string_pretty(reflection).map_err(|err| {
        ShaderToolchainError::ReflectionParse(format!(
            "failed to serialize ShaderReflectionDesc: {err}"
        ))
    })?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|source| ShaderToolchainError::Io {
            context: format!("creating reflection output dir {}", parent.display()),
            source,
        })?;
    }
    fs::write(path, format!("{json}\n")).map_err(|source| ShaderToolchainError::Io {
        context: format!("writing shader reflection file {}", path.display()),
        source,
    })
}

/// 返回阶段对应的 `slangc -stage` CLI 名称。
#[inline]
#[must_use]
pub const fn stage_to_slang_name(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "fragment",
        ShaderStage::Compute => "compute",
    }
}

fn parse_workgroup_size(
    entry: &Value,
    entry_point: &str,
) -> Result<[u32; 3], ShaderToolchainError> {
    let dims = entry
        .get("threadGroupSize")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            ShaderToolchainError::ReflectionParse(format!(
                "compute entry point `{entry_point}` missing `threadGroupSize`"
            ))
        })?;
    if dims.len() != 3 {
        return Err(ShaderToolchainError::ReflectionParse(format!(
            "compute entry point `{entry_point}` threadGroupSize must have 3 elements, got {}",
            dims.len()
        )));
    }
    let mut out = [0u32; 3];
    for (i, val) in dims.iter().enumerate() {
        let raw = val.as_u64().ok_or_else(|| {
            ShaderToolchainError::ReflectionParse(format!(
                "compute entry point `{entry_point}` threadGroupSize[{i}] is not a positive integer"
            ))
        })?;
        let parsed = u32::try_from(raw).map_err(|_| {
            ShaderToolchainError::ReflectionParse(format!(
                "compute entry point `{entry_point}` threadGroupSize[{i}] out of u32 range: {raw}"
            ))
        })?;
        if parsed == 0 {
            return Err(ShaderToolchainError::ReflectionParse(format!(
                "compute entry point `{entry_point}` threadGroupSize[{i}] must be >= 1"
            )));
        }
        out[i] = parsed;
    }
    Ok(out)
}

fn extract_push_constant_size(param: &Value) -> Result<u32, ShaderToolchainError> {
    let type_node = param.get("type").ok_or_else(|| {
        ShaderToolchainError::ReflectionParse("push constant parameter missing `type`".to_owned())
    })?;

    // 路径 1：`type.elementVarLayout.binding.size`（Slang 1.1 标准输出）。
    if let Some(size) = type_node
        .pointer("/elementVarLayout/binding/size")
        .and_then(Value::as_u64)
    {
        return u32::try_from(size).map_err(|_| {
            ShaderToolchainError::ReflectionParse(format!(
                "push constant size out of u32 range: {size}"
            ))
        });
    }

    // 路径 2：`type.elementType.sizes` 中 `kind == "uniform"` 的 `value`。
    if let Some(sizes) = type_node
        .pointer("/elementType/sizes")
        .and_then(Value::as_array)
    {
        for entry in sizes {
            if entry.get("kind").and_then(Value::as_str) == Some("uniform")
                && let Some(val) = entry.get("value").and_then(Value::as_u64)
            {
                return u32::try_from(val).map_err(|_| {
                    ShaderToolchainError::ReflectionParse(format!(
                        "push constant uniform size out of u32 range: {val}"
                    ))
                });
            }
        }
    }

    Err(ShaderToolchainError::ReflectionParse(
        "unable to determine byte size of pushConstantBuffer parameter".to_owned(),
    ))
}

fn classify_parameter_type(
    type_node: &Value,
) -> Result<(ShaderBindingKind, u32), ShaderToolchainError> {
    let kind = type_node.get("kind").and_then(Value::as_str).unwrap_or("");
    if kind == "array" {
        let count_raw = type_node
            .get("elementCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let count = u32::try_from(count_raw).map_err(|_| {
            ShaderToolchainError::ReflectionParse(format!(
                "array elementCount out of u32 range: {count_raw}"
            ))
        })?;
        let elem = type_node.get("elementType").ok_or_else(|| {
            ShaderToolchainError::ReflectionParse(
                "array parameter type missing `elementType`".to_owned(),
            )
        })?;
        let (inner_kind, inner_count) = classify_parameter_type(elem)?;
        let total_count = if count == 0 || inner_count == 0 {
            0
        } else {
            count.checked_mul(inner_count).ok_or_else(|| {
                ShaderToolchainError::ReflectionParse(format!(
                    "nested array elementCount overflow: {count} * {inner_count}"
                ))
            })?
        };
        return Ok((inner_kind, total_count));
    }

    let binding_kind = match kind {
        "constantBuffer" | "parameterBlock" => ShaderBindingKind::UniformBuffer,
        "samplerState" => ShaderBindingKind::Sampler,
        "resource" => {
            let base_shape = type_node
                .get("baseShape")
                .and_then(Value::as_str)
                .unwrap_or("");
            let access = type_node
                .get("access")
                .and_then(Value::as_str)
                .unwrap_or("read");
            match base_shape {
                "structuredBuffer" | "byteAddressBuffer" => ShaderBindingKind::StorageBuffer,
                shape if shape.starts_with("texture") => {
                    if matches!(access, "readWrite" | "write" | "rasterOrdered") {
                        ShaderBindingKind::StorageImage
                    } else {
                        ShaderBindingKind::SampledImage
                    }
                }
                other => {
                    return Err(ShaderToolchainError::ReflectionParse(format!(
                        "unsupported slang resource baseShape `{other}`"
                    )));
                }
            }
        }
        other => {
            return Err(ShaderToolchainError::ReflectionParse(format!(
                "unsupported slang descriptor parameter type kind `{other}`"
            )));
        }
    };

    Ok((binding_kind, 1))
}

#[cfg(test)]
mod tests {
    use super::{parse_slang_reflection_json, stage_mask_for};
    use crate::contract::{ShaderBindingDesc, ShaderBindingKind, ShaderStage};

    #[test]
    fn parses_compute_reflection_with_bindless_arrays_and_push_constants() {
        let sample = r#"{
            "version": "1.1",
            "parameters": [
                {
                    "name": "u_out_image",
                    "binding": { "kind": "descriptorTableSlot", "space": 1, "index": 0 },
                    "type": { "kind": "resource", "baseShape": "texture2D", "access": "readWrite" }
                },
                {
                    "name": "u_textures",
                    "binding": { "kind": "descriptorTableSlot", "index": 1 },
                    "type": {
                        "kind": "array",
                        "elementCount": 0,
                        "elementType": { "kind": "resource", "baseShape": "texture2D" }
                    }
                },
                {
                    "name": "u_samplers",
                    "binding": { "kind": "descriptorTableSlot", "index": 2 },
                    "type": {
                        "kind": "array",
                        "elementCount": 0,
                        "elementType": { "kind": "samplerState" }
                    }
                },
                {
                    "name": "u_buffers",
                    "binding": { "kind": "descriptorTableSlot", "index": 3 },
                    "type": {
                        "kind": "array",
                        "elementCount": 0,
                        "elementType": { "kind": "resource", "baseShape": "structuredBuffer", "access": "readWrite" }
                    }
                },
                {
                    "name": "u_cam",
                    "binding": { "kind": "descriptorTableSlot", "index": 0 },
                    "type": { "kind": "constantBuffer" }
                },
                {
                    "name": "pc",
                    "binding": { "kind": "pushConstantBuffer", "index": 0 },
                    "type": {
                        "kind": "constantBuffer",
                        "elementVarLayout": { "binding": { "kind": "uniform", "offset": 0, "size": 16 } }
                    }
                }
            ],
            "entryPoints": [
                {
                    "name": "cs_main",
                    "stage": "compute",
                    "threadGroupSize": [8, 8, 1]
                }
            ]
        }"#;

        let refl = parse_slang_reflection_json(sample, ShaderStage::Compute, "cs_main")
            .expect("parse compute reflection");
        assert_eq!(refl.push_constant_size, 16);
        assert_eq!(refl.workgroup_size, [8, 8, 1]);
        assert_eq!(
            refl.bindings,
            vec![
                ShaderBindingDesc {
                    set: 0,
                    binding: 0,
                    kind: ShaderBindingKind::UniformBuffer,
                    count: 1,
                    stage_mask: stage_mask_for(ShaderStage::Compute),
                },
                ShaderBindingDesc {
                    set: 0,
                    binding: 1,
                    kind: ShaderBindingKind::SampledImage,
                    count: 0,
                    stage_mask: stage_mask_for(ShaderStage::Compute),
                },
                ShaderBindingDesc {
                    set: 0,
                    binding: 2,
                    kind: ShaderBindingKind::Sampler,
                    count: 0,
                    stage_mask: stage_mask_for(ShaderStage::Compute),
                },
                ShaderBindingDesc {
                    set: 0,
                    binding: 3,
                    kind: ShaderBindingKind::StorageBuffer,
                    count: 0,
                    stage_mask: stage_mask_for(ShaderStage::Compute),
                },
                ShaderBindingDesc {
                    set: 1,
                    binding: 0,
                    kind: ShaderBindingKind::StorageImage,
                    count: 1,
                    stage_mask: stage_mask_for(ShaderStage::Compute),
                },
            ]
        );
    }

    #[test]
    fn rejects_mismatched_stage_or_missing_entry_point() {
        let sample = r#"{
            "version": "1.1",
            "parameters": [],
            "entryPoints": [{ "name": "vs_main", "stage": "vertex" }]
        }"#;
        assert!(parse_slang_reflection_json(sample, ShaderStage::Fragment, "vs_main").is_err());
        assert!(parse_slang_reflection_json(sample, ShaderStage::Vertex, "missing").is_err());
    }
}
