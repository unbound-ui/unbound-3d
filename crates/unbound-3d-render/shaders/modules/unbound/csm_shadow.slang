// 可选公共模块 `unbound.csm_shadow`：提供画风中立、Compute 友好的多级联方向光阴影（CSM）采样函数。
//
// 设计约束：
// 1. 画风中立：不绑定任何 PBR BRDF、材质结构或光照方程，仅返回标量阴影可见度 `[0.0, 1.0]`，
//    供前向 PBR、风格化 Toon/Cel Shading 与自定义策略直接 `import unbound.csm_shadow;` 复用。
// 2. Compute 友好（反向预留给 R5 体积雾与动态 GI）：严禁使用隐式屏幕空间导数（`ddx`/`ddy`/`fwidth`）
//    及隐式 LOD 采样（`Sample`/`SampleCmp`），全部深度读取统一使用显式 `SampleLevel(..., 0.0)`。

module csm_shadow;

/// 最大支持的 CSM 阴影级联数量（与 Rust 侧 `MAX_CSM_CASCADES` 单一真源严格对齐）。
public static const uint MAX_CSM_CASCADES = 4u;

/// PCF 滤波模式：关闭滤波（单点硬阴影，适合极致性能或风格化硬边阴影）。
public static const uint CSM_PCF_NONE = 0u;
/// PCF 滤波模式：3x3 均匀核滤波（9 taps）。
public static const uint CSM_PCF_3X3 = 1u;
/// PCF 滤波模式：5x5 均匀核滤波（25 taps）。
public static const uint CSM_PCF_5X5 = 2u;

/// CSM 多级联阴影 Uniform 数据块（384 字节，std140/std430 16 字节对齐，列主序矩阵）。
///
/// 布局与 Rust 侧 `unbound_3d_pipelines::passes::csm_shadow::CsmShadowUniform` 逐字节对应。
public struct CsmShadowUniform {
    /// 各级联光空间正交视图投影矩阵（`[0, 1]` 深度，列主序）。
    public float4x4 light_view_proj[4];
    /// 各级联视锥切片的线性观察空间远边界深度（未启用槽位填极大值）。
    public float4 cascade_splits;
    /// 各级联阴影贴图单纹素对应的世界空间尺寸（用于按级联自适应缩放 Normal Bias）。
    public float4 cascade_texel_sizes;
    /// 各级联在 2D Atlas 中的 UV 矩形 `(u_offset, v_offset, u_scale, v_scale)`；
    /// 使用独立 `Texture2DArray` 时每槽固定为 `(0, 0, 1, 1)`。
    public float4 atlas_uv_rects[4];
    /// `x = depth_bias`, `y = slope_bias`, `z = normal_bias`, `w = cascade_blend_fraction`。
    public float4 bias_params;
    /// `x = inv_resolution`, `y = pcf_radius_texels`, `z = cascade_count`, `w = pcf_kernel`。
    public float4 filter_params;
};

/// 级联选择与过渡混合带计算结果。
public struct CsmCascadeSelection {
    /// 主采样级联索引（`0..cascade_count`）。
    public uint cascade_index;
    /// 过渡混合目标次级联索引（未进入混合带时与 `cascade_index` 相同）。
    public uint next_cascade_index;
    /// 次级联混合权重（`0.0` 表示纯主级联，`1.0` 表示完全过渡至次级联）。
    public float blend_weight;
    /// 当前观察深度是否落在有效级联覆盖区间内。
    public bool in_range;
};

/// 按索引读取 `float4` 中的标量分量（避免动态索引在部分驱动上的兼容性问题）。
public float csm_vec4_at(float4 v, uint idx) {
    if (idx == 0u) {
        return v.x;
    }
    if (idx == 1u) {
        return v.y;
    }
    if (idx == 2u) {
        return v.z;
    }
    return v.w;
}

/// 读取已启用的级联数量（钳制在 `1..=MAX_CSM_CASCADES`）。
public uint csm_active_cascade_count(CsmShadowUniform ubo) {
    uint raw_count = uint(ubo.filter_params.z + 0.5);
    return clamp(raw_count, 1u, MAX_CSM_CASCADES);
}

/// 根据线性观察空间深度选择主级联、次级联与平滑过渡混合权重。
public CsmCascadeSelection csm_select_cascade(CsmShadowUniform ubo, float linear_view_depth) {
    CsmCascadeSelection sel;
    uint count = csm_active_cascade_count(ubo);
    sel.cascade_index = count - 1u;
    sel.next_cascade_index = count - 1u;
    sel.blend_weight = 0.0;
    sel.in_range = false;

    if (linear_view_depth < 0.0) {
        return sel;
    }

    float prev_split = 0.0;
    for (uint i = 0u; i < MAX_CSM_CASCADES; ++i) {
        if (i >= count) {
            break;
        }
        float split_far = csm_vec4_at(ubo.cascade_splits, i);
        if (linear_view_depth <= split_far) {
            sel.cascade_index = i;
            sel.next_cascade_index = i;
            sel.in_range = true;

            float blend_frac = clamp(ubo.bias_params.w, 0.0, 0.5);
            if (blend_frac > 1e-4 && (i + 1u) < count) {
                float span = max(split_far - prev_split, 1e-4);
                float blend_width = span * blend_frac;
                float blend_start = split_far - blend_width;
                if (linear_view_depth > blend_start) {
                    sel.next_cascade_index = i + 1u;
                    sel.blend_weight = smoothstep(blend_start, split_far, linear_view_depth);
                }
            }
            return sel;
        }
        prev_split = split_far;
    }

    return sel;
}

/// 计算结合恒定深度偏移与坡度自适应偏移（Slope-Scaled Depth Bias）的总深度偏移。
public float csm_compute_depth_bias(CsmShadowUniform ubo, float ndotl) {
    float base_bias = max(ubo.bias_params.x, 0.0);
    float slope_bias = max(ubo.bias_params.y, 0.0);
    float grazing = 1.0 - saturate(ndotl);
    return base_bias + slope_bias * grazing;
}

/// 沿世界空间几何法线施加按级联纹素尺寸缩放的 Normal Bias，缓解自阴影条纹（Shadow Acne）。
public float3 csm_apply_normal_bias(
    CsmShadowUniform ubo,
    uint cascade_idx,
    float3 world_pos,
    float3 world_normal,
    float ndotl
) {
    uint safe_idx = min(cascade_idx, MAX_CSM_CASCADES - 1u);
    float normal_bias = max(ubo.bias_params.z, 0.0);
    float texel_world = max(csm_vec4_at(ubo.cascade_texel_sizes, safe_idx), 1e-4);
    float slope_scale = 0.25 + 0.75 * (1.0 - saturate(ndotl));
    float n_len = length(world_normal);
    float3 n = (n_len > 1e-5) ? (world_normal / n_len) : float3(0.0, 1.0, 0.0);
    return world_pos + n * (normal_bias * texel_world * slope_scale);
}

/// 将世界坐标投影至指定级联的局部阴影 UV（`[0, 1]^2`）与光空间深度（`[0, 1]`）。
public float3 csm_project_to_cascade_local(
    CsmShadowUniform ubo,
    uint cascade_idx,
    float3 world_pos
) {
    uint safe_idx = min(cascade_idx, MAX_CSM_CASCADES - 1u);
    float4 light_clip = mul(ubo.light_view_proj[safe_idx], float4(world_pos, 1.0));
    float inv_w = (abs(light_clip.w) > 1e-6) ? (1.0 / light_clip.w) : 1.0;
    float3 ndc = light_clip.xyz * inv_w;
    float2 uv = ndc.xy * 0.5 + 0.5;
    return float3(uv, ndc.z);
}

/// 将局部级联 UV `[0, 1]^2` 映射至 2D Atlas 象限 UV，并做半纹素内缩防止跨象限采样渗漏。
public float2 csm_local_uv_to_atlas_uv(
    CsmShadowUniform ubo,
    uint cascade_idx,
    float2 local_uv
) {
    uint safe_idx = min(cascade_idx, MAX_CSM_CASCADES - 1u);
    float4 rect = ubo.atlas_uv_rects[safe_idx];
    float half_texel = 0.5 * max(ubo.filter_params.x, 0.0);
    float2 min_uv = rect.xy + float2(half_texel, half_texel);
    float2 max_uv = rect.xy + rect.zw - float2(half_texel, half_texel);
    float2 mapped = rect.xy + local_uv * rect.zw;
    return clamp(mapped, min_uv, max(max_uv, min_uv));
}

/// 解析 PCF 核半径（`0` = 单点，`1` = 3x3，`2` = 5x5）。
public int csm_pcf_half_width(CsmShadowUniform ubo) {
    uint mode = uint(ubo.filter_params.w + 0.5);
    if (mode >= CSM_PCF_5X5) {
        return 2;
    }
    if (mode == CSM_PCF_3X3) {
        return 1;
    }
    return 0;
}

/// 在 `Texture2DArray` 上对指定级联执行 Compute 友好（显式 `SampleLevel(..., 0.0)`）PCF 阴影采样。
///
/// 返回标量可见度：`0.0` 为完全阴影，`1.0` 为完全受光。
public float csm_sample_cascade_pcf_array(
    CsmShadowUniform ubo,
    Texture2DArray shadow_maps,
    SamplerState shadow_sampler,
    uint cascade_idx,
    float3 world_pos,
    float3 world_normal,
    float ndotl
) {
    uint safe_idx = min(cascade_idx, csm_active_cascade_count(ubo) - 1u);
    float3 biased_pos = csm_apply_normal_bias(ubo, safe_idx, world_pos, world_normal, ndotl);
    float3 proj = csm_project_to_cascade_local(ubo, safe_idx, biased_pos);

    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }

    float compare_depth = proj.z - csm_compute_depth_bias(ubo, ndotl);
    int half_w = csm_pcf_half_width(ubo);
    if (half_w == 0) {
        float map_depth = shadow_maps.SampleLevel(shadow_sampler, float3(proj.xy, float(safe_idx)), 0.0).r;
        return (compare_depth <= map_depth) ? 1.0 : 0.0;
    }

    float step_uv = max(ubo.filter_params.x, 0.0) * max(ubo.filter_params.y, 0.0);
    float lit = 0.0;
    float total_taps = 0.0;

    for (int dy = -half_w; dy <= half_w; ++dy) {
        for (int dx = -half_w; dx <= half_w; ++dx) {
            float2 sample_uv = saturate(proj.xy + float2(float(dx), float(dy)) * step_uv);
            float map_depth = shadow_maps.SampleLevel(
                shadow_sampler,
                float3(sample_uv, float(safe_idx)),
                0.0
            ).r;
            lit += (compare_depth <= map_depth) ? 1.0 : 0.0;
            total_taps += 1.0;
        }
    }

    return lit / max(total_taps, 1.0);
}

/// 在单张 2D Atlas（或单级联 2D 阴影贴图）上对指定级联执行 Compute 友好 PCF 阴影采样。
///
/// 返回标量可见度：`0.0` 为完全阴影，`1.0` 为完全受光。
public float csm_sample_cascade_pcf_atlas(
    CsmShadowUniform ubo,
    Texture2D shadow_atlas,
    SamplerState shadow_sampler,
    uint cascade_idx,
    float3 world_pos,
    float3 world_normal,
    float ndotl
) {
    uint safe_idx = min(cascade_idx, csm_active_cascade_count(ubo) - 1u);
    float3 biased_pos = csm_apply_normal_bias(ubo, safe_idx, world_pos, world_normal, ndotl);
    float3 proj = csm_project_to_cascade_local(ubo, safe_idx, biased_pos);

    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }

    float compare_depth = proj.z - csm_compute_depth_bias(ubo, ndotl);
    int half_w = csm_pcf_half_width(ubo);
    if (half_w == 0) {
        float2 atlas_uv = csm_local_uv_to_atlas_uv(ubo, safe_idx, proj.xy);
        float map_depth = shadow_atlas.SampleLevel(shadow_sampler, atlas_uv, 0.0).r;
        return (compare_depth <= map_depth) ? 1.0 : 0.0;
    }

    float step_local = max(ubo.filter_params.x, 0.0) * max(ubo.filter_params.y, 0.0);
    float lit = 0.0;
    float total_taps = 0.0;

    for (int dy = -half_w; dy <= half_w; ++dy) {
        for (int dx = -half_w; dx <= half_w; ++dx) {
            float2 local_uv = saturate(proj.xy + float2(float(dx), float(dy)) * step_local);
            float2 atlas_uv = csm_local_uv_to_atlas_uv(ubo, safe_idx, local_uv);
            float map_depth = shadow_atlas.SampleLevel(shadow_sampler, atlas_uv, 0.0).r;
            lit += (compare_depth <= map_depth) ? 1.0 : 0.0;
            total_taps += 1.0;
        }
    }

    return lit / max(total_taps, 1.0);
}

/// 完整多级联可见度采样入口（`Texture2DArray` 版本）：自动级联选择 + PCF + 级联过渡带平滑混合。
public float csm_sample_visibility_array(
    CsmShadowUniform ubo,
    Texture2DArray shadow_maps,
    SamplerState shadow_sampler,
    float3 world_pos,
    float3 world_normal,
    float ndotl,
    float linear_view_depth
) {
    CsmCascadeSelection sel = csm_select_cascade(ubo, linear_view_depth);
    if (!sel.in_range) {
        return 1.0;
    }

    float vis_primary = csm_sample_cascade_pcf_array(
        ubo,
        shadow_maps,
        shadow_sampler,
        sel.cascade_index,
        world_pos,
        world_normal,
        ndotl
    );
    if (sel.blend_weight <= 1e-4 || sel.next_cascade_index == sel.cascade_index) {
        return vis_primary;
    }

    float vis_next = csm_sample_cascade_pcf_array(
        ubo,
        shadow_maps,
        shadow_sampler,
        sel.next_cascade_index,
        world_pos,
        world_normal,
        ndotl
    );
    return lerp(vis_primary, vis_next, sel.blend_weight);
}

/// 完整多级联可见度采样入口（2D Atlas / 单图版本）：自动级联选择 + PCF + 级联过渡带平滑混合。
public float csm_sample_visibility_atlas(
    CsmShadowUniform ubo,
    Texture2D shadow_atlas,
    SamplerState shadow_sampler,
    float3 world_pos,
    float3 world_normal,
    float ndotl,
    float linear_view_depth
) {
    CsmCascadeSelection sel = csm_select_cascade(ubo, linear_view_depth);
    if (!sel.in_range) {
        return 1.0;
    }

    float vis_primary = csm_sample_cascade_pcf_atlas(
        ubo,
        shadow_atlas,
        shadow_sampler,
        sel.cascade_index,
        world_pos,
        world_normal,
        ndotl
    );
    if (sel.blend_weight <= 1e-4 || sel.next_cascade_index == sel.cascade_index) {
        return vis_primary;
    }

    float vis_next = csm_sample_cascade_pcf_atlas(
        ubo,
        shadow_atlas,
        shadow_sampler,
        sel.next_cascade_index,
        world_pos,
        world_normal,
        ndotl
    );
    return lerp(vis_primary, vis_next, sel.blend_weight);
}
