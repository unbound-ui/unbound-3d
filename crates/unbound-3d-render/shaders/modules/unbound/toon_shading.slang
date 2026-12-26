// 可选公共模块 `unbound.toon_shading`：提供纯数学、无绑定索引的卡通（Toon / Cel Shading）着色与描边辅助函数。
//
// 设计约束：
// 1. 纯数学、零绑定：严禁声明任何 Vulkan 资源绑定或 Push Constant 属性，
//    所有材质参数、光照样本与阴影/AO 因子均通过形参传入，供策略入口着色器按需 `import unbound.toon_shading;` 复用。
// 2. Compute 友好：严禁使用隐式屏幕空间导数或隐式 LOD 采样，
//    确保可在片元着色器、顶点描边着色器与 Compute 管线中零修改直接导入。

module toon_shading;

/// 材质着色标记位（与 Rust 侧 `unbound_3d_core::SurfaceShadingFlags` 逐位对齐）。
public static const uint SURFACE_FLAG_RECEIVE_SHADOWS = 1u << 0u;
/// 接收共享屏幕空间 GTAO 环境遮蔽。
public static const uint SURFACE_FLAG_RECEIVE_AO = 1u << 1u;
/// 接收共享高度雾与大气散射。
public static const uint SURFACE_FLAG_RECEIVE_FOG = 1u << 2u;
/// 接收基于图像的环境光照（IBL）。
public static const uint SURFACE_FLAG_RECEIVE_IBL = 1u << 3u;
/// 接收场景局部光源（点光源与聚光灯）。
public static const uint SURFACE_FLAG_RECEIVE_LOCAL_LIGHTS = 1u << 4u;
/// 允许参与反面外扩描边 Pass。
public static const uint SURFACE_FLAG_CAST_OUTLINE = 1u << 5u;

/// 卡通材质 Uniform 参数块（144 字节，std140/std430 16 字节对齐）。
///
/// 由策略私有的 Set 1 材质 UBO/SSBO 承载，不膨胀 96B `GpuInstanceData`。
public struct ToonMaterialParams {
    /// 基础反照率乘子（线性 RGBA）。
    public float4 base_color;
    /// `xyz` 为暗部阴影染色乘子（线性 RGB），`w` 为 Cel Ramp 分段数（`>= 2.0`）。
    public float4 shadow_tint_and_bands;
    /// `x = cel_threshold`, `y = cel_smoothness`, `z = specular_size`, `w = specular_smoothness`。
    public float4 cel_and_specular_params;
    /// `xyz` 为阶梯高光颜色（线性 RGB），`w` 为高光强度倍率。
    public float4 specular_color_intensity;
    /// `xyz` 为边缘光颜色（线性 RGB），`w` 为边缘光强度倍率。
    public float4 rim_color_intensity;
    /// `x = rim_power`, `y = rim_threshold`, `z = rim_smoothness`, `w = reserved`。
    public float4 rim_params;
    /// 反面外扩描边颜色（线性 RGBA）。
    public float4 outline_color;
    /// `x = outline_width`, `y = outline_min_distance`, `z = outline_max_distance`, `w = reserved`。
    public float4 outline_params;
    /// `x = shadow_weight`, `y = ao_weight`, `z = fog_weight`, `w = asfloat(shading_flags_bits)`。
    public float4 reception_weights;
};

/// 安全归一化向量，避免退化零向量产生 NaN。
public float3 toon_safe_normalize(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-5) ? (v / len) : fallback;
}

/// 读取受 `SurfaceShadingFlags` 门控与 `[0.0, 1.0]` 钳制后的有效接收权重。
public float toon_effective_reception_weight(uint shading_flags, uint required_flag, float weight) {
    if ((shading_flags & required_flag) == 0u) {
        return 0.0;
    }
    return saturate(weight);
}

/// 按材质阴影接收权重调制共享 CSM 阴影可见度（`weight = 0` 时返回 `1.0`，保持脸部等区域无阴影脏斑）。
public float toon_apply_shadow_reception(float shadow_visibility, float shadow_weight, uint shading_flags) {
    float w = toon_effective_reception_weight(shading_flags, SURFACE_FLAG_RECEIVE_SHADOWS, shadow_weight);
    return lerp(1.0, saturate(shadow_visibility), w);
}

/// 按材质 AO 接收权重调制共享 GTAO 环境遮蔽因子（`weight = 0` 时返回 `1.0`）。
public float toon_apply_ao_reception(float ao_factor, float ao_weight, uint shading_flags) {
    float w = toon_effective_reception_weight(shading_flags, SURFACE_FLAG_RECEIVE_AO, ao_weight);
    return lerp(1.0, saturate(ao_factor), w);
}

/// 按材质雾效接收权重调制共享高度雾/大气雾混合因子（`weight = 0` 时返回 `0.0`）。
public float toon_apply_fog_reception(float fog_factor, float fog_weight, uint shading_flags) {
    float w = toon_effective_reception_weight(shading_flags, SURFACE_FLAG_RECEIVE_FOG, fog_weight);
    return saturate(fog_factor) * w;
}

/// 计算两段式抗锯齿卡通阶梯明暗因子（输入 `ndotl_mapped` 通常为 Half-Lambert `[0, 1]`）。
public float toon_cel_ramp_2band(float ndotl_mapped, float threshold, float smoothness) {
    float half_w = max(smoothness * 0.5, 1e-4);
    float t = saturate(threshold);
    return smoothstep(t - half_w, t + half_w, saturate(ndotl_mapped));
}

/// 计算多段式抗锯齿卡通 Cel Ramp（支持 `bands >= 2`，输出位于 `[0.0, 1.0]`）。
///
/// - 当 `bands <= 2` 时直接退化为标准两段式 [`toon_cel_ramp_2band`]；
/// - 当 `bands > 2` 时以 `threshold` 偏移光照响应并划分为 `bands - 1` 个平滑阶梯。
public float toon_cel_ramp_multiband(float ndotl_mapped, uint bands, float threshold, float smoothness) {
    if (bands <= 2u) {
        return toon_cel_ramp_2band(ndotl_mapped, threshold, smoothness);
    }
    uint clamped_bands = min(bands, 8u);
    float steps = float(clamped_bands - 1u);
    float shifted = saturate(ndotl_mapped + (0.5 - saturate(threshold)));
    float scaled = shifted * steps;
    float band_index = floor(scaled);
    float frac_part = scaled - band_index;
    float half_w = clamp(smoothness * steps * 0.5, 1e-4, 0.5);
    float smooth_step = smoothstep(0.5 - half_w, 0.5 + half_w, frac_part);
    return saturate((band_index + smooth_step) / steps);
}

/// 计算卡通阶梯高光（基于 Blinn-Phong 半程向量 `NdotH` 的硬/软边阶梯截断）。
public float toon_stepped_specular(
    float3 normal,
    float3 view_dir,
    float3 light_dir,
    float specular_size,
    float smoothness
) {
    float3 n = toon_safe_normalize(normal, float3(0.0, 1.0, 0.0));
    float3 v = toon_safe_normalize(view_dir, float3(0.0, 0.0, 1.0));
    float3 l = toon_safe_normalize(light_dir, float3(0.0, 1.0, 0.0));
    if (dot(n, l) <= 0.0) {
        return 0.0;
    }
    float3 h = toon_safe_normalize(v + l, n);
    float ndoth = saturate(dot(n, h));
    float threshold = saturate(1.0 - saturate(specular_size));
    float half_w = max(smoothness * 0.5, 1e-4);
    return smoothstep(threshold - half_w, threshold + half_w, ndoth);
}

/// 计算视角相关卡通边缘光（Rim Light）阶梯因子。
public float toon_rim_light(
    float3 normal,
    float3 view_dir,
    float power,
    float threshold,
    float smoothness
) {
    float3 n = toon_safe_normalize(normal, float3(0.0, 1.0, 0.0));
    float3 v = toon_safe_normalize(view_dir, float3(0.0, 0.0, 1.0));
    float fresnel = pow(saturate(1.0 - saturate(dot(n, v))), max(power, 0.1));
    float half_w = max(smoothness * 0.5, 1e-4);
    float t = saturate(threshold);
    return smoothstep(t - half_w, t + half_w, fresnel);
}

/// 计算受主光方向调制的卡通边缘光（仅在受光侧及切线侧增强，避免暗背过曝）。
public float toon_lit_rim_light(
    float3 normal,
    float3 view_dir,
    float3 light_dir,
    float power,
    float threshold,
    float smoothness
) {
    float3 n = toon_safe_normalize(normal, float3(0.0, 1.0, 0.0));
    float3 l = toon_safe_normalize(light_dir, float3(0.0, 1.0, 0.0));
    float rim = toon_rim_light(n, view_dir, power, threshold, smoothness);
    float light_mask = saturate(dot(n, l) * 0.5 + 0.5);
    return rim * light_mask;
}

/// 计算经视距钳制后的世界空间描边外扩宽度。
///
/// 通过将观察距离钳制在 `[min_distance, max_distance]` 并按比例缩放，
/// 避免镜头贴近时描边过粗或拉远时描边锯齿闪烁/过度膨胀。
public float toon_clamped_outline_width(
    float base_width,
    float view_distance,
    float min_distance,
    float max_distance
) {
    float safe_width = max(base_width, 0.0);
    float safe_min = max(min_distance, 1e-4);
    float safe_max = max(max_distance, safe_min);
    float clamped_dist = clamp(max(view_distance, 0.0), safe_min, safe_max);
    float distance_scale = clamped_dist / safe_min;
    return safe_width * sqrt(distance_scale);
}

/// 计算反面外扩描边后的世界空间顶点坐标（支持平滑法线与视距钳制）。
public float3 toon_extrude_outline_world_pos(
    float3 world_pos,
    float3 smooth_world_normal,
    float3 camera_pos,
    float base_width,
    float min_distance,
    float max_distance
) {
    float3 n = toon_safe_normalize(smooth_world_normal, float3(0.0, 1.0, 0.0));
    float view_dist = length(camera_pos - world_pos);
    float width = toon_clamped_outline_width(base_width, view_dist, min_distance, max_distance);
    return world_pos + n * width;
}

/// 综合评估主方向光下的卡通表面着色结果（结合多段 Cel Ramp、材质独立阴影/AO 权重、阶梯高光与边缘光）。
public float3 toon_shade_directional(
    ToonMaterialParams mat,
    float3 world_normal,
    float3 view_dir,
    float3 light_dir,
    float3 light_radiance,
    float3 ambient_radiance,
    float shadow_visibility,
    float ao_factor
) {
    uint flags = asuint(mat.reception_weights.w);
    float3 n = toon_safe_normalize(world_normal, float3(0.0, 1.0, 0.0));
    float3 v = toon_safe_normalize(view_dir, float3(0.0, 0.0, 1.0));
    float3 l = toon_safe_normalize(light_dir, float3(0.0, 1.0, 0.0));

    float half_lambert = saturate(dot(n, l) * 0.5 + 0.5);
    float effective_shadow = toon_apply_shadow_reception(
        shadow_visibility,
        mat.reception_weights.x,
        flags
    );
    float effective_ao = toon_apply_ao_reception(
        ao_factor,
        mat.reception_weights.y,
        flags
    );

    uint bands = uint(max(mat.shadow_tint_and_bands.w, 2.0));
    float cel = toon_cel_ramp_multiband(
        half_lambert * effective_shadow,
        bands,
        mat.cel_and_specular_params.x,
        mat.cel_and_specular_params.y
    );

    float3 albedo = max(mat.base_color.xyz, float3(0.0, 0.0, 0.0));
    float3 shadow_color = albedo * saturate(mat.shadow_tint_and_bands.xyz);
    float3 diffuse_tint = lerp(shadow_color, albedo, cel);

    float spec_mask = toon_stepped_specular(
        n,
        v,
        l,
        mat.cel_and_specular_params.z,
        mat.cel_and_specular_params.w
    ) * effective_shadow;
    float3 specular = max(mat.specular_color_intensity.xyz, float3(0.0, 0.0, 0.0))
        * (max(mat.specular_color_intensity.w, 0.0) * spec_mask);

    float rim_mask = toon_lit_rim_light(
        n,
        v,
        l,
        mat.rim_params.x,
        mat.rim_params.y,
        mat.rim_params.z
    );
    float3 rim = max(mat.rim_color_intensity.xyz, float3(0.0, 0.0, 0.0))
        * (max(mat.rim_color_intensity.w, 0.0) * rim_mask);

    float3 direct = diffuse_tint * max(light_radiance, float3(0.0, 0.0, 0.0)) + specular;
    float3 ambient = albedo * max(ambient_radiance, float3(0.0, 0.0, 0.0)) * effective_ao;
    return direct + ambient + rim;
}
