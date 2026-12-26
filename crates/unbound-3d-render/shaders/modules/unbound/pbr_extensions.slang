// 可选公共模块 `unbound.pbr_extensions`：提供 256B `PbrMaterialSlot` 静态内联布局与
// Clearcoat（清漆）/ Subsurface Scattering（次表面散射）/ Anisotropy（各向异性）纯数学 BRDF。
//
// 设计约束：
// 1. 纯数学、零绑定：严禁声明任何 Vulkan 资源绑定或 Push Constant，兼容 Fragment 与 Compute；
// 2. 逐字节对齐 Rust 侧 `unbound_3d_render::PbrMaterialSlot`（256B，16B 对齐）；
// 3. 普通 PBR 材质经 `(pbr_material_flags(extra_flags) & MAT_FLAGS_PBR_EXT_MASK) == 0u` 零开销早退。

module pbr_extensions;

static const float PBR_EXT_PI = 3.14159265359;

/// 材质位标志 `bit 0`：启用清漆（Clearcoat）扩展。
public static const uint MAT_FLAG_CLEARCOAT = 1u << 0u;
/// 材质位标志 `bit 1`：启用次表面散射（Subsurface Scattering）扩展。
public static const uint MAT_FLAG_SUBSURFACE = 1u << 1u;
/// 材质位标志 `bit 2`：启用各向异性（Anisotropy）扩展。
public static const uint MAT_FLAG_ANISOTROPY = 1u << 2u;
/// 材质位标志 `bit 3`：允许接收贴花（Clustered Forward Decals）。
public static const uint MAT_FLAG_RECEIVE_DECALS = 1u << 3u;
/// 材质位标志 `bit 4`：启用 `224..240` 折射内联参数块。
public static const uint MAT_FLAG_TRANSMISSION_INLINE = 1u << 4u;
/// 高级 PBR 扩展早退位掩码（`0x07u`）。
public static const uint MAT_FLAGS_PBR_EXT_MASK =
    MAT_FLAG_CLEARCOAT | MAT_FLAG_SUBSURFACE | MAT_FLAG_ANISOTROPY;

/// 256 字节静态内联 PBR 材质槽位（与 Rust `PbrMaterialSlot` 逐字节对齐）。
public struct PbrMaterialSlot {
    // 0..80（与既有 MaterialUniform 逐字节一致）
    public float4 base_color;
    public float4 emissive_strength;
    public float4 pbr_params;
    public float4 alpha_flags;
    public float4 extra_flags;

    // 80..128: Clearcoat (48B)
    public float4 clearcoat_params;
    public uint4 clearcoat_tex_handles;
    public float4 clearcoat_tint_pad;

    // 128..176: Subsurface Scattering (48B)
    public float4 sss_color_strength;
    public float4 sss_params;
    public uint4 sss_tex_handles;

    // 176..224: Anisotropy (48B)
    public float4 anisotropy_params;
    public uint4 anisotropy_tex_handles;
    public float4 anisotropy_reserved;

    // 224..256: Tail (32B)
    public float4 transmission_ext;
    public float4 reserved_tail;
};

/// 清漆层直接光照评估结果：包含清漆高光辐射率与底层能量守恒衰减系数。
public struct ClearcoatDirectResult {
    /// 清漆层镜面反射贡献（已乘 `clearcoat_factor` 与 `clearcoat_tint`）。
    public float3 clearcoat_specular;
    /// 底层材质的能量守恒透射衰减因子 `1.0 - clearcoat_factor * Fc`（位于 `[0.0, 1.0]`）。
    public float base_attenuation;
    /// 视角相关的清漆 Fresnel 项（供 IBL 底层能量守恒衰减使用）。
    public float view_fresnel;
};

/// 安全归一化向量，避免零向量引发 NaN/Inf。
public float3 pbr_ext_safe_normalize(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-5) ? (v / len) : fallback;
}

/// 从 `extra_flags.y` 读取 `material_flags: u32` 位掩码。
public uint pbr_material_flags(float4 extra_flags) {
    return asuint(extra_flags.y);
}

/// 判断是否启用了任意 Clearcoat / SSS / Anisotropy 扩展（零开销早退门控）。
public bool pbr_has_any_extension(uint material_flags) {
    return (material_flags & MAT_FLAGS_PBR_EXT_MASK) != 0u;
}

/// 从电介质折射率 IOR 计算正入射 Fresnel 反射率 `F0 = ((ior - 1) / (ior + 1))^2`。
public float ior_to_f0(float ior) {
    float safe_ior = clamp(ior, 1.0, 3.0);
    float r = (safe_ior - 1.0) / (safe_ior + 1.0);
    return r * r;
}

/// 标量 Schlick Fresnel 近似。
public float fresnel_schlick_scalar(float cos_theta, float f0) {
    return f0 + (1.0 - f0) * pow(saturate(1.0 - cos_theta), 5.0);
}

float pbr_ext_distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PBR_EXT_PI * denom * denom, 1e-5);
}

float pbr_ext_geometry_schlick_ggx(float ndotx, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-5);
}

float pbr_ext_geometry_smith(float ndotv, float ndotl, float roughness) {
    return pbr_ext_geometry_schlick_ggx(ndotv, roughness)
        * pbr_ext_geometry_schlick_ggx(ndotl, roughness);
}

/// 评估能量守恒双层清漆（Clearcoat）直接光高光与底层衰减系数。
///
/// - 清漆粗糙度钳制在 `[0.045, 1.0]`，IOR 默认 `1.5`（`F0 = 0.04`）；
/// - 掠射角下清漆 Fresnel 趋近 `1.0`，清晰呈现二次高光峰并按 `1.0 - factor * Fc` 衰减底层能量。
public ClearcoatDirectResult evaluate_clearcoat_direct(
    float4 clearcoat_params,
    float4 clearcoat_tint_pad,
    float3 n_clearcoat,
    float3 v,
    float3 l,
    float3 h
) {
    ClearcoatDirectResult res;
    float factor = saturate(clearcoat_params.x);
    if (factor <= 1e-5) {
        res.clearcoat_specular = float3(0.0, 0.0, 0.0);
        res.base_attenuation = 1.0;
        res.view_fresnel = 0.0;
        return res;
    }

    float cc_roughness = clamp(clearcoat_params.y, 0.045, 1.0);
    float f0_cc = ior_to_f0(clearcoat_params.z);
    float3 tint = max(clearcoat_tint_pad.rgb, float3(0.0, 0.0, 0.0));

    float ndotv = max(dot(n_clearcoat, v), 1e-4);
    float ndotl = max(dot(n_clearcoat, l), 0.0);
    float ndoth = max(dot(n_clearcoat, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);

    float fc = fresnel_schlick_scalar(hdotv, f0_cc);
    float fc_v = fresnel_schlick_scalar(ndotv, f0_cc);
    float d_cc = pbr_ext_distribution_ggx(ndoth, cc_roughness);
    float g_cc = pbr_ext_geometry_smith(ndotv, ndotl, cc_roughness);
    float spec_scalar = (d_cc * g_cc * fc) / max(4.0 * ndotv * ndotl, 1e-4);

    res.clearcoat_specular = tint * (spec_scalar * factor);
    res.base_attenuation = saturate(1.0 - factor * fc);
    res.view_fresnel = saturate(factor * fc_v);
    return res;
}

/// 评估次表面散射（Subsurface Scattering）的 Wrap Diffuse + 背光透射近似贡献。
///
/// 结合视角相关背光透射（`dot(V, -(L + N * distortion))^power`）与阴影过渡区 Wrap Diffuse，
/// 仅作用于非金属分量 `(1.0 - metallic)`，避免在金属表面产生非物理透射。
public float3 evaluate_subsurface_scattering(
    float4 sss_color_strength,
    float4 sss_params,
    float3 albedo,
    float3 radiance,
    float3 n,
    float3 v,
    float3 l,
    float metallic
) {
    float strength = saturate(sss_color_strength.w) * (1.0 - saturate(metallic));
    if (strength <= 1e-5) {
        return float3(0.0, 0.0, 0.0);
    }

    float3 scatter_color = max(sss_color_strength.rgb, float3(0.0, 0.0, 0.0));
    float thickness_scale = max(sss_params.x, 0.0);
    float distortion = saturate(sss_params.y);
    float power = clamp(sss_params.z, 0.1, 64.0);
    float ambient_scatter = saturate(sss_params.w);

    // 视角相关背光透射项（Frostbite / GDC 2011 近似）。
    float3 h_back = pbr_ext_safe_normalize(l + n * distortion, l);
    float v_dot_back = saturate(dot(v, -h_back));
    float back_trans = (pow(v_dot_back, power) + ambient_scatter) * thickness_scale;

    // 阴影明暗交界区柔和 Wrap 散射项（在 dot(N, L) <= 0 附近平滑峰值）。
    float ndotl_raw = dot(n, l);
    float wrap = 0.5;
    float wrap_ndotl = saturate((ndotl_raw + wrap) / (1.0 + wrap));
    float terminator_band = wrap_ndotl * (1.0 - saturate(ndotl_raw));

    float scatter_energy = (back_trans + terminator_band * thickness_scale) / PBR_EXT_PI;
    return scatter_color * albedo * radiance * (strength * scatter_energy);
}

/// 评估基于切线/副切线旋转的各向异性 GGX 镜面反射 BRDF（Burley / Filament 能量一致形式）。
///
/// - `anisotropy_params.x` 为强度 `[-1, 1]`，正值沿旋转后切线方向拉长高光，负值沿副切线方向拉长；
/// - `anisotropy_params.yz` 为预计算的 `(cos(rotation), sin(rotation))`。
public float3 evaluate_anisotropic_ggx_specular(
    float4 anisotropy_params,
    float3 t_vec,
    float3 b_vec,
    float3 n,
    float3 v,
    float3 l,
    float3 h,
    float roughness,
    float3 fresnel,
    float ndotv,
    float ndotl
) {
    float strength = clamp(anisotropy_params.x, -1.0, 1.0);
    float rot_cos = anisotropy_params.y;
    float rot_sin = anisotropy_params.z;

    // 按 (rot_cos, rot_sin) 在切平面内旋转正交切线基。
    float3 t_rot = pbr_ext_safe_normalize(t_vec * rot_cos + b_vec * rot_sin, t_vec);
    float3 b_rot = pbr_ext_safe_normalize(-t_vec * rot_sin + b_vec * rot_cos, b_vec);

    float alpha = roughness * roughness;
    float at = max(alpha * (1.0 + strength), 1e-3);
    float ab = max(alpha * (1.0 - strength), 1e-3);

    float tdoth = dot(t_rot, h);
    float bdoth = dot(b_rot, h);
    float ndoth = max(dot(n, h), 0.0);

    // Anisotropic GGX NDF（D_GGX_Anisotropic）。
    float a2 = at * ab;
    float3 d_vec = float3(ab * tdoth, at * bdoth, a2 * ndoth);
    float d_len_sq = dot(d_vec, d_vec);
    float w = a2 / max(d_len_sq, 1e-6);
    float d_aniso = a2 * w * w / PBR_EXT_PI;

    // Height-correlated Smith-GGX 各向异性可见性函数（已含 1 / (4 * NdotV * NdotL)）。
    float tdotv = dot(t_rot, v);
    float bdotv = dot(b_rot, v);
    float tdotl = dot(t_rot, l);
    float bdotl = dot(b_rot, l);
    float lambda_v = ndotl * length(float3(at * tdotv, ab * bdotv, ndotv));
    float lambda_l = ndotv * length(float3(at * tdotl, ab * bdotl, ndotl));
    float vis_aniso = 0.5 / max(lambda_v + lambda_l, 1e-5);

    return fresnel * (d_aniso * vis_aniso);
}
