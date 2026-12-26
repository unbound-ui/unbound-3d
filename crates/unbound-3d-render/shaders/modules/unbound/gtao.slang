// 可选公共模块 `unbound.gtao`：提供画风中立、Compute 友好的屏幕空间环境光遮蔽（GTAO）采样与调制辅助函数。
//
// 设计约束：
// 1. 画风中立：不绑定任何 PBR BRDF、材质结构或光照方程，且严禁声明固定 Vulkan 绑定槽位；
//    PBR、卡通/Cel Shading 与任意自定义策略均可按需 `import unbound.gtao;` 并自主决定绑定槽位与消费方式。
// 2. Compute 友好：严禁使用隐式屏幕空间导数（`ddx`/`ddy`/`fwidth`）与隐式 LOD 采样，
//    统一使用显式 `SampleLevel(..., 0.0)`，可在 Fragment 与 Compute 着色器中无差别复用。
// 3. 数值安全：对 `NaN` / `Inf` 与越界深度均做确定性回退（默认无遮蔽 `1.0`），确保零污染。

module gtao;

/// 圆周率常量。
public static const float GTAO_PI = 3.14159265358979323846;

/// 半圆周率常量。
public static const float GTAO_HALF_PI = 1.57079632679489661923;

/// Reverse-Z 有效深度下限（远平面清屏值为 `0.0`，低于此阈值视为天空或无效背景像素）。
public static const float GTAO_MIN_VALID_DEPTH = 1e-6;

/// 消毒标量 AO 值：拦截 `NaN`/`Inf` 并钳制到 `[0.0, 1.0]`，异常值回退为 `1.0`（无遮蔽）。
public float gtao_sanitize_ao(float raw_ao) {
    if (isnan(raw_ao) || isinf(raw_ao)) {
        return 1.0;
    }
    return saturate(raw_ao);
}

/// 判断 Reverse-Z 硬件深度是否对应有效几何表面（跳过远平面清屏背景 `0.0`）。
public bool gtao_is_valid_reverse_z_depth(float reverse_z_depth) {
    return !isnan(reverse_z_depth)
        && !isinf(reverse_z_depth)
        && reverse_z_depth > GTAO_MIN_VALID_DEPTH
        && reverse_z_depth <= 1.0;
}

/// 将 `DepthNormalPrepass` 编码的 `[0, 1]` 世界空间法线（`n * 0.5 + 0.5`）解码并安全归一化。
public float3 gtao_decode_world_normal(float3 encoded_normal) {
    float3 n = encoded_normal * 2.0 - 1.0;
    float len_sq = dot(n, n);
    if (!isfinite(len_sq) || len_sq <= 1e-8) {
        return float3(0.0, 1.0, 0.0);
    }
    return n * rsqrt(len_sq);
}

/// 计算 Jiménez et al. (2016) GTAO 单切片解析半球可见度积分。
///
/// - `h1`：负方向地平线夹角（弧度，已钳制到 `[n - pi/2, n]`）；
/// - `h2`：正方向地平线夹角（弧度，已钳制到 `[n, n + pi/2]`）；
/// - `n`：投影法线与视线向量夹角（弧度，`[-pi/2, pi/2]`）。
public float gtao_integrate_arc(float h1, float h2, float n) {
    float cos_n = cos(n);
    float sin_n = sin(n);
    float arc1 = 0.25 * (-cos(2.0 * h1 - n) + cos_n + 2.0 * h1 * sin_n);
    float arc2 = 0.25 * (-cos(2.0 * h2 - n) + cos_n + 2.0 * h2 * sin_n);
    return max(arc1 + arc2, 0.0);
}

/// 从屏幕空间 GTAO 纹理采样标量环境光遮蔽因子（`1.0` = 无遮蔽，`0.0` = 全遮蔽）。
///
/// 采用显式 `SampleLevel(..., 0.0)`，兼容 Fragment 与 Compute 着色器。
public float sample_screen_ao(
    Texture2D ao_texture,
    SamplerState ao_sampler,
    float2 screen_uv
) {
    float raw_ao = ao_texture.SampleLevel(ao_sampler, saturate(screen_uv), 0.0).r;
    return gtao_sanitize_ao(raw_ao);
}

/// 按强度权重采样屏幕空间 AO（`strength = 0.0` 时恒返回 `1.0`，`1.0` 为全量应用）。
public float sample_screen_ao_weighted(
    Texture2D ao_texture,
    SamplerState ao_sampler,
    float2 screen_uv,
    float strength
) {
    float ao = sample_screen_ao(ao_texture, ao_sampler, screen_uv);
    float w = isfinite(strength) ? saturate(strength) : 0.0;
    return lerp(1.0, ao, w);
}

/// 使用屏幕空间 AO 调制间接环境光辐射度（仅作用于间接光，绝不乘直接光）。
public float3 gtao_apply_ambient_occlusion(float3 ambient_radiance, float ao) {
    return ambient_radiance * gtao_sanitize_ao(ao);
}

/// Jiménez et al. (2016) 多次反弹近似：按表面基础反射率保留深凹角处的色彩饱和度，避免死黑。
public float3 gtao_multi_bounce_ao(float ao, float3 base_albedo) {
    float safe_ao = gtao_sanitize_ao(ao);
    float3 albedo = saturate(base_albedo);
    float3 a = 2.0404 * albedo - 0.3324;
    float3 b = -4.7951 * albedo + 0.6417;
    float3 c = 2.7552 * albedo + 0.6903;
    return saturate(safe_ao * ((safe_ao * a + b) * safe_ao + c));
}

/// 风格化/卡通着色器可选 AO 辅助：将遮蔽区域的间接光向自定义阴影色调（`shadow_tint`）偏移。
public float3 gtao_apply_stylized_ao(
    float3 indirect_color,
    float3 shadow_tint,
    float ao,
    float tint_strength
) {
    float safe_ao = gtao_sanitize_ao(ao);
    float w = isfinite(tint_strength) ? saturate(tint_strength) : 0.0;
    float occlusion = (1.0 - safe_ao) * w;
    return lerp(indirect_color, indirect_color * saturate(shadow_tint), occlusion);
}

// ============================================================================
// Frozen R4/R5 DepthNormalPrepass G-Buffer contract (shared by GTAO/SSR/SSGI):
//   RG = octahedral world-space unit normal mapped to [0, 1]
//   B  = perceptual roughness in [0, 1]
//   A  = packed SurfaceShadingFlags bitmask (exact integer in FP16, up to 10 bits)
// ============================================================================

/// SurfaceShadingFlags bit: surface receives IBL / environment reflections (exempts DEFAULT_TOON).
public static const uint PREPASS_SURFACE_FLAG_RECEIVE_IBL = 1u << 3u;

/// SurfaceShadingFlags bit: surface casts inverted-hull outline (typically Toon).
public static const uint PREPASS_SURFACE_FLAG_CAST_OUTLINE = 1u << 5u;

/// Octahedral fold helper for the negative Z hemisphere.
public float2 prepass_oct_wrap(float2 v) {
    return (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

/// Encode a world-space normal into a [0, 1] octahedral 2-channel pair.
public float2 prepass_encode_oct_normal(float3 world_normal) {
    float len_sq = dot(world_normal, world_normal);
    float3 unit_n = (isfinite(len_sq) && len_sq > 1e-8)
        ? (world_normal * rsqrt(len_sq))
        : float3(0.0, 1.0, 0.0);
    float l1 = abs(unit_n.x) + abs(unit_n.y) + abs(unit_n.z);
    float3 p = (l1 > 1e-8) ? (unit_n / l1) : float3(0.0, 1.0, 0.0);
    float2 oct = (p.z >= 0.0) ? p.xy : prepass_oct_wrap(p.xy);
    return saturate(oct * 0.5 + 0.5);
}

/// Decode a [0, 1] octahedral 2-channel normal back to a unit world-space normal.
public float3 prepass_decode_oct_normal(float2 encoded_oct) {
    float2 f = encoded_oct * 2.0 - 1.0;
    float3 n = float3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-n.z, 0.0);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    float len_sq = dot(n, n);
    if (!isfinite(len_sq) || len_sq <= 1e-8) {
        return float3(0.0, 1.0, 0.0);
    }
    return n * rsqrt(len_sq);
}

/// Pack lower 10 bits of SurfaceShadingFlags into an exact FP16-representable float.
public float prepass_pack_surface_flags(uint surface_flags) {
    return float(surface_flags & 0x3FFu);
}

/// Unpack SurfaceShadingFlags bitmask from the G-Buffer alpha channel.
public uint prepass_unpack_surface_flags(float packed_flags) {
    if (!isfinite(packed_flags) || packed_flags <= 0.0) {
        return 0u;
    }
    return uint(packed_flags + 0.5) & 0x3FFu;
}

/// Encode world normal, roughness, and SurfaceShadingFlags into the Rgba16Float prepass target.
public float4 prepass_encode_gbuffer(
    float3 world_normal,
    float roughness,
    uint surface_flags
) {
    float2 oct_01 = prepass_encode_oct_normal(world_normal);
    float safe_rough = isfinite(roughness) ? saturate(roughness) : 1.0;
    return float4(oct_01.x, oct_01.y, safe_rough, prepass_pack_surface_flags(surface_flags));
}

/// Decode the Rgba16Float prepass target into world normal, roughness, and SurfaceShadingFlags.
public void prepass_decode_gbuffer(
    float4 encoded,
    out float3 world_normal,
    out float roughness,
    out uint surface_flags
) {
    world_normal = prepass_decode_oct_normal(encoded.rg);
    roughness = isfinite(encoded.b) ? saturate(encoded.b) : 1.0;
    surface_flags = prepass_unpack_surface_flags(encoded.a);
}

