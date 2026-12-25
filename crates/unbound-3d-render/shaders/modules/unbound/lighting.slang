// 可选公共模块 `unbound.lighting`：提供画风中立的灯光数据结构与常用光照/风格化着色辅助函数。
//
// 不强制任何 PBR 或表面着色器模板，支持前向 PBR、卡通 Cel Shading、边缘光与延迟光照按需复用。

module lighting;

/// 平行光参数块（16 字节对齐）。
public struct DirectionalLight {
    /// `xyz` 为指向光源的归一化方向，`w` 为光照强度。
    public float4 dir_intensity;
    /// `xyz` 为线性光色，`w` 为环境光补光权重。
    public float4 color_ambient;
};

/// 点光源参数块（16 字节对齐）。
public struct PointLight {
    /// `xyz` 为世界空间光源位置，`w` 为有效衰减半径。
    public float4 pos_radius;
    /// `xyz` 为线性光色，`w` 为发光强度。
    public float4 color_intensity;
};

/// 安全归一化向量，避免零向量产生 NaN。
public float3 safe_normalize(float3 v, float3 fallback) {
    float len = length(v);
    return (len > 1e-5) ? (v / len) : fallback;
}

/// 计算标准 Lambert 漫反射因子 `max(dot(n, l), 0.0)`。
public float lambert_diffuse(float3 normal, float3 light_dir) {
    return max(dot(normal, light_dir), 0.0);
}

/// 计算 Half-Lambert 漫反射因子（常用于柔和阴影与风格化着色）。
public float half_lambert_diffuse(float3 normal, float3 light_dir) {
    return dot(normal, light_dir) * 0.5 + 0.5;
}

/// 计算两段式卡通阶梯光照响应（带抗锯齿过渡宽度 `smoothness`）。
public float cel_ramp_2band(float ndotl, float threshold, float smoothness) {
    float half_w = max(smoothness * 0.5, 1e-4);
    return smoothstep(threshold - half_w, threshold + half_w, ndotl);
}

/// 计算 Schlick Fresnel 项。
public float3 fresnel_schlick(float cos_theta, float3 f0) {
    float factor = pow(saturate(1.0 - cos_theta), 5.0);
    return f0 + (float3(1.0, 1.0, 1.0) - f0) * factor;
}

/// 计算 Blinn-Phong 高光项（适用于轻量级风格化高光或调试着色）。
public float blinn_phong_specular(float3 normal, float3 view_dir, float3 light_dir, float shininess) {
    float3 half_vec = safe_normalize(view_dir + light_dir, normal);
    float ndoth = max(dot(normal, half_vec), 0.0);
    return pow(ndoth, max(shininess, 1.0));
}

/// 计算边缘光（Rim Light）因子。
public float rim_light(float3 normal, float3 view_dir, float power) {
    float ndotv = saturate(dot(normal, view_dir));
    return pow(1.0 - ndotv, max(power, 1e-3));
}

/// 计算点光源基于平方反比与窗口截断的距离衰减。
public float point_light_attenuation(PointLight light, float3 world_pos) {
    float3 delta = light.pos_radius.xyz - world_pos;
    float dist_sq = dot(delta, delta);
    float radius = max(light.pos_radius.w, 1e-4);
    float ratio_sq = dist_sq / (radius * radius);
    float window = saturate(1.0 - ratio_sq * ratio_sq);
    return (window * window) / max(dist_sq, 1e-4);
}
