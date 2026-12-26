// 可选公共模块 `unbound.lighting`：提供画风中立且 Compute 友好的多光源数据结构与受光/衰减辅助函数。
//
// 约束：
// 1. 不硬编码任何 PBR 专有 BRDF 项，支持前向 PBR、卡通 Cel Shading、延迟光照、体积雾与动态 GI 统一复用；
// 2. 严禁使用隐式屏幕导数或仅限片元阶段的内建指令，确保可在 Compute Shader 中零修改直接导入。

module lighting;

/// GPU 多光源缓冲方向光固定容量（与 Rust 侧 `MAX_GPU_DIRECTIONAL_LIGHTS` 严格一致）。
public static const uint MAX_DIRECTIONAL_LIGHTS = 4u;
/// GPU 多光源缓冲点光源固定容量（与 Rust 侧 `MAX_GPU_POINT_LIGHTS` 严格一致）。
public static const uint MAX_POINT_LIGHTS = 64u;
/// GPU 多光源缓冲聚光灯固定容量（与 Rust 侧 `MAX_GPU_SPOT_LIGHTS` 严格一致）。
public static const uint MAX_SPOT_LIGHTS = 64u;

/// 平行光参数块（16 字节对齐，32 字节，std140/std430 字节一致）。
public struct DirectionalLight {
    /// `xyz` 为指向光源的归一化方向，`w` 为光照强度。
    public float4 dir_intensity;
    /// `xyz` 为线性光色，`w` 为环境光补光权重。
    public float4 color_ambient;
};

/// 点光源参数块（16 字节对齐，32 字节，std140/std430 字节一致）。
public struct PointLight {
    /// `xyz` 为世界空间光源位置，`w` 为有效衰减半径。
    public float4 pos_radius;
    /// `xyz` 为线性光色，`w` 为发光强度。
    public float4 color_intensity;
};

/// 聚光灯参数块（16 字节对齐，64 字节，std140/std430 字节一致）。
public struct SpotLight {
    /// `xyz` 为世界空间光源位置，`w` 为有效衰减半径。
    public float4 pos_radius;
    /// `xyz` 为世界空间光线传播单位方向（从光源指向场景），`w` 为内锥半角余弦 `cos(inner)`。
    public float4 dir_inner_cos;
    /// `xyz` 为线性光色，`w` 为发光强度。
    public float4 color_intensity;
    /// `x` 为外锥半角余弦 `cos(outer)`，`y` 为预计算角度缩放，`z` 为预计算角度偏移，`w` 为标志位。
    public float4 cone_params;
};

/// 多光源缓冲头部计数块（16 字节对齐，16 字节，std140/std430 字节一致）。
public struct LightBufferHeader {
    /// 活跃方向光数量。
    public uint directional_count;
    /// 活跃点光源数量。
    public uint point_count;
    /// 活跃聚光灯数量。
    public uint spot_count;
    /// 预留标志位。
    public uint flags;
};

/// 固定容量多光源统一缓冲（6288 字节，与 Rust `GpuLightBuffer` 字节级一致，兼容 UBO 与 SSBO）。
public struct LightBuffer {
    public LightBufferHeader header;
    public DirectionalLight directional_lights[MAX_DIRECTIONAL_LIGHTS];
    public PointLight point_lights[MAX_POINT_LIGHTS];
    public SpotLight spot_lights[MAX_SPOT_LIGHTS];
};

/// 画风中立的入射光采样结果（供 PBR / Toon / 体积雾 / 动态 GI 按需消费）。
public struct LightSample {
    /// 从着色点指向光源的单位方向向量 `L`。
    public float3 dir_to_light;
    /// 经距离与圆锥衰减调制后的线性 RGB 入射辐射率。
    public float3 radiance;
    /// 标量综合衰减因子（超出半径、外锥外或零光时为 `0.0`）。
    public float attenuation;
    /// 着色点到光源的欧氏距离（方向光固定为 `0.0`）。
    public float distance;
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

/// 计算基于平方反比与四次平滑窗函数的距离衰减（在 `distance >= radius` 处平滑归零）。
public float smooth_distance_attenuation(float dist_sq, float radius) {
    if (radius <= 0.0) {
        return 0.0;
    }
    float safe_radius = max(radius, 1e-4);
    float ratio_sq = dist_sq / (safe_radius * safe_radius);
    float window = saturate(1.0 - ratio_sq * ratio_sq);
    return (window * window) / max(dist_sq, 1e-4);
}

/// 计算点光源基于平方反比与窗口截断的距离衰减。
public float point_light_attenuation(PointLight light, float3 world_pos) {
    float3 delta = light.pos_radius.xyz - world_pos;
    float dist_sq = dot(delta, delta);
    return smooth_distance_attenuation(dist_sq, light.pos_radius.w);
}

/// 计算聚光灯圆锥角度衰减（内锥内为 1.0，内外锥间平滑过渡，外锥外为 0.0）。
public float spot_cone_attenuation(SpotLight light, float3 light_to_point_dir) {
    float3 spot_dir = safe_normalize(light.dir_inner_cos.xyz, float3(0.0, -1.0, 0.0));
    float cd = dot(spot_dir, light_to_point_dir);
    float t = saturate(cd * light.cone_params.y + light.cone_params.z);
    return t * t;
}

/// 计算聚光灯综合衰减（距离平滑窗 × 圆锥角度衰减）。
public float spot_light_attenuation(SpotLight light, float3 world_pos) {
    float3 from_light = world_pos - light.pos_radius.xyz;
    float dist_sq = dot(from_light, from_light);
    float dist_atten = smooth_distance_attenuation(dist_sq, light.pos_radius.w);
    if (dist_atten <= 0.0) {
        return 0.0;
    }
    float dist = sqrt(dist_sq);
    if (dist <= 1e-5) {
        return dist_atten;
    }
    float3 light_to_point_dir = from_light / dist;
    return dist_atten * spot_cone_attenuation(light, light_to_point_dir);
}

/// 采样单盏方向光，返回画风中立的入射光样本。
public LightSample sample_directional_light(DirectionalLight light) {
    LightSample sample;
    float intensity = max(light.dir_intensity.w, 0.0);
    sample.dir_to_light = safe_normalize(light.dir_intensity.xyz, float3(0.0, 1.0, 0.0));
    sample.attenuation = (intensity > 0.0) ? 1.0 : 0.0;
    sample.radiance = max(light.color_ambient.xyz, float3(0.0, 0.0, 0.0)) * intensity;
    sample.distance = 0.0;
    return sample;
}

/// 采样单盏点光源，返回画风中立的入射光样本。
public LightSample sample_point_light(PointLight light, float3 world_pos) {
    LightSample sample;
    float3 to_light = light.pos_radius.xyz - world_pos;
    float dist_sq = dot(to_light, to_light);
    float dist = sqrt(dist_sq);
    float atten = smooth_distance_attenuation(dist_sq, light.pos_radius.w);
    float intensity = max(light.color_intensity.w, 0.0);
    sample.dir_to_light = (dist > 1e-5) ? (to_light / dist) : float3(0.0, 1.0, 0.0);
    sample.attenuation = atten;
    sample.radiance = max(light.color_intensity.xyz, float3(0.0, 0.0, 0.0)) * (intensity * atten);
    sample.distance = dist;
    return sample;
}

/// 采样单盏聚光灯，返回画风中立的入射光样本。
public LightSample sample_spot_light(SpotLight light, float3 world_pos) {
    LightSample sample;
    float3 to_light = light.pos_radius.xyz - world_pos;
    float dist_sq = dot(to_light, to_light);
    float dist = sqrt(dist_sq);
    float dist_atten = smooth_distance_attenuation(dist_sq, light.pos_radius.w);
    float3 dir_to_light = (dist > 1e-5) ? (to_light / dist) : safe_normalize(-light.dir_inner_cos.xyz, float3(0.0, 1.0, 0.0));
    float cone_atten = (dist > 1e-5) ? spot_cone_attenuation(light, -dir_to_light) : 1.0;
    float atten = dist_atten * cone_atten;
    float intensity = max(light.color_intensity.w, 0.0);
    sample.dir_to_light = dir_to_light;
    sample.attenuation = atten;
    sample.radiance = max(light.color_intensity.xyz, float3(0.0, 0.0, 0.0)) * (intensity * atten);
    sample.distance = dist;
    return sample;
}

/// 遍历全部局部光源（点光 + 聚光灯）并累加总入射辐射率（方向无关，适用于体积雾散射与动态 GI 探针）。
public float3 accumulate_local_radiance(LightBuffer lights, float3 world_pos) {
    float3 total = float3(0.0, 0.0, 0.0);
    uint point_count = min(lights.header.point_count, MAX_POINT_LIGHTS);
    for (uint i = 0u; i < point_count; ++i) {
        LightSample s = sample_point_light(lights.point_lights[i], world_pos);
        total += s.radiance;
    }
    uint spot_count = min(lights.header.spot_count, MAX_SPOT_LIGHTS);
    for (uint i = 0u; i < spot_count; ++i) {
        LightSample s = sample_spot_light(lights.spot_lights[i], world_pos);
        total += s.radiance;
    }
    return total;
}

/// 遍历全部局部光源（点光 + 聚光灯）并累加标准 Lambert 漫反射辐照度。
public float3 accumulate_local_lambert(LightBuffer lights, float3 world_pos, float3 normal) {
    float3 n = safe_normalize(normal, float3(0.0, 1.0, 0.0));
    float3 total = float3(0.0, 0.0, 0.0);
    uint point_count = min(lights.header.point_count, MAX_POINT_LIGHTS);
    for (uint i = 0u; i < point_count; ++i) {
        LightSample s = sample_point_light(lights.point_lights[i], world_pos);
        total += s.radiance * lambert_diffuse(n, s.dir_to_light);
    }
    uint spot_count = min(lights.header.spot_count, MAX_SPOT_LIGHTS);
    for (uint i = 0u; i < spot_count; ++i) {
        LightSample s = sample_spot_light(lights.spot_lights[i], world_pos);
        total += s.radiance * lambert_diffuse(n, s.dir_to_light);
    }
    return total;
}

/// 遍历全部局部光源（点光 + 聚光灯）并累加两段式卡通阶梯光照响应（R3 Toon 策略复用入口）。
public float3 accumulate_local_cel(
    LightBuffer lights,
    float3 world_pos,
    float3 normal,
    float threshold,
    float smoothness
) {
    float3 n = safe_normalize(normal, float3(0.0, 1.0, 0.0));
    float3 total = float3(0.0, 0.0, 0.0);
    uint point_count = min(lights.header.point_count, MAX_POINT_LIGHTS);
    for (uint i = 0u; i < point_count; ++i) {
        LightSample s = sample_point_light(lights.point_lights[i], world_pos);
        float band = cel_ramp_2band(half_lambert_diffuse(n, s.dir_to_light), threshold, smoothness);
        total += s.radiance * band;
    }
    uint spot_count = min(lights.header.spot_count, MAX_SPOT_LIGHTS);
    for (uint i = 0u; i < spot_count; ++i) {
        LightSample s = sample_spot_light(lights.spot_lights[i], world_pos);
        float band = cel_ramp_2band(half_lambert_diffuse(n, s.dir_to_light), threshold, smoothness);
        total += s.radiance * band;
    }
    return total;
}

/// 遍历全部活跃光源（方向光 + 点光 + 聚光灯）并累加标准 Lambert 漫反射辐照度。
public float3 accumulate_all_lambert(LightBuffer lights, float3 world_pos, float3 normal) {
    float3 n = safe_normalize(normal, float3(0.0, 1.0, 0.0));
    float3 total = accumulate_local_lambert(lights, world_pos, n);
    uint dir_count = min(lights.header.directional_count, MAX_DIRECTIONAL_LIGHTS);
    for (uint i = 0u; i < dir_count; ++i) {
        LightSample s = sample_directional_light(lights.directional_lights[i]);
        total += s.radiance * lambert_diffuse(n, s.dir_to_light);
    }
    return total;
}
