// 程序化大气天空盒片元着色器（Slang）：
// 基于物理近似 Rayleigh/Mie 大气散射与太阳盘渲染线性 HDR 背景，支持无接缝半球过渡与太阳高度角联动。

struct SkyAtmospherePushConstants {
    // xyz = camera_right * tan(fov_x / 2)，w = far_plane_ndc_z（Reverse-Z 为 0.0，Standard-Z 为 1.0）
    float4 camera_right_far_z;
    // xyz = camera_up * tan(fov_y / 2)，w = sun_disc_cos_angle
    float4 camera_up_sun_cos;
    // xyz = camera_forward（归一化），w = sun_intensity
    float4 camera_forward_sun_intensity;
    // xyz = sun_direction（指向太阳方向，归一化），w = rayleigh_strength
    float4 sun_dir_rayleigh;
    // xyz = zenith_tint（线性 RGB），w = mie_strength
    float4 zenith_tint_mie;
    // xyz = horizon_tint（线性 RGB），w = mie_anisotropy
    float4 horizon_tint_mie_g;
    // xyz = ground_color（线性 RGB），w = sun_disc_intensity
    float4 ground_color_disc_intensity;
    // x = exposure，y = horizon_falloff，z = sky_luminance_scale，w = reserved
    float4 atmosphere_params;
};

[[vk::push_constant]]
SkyAtmospherePushConstants pc;

struct FsInput {
    [[vk::location(0)]] float2 v_ndc : TEXCOORD0;
};

static const float PI = 3.14159265;

float3 safe_normalize(float3 v, float3 fallback) {
    float len_sq = dot(v, v);
    if (len_sq > 1e-12) {
        return v * rsqrt(len_sq);
    }
    return fallback;
}

float henyey_greenstein(float cos_theta, float g) {
    float g_clamped = clamp(g, -0.95, 0.95);
    float g2 = g_clamped * g_clamped;
    float denom = max(1.0 + g2 - 2.0 * g_clamped * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

[shader("fragment")]
float4 main(FsInput input) : SV_Target0 {
    // 正高度 Vulkan 视口下 ndc.y = -1 对应图像顶部（+up），ndc.y = +1 对应图像底部（-up）。
    float3 raw_ray = pc.camera_forward_sun_intensity.xyz
        + pc.camera_right_far_z.xyz * input.v_ndc.x
        - pc.camera_up_sun_cos.xyz * input.v_ndc.y;
    float3 view_dir = safe_normalize(raw_ray, float3(0.0, 0.0, -1.0));
    float3 sun_dir = safe_normalize(pc.sun_dir_rayleigh.xyz, float3(0.0, 1.0, 0.0));

    float sun_elev = sun_dir.y;
    float view_y = view_dir.y;
    float cos_theta = clamp(dot(view_dir, sun_dir), -1.0, 1.0);

    // 太阳高度角驱动昼夜与暮光色温权重。
    float day_factor = smoothstep(-0.12, 0.32, sun_elev);
    float twilight_factor = smoothstep(-0.22, 0.05, sun_elev) * (1.0 - smoothstep(0.08, 0.50, sun_elev));
    float sun_above_horizon = smoothstep(-0.04, 0.04, sun_elev);

    // 太阳路径大气光学厚度与波长相关 Rayleigh 消光（低角度自然红移）。
    float sun_air_mass = 1.0 / (max(sun_elev, 0.0) + 0.14);
    float3 beta_rayleigh = float3(0.058, 0.135, 0.331);
    float3 sun_transmittance = exp(-beta_rayleigh * (sun_air_mass * 0.55));

    // 天顶与地平线散射基色（高太阳蓝天，低太阳暖色地平线与暮光）。
    float3 noon_zenith = pc.zenith_tint_mie.xyz * float3(0.14, 0.38, 0.92);
    float3 twilight_zenith = pc.zenith_tint_mie.xyz * float3(0.08, 0.12, 0.30);
    float3 night_zenith = float3(0.012, 0.018, 0.045);
    float3 zenith_color = lerp(night_zenith, noon_zenith, day_factor) + twilight_zenith * (twilight_factor * 0.65);

    float3 day_horizon = pc.horizon_tint_mie_g.xyz * float3(0.55, 0.72, 0.92);
    float3 sunset_horizon = pc.horizon_tint_mie_g.xyz * float3(1.35, 0.52, 0.18);
    float3 night_horizon = float3(0.025, 0.032, 0.060);
    float3 horizon_color = lerp(night_horizon, day_horizon, day_factor)
        + sunset_horizon * (twilight_factor * 1.15);

    float horizon_falloff = max(pc.atmosphere_params.y, 0.5);
    float rayleigh_strength = max(pc.sun_dir_rayleigh.w, 0.0);
    float mie_strength = max(pc.zenith_tint_mie.w, 0.0);
    float sun_intensity = max(pc.camera_forward_sun_intensity.w, 0.0);

    // 上半球天空散射（Rayleigh + Mie 前向散射）。
    float up_y = max(view_y, 0.0);
    float horizon_blend = pow(clamp(1.0 - up_y, 0.0, 1.0), horizon_falloff);
    float rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    float mie_phase = henyey_greenstein(cos_theta, pc.horizon_tint_mie_g.w);

    float3 sky_base = lerp(zenith_color, horizon_color, horizon_blend);
    float3 rayleigh_scatter = sky_base * (0.65 + 0.35 * rayleigh_phase) * rayleigh_strength;
    float3 mie_scatter = sun_transmittance * (mie_phase * mie_strength * (0.35 + 1.45 * horizon_blend)) * sun_above_horizon;

    // 太阳盘与柔和日晕（仅在地平线以上渲染）。
    float sun_cos = pc.camera_up_sun_cos.w;
    float disc_mask = smoothstep(sun_cos - 0.0012, sun_cos + 0.0003, cos_theta);
    float corona = pow(max(cos_theta, 0.0), 48.0) * 0.25;
    float disc_intensity = max(pc.ground_color_disc_intensity.w, 0.0);
    float3 sun_disc = sun_transmittance * (disc_mask * disc_intensity + corona) * sun_above_horizon;

    float3 upper_sky = (rayleigh_scatter + mie_scatter + sun_disc) * sun_intensity;

    // 下半球地面渐变：在地平线处与天空无缝衔接，避免硬接缝。
    float ground_t = smoothstep(0.0, 0.35, max(-view_y, 0.0));
    float3 ground_lit = pc.ground_color_disc_intensity.xyz
        * (0.12 + 0.88 * day_factor)
        * (0.45 + 0.55 * sun_transmittance)
        * sun_intensity;
    float3 horizon_seam = (horizon_color * rayleigh_strength * 0.85) * sun_intensity;
    float3 lower_hemisphere = lerp(horizon_seam, ground_lit, ground_t);

    float hemi_blend = smoothstep(-0.02, 0.02, view_y);
    float3 radiance = lerp(lower_hemisphere, upper_sky, hemi_blend);

    float scale = max(pc.atmosphere_params.x, 0.0) * max(pc.atmosphere_params.z, 0.0);
    float3 hdr = max(radiance * scale, float3(0.0));
    return float4(hdr, 1.0);
}
