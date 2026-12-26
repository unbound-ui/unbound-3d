module ddgi_shade;

static const float DDGI_SHADE_PI = 3.14159265359;

public struct DdgiHitInfo {
    public bool hit;
    public float t;
    public float3 world_pos;
    public float3 world_normal;
    public float3 albedo;
    public float3 emissive;
    public uint material_id;
    public bool back_face;
};

public struct DdgiShadeParams {
    public float3 sun_dir;
    public float sun_intensity;
    public float3 sun_color;
    public float sky_intensity;
    public float3 sky_zenith;
    public float _pad0;
    public float3 sky_horizon;
    public float back_face_weight;
};

static float3 safe_normalize_or_up(float3 v) {
    float len_sq = dot(v, v);
    return (len_sq > 1e-12) ? (v * rsqrt(len_sq)) : float3(0.0, 1.0, 0.0);
}

public float4 ddgi_shade_hit(
    DdgiHitInfo hit,
    float3 ray_dir,
    DdgiShadeParams params
) {
    float3 d = safe_normalize_or_up(ray_dir);
    float3 sky_horizon = max(params.sky_horizon, float3(0.0));
    float3 sky_zenith = max(params.sky_zenith, float3(0.0));
    float sky_intensity = max(params.sky_intensity, 0.0);

    if (!hit.hit) {
        float sky_t = saturate(d.y);
        float3 sky_radiance = lerp(sky_horizon, sky_zenith, sky_t) * sky_intensity;
        return float4(sky_radiance, max(hit.t, 0.0));
    }

    if (hit.back_face) {
        float bf_scale = max(params.back_face_weight, 1e-3);
        float neg_dist = -max(hit.t, 1e-4) * bf_scale;
        return float4(float3(0.0), neg_dist);
    }

    float3 n = safe_normalize_or_up(hit.world_normal);
    float3 l = safe_normalize_or_up(params.sun_dir);
    float ndotl = max(dot(n, l), 0.0);

    float3 diffuse_albedo = max(hit.albedo, float3(0.0)) / DDGI_SHADE_PI;
    float3 direct = diffuse_albedo * max(params.sun_color, float3(0.0)) * max(params.sun_intensity, 0.0) * ndotl;

    float hemi_t = saturate(n.y * 0.5 + 0.5);
    float3 sky_ambient = diffuse_albedo * lerp(sky_horizon, sky_zenith, hemi_t) * sky_intensity;

    float3 radiance = max(hit.emissive, float3(0.0)) + direct + sky_ambient;
    return float4(radiance, max(hit.t, 0.0));
}

/// Extended hit shading that adds clamped previous-frame multi-bounce diffuse irradiance
/// damped by `multi_bounce_weight` (default 0.85) to guarantee energy stability across frames.
public float4 ddgi_shade_hit_with_indirect(
    DdgiHitInfo hit,
    float3 ray_dir,
    DdgiShadeParams params,
    float3 prev_indirect_irradiance,
    float multi_bounce_weight
) {
    float4 base_shaded = ddgi_shade_hit(hit, ray_dir, params);
    if (!hit.hit || hit.back_face) {
        return base_shaded;
    }

    float3 safe_irr = all(isfinite(prev_indirect_irradiance))
        ? clamp(prev_indirect_irradiance, float3(0.0), float3(64.0))
        : float3(0.0);
    float weight = clamp(multi_bounce_weight, 0.0, 0.95);
    float3 diffuse_albedo = clamp(hit.albedo, float3(0.0), float3(1.0)) / DDGI_SHADE_PI;
    float3 multi_bounce = diffuse_albedo * safe_irr * weight;
    return float4(max(base_shaded.rgb + multi_bounce, float3(0.0)), base_shaded.w);
}
