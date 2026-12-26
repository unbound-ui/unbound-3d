module volumetric_fog;

import unbound.bindless;
import unbound.csm_shadow;

public static const uint VOL_FOG_FLAG_ENABLED = 1u << 0u;
public static const uint VOL_FOG_FLAG_USE_CSM = 1u << 1u;
public static const uint VOL_FOG_FLAG_USE_NOISE = 1u << 2u;
public static const uint VOL_FOG_FLAG_DISTANT_HEIGHT_FOG = 1u << 3u;
public static const float VOL_FOG_PI = 3.14159265359;

public struct VolumetricFogParams {
    public float4 grid_dims_and_inv_depth;
    public float4 depth_params;
    public uint4 handle_and_flags;
    public float4 blend_params;
};

public struct VolumetricFogDispatchParams {
    public uint4 frame_and_budgets;
    public float4 jitter_and_dt;
};

public float volumetric_fog_sanitize_scalar(float value) {
    if (isnan(value) || isinf(value)) {
        return 0.0;
    }
    return clamp(value, 0.0, 65000.0);
}

public float3 volumetric_fog_sanitize_rgb(float3 color) {
    return float3(
        volumetric_fog_sanitize_scalar(color.r),
        volumetric_fog_sanitize_scalar(color.g),
        volumetric_fog_sanitize_scalar(color.b)
    );
}

public float volumetric_fog_depth_to_slice_w(float linear_depth, VolumetricFogParams p) {
    float z_near = max(p.depth_params.x, 1e-4);
    float z_far = max(p.depth_params.y, z_near + 1e-3);
    float inv_log_ratio = p.depth_params.w;
    float clamped_z = clamp(linear_depth, z_near, z_far);
    return saturate(log(clamped_z / z_near) * inv_log_ratio);
}

public float volumetric_fog_slice_w_to_depth(float slice_w, VolumetricFogParams p) {
    float z_near = max(p.depth_params.x, 1e-4);
    float log_ratio = p.depth_params.z;
    return z_near * exp(saturate(slice_w) * log_ratio);
}

public float volumetric_fog_depth_to_slice_index(float linear_depth, VolumetricFogParams p) {
    return volumetric_fog_depth_to_slice_w(linear_depth, p) * max(p.grid_dims_and_inv_depth.z, 1.0);
}

public float volumetric_fog_slice_index_to_depth(float slice_k, VolumetricFogParams p) {
    return volumetric_fog_slice_w_to_depth(slice_k * p.grid_dims_and_inv_depth.w, p);
}

public float volumetric_fog_henyey_greenstein(float cos_theta, float g) {
    float safe_g = clamp(g, -0.95, 0.95);
    float g2 = safe_g * safe_g;
    float denom = max(1.0 + g2 - 2.0 * safe_g * clamp(cos_theta, -1.0, 1.0), 1e-4);
    return (1.0 - g2) / (4.0 * VOL_FOG_PI * pow(denom, 1.5));
}

public float volumetric_fog_halton(uint index_1based, uint base_val) {
    float f = 1.0;
    float r = 0.0;
    uint i = index_1based;
    uint safe_base = max(base_val, 2u);
    for (uint iter = 0u; iter < 16u; ++iter) {
        if (i == 0u) {
            break;
        }
        f = f / float(safe_base);
        r = r + f * float(i % safe_base);
        i = i / safe_base;
    }
    return r;
}

public float3 volumetric_fog_halton_3d(uint frame_index) {
    uint idx = (frame_index % 16u) + 1u;
    return float3(
        volumetric_fog_halton(idx, 2u) - 0.5,
        volumetric_fog_halton(idx, 3u) - 0.5,
        volumetric_fog_halton(idx, 5u) - 0.5
    );
}

public float4 volumetric_fog_integrate_slice(
    float3 accum_scatter,
    float accum_transmittance,
    float3 slice_scatter,
    float slice_sigma_t,
    float slice_thickness
) {
    float sigma_t = volumetric_fog_sanitize_scalar(slice_sigma_t);
    float dt = volumetric_fog_sanitize_scalar(slice_thickness);
    float3 safe_scatter = volumetric_fog_sanitize_rgb(slice_scatter);
    float slice_trans = exp(-clamp(sigma_t * dt, 0.0, 60.0));
    float3 scatter_int = (sigma_t > 1e-5)
        ? (safe_scatter * ((1.0 - slice_trans) / sigma_t))
        : (safe_scatter * dt);
    float safe_accum_t = saturate(accum_transmittance);
    float3 out_scatter = volumetric_fog_sanitize_rgb(accum_scatter + safe_accum_t * scatter_int);
    float out_trans = saturate(safe_accum_t * slice_trans);
    return float4(out_scatter, out_trans);
}

public float csm_sample_visibility_volumetric_atlas(
    CsmShadowUniform ubo,
    Texture2D shadow_atlas,
    SamplerState shadow_sampler,
    float3 world_pos,
    float linear_view_depth
) {
    CsmCascadeSelection sel = csm_select_cascade(ubo, linear_view_depth);
    if (!sel.in_range) {
        return 1.0;
    }

    uint count = csm_active_cascade_count(ubo);
    float max_split = csm_vec4_at(ubo.cascade_splits, count - 1u);
    if (linear_view_depth > max_split) {
        return 1.0;
    }

    uint safe_idx = min(sel.cascade_index, count - 1u);
    float3 proj = csm_project_to_cascade_local(ubo, safe_idx, world_pos);
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }

    float compare_depth = proj.z - max(ubo.bias_params.x, 0.0);
    float2 atlas_uv = csm_local_uv_to_atlas_uv(ubo, safe_idx, proj.xy);
    float map_depth = shadow_atlas.SampleLevel(shadow_sampler, atlas_uv, 0.0).r;
    float vis = (compare_depth <= map_depth) ? 1.0 : 0.0;

    float fade_start = max_split * 0.95;
    float fade = saturate((linear_view_depth - fade_start) / max(max_split - fade_start, 1e-5));
    return lerp(vis, 1.0, fade);
}

public float csm_sample_visibility_volumetric_array(
    CsmShadowUniform ubo,
    Texture2DArray shadow_maps,
    SamplerState shadow_sampler,
    float3 world_pos,
    float linear_view_depth
) {
    CsmCascadeSelection sel = csm_select_cascade(ubo, linear_view_depth);
    if (!sel.in_range) {
        return 1.0;
    }

    uint count = csm_active_cascade_count(ubo);
    float max_split = csm_vec4_at(ubo.cascade_splits, count - 1u);
    if (linear_view_depth > max_split) {
        return 1.0;
    }

    uint safe_idx = min(sel.cascade_index, count - 1u);
    float3 proj = csm_project_to_cascade_local(ubo, safe_idx, world_pos);
    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }

    float compare_depth = proj.z - max(ubo.bias_params.x, 0.0);
    float map_depth = shadow_maps.SampleLevel(shadow_sampler, float3(proj.xy, float(safe_idx)), 0.0).r;
    float vis = (compare_depth <= map_depth) ? 1.0 : 0.0;

    float fade_start = max_split * 0.95;
    float fade = saturate((linear_view_depth - fade_start) / max(max_split - fade_start, 1e-5));
    return lerp(vis, 1.0, fade);
}

public float4 sample_volumetric_fog(
    Texture3D textures3d[],
    SamplerState samplers[],
    VolumetricFogParams p,
    uint sampler_handle,
    float2 screen_uv,
    float linear_depth
) {
    if ((p.handle_and_flags.w & VOL_FOG_FLAG_ENABLED) == 0u) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    if (!is_valid_handle(p.handle_and_flags.x) || !is_valid_handle(sampler_handle)) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float slice_w = volumetric_fog_depth_to_slice_w(linear_depth, p);
    float4 raw = sample_bindless_3d_lod(
        textures3d,
        samplers,
        p.handle_and_flags.x,
        sampler_handle,
        float3(saturate(screen_uv), slice_w),
        0.0,
        float4(0.0, 0.0, 0.0, 1.0)
    );
    return float4(volumetric_fog_sanitize_rgb(raw.rgb), saturate(volumetric_fog_sanitize_scalar(raw.a)));
}

public float3 apply_volumetric_fog(float3 scene_rgb, float4 fog_scatter_trans) {
    float3 safe_scene = volumetric_fog_sanitize_rgb(scene_rgb);
    float3 scatter = volumetric_fog_sanitize_rgb(fog_scatter_trans.rgb);
    float trans = saturate(volumetric_fog_sanitize_scalar(fog_scatter_trans.a));
    return safe_scene * trans + scatter;
}

public float4 apply_volumetric_fog_premultiplied(float4 premul_rgba, float4 fog_scatter_trans) {
    float3 safe_rgb = volumetric_fog_sanitize_rgb(premul_rgba.rgb);
    float alpha = saturate(volumetric_fog_sanitize_scalar(premul_rgba.a));
    float3 scatter = volumetric_fog_sanitize_rgb(fog_scatter_trans.rgb);
    float trans = saturate(volumetric_fog_sanitize_scalar(fog_scatter_trans.a));
    return float4(safe_rgb * trans + scatter * alpha, alpha);
}

public float3 apply_volumetric_fog_additive(float3 additive_rgb, float4 fog_scatter_trans) {
    float3 safe_rgb = volumetric_fog_sanitize_rgb(additive_rgb);
    float trans = saturate(volumetric_fog_sanitize_scalar(fog_scatter_trans.a));
    return safe_rgb * trans;
}

public float3 apply_volumetric_fog_opaque(
    float3 scene_rgb,
    Texture3D textures3d[],
    SamplerState samplers[],
    VolumetricFogParams p,
    uint sampler_handle,
    float2 screen_uv,
    float linear_depth
) {
    float4 fog = sample_volumetric_fog(textures3d, samplers, p, sampler_handle, screen_uv, linear_depth);
    return apply_volumetric_fog(scene_rgb, fog);
}

public float4 apply_volumetric_fog_forward(
    float4 surface_rgba,
    Texture3D textures3d[],
    SamplerState samplers[],
    VolumetricFogParams p,
    uint sampler_handle,
    float2 screen_uv,
    float linear_depth
) {
    float4 fog = sample_volumetric_fog(textures3d, samplers, p, sampler_handle, screen_uv, linear_depth);
    return apply_volumetric_fog_premultiplied(surface_rgba, fog);
}

public float3 apply_volumetric_fog_stylized(
    float3 scene_rgb,
    Texture3D textures3d[],
    SamplerState samplers[],
    VolumetricFogParams p,
    uint sampler_handle,
    float2 screen_uv,
    float linear_depth,
    float3 inscatter_tint,
    float transmittance_floor
) {
    float4 fog = sample_volumetric_fog(textures3d, samplers, p, sampler_handle, screen_uv, linear_depth);
    float floor_t = saturate(volumetric_fog_sanitize_scalar(transmittance_floor));
    float trans = max(fog.a, floor_t);
    float3 tinted_scatter = fog.rgb * volumetric_fog_sanitize_rgb(inscatter_tint);
    return volumetric_fog_sanitize_rgb(scene_rgb) * trans + tinted_scatter;
}
