import unbound.bindless;

[[vk::binding(0, 0)]] Texture2D g_textures_2d[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];
[[vk::binding(2, 0)]] ByteAddressBuffer g_buffers[];
[[vk::binding(5, 0)]] Texture3D g_textures_3d[];
[[vk::binding(6, 0)]] RWTexture2D<float4> g_rw_2d[];

struct CloudShadowPushConstants {
    uint uniform_buf_handle;
    uint shape_noise_handle;
    uint detail_noise_handle;
    uint weather_map_handle;
    uint out_shadow_rw_handle;
    uint repeat_sampler_handle;
    uint shadow_width;
    uint shadow_height;
};

[[vk::push_constant]] CloudShadowPushConstants pc;

struct CloudShadowUniform {
    float4 world_to_uv_c0;
    float4 world_to_uv_c1;
    float4 world_to_uv_c2;
    float4 world_to_uv_c3;
    float4 anchor_and_extent;
    float4 basis_right_and_edge_fade;
    float4 basis_up_and_strength;
    float4 sun_dir_and_min_transmittance;
    float4 shell_and_density;
    float4 wind_and_time;
    float4 shadow_params;
    uint4 flags;
};

CloudShadowUniform load_cloud_shadow_uniform(uint buf_handle) {
    CloudShadowUniform u;
    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(buf_handle)];
    u.world_to_uv_c0 = asfloat(buf.Load4(0u));
    u.world_to_uv_c1 = asfloat(buf.Load4(16u));
    u.world_to_uv_c2 = asfloat(buf.Load4(32u));
    u.world_to_uv_c3 = asfloat(buf.Load4(48u));
    u.anchor_and_extent = asfloat(buf.Load4(64u));
    u.basis_right_and_edge_fade = asfloat(buf.Load4(80u));
    u.basis_up_and_strength = asfloat(buf.Load4(96u));
    u.sun_dir_and_min_transmittance = asfloat(buf.Load4(112u));
    u.shell_and_density = asfloat(buf.Load4(128u));
    u.wind_and_time = asfloat(buf.Load4(144u));
    u.shadow_params = asfloat(buf.Load4(160u));
    u.flags = buf.Load4(176u);
    return u;
}

float height_gradient(float h_norm, float cloud_type) {
    float bottom = smoothstep(0.0, 0.14, h_norm);
    float top_end = lerp(0.55, 1.0, saturate(cloud_type));
    float top = 1.0 - smoothstep(max(top_end - 0.25, 0.18), top_end, h_norm);
    return saturate(bottom * top);
}

float remap_clamped(float val, float lo0, float hi0, float lo1, float hi1) {
    float t = saturate((val - lo0) / max(hi0 - lo0, 1e-5));
    return lerp(lo1, hi1, t);
}

float sample_cloud_density_shadow(CloudShadowUniform u, float3 pos, float shell_min, float shell_max) {
    float h_norm = (pos.y - shell_min) / max(shell_max - shell_min, 1.0);
    if (h_norm <= 0.0 || h_norm >= 1.0) {
        return 0.0;
    }

    float3 wind_offset = u.wind_and_time.xyz * u.wind_and_time.w;
    float2 weather_uv = (pos.xz + wind_offset.xz) / 48000.0 + 0.5;
    float4 weather = sample_bindless_2d_lod(
        g_textures_2d,
        g_samplers,
        pc.weather_map_handle,
        pc.repeat_sampler_handle,
        weather_uv,
        0.0,
        float4(0.6, 0.5, 0.5, 1.0)
    );

    float local_cov = saturate(weather.r * u.shell_and_density.z * 1.45);
    float h_grad = height_gradient(h_norm, weather.b);
    if (local_cov <= 0.01 || h_grad <= 0.001) {
        return 0.0;
    }

    float3 shape_uvw = (pos + wind_offset) / 14000.0;
    float4 shape = sample_bindless_3d_lod(
        g_textures_3d,
        g_samplers,
        pc.shape_noise_handle,
        pc.repeat_sampler_handle,
        shape_uvw,
        0.0,
        float4(0.5, 0.5, 0.5, 0.5)
    );

    float low_fbm = shape.g * 0.625 + shape.b * 0.25 + shape.a * 0.125;
    float base_shape = remap_clamped(shape.r, -(1.0 - low_fbm), 1.0, 0.0, 1.0);
    float shaped = remap_clamped(base_shape * h_grad, 1.0 - local_cov, 1.0, 0.0, 1.0);
    if (shaped <= 0.001) {
        return 0.0;
    }

    float final_density = shaped;
    float erosion_strength = u.shadow_params.y;
    if (erosion_strength > 0.001) {
        float3 detail_uvw = (pos + wind_offset * 1.5) / 2800.0;
        float4 detail = sample_bindless_3d_lod(
            g_textures_3d,
            g_samplers,
            pc.detail_noise_handle,
            pc.repeat_sampler_handle,
            detail_uvw,
            0.0,
            float4(0.5, 0.5, 0.5, 1.0)
        );
        float detail_fbm = detail.r * 0.625 + detail.g * 0.25 + detail.b * 0.125;
        float detail_mod = lerp(detail_fbm, 1.0 - detail_fbm, saturate(h_norm * 5.0));
        final_density = remap_clamped(final_density, detail_mod * 0.35 * erosion_strength, 1.0, 0.0, 1.0);
    }

    return max(final_density * u.shell_and_density.w * (0.65 + 0.35 * weather.g), 0.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.shadow_width || tid.y >= pc.shadow_height) {
        return;
    }

    CloudShadowUniform u = load_cloud_shadow_uniform(pc.uniform_buf_handle);
    float2 uv = (float2(tid.xy) + 0.5) / float2(float(pc.shadow_width), float(pc.shadow_height));

    float edge_fade = clamp(u.basis_right_and_edge_fade.w, 1e-4, 0.5);
    float edge_dist = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    float edge_weight = smoothstep(0.0, edge_fade, edge_dist);

    float3 anchor = u.anchor_and_extent.xyz;
    float extent = max(u.anchor_and_extent.w, 1.0);
    float3 basis_right = u.basis_right_and_edge_fade.xyz;
    float3 basis_up = u.basis_up_and_strength.xyz;
    float shadow_strength = max(u.basis_up_and_strength.w, 0.0);
    float3 sun_dir = u.sun_dir_and_min_transmittance.xyz;
    float min_transmittance = clamp(u.sun_dir_and_min_transmittance.w, 0.0, 1.0);

    float shell_min = u.shell_and_density.x;
    float shell_max = u.shell_and_density.y;
    float safe_sun_y = max(sun_dir.y, 0.08);
    float3 march_dir = normalize(float3(sun_dir.x, safe_sun_y, sun_dir.z));

    float3 ray_origin = anchor
        + basis_right * ((uv.x - 0.5) * extent)
        + basis_up * ((uv.y - 0.5) * extent);

    float t_min = (shell_min - ray_origin.y) / march_dir.y;
    float t_max = (shell_max - ray_origin.y) / march_dir.y;
    float t_start = min(t_min, t_max);
    float t_end = max(t_min, t_max);
    float path_len = min(max(t_end - t_start, 0.0), 30000.0);

    uint march_steps = clamp(u.flags.x, 2u, 32u);
    float step_len = path_len / float(march_steps);
    float sigma_s = 0.0065;

    float optical_depth = 0.0;
    if (edge_weight > 0.0 && step_len > 1e-3 && shadow_strength > 0.0) {
        for (uint i = 0u; i < march_steps; ++i) {
            float t = t_start + (float(i) + 0.5) * step_len;
            float3 pos = ray_origin + march_dir * t;
            float density = sample_cloud_density_shadow(u, pos, shell_min, shell_max);
            optical_depth += density * sigma_s * step_len;
        }
    }

    float raw_t = exp(-optical_depth * shadow_strength);
    float clamped_t = max(raw_t, min_transmittance);
    float final_t = lerp(1.0, clamped_t, edge_weight);
    float effective_tau = optical_depth * edge_weight;

    if (isnan(final_t) || isinf(final_t)) {
        final_t = 1.0;
    }
    if (isnan(effective_tau) || isinf(effective_tau)) {
        effective_tau = 0.0;
    }

    store_bindless_rw_2d(
        g_rw_2d,
        pc.out_shadow_rw_handle,
        int2(tid.xy),
        float4(clamp(final_t, 0.0, 1.0), max(effective_tau, 0.0), edge_weight, 1.0)
    );
}
