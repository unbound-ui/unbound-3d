// Near-field Screen-Space Global Illumination (SSGI) compute tracing shader.
//
// Operates at half resolution (960x540 at 1080p) using Hi-Z or linear depth marching
// with cosine-weighted hemisphere directions over a < 1.5 m near-field radius.
// Decodes `prepass_normal` via unfiltered `Load` + `prepass_decode_gbuffer` ([FOW-08]),
// suppresses Toon surfaces (`CAST_OUTLINE` or missing `RECEIVE_IBL`), guards reprojection
// with `HISTORY_VALID`, and outputs `(ssgi_irradiance.rgb, w_ssgi_near)` into Rgba16Float.

import unbound.gtao;

[[vk::binding(0, 0)]] Texture2D<float> u_hiz_depth;
[[vk::binding(1, 0)]] Texture2D<float4> u_prepass_normal;
[[vk::binding(2, 0)]] Texture2D<float2> u_motion_vectors;
[[vk::binding(3, 0)]] Texture2D<float4> u_prev_hdr;
[[vk::binding(4, 0)]] SamplerState u_linear_sampler;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> u_ssgi_raw_output;

struct SsgiTracePushConstants {
    float4 view_row0_near;
    float4 view_row1_far;
    float4 view_row2_flags;
    float4 proj_params;
    float4 ssgi_params0;
    float4 ssgi_params1;
    float4 viewport_params;
    float4 inv_viewport_params;
};

[[vk::push_constant]] SsgiTracePushConstants pc;

static const uint SSGI_FLAG_HISTORY_VALID = 1u << 0u;
static const uint SSGI_FLAG_LINEAR_FALLBACK = 1u << 1u;
static const uint SSGI_FLAG_IS_ORTHO = 1u << 2u;

bool is_ortho_projection() {
    uint mode_flags = uint(max(pc.view_row2_flags.w, 0.0) + 0.5);
    return (mode_flags & SSGI_FLAG_IS_ORTHO) != 0u;
}

float linearize_reverse_z(float rz) {
    float n = max(pc.view_row0_near.w, 1e-5);
    float f = max(pc.view_row1_far.w, n + 1e-4);
    if (is_ortho_projection()) {
        return f - saturate(rz) * (f - n);
    }
    float denom = n + saturate(rz) * (f - n);
    return (n * f) / max(denom, 1e-6);
}

float3 reconstruct_view_pos(float2 uv, float rz) {
    float lin_z = linearize_reverse_z(rz);
    float2 ndc = uv * 2.0 - 1.0;
    float xy_scale = is_ortho_projection() ? 1.0 : lin_z;
    return float3(
        ndc.x * pc.proj_params.z * xy_scale,
        ndc.y * pc.proj_params.w * xy_scale,
        -lin_z
    );
}

float3 project_view_to_screen(float3 vp) {
    float n = max(pc.view_row0_near.w, 1e-5);
    float f = max(pc.view_row1_far.w, n + 1e-4);
    float lin_z = max(-vp.z, n);
    if (is_ortho_projection()) {
        float2 ndc = float2(vp.x * pc.proj_params.x, vp.y * pc.proj_params.y);
        float rz = (f - lin_z) / max(f - n, 1e-5);
        return float3(ndc * 0.5 + 0.5, rz);
    }
    float2 ndc = float2(vp.x * pc.proj_params.x, vp.y * pc.proj_params.y) / lin_z;
    float rz = ((n * f) / lin_z - n) / max(f - n, 1e-5);
    return float3(ndc * 0.5 + 0.5, rz);
}

float3 world_to_view_normal(float3 world_n) {
    float3 vn = float3(
        dot(pc.view_row0_near.xyz, world_n),
        dot(pc.view_row1_far.xyz, world_n),
        dot(pc.view_row2_flags.xyz, world_n)
    );
    float len_sq = dot(vn, vn);
    if (!isfinite(len_sq) || len_sq <= 1e-8) {
        return float3(0.0, 0.0, 1.0);
    }
    return vn * rsqrt(len_sq);
}

float sample_depth_mip(float2 uv, int mip) {
    uint w = 1u;
    uint h = 1u;
    uint levels = 1u;
    u_hiz_depth.GetDimensions(uint(mip), w, h, levels);
    int2 mip_size = max(int2(int(w), int(h)), int2(1, 1));
    int2 coord = clamp(int2(uv * float2(mip_size)), int2(0, 0), mip_size - int2(1, 1));
    return u_hiz_depth.Load(int3(coord, mip));
}

float interleaved_gradient_noise(uint2 coord, uint frame_idx) {
    float2 p = float2(coord) + float2(float(frame_idx & 63u) * 5.588238, float(frame_idx & 63u) * 3.141592);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

float3 build_orthonormal_basis_dir(float3 n, float phi, float cos_theta) {
    float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    float3 up = (abs(n.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, n));
    float3 bitangent = cross(n, tangent);
    return normalize(
        tangent * (cos(phi) * sin_theta)
        + bitangent * (sin(phi) * sin_theta)
        + n * cos_theta
    );
}

bool is_toon_suppressed(uint surface_flags) {
    return ((surface_flags & PREPASS_SURFACE_FLAG_CAST_OUTLINE) != 0u)
        || ((surface_flags & PREPASS_SURFACE_FLAG_RECEIVE_IBL) == 0u);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint ssgi_w = uint(pc.viewport_params.x + 0.5);
    uint ssgi_h = uint(pc.viewport_params.y + 0.5);
    if (tid.x >= ssgi_w || tid.y >= ssgi_h) {
        return;
    }

    int2 out_coord = int2(int(tid.x), int(tid.y));
    uint mode_flags = uint(max(pc.view_row2_flags.w, 0.0) + 0.5);
    if ((mode_flags & SSGI_FLAG_HISTORY_VALID) == 0u) {
        u_ssgi_raw_output[out_coord] = float4(0.0);
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) * pc.inv_viewport_params.xy;
    int2 full_size = int2(int(pc.viewport_params.z + 0.5), int(pc.viewport_params.w + 0.5));
    int2 full_coord = clamp(int2(uv * float2(full_size)), int2(0, 0), full_size - int2(1, 1));

    float center_depth = u_hiz_depth.Load(int3(full_coord, 0));
    if (!gtao_is_valid_reverse_z_depth(center_depth)) {
        u_ssgi_raw_output[out_coord] = float4(0.0);
        return;
    }

    float4 encoded_gbuffer = u_prepass_normal.Load(int3(full_coord, 0));
    float3 world_n;
    float roughness;
    uint surface_flags;
    prepass_decode_gbuffer(encoded_gbuffer, world_n, roughness, surface_flags);

    if (is_toon_suppressed(surface_flags)) {
        u_ssgi_raw_output[out_coord] = float4(0.0);
        return;
    }

    float3 view_pos = reconstruct_view_pos(uv, center_depth);
    float3 view_n = world_to_view_normal(world_n);

    float near_radius = max(pc.ssgi_params0.x, 0.1);
    float thickness = max(pc.ssgi_params0.y, 0.02);
    uint ray_count = clamp(uint(pc.ssgi_params0.z + 0.5), 1u, 8u);
    uint max_steps = clamp(uint(pc.ssgi_params0.w + 0.5), 4u, 32u);

    float edge_fade = clamp(pc.ssgi_params1.x, 0.01, 0.45);
    float max_luma_clamp = max(pc.ssgi_params1.y, 1.0);
    int hiz_max_mip = max(int(pc.ssgi_params1.z + 0.5) - 1, 0);
    uint frame_idx = uint(max(pc.ssgi_params1.w, 0.0) + 0.5);
    bool use_linear = (mode_flags & SSGI_FLAG_LINEAR_FALLBACK) != 0u;

    float ign = interleaved_gradient_noise(tid.xy, frame_idx);
    float two_pi = 6.28318530718;

    float3 accum_irradiance = float3(0.0);
    float accum_weight = 0.0;

    for (uint r = 0u; r < ray_count; ++r) {
        float u_phi = frac(ign + (float(r) + 0.5) / float(ray_count));
        float u_cos = saturate(0.25 + 0.65 * frac(ign * 1.6180339 + float(r) * 0.381966));
        float3 ray_dir = build_orthonormal_basis_dir(view_n, u_phi * two_pi, u_cos);

        float3 start_vp = view_pos + view_n * 0.015;
        float step_dist = near_radius / float(max_steps);
        bool hit_found = false;
        float2 hit_uv = float2(0.0);
        float hit_dist = near_radius;

        for (uint s = 1u; s <= max_steps; ++s) {
            float march_dist = (float(s) - 0.5 + 0.5 * ign) * step_dist;
            if (march_dist > near_radius) {
                break;
            }
            float3 sample_vp = start_vp + ray_dir * march_dist;
            if (sample_vp.z >= -pc.view_row0_near.w) {
                break;
            }
            float3 sample_screen = project_view_to_screen(sample_vp);
            if (any(sample_screen.xy < float2(0.0)) || any(sample_screen.xy > float2(1.0))) {
                break;
            }

            int mip = use_linear ? 0 : min(int(s / 4u), hiz_max_mip);
            float scene_rz = sample_depth_mip(sample_screen.xy, mip);
            if (!gtao_is_valid_reverse_z_depth(scene_rz)) {
                continue;
            }

            float scene_lin_z = linearize_reverse_z(scene_rz);
            float ray_lin_z = -sample_vp.z;
            float depth_diff = ray_lin_z - scene_lin_z;

            if (depth_diff > 0.005 && depth_diff < thickness) {
                if (mip > 0) {
                    float fine_rz = sample_depth_mip(sample_screen.xy, 0);
                    if (!gtao_is_valid_reverse_z_depth(fine_rz)) {
                        continue;
                    }
                    float fine_diff = ray_lin_z - linearize_reverse_z(fine_rz);
                    if (fine_diff <= 0.005 || fine_diff >= thickness) {
                        continue;
                    }
                }
                hit_found = true;
                hit_uv = sample_screen.xy;
                hit_dist = march_dist;
                break;
            }
        }

        if (hit_found) {
            int2 hit_full_coord = clamp(int2(hit_uv * float2(full_size)), int2(0, 0), full_size - int2(1, 1));
            float2 mv = u_motion_vectors.Load(int3(hit_full_coord, 0));
            float2 prev_uv = hit_uv - mv;
            if (all(prev_uv >= float2(0.0)) && all(prev_uv <= float2(1.0))) {
                float3 sample_rgb = u_prev_hdr.SampleLevel(u_linear_sampler, prev_uv, 0.0).rgb;
                if (all(isfinite(sample_rgb))) {
                    sample_rgb = max(sample_rgb, float3(0.0));
                    float luma = dot(sample_rgb, float3(0.2126, 0.7152, 0.0722));
                    if (luma > max_luma_clamp) {
                        sample_rgb *= max_luma_clamp / max(luma, 1e-5);
                    }

                    float dist_falloff = 1.0 - smoothstep(near_radius * 0.5, near_radius, hit_dist);
                    float2 edge_dist = min(prev_uv, float2(1.0) - prev_uv);
                    float screen_fade = saturate(min(edge_dist.x, edge_dist.y) / edge_fade);
                    float w = saturate(dist_falloff * screen_fade);

                    accum_irradiance += sample_rgb * w;
                    accum_weight += w;
                }
            }
        }
    }

    float3 final_irradiance = (accum_weight > 1e-4) ? (accum_irradiance / accum_weight) : float3(0.0);
    float w_ssgi_near = saturate(accum_weight / float(ray_count));
    if (!all(isfinite(final_irradiance)) || !isfinite(w_ssgi_near)) {
        final_irradiance = float3(0.0);
        w_ssgi_near = 0.0;
    }

    u_ssgi_raw_output[out_coord] = float4(max(final_irradiance, float3(0.0)), w_ssgi_near);
}
