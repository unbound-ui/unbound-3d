// Screen-Space Reflections (SSR) compute tracing shader.
//
// Supports both Hi-Z hierarchical ray marching and LinearBinary fallback mode.
// Reprojects hits into the previous frame linear HDR TAA history mip chain via
// `prev_uv = hit_uv - motion_vector`, enforces `HISTORY_VALID == 0` guard,
// exempts Toon materials lacking `PREPASS_SURFACE_FLAG_RECEIVE_IBL`, and outputs
// `(ssr_radiance.rgb, w_ssr)` into an Rgba16Float target.

import unbound.gtao;

[[vk::binding(0, 0)]] Texture2D<float> u_hiz_depth;
[[vk::binding(1, 0)]] Texture2D<float4> u_prepass_normal;
[[vk::binding(2, 0)]] Texture2D<float2> u_motion_vectors;
[[vk::binding(3, 0)]] Texture2D<float4> u_prev_hdr;
[[vk::binding(4, 0)]] SamplerState u_linear_sampler;
[[vk::binding(5, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> u_ssr_output;

struct SsrTracePushConstants {
    float4 view_row0_near;
    float4 view_row1_far;
    float4 view_row2_flags;
    float4 proj_params;
    float4 ssr_params0;
    float4 ssr_params1;
    float4 viewport_params;
    float4 inv_viewport_params;
};

[[vk::push_constant]] SsrTracePushConstants pc;

static const uint SSR_FLAG_HISTORY_VALID = 1u << 0u;
static const uint SSR_FLAG_LINEAR_BINARY = 1u << 1u;
static const uint SSR_FLAG_IS_ORTHO = 1u << 2u;

bool is_ortho_projection() {
    uint mode_flags = uint(max(pc.view_row2_flags.w, 0.0) + 0.5);
    return (mode_flags & SSR_FLAG_IS_ORTHO) != 0u;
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

float sample_hiz_depth(float2 uv, int mip) {
    uint w = 1u;
    uint h = 1u;
    uint levels = 1u;
    u_hiz_depth.GetDimensions(uint(mip), w, h, levels);
    int2 mip_size = max(int2(int(w), int(h)), int2(1, 1));
    int2 coord = clamp(int2(uv * float2(mip_size)), int2(0, 0), mip_size - int2(1, 1));
    return u_hiz_depth.Load(int3(coord, mip));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint ssr_w = uint(pc.viewport_params.x + 0.5);
    uint ssr_h = uint(pc.viewport_params.y + 0.5);
    if (tid.x >= ssr_w || tid.y >= ssr_h) {
        return;
    }

    int2 out_coord = int2(int(tid.x), int(tid.y));
    uint mode_flags = uint(max(pc.view_row2_flags.w, 0.0) + 0.5);
    if ((mode_flags & SSR_FLAG_HISTORY_VALID) == 0u) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float2 uv = (float2(tid.xy) + 0.5) * pc.inv_viewport_params.xy;
    int2 full_size = int2(int(pc.viewport_params.z + 0.5), int(pc.viewport_params.w + 0.5));
    int2 full_coord = clamp(int2(uv * float2(full_size)), int2(0, 0), full_size - int2(1, 1));

    float center_depth = u_hiz_depth.Load(int3(full_coord, 0));
    if (!gtao_is_valid_reverse_z_depth(center_depth)) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float4 gbuf = u_prepass_normal.Load(int3(full_coord, 0));
    float3 world_n;
    float roughness;
    uint surface_flags;
    prepass_decode_gbuffer(gbuf, world_n, roughness, surface_flags);

    if ((surface_flags & PREPASS_SURFACE_FLAG_RECEIVE_IBL) == 0u) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float rough_start = pc.ssr_params0.x;
    float rough_end = max(pc.ssr_params0.y, rough_start + 1e-4);
    float w_rough = 1.0 - smoothstep(rough_start, rough_end, roughness);
    if (w_rough <= 1e-4) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float3 view_n = float3(
        dot(pc.view_row0_near.xyz, world_n),
        dot(pc.view_row1_far.xyz, world_n),
        dot(pc.view_row2_flags.xyz, world_n)
    );
    float vn_len_sq = dot(view_n, view_n);
    if (!isfinite(vn_len_sq) || vn_len_sq <= 1e-8) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }
    view_n *= rsqrt(vn_len_sq);

    float3 view_pos = reconstruct_view_pos(uv, center_depth);
    float3 view_dir = is_ortho_projection() ? float3(0.0, 0.0, -1.0) : normalize(view_pos);
    float3 refl_dir = normalize(reflect(view_dir, view_n));

    float w_facing = 1.0 - smoothstep(0.0, 0.35, refl_dir.z);
    if (w_facing <= 1e-4) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float near_plane = max(pc.view_row0_near.w, 1e-5);
    float max_dist = max(pc.ssr_params1.x, 0.5);
    float thickness = max(pc.ssr_params0.w, 0.01);
    int max_steps = clamp(int(pc.ssr_params1.y + 0.5), 4, 128);
    int hiz_max_mip = max(int(pc.ssr_params1.z + 0.5) - 1, 0);

    float3 ray_start = view_pos + view_n * max(0.02, -view_pos.z * 0.004);
    float ray_len = max_dist;
    if (ray_start.z + refl_dir.z * ray_len > -near_plane * 1.05 && refl_dir.z > 1e-5) {
        ray_len = max((-near_plane * 1.05 - ray_start.z) / refl_dir.z, 0.0);
    }
    if (ray_len <= 1e-3) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float3 ray_end = ray_start + refl_dir * ray_len;
    float3 ss0 = project_view_to_screen(ray_start);
    float3 ss1 = project_view_to_screen(ray_end);
    float3 ss_delta = ss1 - ss0;

    bool hit = false;
    float hit_t = 0.0;
    float hit_depth_diff = 0.0;
    bool linear_binary = (mode_flags & SSR_FLAG_LINEAR_BINARY) != 0u;

    if (linear_binary) {
        float prev_t = 0.0;
        for (int i = 1; i <= max_steps; ++i) {
            float t = float(i) / float(max_steps);
            float3 cur = ss0 + ss_delta * t;
            if (cur.x < 0.0 || cur.x > 1.0 || cur.y < 0.0 || cur.y > 1.0 || cur.z <= 1e-6 || cur.z > 1.0) {
                break;
            }
            float sd = sample_hiz_depth(cur.xy, 0);
            if (sd > 1e-6) {
                float diff = linearize_reverse_z(cur.z) - linearize_reverse_z(sd);
                if (diff >= 0.0 && diff <= thickness) {
                    float lo = prev_t;
                    float hi = t;
                    for (int b = 0; b < 4; ++b) {
                        float mid = 0.5 * (lo + hi);
                        float3 mc = ss0 + ss_delta * mid;
                        float msd = sample_hiz_depth(mc.xy, 0);
                        float mdiff = linearize_reverse_z(mc.z) - linearize_reverse_z(msd);
                        if (msd > 1e-6 && mdiff >= 0.0 && mdiff <= thickness) {
                            hi = mid;
                            diff = mdiff;
                        } else {
                            lo = mid;
                        }
                    }
                    hit = true;
                    hit_t = hi;
                    hit_depth_diff = diff;
                    break;
                }
            }
            prev_t = t;
        }
    } else {
        float dt_base = 1.0 / float(max_steps);
        float t = dt_base;
        float prev_t = 0.0;
        int mip = min(1, hiz_max_mip);
        for (int i = 0; i < max_steps * 2 && t <= 1.0; ++i) {
            float3 cur = ss0 + ss_delta * t;
            if (cur.x < 0.0 || cur.x > 1.0 || cur.y < 0.0 || cur.y > 1.0 || cur.z <= 1e-6 || cur.z > 1.0) {
                break;
            }
            float cell_min_z = sample_hiz_depth(cur.xy, mip);
            if (mip > 0 && (cell_min_z <= 1e-6 || cur.z <= cell_min_z)) {
                mip -= 1;
                continue;
            }
            float sd = (mip == 0) ? cell_min_z : sample_hiz_depth(cur.xy, 0);
            if (sd > 1e-6) {
                float diff = linearize_reverse_z(cur.z) - linearize_reverse_z(sd);
                if (diff >= 0.0 && diff <= thickness) {
                    float lo = prev_t;
                    float hi = t;
                    for (int b = 0; b < 4; ++b) {
                        float mid = 0.5 * (lo + hi);
                        float3 mc = ss0 + ss_delta * mid;
                        float msd = sample_hiz_depth(mc.xy, 0);
                        float mdiff = linearize_reverse_z(mc.z) - linearize_reverse_z(msd);
                        if (msd > 1e-6 && mdiff >= 0.0 && mdiff <= thickness) {
                            hi = mid;
                            diff = mdiff;
                        } else {
                            lo = mid;
                        }
                    }
                    hit = true;
                    hit_t = hi;
                    hit_depth_diff = diff;
                    break;
                }
            }
            prev_t = t;
            t += dt_base * float(1 << mip);
            if (cell_min_z > 1e-6 && cur.z > cell_min_z && mip < min(2, hiz_max_mip)) {
                mip += 1;
            }
        }
    }

    if (!hit) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float3 hit_ss = ss0 + ss_delta * hit_t;
    float2 hit_uv = hit_ss.xy;
    float2 mv = u_motion_vectors.SampleLevel(u_linear_sampler, hit_uv, 0.0);
    if (!isfinite(mv.x) || !isfinite(mv.y)) {
        mv = float2(0.0);
    }
    float2 prev_uv = hit_uv - mv;
    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }

    float max_mip = max(pc.ssr_params1.w, 0.0);
    float lod = clamp(roughness * max_mip, 0.0, max_mip);
    float3 ssr_rad = u_prev_hdr.SampleLevel(u_linear_sampler, prev_uv, lod).rgb;
    if (any(isnan(ssr_rad)) || any(isinf(ssr_rad))) {
        u_ssr_output[out_coord] = float4(0.0);
        return;
    }
    ssr_rad = max(ssr_rad, float3(0.0));

    float edge_fade = max(pc.ssr_params0.z, 1e-4);
    float edge_dist = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    float w_edge = smoothstep(0.0, edge_fade, edge_dist);
    float w_thick = 1.0 - smoothstep(thickness * 0.5, thickness, hit_depth_diff);
    float w_ssr = saturate(w_edge * w_rough * w_facing * w_thick);

    u_ssr_output[out_coord] = float4(ssr_rad, w_ssr);
}
