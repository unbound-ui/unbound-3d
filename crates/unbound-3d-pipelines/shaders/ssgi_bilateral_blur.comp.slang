// Near-field SSGI edge-preserving bilateral blur shader (5x5 cross-bilateral filter).
//
// Preserves geometric depth/normal discontinuities and enforces a strict hard cutoff
// across Toon vs PBR `SurfaceShadingFlags` boundaries ([FOW-08]) so PBR color bounce
// never bleeds into Toon characters or outlines.

import unbound.gtao;

[[vk::binding(0, 0)]] Texture2D<float4> u_ssgi_raw;
[[vk::binding(1, 0)]] Texture2D<float> u_hiz_depth;
[[vk::binding(2, 0)]] Texture2D<float4> u_prepass_normal;
[[vk::binding(3, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> u_ssgi_filtered_output;

struct SsgiBilateralPushConstants {
    float4 viewport_params;
    float4 filter_params;
};

[[vk::push_constant]] SsgiBilateralPushConstants pc;

float linearize_reverse_z(float rz, float near_plane, float far_plane) {
    float n = max(near_plane, 1e-5);
    float f = max(far_plane, n + 1e-4);
    float denom = n + saturate(rz) * (f - n);
    return (n * f) / max(denom, 1e-6);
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
    int2 ssgi_size = int2(int(ssgi_w), int(ssgi_h));
    int2 full_size = int2(int(pc.viewport_params.z + 0.5), int(pc.viewport_params.w + 0.5));
    float2 inv_ssgi = float2(1.0 / max(float(ssgi_w), 1.0), 1.0 / max(float(ssgi_h), 1.0));

    float2 center_uv = (float2(tid.xy) + 0.5) * inv_ssgi;
    int2 center_full = clamp(int2(center_uv * float2(full_size)), int2(0, 0), full_size - int2(1, 1));

    float center_rz = u_hiz_depth.Load(int3(center_full, 0));
    if (!gtao_is_valid_reverse_z_depth(center_rz)) {
        u_ssgi_filtered_output[out_coord] = float4(0.0);
        return;
    }

    float4 center_gbuf = u_prepass_normal.Load(int3(center_full, 0));
    float3 center_n;
    float center_rough;
    uint center_flags;
    prepass_decode_gbuffer(center_gbuf, center_n, center_rough, center_flags);

    if (is_toon_suppressed(center_flags)) {
        u_ssgi_filtered_output[out_coord] = float4(0.0);
        return;
    }

    float near_plane = max(pc.filter_params.x, 1e-5);
    float far_plane = max(pc.filter_params.y, near_plane + 1e-4);
    float depth_sigma = max(pc.filter_params.z, 1e-3);
    float normal_power = max(pc.filter_params.w, 1.0);
    float center_lin_z = linearize_reverse_z(center_rz, near_plane, far_plane);

    float4 center_val = u_ssgi_raw.Load(int3(out_coord, 0));
    if (!all(isfinite(center_val))) {
        center_val = float4(0.0);
    }

    float3 sum_rgb = center_val.rgb * center_val.a;
    float sum_w_near = center_val.a;
    float sum_kernel = 1.0;

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            int2 n_coord = clamp(out_coord + int2(dx, dy), int2(0, 0), ssgi_size - int2(1, 1));
            float2 n_uv = (float2(n_coord) + 0.5) * inv_ssgi;
            int2 n_full = clamp(int2(n_uv * float2(full_size)), int2(0, 0), full_size - int2(1, 1));

            float n_rz = u_hiz_depth.Load(int3(n_full, 0));
            if (!gtao_is_valid_reverse_z_depth(n_rz)) {
                continue;
            }

            float4 n_gbuf = u_prepass_normal.Load(int3(n_full, 0));
            float3 n_normal;
            float n_rough;
            uint n_flags;
            prepass_decode_gbuffer(n_gbuf, n_normal, n_rough, n_flags);
            if (is_toon_suppressed(n_flags)) {
                continue;
            }

            float n_lin_z = linearize_reverse_z(n_rz, near_plane, far_plane);
            float rel_depth = abs(n_lin_z - center_lin_z) / max(center_lin_z * depth_sigma, 1e-4);
            float w_depth = exp(-rel_depth * rel_depth);
            float w_normal = pow(saturate(dot(center_n, n_normal)), normal_power);
            float w_spatial = exp(-float(dx * dx + dy * dy) * 0.25);
            float w = w_spatial * w_depth * w_normal;

            float4 n_val = u_ssgi_raw.Load(int3(n_coord, 0));
            if (!all(isfinite(n_val))) {
                continue;
            }

            sum_rgb += max(n_val.rgb, float3(0.0)) * saturate(n_val.a) * w;
            sum_w_near += saturate(n_val.a) * w;
            sum_kernel += w;
        }
    }

    float out_w = saturate(sum_w_near / max(sum_kernel, 1e-5));
    float3 out_rgb = (sum_w_near > 1e-5) ? (sum_rgb / sum_w_near) : float3(0.0);
    if (!all(isfinite(out_rgb)) || !isfinite(out_w)) {
        out_rgb = float3(0.0);
        out_w = 0.0;
    }

    u_ssgi_filtered_output[out_coord] = float4(max(out_rgb, float3(0.0)), out_w);
}
