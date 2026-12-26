// GTAO（Ground Truth Ambient Occlusion）Horizon-based Compute Pass 着色器。
//
// 直接复用 `DepthNormalPrepassPart` 产出的 Reverse-Z 深度（`D32Float`）与世界空间编码法线（`Rgba16Float`），
// 在 Compute Shader 内转换至右手视图空间并积分多切片地平线遮蔽，输出 `R8Unorm` 标量可见度（`1.0` 无遮蔽，`0.0` 全遮蔽）。

import unbound.gtao;

[[vk::binding(0, 0)]] Texture2D<float> u_prepass_depth;
[[vk::binding(1, 0)]] Texture2D<float4> u_prepass_normal;
[[vk::binding(2, 0)]] SamplerState u_linear_sampler;
[[vk::binding(3, 0)]] [[vk::image_format("r8")]] RWTexture2D<float> u_ao_output;

struct GtaoPushConstants {
    // 视图矩阵前 3 行（xyz）+ near / far / is_ortho（w）
    float4 view_row0_near;
    float4 view_row1_far;
    float4 view_row2_ortho;
    // (inv_proj_00, inv_proj_11, proj_offset_x, proj_offset_y)
    float4 inv_proj_params;
    // (radius, falloff, intensity, abs(proj_00))
    float4 gtao_params;
    // (abs(proj_11), slice_count, steps_per_slice, reserved)
    float4 sampling_params;
    // (ao_width, ao_height, inv_ao_width, inv_ao_height)
    float4 viewport_params;
};

[[vk::push_constant]] GtaoPushConstants pc;

float linearize_depth(float reverse_z_depth) {
    float near_plane = max(pc.view_row0_near.w, 1e-5);
    float far_plane = max(pc.view_row1_far.w, near_plane + 1e-4);
    if (pc.view_row2_ortho.w > 0.5) {
        return near_plane + (1.0 - saturate(reverse_z_depth)) * (far_plane - near_plane);
    }
    float denom = near_plane + saturate(reverse_z_depth) * (far_plane - near_plane);
    return (near_plane * far_plane) / max(denom, 1e-6);
}

float3 reconstruct_view_position(float2 uv, float reverse_z_depth) {
    float linear_depth = linearize_depth(reverse_z_depth);
    float2 ndc_xy = uv * 2.0 - 1.0;
    float xy_scale = (pc.view_row2_ortho.w > 0.5) ? 1.0 : linear_depth;
    float vx = (ndc_xy.x - pc.inv_proj_params.z) * pc.inv_proj_params.x * xy_scale;
    float vy = (ndc_xy.y - pc.inv_proj_params.w) * pc.inv_proj_params.y * xy_scale;
    return float3(vx, vy, -linear_depth);
}

float3 transform_world_normal_to_view(float3 world_normal) {
    float3 vn = float3(
        dot(pc.view_row0_near.xyz, world_normal),
        dot(pc.view_row1_far.xyz, world_normal),
        dot(pc.view_row2_ortho.xyz, world_normal)
    );
    float len_sq = dot(vn, vn);
    if (!isfinite(len_sq) || len_sq <= 1e-8) {
        return float3(0.0, 0.0, 1.0);
    }
    return vn * rsqrt(len_sq);
}

float interleaved_gradient_noise(uint2 coord) {
    float2 p = float2(coord);
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint width = uint(pc.viewport_params.x + 0.5);
    uint height = uint(pc.viewport_params.y + 0.5);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    int2 coord = int2(int(tid.x), int(tid.y));
    float2 uv = (float2(tid.xy) + 0.5) * pc.viewport_params.zw;

    float center_depth = u_prepass_depth.SampleLevel(u_linear_sampler, uv, 0.0);
    if (!gtao_is_valid_reverse_z_depth(center_depth)) {
        u_ao_output[coord] = 1.0;
        return;
    }

    float4 encoded_normal = u_prepass_normal.SampleLevel(u_linear_sampler, uv, 0.0);
    if (dot(encoded_normal.rgb, encoded_normal.rgb) <= 1e-8) {
        u_ao_output[coord] = 1.0;
        return;
    }

    float3 world_normal = gtao_decode_world_normal(encoded_normal.rgb);
    float3 view_pos = reconstruct_view_position(uv, center_depth);
    float3 view_normal = transform_world_normal_to_view(world_normal);

    float3 view_dir = (pc.view_row2_ortho.w > 0.5)
        ? float3(0.0, 0.0, 1.0)
        : normalize(-view_pos);

    if (dot(view_normal, view_dir) < 0.0) {
        view_normal = -view_normal;
    }

    float radius = max(pc.gtao_params.x, 0.05);
    float falloff = clamp(pc.gtao_params.y, 0.05, 1.0);
    float intensity = clamp(pc.gtao_params.z, 0.0, 4.0);
    if (intensity <= 1e-5) {
        u_ao_output[coord] = 1.0;
        return;
    }

    float xy_scale = (pc.view_row2_ortho.w > 0.5) ? 1.0 : max(-view_pos.z, 1e-4);
    float2 uv_radius = float2(
        0.5 * radius * max(pc.gtao_params.w, 1e-4) / xy_scale,
        0.5 * radius * max(pc.sampling_params.x, 1e-4) / xy_scale
    );
    float2 min_uv_radius = pc.viewport_params.zw * 1.5;
    float2 max_uv_radius = float2(0.25, 0.25);
    uv_radius = clamp(uv_radius, min_uv_radius, max_uv_radius);

    uint slice_count = clamp(uint(pc.sampling_params.y + 0.5), 1u, 8u);
    uint steps_per_slice = clamp(uint(pc.sampling_params.z + 0.5), 1u, 8u);

    float spatial_noise = interleaved_gradient_noise(tid.xy);
    float step_noise = interleaved_gradient_noise(tid.xy + uint2(17u, 31u));
    float falloff_span = max(radius * falloff, 1e-4);

    float visibility_sum = 0.0;

    for (uint slice = 0u; slice < slice_count; ++slice) {
        float phi = (float(slice) + spatial_noise) * (GTAO_PI / float(slice_count));
        float2 omega = float2(cos(phi), sin(phi));
        float2 step_uv_scale = omega * uv_radius;

        float3 dir_view = float3(omega.x, omega.y, 0.0);
        float3 ortho_dir = dir_view - dot(dir_view, view_dir) * view_dir;
        float3 axis = cross(dir_view, view_dir);
        float axis_len_sq = dot(axis, axis);
        axis = (axis_len_sq > 1e-8) ? (axis * rsqrt(axis_len_sq)) : float3(0.0, 1.0, 0.0);

        float3 proj_normal = view_normal - axis * dot(view_normal, axis);
        float proj_normal_len = length(proj_normal);
        float sign_norm = (dot(ortho_dir, proj_normal) < 0.0) ? -1.0 : 1.0;
        float cos_norm = clamp(dot(proj_normal, view_dir) / max(proj_normal_len, 1e-5), -1.0, 1.0);
        float n = sign_norm * acos(cos_norm);

        float cos_h1 = -1.0;
        float cos_h2 = -1.0;

        for (uint step = 0u; step < steps_per_slice; ++step) {
            float t_lin = (float(step) + 0.35 + 0.5 * step_noise) / float(steps_per_slice);
            float t = max(t_lin * t_lin, 0.08);
            float2 offset_uv = step_uv_scale * t;

            // 负方向切片步进（-omega）
            float2 uv1 = uv - offset_uv;
            if (all(uv1 >= 0.0) && all(uv1 <= 1.0)) {
                float d1 = u_prepass_depth.SampleLevel(u_linear_sampler, uv1, 0.0);
                if (gtao_is_valid_reverse_z_depth(d1)) {
                    float3 s1 = reconstruct_view_position(uv1, d1);
                    float3 delta1 = s1 - view_pos;
                    float dist1 = length(delta1);
                    if (dist1 > 1e-4 && dist1 < radius) {
                        float h_cos = dot(delta1 / dist1, view_dir);
                        float weight = saturate((radius - dist1) / falloff_span);
                        cos_h1 = max(cos_h1, lerp(-1.0, h_cos, weight));
                    }
                }
            }

            // 正方向切片步进（+omega）
            float2 uv2 = uv + offset_uv;
            if (all(uv2 >= 0.0) && all(uv2 <= 1.0)) {
                float d2 = u_prepass_depth.SampleLevel(u_linear_sampler, uv2, 0.0);
                if (gtao_is_valid_reverse_z_depth(d2)) {
                    float3 s2 = reconstruct_view_position(uv2, d2);
                    float3 delta2 = s2 - view_pos;
                    float dist2 = length(delta2);
                    if (dist2 > 1e-4 && dist2 < radius) {
                        float h_cos = dot(delta2 / dist2, view_dir);
                        float weight = saturate((radius - dist2) / falloff_span);
                        cos_h2 = max(cos_h2, lerp(-1.0, h_cos, weight));
                    }
                }
            }
        }

        float h1 = -acos(clamp(cos_h1, -1.0, 1.0));
        float h2 = acos(clamp(cos_h2, -1.0, 1.0));
        h1 = n + max(h1 - n, -GTAO_HALF_PI);
        h2 = n + min(h2 - n, GTAO_HALF_PI);

        visibility_sum += proj_normal_len * gtao_integrate_arc(h1, h2, n);
    }

    float visibility = saturate(visibility_sum / float(slice_count));
    float ao = gtao_sanitize_ao(pow(max(visibility, 1e-5), intensity));
    u_ao_output[coord] = ao;
}
