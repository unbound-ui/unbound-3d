// GTAO 深度与法线感知双边空间降噪 Compute Pass 着色器。
//
// 读取原始 `gtao_raw_ao`、`prepass_depth` 与 `prepass_normal`，在 5x5 邻域内按空间高斯权重、
// 相对线性深度差异权重与世界空间法线点积权重执行保边双边滤波，输出平滑且无跨边界渗漏的 `gtao_ao`（`R8Unorm`）。

import unbound.gtao;

[[vk::binding(0, 0)]] Texture2D<float> u_raw_ao;
[[vk::binding(1, 0)]] Texture2D<float> u_prepass_depth;
[[vk::binding(2, 0)]] Texture2D<float4> u_prepass_normal;
[[vk::binding(3, 0)]] SamplerState u_linear_sampler;
[[vk::binding(4, 0)]] [[vk::image_format("r8")]] RWTexture2D<float> u_blurred_ao;

struct GtaoBilateralBlurPushConstants {
    // (ao_width, ao_height, inv_ao_width, inv_ao_height)
    float4 viewport_params;
    // (near_plane, far_plane, is_ortho, depth_sigma)
    float4 depth_params;
    // (normal_power, blur_radius_px, reserved0, reserved1)
    float4 filter_params;
};

[[vk::push_constant]] GtaoBilateralBlurPushConstants pc;

float linearize_depth(float reverse_z_depth) {
    float near_plane = max(pc.depth_params.x, 1e-5);
    float far_plane = max(pc.depth_params.y, near_plane + 1e-4);
    if (pc.depth_params.z > 0.5) {
        return near_plane + (1.0 - saturate(reverse_z_depth)) * (far_plane - near_plane);
    }
    float denom = near_plane + saturate(reverse_z_depth) * (far_plane - near_plane);
    return (near_plane * far_plane) / max(denom, 1e-6);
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
        u_blurred_ao[coord] = 1.0;
        return;
    }

    float center_ao = gtao_sanitize_ao(u_raw_ao.SampleLevel(u_linear_sampler, uv, 0.0));
    float center_linear_z = linearize_depth(center_depth);
    float3 center_normal = gtao_decode_world_normal(
        u_prepass_normal.SampleLevel(u_linear_sampler, uv, 0.0).rgb
    );

    float depth_sigma = max(pc.depth_params.w, 1e-3);
    float normal_power = max(pc.filter_params.x, 1.0);
    float radius_scale = max(pc.filter_params.y, 1.0);
    float inv_two_sigma_sq = 1.0 / (2.0 * 1.5 * 1.5);

    float ao_sum = center_ao;
    float weight_sum = 1.0;

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            float2 sample_uv = uv + float2(float(dx), float(dy)) * pc.viewport_params.zw * radius_scale;
            if (any(sample_uv < 0.0) || any(sample_uv > 1.0)) {
                continue;
            }
            float sample_depth = u_prepass_depth.SampleLevel(u_linear_sampler, sample_uv, 0.0);
            if (!gtao_is_valid_reverse_z_depth(sample_depth)) {
                continue;
            }

            float sample_linear_z = linearize_depth(sample_depth);
            float rel_depth_diff = abs(sample_linear_z - center_linear_z)
                / max(center_linear_z * depth_sigma, 1e-4);
            float w_depth = exp(-rel_depth_diff * rel_depth_diff);

            float3 sample_normal = gtao_decode_world_normal(
                u_prepass_normal.SampleLevel(u_linear_sampler, sample_uv, 0.0).rgb
            );
            float w_normal = pow(saturate(dot(center_normal, sample_normal)), normal_power);

            float dist_sq = float(dx * dx + dy * dy);
            float w_spatial = exp(-dist_sq * inv_two_sigma_sq);

            float w = w_spatial * w_depth * w_normal;
            if (w > 1e-5) {
                float sample_ao = gtao_sanitize_ao(
                    u_raw_ao.SampleLevel(u_linear_sampler, sample_uv, 0.0)
                );
                ao_sum += sample_ao * w;
                weight_sum += w;
            }
        }
    }

    u_blurred_ao[coord] = gtao_sanitize_ao(ao_sum / max(weight_sum, 1e-5));
}
