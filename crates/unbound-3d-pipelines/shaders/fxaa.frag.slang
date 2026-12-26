// 单 Pass LDR FXAA 3.11 Quality 抗锯齿片元着色器。
//
// 片元内即时计算感知亮度（perceptual luma），严格遵守 `OutputColorContract::SrgbEncodedUnorm8`
// 契约，且严禁覆写出口 Alpha 通道（原样保留中心纹素 `center.a`）。

[[vk::binding(0, 0)]]
Texture2D<float4> u_color;

[[vk::binding(1, 0)]]
SamplerState u_sampler;

struct FxaaPushConstants {
    float2 inv_screen_size;
    float subpixel_quality;
    float edge_threshold;
};

[[vk::push_constant]]
FxaaPushConstants pc;

float calc_luma(float3 rgb) {
    return dot(rgb, float3(0.299, 0.587, 0.114));
}

float4 sample_color(float2 uv) {
    return u_color.Sample(u_sampler, uv);
}

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float2 texel = pc.inv_screen_size;
    float4 center = sample_color(uv);
    float luma_m = calc_luma(center.rgb);

    float luma_n = calc_luma(sample_color(uv + float2(0.0, -texel.y)).rgb);
    float luma_s = calc_luma(sample_color(uv + float2(0.0,  texel.y)).rgb);
    float luma_w = calc_luma(sample_color(uv + float2(-texel.x, 0.0)).rgb);
    float luma_e = calc_luma(sample_color(uv + float2( texel.x, 0.0)).rgb);

    float luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    float luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    float luma_range = luma_max - luma_min;

    if (luma_range < max(0.0312, luma_max * pc.edge_threshold)) {
        return center;
    }

    float luma_nw = calc_luma(sample_color(uv + float2(-texel.x, -texel.y)).rgb);
    float luma_ne = calc_luma(sample_color(uv + float2( texel.x, -texel.y)).rgb);
    float luma_sw = calc_luma(sample_color(uv + float2(-texel.x,  texel.y)).rgb);
    float luma_se = calc_luma(sample_color(uv + float2( texel.x,  texel.y)).rgb);

    float luma_ns = luma_n + luma_s;
    float luma_we = luma_w + luma_e;
    float subpix_rcp_range = 1.0 / luma_range;
    float subpix_nswe = luma_ns + luma_we;
    float edge_horz1 = (-2.0 * luma_m) + luma_ns;
    float edge_vert1 = (-2.0 * luma_m) + luma_we;

    float luma_ne_se = luma_ne + luma_se;
    float luma_nw_ne = luma_nw + luma_ne;
    float edge_horz2 = (-2.0 * luma_e) + luma_ne_se;
    float edge_vert2 = (-2.0 * luma_n) + luma_nw_ne;

    float luma_sw_se = luma_sw + luma_se;
    float luma_nw_sw = luma_nw + luma_sw;
    float edge_horz4 = (abs(edge_horz1) * 2.0) + abs(edge_horz2);
    float edge_vert4 = (abs(edge_vert1) * 2.0) + abs(edge_vert2);
    float edge_horz3 = (-2.0 * luma_w) + luma_nw_sw;
    float edge_vert3 = (-2.0 * luma_s) + luma_sw_se;
    float edge_horz = abs(edge_horz3) + edge_horz4;
    float edge_vert = abs(edge_vert3) + edge_vert4;

    float subpix_luma = (subpix_nswe * 2.0 + luma_nw_sw + luma_ne_se) * (1.0 / 12.0);
    float subpix_c = clamp(abs(subpix_luma - luma_m) * subpix_rcp_range, 0.0, 1.0);
    float subpix_d = (-2.0 * subpix_c + 3.0) * subpix_c * subpix_c;
    float subpix_offset = subpix_d * subpix_d * pc.subpixel_quality;

    bool is_horizontal = (edge_horz >= edge_vert);
    float luma1 = is_horizontal ? luma_n : luma_w;
    float luma2 = is_horizontal ? luma_s : luma_e;
    float grad1 = abs(luma1 - luma_m);
    float grad2 = abs(luma2 - luma_m);
    bool is_1_steepest = (grad1 >= grad2);
    float grad_scaled = 0.25 * max(grad1, grad2);

    float step_len = is_horizontal ? texel.y : texel.x;
    float luma_local_avg = 0.0;
    if (is_1_steepest) {
        step_len = -step_len;
        luma_local_avg = 0.5 * (luma1 + luma_m);
    } else {
        luma_local_avg = 0.5 * (luma2 + luma_m);
    }

    float2 current_uv = uv;
    if (is_horizontal) {
        current_uv.y += step_len * 0.5;
    } else {
        current_uv.x += step_len * 0.5;
    }

    float2 offset = is_horizontal ? float2(texel.x, 0.0) : float2(0.0, texel.y);
    float2 uv1 = current_uv - offset;
    float2 uv2 = current_uv + offset;

    float luma_end1 = calc_luma(sample_color(uv1).rgb) - luma_local_avg;
    float luma_end2 = calc_luma(sample_color(uv2).rgb) - luma_local_avg;
    bool reached1 = abs(luma_end1) >= grad_scaled;
    bool reached2 = abs(luma_end2) >= grad_scaled;

    for (int i = 0; i < 7; ++i) {
        if (!reached1) {
            uv1 -= offset;
            luma_end1 = calc_luma(sample_color(uv1).rgb) - luma_local_avg;
            reached1 = abs(luma_end1) >= grad_scaled;
        }
        if (!reached2) {
            uv2 += offset;
            luma_end2 = calc_luma(sample_color(uv2).rgb) - luma_local_avg;
            reached2 = abs(luma_end2) >= grad_scaled;
        }
        if (reached1 && reached2) {
            break;
        }
    }

    float dist1 = is_horizontal ? (uv.x - uv1.x) : (uv.y - uv1.y);
    float dist2 = is_horizontal ? (uv2.x - uv.x) : (uv2.y - uv.y);
    bool is_dir1 = dist1 < dist2;
    float dist_final = min(dist1, dist2);
    float edge_thickness = max(dist1 + dist2, 1e-6);
    float pixel_offset = -dist_final / edge_thickness + 0.5;

    bool is_luma_m_smaller = luma_m < luma_local_avg;
    bool correct_variation = ((is_dir1 ? luma_end1 : luma_end2) < 0.0) != is_luma_m_smaller;
    float final_offset = correct_variation ? pixel_offset : 0.0;
    final_offset = max(final_offset, subpix_offset);

    float2 final_uv = uv;
    if (is_horizontal) {
        final_uv.y += final_offset * step_len;
    } else {
        final_uv.x += final_offset * step_len;
    }

    float3 final_rgb = sample_color(final_uv).rgb;
    return float4(final_rgb, center.a);
}
