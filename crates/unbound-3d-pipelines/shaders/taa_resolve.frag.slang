// 线性 HDR 空间 TAA Resolve 片元着色器（运行于 Bloom / Tonemap 之前，输出 `Rgba16Float`）。
//
// 严格遵循 `unbound.camera` 冻结符号与历史契约：
// - 运动矢量：`mv = curr_uv - prev_uv`（`prev_uv = curr_uv - mv`）；
// - 历史状态：`CAMERA_HISTORY_VALID`（bit0）为 0 时直接直通 `curr_hdr`，杜绝首帧黑闪与 `CAMERA_CUT` 残影；
// - 算法管线：Karis 感知加权（`1 / (1 + luma)`）+ YCoCg 3x3 Variance Clipping（`[mu - gamma*sigma, mu + gamma*sigma]`）
//   + `ReactiveMask`（`R8Unorm`）调制 `history_weight *= (1.0 - reactive)`。

import unbound.camera;

[[vk::binding(0, 0)]]
Texture2D<float4> u_curr_hdr;

[[vk::binding(1, 0)]]
Texture2D<float4> u_prev_taa_hdr;

[[vk::binding(2, 0)]]
Texture2D<float2> u_motion_vectors;

[[vk::binding(3, 0)]]
Texture2D<float> u_reactive_mask;

[[vk::binding(4, 0)]]
SamplerState u_sampler;

struct TaaResolvePushConstants {
    float2 inv_screen_size;
    float history_blend_max;
    float variance_clip_gamma;
    uint history_flags;
    float reactive_strength;
    float clamp_max_luma;
    float _pad;
};

[[vk::push_constant]]
TaaResolvePushConstants pc;

float3 sanitize_hdr(float3 c, float max_val) {
    float3 safe_c = float3(
        (isnan(c.x) || isinf(c.x)) ? 0.0 : c.x,
        (isnan(c.y) || isinf(c.y)) ? 0.0 : c.y,
        (isnan(c.z) || isinf(c.z)) ? 0.0 : c.z
    );
    return clamp(safe_c, float3(0.0, 0.0, 0.0), float3(max_val, max_val, max_val));
}

float hdr_luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 karis_forward(float3 c) {
    return c / (1.0 + max(hdr_luma(c), 0.0));
}

float3 karis_inverse(float3 c) {
    return c / max(1.0 - max(hdr_luma(c), 0.0), 1e-4);
}

float3 rgb_to_ycocg(float3 rgb) {
    float y  =  0.25 * rgb.r + 0.5 * rgb.g + 0.25 * rgb.b;
    float co =  0.5  * rgb.r               - 0.5  * rgb.b;
    float cg = -0.25 * rgb.r + 0.5 * rgb.g - 0.25 * rgb.b;
    return float3(y, co, cg);
}

float3 ycocg_to_rgb(float3 ycocg) {
    float tmp = ycocg.x - ycocg.z;
    float r = tmp + ycocg.y;
    float g = ycocg.x + ycocg.z;
    float b = tmp - ycocg.y;
    return float3(r, g, b);
}

[shader("fragment")]
float4 main(
    [[vk::location(0)]] float2 uv : TEXCOORD0,
    float4 frag_coord : SV_Position
) : SV_Target0 {
    uint tex_w = 1u;
    uint tex_h = 1u;
    u_curr_hdr.GetDimensions(tex_w, tex_h);
    int2 max_coord = max(int2(int(tex_w) - 1, int(tex_h) - 1), int2(0, 0));
    int2 pixel_coord = clamp(int2(frag_coord.xy), int2(0, 0), max_coord);

    float4 curr_raw = u_curr_hdr.Load(int3(pixel_coord, 0));
    float max_val = max(pc.clamp_max_luma, 1.0);
    float3 curr_hdr = sanitize_hdr(curr_raw.rgb, max_val);
    float curr_alpha = (isnan(curr_raw.a) || isinf(curr_raw.a)) ? 1.0 : curr_raw.a;

    if ((pc.history_flags & CAMERA_HISTORY_VALID) == 0u) {
        return float4(curr_hdr, curr_alpha);
    }

    float2 mv = u_motion_vectors.Load(int3(pixel_coord, 0)).rg;
    if (any(isnan(mv)) || any(isinf(mv))) {
        mv = float2(0.0, 0.0);
    }

    float2 prev_uv = uv - mv;
    if (prev_uv.x < 0.0 || prev_uv.x > 1.0 || prev_uv.y < 0.0 || prev_uv.y > 1.0) {
        return float4(curr_hdr, curr_alpha);
    }

    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 nc = clamp(pixel_coord + int2(dx, dy), int2(0, 0), max_coord);
            float3 n_hdr = sanitize_hdr(u_curr_hdr.Load(int3(nc, 0)).rgb, max_val);
            float3 n_ycocg = rgb_to_ycocg(karis_forward(n_hdr));
            m1 += n_ycocg;
            m2 += n_ycocg * n_ycocg;
        }
    }

    float3 mu = m1 * (1.0 / 9.0);
    float3 variance = max(m2 * (1.0 / 9.0) - mu * mu, float3(0.0, 0.0, 0.0));
    float3 sigma = sqrt(variance);
    float gamma = clamp(pc.variance_clip_gamma, 1.0, 1.25);
    float3 aabb_min = mu - gamma * sigma;
    float3 aabb_max = mu + gamma * sigma;

    float3 prev_hdr = sanitize_hdr(u_prev_taa_hdr.Sample(u_sampler, prev_uv).rgb, max_val);
    float3 prev_ycocg = rgb_to_ycocg(karis_forward(prev_hdr));
    float3 clipped_prev_ycocg = clamp(prev_ycocg, aabb_min, aabb_max);

    float raw_reactive = u_reactive_mask.Load(int3(pixel_coord, 0)).r;
    float reactive = (isnan(raw_reactive) || isinf(raw_reactive))
        ? 0.0
        : clamp(raw_reactive * clamp(pc.reactive_strength, 0.0, 1.0), 0.0, 1.0);

    float history_weight = clamp(pc.history_blend_max, 0.0, 0.98) * (1.0 - reactive);
    float3 curr_ycocg = rgb_to_ycocg(karis_forward(curr_hdr));
    float3 resolved_ycocg = lerp(curr_ycocg, clipped_prev_ycocg, history_weight);
    float3 resolved_karis = max(ycocg_to_rgb(resolved_ycocg), float3(0.0, 0.0, 0.0));
    float3 resolved_hdr = sanitize_hdr(karis_inverse(resolved_karis), max_val);

    return float4(resolved_hdr, curr_alpha);
}
