// 历史 HDR 颜色 Mip 金字塔降采样片元着色器（4-tap Karis 感知加权，供下一帧 SSR 消费）。

[[vk::binding(0, 0)]]
Texture2D<float4> u_src_hdr;

[[vk::binding(1, 0)]]
SamplerState u_sampler;

struct HistoryMipGenPushConstants {
    float2 src_texel_size;
    float clamp_max_luma;
    float _pad;
};

[[vk::push_constant]]
HistoryMipGenPushConstants pc;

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

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float max_val = max(pc.clamp_max_luma, 1.0);
    float2 half_step = pc.src_texel_size * 0.5;

    float4 s0 = u_src_hdr.Sample(u_sampler, clamp(uv + float2(-half_step.x, -half_step.y), float2(0.0, 0.0), float2(1.0, 1.0)));
    float4 s1 = u_src_hdr.Sample(u_sampler, clamp(uv + float2( half_step.x, -half_step.y), float2(0.0, 0.0), float2(1.0, 1.0)));
    float4 s2 = u_src_hdr.Sample(u_sampler, clamp(uv + float2(-half_step.x,  half_step.y), float2(0.0, 0.0), float2(1.0, 1.0)));
    float4 s3 = u_src_hdr.Sample(u_sampler, clamp(uv + float2( half_step.x,  half_step.y), float2(0.0, 0.0), float2(1.0, 1.0)));

    float3 c0 = sanitize_hdr(s0.rgb, max_val);
    float3 c1 = sanitize_hdr(s1.rgb, max_val);
    float3 c2 = sanitize_hdr(s2.rgb, max_val);
    float3 c3 = sanitize_hdr(s3.rgb, max_val);

    float w0 = 1.0 / (1.0 + max(hdr_luma(c0), 0.0));
    float w1 = 1.0 / (1.0 + max(hdr_luma(c1), 0.0));
    float w2 = 1.0 / (1.0 + max(hdr_luma(c2), 0.0));
    float w3 = 1.0 / (1.0 + max(hdr_luma(c3), 0.0));
    float w_sum = max(w0 + w1 + w2 + w3, 1e-6);

    float3 rgb = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / w_sum;
    float alpha = 0.25 * (s0.a + s1.a + s2.a + s3.a);
    return float4(sanitize_hdr(rgb, max_val), (isnan(alpha) || isinf(alpha)) ? 1.0 : alpha);
}
