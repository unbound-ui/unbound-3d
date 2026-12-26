// HDR Bloom 亮部软膝提取片元着色器（4-tap 盒式预滤波 + 二次软膝阈值 + NaN/Inf 清洗）。

[[vk::binding(0, 0)]]
Sampler2D u_hdr_color;

struct BloomExtractPushConstants {
    float threshold;
    float knee;
    float2 texel_size;
};

[[vk::push_constant]]
BloomExtractPushConstants pc;

float sanitize_scalar(float v) {
    if (isnan(v) || isinf(v)) {
        return 0.0;
    }
    return clamp(v, 0.0, 65000.0);
}

float3 sanitize_hdr(float3 c) {
    return float3(sanitize_scalar(c.r), sanitize_scalar(c.g), sanitize_scalar(c.b));
}

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float2 half_t = pc.texel_size * 0.5;
    float3 c0 = sanitize_hdr(u_hdr_color.Sample(uv + float2(-half_t.x, -half_t.y)).rgb);
    float3 c1 = sanitize_hdr(u_hdr_color.Sample(uv + float2( half_t.x, -half_t.y)).rgb);
    float3 c2 = sanitize_hdr(u_hdr_color.Sample(uv + float2(-half_t.x,  half_t.y)).rgb);
    float3 c3 = sanitize_hdr(u_hdr_color.Sample(uv + float2( half_t.x,  half_t.y)).rgb);
    float3 color = (c0 + c1 + c2 + c3) * 0.25;

    float br = max(color.r, max(color.g, color.b));
    float threshold = max(pc.threshold, 0.0);
    float knee = max(pc.knee, 0.0);
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = (knee > 1e-5) ? (soft * soft) / (4.0 * knee + 1e-5) : 0.0;
    float contrib = max(soft, br - threshold) / max(br, 1e-5);
    return float4(color * max(contrib, 0.0), 1.0);
}
