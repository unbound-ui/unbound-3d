// HDR Bloom 9-tap 3x3 Tent 能量守恒升采样融合片元着色器（Jimenez 2014 + NaN/Inf 清洗）。

[[vk::binding(0, 0)]]
Sampler2D u_current;

[[vk::binding(1, 0)]]
Sampler2D u_lower;

struct BloomUpsamplePushConstants {
    float2 texel_size;
    float filter_radius;
    float blend_weight;
};

[[vk::push_constant]]
BloomUpsamplePushConstants pc;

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
    float2 d = pc.texel_size * max(pc.filter_radius, 0.0);
    float3 s0 = sanitize_hdr(u_lower.Sample(uv + float2(-d.x, -d.y)).rgb);
    float3 s1 = sanitize_hdr(u_lower.Sample(uv + float2( 0.0, -d.y)).rgb);
    float3 s2 = sanitize_hdr(u_lower.Sample(uv + float2( d.x, -d.y)).rgb);
    float3 s3 = sanitize_hdr(u_lower.Sample(uv + float2(-d.x,  0.0)).rgb);
    float3 s4 = sanitize_hdr(u_lower.Sample(uv).rgb);
    float3 s5 = sanitize_hdr(u_lower.Sample(uv + float2( d.x,  0.0)).rgb);
    float3 s6 = sanitize_hdr(u_lower.Sample(uv + float2(-d.x,  d.y)).rgb);
    float3 s7 = sanitize_hdr(u_lower.Sample(uv + float2( 0.0,  d.y)).rgb);
    float3 s8 = sanitize_hdr(u_lower.Sample(uv + float2( d.x,  d.y)).rgb);

    float3 upsampled = (s0 + s2 + s6 + s8 + (s1 + s3 + s5 + s7) * 2.0 + s4 * 4.0) * (1.0 / 16.0);
    float3 current = sanitize_hdr(u_current.Sample(uv).rgb);
    float3 blended = lerp(current, upsampled, saturate(pc.blend_weight));
    return float4(sanitize_hdr(blended), 1.0);
}
