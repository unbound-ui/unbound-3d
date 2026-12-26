// HDR Bloom 13-tap 能量守恒降采样片元着色器（Jimenez 2014 滤波器 + NaN/Inf 清洗）。

[[vk::binding(0, 0)]]
Sampler2D u_src;

struct BloomDownsamplePushConstants {
    float2 texel_size;
    float2 _pad;
};

[[vk::push_constant]]
BloomDownsamplePushConstants pc;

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
    float2 t = pc.texel_size;
    float3 a = sanitize_hdr(u_src.Sample(uv + float2(-2.0 * t.x,  2.0 * t.y)).rgb);
    float3 b = sanitize_hdr(u_src.Sample(uv + float2( 0.0,         2.0 * t.y)).rgb);
    float3 c = sanitize_hdr(u_src.Sample(uv + float2( 2.0 * t.x,  2.0 * t.y)).rgb);

    float3 d = sanitize_hdr(u_src.Sample(uv + float2(-2.0 * t.x,  0.0)).rgb);
    float3 e = sanitize_hdr(u_src.Sample(uv).rgb);
    float3 f = sanitize_hdr(u_src.Sample(uv + float2( 2.0 * t.x,  0.0)).rgb);

    float3 g = sanitize_hdr(u_src.Sample(uv + float2(-2.0 * t.x, -2.0 * t.y)).rgb);
    float3 h = sanitize_hdr(u_src.Sample(uv + float2( 0.0,        -2.0 * t.y)).rgb);
    float3 i = sanitize_hdr(u_src.Sample(uv + float2( 2.0 * t.x, -2.0 * t.y)).rgb);

    float3 j = sanitize_hdr(u_src.Sample(uv + float2(-t.x,  t.y)).rgb);
    float3 k = sanitize_hdr(u_src.Sample(uv + float2( t.x,  t.y)).rgb);
    float3 l = sanitize_hdr(u_src.Sample(uv + float2(-t.x, -t.y)).rgb);
    float3 m = sanitize_hdr(u_src.Sample(uv + float2( t.x, -t.y)).rgb);

    float3 out_rgb = e * 0.125;
    out_rgb += (a + c + g + i) * 0.03125;
    out_rgb += (b + d + f + h) * 0.0625;
    out_rgb += (j + k + l + m) * 0.125;
    return float4(sanitize_hdr(out_rgb), 1.0);
}
