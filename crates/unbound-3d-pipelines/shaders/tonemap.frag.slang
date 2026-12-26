// ACES Filmic 色调映射 + sRGB 编码片元着色器（满足 `OutputColorContract::SrgbEncodedUnorm8` 契约）。
// 保持与 `renderer.rs` 现存 descriptor/push-constant ABI 严格兼容：
// `binding(0, 0)` 为 HDR 颜色纹理，`TonemapPushConstants` 仅含单个 `exposure` 标量。

[[vk::binding(0, 0)]]
Sampler2D u_hdr_color;

struct TonemapPushConstants {
    float exposure;
};

[[vk::push_constant]]
TonemapPushConstants pc;

float sanitize_scalar(float v) {
    if (isnan(v) || isinf(v)) {
        return 0.0;
    }
    return clamp(v, 0.0, 65000.0);
}

float3 sanitize_hdr(float3 c) {
    return float3(sanitize_scalar(c.r), sanitize_scalar(c.g), sanitize_scalar(c.b));
}

float3 aces_filmic(float3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((x * (a * x + b)) / (x * (c * x + d) + e));
}

float linear_to_srgb_channel(float c) {
    float x = saturate(c);
    return (x <= 0.0031308) ? (x * 12.92) : (1.055 * pow(x, 1.0 / 2.4) - 0.055);
}

float3 linear_to_srgb(float3 rgb) {
    return float3(
        linear_to_srgb_channel(rgb.r),
        linear_to_srgb_channel(rgb.g),
        linear_to_srgb_channel(rgb.b)
    );
}

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float3 hdr = sanitize_hdr(u_hdr_color.Sample(uv).rgb);
    float3 mapped = aces_filmic(hdr * max(pc.exposure, 0.0));
    return float4(linear_to_srgb(mapped), 1.0);
}
