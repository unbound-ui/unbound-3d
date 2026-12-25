// 全屏后处理色调映射片元着色器（Slang）：执行曝光缩放、ACES Filmic 映射与 sRGB 编码。

struct TonemapPushConstants {
    float exposure;
};

[[vk::binding(0, 0)]]
Sampler2D u_hdr_color;

[[vk::push_constant]]
TonemapPushConstants pc;

struct FsInput {
    [[vk::location(0)]] float2 v_uv : TEXCOORD0;
};

float3 aces_filmic_tonemap(float3 x) {
    float3 v = max(x, float3(0.0));
    static const float a = 2.51;
    static const float b = 0.03;
    static const float c = 2.43;
    static const float d = 0.59;
    static const float e = 0.14;
    return clamp((v * (a * v + b)) / (v * (c * v + d) + e), float3(0.0), float3(1.0));
}

float3 linear_to_srgb(float3 c) {
    float3 x = clamp(c, float3(0.0), float3(1.0));
    float3 lo = x * 12.92;
    float3 hi = 1.055 * pow(x, float3(1.0 / 2.4)) - 0.055;
    return lerp(lo, hi, step(float3(0.0031308), x));
}

[shader("fragment")]
float4 main(FsInput input) : SV_Target0 {
    float4 hdr = u_hdr_color.Sample(input.v_uv);
    float3 exposed = max(hdr.rgb, float3(0.0)) * max(pc.exposure, 0.0);
    float3 mapped = aces_filmic_tonemap(exposed);
    return float4(linear_to_srgb(mapped), clamp(hdr.a, 0.0, 1.0));
}
