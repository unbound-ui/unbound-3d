// SMAA Pass 1：基于局部对比度自适应的亮度边缘检测片元着色器（零外部 LUT 依赖）。

[[vk::binding(0, 0)]]
Texture2D<float4> u_color;

[[vk::binding(1, 0)]]
SamplerState u_sampler;

struct SmaaEdgePushConstants {
    float2 inv_screen_size;
    float edge_threshold;
    float _pad;
};

[[vk::push_constant]]
SmaaEdgePushConstants pc;

float calc_luma(float3 rgb) {
    return dot(rgb, float3(0.299, 0.587, 0.114));
}

float sample_luma(float2 uv, float2 offset_px) {
    return calc_luma(u_color.Sample(u_sampler, uv + offset_px * pc.inv_screen_size).rgb);
}

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float l = sample_luma(uv, float2(0.0, 0.0));
    float l_left = sample_luma(uv, float2(-1.0, 0.0));
    float l_top = sample_luma(uv, float2(0.0, -1.0));

    float2 delta = float2(abs(l - l_left), abs(l - l_top));
    float2 edges = step(float2(pc.edge_threshold, pc.edge_threshold), delta);
    if (dot(edges, float2(1.0, 1.0)) == 0.0) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float l_right = sample_luma(uv, float2(1.0, 0.0));
    float l_bottom = sample_luma(uv, float2(0.0, 1.0));
    float l_left_left = sample_luma(uv, float2(-2.0, 0.0));
    float l_top_top = sample_luma(uv, float2(0.0, -2.0));

    float max_delta = max(delta.x, delta.y);
    max_delta = max(max_delta, max(abs(l - l_right), abs(l - l_bottom)));
    max_delta = max(max_delta, max(abs(l_left - l_left_left), abs(l_top - l_top_top)));

    edges *= step(float2(max_delta, max_delta), 2.0 * delta);
    return float4(edges.x, edges.y, 0.0, 1.0);
}
