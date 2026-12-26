// SMAA Pass 3：邻域混合片元着色器，严格保持 `SrgbEncodedUnorm8` 契约与原出口 Alpha。

[[vk::binding(0, 0)]]
Texture2D<float4> u_color;

[[vk::binding(1, 0)]]
Texture2D<float4> u_weights;

[[vk::binding(2, 0)]]
SamplerState u_sampler;

struct SmaaNeighborhoodPushConstants {
    float2 inv_screen_size;
    float2 _pad;
};

[[vk::push_constant]]
SmaaNeighborhoodPushConstants pc;

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float4 center = u_color.Sample(u_sampler, uv);

    float4 w_curr = u_weights.Sample(u_sampler, uv);
    float4 w_right = u_weights.Sample(u_sampler, uv + float2(pc.inv_screen_size.x, 0.0));
    float4 w_bottom = u_weights.Sample(u_sampler, uv + float2(0.0, pc.inv_screen_size.y));

    float4 a = float4(w_right.a, w_bottom.g, w_curr.b, w_curr.r);
    if (dot(a, float4(1.0, 1.0, 1.0, 1.0)) < 1e-5) {
        return center;
    }

    bool horiz = max(a.x, a.z) > max(a.y, a.w);
    float2 blending_weight = horiz ? float2(a.x, a.z) : float2(a.y, a.w);
    float w_sum = max(blending_weight.x + blending_weight.y, 1e-5);
    blending_weight /= w_sum;

    float2 offset_pos = horiz
        ? float2(a.x * pc.inv_screen_size.x, 0.0)
        : float2(0.0, a.y * pc.inv_screen_size.y);
    float2 offset_neg = horiz
        ? float2(-a.z * pc.inv_screen_size.x, 0.0)
        : float2(0.0, -a.w * pc.inv_screen_size.y);

    float3 c_pos = u_color.Sample(u_sampler, uv + offset_pos).rgb;
    float3 c_neg = u_color.Sample(u_sampler, uv + offset_neg).rgb;
    float3 blended_rgb = blending_weight.x * c_pos + blending_weight.y * c_neg;

    return float4(blended_rgb, center.a);
}
