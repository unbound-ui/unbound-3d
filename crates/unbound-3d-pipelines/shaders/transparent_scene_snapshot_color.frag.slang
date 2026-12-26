// 场景不透明背景 HDR 颜色快照片元着色器（支持 FULL_VIEWPORT / HALF_VIEWPORT 双线性重采样）。

[[vk::binding(0, 0)]] Texture2D<float4> u_source_color;
[[vk::binding(1, 0)]] SamplerState u_linear_sampler;

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    return u_source_color.Sample(u_linear_sampler, uv);
}
