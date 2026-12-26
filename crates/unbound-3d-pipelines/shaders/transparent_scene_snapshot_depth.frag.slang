// 场景不透明深度快照片元着色器（无独立 Prepass 深度视图时输出 R32Float 只读深度快照）。

[[vk::binding(0, 0)]] Texture2D<float> u_source_depth;
[[vk::binding(1, 0)]] SamplerState u_linear_sampler;

[shader("fragment")]
float main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    return u_source_depth.Sample(u_linear_sampler, uv);
}
