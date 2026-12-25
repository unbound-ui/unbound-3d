// Stencil 遮罩半透明染色片元着色器，配合 BlendState::ALPHA_BLEND 叠加风格化高光。
struct TintPush {
    float4 tint_rgba;
};

[[vk::push_constant]] TintPush pc;

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    return pc.tint_rgba;
}
