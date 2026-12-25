// 自定义风格化网格顶点着色器：消费 PbrVertex 位置与法线，通过 PushConstant 接收相机矩阵与基础色。
struct VsInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
};

struct VsOutput {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float3 normal : NORMAL;
    [[vk::location(1)]] float4 color  : COLOR0;
};

struct PushData {
    float4x4 view_proj;
    float4 base_color;
};

[[vk::push_constant]] PushData pc;

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput out_v;
    out_v.clip_pos = mul(pc.view_proj, float4(input.position, 1.0));
    out_v.normal = input.normal;
    out_v.color = pc.base_color;
    return out_v;
}
