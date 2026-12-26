// 半透明与基础折射几何顶点着色器。
// 读取标准 PbrVertex（location 0 = position, location 1 = normal, location 2 = color），
// 输出裁剪空间坐标、投影法线方向、世界高度与顶点色供片元阶段折射与高度雾计算。

struct TransparentPushConstants {
    float4x4 mvp;
    float4 base_color;
    float4 refraction_params;
    float4 fog_color_density;
    float4 fog_height_params;
};

[[vk::push_constant]]
ConstantBuffer<TransparentPushConstants> pc;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal : NORMAL;
    [[vk::location(2)]] float3 color : COLOR0;
};

struct VertexOutput {
    float4 position : SV_Position;
    [[vk::location(0)]] float4 clip_pos : TEXCOORD0;
    [[vk::location(1)]] float3 clip_normal : TEXCOORD1;
    [[vk::location(2)]] float3 vertex_color : COLOR0;
    [[vk::location(3)]] float world_y : TEXCOORD2;
};

[shader("vertex")]
VertexOutput main(VertexInput input) {
    VertexOutput output;
    float4 clip_pos = mul(pc.mvp, float4(input.position, 1.0));
    output.position = clip_pos;
    output.clip_pos = clip_pos;
    output.clip_normal = mul(pc.mvp, float4(input.normal, 0.0)).xyz;
    output.vertex_color = input.color;
    output.world_y = input.position.y;
    return output;
}
