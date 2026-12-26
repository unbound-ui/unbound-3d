// 全屏三角形顶点着色器：供场景背景快照（HDR 颜色与可选 R32F 深度拷贝）复用。
// 遵循正向视口约定（y=0..+h，无 Y 翻转）：ndc_to_uv(ndc) = ndc * 0.5 + 0.5。

struct VertexOutput {
    float4 position : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("vertex")]
VertexOutput main(uint vertex_id : SV_VertexID) {
    VertexOutput output;
    float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));
    output.uv = uv;
    output.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}
