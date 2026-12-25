// 零顶点全屏三角形顶点着色器，供 Stencil 遮罩染色与后处理叠加 Pass 使用。
struct VsOutput {
    float4 clip_pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOutput main(uint vertex_id : SV_VertexID) {
    float2 pos = float2(
        (vertex_id == 1) ? 3.0 : -1.0,
        (vertex_id == 2) ? 3.0 : -1.0
    );
    VsOutput out_v;
    out_v.clip_pos = float4(pos, 0.0, 1.0);
    out_v.uv = pos * 0.5 + 0.5;
    return out_v;
}
