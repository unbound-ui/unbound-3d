// 全屏三角形顶点着色器（用于 HDR Bloom 降升采样链与 ACES Tonemap 后处理 Pass）。
// 仅依赖 `SV_VertexID` 生成覆盖全屏的单个大三角形，无需顶点缓冲区。

struct VsOut {
    float4 position : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("vertex")]
VsOut main(uint vertex_id : SV_VertexID) {
    static const float2 POSITIONS[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    float2 pos = POSITIONS[vertex_id];
    VsOut out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = pos * 0.5 + 0.5;
    return out;
}
