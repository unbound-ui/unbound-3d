// 全屏后处理色调映射顶点着色器（Slang）：使用单个超大三角形覆盖裁剪空间。

struct VsOutput {
    [[vk::location(0)]] float2 v_uv : TEXCOORD0;
    float4 position : SV_Position;
};

[shader("vertex")]
VsOutput main(uint vertex_index : SV_VertexID) {
    VsOutput output;
    float2 pos = float2(
        (vertex_index == 2u) ? 3.0 : -1.0,
        (vertex_index == 1u) ? 3.0 : -1.0
    );
    output.v_uv = pos * 0.5 + 0.5;
    output.position = float4(pos, 0.0, 1.0);
    return output;
}
