// 辅助线框/网格通道片元着色器（Slang）：直接输出顶点颜色。

struct FsInput {
    [[vk::location(0)]] float4 v_color : COLOR0;
};

[shader("fragment")]
float4 main(FsInput input) : SV_Target0 {
    return input.v_color;
}
