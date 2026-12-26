// 距离与指数高度雾关闭态零偏移直通片元着色器（`HeightFogPart` `enabled = false` 时使用）。
// 逐纹素无损拷贝输入 HDR 颜色与 Alpha，保证关闭高度雾时零画质偏移。

[[vk::binding(0, 0)]]
Texture2D u_hdr_color;

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    uint color_w = 1u;
    uint color_h = 1u;
    u_hdr_color.GetDimensions(color_w, color_h);
    int2 color_coord = clamp(
        int2(uv * float2(float(color_w), float(color_h))),
        int2(0, 0),
        int2(int(color_w) - 1, int(color_h) - 1)
    );
    return u_hdr_color.Load(int3(color_coord, 0));
}
