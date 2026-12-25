// 自定义风格化两段卡通明暗片元着色器。
struct FsInput {
    [[vk::location(0)]] float3 normal : NORMAL;
    [[vk::location(1)]] float4 color  : COLOR0;
};

[shader("fragment")]
float4 main(FsInput input) : SV_Target0 {
    float3 n = normalize(input.normal);
    float3 light_dir = normalize(float3(0.35, 0.55, 0.85));
    float ndotl = dot(n, light_dir);
    float band = (ndotl > 0.20) ? 1.0 : 0.45;
    return float4(input.color.rgb * band, input.color.a);
}
