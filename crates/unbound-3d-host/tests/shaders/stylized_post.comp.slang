// 自定义风格化 Compute 后处理着色器：3-step 卡通色阶量化 + 邻域边缘描边 + sRGB 编码输出。
[[vk::binding(0, 0)]] RWTexture2D<float4> src_color;
[[vk::binding(1, 0)]] RWTexture2D<float4> dst_output;

struct PostPush {
    uint width;
    uint height;
    float outline_threshold;
    float cel_steps;
};

[[vk::push_constant]] PostPush pc;

float luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float linear_to_srgb_ch(float v) {
    float c = clamp(v, 0.0, 1.0);
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) {
        return;
    }
    int2 coord = int2(int(tid.x), int(tid.y));
    int2 max_coord = int2(int(pc.width) - 1, int(pc.height) - 1);

    float4 center = src_color[coord];
    float l_c = luma(center.rgb);
    float l_l = luma(src_color[clamp(coord + int2(-1, 0), int2(0, 0), max_coord)].rgb);
    float l_r = luma(src_color[clamp(coord + int2( 1, 0), int2(0, 0), max_coord)].rgb);
    float l_u = luma(src_color[clamp(coord + int2( 0,-1), int2(0, 0), max_coord)].rgb);
    float l_d = luma(src_color[clamp(coord + int2( 0, 1), int2(0, 0), max_coord)].rgb);

    float edge = max(max(abs(l_c - l_l), abs(l_c - l_r)), max(abs(l_c - l_u), abs(l_c - l_d)));
    float3 linear_rgb;
    if (edge > pc.outline_threshold) {
        // 卡通墨线描边（深靛蓝色）。
        linear_rgb = float3(0.02, 0.01, 0.05);
    } else {
        float steps = max(pc.cel_steps, 2.0);
        linear_rgb = floor(clamp(center.rgb, 0.0, 1.0) * steps + 0.5) / steps;
    }

    float3 srgb_rgb = float3(
        linear_to_srgb_ch(linear_rgb.r),
        linear_to_srgb_ch(linear_rgb.g),
        linear_to_srgb_ch(linear_rgb.b)
    );
    dst_output[coord] = float4(srgb_rgb, 1.0);
}
