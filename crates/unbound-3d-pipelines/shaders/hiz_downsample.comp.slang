// Reverse-Z conservative min-depth Hi-Z pyramid downsample compute shader.
//
// Reads mip (k - 1) and writes mip k into an R32Float mip chain. When the source
// mip has an odd width or height, the border texel evaluates an extra column/row
// (up to 3x3 = 9 taps at an odd-by-odd corner) so every coarse texel strictly
// satisfies the conservative Reverse-Z min-depth lower bound with zero missed pixels.

[[vk::binding(0, 0)]] [[vk::image_format("r32f")]] Texture2D<float> u_src_mip;
[[vk::binding(1, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> u_dst_mip;

struct HiZPushConstants {
    uint prev_width;
    uint prev_height;
    uint dst_width;
    uint dst_height;
    uint src_mip;
    uint dst_mip;
};

[[vk::push_constant]] HiZPushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.dst_width || tid.y >= pc.dst_height) {
        return;
    }

    int2 p = int2(int(tid.x) * 2, int(tid.y) * 2);
    int2 max_c = int2(max(int(pc.prev_width) - 1, 0), max(int(pc.prev_height) - 1, 0));

    float d00 = u_src_mip.Load(int3(min(p, max_c), 0));
    float d10 = u_src_mip.Load(int3(min(p + int2(1, 0), max_c), 0));
    float d01 = u_src_mip.Load(int3(min(p + int2(0, 1), max_c), 0));
    float d11 = u_src_mip.Load(int3(min(p + int2(1, 1), max_c), 0));
    float d = min(min(d00, d10), min(d01, d11));

    bool extra_x = ((pc.prev_width & 1u) == 1u) && (tid.x == pc.dst_width - 1u) && (p.x + 2 <= max_c.x);
    bool extra_y = ((pc.prev_height & 1u) == 1u) && (tid.y == pc.dst_height - 1u) && (p.y + 2 <= max_c.y);

    if (extra_x) {
        float d20 = u_src_mip.Load(int3(min(p + int2(2, 0), max_c), 0));
        float d21 = u_src_mip.Load(int3(min(p + int2(2, 1), max_c), 0));
        d = min(d, min(d20, d21));
    }
    if (extra_y) {
        float d02 = u_src_mip.Load(int3(min(p + int2(0, 2), max_c), 0));
        float d12 = u_src_mip.Load(int3(min(p + int2(1, 2), max_c), 0));
        d = min(d, min(d02, d12));
    }
    if (extra_x && extra_y) {
        float d22 = u_src_mip.Load(int3(min(p + int2(2, 2), max_c), 0));
        d = min(d, d22);
    }

    if (isnan(d) || isinf(d)) {
        d = 0.0;
    }
    u_dst_mip[int2(tid.xy)] = d;
}
