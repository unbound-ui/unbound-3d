import unbound.bindless;

[[vk::binding(1, 0)]] SamplerState g_samplers[];
[[vk::binding(2, 0)]] RWByteAddressBuffer g_buffers[];
[[vk::binding(5, 0)]] Texture3D g_textures_3d[];
[[vk::binding(6, 0)]] RWTexture2D<float4> g_rw_2d[];

struct PushConstants {
    uint tex3d_handle;
    uint sampler_handle;
    uint rw2d_handle;
    uint out_buf_handle;
};

[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    // 采样 3D 体素 (2, 1, 3) 中心，以及读取 2D 存储图像 (1, 1)
    float3 uvw = float3((2.0 + 0.5) / 4.0, (1.0 + 0.5) / 4.0, (3.0 + 0.5) / 4.0);
    float4 s3d = sample_bindless_3d_lod(
        g_textures_3d,
        g_samplers,
        pc.tex3d_handle,
        pc.sampler_handle,
        uvw,
        0.0,
        float4(0.0, 0.0, 0.0, 0.0)
    );
    float4 s2d = load_bindless_rw_2d(
        g_rw_2d,
        pc.rw2d_handle,
        int2(1, 1),
        float4(0.0, 0.0, 0.0, 0.0)
    );

    uint idx = pc.out_buf_handle;
    g_buffers[NonUniformResourceIndex(idx)].Store4(0, asuint(s3d));
    g_buffers[NonUniformResourceIndex(idx)].Store4(16, asuint(s2d));
}
