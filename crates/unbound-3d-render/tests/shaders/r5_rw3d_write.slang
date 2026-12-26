import unbound.bindless;

[[vk::binding(6, 0)]] RWTexture2D<float4> g_rw_2d[];
[[vk::binding(7, 0)]] RWTexture3D<float4> g_rw_3d[];

struct PushConstants {
    uint rw2d_handle;
    uint rw3d_handle;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    // 写入 2D 与 3D 存储图像确定性测试纹素
    float4 c2d = float4(0.25, 0.5, 0.75, 1.0);
    store_bindless_rw_2d(g_rw_2d, pc.rw2d_handle, int2(tid.xy), c2d);

    float4 c3d = float4(
        float(tid.x) / 3.0,
        float(tid.y) / 3.0,
        float(tid.z) / 3.0,
        1.0
    );
    store_bindless_rw_3d(g_rw_3d, pc.rw3d_handle, int3(tid), c3d);
}
