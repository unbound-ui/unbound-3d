import unbound.bindless;
import unbound.volumetric_fog;

[[vk::binding(2, 0)]] ByteAddressBuffer g_buffers[];
[[vk::binding(7, 0)]] RWTexture3D<float4> g_rw_3d[];

struct IntegratePushConstants {
    uint fog_ubo_buf;
    uint src_rw3d_handle;
    uint dst_rw3d_handle;
    uint flags;
    uint grid_w;
    uint grid_h;
    uint grid_d;
    uint _pad0;
};

[[vk::push_constant]] IntegratePushConstants pc;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.grid_w || tid.y >= pc.grid_h) {
        return;
    }
    if (!is_valid_handle(pc.fog_ubo_buf)
        || !is_valid_handle(pc.src_rw3d_handle)
        || !is_valid_handle(pc.dst_rw3d_handle)) {
        return;
    }

    VolumetricFogParams fog_p = g_buffers[NonUniformResourceIndex(pc.fog_ubo_buf)].Load<VolumetricFogParams>(0);
    float3 accum_scatter = float3(0.0, 0.0, 0.0);
    float accum_trans = 1.0;

    for (uint z = 0u; z < pc.grid_d; ++z) {
        float z0 = volumetric_fog_slice_index_to_depth(float(z), fog_p);
        float z1 = volumetric_fog_slice_index_to_depth(float(z + 1u), fog_p);
        float dz = max(z1 - z0, 1e-4);
        float4 media = load_bindless_rw_3d(
            g_rw_3d,
            pc.src_rw3d_handle,
            int3(int(tid.x), int(tid.y), int(z)),
            float4(0.0, 0.0, 0.0, 0.0)
        );
        float4 next_state = volumetric_fog_integrate_slice(
            accum_scatter,
            accum_trans,
            media.rgb,
            media.a,
            dz
        );
        accum_scatter = next_state.rgb;
        accum_trans = next_state.a;
        store_bindless_rw_3d(
            g_rw_3d,
            pc.dst_rw3d_handle,
            int3(int(tid.x), int(tid.y), int(z)),
            float4(accum_scatter, accum_trans)
        );
    }
}
