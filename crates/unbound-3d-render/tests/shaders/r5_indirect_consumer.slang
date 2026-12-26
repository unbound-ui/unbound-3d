import unbound.bindless;

[[vk::binding(2, 0)]] RWByteAddressBuffer g_buffers[];

struct PushConstants {
    uint out_handle;
    uint marker_value;
};

[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    g_buffers[NonUniformResourceIndex(pc.out_handle)].Store(0, pc.marker_value);
}
