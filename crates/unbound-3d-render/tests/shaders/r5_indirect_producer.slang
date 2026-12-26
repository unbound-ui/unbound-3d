import unbound.bindless;

[[vk::binding(2, 0)]] RWByteAddressBuffer g_buffers[];

struct PushConstants {
    uint draw_indirect_handle;
    uint count_handle;
    uint dispatch_indirect_handle;
    uint draw_count_value;
};

[[vk::push_constant]] PushConstants pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    // VkDrawIndexedIndirectCommand { indexCount=3, instanceCount=1, firstIndex=0, vertexOffset=0, firstInstance=0 }
    uint di = pc.draw_indirect_handle;
    g_buffers[NonUniformResourceIndex(di)].Store(0, 3u);
    g_buffers[NonUniformResourceIndex(di)].Store(4, 1u);
    g_buffers[NonUniformResourceIndex(di)].Store(8, 0u);
    g_buffers[NonUniformResourceIndex(di)].Store(12, 0u);
    g_buffers[NonUniformResourceIndex(di)].Store(16, 0u);

    // Draw count buffer
    g_buffers[NonUniformResourceIndex(pc.count_handle)].Store(0, pc.draw_count_value);

    // VkDispatchIndirectCommand { x=1, y=1, z=1 }
    uint ci = pc.dispatch_indirect_handle;
    g_buffers[NonUniformResourceIndex(ci)].Store(0, 1u);
    g_buffers[NonUniformResourceIndex(ci)].Store(4, 1u);
    g_buffers[NonUniformResourceIndex(ci)].Store(8, 1u);
}
