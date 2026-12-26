// DDGI Pass 0: Race-free initialization of indirect dispatch argument buffers
// (`trace_args` and `update_args`) before `ddgi_classify`.

import unbound.bindless;

struct DdgiClearArgsPushConstants {
    uint trace_args_buf_handle;
    uint update_args_buf_handle;
    uint ray_groups_y;
    uint _pad0;
};

[[vk::binding(2, 0)]]
RWByteAddressBuffer g_storage_buffers[];

[[vk::push_constant]]
ConstantBuffer<DdgiClearArgsPushConstants> pc;

[shader("compute")]
[numthreads(1, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x != 0u) {
        return;
    }
    if (is_valid_handle(pc.trace_args_buf_handle)) {
        RWByteAddressBuffer trace_args = g_storage_buffers[NonUniformResourceIndex(pc.trace_args_buf_handle)];
        trace_args.Store3(0u, uint3(0u, max(pc.ray_groups_y, 1u), 1u));
    }
    if (is_valid_handle(pc.update_args_buf_handle)) {
        RWByteAddressBuffer update_args = g_storage_buffers[NonUniformResourceIndex(pc.update_args_buf_handle)];
        update_args.Store3(0u, uint3(0u, 1u, 1u));
    }
}
