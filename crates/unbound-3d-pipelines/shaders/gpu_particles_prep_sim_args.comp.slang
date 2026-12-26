import unbound.bindless;

struct VfxPrepSimArgsPushConstants {
    uint counters_handle;
    uint bucket_counters_handle;
    uint sim_indirect_handle;
    uint max_particles;
};

[[vk::push_constant]]
ConstantBuffer<VfxPrepSimArgsPushConstants> pc;

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x != 0u || dtid.y != 0u || dtid.z != 0u) {
        return;
    }
    if (!is_valid_handle(pc.counters_handle)
        || !is_valid_handle(pc.bucket_counters_handle)
        || !is_valid_handle(pc.sim_indirect_handle)) {
        return;
    }

    RWByteAddressBuffer counters =
        bindless_storage_buffers[NonUniformResourceIndex(pc.counters_handle)];
    RWByteAddressBuffer bucket_counters =
        bindless_storage_buffers[NonUniformResourceIndex(pc.bucket_counters_handle)];
    RWByteAddressBuffer sim_indirect =
        bindless_storage_buffers[NonUniformResourceIndex(pc.sim_indirect_handle)];

    uint alive_curr = min(counters.Load(4u), pc.max_particles);
    uint groups_x = (alive_curr + 63u) / 64u;

    counters.Store(8u, 0u);
    counters.Store(16u, groups_x);
    counters.Store(20u, 1u);
    counters.Store(24u, 1u);

    sim_indirect.Store4(0u, uint4(groups_x, 1u, 1u, 0u));
    bucket_counters.Store4(0u, uint4(0u, 0u, 0u, 0u));
}
