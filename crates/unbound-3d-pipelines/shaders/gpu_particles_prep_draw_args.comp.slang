import unbound.bindless;

struct VfxPrepDrawArgsPushConstants {
    uint counters_handle;
    uint bucket_counters_handle;
    uint draw_indirect_handle;
    uint index_count;
    uint max_particles;
    uint _pad0;
};

[[vk::push_constant]]
ConstantBuffer<VfxPrepDrawArgsPushConstants> pc;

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
        || !is_valid_handle(pc.draw_indirect_handle)) {
        return;
    }

    RWByteAddressBuffer counters =
        bindless_storage_buffers[NonUniformResourceIndex(pc.counters_handle)];
    RWByteAddressBuffer bucket_counters =
        bindless_storage_buffers[NonUniformResourceIndex(pc.bucket_counters_handle)];
    RWByteAddressBuffer draw_indirect =
        bindless_storage_buffers[NonUniformResourceIndex(pc.draw_indirect_handle)];

    uint alive_next = min(counters.Load(8u), pc.max_particles);
    uint alpha_count = min(bucket_counters.Load(0u), pc.max_particles);
    uint additive_count = min(bucket_counters.Load(4u), pc.max_particles);

    draw_indirect.Store(0u, pc.index_count);
    draw_indirect.Store(4u, alpha_count);
    draw_indirect.Store(8u, 0u);
    draw_indirect.Store(12u, 0u);
    draw_indirect.Store(16u, 0u);

    draw_indirect.Store(20u, pc.index_count);
    draw_indirect.Store(24u, additive_count);
    draw_indirect.Store(28u, 0u);
    draw_indirect.Store(32u, 0u);
    draw_indirect.Store(36u, 0u);

    uint alpha_draw_count = (alpha_count > 0u) ? 1u : 0u;
    uint additive_draw_count = (additive_count > 0u) ? 1u : 0u;
    bucket_counters.Store(8u, alpha_draw_count);
    bucket_counters.Store(12u, additive_draw_count);

    counters.Store(4u, alive_next);
    counters.Store(28u, (alive_next > 0u) ? 1u : 0u);
}
