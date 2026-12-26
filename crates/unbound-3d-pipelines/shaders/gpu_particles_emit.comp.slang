import unbound.bindless;

struct VfxEmitPushConstants {
    uint dead_list_handle;
    uint alive_curr_handle;
    uint particle_state_handle;
    uint counters_handle;
    uint emit_requests_handle;
    uint emit_count;
    uint max_particles;
    uint emit_requests_capacity;
};

[[vk::push_constant]]
ConstantBuffer<VfxEmitPushConstants> pc;

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

float sanitize_finite(float value, float fallback) {
    return (isnan(value) || isinf(value)) ? fallback : value;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    uint gid = dtid.x;
    if (gid >= pc.emit_count || pc.max_particles == 0u) {
        return;
    }
    if (!is_valid_handle(pc.dead_list_handle)
        || !is_valid_handle(pc.alive_curr_handle)
        || !is_valid_handle(pc.particle_state_handle)
        || !is_valid_handle(pc.counters_handle)
        || !is_valid_handle(pc.emit_requests_handle)) {
        return;
    }

    RWByteAddressBuffer dead_list =
        bindless_storage_buffers[NonUniformResourceIndex(pc.dead_list_handle)];
    RWByteAddressBuffer alive_curr =
        bindless_storage_buffers[NonUniformResourceIndex(pc.alive_curr_handle)];
    RWByteAddressBuffer particle_state =
        bindless_storage_buffers[NonUniformResourceIndex(pc.particle_state_handle)];
    RWByteAddressBuffer counters =
        bindless_storage_buffers[NonUniformResourceIndex(pc.counters_handle)];
    RWByteAddressBuffer emit_requests =
        bindless_storage_buffers[NonUniformResourceIndex(pc.emit_requests_handle)];

    uint old_dead = counters.Load(0u);
    uint slot_index = 0u;
    bool acquired = false;
    while (old_dead > 0u) {
        uint prev = 0u;
        counters.InterlockedCompareExchange(0u, old_dead, old_dead - 1u, prev);
        if (prev == old_dead) {
            slot_index = old_dead - 1u;
            acquired = true;
            break;
        }
        old_dead = prev;
    }
    if (!acquired || slot_index >= pc.max_particles) {
        return;
    }

    uint particle_idx = dead_list.Load(slot_index * 4u);
    if (particle_idx >= pc.max_particles) {
        return;
    }

    uint req_cap = max(pc.emit_requests_capacity, 1u);
    uint req_offset = (gid % req_cap) * 64u;

    float4 pos_age = asfloat(emit_requests.Load4(req_offset));
    float4 vel_life = asfloat(emit_requests.Load4(req_offset + 16u));
    float4 color = asfloat(emit_requests.Load4(req_offset + 32u));
    uint4 size_rot_bits = emit_requests.Load4(req_offset + 48u);

    pos_age.x = sanitize_finite(pos_age.x, 0.0);
    pos_age.y = sanitize_finite(pos_age.y, 0.0);
    pos_age.z = sanitize_finite(pos_age.z, 0.0);
    pos_age.w = max(sanitize_finite(pos_age.w, 0.0), 0.0);

    vel_life.x = sanitize_finite(vel_life.x, 0.0);
    vel_life.y = sanitize_finite(vel_life.y, 0.0);
    vel_life.z = sanitize_finite(vel_life.z, 0.0);
    vel_life.w = max(sanitize_finite(vel_life.w, 1.0), 1e-4);

    color.x = max(sanitize_finite(color.x, 1.0), 0.0);
    color.y = max(sanitize_finite(color.y, 1.0), 0.0);
    color.z = max(sanitize_finite(color.z, 1.0), 0.0);
    color.w = saturate(sanitize_finite(color.w, 1.0));

    float size_val = max(sanitize_finite(asfloat(size_rot_bits.x), 0.25), 1e-4);
    float rot_val = sanitize_finite(asfloat(size_rot_bits.y), 0.0);
    float fade_val = max(sanitize_finite(asfloat(size_rot_bits.w), 0.5), 1e-4);
    uint4 sanitized_meta = uint4(
        asuint(size_val),
        asuint(rot_val),
        size_rot_bits.z,
        asuint(fade_val)
    );

    uint dst_offset = particle_idx * 64u;
    particle_state.Store4(dst_offset, asuint(pos_age));
    particle_state.Store4(dst_offset + 16u, asuint(vel_life));
    particle_state.Store4(dst_offset + 32u, asuint(color));
    particle_state.Store4(dst_offset + 48u, sanitized_meta);

    uint alive_slot = 0u;
    counters.InterlockedAdd(4u, 1u, alive_slot);
    uint emit_prev = 0u;
    counters.InterlockedAdd(12u, 1u, emit_prev);
    if (alive_slot < pc.max_particles) {
        alive_curr.Store(alive_slot * 4u, particle_idx);
    }
}
