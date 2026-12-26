// DDGI Pass 1: Probe classification and active probe list compaction.
// Builds `active_list` and increments `trace_args.x` / `update_args.x` via InterlockedAdd.

import unbound.bindless;
import unbound.gi;

struct DdgiClassifyPushConstants {
    uint volume_params_buf_handle;
    uint probe_meta_buf_handle;
    uint prev_ray_payload_buf_handle;
    uint active_list_buf_handle;
    uint trace_args_buf_handle;
    uint update_args_buf_handle;
    uint total_probes;
    uint _pad0;
};

[[vk::binding(2, 0)]]
RWByteAddressBuffer g_storage_buffers[];

[[vk::push_constant]]
ConstantBuffer<DdgiClassifyPushConstants> pc;

[shader("compute")]
[numthreads(64, 1, 1)]
void cs_main(uint3 tid : SV_DispatchThreadID) {
    uint probe_idx = tid.x;
    if (probe_idx >= pc.total_probes) {
        return;
    }
    if (!is_valid_handle(pc.volume_params_buf_handle)
        || !is_valid_handle(pc.probe_meta_buf_handle)
        || !is_valid_handle(pc.active_list_buf_handle)
        || !is_valid_handle(pc.trace_args_buf_handle)
        || !is_valid_handle(pc.update_args_buf_handle)) {
        return;
    }

    RWByteAddressBuffer params_buf = g_storage_buffers[NonUniformResourceIndex(pc.volume_params_buf_handle)];
    uint4 p2 = params_buf.Load4(32u);
    uint4 p3 = params_buf.Load4(48u);

    uint scroll_packed = p2.y;
    uint dispatch_packed = p2.z;
    bool reset_all = ((scroll_packed >> 30u) & 1u) != 0u;
    bool history_valid = ((scroll_packed >> 31u) & 1u) != 0u;

    uint rays_per_probe = max(dispatch_packed & 0xFFFFu, 1u);
    uint update_stride = max((dispatch_packed >> 16u) & 0xFFu, 1u);
    uint update_slot = (dispatch_packed >> 24u) & 0xFFu;
    float backface_sleep_ratio = clamp(asfloat(p3.w), 0.05, 0.95);

    RWByteAddressBuffer meta_buf = g_storage_buffers[NonUniformResourceIndex(pc.probe_meta_buf_handle)];
    uint4 meta = meta_buf.Load4(probe_idx * 16u);
    float3 offset_ws = asfloat(meta.xyz);
    uint state_flags = meta.w;

    if (!all(isfinite(offset_ws))) {
        offset_ws = float3(0.0);
    }

    bool newly_scrolled = (state_flags & DDGI_PROBE_STATE_NEWLY_SCROLLED) != 0u;
    bool force_wake = reset_all || !history_valid || newly_scrolled;

    if (reset_all || !history_valid) {
        offset_ws = float3(0.0);
        state_flags = DDGI_PROBE_STATE_ACTIVE | DDGI_PROBE_STATE_NEWLY_SCROLLED;
    } else if (newly_scrolled) {
        state_flags = DDGI_PROBE_STATE_ACTIVE | DDGI_PROBE_STATE_NEWLY_SCROLLED;
    } else if (is_valid_handle(pc.prev_ray_payload_buf_handle)) {
        // Inspect previous frame ray payloads to classify enclosed backface probes as SLEEPING.
        RWByteAddressBuffer ray_buf = g_storage_buffers[NonUniformResourceIndex(pc.prev_ray_payload_buf_handle)];
        uint backface_hits = 0u;
        uint base_ray = probe_idx * rays_per_probe;
        for (uint r = 0u; r < rays_per_probe; ++r) {
            float hit_dist = asfloat(ray_buf.Load((base_ray + r) * 16u + 12u));
            if (hit_dist < 0.0) {
                backface_hits += 1u;
            }
        }
        float bf_ratio = float(backface_hits) / float(rays_per_probe);
        if (bf_ratio > backface_sleep_ratio) {
            state_flags = DDGI_PROBE_STATE_SLEEPING;
        } else {
            state_flags = DDGI_PROBE_STATE_ACTIVE;
        }
    } else {
        state_flags = DDGI_PROBE_STATE_ACTIVE;
    }

    meta_buf.Store4(probe_idx * 16u, uint4(asuint(offset_ws), state_flags));

    bool is_sleeping = (state_flags & DDGI_PROBE_STATE_SLEEPING) != 0u;
    bool scheduled = force_wake || ((probe_idx % update_stride) == (update_slot % update_stride));
    if (!force_wake && (is_sleeping || !scheduled)) {
        return;
    }

    RWByteAddressBuffer trace_args = g_storage_buffers[NonUniformResourceIndex(pc.trace_args_buf_handle)];
    RWByteAddressBuffer update_args = g_storage_buffers[NonUniformResourceIndex(pc.update_args_buf_handle)];
    RWByteAddressBuffer active_list = g_storage_buffers[NonUniformResourceIndex(pc.active_list_buf_handle)];

    uint list_idx = 0u;
    trace_args.InterlockedAdd(0u, 1u, list_idx);
    uint dummy = 0u;
    update_args.InterlockedAdd(0u, 1u, dummy);
    active_list.Store(list_idx * 4u, probe_idx);
}
