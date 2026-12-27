// DDGI Pass 4: Probe relocation to push probes out of thin walls and geometry interiors.
// Hard-clamps `length(offset_ws) <= max_offset_fraction * min_spacing` with NaN/Inf fallback to zero.
// Dispatched indirectly via `update_args = { active_probe_count, 1, 1 }`.

import unbound.bindless;
import unbound.gi;

struct DdgiRelocatePushConstants {
    uint volume_params_buf_handle;
    uint probe_meta_buf_handle;
    uint active_list_buf_handle;
    uint ray_payload_buf_handle;
    float min_frontface_distance_fraction;
    float max_offset_fraction;
    float relocation_lerp;
    float backface_sleep_ratio;
};

[[vk::binding(2, 0)]]
RWByteAddressBuffer g_storage_buffers[];

[[vk::push_constant]]
ConstantBuffer<DdgiRelocatePushConstants> pc;

static uint wang_hash(uint seed) {
    seed = (seed ^ 61u) ^ (seed >> 16u);
    seed *= 9u;
    seed = seed ^ (seed >> 4u);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15u);
    return seed;
}

static float hash_to_unorm(uint h) {
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

static float3 rotate_by_quat(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

static float4 random_uniform_quaternion(uint seed) {
    float u1 = hash_to_unorm(wang_hash(seed ^ 0x9E3779B9u));
    float u2 = hash_to_unorm(wang_hash(seed ^ 0x85EBCA6Bu));
    float u3 = hash_to_unorm(wang_hash(seed ^ 0xC2B2AE35u));
    float two_pi = 6.28318530718;
    float s1 = sqrt(max(1.0 - u1, 0.0));
    float s2 = sqrt(max(u1, 0.0));
    return float4(
        s1 * sin(two_pi * u2),
        s1 * cos(two_pi * u2),
        s2 * sin(two_pi * u3),
        s2 * cos(two_pi * u3)
    );
}

static float3 fibonacci_sphere_dir(uint ray_idx, uint ray_count) {
    float golden_angle = 2.399963229728653;
    float y = 1.0 - (2.0 * (float(ray_idx) + 0.5)) / float(max(ray_count, 1u));
    float r = sqrt(max(1.0 - y * y, 0.0));
    float theta = golden_angle * float(ray_idx);
    return normalize(float3(cos(theta) * r, y, sin(theta) * r));
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cs_main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    if (gtid.x != 0u) {
        return;
    }
    if (!is_valid_handle(pc.volume_params_buf_handle)
        || !is_valid_handle(pc.probe_meta_buf_handle)
        || !is_valid_handle(pc.active_list_buf_handle)
        || !is_valid_handle(pc.ray_payload_buf_handle)) {
        return;
    }

    RWByteAddressBuffer params_buf = g_storage_buffers[NonUniformResourceIndex(pc.volume_params_buf_handle)];
    uint4 p1 = params_buf.Load4(16u);
    uint4 p2 = params_buf.Load4(32u);

    float3 spacing = asfloat(p1.xyz);
    float min_spacing = min(spacing.x, min(spacing.y, spacing.z));
    float safe_min_spacing = max(min_spacing, 1e-3);
    float max_offset_frac = isfinite(pc.max_offset_fraction) ? max(pc.max_offset_fraction, 0.0) : 0.0;
    float min_ff_frac = isfinite(pc.min_frontface_distance_fraction) ? max(pc.min_frontface_distance_fraction, 0.0) : 0.0;
    float reloc_lerp = isfinite(pc.relocation_lerp) ? clamp(pc.relocation_lerp, 0.0, 1.0) : 0.0;
    float bf_sleep_ratio = isfinite(pc.backface_sleep_ratio) ? clamp(pc.backface_sleep_ratio, 0.0, 1.0) : 1.0;

    float max_offset = max_offset_frac * safe_min_spacing;
    float min_frontface_dist = min_ff_frac * safe_min_spacing;

    uint cascade_idx = (p2.x >> 30u) & 0x3u;
    uint rays_per_probe = max(p2.z & 0xFFFFu, 1u);
    uint frame_index = p2.w & 0xFFFFu;

    uint probe_idx = g_storage_buffers[NonUniformResourceIndex(pc.active_list_buf_handle)].Load(gid.x * 4u);
    RWByteAddressBuffer meta_buf = g_storage_buffers[NonUniformResourceIndex(pc.probe_meta_buf_handle)];
    uint4 meta = meta_buf.Load4(probe_idx * 16u);
    float3 offset_ws = asfloat(meta.xyz);
    if (!all(isfinite(offset_ws))) {
        offset_ws = float3(0.0);
    }

    RWByteAddressBuffer ray_buf = g_storage_buffers[NonUniformResourceIndex(pc.ray_payload_buf_handle)];
    float4 rot_q = random_uniform_quaternion(frame_index ^ (cascade_idx * 0x9E3779B9u));

    float closest_bf_dist = 1e30;
    float3 closest_bf_dir = float3(0.0);
    uint bf_count = 0u;

    float closest_ff_dist = 1e30;
    float3 closest_ff_dir = float3(0.0);
    float farthest_ff_dist = 0.0;
    float3 farthest_ff_dir = float3(0.0);

    uint base_ray = probe_idx * rays_per_probe;
    for (uint r = 0u; r < rays_per_probe; ++r) {
        float dist = asfloat(ray_buf.Load((base_ray + r) * 16u + 12u));
        if (!isfinite(dist)) {
            continue;
        }
        float3 dir = normalize(rotate_by_quat(rot_q, fibonacci_sphere_dir(r, rays_per_probe)));
        if (dist < 0.0) {
            bf_count += 1u;
            float abs_d = -dist;
            if (abs_d < closest_bf_dist) {
                closest_bf_dist = abs_d;
                closest_bf_dir = dir;
            }
        } else {
            if (dist < closest_ff_dist) {
                closest_ff_dist = dist;
                closest_ff_dir = dir;
            }
            if (dist > farthest_ff_dist) {
                farthest_ff_dist = dist;
                farthest_ff_dir = dir;
            }
        }
    }

    float3 delta = float3(0.0);
    if (bf_count > 0u && float(bf_count) / float(rays_per_probe) >= bf_sleep_ratio) {
        // Probe is inside geometry: push along the closest backface ray to exit.
        delta = closest_bf_dir * (closest_bf_dist + 0.05 * min_spacing) * reloc_lerp;
    } else if (closest_ff_dist < min_frontface_dist) {
        // Probe is very close to a frontface: push away toward open space.
        float3 push_dir = (farthest_ff_dist > min_frontface_dist && dot(closest_ff_dir, farthest_ff_dir) < 0.5)
            ? farthest_ff_dir
            : -closest_ff_dir;
        delta = push_dir * min(min_frontface_dist - closest_ff_dist, 0.2 * min_spacing) * reloc_lerp;
    } else if (closest_ff_dist > min_frontface_dist * 2.0) {
        // Open space: gently relax offset back toward the lattice point.
        delta = -offset_ws * reloc_lerp;
    }

    float3 next_offset = offset_ws + delta;
    float len = length(next_offset);
    if (!all(isfinite(next_offset)) || !isfinite(len)) {
        next_offset = float3(0.0);
    } else if (len > max_offset && len > 1e-6) {
        next_offset *= (max_offset / len);
    }

    meta_buf.Store4(probe_idx * 16u, uint4(asuint(next_offset), meta.w));
}
