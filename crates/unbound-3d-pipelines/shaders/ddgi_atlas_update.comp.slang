// DDGI Pass 3: Octahedral irradiance (6x6 + 1px border = 8x8) and visibility
// (14x14 + 1px border = 16x16) atlas integration with hysteresis and exact 1px border mirroring.
// Dispatched indirectly via `update_args = { active_probe_count, 1, 1 }`.

import unbound.bindless;
import unbound.gi;

struct DdgiAtlasUpdatePushConstants {
    uint volume_params_buf_handle;
    uint probe_meta_buf_handle;
    uint active_list_buf_handle;
    uint ray_payload_buf_handle;
    uint irr_prev_tex_handle;
    uint vis_prev_tex_handle;
    uint irr_curr_rw_handle;
    uint vis_curr_rw_handle;
};

[[vk::binding(0, 0)]]
Texture2D g_textures[];

[[vk::binding(2, 0)]]
RWByteAddressBuffer g_storage_buffers[];

[[vk::binding(6, 0)]]
RWTexture2D<float4> g_rw_images2d[];

[[vk::push_constant]]
ConstantBuffer<DdgiAtlasUpdatePushConstants> pc;

static const uint MAX_CACHED_RAYS = 128u;

groupshared float4 s_ray_payload[MAX_CACHED_RAYS];
groupshared float3 s_ray_dir[MAX_CACHED_RAYS];
groupshared float4 s_irr_tile[8][8];
groupshared float4 s_vis_tile[16][16];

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

static uint3 unflatten_probe_coord(uint probe_idx, uint3 probe_counts) {
    uint xz = probe_counts.x * probe_counts.z;
    uint y = probe_idx / xz;
    uint rem = probe_idx - y * xz;
    uint z = rem / probe_counts.x;
    uint x = rem - z * probe_counts.x;
    return uint3(x, y, z);
}

static uint2 mirror_oct_border(uint2 local_xy, uint inner_size) {
    uint last = inner_size + 1u;
    if (local_xy.x == 0u && local_xy.y == 0u) {
        return uint2(inner_size, inner_size);
    }
    if (local_xy.x == last && local_xy.y == 0u) {
        return uint2(1u, inner_size);
    }
    if (local_xy.x == 0u && local_xy.y == last) {
        return uint2(inner_size, 1u);
    }
    if (local_xy.x == last && local_xy.y == last) {
        return uint2(1u, 1u);
    }
    if (local_xy.x == 0u) {
        return uint2(1u, last - local_xy.y);
    }
    if (local_xy.x == last) {
        return uint2(inner_size, last - local_xy.y);
    }
    if (local_xy.y == 0u) {
        return uint2(last - local_xy.x, 1u);
    }
    if (local_xy.y == last) {
        return uint2(last - local_xy.x, inner_size);
    }
    return local_xy;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void cs_main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    if (!is_valid_handle(pc.volume_params_buf_handle)
        || !is_valid_handle(pc.probe_meta_buf_handle)
        || !is_valid_handle(pc.active_list_buf_handle)
        || !is_valid_handle(pc.ray_payload_buf_handle)
        || !is_valid_handle(pc.irr_curr_rw_handle)
        || !is_valid_handle(pc.vis_curr_rw_handle)) {
        return;
    }

    RWByteAddressBuffer params_buf = g_storage_buffers[NonUniformResourceIndex(pc.volume_params_buf_handle)];
    uint4 p0 = params_buf.Load4(0u);
    uint4 p1 = params_buf.Load4(16u);
    uint4 p2 = params_buf.Load4(32u);

    float max_ray_dist = max(asfloat(p0.w), 0.1);
    float base_hysteresis = clamp(asfloat(p1.w), 0.0, 0.99);

    uint counts_packed = p2.x;
    uint scroll_packed = p2.y;
    uint dispatch_packed = p2.z;
    uint frame_seed_flags = p2.w;

    uint3 probe_counts = uint3(
        counts_packed & 0x3FFu,
        (counts_packed >> 10u) & 0x3FFu,
        (counts_packed >> 20u) & 0x3FFu
    );
    uint cascade_idx = (counts_packed >> 30u) & 0x3u;
    bool reset_all = ((scroll_packed >> 30u) & 1u) != 0u;
    bool history_valid = ((scroll_packed >> 31u) & 1u) != 0u;
    uint rays_per_probe = min(max(dispatch_packed & 0xFFFFu, 1u), MAX_CACHED_RAYS);
    uint frame_index = frame_seed_flags & 0xFFFFu;

    uint probe_idx = g_storage_buffers[NonUniformResourceIndex(pc.active_list_buf_handle)].Load(gid.x * 4u);
    uint3 phys_coord = unflatten_probe_coord(probe_idx, probe_counts);

    RWByteAddressBuffer meta_buf = g_storage_buffers[NonUniformResourceIndex(pc.probe_meta_buf_handle)];
    uint4 meta = meta_buf.Load4(probe_idx * 16u);
    bool newly_scrolled = (meta.w & DDGI_PROBE_STATE_NEWLY_SCROLLED) != 0u;
    bool cold_init = reset_all || !history_valid || newly_scrolled;

    // Cooperatively load this probe's rays into shared memory.
    uint flat_tid = gtid.y * 16u + gtid.x;
    float4 rot_q = random_uniform_quaternion(frame_index ^ (cascade_idx * 0x9E3779B9u));
    if (flat_tid < rays_per_probe) {
        RWByteAddressBuffer ray_buf = g_storage_buffers[NonUniformResourceIndex(pc.ray_payload_buf_handle)];
        uint ray_off = (probe_idx * rays_per_probe + flat_tid) * 16u;
        s_ray_payload[flat_tid] = asfloat(ray_buf.Load4(ray_off));
        s_ray_dir[flat_tid] = normalize(rotate_by_quat(rot_q, fibonacci_sphere_dir(flat_tid, rays_per_probe)));
    }
    GroupMemoryBarrierWithGroupSync();

    uint col = phys_coord.x + phys_coord.z * probe_counts.x;
    uint row = phys_coord.y;

    // 1. Visibility tile (14x14 interior inside 16x16 tile).
    int2 vis_origin = int2(int(col * DDGI_VISIBILITY_TILE_SIZE), int(row * DDGI_VISIBILITY_TILE_SIZE));
    if (gtid.x >= 1u && gtid.x <= DDGI_VISIBILITY_INNER_SIZE
        && gtid.y >= 1u && gtid.y <= DDGI_VISIBILITY_INNER_SIZE) {
        float2 oct = ((float2(gtid.xy - uint2(1u, 1u)) + 0.5) / float(DDGI_VISIBILITY_INNER_SIZE)) * 2.0 - 1.0;
        float3 texel_dir = ddgi_oct_decode(oct);

        float sum_d = 0.0;
        float sum_d2 = 0.0;
        float sum_w = 0.0;
        for (uint r = 0u; r < rays_per_probe; ++r) {
            float raw_dist = s_ray_payload[r].w;
            float dist = clamp(abs(raw_dist), 0.0, max_ray_dist);
            float cos_theta = max(dot(texel_dir, s_ray_dir[r]), 0.0);
            float w = pow(cos_theta, 50.0);
            if (w > 1e-6) {
                sum_d += dist * w;
                sum_d2 += (dist * dist) * w;
                sum_w += w;
            }
        }

        float2 curr_moments = (sum_w > 1e-6)
            ? float2(sum_d / sum_w, sum_d2 / sum_w)
            : float2(max_ray_dist, max_ray_dist * max_ray_dist);

        float2 final_moments = curr_moments;
        if (!cold_init && is_valid_handle(pc.vis_prev_tex_handle)) {
            int2 prev_coord = vis_origin + int2(gtid.xy);
            float2 prev_moments = g_textures[NonUniformResourceIndex(pc.vis_prev_tex_handle)].Load(int3(prev_coord, 0)).rg;
            if (all(isfinite(prev_moments))) {
                final_moments = lerp(curr_moments, prev_moments, base_hysteresis);
            }
        }
        s_vis_tile[gtid.y][gtid.x] = float4(final_moments.x, final_moments.y, 0.0, 1.0);
    }

    // 2. Irradiance tile (6x6 interior inside 8x8 tile).
    int2 irr_origin = int2(int(col * DDGI_IRRADIANCE_TILE_SIZE), int(row * DDGI_IRRADIANCE_TILE_SIZE));
    if (gtid.x >= 1u && gtid.x <= DDGI_IRRADIANCE_INNER_SIZE
        && gtid.y >= 1u && gtid.y <= DDGI_IRRADIANCE_INNER_SIZE) {
        float2 oct = ((float2(gtid.xy - uint2(1u, 1u)) + 0.5) / float(DDGI_IRRADIANCE_INNER_SIZE)) * 2.0 - 1.0;
        float3 texel_dir = ddgi_oct_decode(oct);

        float3 sum_rad = float3(0.0);
        float sum_w = 0.0;
        for (uint r = 0u; r < rays_per_probe; ++r) {
            float4 payload = s_ray_payload[r];
            // Skip backface rays for irradiance accumulation.
            if (payload.w < 0.0) {
                continue;
            }
            float w = max(dot(texel_dir, s_ray_dir[r]), 0.0);
            if (w > 1e-5 && all(isfinite(payload.rgb))) {
                sum_rad += max(payload.rgb, float3(0.0)) * w;
                sum_w += w;
            }
        }

        // Convert cosine-weighted average radiance to hemispherical irradiance E(n) = PI * avg_L.
        float3 curr_irr = (sum_w > 1e-5) ? (sum_rad / sum_w) * GI_PI : float3(0.0);

        float3 final_irr = curr_irr;
        if (!cold_init && is_valid_handle(pc.irr_prev_tex_handle)) {
            int2 prev_coord = irr_origin + int2(gtid.xy);
            float3 prev_irr = g_textures[NonUniformResourceIndex(pc.irr_prev_tex_handle)].Load(int3(prev_coord, 0)).rgb;
            if (all(isfinite(prev_irr))) {
                float prev_luma = dot(prev_irr, float3(0.2126, 0.7152, 0.0722));
                float curr_luma = dot(curr_irr, float3(0.2126, 0.7152, 0.0722));
                float rel_change = abs(curr_luma - prev_luma) / max(max(prev_luma, curr_luma), 1e-3);
                float h = (rel_change > 0.25) ? min(base_hysteresis, 0.75) : base_hysteresis;
                final_irr = lerp(curr_irr, prev_irr, h);
            }
        }
        s_irr_tile[gtid.y][gtid.x] = float4(max(final_irr, float3(0.0)), 1.0);
    }

    GroupMemoryBarrierWithGroupSync();

    // 3. Write visibility tile (16x16) with exact 1px octahedral border mirroring.
    uint2 vis_src = mirror_oct_border(gtid.xy, DDGI_VISIBILITY_INNER_SIZE);
    float4 vis_val = s_vis_tile[vis_src.y][vis_src.x];
    store_bindless_rw_2d(g_rw_images2d, pc.vis_curr_rw_handle, vis_origin + int2(gtid.xy), vis_val);

    // 4. Write irradiance tile (8x8) with exact 1px octahedral border mirroring.
    if (gtid.x < DDGI_IRRADIANCE_TILE_SIZE && gtid.y < DDGI_IRRADIANCE_TILE_SIZE) {
        uint2 irr_src = mirror_oct_border(gtid.xy, DDGI_IRRADIANCE_INNER_SIZE);
        float4 irr_val = s_irr_tile[irr_src.y][irr_src.x];
        store_bindless_rw_2d(g_rw_images2d, pc.irr_curr_rw_handle, irr_origin + int2(gtid.xy), irr_val);
    }

    // 5. Clear NEWLY_SCROLLED bit once this probe has been freshly initialized.
    if (flat_tid == 0u && newly_scrolled) {
        uint cleared_flags = meta.w & ~DDGI_PROBE_STATE_NEWLY_SCROLLED;
        meta_buf.Store(probe_idx * 16u + 12u, cleared_flags);
    }
}
