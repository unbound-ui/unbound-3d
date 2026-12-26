// Style-neutral SH9 Light Probe 3D Uniform Grid volume sampling module (`unbound.gi_sh9_volume`).
//
// Builds directly on the canonical 112-byte `GpuSh9Probe` ABI defined in `unbound.gi`,
// keeping all functions pure and descriptor-layout agnostic so PBR, Toon, and custom
// `RenderStrategy` shaders can share the same indirect diffuse GI sampling contract.

module gi_sh9_volume;

import unbound.gi;

/// Volume flag bit 0: volume is active and participates in sampling.
public static const uint SH9_VOLUME_FLAG_ENABLED = 1u << 0u;

/// Volume flag bit 1: smoothly fall back to global sky SH9 outside or near volume edges.
public static const uint SH9_VOLUME_FLAG_WRAP_FALLBACK_SKY = 1u << 1u;

/// Surface shading flag bit 3 matching `unbound.toon_shading::SURFACE_FLAG_RECEIVE_IBL`.
public static const uint SH9_SURFACE_FLAG_RECEIVE_IBL = 1u << 3u;

/// 64-byte SH9 3D Uniform Grid probe volume descriptor (100% byte-aligned with Rust `GpuSh9VolumeDesc`).
public struct GpuSh9VolumeDesc {
    public float3 aabb_min;
    public float blend_distance;
    public float3 inv_cell_size;
    public int priority;
    public uint3 grid_dims;
    public uint probe_offset;
    public uint probe_buffer_handle;
    public uint flags;
    public uint2 reserved;
};

/// Returns a zero-initialized SH9 probe with `validity = 0.0`.
public GpuSh9Probe sh9_probe_zero() {
    GpuSh9Probe p;
    p.r_l0_l1 = float4(0.0);
    p.r_l2_a = float4(0.0);
    p.g_l0_l1 = float4(0.0);
    p.g_l2_a = float4(0.0);
    p.b_l0_l1 = float4(0.0);
    p.b_l2_a = float4(0.0);
    p.rgb_l2_8_validity = float4(0.0);
    return p;
}

/// Scales all SH9 coefficients (preserving validity scaled by `s`).
public GpuSh9Probe sh9_probe_scale(GpuSh9Probe p, float s) {
    GpuSh9Probe out_p;
    out_p.r_l0_l1 = p.r_l0_l1 * s;
    out_p.r_l2_a = p.r_l2_a * s;
    out_p.g_l0_l1 = p.g_l0_l1 * s;
    out_p.g_l2_a = p.g_l2_a * s;
    out_p.b_l0_l1 = p.b_l0_l1 * s;
    out_p.b_l2_a = p.b_l2_a * s;
    out_p.rgb_l2_8_validity = p.rgb_l2_8_validity * s;
    return out_p;
}

/// Component-wise sum of two SH9 probes.
public GpuSh9Probe sh9_probe_add(GpuSh9Probe a, GpuSh9Probe b) {
    GpuSh9Probe out_p;
    out_p.r_l0_l1 = a.r_l0_l1 + b.r_l0_l1;
    out_p.r_l2_a = a.r_l2_a + b.r_l2_a;
    out_p.g_l0_l1 = a.g_l0_l1 + b.g_l0_l1;
    out_p.g_l2_a = a.g_l2_a + b.g_l2_a;
    out_p.b_l0_l1 = a.b_l0_l1 + b.b_l0_l1;
    out_p.b_l2_a = a.b_l2_a + b.b_l2_a;
    out_p.rgb_l2_8_validity = a.rgb_l2_8_validity + b.rgb_l2_8_validity;
    return out_p;
}

/// Linearly interpolates between two SH9 probes with factor `t` clamped to `[0.0, 1.0]`.
public GpuSh9Probe sh9_probe_lerp(GpuSh9Probe a, GpuSh9Probe b, float t) {
    float k = saturate(t);
    GpuSh9Probe out_p;
    out_p.r_l0_l1 = lerp(a.r_l0_l1, b.r_l0_l1, k);
    out_p.r_l2_a = lerp(a.r_l2_a, b.r_l2_a, k);
    out_p.g_l0_l1 = lerp(a.g_l0_l1, b.g_l0_l1, k);
    out_p.g_l2_a = lerp(a.g_l2_a, b.g_l2_a, k);
    out_p.b_l0_l1 = lerp(a.b_l0_l1, b.b_l0_l1, k);
    out_p.b_l2_a = lerp(a.b_l2_a, b.b_l2_a, k);
    out_p.rgb_l2_8_validity = lerp(a.rgb_l2_8_validity, b.rgb_l2_8_validity, k);
    return out_p;
}

/// Extracts dominant indirect light direction from L1 luminance dipole with explicit fallback.
public float3 eval_sh9_dominant_direction_with_fallback(GpuSh9Probe probe, float3 fallback_dir) {
    float3 luma_w = float3(0.2126, 0.7152, 0.0722);
    float dy = dot(float3(probe.r_l0_l1.y, probe.g_l0_l1.y, probe.b_l0_l1.y), luma_w);
    float dz = dot(float3(probe.r_l0_l1.z, probe.g_l0_l1.z, probe.b_l0_l1.z), luma_w);
    float dx = dot(float3(probe.r_l0_l1.w, probe.g_l0_l1.w, probe.b_l0_l1.w), luma_w);
    float3 dir = float3(dx, dy, dz);
    float len_sq = dot(dir, dir);
    if (len_sq < 1e-8) {
        float fb_sq = dot(fallback_dir, fallback_dir);
        return (fb_sq > 1e-12) ? (fallback_dir * rsqrt(fb_sq)) : float3(0.0, 1.0, 0.0);
    }
    return dir * rsqrt(len_sq);
}

/// Extracts dominant indirect direction and bounce radiance color for stylized Toon shading.
public void eval_sh9_dominant_direction_and_color(
    GpuSh9Probe probe,
    float3 fallback_dir,
    out float3 dir_ws,
    out float3 color
) {
    dir_ws = eval_sh9_dominant_direction_with_fallback(probe, fallback_dir);
    color = max(eval_sh9_irradiance(probe, dir_ws) / GI_PI, float3(0.0));
}

/// Evaluates Toon-safe ambient radiance from an SH9 probe, gated by `SURFACE_FLAG_RECEIVE_IBL`.
///
/// When `SURFACE_FLAG_RECEIVE_IBL` is set, returns the isotropic L0 radiance (`E_0 / pi`)
/// so cel bands and face shading remain free of high-frequency ringing blotches.
/// When cleared, returns `fallback_ambient` unchanged.
public float3 eval_toon_sh9_ambient(
    GpuSh9Probe probe,
    uint shading_flags,
    float3 fallback_ambient
) {
    if ((shading_flags & SH9_SURFACE_FLAG_RECEIVE_IBL) == 0u) {
        return fallback_ambient;
    }
    return eval_sh9_ambient_l0(probe);
}

/// Computes the smooth `[0.0, 1.0]` inclusion and edge-fade weight of `world_pos` inside a volume AABB.
public float sh9_volume_edge_weight(GpuSh9VolumeDesc desc, float3 world_pos) {
    if ((desc.flags & SH9_VOLUME_FLAG_ENABLED) == 0u) {
        return 0.0;
    }
    if (desc.grid_dims.x == 0u || desc.grid_dims.y == 0u || desc.grid_dims.z == 0u) {
        return 0.0;
    }

    float min_dist = 1e30;
    bool has_bounded_axis = false;

    if (desc.grid_dims.x > 1u && desc.inv_cell_size.x > 1e-8) {
        float extent_x = float(desc.grid_dims.x - 1u) / desc.inv_cell_size.x;
        float rel_x = world_pos.x - desc.aabb_min.x;
        min_dist = min(min_dist, min(rel_x, extent_x - rel_x));
        has_bounded_axis = true;
    }
    if (desc.grid_dims.y > 1u && desc.inv_cell_size.y > 1e-8) {
        float extent_y = float(desc.grid_dims.y - 1u) / desc.inv_cell_size.y;
        float rel_y = world_pos.y - desc.aabb_min.y;
        min_dist = min(min_dist, min(rel_y, extent_y - rel_y));
        has_bounded_axis = true;
    }
    if (desc.grid_dims.z > 1u && desc.inv_cell_size.z > 1e-8) {
        float extent_z = float(desc.grid_dims.z - 1u) / desc.inv_cell_size.z;
        float rel_z = world_pos.z - desc.aabb_min.z;
        min_dist = min(min_dist, min(rel_z, extent_z - rel_z));
        has_bounded_axis = true;
    }

    if (!has_bounded_axis) {
        return 1.0;
    }
    if (min_dist < 0.0) {
        return 0.0;
    }
    if (desc.blend_distance <= 1e-6) {
        return 1.0;
    }
    return saturate(min_dist / desc.blend_distance);
}

/// Samples a 3D Uniform Grid SH9 Light Probe volume in O(1) time with 8-corner trilinear
/// interpolation, validity masking, backface anti-leak weighting, and zero-weight fallback.
public GpuSh9Probe sample_sh9_volume(
    GpuSh9VolumeDesc desc,
    StructuredBuffer<GpuSh9Probe> probes,
    float3 world_pos,
    float3 world_normal,
    GpuSh9Probe sky_fallback
) {
    float edge_w = sh9_volume_edge_weight(desc, world_pos);
    if (edge_w <= 1e-6) {
        return sky_fallback;
    }

    float n_len_sq = dot(world_normal, world_normal);
    float3 n = (n_len_sq > 1e-12) ? (world_normal * rsqrt(n_len_sq)) : float3(0.0, 1.0, 0.0);

    uint3 max_u = desc.grid_dims - uint3(1u, 1u, 1u);
    float3 max_coord = float3(max_u);
    float3 grid_pos = clamp((world_pos - desc.aabb_min) * desc.inv_cell_size, float3(0.0), max_coord);
    uint3 idx0 = min(uint3(floor(grid_pos)), max_u);
    uint3 idx1 = min(idx0 + uint3(1u, 1u, 1u), max_u);
    float3 frac = saturate(grid_pos - float3(idx0));

    float3 cell_size = float3(
        (desc.inv_cell_size.x > 1e-8) ? (1.0 / desc.inv_cell_size.x) : 0.0,
        (desc.inv_cell_size.y > 1e-8) ? (1.0 / desc.inv_cell_size.y) : 0.0,
        (desc.inv_cell_size.z > 1e-8) ? (1.0 / desc.inv_cell_size.z) : 0.0
    );

    uint nx = desc.grid_dims.x;
    uint nxy = desc.grid_dims.x * desc.grid_dims.y;

    GpuSh9Probe accum = sh9_probe_zero();
    float total_weight = 0.0;
    bool found_valid = false;
    float nearest_dist_sq = 1e30;
    GpuSh9Probe nearest_valid = sky_fallback;

    for (uint dz = 0u; dz < 2u; ++dz) {
        uint cz = (dz == 0u) ? idx0.z : idx1.z;
        float wz = (dz == 0u) ? (1.0 - frac.z) : frac.z;
        for (uint dy = 0u; dy < 2u; ++dy) {
            uint cy = (dy == 0u) ? idx0.y : idx1.y;
            float wy = (dy == 0u) ? (1.0 - frac.y) : frac.y;
            for (uint dx = 0u; dx < 2u; ++dx) {
                uint cx = (dx == 0u) ? idx0.x : idx1.x;
                float wx = (dx == 0u) ? (1.0 - frac.x) : frac.x;

                uint flat = desc.probe_offset + cx + cy * nx + cz * nxy;
                GpuSh9Probe p = probes[flat];
                float validity = saturate(p.rgb_l2_8_validity.w);
                if (validity <= 1e-5) {
                    continue;
                }

                float3 probe_pos = desc.aabb_min + float3(float(cx), float(cy), float(cz)) * cell_size;
                float3 to_probe = probe_pos - world_pos;
                float dist_sq = dot(to_probe, to_probe);

                if (!found_valid || dist_sq < nearest_dist_sq) {
                    found_valid = true;
                    nearest_dist_sq = dist_sq;
                    nearest_valid = p;
                }

                float backface_w = 1.0;
                if (dist_sq >= 1e-6) {
                    float3 dir_to_probe = to_probe * rsqrt(dist_sq);
                    float wrap = max(0.0, (dot(n, dir_to_probe) + 1.0) * 0.5);
                    backface_w = wrap * wrap;
                }

                float trilinear_w = wx * wy * wz;
                float w = trilinear_w * validity * backface_w;
                if (w > 0.0) {
                    accum = sh9_probe_add(accum, sh9_probe_scale(p, w));
                    total_weight += w;
                }
            }
        }
    }

    GpuSh9Probe resolved;
    if (total_weight > 1e-5) {
        resolved = sh9_probe_scale(accum, 1.0 / total_weight);
        resolved.rgb_l2_8_validity.w = 1.0;
    } else if (found_valid) {
        resolved = nearest_valid;
        resolved.rgb_l2_8_validity.w = 1.0;
    } else {
        return sky_fallback;
    }

    if (edge_w < 1.0 - 1e-5) {
        return sh9_probe_lerp(sky_fallback, resolved, edge_w);
    }
    return resolved;
}
