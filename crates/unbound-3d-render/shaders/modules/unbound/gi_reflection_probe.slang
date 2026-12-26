// Style-neutral reflection probe module (`unbound.gi_reflection_probe`).
//
// Provides a 96-byte std430-aligned `GpuReflectionProbe` layout (immune to
// `-matrix-layout-column-major`), zero-division-safe OBB box projection,
// smooth interior edge fade, Top-2 priority-ordered probe selection, and
// energy-conserving fallback to the global sky IBL.
//
// All functions are Compute-friendly (zero implicit derivatives) and take
// bindless descriptor arrays explicitly without hardcoding descriptor sets.

module gi_reflection_probe;

import unbound.bindless;

/// Probe is active and eligible for evaluation.
public static const uint PROBE_FLAG_ENABLED        = 1u << 0;
/// Apply OBB box-projection parallax correction to the reflection vector.
public static const uint PROBE_FLAG_BOX_PROJECTION = 1u << 1;
/// Probe has infinite spatial extent (weight = 1.0 everywhere, no box projection).
public static const uint PROBE_FLAG_INFINITE       = 1u << 2;

/// 96-byte reflection probe record (6 x float4, std430-aligned, matches Rust `GpuReflectionProbe`).
///
/// The rigid world-to-local inverse transform is stored as three explicit `float4`
/// rows (`inv_row0..2`) so that the binary layout is completely independent of
/// compiler matrix-order flags (`-matrix-layout-column-major`). Non-uniform box
/// dimensions are stored separately in `half_extents_blend.xyz`, keeping the upper
/// 3x3 rows strictly orthonormal (`R^T`).
public struct GpuReflectionProbe {
    /// Row 0 of rigid world-to-local inverse transform: xyz = R^T[0], w = t_inv.x.
    public float4 inv_row0;
    /// Row 1 of rigid world-to-local inverse transform: xyz = R^T[1], w = t_inv.y.
    public float4 inv_row1;
    /// Row 2 of rigid world-to-local inverse transform: xyz = R^T[2], w = t_inv.z.
    public float4 inv_row2;
    /// Local-space OBB half-extents (xyz, meters > 0) and interior fade distance (w, meters >= 0).
    public float4 half_extents_blend;
    /// x = intensity (>= 0), y = max_lod (>= 0), z = reserved (0.0), w = reserved (0.0).
    public float4 intensity_lod;
    /// Bindless `TextureCube[]` slot index (`binding = 4`), or `INVALID_BINDLESS_HANDLE`.
    public uint cubemap_index;
    /// Bindless `SamplerState[]` slot index (`binding = 1`), or `INVALID_BINDLESS_HANDLE`.
    public uint sampler_index;
    /// Blending priority (higher wins; ties broken by higher spatial weight).
    public int priority;
    /// Bitmask of `PROBE_FLAG_*` values.
    public uint flags;
};

/// Single candidate probe selected for a shading point.
public struct ProbeCandidate {
    public int index;
    public int priority;
    public float weight;
};

/// Top-2 reflection probe selection for a shading point.
public struct ProbeSelection {
    public ProbeCandidate first;
    public ProbeCandidate second;
    public float total_weight;
};

/// Evaluated local probe radiance, combined final IBL radiance, and total probe blend factor.
///
/// Exposes `(probe_ibl, w_probe)` separately so downstream SSR passes can composite
/// `lerp(lerp(sky_ibl, probe_ibl, w_probe), ssr_radiance, w_ssr)` cleanly.
public struct ProbeEvalResult {
    public float3 probe_ibl;
    public float3 final_ibl;
    public float w_probe;
};

/// Transforms a world-space position into the probe's rigid local space.
float3 transform_world_pos_to_probe_local(GpuReflectionProbe p, float3 world_pos) {
    return float3(
        dot(p.inv_row0.xyz, world_pos) + p.inv_row0.w,
        dot(p.inv_row1.xyz, world_pos) + p.inv_row1.w,
        dot(p.inv_row2.xyz, world_pos) + p.inv_row2.w
    );
}

/// Rotates a world-space direction vector into the probe's rigid local space (`R^T * v`).
float3 rotate_world_dir_to_probe_local(GpuReflectionProbe p, float3 world_dir) {
    return float3(
        dot(p.inv_row0.xyz, world_dir),
        dot(p.inv_row1.xyz, world_dir),
        dot(p.inv_row2.xyz, world_dir)
    );
}

/// Rotates a probe-local direction vector back to world space (`(R^T)^T * v = R * v`).
float3 rotate_probe_local_dir_to_world(GpuReflectionProbe p, float3 local_dir) {
    return p.inv_row0.xyz * local_dir.x
        + p.inv_row1.xyz * local_dir.y
        + p.inv_row2.xyz * local_dir.z;
}

/// Safely normalizes a 3D vector, returning `+Y` on near-zero length.
float3 safe_normalize_dir(float3 v) {
    float len_sq = dot(v, v);
    if (len_sq <= 1e-12 || !isfinite(len_sq)) {
        return float3(0.0, 1.0, 0.0);
    }
    return v * rsqrt(len_sq);
}

/// Evaluates the smooth spatial blend weight of `p` at `world_pos` in `[0, 1]`.
///
/// Returns `0.0` when disabled, missing valid cubemap/sampler handles, degenerate
/// half-extents, or outside the OBB. Returns `1.0` everywhere for `PROBE_FLAG_INFINITE`.
public float eval_probe_weight(GpuReflectionProbe p, float3 world_pos) {
    if ((p.flags & PROBE_FLAG_ENABLED) == 0u) {
        return 0.0;
    }
    if (!is_valid_handle(p.cubemap_index) || !is_valid_handle(p.sampler_index)) {
        return 0.0;
    }
    if ((p.flags & PROBE_FLAG_INFINITE) != 0u) {
        return 1.0;
    }

    float3 h = p.half_extents_blend.xyz;
    if (h.x <= 1e-5 || h.y <= 1e-5 || h.z <= 1e-5) {
        return 0.0;
    }

    float3 p_local = transform_world_pos_to_probe_local(p, world_pos);
    float3 margin = h - abs(p_local);
    float d_edge = min(margin.x, min(margin.y, margin.z));
    if (d_edge <= 0.0) {
        return 0.0;
    }

    float blend_dist = p.half_extents_blend.w;
    if (blend_dist <= 1e-5) {
        return 1.0;
    }

    float t = saturate(d_edge / blend_dist);
    return t * t * (3.0 - 2.0 * t);
}

/// Computes the OBB box-projected world-space reflection direction for `p`.
///
/// Guards against parallel-axis division by zero (`|d_L.a| < 1e-6` uses `1e30`
/// instead of IEEE `Inf`), out-of-box or backward rays (`t_far <= 0`), degenerate
/// half-extents, and zero-length hit vectors by falling back to normalized `world_R`.
public float3 project_reflection_dir_obb(GpuReflectionProbe p, float3 world_pos, float3 world_R) {
    float3 r_norm = safe_normalize_dir(world_R);

    if ((p.flags & PROBE_FLAG_BOX_PROJECTION) == 0u || (p.flags & PROBE_FLAG_INFINITE) != 0u) {
        return r_norm;
    }

    float3 h = p.half_extents_blend.xyz;
    if (h.x <= 1e-5 || h.y <= 1e-5 || h.z <= 1e-5) {
        return r_norm;
    }

    float3 p_local = transform_world_pos_to_probe_local(p, world_pos);
    float3 d_local = rotate_world_dir_to_probe_local(p, r_norm);

    float tx_max = 1e30;
    if (abs(d_local.x) >= 1e-6) {
        float t1 = (h.x - p_local.x) / d_local.x;
        float t2 = (-h.x - p_local.x) / d_local.x;
        tx_max = max(t1, t2);
    }

    float ty_max = 1e30;
    if (abs(d_local.y) >= 1e-6) {
        float t1 = (h.y - p_local.y) / d_local.y;
        float t2 = (-h.y - p_local.y) / d_local.y;
        ty_max = max(t1, t2);
    }

    float tz_max = 1e30;
    if (abs(d_local.z) >= 1e-6) {
        float t1 = (h.z - p_local.z) / d_local.z;
        float t2 = (-h.z - p_local.z) / d_local.z;
        tz_max = max(t1, t2);
    }

    float t_far = min(tx_max, min(ty_max, tz_max));
    if (t_far <= 0.0 || t_far >= 1e29 || !isfinite(t_far)) {
        return r_norm;
    }

    float3 q_local = p_local + d_local * t_far;
    float q_len_sq = dot(q_local, q_local);
    if (q_len_sq < 1e-12 || !isfinite(q_len_sq)) {
        return r_norm;
    }

    float3 world_dir = rotate_probe_local_dir_to_world(p, q_local);
    return safe_normalize_dir(world_dir);
}

/// Returns true if candidate `a` outranks `b` under `(priority DESC, weight DESC)`.
bool candidate_outranks(ProbeCandidate a, ProbeCandidate b) {
    if (b.index < 0) {
        return true;
    }
    if (a.priority != b.priority) {
        return a.priority > b.priority;
    }
    return a.weight > b.weight;
}

/// Selects up to Top-2 active reflection probes covering `world_pos` ordered by
/// `(priority DESC, weight DESC)`.
public ProbeSelection select_top2_probes(
    StructuredBuffer<GpuReflectionProbe> probes,
    uint probe_count,
    float3 world_pos
) {
    ProbeCandidate first;
    first.index = -1;
    first.priority = -2147483647 - 1;
    first.weight = 0.0;

    ProbeCandidate second = first;

    for (uint i = 0u; i < probe_count; ++i) {
        GpuReflectionProbe p = probes[i];
        float w = eval_probe_weight(p, world_pos);
        if (w <= 1e-5) {
            continue;
        }

        ProbeCandidate cand;
        cand.index = int(i);
        cand.priority = p.priority;
        cand.weight = w;

        if (candidate_outranks(cand, first)) {
            second = first;
            first = cand;
        } else if (candidate_outranks(cand, second)) {
            second = cand;
        }
    }

    ProbeSelection sel;
    sel.first = first;
    sel.second = second;
    sel.total_weight = first.weight + second.weight;
    return sel;
}

/// Samples a single probe's prefiltered cubemap at `roughness` with OBB box projection.
public float3 sample_probe_prefiltered(
    TextureCube cubemaps[],
    SamplerState samplers[],
    GpuReflectionProbe p,
    float3 world_pos,
    float3 world_R,
    float roughness
) {
    float3 dir = project_reflection_dir_obb(p, world_pos, world_R);
    float max_lod = max(p.intensity_lod.y, 0.0);
    float lod = saturate(roughness) * max_lod;
    float4 sampled = sample_bindless_cube_lod(
        cubemaps,
        samplers,
        p.cubemap_index,
        p.sampler_index,
        dir,
        lod,
        float4(0.0, 0.0, 0.0, 0.0)
    );
    float intensity = max(p.intensity_lod.x, 0.0);
    return max(sampled.rgb, float3(0.0)) * intensity;
}

/// Evaluates Top-2 selected probes with priority-ordered Porter-Duff compositing
/// and energy-conserving fallback to `sky_ibl`.
public ProbeEvalResult eval_reflection_probes_and_fallback(
    TextureCube cubemaps[],
    SamplerState samplers[],
    StructuredBuffer<GpuReflectionProbe> probes,
    ProbeSelection sel,
    float3 world_pos,
    float3 world_R,
    float roughness,
    float3 sky_ibl
) {
    ProbeEvalResult res;
    res.probe_ibl = float3(0.0);
    res.final_ibl = sky_ibl;
    res.w_probe = 0.0;

    if (sel.first.index < 0 || sel.total_weight <= 1e-6) {
        return res;
    }

    float w0_eff = saturate(sel.first.weight);
    float3 l0 = sample_probe_prefiltered(
        cubemaps,
        samplers,
        probes[uint(sel.first.index)],
        world_pos,
        world_R,
        roughness
    );

    float w1_eff = 0.0;
    float3 l1 = float3(0.0);
    if (sel.second.index >= 0 && sel.second.weight > 1e-5) {
        w1_eff = saturate(sel.second.weight) * (1.0 - w0_eff);
        if (w1_eff > 1e-6) {
            l1 = sample_probe_prefiltered(
                cubemaps,
                samplers,
                probes[uint(sel.second.index)],
                world_pos,
                world_R,
                roughness
            );
        }
    }

    float w_probe = saturate(w0_eff + w1_eff);
    float3 probe_ibl = (w_probe > 1e-6) ? ((w0_eff * l0 + w1_eff * l1) / w_probe) : float3(0.0);

    res.probe_ibl = probe_ibl;
    res.w_probe = w_probe;
    res.final_ibl = lerp(sky_ibl, probe_ibl, w_probe);
    return res;
}
