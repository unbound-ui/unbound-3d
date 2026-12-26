module decal_cluster;

import unbound.bindless;
import unbound.camera;
import unbound.pbr_extensions;

public static const uint DECAL_CLUSTER_DIM_X = 16u;
public static const uint DECAL_CLUSTER_DIM_Y = 9u;
public static const uint DECAL_CLUSTER_DIM_Z = 24u;
public static const uint DECAL_CLUSTER_COUNT = 3456u;
public static const uint MAX_DECALS_PER_CLUSTER = 32u;
public static const uint MAX_ACTIVE_DECALS = 512u;

public static const uint DECAL_BLEND_ALPHA = 0u;
public static const uint DECAL_BLEND_MULTIPLY = 1u;
public static const uint DECAL_BLEND_NORMAL_ONLY = 2u;
public static const uint DECAL_BLEND_EMISSIVE = 3u;

public static const uint DECAL_FLAG_AFFECT_ALBEDO = 1u << 0u;
public static const uint DECAL_FLAG_AFFECT_NORMAL = 1u << 1u;
public static const uint DECAL_FLAG_AFFECT_ORM = 1u << 2u;
public static const uint DECAL_FLAG_TOON_MODULATE = 1u << 3u;

public struct GpuDecalData {
    public float4 world_to_decal_row0;
    public float4 world_to_decal_row1;
    public float4 world_to_decal_row2;
    public float4 albedo_tint;
    public float4 emissive_strength;
    public uint4 tex_handles;
    public float4 surface_params;
    public uint4 meta;
};

public struct DecalClusterHeader {
    public uint offset;
    public uint count;
};

public struct DecalSurfaceState {
    public float3 albedo;
    public float3 world_normal;
    public float roughness;
    public float metallic;
    public float occlusion;
    public float3 emissive;
    public float3 toon_modulate;
    public float toon_modulate_weight;
};

public DecalSurfaceState make_decal_surface_state(
    float3 albedo,
    float3 world_normal,
    float roughness,
    float metallic,
    float occlusion,
    float3 emissive
) {
    DecalSurfaceState state;
    state.albedo = albedo;
    state.world_normal = pbr_ext_safe_normalize(world_normal, float3(0.0, 1.0, 0.0));
    state.roughness = roughness;
    state.metallic = metallic;
    state.occlusion = occlusion;
    state.emissive = emissive;
    state.toon_modulate = float3(1.0, 1.0, 1.0);
    state.toon_modulate_weight = 0.0;
    return state;
}

public uint compute_decal_cluster_z(
    float linear_view_z,
    float near_plane,
    float far_plane
) {
    float safe_near = max(near_plane, 1e-5);
    float safe_far = max(far_plane, safe_near + 1e-4);
    float clamped_z = clamp(linear_view_z, safe_near, safe_far);
    float log_ratio = log(clamped_z / safe_near) / max(log(safe_far / safe_near), 1e-5);
    float slice_f = floor(saturate(log_ratio) * float(DECAL_CLUSTER_DIM_Z));
    return min(uint(max(slice_f, 0.0)), DECAL_CLUSTER_DIM_Z - 1u);
}

public uint3 compute_decal_cluster_coord(
    float2 uv,
    float linear_view_z,
    float near_plane,
    float far_plane
) {
    float2 clamped_uv = saturate(uv);
    uint cx = min(uint(floor(clamped_uv.x * float(DECAL_CLUSTER_DIM_X))), DECAL_CLUSTER_DIM_X - 1u);
    uint cy = min(uint(floor(clamped_uv.y * float(DECAL_CLUSTER_DIM_Y))), DECAL_CLUSTER_DIM_Y - 1u);
    uint cz = compute_decal_cluster_z(linear_view_z, near_plane, far_plane);
    return uint3(cx, cy, cz);
}

public uint flatten_decal_cluster_coord(uint3 coord) {
    return coord.x
        + coord.y * DECAL_CLUSTER_DIM_X
        + coord.z * (DECAL_CLUSTER_DIM_X * DECAL_CLUSTER_DIM_Y);
}

public uint compute_decal_cluster_index(
    float2 uv,
    float linear_view_z,
    float near_plane,
    float far_plane
) {
    return flatten_decal_cluster_coord(
        compute_decal_cluster_coord(uv, linear_view_z, near_plane, far_plane)
    );
}

public uint compute_decal_cluster_index_from_reverse_z(
    CameraUniform cam,
    float2 uv,
    float reverse_z_depth
) {
    float linear_view_z = linearize_reverse_z_depth(cam, reverse_z_depth);
    return compute_decal_cluster_index(
        uv,
        linear_view_z,
        cam.clip_and_viewport.x,
        cam.clip_and_viewport.y
    );
}

public float3 decal_world_to_local(GpuDecalData decal, float3 world_pos) {
    float4 wp = float4(world_pos, 1.0);
    return float3(
        dot(decal.world_to_decal_row0, wp),
        dot(decal.world_to_decal_row1, wp),
        dot(decal.world_to_decal_row2, wp)
    );
}

public float3 decal_world_up(GpuDecalData decal) {
    return pbr_ext_safe_normalize(decal.world_to_decal_row1.xyz, float3(0.0, 1.0, 0.0));
}

public DecalSurfaceState evaluate_cluster_decals(
    DecalSurfaceState surface,
    float3 world_pos,
    float2 screen_uv,
    float linear_view_z,
    float near_plane,
    float far_plane,
    uint material_flags,
    uint instance_layer_mask_low32,
    StructuredBuffer<GpuDecalData> decals,
    StructuredBuffer<DecalClusterHeader> cluster_headers,
    StructuredBuffer<uint> cluster_indices,
    Texture2D textures[],
    SamplerState samplers[]
) {
    if ((material_flags & MAT_FLAG_RECEIVE_DECALS) == 0u) {
        return surface;
    }

    uint cluster_idx = compute_decal_cluster_index(
        screen_uv,
        linear_view_z,
        near_plane,
        far_plane
    );
    DecalClusterHeader header = cluster_headers[cluster_idx];
    uint decal_count = min(header.count, MAX_DECALS_PER_CLUSTER);
    if (decal_count == 0u) {
        return surface;
    }

    DecalSurfaceState result = surface;
    result.world_normal = pbr_ext_safe_normalize(result.world_normal, float3(0.0, 1.0, 0.0));

    for (uint i = 0u; i < decal_count; ++i) {
        uint decal_idx = cluster_indices[header.offset + i];
        GpuDecalData d = decals[decal_idx];

        if ((instance_layer_mask_low32 & d.meta.x) == 0u) {
            continue;
        }

        float3 local_pos = decal_world_to_local(d, world_pos);
        if (abs(local_pos.x) > 0.5 || abs(local_pos.y) > 0.5 || abs(local_pos.z) > 0.5) {
            continue;
        }

        float3 decal_up = decal_world_up(d);
        float ndotu = dot(result.world_normal, decal_up);
        float fade_cos = d.surface_params.x;
        if (ndotu < fade_cos) {
            continue;
        }

        float angle_fade = 1.0;
        if (fade_cos > -0.999) {
            float fade_end = min(fade_cos + 0.1, 1.0);
            if (fade_end > fade_cos + 1e-5) {
                angle_fade = saturate((ndotu - fade_cos) / (fade_end - fade_cos));
            }
        }

        float2 decal_uv = local_pos.xz + 0.5;
        uint sampler_handle = d.tex_handles.w;
        float4 albedo_sample = sample_bindless_2d_lod(
            textures,
            samplers,
            d.tex_handles.x,
            sampler_handle,
            decal_uv,
            0.0,
            float4(1.0, 1.0, 1.0, 1.0)
        );

        float alpha = saturate(albedo_sample.a * d.albedo_tint.w * angle_fade);
        if (alpha <= 1e-4) {
            continue;
        }

        float3 decal_albedo = albedo_sample.rgb * d.albedo_tint.rgb;
        uint blend_mode = d.meta.y;
        uint flags = d.meta.w;

        bool wants_normal = (blend_mode == DECAL_BLEND_NORMAL_ONLY)
            || ((flags & DECAL_FLAG_AFFECT_NORMAL) != 0u);
        if (wants_normal && blend_mode != DECAL_BLEND_EMISSIVE) {
            float normal_weight = saturate(alpha * d.surface_params.y);
            if (normal_weight > 1e-4) {
                float3 decal_t = pbr_ext_safe_normalize(
                    d.world_to_decal_row0.xyz,
                    float3(1.0, 0.0, 0.0)
                );
                float3 decal_b = pbr_ext_safe_normalize(
                    d.world_to_decal_row2.xyz,
                    float3(0.0, 0.0, 1.0)
                );
                float4 normal_sample = sample_bindless_2d_lod(
                    textures,
                    samplers,
                    d.tex_handles.y,
                    sampler_handle,
                    decal_uv,
                    0.0,
                    float4(0.5, 0.5, 1.0, 1.0)
                );
                float3 n_ts = pbr_ext_safe_normalize(
                    normal_sample.xyz * 2.0 - 1.0,
                    float3(0.0, 0.0, 1.0)
                );
                float3 decal_world_n = pbr_ext_safe_normalize(
                    decal_t * n_ts.x + decal_b * n_ts.y + decal_up * n_ts.z,
                    decal_up
                );
                result.world_normal = pbr_ext_safe_normalize(
                    lerp(result.world_normal, decal_world_n, normal_weight),
                    result.world_normal
                );
            }
        }

        if ((flags & DECAL_FLAG_AFFECT_ORM) != 0u
            && (blend_mode == DECAL_BLEND_ALPHA || blend_mode == DECAL_BLEND_MULTIPLY))
        {
            float4 orm_sample = sample_bindless_2d_lod(
                textures,
                samplers,
                d.tex_handles.z,
                sampler_handle,
                decal_uv,
                0.0,
                float4(1.0, result.roughness, result.metallic, 1.0)
            );
            float target_roughness =
                (d.surface_params.z >= 0.0) ? saturate(d.surface_params.z) : orm_sample.g;
            float target_metallic =
                (d.surface_params.w >= 0.0) ? saturate(d.surface_params.w) : orm_sample.b;
            result.occlusion = lerp(result.occlusion, orm_sample.r, alpha);
            result.roughness = lerp(result.roughness, target_roughness, alpha);
            result.metallic = lerp(result.metallic, target_metallic, alpha);
        }

        if (blend_mode == DECAL_BLEND_ALPHA) {
            if ((flags & DECAL_FLAG_AFFECT_ALBEDO) != 0u) {
                result.albedo = lerp(result.albedo, decal_albedo, alpha);
            }
            if (d.emissive_strength.w > 0.0) {
                result.emissive += d.emissive_strength.rgb * d.emissive_strength.w * alpha;
            }
        } else if (blend_mode == DECAL_BLEND_MULTIPLY) {
            if ((flags & DECAL_FLAG_AFFECT_ALBEDO) != 0u) {
                result.albedo = lerp(result.albedo, result.albedo * decal_albedo, alpha);
            }
        } else if (blend_mode == DECAL_BLEND_EMISSIVE) {
            float strength = max(d.emissive_strength.w, 0.0);
            result.emissive += d.emissive_strength.rgb * strength * albedo_sample.rgb * alpha;
        }

        if ((flags & DECAL_FLAG_TOON_MODULATE) != 0u) {
            result.toon_modulate = lerp(result.toon_modulate, decal_albedo, alpha);
            result.toon_modulate_weight = saturate(
                result.toon_modulate_weight + alpha * (1.0 - result.toon_modulate_weight)
            );
        }
    }

    return result;
}
