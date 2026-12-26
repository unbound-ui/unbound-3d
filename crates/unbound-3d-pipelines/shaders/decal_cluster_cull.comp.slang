import unbound.camera;
import unbound.decal_cluster;

struct DecalClusterCullPushConstants {
    float4x4 inv_view_proj;
    uint decal_buffer_handle;
    uint cluster_header_buffer_handle;
    uint cluster_index_buffer_handle;
    uint decal_count;
    float near_plane;
    float far_plane;
    uint cluster_dim_x;
    uint cluster_dim_y;
    uint cluster_dim_z;
    uint max_decals_per_cluster;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
ConstantBuffer<DecalClusterCullPushConstants> pc;

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

float linear_view_z_to_reverse_z(float linear_z, float near_plane, float far_plane) {
    float safe_near = max(near_plane, 1e-5);
    float safe_far = max(far_plane, safe_near + 1e-4);
    float clamped_z = clamp(linear_z, safe_near, safe_far);
    return ((safe_near * safe_far) / clamped_z - safe_near) / (safe_far - safe_near);
}

float3 unproject_ndc_to_world(float4x4 inv_view_proj, float2 ndc_xy, float ndc_z) {
    float4 world = mul(inv_view_proj, float4(ndc_xy, ndc_z, 1.0));
    float safe_w = max(abs(world.w), 1e-6) * (world.w < 0.0 ? -1.0 : 1.0);
    return world.xyz / safe_w;
}

float4 load_float4_raw(RWByteAddressBuffer buf, uint byte_offset) {
    return asfloat(buf.Load4(byte_offset));
}

[shader("compute")]
[numthreads(4, 4, 4)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= pc.cluster_dim_x || gid.y >= pc.cluster_dim_y || gid.z >= pc.cluster_dim_z) {
        return;
    }

    uint cluster_idx = gid.x
        + gid.y * pc.cluster_dim_x
        + gid.z * (pc.cluster_dim_x * pc.cluster_dim_y);
    uint max_per_cluster = min(pc.max_decals_per_cluster, MAX_DECALS_PER_CLUSTER);
    uint base_offset = cluster_idx * max_per_cluster;

    float safe_near = max(pc.near_plane, 1e-5);
    float safe_far = max(pc.far_plane, safe_near + 1e-4);

    float u0 = float(gid.x) / float(pc.cluster_dim_x);
    float u1 = float(gid.x + 1u) / float(pc.cluster_dim_x);
    float v0 = float(gid.y) / float(pc.cluster_dim_y);
    float v1 = float(gid.y + 1u) / float(pc.cluster_dim_y);

    float ndc_x0 = uv_to_ndc(float2(u0, 0.0)).x;
    float ndc_x1 = uv_to_ndc(float2(u1, 0.0)).x;
    float ndc_y0 = uv_to_ndc(float2(0.0, v0)).y;
    float ndc_y1 = uv_to_ndc(float2(0.0, v1)).y;

    float t0 = float(gid.z) / float(pc.cluster_dim_z);
    float t1 = float(gid.z + 1u) / float(pc.cluster_dim_z);
    float z0 = safe_near * pow(safe_far / safe_near, t0);
    float z1 = safe_near * pow(safe_far / safe_near, t1);
    float ndc_z0 = linear_view_z_to_reverse_z(z0, safe_near, safe_far);
    float ndc_z1 = linear_view_z_to_reverse_z(z1, safe_near, safe_far);

    float3 corners[8];
    corners[0] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x0, ndc_y0), ndc_z0);
    corners[1] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x1, ndc_y0), ndc_z0);
    corners[2] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x0, ndc_y1), ndc_z0);
    corners[3] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x1, ndc_y1), ndc_z0);
    corners[4] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x0, ndc_y0), ndc_z1);
    corners[5] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x1, ndc_y0), ndc_z1);
    corners[6] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x0, ndc_y1), ndc_z1);
    corners[7] = unproject_ndc_to_world(pc.inv_view_proj, float2(ndc_x1, ndc_y1), ndc_z1);

    uint local_indices[MAX_DECALS_PER_CLUSTER];
    uint local_priorities[MAX_DECALS_PER_CLUSTER];
    for (uint init_k = 0u; init_k < MAX_DECALS_PER_CLUSTER; ++init_k) {
        local_indices[init_k] = 0u;
        local_priorities[init_k] = 0xFFFFFFFFu;
    }
    uint local_count = 0u;

    uint active_count = min(pc.decal_count, MAX_ACTIVE_DECALS);
    RWByteAddressBuffer decal_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.decal_buffer_handle)];
    RWByteAddressBuffer header_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.cluster_header_buffer_handle)];
    RWByteAddressBuffer index_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.cluster_index_buffer_handle)];

    for (uint i = 0u; i < active_count; ++i) {
        uint decal_byte_base = i * 128u;
        float4 row0 = load_float4_raw(decal_buf, decal_byte_base + 0u);
        float4 row1 = load_float4_raw(decal_buf, decal_byte_base + 16u);
        float4 row2 = load_float4_raw(decal_buf, decal_byte_base + 32u);

        float3 local_min = float3(1e30, 1e30, 1e30);
        float3 local_max = float3(-1e30, -1e30, -1e30);
        for (uint c = 0u; c < 8u; ++c) {
            float4 wp = float4(corners[c], 1.0);
            float3 lp = float3(dot(row0, wp), dot(row1, wp), dot(row2, wp));
            local_min = min(local_min, lp);
            local_max = max(local_max, lp);
        }

        bool separated = (local_max.x < -0.5) || (local_min.x > 0.5)
            || (local_max.y < -0.5) || (local_min.y > 0.5)
            || (local_max.z < -0.5) || (local_min.z > 0.5);
        if (separated) {
            continue;
        }

        uint priority = decal_buf.Load(decal_byte_base + 120u);

        if (max_per_cluster == 0u) {
            continue;
        }

        if (local_count < max_per_cluster) {
            uint pos = local_count;
            while (pos > 0u && local_priorities[pos - 1u] > priority) {
                local_priorities[pos] = local_priorities[pos - 1u];
                local_indices[pos] = local_indices[pos - 1u];
                pos -= 1u;
            }
            local_priorities[pos] = priority;
            local_indices[pos] = i;
            local_count += 1u;
        } else if (priority < local_priorities[max_per_cluster - 1u]) {
            uint pos = max_per_cluster - 1u;
            while (pos > 0u && local_priorities[pos - 1u] > priority) {
                local_priorities[pos] = local_priorities[pos - 1u];
                local_indices[pos] = local_indices[pos - 1u];
                pos -= 1u;
            }
            local_priorities[pos] = priority;
            local_indices[pos] = i;
        }
    }

    header_buf.Store2(cluster_idx * 8u, uint2(base_offset, local_count));
    for (uint k = 0u; k < local_count; ++k) {
        index_buf.Store((base_offset + k) * 4u, local_indices[k]);
    }
}
