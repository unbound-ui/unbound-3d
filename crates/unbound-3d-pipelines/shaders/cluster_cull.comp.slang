import unbound.bindless;

static const uint CLUSTER_TASK_FLAG_DISABLE_BACKFACE_CULL = 1u << 0u;

struct ClusterCullPushConstants {
    uint params_buf_handle;
    uint meshlets_buf_handle;
    uint bounds_buf_handle;
    uint tasks_buf_handle;
    uint instance_data_buf_handle;
    uint indirect_cmds_buf_handle;
    uint counters_buf_handle;
    uint visible_clusters_buf_handle;
};

[[vk::push_constant]]
ConstantBuffer<ClusterCullPushConstants> pc;

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatch_thread_id : SV_DispatchThreadID) {
    if (!is_valid_handle(pc.params_buf_handle)
        || !is_valid_handle(pc.meshlets_buf_handle)
        || !is_valid_handle(pc.bounds_buf_handle)
        || !is_valid_handle(pc.tasks_buf_handle)
        || !is_valid_handle(pc.instance_data_buf_handle)
        || !is_valid_handle(pc.indirect_cmds_buf_handle)
        || !is_valid_handle(pc.counters_buf_handle)
        || !is_valid_handle(pc.visible_clusters_buf_handle))
    {
        return;
    }

    RWByteAddressBuffer params_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.params_buf_handle)];
    uint4 counts = params_buf.Load4(112u);
    uint task_count = counts.x;
    uint max_draw_commands = counts.y;
    uint enable_frustum_cull = counts.z;
    uint enable_backface_cull = counts.w;

    uint task_idx = dispatch_thread_id.x;
    if (task_idx >= task_count) {
        return;
    }

    uint4 offsets = params_buf.Load4(128u);
    int meshlet_vertex_offset = asint(offsets.x);
    uint meshlet_index_offset = offsets.y;

    RWByteAddressBuffer tasks_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.tasks_buf_handle)];
    uint4 task = tasks_buf.Load4(task_idx * 16u);
    uint instance_id = task.x;
    uint cluster_id = task.y;
    uint material_slot = task.z;
    uint task_flags = task.w;

    RWByteAddressBuffer meshlets_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.meshlets_buf_handle)];
    uint4 desc = meshlets_buf.Load4(cluster_id * 16u);
    uint triangle_offset = desc.y;
    uint triangle_count = desc.w;
    if (triangle_count == 0u) {
        return;
    }

    RWByteAddressBuffer bounds_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.bounds_buf_handle)];
    uint bounds_base = cluster_id * 32u;
    float4 sphere = asfloat(bounds_buf.Load4(bounds_base + 0u));
    float4 cone = asfloat(bounds_buf.Load4(bounds_base + 16u));

    RWByteAddressBuffer inst_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.instance_data_buf_handle)];
    uint inst_base = instance_id * 96u;
    float4 m0 = asfloat(inst_buf.Load4(inst_base + 0u));
    float4 m1 = asfloat(inst_buf.Load4(inst_base + 16u));
    float4 m2 = asfloat(inst_buf.Load4(inst_base + 32u));
    float4 m3 = asfloat(inst_buf.Load4(inst_base + 48u));

    float3 world_center = (m0 * sphere.x + m1 * sphere.y + m2 * sphere.z + m3).xyz;
    float sx = length(m0.xyz);
    float sy = length(m1.xyz);
    float sz = length(m2.xyz);
    float max_scale = max(sx, max(sy, sz));
    float world_radius = sphere.w * max_scale;

    RWByteAddressBuffer counters_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.counters_buf_handle)];

    if (enable_frustum_cull != 0u) {
        for (uint p = 0u; p < 6u; p++) {
            float4 plane = asfloat(params_buf.Load4(p * 16u));
            float plane_len_sq = dot(plane.xyz, plane.xyz);
            if (plane_len_sq > 1e-12) {
                float dist = dot(plane.xyz, world_center) + plane.w;
                if (dist < -world_radius) {
                    uint prev;
                    counters_buf.InterlockedAdd(4u, 1u, prev);
                    return;
                }
            }
        }
    }

    if (enable_backface_cull != 0u && (task_flags & CLUSTER_TASK_FLAG_DISABLE_BACKFACE_CULL) == 0u) {
        float cone_cutoff = cone.w;
        float axis_len_sq = dot(cone.xyz, cone.xyz);
        if (cone_cutoff < 1.0 && axis_len_sq > 1e-12) {
            float3 c0 = m0.xyz;
            float3 c1 = m1.xyz;
            float3 c2 = m2.xyz;
            float3 n0 = cross(c1, c2);
            float3 n1 = cross(c2, c0);
            float3 n2 = cross(c0, c1);
            float det_sign = (dot(c0, n0) < 0.0) ? -1.0 : 1.0;
            float3 world_axis_raw = (n0 * cone.x + n1 * cone.y + n2 * cone.z) * det_sign;
            float world_axis_len = length(world_axis_raw);
            if (world_axis_len > 1e-6) {
                float3 world_axis = world_axis_raw / world_axis_len;
                float3 camera_pos = asfloat(params_buf.Load4(96u)).xyz;
                float3 to_center = world_center - camera_pos;
                float dist = length(to_center);
                if (dist > world_radius && dot(to_center, world_axis) > cone_cutoff * dist + world_radius) {
                    uint prev;
                    counters_buf.InterlockedAdd(8u, 1u, prev);
                    return;
                }
            }
        }
    }

    uint dst_slot;
    counters_buf.InterlockedAdd(0u, 1u, dst_slot);
    if (dst_slot >= max_draw_commands) {
        uint prev;
        counters_buf.InterlockedAdd(12u, 1u, prev);
        return;
    }

    RWByteAddressBuffer cmds_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.indirect_cmds_buf_handle)];
    uint cmd_base = dst_slot * 20u;
    cmds_buf.Store(cmd_base + 0u, triangle_count * 3u);
    cmds_buf.Store(cmd_base + 4u, 1u);
    cmds_buf.Store(cmd_base + 8u, meshlet_index_offset + triangle_offset);
    cmds_buf.Store(cmd_base + 12u, asuint(meshlet_vertex_offset));
    cmds_buf.Store(cmd_base + 16u, dst_slot);

    RWByteAddressBuffer vis_meta_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.visible_clusters_buf_handle)];
    vis_meta_buf.Store4(
        dst_slot * 16u,
        uint4(instance_id, cluster_id, material_slot, triangle_offset)
    );
}
