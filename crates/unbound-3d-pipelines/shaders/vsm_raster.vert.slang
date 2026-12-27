struct VsmViewGpu
{
    float4x4 view_proj;
    uint view_kind;
    uint layer_index;
    uint invalidate;
    uint active;
};

struct VsmDirtyPageTaskGpu
{
    uint virtual_x;
    uint virtual_y;
    uint layer;
    uint phys_x;
    uint phys_y;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct RasterPush
{
    uint page_table_dim;
    uint pool_pages_x;
    uint pool_pages_y;
    uint page_size;
    uint mesh_instance_count;
    uint clear_mode;
    float clear_depth;
    uint _pad0;
};

[[vk::push_constant]]
ConstantBuffer<RasterPush> pc;

[[vk::binding(0, 0)]]
StructuredBuffer<VsmViewGpu> g_views;

[[vk::binding(1, 0)]]
StructuredBuffer<VsmDirtyPageTaskGpu> g_dirty_tasks;

[[vk::binding(2, 0)]]
StructuredBuffer<float4> g_positions;

[[vk::binding(3, 0)]]
StructuredBuffer<float4x4> g_models;

struct VsOut
{
    float4 clip_pos : SV_Position;
    nointerpolation float4 tile_bounds_px : TEXCOORD0;
};

[shader("vertex")]
VsOut main(uint vertex_id : SV_VertexID, uint instance_id : SV_InstanceID)
{
    VsOut out_v;

    if (pc.clear_mode != 0u)
    {
        VsmDirtyPageTaskGpu task = g_dirty_tasks[instance_id];
        float2 quad_uv[6] = {
            float2(0.0, 0.0),
            float2(1.0, 0.0),
            float2(1.0, 1.0),
            float2(0.0, 0.0),
            float2(1.0, 1.0),
            float2(0.0, 1.0)
        };
        float2 local_uv = quad_uv[vertex_id % 6u];
        float2 atlas_uv = (float2(float(task.phys_x), float(task.phys_y)) + local_uv) /
                          float2(float(pc.pool_pages_x), float(pc.pool_pages_y));
        out_v.clip_pos = float4(atlas_uv * 2.0 - 1.0, pc.clear_depth, 1.0);
        float ps = float(pc.page_size);
        out_v.tile_bounds_px = float4(
            float(task.phys_x) * ps,
            float(task.phys_y) * ps,
            float(task.phys_x + 1u) * ps,
            float(task.phys_y + 1u) * ps);
        return out_v;
    }

    uint inst_per_page = max(pc.mesh_instance_count, 1u);
    uint task_idx = instance_id / inst_per_page;
    uint mesh_idx = instance_id % inst_per_page;
    VsmDirtyPageTaskGpu task = g_dirty_tasks[task_idx];
    VsmViewGpu view = g_views[task.layer];

    float4 world_pos = mul(g_models[mesh_idx], float4(g_positions[vertex_id].xyz, 1.0));
    float4 light_clip = mul(view.view_proj, world_pos);

    float w = light_clip.w;
    float d = float(pc.page_table_dim);
    float2 uv_virt_w = light_clip.xy * 0.5 + 0.5 * w;
    float2 page_uv_w = uv_virt_w * d - float2(float(task.virtual_x), float(task.virtual_y)) * w;
    float2 atlas_uv_w = (float2(float(task.phys_x), float(task.phys_y)) * w + page_uv_w) /
                        float2(float(pc.pool_pages_x), float(pc.pool_pages_y));
    float2 atlas_clip_xy = atlas_uv_w * 2.0 - w;

    out_v.clip_pos = float4(atlas_clip_xy, light_clip.z, w);
    float ps = float(pc.page_size);
    out_v.tile_bounds_px = float4(
        float(task.phys_x) * ps,
        float(task.phys_y) * ps,
        float(task.phys_x + 1u) * ps,
        float(task.phys_y + 1u) * ps);
    return out_v;
}
