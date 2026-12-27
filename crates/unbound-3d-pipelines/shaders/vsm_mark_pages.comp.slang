static const uint VSM_PAGE_FLAG_REQUESTED = 1u << 1u;

struct VsmViewGpu
{
    float4x4 view_proj;
    uint view_kind;
    uint layer_index;
    uint invalidate;
    uint active;
};

struct MarkPagesPush
{
    float4x4 inv_view_proj;
    uint depth_width;
    uint depth_height;
    uint clipmap_count;
    uint local_light_count;
    uint page_table_dim;
    uint reverse_z;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
ConstantBuffer<MarkPagesPush> pc;

[[vk::binding(0, 0)]]
Texture2D<float> g_depth;

[[vk::binding(1, 0)]]
StructuredBuffer<VsmViewGpu> g_views;

[[vk::binding(2, 0)]]
[[vk::image_format("r32ui")]]
RWTexture2DArray<uint> g_page_table;

bool try_mark_view(VsmViewGpu view, float3 world_pos)
{
    if (view.active == 0u)
    {
        return false;
    }

    float4 lp = mul(view.view_proj, float4(world_pos, 1.0));
    if (lp.w <= 1e-6)
    {
        return false;
    }

    float3 lndc = lp.xyz / lp.w;
    if (lndc.x < -1.0 || lndc.x > 1.0 || lndc.y < -1.0 || lndc.y > 1.0 || lndc.z < 0.0 || lndc.z > 1.0)
    {
        return false;
    }

    float2 luv = lndc.xy * 0.5 + 0.5;
    uint px = min(uint(luv.x * float(pc.page_table_dim)), pc.page_table_dim - 1u);
    uint py = min(uint(luv.y * float(pc.page_table_dim)), pc.page_table_dim - 1u);

    uint prev_val;
    InterlockedOr(g_page_table[uint3(px, py, view.layer_index)], VSM_PAGE_FLAG_REQUESTED, prev_val);
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID)
{
    if (dispatch_id.x >= pc.depth_width || dispatch_id.y >= pc.depth_height)
    {
        return;
    }

    float depth = g_depth.Load(int3(int(dispatch_id.x), int(dispatch_id.y), 0));
    if (pc.reverse_z != 0u)
    {
        if (depth <= 1e-6)
        {
            return;
        }
    }
    else
    {
        if (depth >= 1.0 - 1e-6)
        {
            return;
        }
    }

    float2 uv = (float2(dispatch_id.xy) + 0.5) / float2(float(pc.depth_width), float(pc.depth_height));
    float2 ndc_xy = uv * 2.0 - 1.0;
    float4 world_h = mul(pc.inv_view_proj, float4(ndc_xy, depth, 1.0));
    if (abs(world_h.w) <= 1e-6)
    {
        return;
    }
    float3 world_pos = world_h.xyz / world_h.w;

    for (uint i = 0u; i < pc.clipmap_count; ++i)
    {
        if (try_mark_view(g_views[i], world_pos))
        {
            break;
        }
    }

    for (uint j = 0u; j < pc.local_light_count; ++j)
    {
        try_mark_view(g_views[pc.clipmap_count + j], world_pos);
    }
}
