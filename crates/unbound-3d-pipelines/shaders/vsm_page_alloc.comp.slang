static const uint VSM_PAGE_FLAG_ALLOCATED = 1u << 0u;
static const uint VSM_PAGE_FLAG_REQUESTED = 1u << 1u;
static const uint VSM_PAGE_FLAG_DIRTY = 1u << 2u;
static const uint VSM_PAGE_FLAG_STATIC_CACHED = 1u << 3u;
static const uint VSM_INVALID_OWNER = 0xFFFFFFFFu;

struct VsmViewGpu
{
    float4x4 view_proj;
    uint view_kind;
    uint layer_index;
    uint invalidate;
    uint active;
};

struct VsmPhysicalMetaGpu
{
    uint owner_packed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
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

struct VsmAllocatorStateGpu
{
    uint alloc_cursor;
    uint requested_pages;
    uint cached_hit_pages;
    uint dirty_pages;
    uint evicted_pages;
    uint dropped_pages;
    uint _pad0;
    uint _pad1;
};

struct DrawIndirectCmdGpu
{
    uint vertex_count;
    uint instance_count;
    uint first_vertex;
    uint first_instance;
};

struct DrawIndexedIndirectCmdGpu
{
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;
};

struct PageAllocPush
{
    uint page_table_dim;
    uint total_layers;
    uint pool_pages_x;
    uint pool_pages_y;
    uint max_dirty_pages;
    uint index_count;
    uint mesh_instance_count;
    uint _pad0;
};

[[vk::push_constant]]
ConstantBuffer<PageAllocPush> pc;

[[vk::binding(0, 0)]]
[[vk::image_format("r32ui")]]
RWTexture2DArray<uint> g_page_table;

[[vk::binding(1, 0)]]
StructuredBuffer<VsmViewGpu> g_views;

[[vk::binding(2, 0)]]
RWStructuredBuffer<VsmPhysicalMetaGpu> g_phys_meta;

[[vk::binding(3, 0)]]
RWStructuredBuffer<VsmDirtyPageTaskGpu> g_dirty_tasks;

[[vk::binding(4, 0)]]
RWStructuredBuffer<VsmAllocatorStateGpu> g_state;

[[vk::binding(5, 0)]]
RWStructuredBuffer<DrawIndirectCmdGpu> g_clear_indirect;

[[vk::binding(6, 0)]]
RWStructuredBuffer<DrawIndexedIndirectCmdGpu> g_raster_indirect;

uint pack_page_entry(uint phys_x, uint phys_y, uint flags)
{
    return (flags & 0xFFu) | ((phys_x & 0xFFFu) << 8u) | ((phys_y & 0xFFFu) << 20u);
}

void enqueue_dirty_page(uint3 coord, uint phys_x, uint phys_y)
{
    uint dirty_idx;
    InterlockedAdd(g_state[0].dirty_pages, 1u, dirty_idx);
    if (dirty_idx < pc.max_dirty_pages)
    {
        VsmDirtyPageTaskGpu task;
        task.virtual_x = coord.x;
        task.virtual_y = coord.y;
        task.layer = coord.z;
        task.phys_x = phys_x;
        task.phys_y = phys_y;
        task._pad0 = 0u;
        task._pad1 = 0u;
        task._pad2 = 0u;
        g_dirty_tasks[dirty_idx] = task;

        uint prev_clear;
        InterlockedAdd(g_clear_indirect[0].instance_count, 1u, prev_clear);

        uint prev_raster;
        InterlockedAdd(g_raster_indirect[0].instance_count, pc.mesh_instance_count, prev_raster);
    }
    else
    {
        uint prev_drop;
        InterlockedAdd(g_state[0].dropped_pages, 1u, prev_drop);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatch_id : SV_DispatchThreadID)
{
    if (dispatch_id.x >= pc.page_table_dim || dispatch_id.y >= pc.page_table_dim || dispatch_id.z >= pc.total_layers)
    {
        return;
    }

    uint3 coord = dispatch_id;
    uint entry = g_page_table[coord];
    bool requested = (entry & VSM_PAGE_FLAG_REQUESTED) != 0u;
    bool allocated = (entry & VSM_PAGE_FLAG_ALLOCATED) != 0u;
    bool static_cached = (entry & VSM_PAGE_FLAG_STATIC_CACHED) != 0u;
    bool invalidated = (g_views[coord.z].invalidate != 0u);

    if (!requested)
    {
        uint clear_mask = VSM_PAGE_FLAG_REQUESTED | VSM_PAGE_FLAG_DIRTY;
        if (allocated && invalidated)
        {
            clear_mask |= VSM_PAGE_FLAG_STATIC_CACHED;
        }
        g_page_table[coord] = entry & ~clear_mask;
        return;
    }

    uint prev_req;
    InterlockedAdd(g_state[0].requested_pages, 1u, prev_req);

    if (allocated && static_cached && !invalidated)
    {
        uint prev_hit;
        InterlockedAdd(g_state[0].cached_hit_pages, 1u, prev_hit);
        uint clean_entry = (entry & ~(VSM_PAGE_FLAG_REQUESTED | VSM_PAGE_FLAG_DIRTY)) |
                           VSM_PAGE_FLAG_ALLOCATED | VSM_PAGE_FLAG_STATIC_CACHED;
        g_page_table[coord] = clean_entry;
        return;
    }

    if (allocated)
    {
        uint phys_x = (entry >> 8u) & 0xFFFu;
        uint phys_y = (entry >> 20u) & 0xFFFu;
        enqueue_dirty_page(coord, phys_x, phys_y);
        uint flags = VSM_PAGE_FLAG_ALLOCATED | VSM_PAGE_FLAG_DIRTY | VSM_PAGE_FLAG_STATIC_CACHED;
        g_page_table[coord] = pack_page_entry(phys_x, phys_y, flags);
        return;
    }

    uint pool_cap = pc.pool_pages_x * pc.pool_pages_y;
    uint my_owner = ((coord.z & 0xFFFu) << 20u) | ((coord.y & 0x3FFu) << 10u) | (coord.x & 0x3FFu);

    uint raw_slot;
    InterlockedAdd(g_state[0].alloc_cursor, 1u, raw_slot);
    uint slot = raw_slot % pool_cap;

    uint old_owner;
    InterlockedExchange(g_phys_meta[slot].owner_packed, my_owner, old_owner);
    if (old_owner != VSM_INVALID_OWNER && old_owner != my_owner)
    {
        uint old_vx = old_owner & 0x3FFu;
        uint old_vy = (old_owner >> 10u) & 0x3FFu;
        uint old_layer = (old_owner >> 20u) & 0xFFFu;
        uint prev_old;
        InterlockedAnd(g_page_table[uint3(old_vx, old_vy, old_layer)], 0u, prev_old);

        uint prev_evict;
        InterlockedAdd(g_state[0].evicted_pages, 1u, prev_evict);
    }

    uint phys_x = slot % pc.pool_pages_x;
    uint phys_y = slot / pc.pool_pages_x;
    enqueue_dirty_page(coord, phys_x, phys_y);
    uint flags = VSM_PAGE_FLAG_ALLOCATED | VSM_PAGE_FLAG_DIRTY | VSM_PAGE_FLAG_STATIC_CACHED;
    g_page_table[coord] = pack_page_entry(phys_x, phys_y, flags);
}
