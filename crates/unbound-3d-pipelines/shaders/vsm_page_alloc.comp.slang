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
    uint free_head;
    uint free_tail;
    uint free_pop_limit;
    uint _pad0;
    uint _pad1;
    uint _pad2;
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
    uint phase;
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

[[vk::binding(7, 0)]]
RWStructuredBuffer<uint> g_free_slots;

uint pack_page_entry(uint phys_x, uint phys_y, uint flags)
{
    return (flags & 0xFFu) | ((phys_x & 0xFFFu) << 8u) | ((phys_y & 0xFFFu) << 20u);
}

bool enqueue_dirty_page(uint3 coord, uint phys_x, uint phys_y)
{
    uint dirty_idx = 0u;
    bool reserved = false;
    uint cur;
    InterlockedOr(g_state[0].dirty_pages, 0u, cur);
    while (cur < pc.max_dirty_pages)
    {
        uint prev;
        InterlockedCompareExchange(g_state[0].dirty_pages, cur, cur + 1u, prev);
        if (prev == cur)
        {
            dirty_idx = cur;
            reserved = true;
            break;
        }
        cur = prev;
    }

    if (!reserved)
    {
        uint prev_drop;
        InterlockedAdd(g_state[0].dropped_pages, 1u, prev_drop);
        return false;
    }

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
    return true;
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
    uint free_ring_cap = pc.pool_pages_x * pc.pool_pages_y * 2u;

    if (pc.phase == 0u)
    {
        bool requested = (entry & VSM_PAGE_FLAG_REQUESTED) != 0u;
        bool allocated = (entry & VSM_PAGE_FLAG_ALLOCATED) != 0u;
        bool static_cached = (entry & VSM_PAGE_FLAG_STATIC_CACHED) != 0u;
        bool invalidated = (g_views[coord.z].invalidate != 0u);

        if (!requested)
        {
            if (allocated)
            {
                uint phys_x = (entry >> 8u) & 0xFFFu;
                uint phys_y = (entry >> 20u) & 0xFFFu;
                uint slot = phys_y * pc.pool_pages_x + phys_x;
                g_phys_meta[slot].owner_packed = VSM_INVALID_OWNER;

                uint push_idx;
                InterlockedAdd(g_state[0].free_tail, 1u, push_idx);
                g_free_slots[push_idx % free_ring_cap] = slot;

                uint prev_evict;
                InterlockedAdd(g_state[0].evicted_pages, 1u, prev_evict);
            }
            g_page_table[coord] = 0u;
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

        if (allocated && invalidated)
        {
            g_page_table[coord] = entry & ~VSM_PAGE_FLAG_STATIC_CACHED;
        }
        return;
    }

    if ((entry & VSM_PAGE_FLAG_REQUESTED) == 0u)
    {
        return;
    }

    bool allocated = (entry & VSM_PAGE_FLAG_ALLOCATED) != 0u;
    if (allocated)
    {
        uint phys_x = (entry >> 8u) & 0xFFFu;
        uint phys_y = (entry >> 20u) & 0xFFFu;
        if (enqueue_dirty_page(coord, phys_x, phys_y))
        {
            uint flags = VSM_PAGE_FLAG_ALLOCATED | VSM_PAGE_FLAG_DIRTY | VSM_PAGE_FLAG_STATIC_CACHED;
            g_page_table[coord] = pack_page_entry(phys_x, phys_y, flags);
        }
        else
        {
            g_page_table[coord] = pack_page_entry(phys_x, phys_y, VSM_PAGE_FLAG_ALLOCATED);
        }
        return;
    }

    uint pop_limit = g_state[0].free_pop_limit;
    uint pop_idx = 0u;
    bool got_slot = false;

    uint cur;
    InterlockedOr(g_state[0].free_head, 0u, cur);
    while (cur != pop_limit)
    {
        uint prev;
        InterlockedCompareExchange(g_state[0].free_head, cur, cur + 1u, prev);
        if (prev == cur)
        {
            pop_idx = cur;
            got_slot = true;
            break;
        }
        cur = prev;
    }

    if (!got_slot)
    {
        uint prev_drop;
        InterlockedAdd(g_state[0].dropped_pages, 1u, prev_drop);
        g_page_table[coord] = 0u;
        return;
    }

    uint slot = g_free_slots[pop_idx % free_ring_cap];
    uint phys_x = slot % pc.pool_pages_x;
    uint phys_y = slot / pc.pool_pages_x;

    if (enqueue_dirty_page(coord, phys_x, phys_y))
    {
        uint my_owner = ((coord.z & 0xFFFu) << 20u) | ((coord.y & 0x3FFu) << 10u) | (coord.x & 0x3FFu);
        g_phys_meta[slot].owner_packed = my_owner;

        uint prev_cursor;
        InterlockedAdd(g_state[0].alloc_cursor, 1u, prev_cursor);

        uint flags = VSM_PAGE_FLAG_ALLOCATED | VSM_PAGE_FLAG_DIRTY | VSM_PAGE_FLAG_STATIC_CACHED;
        g_page_table[coord] = pack_page_entry(phys_x, phys_y, flags);
    }
    else
    {
        g_phys_meta[slot].owner_packed = VSM_INVALID_OWNER;
        uint push_idx;
        InterlockedAdd(g_state[0].free_tail, 1u, push_idx);
        g_free_slots[push_idx % free_ring_cap] = slot;
        g_page_table[coord] = 0u;
    }
}
