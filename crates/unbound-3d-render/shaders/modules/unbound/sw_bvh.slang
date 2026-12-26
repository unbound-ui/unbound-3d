module sw_bvh;

public static const uint SW_BVH_INVALID_INDEX = 0xFFFFFFFFu;

public struct GpuBvhNode {
    public float3 aabb_min;
    public uint left_or_first;
    public float3 aabb_max;
    public uint count_or_right;
};

public struct GpuBvhTri {
    public float3 v0;
    public uint material_id;
    public float3 e1;
    public uint flags;
    public float3 e2;
    public uint _pad;
};

public struct SwBvhHit {
    public bool hit;
    public float t;
    public float2 bary;
    public uint tri_idx;
    public uint material_id;
    public float3 world_normal;
};

public SwBvhHit sw_bvh_trace_ray(
    uint node_buf_handle,
    uint tri_buf_handle,
    uint root_idx,
    float3 ray_origin,
    float3 ray_dir,
    float t_min,
    float t_max
) {
    SwBvhHit miss;
    miss.hit = false;
    miss.t = max(t_max, t_min);
    miss.bary = float2(0.0, 0.0);
    miss.tri_idx = SW_BVH_INVALID_INDEX;
    miss.material_id = SW_BVH_INVALID_INDEX;
    miss.world_normal = float3(0.0, 1.0, 0.0);

    bool valid_inputs = (node_buf_handle != SW_BVH_INVALID_INDEX)
        && (tri_buf_handle != SW_BVH_INVALID_INDEX)
        && (root_idx != SW_BVH_INVALID_INDEX)
        && (t_max > t_min)
        && (dot(ray_dir, ray_dir) > 1e-12)
        && all(isfinite(ray_origin));
    if (!valid_inputs) {
        return miss;
    }

    return miss;
}
