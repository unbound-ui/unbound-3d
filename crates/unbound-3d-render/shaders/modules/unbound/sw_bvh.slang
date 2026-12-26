module sw_bvh;

public static const uint SW_BVH_INVALID_INDEX = 0xFFFFFFFFu;
public static const uint SW_BVH_INSTANCE_FLAG_TWO_SIDED = 1u;
public static const uint SW_BVH_INSTANCE_FLAG_NEGATIVE_SCALE = 2u;
public static const uint SW_BVH_INSTANCE_FLAG_OPAQUE = 4u;
public static const uint SW_BVH_TLAS_STACK_CAP = 32u;
public static const uint SW_BVH_BLAS_STACK_CAP = 64u;
public static const uint SW_BVH_PBR_VERTEX_STRIDE_BYTES = 64u;
public static const uint SW_BVH_NODE_STRIDE_BYTES = 32u;
public static const uint SW_BVH_INSTANCE_STRIDE_BYTES = 160u;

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

public struct GpuBvhInstance {
    public float4x4 world_to_local;
    public float4x4 local_to_world;
    public uint blas_root_node;
    public uint vbo_ssbo_handle;
    public uint ibo_ssbo_handle;
    public uint index_offset;
    public uint material_slot;
    public uint flags;
    public uint vertex_offset;
    public uint prim_count;
};

public struct SwBvhHit {
    public bool hit;
    public float t;
    public float2 bary;
    public uint tri_idx;
    public uint material_id;
    public float3 world_normal;
    public float3 world_pos;
    public uint instance_index;
    public bool is_backface;
};

SwBvhHit sw_bvh_make_miss(float t_min, float t_max) {
    SwBvhHit miss;
    miss.hit = false;
    miss.t = max(t_max, t_min);
    miss.bary = float2(0.0, 0.0);
    miss.tri_idx = SW_BVH_INVALID_INDEX;
    miss.material_id = SW_BVH_INVALID_INDEX;
    miss.world_normal = float3(0.0, 1.0, 0.0);
    miss.world_pos = float3(0.0, 0.0, 0.0);
    miss.instance_index = SW_BVH_INVALID_INDEX;
    miss.is_backface = false;
    return miss;
}

float3 sw_bvh_safe_inv_dir(float3 d) {
    float ix = abs(d.x) < 1e-8 ? (d.x < 0.0 ? -1e8 : 1e8) : (1.0 / d.x);
    float iy = abs(d.y) < 1e-8 ? (d.y < 0.0 ? -1e8 : 1e8) : (1.0 / d.y);
    float iz = abs(d.z) < 1e-8 ? (d.z < 0.0 ? -1e8 : 1e8) : (1.0 / d.z);
    return float3(ix, iy, iz);
}

bool sw_bvh_intersect_aabb(
    float3 bmin,
    float3 bmax,
    float3 ray_origin,
    float3 inv_dir,
    float t_min,
    float t_max,
    out float t_near
) {
    float3 t0 = (bmin - ray_origin) * inv_dir;
    float3 t1 = (bmax - ray_origin) * inv_dir;
    float3 t_small = min(t0, t1);
    float3 t_big = max(t0, t1);
    float t_enter = max(max(t_small.x, t_small.y), max(t_small.z, t_min));
    float t_exit = min(min(t_big.x, t_big.y), min(t_big.z, t_max));
    t_near = t_enter;
    return t_exit >= t_enter;
}

GpuBvhNode sw_bvh_load_node_rw(RWByteAddressBuffer buf, uint node_index) {
    uint base_off = node_index * SW_BVH_NODE_STRIDE_BYTES;
    uint4 w0 = buf.Load4(base_off);
    uint4 w1 = buf.Load4(base_off + 16u);
    GpuBvhNode node;
    node.aabb_min = asfloat(w0.xyz);
    node.left_or_first = w0.w;
    node.aabb_max = asfloat(w1.xyz);
    node.count_or_right = w1.w;
    return node;
}

GpuBvhNode sw_bvh_load_node_ro(ByteAddressBuffer buf, uint node_index) {
    uint base_off = node_index * SW_BVH_NODE_STRIDE_BYTES;
    uint4 w0 = buf.Load4(base_off);
    uint4 w1 = buf.Load4(base_off + 16u);
    GpuBvhNode node;
    node.aabb_min = asfloat(w0.xyz);
    node.left_or_first = w0.w;
    node.aabb_max = asfloat(w1.xyz);
    node.count_or_right = w1.w;
    return node;
}

struct SwBvhInstanceRaw {
    float4 w2l_c0;
    float4 w2l_c1;
    float4 w2l_c2;
    float4 w2l_c3;
    uint blas_root_node;
    uint vbo_ssbo_handle;
    uint ibo_ssbo_handle;
    uint index_offset;
    uint material_slot;
    uint flags;
    uint vertex_offset;
    uint prim_count;
};

SwBvhInstanceRaw sw_bvh_load_instance_rw(RWByteAddressBuffer buf, uint inst_index) {
    uint base_off = inst_index * SW_BVH_INSTANCE_STRIDE_BYTES;
    SwBvhInstanceRaw inst;
    inst.w2l_c0 = asfloat(buf.Load4(base_off + 0u));
    inst.w2l_c1 = asfloat(buf.Load4(base_off + 16u));
    inst.w2l_c2 = asfloat(buf.Load4(base_off + 32u));
    inst.w2l_c3 = asfloat(buf.Load4(base_off + 48u));
    uint4 meta0 = buf.Load4(base_off + 128u);
    uint4 meta1 = buf.Load4(base_off + 144u);
    inst.blas_root_node = meta0.x;
    inst.vbo_ssbo_handle = meta0.y;
    inst.ibo_ssbo_handle = meta0.z;
    inst.index_offset = meta0.w;
    inst.material_slot = meta1.x;
    inst.flags = meta1.y;
    inst.vertex_offset = meta1.z;
    inst.prim_count = meta1.w;
    return inst;
}

SwBvhInstanceRaw sw_bvh_load_instance_ro(ByteAddressBuffer buf, uint inst_index) {
    uint base_off = inst_index * SW_BVH_INSTANCE_STRIDE_BYTES;
    SwBvhInstanceRaw inst;
    inst.w2l_c0 = asfloat(buf.Load4(base_off + 0u));
    inst.w2l_c1 = asfloat(buf.Load4(base_off + 16u));
    inst.w2l_c2 = asfloat(buf.Load4(base_off + 32u));
    inst.w2l_c3 = asfloat(buf.Load4(base_off + 48u));
    uint4 meta0 = buf.Load4(base_off + 128u);
    uint4 meta1 = buf.Load4(base_off + 144u);
    inst.blas_root_node = meta0.x;
    inst.vbo_ssbo_handle = meta0.y;
    inst.ibo_ssbo_handle = meta0.z;
    inst.index_offset = meta0.w;
    inst.material_slot = meta1.x;
    inst.flags = meta1.y;
    inst.vertex_offset = meta1.z;
    inst.prim_count = meta1.w;
    return inst;
}

float3 sw_bvh_transform_point(SwBvhInstanceRaw inst, float3 p) {
    return inst.w2l_c0.xyz * p.x + inst.w2l_c1.xyz * p.y + inst.w2l_c2.xyz * p.z + inst.w2l_c3.xyz;
}

float3 sw_bvh_transform_dir(SwBvhInstanceRaw inst, float3 d) {
    return inst.w2l_c0.xyz * d.x + inst.w2l_c1.xyz * d.y + inst.w2l_c2.xyz * d.z;
}

float3 sw_bvh_transform_normal(SwBvhInstanceRaw inst, float3 local_n) {
    float3 world_n = float3(
        dot(inst.w2l_c0.xyz, local_n),
        dot(inst.w2l_c1.xyz, local_n),
        dot(inst.w2l_c2.xyz, local_n)
    );
    float len_sq = dot(world_n, world_n);
    if (len_sq > 1e-20 && isfinite(len_sq)) {
        return world_n * rsqrt(len_sq);
    }
    return float3(0.0, 1.0, 0.0);
}

bool sw_bvh_intersect_triangle(
    float3 v0,
    float3 v1,
    float3 v2,
    float3 local_origin,
    float3 local_dir,
    float t_min,
    float t_max,
    out float out_t,
    out float2 out_bary,
    out float3 out_local_n
) {
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 pvec = cross(local_dir, e2);
    float det = dot(e1, pvec);
    if (abs(det) < 1e-8 || !isfinite(det)) {
        out_t = t_max;
        out_bary = float2(0.0, 0.0);
        out_local_n = float3(0.0, 1.0, 0.0);
        return false;
    }
    float inv_det = 1.0 / det;
    float3 tvec = local_origin - v0;
    float u = dot(tvec, pvec) * inv_det;
    if (u < -1e-6 || u > 1.0 + 1e-6) {
        out_t = t_max;
        out_bary = float2(0.0, 0.0);
        out_local_n = float3(0.0, 1.0, 0.0);
        return false;
    }
    float3 qvec = cross(tvec, e1);
    float v = dot(local_dir, qvec) * inv_det;
    if (v < -1e-6 || (u + v) > 1.0 + 1e-6) {
        out_t = t_max;
        out_bary = float2(0.0, 0.0);
        out_local_n = float3(0.0, 1.0, 0.0);
        return false;
    }
    float t = dot(e2, qvec) * inv_det;
    if (t < t_min || t >= t_max || !isfinite(t)) {
        out_t = t_max;
        out_bary = float2(0.0, 0.0);
        out_local_n = float3(0.0, 1.0, 0.0);
        return false;
    }
    out_t = t;
    out_bary = clamp(float2(u, v), float2(0.0, 0.0), float2(1.0, 1.0));
    out_local_n = cross(e1, e2);
    return true;
}

public SwBvhHit sw_bvh_trace_ray(
    uint node_buf_handle,
    uint tri_buf_handle,
    uint root_idx,
    float3 ray_origin,
    float3 ray_dir,
    float t_min,
    float t_max
) {
    SwBvhHit miss = sw_bvh_make_miss(t_min, t_max);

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

public bool trace_sw_bvh(
    RWByteAddressBuffer storage_buffers[],
    uint tlas_nodes_handle,
    uint tlas_instances_handle,
    uint blas_nodes_handle,
    uint blas_prims_handle,
    uint tlas_node_count,
    float3 ray_origin,
    float3 ray_dir,
    float t_min,
    float t_max,
    out SwBvhHit out_hit
) {
    out_hit = sw_bvh_make_miss(t_min, t_max);

    bool valid_inputs = (tlas_nodes_handle != SW_BVH_INVALID_INDEX)
        && (tlas_instances_handle != SW_BVH_INVALID_INDEX)
        && (blas_nodes_handle != SW_BVH_INVALID_INDEX)
        && (blas_prims_handle != SW_BVH_INVALID_INDEX)
        && (tlas_node_count > 0u)
        && all(isfinite(ray_origin))
        && all(isfinite(ray_dir))
        && isfinite(t_min)
        && isfinite(t_max)
        && (t_max > t_min)
        && (dot(ray_dir, ray_dir) >= 1e-16);
    if (!valid_inputs) {
        return false;
    }

    RWByteAddressBuffer tlas_nodes_buf = storage_buffers[NonUniformResourceIndex(tlas_nodes_handle)];
    RWByteAddressBuffer tlas_inst_buf = storage_buffers[NonUniformResourceIndex(tlas_instances_handle)];
    RWByteAddressBuffer blas_nodes_buf = storage_buffers[NonUniformResourceIndex(blas_nodes_handle)];
    RWByteAddressBuffer blas_prims_buf = storage_buffers[NonUniformResourceIndex(blas_prims_handle)];

    float3 world_inv_dir = sw_bvh_safe_inv_dir(ray_dir);
    float best_t = t_max;

    GpuBvhNode root_node = sw_bvh_load_node_rw(tlas_nodes_buf, 0u);
    float root_near = 0.0;
    if (!sw_bvh_intersect_aabb(root_node.aabb_min, root_node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, root_near)) {
        return false;
    }

    uint tlas_stack[SW_BVH_TLAS_STACK_CAP];
    uint tlas_sp = 0u;
    tlas_stack[tlas_sp++] = 0u;

    while (tlas_sp > 0u) {
        uint node_idx = tlas_stack[--tlas_sp];
        if (node_idx >= tlas_node_count) {
            continue;
        }
        GpuBvhNode node = sw_bvh_load_node_rw(tlas_nodes_buf, node_idx);
        float node_near = 0.0;
        if (!sw_bvh_intersect_aabb(node.aabb_min, node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, node_near)) {
            continue;
        }

        if (node.count_or_right == 0u) {
            uint left_idx = node_idx + 1u;
            uint right_idx = node.left_or_first;
            float left_near = 0.0;
            float right_near = 0.0;
            bool hit_left = false;
            bool hit_right = false;
            if (left_idx < tlas_node_count) {
                GpuBvhNode left_node = sw_bvh_load_node_rw(tlas_nodes_buf, left_idx);
                hit_left = sw_bvh_intersect_aabb(left_node.aabb_min, left_node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, left_near);
            }
            if (right_idx < tlas_node_count) {
                GpuBvhNode right_node = sw_bvh_load_node_rw(tlas_nodes_buf, right_idx);
                hit_right = sw_bvh_intersect_aabb(right_node.aabb_min, right_node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, right_near);
            }
            if (hit_left && hit_right) {
                uint near_child = (left_near <= right_near) ? left_idx : right_idx;
                uint far_child = (left_near <= right_near) ? right_idx : left_idx;
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = far_child;
                }
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = near_child;
                }
            } else if (hit_left) {
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = left_idx;
                }
            } else if (hit_right) {
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = right_idx;
                }
            }
        } else {
            uint inst_idx = node.left_or_first;
            SwBvhInstanceRaw inst = sw_bvh_load_instance_rw(tlas_inst_buf, inst_idx);
            if (inst.blas_root_node == SW_BVH_INVALID_INDEX
                || inst.vbo_ssbo_handle == SW_BVH_INVALID_INDEX
                || inst.ibo_ssbo_handle == SW_BVH_INVALID_INDEX
                || inst.prim_count == 0u) {
                continue;
            }

            float3 local_origin = sw_bvh_transform_point(inst, ray_origin);
            float3 local_dir = sw_bvh_transform_dir(inst, ray_dir);
            if (dot(local_dir, local_dir) < 1e-16 || !all(isfinite(local_origin)) || !all(isfinite(local_dir))) {
                continue;
            }
            float3 local_inv_dir = sw_bvh_safe_inv_dir(local_dir);

            RWByteAddressBuffer vbo_buf = storage_buffers[NonUniformResourceIndex(inst.vbo_ssbo_handle)];
            RWByteAddressBuffer ibo_buf = storage_buffers[NonUniformResourceIndex(inst.ibo_ssbo_handle)];

            uint blas_stack[SW_BVH_BLAS_STACK_CAP];
            uint blas_sp = 0u;
            blas_stack[blas_sp++] = inst.blas_root_node;

            while (blas_sp > 0u) {
                uint b_idx = blas_stack[--blas_sp];
                GpuBvhNode b_node = sw_bvh_load_node_rw(blas_nodes_buf, b_idx);
                float b_near = 0.0;
                if (!sw_bvh_intersect_aabb(b_node.aabb_min, b_node.aabb_max, local_origin, local_inv_dir, t_min, best_t, b_near)) {
                    continue;
                }

                if (b_node.count_or_right == 0u) {
                    uint bl_idx = b_idx + 1u;
                    uint br_idx = b_node.left_or_first;
                    GpuBvhNode bl_node = sw_bvh_load_node_rw(blas_nodes_buf, bl_idx);
                    GpuBvhNode br_node = sw_bvh_load_node_rw(blas_nodes_buf, br_idx);
                    float bl_near = 0.0;
                    float br_near = 0.0;
                    bool hit_bl = sw_bvh_intersect_aabb(bl_node.aabb_min, bl_node.aabb_max, local_origin, local_inv_dir, t_min, best_t, bl_near);
                    bool hit_br = sw_bvh_intersect_aabb(br_node.aabb_min, br_node.aabb_max, local_origin, local_inv_dir, t_min, best_t, br_near);
                    if (hit_bl && hit_br) {
                        uint near_c = (bl_near <= br_near) ? bl_idx : br_idx;
                        uint far_c = (bl_near <= br_near) ? br_idx : bl_idx;
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = far_c;
                        }
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = near_c;
                        }
                    } else if (hit_bl) {
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = bl_idx;
                        }
                    } else if (hit_br) {
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = br_idx;
                        }
                    }
                } else {
                    for (uint k = 0u; k < b_node.count_or_right; ++k) {
                        uint prim_idx = blas_prims_buf.Load((b_node.left_or_first + k) * 4u);
                        uint ibo_byte_off = (inst.index_offset + prim_idx * 3u) * 4u;
                        uint3 tri_indices = ibo_buf.Load3(ibo_byte_off);
                        float3 v0 = asfloat(vbo_buf.Load3((inst.vertex_offset + tri_indices.x) * SW_BVH_PBR_VERTEX_STRIDE_BYTES));
                        float3 v1 = asfloat(vbo_buf.Load3((inst.vertex_offset + tri_indices.y) * SW_BVH_PBR_VERTEX_STRIDE_BYTES));
                        float3 v2 = asfloat(vbo_buf.Load3((inst.vertex_offset + tri_indices.z) * SW_BVH_PBR_VERTEX_STRIDE_BYTES));

                        float hit_t = best_t;
                        float2 hit_bary = float2(0.0, 0.0);
                        float3 local_n = float3(0.0, 1.0, 0.0);
                        if (sw_bvh_intersect_triangle(v0, v1, v2, local_origin, local_dir, t_min, best_t, hit_t, hit_bary, local_n)) {
                            best_t = hit_t;
                            float3 world_n = sw_bvh_transform_normal(inst, local_n);
                            out_hit.hit = true;
                            out_hit.t = best_t;
                            out_hit.bary = hit_bary;
                            out_hit.tri_idx = prim_idx;
                            out_hit.material_id = inst.material_slot;
                            out_hit.world_normal = world_n;
                            out_hit.world_pos = ray_origin + ray_dir * best_t;
                            out_hit.instance_index = inst_idx;
                            out_hit.is_backface = dot(world_n, ray_dir) > 0.0;
                        }
                    }
                }
            }
        }
    }

    return out_hit.hit;
}

public bool trace_sw_bvh(
    ByteAddressBuffer storage_buffers[],
    uint tlas_nodes_handle,
    uint tlas_instances_handle,
    uint blas_nodes_handle,
    uint blas_prims_handle,
    uint tlas_node_count,
    float3 ray_origin,
    float3 ray_dir,
    float t_min,
    float t_max,
    out SwBvhHit out_hit
) {
    out_hit = sw_bvh_make_miss(t_min, t_max);

    bool valid_inputs = (tlas_nodes_handle != SW_BVH_INVALID_INDEX)
        && (tlas_instances_handle != SW_BVH_INVALID_INDEX)
        && (blas_nodes_handle != SW_BVH_INVALID_INDEX)
        && (blas_prims_handle != SW_BVH_INVALID_INDEX)
        && (tlas_node_count > 0u)
        && all(isfinite(ray_origin))
        && all(isfinite(ray_dir))
        && isfinite(t_min)
        && isfinite(t_max)
        && (t_max > t_min)
        && (dot(ray_dir, ray_dir) >= 1e-16);
    if (!valid_inputs) {
        return false;
    }

    ByteAddressBuffer tlas_nodes_buf = storage_buffers[NonUniformResourceIndex(tlas_nodes_handle)];
    ByteAddressBuffer tlas_inst_buf = storage_buffers[NonUniformResourceIndex(tlas_instances_handle)];
    ByteAddressBuffer blas_nodes_buf = storage_buffers[NonUniformResourceIndex(blas_nodes_handle)];
    ByteAddressBuffer blas_prims_buf = storage_buffers[NonUniformResourceIndex(blas_prims_handle)];

    float3 world_inv_dir = sw_bvh_safe_inv_dir(ray_dir);
    float best_t = t_max;

    GpuBvhNode root_node = sw_bvh_load_node_ro(tlas_nodes_buf, 0u);
    float root_near = 0.0;
    if (!sw_bvh_intersect_aabb(root_node.aabb_min, root_node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, root_near)) {
        return false;
    }

    uint tlas_stack[SW_BVH_TLAS_STACK_CAP];
    uint tlas_sp = 0u;
    tlas_stack[tlas_sp++] = 0u;

    while (tlas_sp > 0u) {
        uint node_idx = tlas_stack[--tlas_sp];
        if (node_idx >= tlas_node_count) {
            continue;
        }
        GpuBvhNode node = sw_bvh_load_node_ro(tlas_nodes_buf, node_idx);
        float node_near = 0.0;
        if (!sw_bvh_intersect_aabb(node.aabb_min, node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, node_near)) {
            continue;
        }

        if (node.count_or_right == 0u) {
            uint left_idx = node_idx + 1u;
            uint right_idx = node.left_or_first;
            float left_near = 0.0;
            float right_near = 0.0;
            bool hit_left = false;
            bool hit_right = false;
            if (left_idx < tlas_node_count) {
                GpuBvhNode left_node = sw_bvh_load_node_ro(tlas_nodes_buf, left_idx);
                hit_left = sw_bvh_intersect_aabb(left_node.aabb_min, left_node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, left_near);
            }
            if (right_idx < tlas_node_count) {
                GpuBvhNode right_node = sw_bvh_load_node_ro(tlas_nodes_buf, right_idx);
                hit_right = sw_bvh_intersect_aabb(right_node.aabb_min, right_node.aabb_max, ray_origin, world_inv_dir, t_min, best_t, right_near);
            }
            if (hit_left && hit_right) {
                uint near_child = (left_near <= right_near) ? left_idx : right_idx;
                uint far_child = (left_near <= right_near) ? right_idx : left_idx;
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = far_child;
                }
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = near_child;
                }
            } else if (hit_left) {
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = left_idx;
                }
            } else if (hit_right) {
                if (tlas_sp < SW_BVH_TLAS_STACK_CAP) {
                    tlas_stack[tlas_sp++] = right_idx;
                }
            }
        } else {
            uint inst_idx = node.left_or_first;
            SwBvhInstanceRaw inst = sw_bvh_load_instance_ro(tlas_inst_buf, inst_idx);
            if (inst.blas_root_node == SW_BVH_INVALID_INDEX
                || inst.vbo_ssbo_handle == SW_BVH_INVALID_INDEX
                || inst.ibo_ssbo_handle == SW_BVH_INVALID_INDEX
                || inst.prim_count == 0u) {
                continue;
            }

            float3 local_origin = sw_bvh_transform_point(inst, ray_origin);
            float3 local_dir = sw_bvh_transform_dir(inst, ray_dir);
            if (dot(local_dir, local_dir) < 1e-16 || !all(isfinite(local_origin)) || !all(isfinite(local_dir))) {
                continue;
            }
            float3 local_inv_dir = sw_bvh_safe_inv_dir(local_dir);

            ByteAddressBuffer vbo_buf = storage_buffers[NonUniformResourceIndex(inst.vbo_ssbo_handle)];
            ByteAddressBuffer ibo_buf = storage_buffers[NonUniformResourceIndex(inst.ibo_ssbo_handle)];

            uint blas_stack[SW_BVH_BLAS_STACK_CAP];
            uint blas_sp = 0u;
            blas_stack[blas_sp++] = inst.blas_root_node;

            while (blas_sp > 0u) {
                uint b_idx = blas_stack[--blas_sp];
                GpuBvhNode b_node = sw_bvh_load_node_ro(blas_nodes_buf, b_idx);
                float b_near = 0.0;
                if (!sw_bvh_intersect_aabb(b_node.aabb_min, b_node.aabb_max, local_origin, local_inv_dir, t_min, best_t, b_near)) {
                    continue;
                }

                if (b_node.count_or_right == 0u) {
                    uint bl_idx = b_idx + 1u;
                    uint br_idx = b_node.left_or_first;
                    GpuBvhNode bl_node = sw_bvh_load_node_ro(blas_nodes_buf, bl_idx);
                    GpuBvhNode br_node = sw_bvh_load_node_ro(blas_nodes_buf, br_idx);
                    float bl_near = 0.0;
                    float br_near = 0.0;
                    bool hit_bl = sw_bvh_intersect_aabb(bl_node.aabb_min, bl_node.aabb_max, local_origin, local_inv_dir, t_min, best_t, bl_near);
                    bool hit_br = sw_bvh_intersect_aabb(br_node.aabb_min, br_node.aabb_max, local_origin, local_inv_dir, t_min, best_t, br_near);
                    if (hit_bl && hit_br) {
                        uint near_c = (bl_near <= br_near) ? bl_idx : br_idx;
                        uint far_c = (bl_near <= br_near) ? br_idx : bl_idx;
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = far_c;
                        }
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = near_c;
                        }
                    } else if (hit_bl) {
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = bl_idx;
                        }
                    } else if (hit_br) {
                        if (blas_sp < SW_BVH_BLAS_STACK_CAP) {
                            blas_stack[blas_sp++] = br_idx;
                        }
                    }
                } else {
                    for (uint k = 0u; k < b_node.count_or_right; ++k) {
                        uint prim_idx = blas_prims_buf.Load((b_node.left_or_first + k) * 4u);
                        uint ibo_byte_off = (inst.index_offset + prim_idx * 3u) * 4u;
                        uint3 tri_indices = ibo_buf.Load3(ibo_byte_off);
                        float3 v0 = asfloat(vbo_buf.Load3((inst.vertex_offset + tri_indices.x) * SW_BVH_PBR_VERTEX_STRIDE_BYTES));
                        float3 v1 = asfloat(vbo_buf.Load3((inst.vertex_offset + tri_indices.y) * SW_BVH_PBR_VERTEX_STRIDE_BYTES));
                        float3 v2 = asfloat(vbo_buf.Load3((inst.vertex_offset + tri_indices.z) * SW_BVH_PBR_VERTEX_STRIDE_BYTES));

                        float hit_t = best_t;
                        float2 hit_bary = float2(0.0, 0.0);
                        float3 local_n = float3(0.0, 1.0, 0.0);
                        if (sw_bvh_intersect_triangle(v0, v1, v2, local_origin, local_dir, t_min, best_t, hit_t, hit_bary, local_n)) {
                            best_t = hit_t;
                            float3 world_n = sw_bvh_transform_normal(inst, local_n);
                            out_hit.hit = true;
                            out_hit.t = best_t;
                            out_hit.bary = hit_bary;
                            out_hit.tri_idx = prim_idx;
                            out_hit.material_id = inst.material_slot;
                            out_hit.world_normal = world_n;
                            out_hit.world_pos = ray_origin + ray_dir * best_t;
                            out_hit.instance_index = inst_idx;
                            out_hit.is_backface = dot(world_n, ray_dir) > 0.0;
                        }
                    }
                }
            }
        }
    }

    return out_hit.hit;
}
