// DDGI Pass 2 (Optional Fast-Path): Hardware VK_KHR_ray_query ray tracing and shared hit shading.
// Isolated SPIR-V module (OpCapability RayQueryKHR) that shares `unbound.ddgi_shade` and `unbound.gi`
// with `ddgi_trace_shade.comp.slang` so shading parity remains within < 2% of ComputeBvh.

import unbound.bindless;
import unbound.ddgi_shade;
import unbound.gi;

struct DdgiRayQueryPushConstants {
    uint volume_params_buf_handle;
    uint shade_params_buf_handle;
    uint probe_meta_buf_handle;
    uint active_list_buf_handle;
    uint ray_payload_buf_handle;
    uint instance_meta_buf_handle;
    uint tri_normals_buf_handle;
    uint irr_prev_tex_handle;
    uint vis_prev_tex_handle;
    uint linear_sampler_handle;
    uint sky_cube_tex_handle;
    uint flags;
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint _pad3;
};

[[vk::binding(0, 0)]]
Texture2D g_textures[];

[[vk::binding(1, 0)]]
SamplerState g_samplers[];

[[vk::binding(2, 0)]]
RWByteAddressBuffer g_storage_buffers[];

[[vk::binding(3, 0)]]
ByteAddressBuffer g_materials;

[[vk::binding(4, 0)]]
TextureCube g_cubemaps[];

[[vk::binding(0, 1)]]
RaytracingAccelerationStructure g_tlas;

[[vk::push_constant]]
ConstantBuffer<DdgiRayQueryPushConstants> pc;

static uint wang_hash(uint seed) {
    seed = (seed ^ 61u) ^ (seed >> 16u);
    seed *= 9u;
    seed = seed ^ (seed >> 4u);
    seed *= 0x27d4eb2du;
    seed = seed ^ (seed >> 15u);
    return seed;
}

static float hash_to_unorm(uint h) {
    return float(h & 0x00FFFFFFu) * (1.0 / 16777216.0);
}

static float3 rotate_by_quat(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

static float4 random_uniform_quaternion(uint seed) {
    float u1 = hash_to_unorm(wang_hash(seed ^ 0x9E3779B9u));
    float u2 = hash_to_unorm(wang_hash(seed ^ 0x85EBCA6Bu));
    float u3 = hash_to_unorm(wang_hash(seed ^ 0xC2B2AE35u));
    float two_pi = 6.28318530718;
    float s1 = sqrt(max(1.0 - u1, 0.0));
    float s2 = sqrt(max(u1, 0.0));
    return float4(
        s1 * sin(two_pi * u2),
        s1 * cos(two_pi * u2),
        s2 * sin(two_pi * u3),
        s2 * cos(two_pi * u3)
    );
}

static float3 fibonacci_sphere_dir(uint ray_idx, uint ray_count) {
    float golden_angle = 2.399963229728653;
    float y = 1.0 - (2.0 * (float(ray_idx) + 0.5)) / float(max(ray_count, 1u));
    float r = sqrt(max(1.0 - y * y, 0.0));
    float theta = golden_angle * float(ray_idx);
    return normalize(float3(cos(theta) * r, y, sin(theta) * r));
}

static uint3 unflatten_probe_coord(uint probe_idx, uint3 probe_counts) {
    uint xz = probe_counts.x * probe_counts.z;
    uint y = probe_idx / xz;
    uint rem = probe_idx - y * xz;
    uint z = rem / probe_counts.x;
    uint x = rem - z * probe_counts.x;
    return uint3(x, y, z);
}

static uint3 phys_to_logical_coord(uint3 phys_coord, uint3 scroll_offset, uint3 probe_counts) {
    return uint3(
        (phys_coord.x + probe_counts.x - (scroll_offset.x % probe_counts.x)) % probe_counts.x,
        (phys_coord.y + probe_counts.y - (scroll_offset.y % probe_counts.y)) % probe_counts.y,
        (phys_coord.z + probe_counts.z - (scroll_offset.z % probe_counts.z)) % probe_counts.z
    );
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cs_main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    if (!is_valid_handle(pc.volume_params_buf_handle)
        || !is_valid_handle(pc.shade_params_buf_handle)
        || !is_valid_handle(pc.probe_meta_buf_handle)
        || !is_valid_handle(pc.active_list_buf_handle)
        || !is_valid_handle(pc.ray_payload_buf_handle)) {
        return;
    }

    RWByteAddressBuffer params_buf = g_storage_buffers[NonUniformResourceIndex(pc.volume_params_buf_handle)];
    uint4 p0 = params_buf.Load4(0u);
    uint4 p1 = params_buf.Load4(16u);
    uint4 p2 = params_buf.Load4(32u);
    uint4 p3 = params_buf.Load4(48u);

    float3 origin_ws = asfloat(p0.xyz);
    float max_ray_dist = max(asfloat(p0.w), 0.1);
    float3 probe_spacing = asfloat(p1.xyz);

    uint counts_packed = p2.x;
    uint scroll_packed = p2.y;
    uint dispatch_packed = p2.z;
    uint frame_seed_flags = p2.w;

    uint3 probe_counts = uint3(
        counts_packed & 0x3FFu,
        (counts_packed >> 10u) & 0x3FFu,
        (counts_packed >> 20u) & 0x3FFu
    );
    uint cascade_idx = (counts_packed >> 30u) & 0x3u;
    uint3 scroll_offset = uint3(
        scroll_packed & 0x3FFu,
        (scroll_packed >> 10u) & 0x3FFu,
        (scroll_packed >> 20u) & 0x3FFu
    );
    bool history_valid = ((scroll_packed >> 31u) & 1u) != 0u;
    uint rays_per_probe = max(dispatch_packed & 0xFFFFu, 1u);
    uint frame_index = frame_seed_flags & 0xFFFFu;

    float normal_bias = asfloat(p3.x);
    float view_bias = asfloat(p3.y);
    float multi_bounce_weight = asfloat(p3.z);

    uint ray_idx = gid.y * 32u + gtid.x;
    if (ray_idx >= rays_per_probe) {
        return;
    }

    uint probe_idx = g_storage_buffers[NonUniformResourceIndex(pc.active_list_buf_handle)].Load(gid.x * 4u);
    uint3 phys_coord = unflatten_probe_coord(probe_idx, probe_counts);
    uint3 logical_coord = phys_to_logical_coord(phys_coord, scroll_offset, probe_counts);

    uint4 meta = g_storage_buffers[NonUniformResourceIndex(pc.probe_meta_buf_handle)].Load4(probe_idx * 16u);
    float3 probe_offset = asfloat(meta.xyz);
    if (!all(isfinite(probe_offset))) {
        probe_offset = float3(0.0);
    }
    float3 probe_pos = origin_ws + float3(logical_coord) * probe_spacing + probe_offset;

    float4 rot_q = random_uniform_quaternion(frame_index ^ (cascade_idx * 0x9E3779B9u));
    float3 ray_dir = normalize(rotate_by_quat(rot_q, fibonacci_sphere_dir(ray_idx, rays_per_probe)));

    RWByteAddressBuffer shade_buf = g_storage_buffers[NonUniformResourceIndex(pc.shade_params_buf_handle)];
    uint4 s0 = shade_buf.Load4(0u);
    uint4 s1 = shade_buf.Load4(16u);
    uint4 s2 = shade_buf.Load4(32u);
    uint4 s3 = shade_buf.Load4(48u);

    DdgiShadeParams shade_params;
    shade_params.sun_dir = asfloat(s0.xyz);
    shade_params.sun_intensity = asfloat(s0.w);
    shade_params.sun_color = asfloat(s1.xyz);
    shade_params.sky_intensity = asfloat(s1.w);
    shade_params.sky_zenith = asfloat(s2.xyz);
    shade_params._pad0 = asfloat(s2.w);
    shade_params.sky_horizon = asfloat(s3.xyz);
    shade_params.back_face_weight = asfloat(s3.w);

    RayDesc primary_ray;
    primary_ray.Origin = probe_pos;
    primary_ray.Direction = ray_dir;
    primary_ray.TMin = 0.002;
    primary_ray.TMax = max_ray_dist;

    RayQuery<RAY_FLAG_NONE> rq;
    rq.TraceRayInline(g_tlas, RAY_FLAG_NONE, 0xFFu, primary_ray);
    while (rq.Proceed()) {
        if (rq.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            rq.CommitNonOpaqueTriangleHit();
        }
    }

    bool did_hit = (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT);
    float4 shaded;

    if (!did_hit) {
        if (is_valid_handle(pc.sky_cube_tex_handle) && is_valid_handle(pc.linear_sampler_handle)) {
            float3 sky_rgb = sample_bindless_cube_lod(
                g_cubemaps,
                g_samplers,
                pc.sky_cube_tex_handle,
                pc.linear_sampler_handle,
                ray_dir,
                0.0,
                float4(0.0, 0.0, 0.0, 1.0)
            ).rgb;
            shaded = float4(max(sky_rgb, float3(0.0)) * max(shade_params.sky_intensity, 0.0), max_ray_dist);
        } else {
            DdgiHitInfo miss_info;
            miss_info.hit = false;
            miss_info.t = max_ray_dist;
            miss_info.world_pos = probe_pos + ray_dir * max_ray_dist;
            miss_info.world_normal = -ray_dir;
            miss_info.albedo = float3(0.0);
            miss_info.emissive = float3(0.0);
            miss_info.material_id = 0u;
            miss_info.back_face = false;
            shaded = ddgi_shade_hit(miss_info, ray_dir, shade_params);
        }
    } else {
        float hit_t = rq.CommittedRayT();
        float3 hit_pos = probe_pos + ray_dir * hit_t;
        uint inst_idx = rq.CommittedInstanceIndex();
        uint prim_idx = rq.CommittedPrimitiveIndex();
        uint material_id = rq.CommittedInstanceID();
        uint tri_offset = 0u;
        uint inst_flags = 0u;

        if (is_valid_handle(pc.instance_meta_buf_handle)) {
            uint4 inst_meta = g_storage_buffers[NonUniformResourceIndex(pc.instance_meta_buf_handle)].Load4(inst_idx * 16u);
            material_id = inst_meta.x;
            tri_offset = inst_meta.y;
            inst_flags = inst_meta.z;
        }

        float3 world_normal = -ray_dir;
        if (is_valid_handle(pc.tri_normals_buf_handle)) {
            uint4 n_raw = g_storage_buffers[NonUniformResourceIndex(pc.tri_normals_buf_handle)].Load4((tri_offset + prim_idx) * 16u);
            float3 n = asfloat(n_raw.xyz);
            float n_len_sq = dot(n, n);
            if (all(isfinite(n)) && n_len_sq > 1e-8) {
                world_normal = n * rsqrt(n_len_sq);
            }
        }

        bool two_sided = (inst_flags & 2u) != 0u;
        bool is_backface = !two_sided && !rq.CommittedTriangleFrontFace();
        if (two_sided && dot(world_normal, ray_dir) > 0.0) {
            world_normal = -world_normal;
        }

        if (is_backface) {
            DdgiHitInfo bf_info;
            bf_info.hit = true;
            bf_info.t = hit_t;
            bf_info.world_pos = hit_pos;
            bf_info.world_normal = world_normal;
            bf_info.albedo = float3(0.0);
            bf_info.emissive = float3(0.0);
            bf_info.material_id = material_id;
            bf_info.back_face = true;
            shaded = ddgi_shade_hit(bf_info, ray_dir, shade_params);
        } else {
            uint mat_off = material_id * 256u;
            float4 base_color = asfloat(g_materials.Load4(mat_off + 0u));
            float4 emissive_strength = asfloat(g_materials.Load4(mat_off + 16u));

            DdgiHitInfo hit_info;
            hit_info.hit = true;
            hit_info.t = hit_t;
            hit_info.world_pos = hit_pos;
            hit_info.world_normal = world_normal;
            hit_info.albedo = clamp(base_color.rgb, float3(0.0), float3(1.0));
            hit_info.emissive = max(emissive_strength.rgb * max(emissive_strength.a, 0.0), float3(0.0));
            hit_info.material_id = material_id;
            hit_info.back_face = false;

            DdgiShadeParams hit_shade_params = shade_params;
            if (shade_params.sun_intensity > 1e-4) {
                float3 sun_l = normalize(shade_params.sun_dir);
                if (dot(hit_info.world_normal, sun_l) > 0.0) {
                    RayDesc shadow_ray;
                    shadow_ray.Origin = hit_info.world_pos + hit_info.world_normal * 0.01;
                    shadow_ray.Direction = sun_l;
                    shadow_ray.TMin = 0.002;
                    shadow_ray.TMax = max_ray_dist;

                    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> sq;
                    sq.TraceRayInline(
                        g_tlas,
                        RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE,
                        0xFFu,
                        shadow_ray
                    );
                    sq.Proceed();
                    if (sq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
                        hit_shade_params.sun_intensity = 0.0;
                    }
                }
            }

            float3 prev_indirect = float3(0.0);
            if (history_valid && multi_bounce_weight > 1e-4
                && is_valid_handle(pc.irr_prev_tex_handle)
                && is_valid_handle(pc.vis_prev_tex_handle)
                && is_valid_handle(pc.linear_sampler_handle)) {
                IndirectDiffuseSample prev_gi = eval_ddgi_indirect_diffuse(
                    g_textures,
                    g_samplers,
                    g_storage_buffers,
                    pc.irr_prev_tex_handle,
                    pc.vis_prev_tex_handle,
                    pc.linear_sampler_handle,
                    pc.probe_meta_buf_handle,
                    hit_info.world_pos,
                    hit_info.world_normal,
                    -ray_dir,
                    origin_ws,
                    probe_spacing,
                    probe_counts,
                    scroll_offset,
                    normal_bias,
                    view_bias
                );
                prev_indirect = prev_gi.irradiance * prev_gi.confidence;
            }

            shaded = ddgi_shade_hit_with_indirect(
                hit_info,
                ray_dir,
                hit_shade_params,
                prev_indirect,
                multi_bounce_weight
            );
        }
    }

    if (!all(isfinite(shaded))) {
        shaded = float4(0.0, 0.0, 0.0, max_ray_dist);
    }

    uint out_idx = (probe_idx * rays_per_probe + ray_idx) * 16u;
    g_storage_buffers[NonUniformResourceIndex(pc.ray_payload_buf_handle)].Store4(out_idx, asuint(shaded));
}
