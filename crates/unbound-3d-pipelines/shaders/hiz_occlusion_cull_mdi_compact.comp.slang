import unbound.bindless;
import unbound.camera;

static const uint CULL_FLAG_DISABLE_OCCLUSION = 1u << 0u;

struct HiZCullPushConstants {
    uint params_buf_handle;
    uint pass_index;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]]
ConstantBuffer<HiZCullPushConstants> pc;

[[vk::binding(0, 0)]]
Texture2D bindless_textures[];

[[vk::binding(1, 0)]]
SamplerState bindless_samplers[];

[[vk::binding(2, 0)]]
RWByteAddressBuffer bindless_storage_buffers[];

float4 transform_point(float4 c0, float4 c1, float4 c2, float4 c3, float3 p) {
    return c0 * p.x + c1 * p.y + c2 * p.z + c3;
}

bool is_finite_float3(float3 v) {
    return !any(isnan(v)) && !any(isinf(v));
}

bool is_finite_float4(float4 v) {
    return !any(isnan(v)) && !any(isinf(v));
}

bool is_frustum_visible(
    float3 aabb_min,
    float3 aabb_max,
    float4 c0,
    float4 c1,
    float4 c2,
    float4 c3
) {
    if (!is_finite_float3(aabb_min) || !is_finite_float3(aabb_max) || any(aabb_max < aabb_min)) {
        return true;
    }

    uint out_left = 0u;
    uint out_right = 0u;
    uint out_bottom = 0u;
    uint out_top = 0u;
    uint out_far = 0u;
    uint out_near = 0u;
    uint behind_w = 0u;

    for (uint corner = 0u; corner < 8u; ++corner) {
        float3 p = float3(
            ((corner & 1u) != 0u) ? aabb_max.x : aabb_min.x,
            ((corner & 2u) != 0u) ? aabb_max.y : aabb_min.y,
            ((corner & 4u) != 0u) ? aabb_max.z : aabb_min.z
        );
        float4 clip = transform_point(c0, c1, c2, c3, p);
        if (!is_finite_float4(clip)) {
            return true;
        }
        if (clip.x < -clip.w) { out_left += 1u; }
        if (clip.x > clip.w) { out_right += 1u; }
        if (clip.y < -clip.w) { out_bottom += 1u; }
        if (clip.y > clip.w) { out_top += 1u; }
        if (clip.z < 0.0) { out_far += 1u; }
        if (clip.z > clip.w) { out_near += 1u; }
        if (clip.w <= 0.0) { behind_w += 1u; }
    }

    if (out_left == 8u || out_right == 8u || out_bottom == 8u || out_top == 8u
        || out_far == 8u || out_near == 8u || behind_w == 8u) {
        return false;
    }
    return true;
}

bool is_hiz_occluded(
    float3 aabb_min,
    float3 aabb_max,
    float4 h0,
    float4 h1,
    float4 h2,
    float4 h3,
    uint viewport_width,
    uint viewport_height,
    uint hiz_mip_count,
    uint hiz_tex_handle,
    uint hiz_sampler_handle
) {
    if (!is_finite_float3(aabb_min) || !is_finite_float3(aabb_max) || any(aabb_max < aabb_min)) {
        return false;
    }
    if (!is_valid_handle(hiz_tex_handle) || !is_valid_handle(hiz_sampler_handle)
        || hiz_mip_count == 0u || viewport_width == 0u || viewport_height == 0u) {
        return false;
    }

    float2 min_uv = float2(1e30, 1e30);
    float2 max_uv = float2(-1e30, -1e30);
    float max_z = -1e30;

    for (uint corner = 0u; corner < 8u; ++corner) {
        float3 p = float3(
            ((corner & 1u) != 0u) ? aabb_max.x : aabb_min.x,
            ((corner & 2u) != 0u) ? aabb_max.y : aabb_min.y,
            ((corner & 4u) != 0u) ? aabb_max.z : aabb_min.z
        );
        float4 clip = transform_point(h0, h1, h2, h3, p);
        if (!is_finite_float4(clip) || clip.w <= 1e-6) {
            return false;
        }
        float inv_w = 1.0 / clip.w;
        float3 ndc = clip.xyz * inv_w;
        float2 uv = ndc_to_uv(ndc.xy);
        min_uv = min(min_uv, uv);
        max_uv = max(max_uv, uv);
        max_z = max(max_z, ndc.z);
    }

    if (max_uv.x < 0.0 || min_uv.x > 1.0 || max_uv.y < 0.0 || min_uv.y > 1.0) {
        return false;
    }
    if (max_z >= 1.0) {
        return false;
    }

    float2 clamped_min_uv = saturate(min_uv);
    float2 clamped_max_uv = saturate(max_uv);
    float aabb_max_z = saturate(max_z);

    float2 extent_px = (clamped_max_uv - clamped_min_uv)
        * float2(float(viewport_width), float(viewport_height));
    float max_extent = max(extent_px.x, extent_px.y);
    float raw_mip = (max_extent <= 1.0) ? 0.0 : ceil(log2(max_extent));
    float mip = clamp(raw_mip, 0.0, float(hiz_mip_count - 1u));

    Texture2D hiz_tex = bindless_textures[NonUniformResourceIndex(hiz_tex_handle)];
    SamplerState hiz_samp = bindless_samplers[NonUniformResourceIndex(hiz_sampler_handle)];

    float d00 = hiz_tex.SampleLevel(hiz_samp, float2(clamped_min_uv.x, clamped_min_uv.y), mip).r;
    float d10 = hiz_tex.SampleLevel(hiz_samp, float2(clamped_max_uv.x, clamped_min_uv.y), mip).r;
    float d01 = hiz_tex.SampleLevel(hiz_samp, float2(clamped_min_uv.x, clamped_max_uv.y), mip).r;
    float d11 = hiz_tex.SampleLevel(hiz_samp, float2(clamped_max_uv.x, clamped_max_uv.y), mip).r;
    float hiz_min_z = min(min(d00, d10), min(d01, d11));

    if (isnan(hiz_min_z) || isinf(hiz_min_z)) {
        return false;
    }

    return aabb_max_z < hiz_min_z;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (!is_valid_handle(pc.params_buf_handle)) {
        return;
    }

    RWByteAddressBuffer params_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.params_buf_handle)];

    uint4 dims_and_count = params_buf.Load4(128u);
    uint viewport_width = dims_and_count.x;
    uint viewport_height = dims_and_count.y;
    uint hiz_mip_count = dims_and_count.z;
    uint instance_count = dims_and_count.w;

    uint idx = gid.x;
    if (idx >= instance_count) {
        return;
    }

    uint4 handles0 = params_buf.Load4(144u);
    uint instances_buf_handle = handles0.x;
    uint templates_buf_handle = handles0.y;
    uint buckets_buf_handle = handles0.z;
    uint indirect_cmds_buf_handle = handles0.w;

    uint4 handles1 = params_buf.Load4(160u);
    uint batch_counters_buf_handle = handles1.x;
    uint visible_meta_buf_handle = handles1.y;
    uint visibility_bitset_buf_handle = handles1.z;
    uint frustum_bitset_buf_handle = handles1.w;

    uint4 tail0 = params_buf.Load4(176u);
    uint hiz_tex_handle = tail0.x;
    uint hiz_sampler_handle = tail0.y;
    uint history_valid = tail0.z;
    uint layer_mask_filter = tail0.w;

    uint4 tail1 = params_buf.Load4(192u);
    uint batch_count = tail1.x;

    if (!is_valid_handle(instances_buf_handle) || !is_valid_handle(templates_buf_handle)
        || !is_valid_handle(buckets_buf_handle) || !is_valid_handle(indirect_cmds_buf_handle)
        || !is_valid_handle(batch_counters_buf_handle)) {
        return;
    }

    RWByteAddressBuffer instances_buf =
        bindless_storage_buffers[NonUniformResourceIndex(instances_buf_handle)];
    uint inst_byte = idx * 64u;
    uint4 w0 = instances_buf.Load4(inst_byte + 0u);
    uint4 w1 = instances_buf.Load4(inst_byte + 16u);
    uint4 w3 = instances_buf.Load4(inst_byte + 48u);

    float3 aabb_min = asfloat(w0.xyz);
    uint mesh_template_id = w0.w;
    float3 aabb_max = asfloat(w1.xyz);
    uint instance_data_idx = w1.w;
    uint cull_flags = w3.x;
    uint layer_mask_low32 = w3.y;
    uint material_slot = w3.z;
    uint bucket_idx = w3.w;

    if (bucket_idx >= batch_count) {
        return;
    }

    if (layer_mask_filter != 0xFFFFFFFFu && (layer_mask_low32 & layer_mask_filter) == 0u) {
        return;
    }

    float4 f0 = asfloat(params_buf.Load4(64u));
    float4 f1 = asfloat(params_buf.Load4(80u));
    float4 f2 = asfloat(params_buf.Load4(96u));
    float4 f3 = asfloat(params_buf.Load4(112u));

    if (!is_frustum_visible(aabb_min, aabb_max, f0, f1, f2, f3)) {
        return;
    }

    uint word_idx = idx >> 5u;
    uint bit_mask = 1u << (idx & 31u);

    if (is_valid_handle(frustum_bitset_buf_handle)) {
        RWByteAddressBuffer frustum_buf =
            bindless_storage_buffers[NonUniformResourceIndex(frustum_bitset_buf_handle)];
        uint prev_f = 0u;
        frustum_buf.InterlockedOr(word_idx * 4u, bit_mask, prev_f);
    }

    RWByteAddressBuffer buckets_buf =
        bindless_storage_buffers[NonUniformResourceIndex(buckets_buf_handle)];
    uint4 bucket_raw = buckets_buf.Load4(bucket_idx * 16u);
    uint cmd_offset = bucket_raw.x;
    uint max_draws = bucket_raw.y;
    uint count_offset = bucket_raw.z;
    uint counter_base_byte = count_offset * 4u;

    RWByteAddressBuffer batch_counters_buf =
        bindless_storage_buffers[NonUniformResourceIndex(batch_counters_buf_handle)];
    uint prev_frustum = 0u;
    batch_counters_buf.InterlockedAdd(counter_base_byte + 8u, 1u, prev_frustum);

    bool occluded = false;
    if (history_valid != 0u && (cull_flags & CULL_FLAG_DISABLE_OCCLUSION) == 0u) {
        float4 h0 = asfloat(params_buf.Load4(0u));
        float4 h1 = asfloat(params_buf.Load4(16u));
        float4 h2 = asfloat(params_buf.Load4(32u));
        float4 h3 = asfloat(params_buf.Load4(48u));
        occluded = is_hiz_occluded(
            aabb_min,
            aabb_max,
            h0,
            h1,
            h2,
            h3,
            viewport_width,
            viewport_height,
            hiz_mip_count,
            hiz_tex_handle,
            hiz_sampler_handle
        );
    }

    if (occluded) {
        uint prev_occ = 0u;
        batch_counters_buf.InterlockedAdd(counter_base_byte + 12u, 1u, prev_occ);
        return;
    }

    if (is_valid_handle(visibility_bitset_buf_handle)) {
        RWByteAddressBuffer visibility_buf =
            bindless_storage_buffers[NonUniformResourceIndex(visibility_bitset_buf_handle)];
        uint prev_v = 0u;
        visibility_buf.InterlockedOr(word_idx * 4u, bit_mask, prev_v);
    }

    uint local_idx = 0u;
    batch_counters_buf.InterlockedAdd(counter_base_byte, 1u, local_idx);
    if (local_idx < max_draws) {
        RWByteAddressBuffer templates_buf =
            bindless_storage_buffers[NonUniformResourceIndex(templates_buf_handle)];
        RWByteAddressBuffer indirect_cmds_buf =
            bindless_storage_buffers[NonUniformResourceIndex(indirect_cmds_buf_handle)];

        uint tmpl_byte = mesh_template_id * 20u;
        uint index_count = templates_buf.Load(tmpl_byte + 0u);
        uint tmpl_inst_count = templates_buf.Load(tmpl_byte + 4u);
        uint draw_inst_count = (tmpl_inst_count == 0u) ? 1u : tmpl_inst_count;
        uint first_index = templates_buf.Load(tmpl_byte + 8u);
        uint vertex_offset = templates_buf.Load(tmpl_byte + 12u);

        uint dst_slot = cmd_offset + local_idx;
        uint dst_byte = dst_slot * 20u;
        indirect_cmds_buf.Store4(
            dst_byte,
            uint4(index_count, draw_inst_count, first_index, vertex_offset)
        );
        indirect_cmds_buf.Store(dst_byte + 16u, instance_data_idx);

        if (is_valid_handle(visible_meta_buf_handle)) {
            RWByteAddressBuffer visible_meta_buf =
                bindless_storage_buffers[NonUniformResourceIndex(visible_meta_buf_handle)];
            visible_meta_buf.Store4(
                dst_slot * 16u,
                uint4(instance_data_idx, idx, material_slot, bucket_idx)
            );
        }
    } else {
        uint prev_ovf = 0u;
        batch_counters_buf.InterlockedAdd(counter_base_byte + 4u, 1u, prev_ovf);
    }
}
