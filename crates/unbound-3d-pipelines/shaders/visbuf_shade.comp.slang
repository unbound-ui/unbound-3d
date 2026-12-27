import unbound.bindless;
import unbound.lighting;

static const float PI = 3.14159265359;
static const uint BINDLESS_PBR_MAT_FLAG_UNLIT = 1u << 1u;

struct VisbufShadePushConstants {
    uint visbuf_tex_handle;
    uint hdr_out_storage_handle;
    uint frame_globals_buf_handle;
    uint material_buf_handle;
    uint instance_data_buf_handle;
    uint meshlets_buf_handle;
    uint vertices_buf_handle;
    uint cluster_indices_buf_handle;
    uint viewport_width;
    uint viewport_height;
    uint material_count;
    uint default_material_slot;
    float clear_r;
    float clear_g;
    float clear_b;
    float clear_a;
};

[[vk::push_constant]]
ConstantBuffer<VisbufShadePushConstants> pc;

[[vk::binding(0, 0)]]
Texture2D<float4> bindless_textures[];

[[vk::binding(0, 0)]]
Texture2D<uint2> bindless_uint2_textures[];

[[vk::binding(1, 0)]]
SamplerState bindless_samplers[];

[[vk::binding(2, 0)]]
ByteAddressBuffer bindless_storage_buffers[];

[[vk::binding(6, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2D<float4> bindless_storage_images_2d[];

struct LoadedVertex {
    float3 position;
    float3 normal;
    float4 tangent;
    float2 uv0;
    float3 color;
};

LoadedVertex load_pbr_vertex(ByteAddressBuffer vbuf, uint vertex_index) {
    uint base = vertex_index * 64u;
    float4 d0 = asfloat(vbuf.Load4(base + 0u));
    float4 d1 = asfloat(vbuf.Load4(base + 16u));
    float4 d2 = asfloat(vbuf.Load4(base + 32u));
    float4 d3 = asfloat(vbuf.Load4(base + 48u));

    LoadedVertex v;
    v.position = d0.xyz;
    v.normal = float3(d0.w, d1.x, d1.y);
    v.tangent = float4(d1.z, d1.w, d2.x, d2.y);
    v.uv0 = float2(d2.z, d2.w);
    v.color = d3.xyz;
    return v;
}

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float ndotx, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-6);
}

float geometry_smith(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatch_thread_id : SV_DispatchThreadID) {
    uint px = dispatch_thread_id.x;
    uint py = dispatch_thread_id.y;
    if (px >= pc.viewport_width || py >= pc.viewport_height) {
        return;
    }
    if (!is_valid_handle(pc.hdr_out_storage_handle)) {
        return;
    }

    float4 clear_rgba = float4(pc.clear_r, pc.clear_g, pc.clear_b, pc.clear_a);
    if (!is_valid_handle(pc.visbuf_tex_handle)
        || !is_valid_handle(pc.frame_globals_buf_handle)
        || !is_valid_handle(pc.instance_data_buf_handle)
        || !is_valid_handle(pc.meshlets_buf_handle)
        || !is_valid_handle(pc.vertices_buf_handle)
        || !is_valid_handle(pc.cluster_indices_buf_handle))
    {
        bindless_storage_images_2d[NonUniformResourceIndex(pc.hdr_out_storage_handle)][int2(px, py)] =
            clear_rgba;
        return;
    }

    uint2 packed_id =
        bindless_uint2_textures[NonUniformResourceIndex(pc.visbuf_tex_handle)].Load(int3(px, py, 0));
    if ((packed_id.x & 1u) == 0u) {
        bindless_storage_images_2d[NonUniformResourceIndex(pc.hdr_out_storage_handle)][int2(px, py)] =
            clear_rgba;
        return;
    }

    uint primitive_id = (packed_id.x >> 1u) & 0x7FFu;
    uint cluster_id = (packed_id.x >> 12u) & 0xFFFFFu;
    uint instance_id = packed_id.y & 0xFFFFu;
    uint raw_material_slot = (packed_id.y >> 16u) & 0xFFFFu;

    ByteAddressBuffer meshlets_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.meshlets_buf_handle)];
    uint4 mdesc = meshlets_buf.Load4(cluster_id * 16u);
    uint tri_offset = mdesc.y;

    ByteAddressBuffer idx_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.cluster_indices_buf_handle)];
    uint tri_base_byte = (tri_offset + primitive_id * 3u) * 4u;
    uint i0 = idx_buf.Load(tri_base_byte + 0u) & 0x01FFFFFFu;
    uint i1 = idx_buf.Load(tri_base_byte + 4u) & 0x01FFFFFFu;
    uint i2 = idx_buf.Load(tri_base_byte + 8u) & 0x01FFFFFFu;

    ByteAddressBuffer vbuf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.vertices_buf_handle)];
    LoadedVertex v0 = load_pbr_vertex(vbuf, i0);
    LoadedVertex v1 = load_pbr_vertex(vbuf, i1);
    LoadedVertex v2 = load_pbr_vertex(vbuf, i2);

    ByteAddressBuffer inst_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.instance_data_buf_handle)];
    uint inst_base = instance_id * 96u;
    float4 m0 = asfloat(inst_buf.Load4(inst_base + 0u));
    float4 m1 = asfloat(inst_buf.Load4(inst_base + 16u));
    float4 m2 = asfloat(inst_buf.Load4(inst_base + 32u));
    float4 m3 = asfloat(inst_buf.Load4(inst_base + 48u));
    float4 inst_color = asfloat(inst_buf.Load4(inst_base + 64u));

    float4 w0 = m0 * v0.position.x + m1 * v0.position.y + m2 * v0.position.z + m3;
    float4 w1 = m0 * v1.position.x + m1 * v1.position.y + m2 * v1.position.z + m3;
    float4 w2 = m0 * v2.position.x + m1 * v2.position.y + m2 * v2.position.z + m3;

    ByteAddressBuffer globals_buf =
        bindless_storage_buffers[NonUniformResourceIndex(pc.frame_globals_buf_handle)];
    float4 vp0 = asfloat(globals_buf.Load4(0u));
    float4 vp1 = asfloat(globals_buf.Load4(16u));
    float4 vp2 = asfloat(globals_buf.Load4(32u));
    float4 vp3 = asfloat(globals_buf.Load4(48u));
    float4 camera_pos_exposure = asfloat(globals_buf.Load4(64u));
    float4 sun_dir_intensity = asfloat(globals_buf.Load4(80u));
    float4 sun_color_ambient = asfloat(globals_buf.Load4(96u));
    float4 ambient_sky = asfloat(globals_buf.Load4(112u));
    float4 ambient_ground = asfloat(globals_buf.Load4(128u));
    uint4 buf_handles = globals_buf.Load4(144u);
    uint default_sampler = buf_handles.w;

    float4 c0 = vp0 * w0.x + vp1 * w0.y + vp2 * w0.z + vp3 * w0.w;
    float4 c1 = vp0 * w1.x + vp1 * w1.y + vp2 * w1.z + vp3 * w1.w;
    float4 c2 = vp0 * w2.x + vp1 * w2.y + vp2 * w2.z + vp3 * w2.w;

    float inv_w0 = 1.0 / ((abs(c0.w) > 1e-6) ? c0.w : 1e-6);
    float inv_w1 = 1.0 / ((abs(c1.w) > 1e-6) ? c1.w : 1e-6);
    float inv_w2 = 1.0 / ((abs(c2.w) > 1e-6) ? c2.w : 1e-6);

    float2 ndc0 = c0.xy * inv_w0;
    float2 ndc1 = c1.xy * inv_w1;
    float2 ndc2 = c2.xy * inv_w2;

    float2 pixel_uv = (float2(float(px), float(py)) + 0.5)
        / float2(float(pc.viewport_width), float(pc.viewport_height));
    float2 ndc_p = pixel_uv * 2.0 - 1.0;

    float2 e0 = ndc1 - ndc0;
    float2 e1 = ndc2 - ndc0;
    float2 ep = ndc_p - ndc0;
    float area = e0.x * e1.y - e0.y * e1.x;

    float3 screen_bary = float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    if (abs(area) > 1e-10) {
        float l1 = (ep.x * e1.y - ep.y * e1.x) / area;
        float l2 = (e0.x * ep.y - e0.y * ep.x) / area;
        float l0 = 1.0 - l1 - l2;
        screen_bary = float3(l0, l1, l2);
    }

    float3 persp = screen_bary * float3(inv_w0, inv_w1, inv_w2);
    float persp_sum = persp.x + persp.y + persp.z;
    float3 bary = (abs(persp_sum) > 1e-10) ? (persp / persp_sum) : float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);

    float3 world_pos = w0.xyz * bary.x + w1.xyz * bary.y + w2.xyz * bary.z;
    float3 local_normal = v0.normal * bary.x + v1.normal * bary.y + v2.normal * bary.z;
    float4 local_tangent = v0.tangent * bary.x + v1.tangent * bary.y + v2.tangent * bary.z;
    float2 uv0 = v0.uv0 * bary.x + v1.uv0 * bary.y + v2.uv0 * bary.z;
    float3 vcolor = v0.color * bary.x + v1.color * bary.y + v2.color * bary.z;

    float3 mc0 = m0.xyz;
    float3 mc1 = m1.xyz;
    float3 mc2 = m2.xyz;
    float3 n0 = cross(mc1, mc2);
    float3 n1 = cross(mc2, mc0);
    float3 n2 = cross(mc0, mc1);
    float det_sign = (dot(mc0, n0) < 0.0) ? -1.0 : 1.0;
    float3 world_normal = (n0 * local_normal.x + n1 * local_normal.y + n2 * local_normal.z) * det_sign;
    float3 world_tangent = mc0 * local_tangent.x + mc1 * local_tangent.y + mc2 * local_tangent.z;

    float4 base_color_factor = float4(1.0, 1.0, 1.0, 1.0);
    float4 emissive_and_cutoff = float4(0.0, 0.0, 0.0, 0.5);
    float4 pbr_factors = float4(0.0, 0.5, 1.0, 1.0);
    uint4 tex_handles = uint4(
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE
    );
    uint4 samp_flags = uint4(
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        0u
    );

    if (is_valid_handle(pc.material_buf_handle) && pc.material_count > 0u) {
        uint mat_slot = (raw_material_slot < pc.material_count)
            ? raw_material_slot
            : min(pc.default_material_slot, pc.material_count - 1u);
        ByteAddressBuffer mat_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.material_buf_handle)];
        uint mat_base = mat_slot * 80u;
        base_color_factor = asfloat(mat_buf.Load4(mat_base + 0u));
        emissive_and_cutoff = asfloat(mat_buf.Load4(mat_base + 16u));
        pbr_factors = asfloat(mat_buf.Load4(mat_base + 32u));
        tex_handles = mat_buf.Load4(mat_base + 48u);
        samp_flags = mat_buf.Load4(mat_base + 64u);
    }

    uint albedo_samp = is_valid_handle(samp_flags.x) ? samp_flags.x : default_sampler;
    uint normal_samp = is_valid_handle(samp_flags.y) ? samp_flags.y : default_sampler;
    uint orm_samp = is_valid_handle(samp_flags.z) ? samp_flags.z : default_sampler;
    uint mat_flags = samp_flags.w;

    float4 albedo_tex = sample_bindless_2d_lod(
        bindless_textures,
        bindless_samplers,
        tex_handles.x,
        albedo_samp,
        uv0,
        0.0,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float alpha = saturate(base_color_factor.a * albedo_tex.a * inst_color.a);
    float3 base_color = max(
        base_color_factor.rgb * albedo_tex.rgb * vcolor * inst_color.rgb,
        float3(0.0, 0.0, 0.0)
    );

    float4 orm_tex = sample_bindless_2d_lod(
        bindless_textures,
        bindless_samplers,
        tex_handles.z,
        orm_samp,
        uv0,
        0.0,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float metallic = saturate(pbr_factors.x * orm_tex.b);
    float roughness = clamp(pbr_factors.y * orm_tex.g, 0.04, 1.0);
    float ao = lerp(1.0, saturate(orm_tex.r), saturate(pbr_factors.z));

    float4 emissive_tex = sample_bindless_2d_lod(
        bindless_textures,
        bindless_samplers,
        tex_handles.w,
        albedo_samp,
        uv0,
        0.0,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float3 emissive = max(emissive_and_cutoff.rgb * emissive_tex.rgb, float3(0.0, 0.0, 0.0));

    float3 final_rgb;
    if ((mat_flags & BINDLESS_PBR_MAT_FLAG_UNLIT) != 0u) {
        final_rgb = (base_color + emissive) * max(camera_pos_exposure.w, 0.0);
    } else {
        float3 n = safe_normalize(world_normal, float3(0.0, 1.0, 0.0));
        if (is_valid_handle(tex_handles.y) && is_valid_handle(normal_samp)) {
            float3 t = safe_normalize(
                world_tangent - n * dot(world_tangent, n),
                float3(1.0, 0.0, 0.0)
            );
            float3 b = cross(n, t) * ((local_tangent.w * det_sign < 0.0) ? -1.0 : 1.0);
            float3 map_n = sample_bindless_2d_lod(
                bindless_textures,
                bindless_samplers,
                tex_handles.y,
                normal_samp,
                uv0,
                0.0,
                float4(0.5, 0.5, 1.0, 1.0)
            ).xyz * 2.0 - 1.0;
            map_n.xy *= pbr_factors.w;
            n = safe_normalize(t * map_n.x + b * map_n.y + n * map_n.z, n);
        }

        float3 v = safe_normalize(camera_pos_exposure.xyz - world_pos, float3(0.0, 0.0, 1.0));
        float3 l = safe_normalize(sun_dir_intensity.xyz, float3(0.0, 1.0, 0.0));
        float3 h = safe_normalize(v + l, n);

        float ndotv = max(dot(n, v), 1e-4);
        float ndotl = max(dot(n, l), 0.0);
        float ndoth = max(dot(n, h), 0.0);
        float hdotv = max(dot(h, v), 0.0);

        float3 f0 = lerp(float3(0.04, 0.04, 0.04), base_color, metallic);
        float3 fresnel = fresnel_schlick(hdotv, f0);
        float ndf = distribution_ggx(ndoth, roughness);
        float geom = geometry_smith(ndotv, ndotl, roughness);
        float3 specular = (ndf * geom * fresnel) / max(4.0 * ndotv * ndotl, 1e-4);
        float3 kd = (float3(1.0, 1.0, 1.0) - fresnel) * (1.0 - metallic);
        float3 diffuse = kd * base_color / PI;

        float3 sun_radiance = max(sun_color_ambient.rgb, float3(0.0, 0.0, 0.0))
            * max(sun_dir_intensity.w, 0.0);
        float3 direct_rgb = (diffuse + specular) * sun_radiance * ndotl;

        float hemi = saturate(n.y * 0.5 + 0.5);
        float3 hemi_color = lerp(ambient_ground.rgb, ambient_sky.rgb, hemi);
        float3 ambient_rgb = hemi_color
            * max(sun_color_ambient.w, 0.0)
            * ao
            * (base_color * (1.0 - metallic) + f0 * 0.25);

        final_rgb = (direct_rgb + ambient_rgb + emissive) * max(camera_pos_exposure.w, 0.0);
    }

    if (any(isnan(final_rgb)) || any(isinf(final_rgb))) {
        final_rgb = float3(0.0, 0.0, 0.0);
    }
    bindless_storage_images_2d[NonUniformResourceIndex(pc.hdr_out_storage_handle)][int2(px, py)] =
        float4(max(final_rgb, float3(0.0, 0.0, 0.0)), alpha);
}
