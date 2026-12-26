import unbound.bindless;
import unbound.camera;
import unbound.csm_shadow;
import unbound.gi;
import unbound.height_fog;
import unbound.lighting;
import unbound.volumetric_fog;

[[vk::binding(0, 0)]] Texture2D g_textures_2d[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];
[[vk::binding(2, 0)]] ByteAddressBuffer g_buffers[];
[[vk::binding(5, 0)]] Texture3D g_textures_3d[];
[[vk::binding(7, 0)]] RWTexture3D<float4> g_rw_3d[];

struct InjectPushConstants {
    VolumetricFogDispatchParams dispatch;
    uint4 buf_handles;
    uint4 aux_handles;
    uint4 extra_handles;
};

static const uint VOL_FOG_FLAG_USE_DDGI = 1u << 4u;
static const uint VOL_FOG_FLAG_USE_CLOUD_SHADOW = 1u << 5u;
static const uint CLOUD_SHADOW_FLAG_ENABLED = 1u << 0u;
static const uint DDGI_COUPLING_FLAG_VALID = 1u << 0u;
static const uint DDGI_COUPLING_FLAG_HAS_PROBE_META = 1u << 1u;

struct VolumetricFogDdgiCouplingParams {
    uint volume_params_buf_handle;
    uint probe_meta_buf_handle;
    uint irradiance_tex_handle;
    uint visibility_tex_handle;
    uint linear_sampler_handle;
    uint flags;
    float gi_indirect_weight;
    float _pad0;
};

[[vk::push_constant]] InjectPushConstants pc;

float sample_volumetric_cloud_shadow(uint binding_buf_handle, float3 world_pos) {
    if (!is_valid_handle(binding_buf_handle)) {
        return 1.0;
    }
    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(binding_buf_handle)];
    uint4 tail = buf.Load4(128u);
    uint shadow_tex_handle = tail.x;
    uint linear_sampler_handle = tail.y;
    uint cs_flags = tail.z;
    float intensity = saturate(asfloat(tail.w));
    if ((cs_flags & CLOUD_SHADOW_FLAG_ENABLED) == 0u
        || !is_valid_handle(shadow_tex_handle)
        || !is_valid_handle(linear_sampler_handle)
        || !isfinite(intensity)
        || intensity <= 0.0) {
        return 1.0;
    }

    float4 c0 = asfloat(buf.Load4(0u));
    float4 c1 = asfloat(buf.Load4(16u));
    float4 c2 = asfloat(buf.Load4(32u));
    float4 c3 = asfloat(buf.Load4(48u));
    float2 uv = float2(
        c0.x * world_pos.x + c1.x * world_pos.y + c2.x * world_pos.z + c3.x,
        c0.y * world_pos.x + c1.y * world_pos.y + c2.y * world_pos.z + c3.y
    );
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) {
        return 1.0;
    }

    float raw_t = sample_bindless_2d_lod(
        g_textures_2d,
        g_samplers,
        shadow_tex_handle,
        linear_sampler_handle,
        uv,
        0.0,
        float4(1.0, 0.0, 1.0, 1.0)
    ).r;
    if (!isfinite(raw_t)) {
        return 1.0;
    }

    float4 basis_right_and_edge_fade = asfloat(buf.Load4(80u));
    float4 sun_dir_and_min_t = asfloat(buf.Load4(112u));
    float min_t = saturate(sun_dir_and_min_t.w);
    float edge_fade = clamp(basis_right_and_edge_fade.w, 1e-4, 0.5);
    float edge_dist = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    float edge_weight = smoothstep(0.0, edge_fade, edge_dist);
    float clamped_t = clamp(raw_t, min_t, 1.0);
    return lerp(1.0, clamped_t, edge_weight * intensity);
}

float linear_depth_to_reverse_z(CameraUniform cam, float linear_depth) {
    float n = max(cam.clip_and_viewport.x, 1e-5);
    float f = max(cam.clip_and_viewport.y, n + 1e-4);
    float z = clamp(linear_depth, n, f);
    return saturate(((n * f) / z - n) / max(f - n, 1e-5));
}

[shader("compute")]
[numthreads(8, 8, 4)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint cam_buf = pc.buf_handles.x;
    uint fog_buf = pc.buf_handles.y;
    uint hf_buf = pc.buf_handles.z;
    uint light_buf = pc.buf_handles.w;
    uint csm_buf = pc.aux_handles.x;
    uint csm_atlas_tex = pc.aux_handles.y;
    uint linear_sampler = pc.aux_handles.z;
    uint dst_rw3d = pc.aux_handles.w;
    uint shadow_sampler = pc.extra_handles.x;
    uint history_prev_tex = pc.extra_handles.y;
    uint noise_tex = pc.extra_handles.z;
    uint ddgi_coupling_buf = pc.extra_handles.w;

    if (!is_valid_handle(cam_buf) || !is_valid_handle(fog_buf) || !is_valid_handle(dst_rw3d)) {
        return;
    }

    VolumetricFogParams fog_p = g_buffers[NonUniformResourceIndex(fog_buf)].Load<VolumetricFogParams>(0);
    uint grid_w = max(uint(fog_p.grid_dims_and_inv_depth.x + 0.5), 1u);
    uint grid_h = max(uint(fog_p.grid_dims_and_inv_depth.y + 0.5), 1u);
    uint grid_d = max(uint(fog_p.grid_dims_and_inv_depth.z + 0.5), 1u);

    if (tid.x >= grid_w || tid.y >= grid_h || tid.z >= grid_d) {
        return;
    }

    CameraUniform cam = g_buffers[NonUniformResourceIndex(cam_buf)].Load<CameraUniform>(0);
    HeightFogParams hf;
    if (is_valid_handle(hf_buf)) {
        hf = g_buffers[NonUniformResourceIndex(hf_buf)].Load<HeightFogParams>(0);
    } else {
        hf.fog_color_and_density = float4(0.6, 0.7, 0.85, 0.02);
        hf.inscattering_color_and_exponent = float4(1.0, 0.9, 0.75, 8.0);
        hf.height_and_distance = float4(0.05, 0.0, 0.0, 1.0);
        hf.sun_dir_and_horizon = float4(0.0, 1.0, 0.0, 0.5);
    }

    float3 jitter = pc.dispatch.jitter_and_dt.xyz;
    float2 uv_jit = saturate((float2(tid.xy) + 0.5 + jitter.xy) / float2(float(grid_w), float(grid_h)));
    float slice_k_jit = clamp(float(tid.z) + 0.5 + jitter.z, 0.0, float(grid_d));
    float linear_z = volumetric_fog_slice_index_to_depth(slice_k_jit, fog_p);
    float rev_z = linear_depth_to_reverse_z(cam, linear_z);
    float3 world_pos = reconstruct_world_pos(cam, uv_jit, rev_z);
    float3 cam_pos = camera_position(cam);
    float3 ray_dir = height_fog_safe_normalize(world_pos - cam_pos, float3(0.0, 0.0, -1.0));

    float base_density = clamp(hf.fog_color_and_density.w, 0.0, 10.0) * max(fog_p.blend_params.z, 0.0);
    float height_falloff = clamp(hf.height_and_distance.x, 0.0, 10.0);
    float base_height = hf.height_and_distance.y;
    float sigma_t = base_density * exp(clamp(-height_falloff * (world_pos.y - base_height), -40.0, 20.0));

    if ((fog_p.handle_and_flags.w & VOL_FOG_FLAG_USE_NOISE) != 0u
        && is_valid_handle(noise_tex)
        && is_valid_handle(linear_sampler)) {
        float n = sample_bindless_3d_lod(
            g_textures_3d,
            g_samplers,
            noise_tex,
            linear_sampler,
            frac(world_pos * 0.05),
            0.0,
            float4(0.5, 0.5, 0.5, 1.0)
        ).r;
        sigma_t *= lerp(0.5, 1.5, saturate(n));
    }

    float3 albedo = volumetric_fog_sanitize_rgb(hf.fog_color_and_density.rgb);
    float phase_g = fog_p.blend_params.y;
    float3 inscatter = float3(0.0, 0.0, 0.0);

    if (is_valid_handle(light_buf)) {
        ByteAddressBuffer lb = g_buffers[NonUniformResourceIndex(light_buf)];
        LightBufferHeader lhdr = lb.Load<LightBufferHeader>(0);
        uint max_dir = min(lhdr.directional_count, min(pc.dispatch.frame_and_budgets.z, MAX_DIRECTIONAL_LIGHTS));

        bool use_csm = (fog_p.handle_and_flags.w & VOL_FOG_FLAG_USE_CSM) != 0u
            && is_valid_handle(csm_buf)
            && is_valid_handle(csm_atlas_tex)
            && is_valid_handle(shadow_sampler);
        uint cloud_shadow_buf = fog_p.handle_and_flags.y;
        bool use_cloud_shadow = (fog_p.handle_and_flags.w & VOL_FOG_FLAG_USE_CLOUD_SHADOW) != 0u
            && is_valid_handle(cloud_shadow_buf);

        for (uint i = 0u; i < max_dir; ++i) {
            DirectionalLight dl = lb.Load<DirectionalLight>(16u + i * 32u);
            LightSample s = sample_directional_light(dl);
            float vis = 1.0;
            if (i == 0u && use_csm) {
                CsmShadowUniform csm_ubo = g_buffers[NonUniformResourceIndex(csm_buf)].Load<CsmShadowUniform>(0);
                vis = csm_sample_visibility_volumetric_atlas(
                    csm_ubo,
                    g_textures_2d[NonUniformResourceIndex(csm_atlas_tex)],
                    g_samplers[NonUniformResourceIndex(shadow_sampler)],
                    world_pos,
                    linear_z
                );
            }
            if (i == 0u && use_cloud_shadow) {
                vis *= sample_volumetric_cloud_shadow(cloud_shadow_buf, world_pos);
            }
            float cos_theta = dot(ray_dir, s.dir_to_light);
            float phase = volumetric_fog_henyey_greenstein(cos_theta, phase_g);
            inscatter += s.radiance * (vis * phase);
            float amb = max(dl.color_ambient.w, 0.0);
            inscatter += max(dl.color_ambient.xyz, float3(0.0, 0.0, 0.0)) * (amb * (0.25 / VOL_FOG_PI));
        }

        uint local_budget = pc.dispatch.frame_and_budgets.w;
        uint used_local = 0u;
        uint point_count = min(lhdr.point_count, MAX_POINT_LIGHTS);
        for (uint i = 0u; i < point_count && used_local < local_budget; ++i) {
            PointLight pl = lb.Load<PointLight>(144u + i * 32u);
            LightSample s = sample_point_light(pl, world_pos);
            float cos_theta = dot(ray_dir, s.dir_to_light);
            float phase = volumetric_fog_henyey_greenstein(cos_theta, phase_g);
            inscatter += s.radiance * phase;
            used_local += 1u;
        }
        uint spot_count = min(lhdr.spot_count, MAX_SPOT_LIGHTS);
        for (uint i = 0u; i < spot_count && used_local < local_budget; ++i) {
            SpotLight sl = lb.Load<SpotLight>(2192u + i * 64u);
            LightSample s = sample_spot_light(sl, world_pos);
            float cos_theta = dot(ray_dir, s.dir_to_light);
            float phase = volumetric_fog_henyey_greenstein(cos_theta, phase_g);
            inscatter += s.radiance * phase;
            used_local += 1u;
        }
    }

    if ((fog_p.handle_and_flags.w & VOL_FOG_FLAG_USE_DDGI) != 0u
        && is_valid_handle(ddgi_coupling_buf)) {
        VolumetricFogDdgiCouplingParams ddgi = g_buffers[NonUniformResourceIndex(ddgi_coupling_buf)]
            .Load<VolumetricFogDdgiCouplingParams>(0);
        float gi_weight = clamp(ddgi.gi_indirect_weight, 0.0, 4.0);
        bool ddgi_valid = (ddgi.flags & DDGI_COUPLING_FLAG_VALID) != 0u
            && is_valid_handle(ddgi.volume_params_buf_handle)
            && is_valid_handle(ddgi.irradiance_tex_handle)
            && is_valid_handle(ddgi.visibility_tex_handle)
            && is_valid_handle(ddgi.linear_sampler_handle)
            && isfinite(gi_weight)
            && gi_weight > 0.0;
        if (ddgi_valid) {
            ByteAddressBuffer vp_buf = g_buffers[NonUniformResourceIndex(ddgi.volume_params_buf_handle)];
            uint4 p0 = vp_buf.Load4(0u);
            uint4 p1 = vp_buf.Load4(16u);
            uint4 p2 = vp_buf.Load4(32u);
            uint4 p3 = vp_buf.Load4(48u);

            float3 grid_origin = asfloat(p0.xyz);
            float3 probe_spacing = asfloat(p1.xyz);
            uint3 probe_counts = uint3(
                p2.x & 0x3FFu,
                (p2.x >> 10u) & 0x3FFu,
                (p2.x >> 20u) & 0x3FFu
            );
            uint3 scroll_offset = uint3(
                p2.y & 0x3FFu,
                (p2.y >> 10u) & 0x3FFu,
                (p2.y >> 20u) & 0x3FFu
            );
            float view_bias = max(asfloat(p3.y), 0.0);
            uint meta_handle = ((ddgi.flags & DDGI_COUPLING_FLAG_HAS_PROBE_META) != 0u)
                ? ddgi.probe_meta_buf_handle
                : 0xFFFFFFFFu;

            float3 dir_fwd = -ray_dir;
            float3 dir_back = ray_dir;
            DdgiIndirectDiffuseDetail sample_fwd = eval_ddgi_indirect_diffuse_detailed(
                g_textures_2d,
                g_samplers,
                g_buffers,
                ddgi.irradiance_tex_handle,
                ddgi.visibility_tex_handle,
                ddgi.linear_sampler_handle,
                meta_handle,
                world_pos,
                dir_fwd,
                dir_fwd,
                grid_origin,
                probe_spacing,
                probe_counts,
                scroll_offset,
                0.0,
                view_bias * 0.5
            );
            DdgiIndirectDiffuseDetail sample_back = eval_ddgi_indirect_diffuse_detailed(
                g_textures_2d,
                g_samplers,
                g_buffers,
                ddgi.irradiance_tex_handle,
                ddgi.visibility_tex_handle,
                ddgi.linear_sampler_handle,
                meta_handle,
                world_pos,
                dir_back,
                dir_fwd,
                grid_origin,
                probe_spacing,
                probe_counts,
                scroll_offset,
                0.0,
                view_bias * 0.5
            );
            float3 avg_irr = 0.5 * (
                volumetric_fog_sanitize_rgb(sample_fwd.irradiance)
                + volumetric_fog_sanitize_rgb(sample_back.irradiance)
            );
            float conf = saturate(0.5 * (sample_fwd.confidence + sample_back.confidence));
            inscatter += (avg_irr / VOL_FOG_PI) * (gi_weight * conf);
        }
    }

    float3 curr_scatter = volumetric_fog_sanitize_rgb(inscatter * albedo * sigma_t);
    float curr_sigma_t = volumetric_fog_sanitize_scalar(sigma_t);
    float4 curr_val = float4(curr_scatter, curr_sigma_t);

    float4 final_val = curr_val;
    uint reset_reason = pc.dispatch.frame_and_budgets.y;
    if (is_camera_history_valid(cam)
        && reset_reason == 0u
        && is_valid_handle(history_prev_tex)
        && is_valid_handle(linear_sampler)) {
        float2 uv_un = (float2(tid.xy) + 0.5) / float2(float(grid_w), float(grid_h));
        float slice_un = float(tid.z) + 0.5;
        float linear_z_un = volumetric_fog_slice_index_to_depth(slice_un, fog_p);
        float rev_z_un = linear_depth_to_reverse_z(cam, linear_z_un);
        float3 world_pos_un = reconstruct_world_pos(cam, uv_un, rev_z_un);

        float4 prev_clip = mul(cam.prev_view_proj, float4(world_pos_un, 1.0));
        if (prev_clip.w > 1e-5) {
            float3 prev_ndc = prev_clip.xyz / prev_clip.w;
            float2 prev_uv = ndc_to_uv(prev_ndc.xy);
            float prev_linear_z = linearize_reverse_z_depth(cam, prev_ndc.z);
            float prev_w = volumetric_fog_depth_to_slice_w(prev_linear_z, fog_p);
            float3 prev_uvw = float3(prev_uv, prev_w);
            float3 curr_uvw = float3(uv_un, slice_un * fog_p.grid_dims_and_inv_depth.w);

            if (prev_uvw.x >= 0.0 && prev_uvw.x <= 1.0
                && prev_uvw.y >= 0.0 && prev_uvw.y <= 1.0
                && prev_uvw.z >= 0.0 && prev_uvw.z <= 1.0) {
                float4 prev_val = sample_bindless_3d_lod(
                    g_textures_3d,
                    g_samplers,
                    history_prev_tex,
                    linear_sampler,
                    prev_uvw,
                    0.0,
                    curr_val
                );
                float3 inv_dims = float3(
                    1.0 / float(grid_w),
                    1.0 / float(grid_h),
                    fog_p.grid_dims_and_inv_depth.w
                );
                float4 n_min = curr_val;
                float4 n_max = curr_val;
                float3 offsets[6] = {
                    float3(inv_dims.x, 0.0, 0.0),
                    float3(-inv_dims.x, 0.0, 0.0),
                    float3(0.0, inv_dims.y, 0.0),
                    float3(0.0, -inv_dims.y, 0.0),
                    float3(0.0, 0.0, inv_dims.z),
                    float3(0.0, 0.0, -inv_dims.z)
                };
                for (uint k = 0u; k < 6u; ++k) {
                    float4 nb = sample_bindless_3d_lod(
                        g_textures_3d,
                        g_samplers,
                        history_prev_tex,
                        linear_sampler,
                        saturate(prev_uvw + offsets[k]),
                        0.0,
                        curr_val
                    );
                    n_min = min(n_min, nb);
                    n_max = max(n_max, nb);
                }
                float4 clamped_prev = clamp(prev_val, n_min, n_max);
                float vel = length(prev_uvw - curr_uvw);
                float hist_w = saturate(fog_p.blend_params.x * exp(-vel * 8.0));
                final_val = lerp(curr_val, clamped_prev, hist_w);
            }
        }
    }

    final_val = float4(
        volumetric_fog_sanitize_rgb(final_val.rgb),
        volumetric_fog_sanitize_scalar(final_val.a)
    );
    store_bindless_rw_3d(g_rw_3d, dst_rw3d, int3(tid), final_val);
}
