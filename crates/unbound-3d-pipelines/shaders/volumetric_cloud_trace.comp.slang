import unbound.bindless;
import unbound.camera;

[[vk::binding(0, 0)]] Texture2D g_textures_2d[];
[[vk::binding(1, 0)]] SamplerState g_samplers[];
[[vk::binding(2, 0)]] ByteAddressBuffer g_buffers[];
[[vk::binding(5, 0)]] Texture3D g_textures_3d[];
[[vk::binding(6, 0)]] RWTexture2D<float4> g_rw_2d[];

struct CloudTracePushConstants {
    uint uniform_buf_handle;
    uint shape_noise_handle;
    uint detail_noise_handle;
    uint weather_map_handle;
    uint prev_history_handle;
    uint out_history_handle;
    uint depth_tex_handle;
    uint repeat_sampler_handle;
    uint clamp_sampler_handle;
    uint cloud_width;
    uint cloud_height;
    uint frame_index;
    float near_plane;
    float far_plane;
    float history_blend_weight;
    uint reserved;
};

[[vk::push_constant]] CloudTracePushConstants pc;

static const float PI = 3.14159265359;

static const uint2 BAYER_2X2[4] = {
    uint2(0u, 0u),
    uint2(1u, 1u),
    uint2(1u, 0u),
    uint2(0u, 1u),
};

static const uint2 BAYER_4X4[16] = {
    uint2(0u, 0u),
    uint2(2u, 2u),
    uint2(2u, 0u),
    uint2(0u, 2u),
    uint2(1u, 1u),
    uint2(3u, 3u),
    uint2(3u, 1u),
    uint2(1u, 3u),
    uint2(1u, 0u),
    uint2(3u, 2u),
    uint2(3u, 0u),
    uint2(1u, 2u),
    uint2(0u, 1u),
    uint2(2u, 3u),
    uint2(2u, 1u),
    uint2(0u, 3u),
};

struct CloudUniform {
    float4 inv_vp_c0;
    float4 inv_vp_c1;
    float4 inv_vp_c2;
    float4 inv_vp_c3;
    float4 prev_vp_c0;
    float4 prev_vp_c1;
    float4 prev_vp_c2;
    float4 prev_vp_c3;
    float4 camera_pos_and_planet_r;
    float4 shell_and_march;
    float4 sun_dir_and_intensity;
    float4 atmosphere_scatter;
    float4 zenith_tint_and_cov;
    float4 horizon_tint_and_density;
    float4 wind_and_time;
    uint4 flags;
};

CloudUniform load_cloud_uniform(uint buf_handle) {
    CloudUniform u;
    ByteAddressBuffer buf = g_buffers[NonUniformResourceIndex(buf_handle)];
    u.inv_vp_c0 = asfloat(buf.Load4(0u));
    u.inv_vp_c1 = asfloat(buf.Load4(16u));
    u.inv_vp_c2 = asfloat(buf.Load4(32u));
    u.inv_vp_c3 = asfloat(buf.Load4(48u));
    u.prev_vp_c0 = asfloat(buf.Load4(64u));
    u.prev_vp_c1 = asfloat(buf.Load4(80u));
    u.prev_vp_c2 = asfloat(buf.Load4(96u));
    u.prev_vp_c3 = asfloat(buf.Load4(112u));
    u.camera_pos_and_planet_r = asfloat(buf.Load4(128u));
    u.shell_and_march = asfloat(buf.Load4(144u));
    u.sun_dir_and_intensity = asfloat(buf.Load4(160u));
    u.atmosphere_scatter = asfloat(buf.Load4(176u));
    u.zenith_tint_and_cov = asfloat(buf.Load4(192u));
    u.horizon_tint_and_density = asfloat(buf.Load4(208u));
    u.wind_and_time = asfloat(buf.Load4(224u));
    u.flags = buf.Load4(240u);
    return u;
}

float4 mul_col_major(float4 c0, float4 c1, float4 c2, float4 c3, float4 v) {
    return c0 * v.x + c1 * v.y + c2 * v.z + c3 * v.w;
}

bool intersect_shifted_sphere(float h, float h_layer, float r_planet, float ray_y, out float t0, out float t1) {
    float b = (r_planet + h) * ray_y;
    float c = (h - h_layer) * (2.0 * r_planet + h + h_layer);
    float disc = b * b - c;
    if (disc < 0.0) {
        t0 = -1.0;
        t1 = -1.0;
        return false;
    }
    float sqrt_disc = sqrt(max(disc, 0.0));
    float q = -b - (b >= 0.0 ? sqrt_disc : -sqrt_disc);
    float r0 = (abs(q) > 1e-6) ? (c / q) : (-b - sqrt_disc);
    float r1 = (abs(q) > 1e-6) ? q : (-b + sqrt_disc);
    t0 = min(r0, r1);
    t1 = max(r0, r1);
    return true;
}

bool compute_cloud_shell_interval(
    float h,
    float shell_min,
    float shell_max,
    float r_planet,
    float max_march_dist,
    float ray_y,
    out float t_enter,
    out float t_exit
) {
    float t_min0, t_min1;
    float t_max0, t_max1;
    bool hit_min = intersect_shifted_sphere(h, shell_min, r_planet, ray_y, t_min0, t_min1);
    bool hit_max = intersect_shifted_sphere(h, shell_max, r_planet, ray_y, t_max0, t_max1);

    if (!hit_max || t_max1 <= 0.0) {
        t_enter = 0.0;
        t_exit = 0.0;
        return false;
    }

    if (h < shell_min) {
        if (!hit_min || t_min1 <= 0.0) {
            t_enter = 0.0;
            t_exit = 0.0;
            return false;
        }
        float t_ground0, t_ground1;
        bool hit_ground = intersect_shifted_sphere(h, 0.0, r_planet, ray_y, t_ground0, t_ground1);
        if (hit_ground && t_ground0 > 0.0 && t_ground0 < t_min1) {
            t_enter = 0.0;
            t_exit = 0.0;
            return false;
        }
        t_enter = max(t_min1, 0.0);
        t_exit = min(t_max1, t_enter + max_march_dist);
    } else if (h <= shell_max) {
        t_enter = 0.0;
        if (hit_min && t_min0 > 0.0) {
            t_exit = min(t_min0, max_march_dist);
        } else {
            t_exit = min(t_max1, max_march_dist);
        }
    } else {
        t_enter = max(t_max0, 0.0);
        if (hit_min && t_min0 > 0.0) {
            t_exit = min(t_min0, t_enter + max_march_dist);
        } else {
            t_exit = min(t_max1, t_enter + max_march_dist);
        }
    }

    return t_exit > t_enter + 1.0;
}

float henyey_greenstein(float cos_theta, float g) {
    float g2 = g * g;
    float denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

float dual_lobe_phase(float cos_theta, float mie_anisotropy) {
    float g_fwd = clamp(mie_anisotropy, 0.10, 0.90);
    float g_back = -0.30;
    return lerp(henyey_greenstein(cos_theta, g_back), henyey_greenstein(cos_theta, g_fwd), 0.72);
}

float height_gradient(float h_norm, float cloud_type) {
    float bottom = smoothstep(0.0, 0.14, h_norm);
    float top_end = lerp(0.55, 1.0, saturate(cloud_type));
    float top = 1.0 - smoothstep(max(top_end - 0.25, 0.18), top_end, h_norm);
    return saturate(bottom * top);
}

float remap_clamped(float val, float lo0, float hi0, float lo1, float hi1) {
    float t = saturate((val - lo0) / max(hi0 - lo0, 1e-5));
    return lerp(lo1, hi1, t);
}

float sample_cloud_density(CloudUniform u, float3 pos, float r_planet, float shell_min, float shell_max, bool use_detail) {
    float dx = pos.x - u.camera_pos_and_planet_r.x;
    float dz = pos.z - u.camera_pos_and_planet_r.z;
    float dy = pos.y + r_planet;
    float alt = sqrt(dx * dx + dy * dy + dz * dz) - r_planet;
    float h_norm = (alt - shell_min) / max(shell_max - shell_min, 1.0);
    if (h_norm <= 0.0 || h_norm >= 1.0) {
        return 0.0;
    }

    float3 wind_offset = u.wind_and_time.xyz * u.wind_and_time.w;
    float2 weather_uv = (pos.xz + wind_offset.xz) / 48000.0 + 0.5;
    float4 weather = sample_bindless_2d_lod(
        g_textures_2d,
        g_samplers,
        pc.weather_map_handle,
        pc.repeat_sampler_handle,
        weather_uv,
        0.0,
        float4(0.6, 0.5, 0.5, 1.0)
    );

    float local_cov = saturate(weather.r * u.zenith_tint_and_cov.w * 1.45);
    float h_grad = height_gradient(h_norm, weather.b);
    if (local_cov <= 0.01 || h_grad <= 0.001) {
        return 0.0;
    }

    float3 shape_uvw = (pos + wind_offset) / 14000.0;
    float4 shape = sample_bindless_3d_lod(
        g_textures_3d,
        g_samplers,
        pc.shape_noise_handle,
        pc.repeat_sampler_handle,
        shape_uvw,
        0.0,
        float4(0.5, 0.5, 0.5, 0.5)
    );

    float low_fbm = shape.g * 0.625 + shape.b * 0.25 + shape.a * 0.125;
    float base_shape = remap_clamped(shape.r, -(1.0 - low_fbm), 1.0, 0.0, 1.0);
    float shaped = remap_clamped(base_shape * h_grad, 1.0 - local_cov, 1.0, 0.0, 1.0);
    if (shaped <= 0.001) {
        return 0.0;
    }

    float final_density = shaped;
    float erosion_strength = u.shell_and_march.w;
    if (use_detail && erosion_strength > 0.001) {
        float3 detail_uvw = (pos + wind_offset * 1.5) / 2800.0;
        float4 detail = sample_bindless_3d_lod(
            g_textures_3d,
            g_samplers,
            pc.detail_noise_handle,
            pc.repeat_sampler_handle,
            detail_uvw,
            0.0,
            float4(0.5, 0.5, 0.5, 1.0)
        );
        float detail_fbm = detail.r * 0.625 + detail.g * 0.25 + detail.b * 0.125;
        float detail_mod = lerp(detail_fbm, 1.0 - detail_fbm, saturate(h_norm * 5.0));
        final_density = remap_clamped(final_density, detail_mod * 0.35 * erosion_strength, 1.0, 0.0, 1.0);
    }

    return max(final_density * u.horizon_tint_and_density.w * (0.65 + 0.35 * weather.g), 0.0);
}

float4 trace_cloud_ray(CloudUniform u, float2 uv, uint2 px, out float repr_dist) {
    float3 cam_pos = u.camera_pos_and_planet_r.xyz;
    float r_planet = max(u.camera_pos_and_planet_r.w, 100000.0);
    float shell_min = u.shell_and_march.x;
    float shell_max = u.shell_and_march.y;
    float max_march_dist = max(u.shell_and_march.z, 1000.0);

    float2 ndc = uv_to_ndc(uv);
    float4 far_world = mul_col_major(u.inv_vp_c0, u.inv_vp_c1, u.inv_vp_c2, u.inv_vp_c3, float4(ndc.x, ndc.y, 0.0, 1.0));
    float safe_w = (abs(far_world.w) > 1e-6) ? far_world.w : 1.0;
    float3 far_pos = far_world.xyz / safe_w;
    float3 ray_vec = far_pos - cam_pos;
    float ray_len = length(ray_vec);
    float3 ray_dir = (ray_len > 1e-6) ? (ray_vec / ray_len) : float3(0.0, 1.0, 0.0);

    repr_dist = max(shell_min, 1500.0);

    float t_enter = 0.0;
    float t_exit = 0.0;
    if (!compute_cloud_shell_interval(cam_pos.y, shell_min, shell_max, r_planet, max_march_dist, ray_dir.y, t_enter, t_exit)) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    if (is_valid_handle(pc.depth_tex_handle)) {
        float depth_rz = sample_bindless_2d_lod(
            g_textures_2d,
            g_samplers,
            pc.depth_tex_handle,
            pc.clamp_sampler_handle,
            uv,
            0.0,
            float4(0.0, 0.0, 0.0, 0.0)
        ).r;
        if (depth_rz > 1e-6) {
            float4 scene_world = mul_col_major(u.inv_vp_c0, u.inv_vp_c1, u.inv_vp_c2, u.inv_vp_c3, float4(ndc.x, ndc.y, depth_rz, 1.0));
            float sw = (abs(scene_world.w) > 1e-6) ? scene_world.w : 1.0;
            float t_scene = length(scene_world.xyz / sw - cam_pos);
            if (t_scene <= t_enter) {
                return float4(0.0, 0.0, 0.0, 1.0);
            }
            t_exit = min(t_exit, t_scene);
        }
    }

    if (t_exit <= t_enter + 1.0) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    repr_dist = 0.5 * (t_enter + t_exit);

    uint primary_steps = clamp(u.flags.x, 4u, 96u);
    uint shadow_steps = clamp(u.flags.y, 1u, 16u);
    float march_len = t_exit - t_enter;
    float step_len = march_len / float(primary_steps);

    float jitter = frac(52.9829189 * frac(dot(float2(px) + float(pc.frame_index & 15u) * 5.588238, float2(0.06711056, 0.00583715))));

    float3 sun_dir = normalize(u.sun_dir_and_intensity.xyz);
    float sun_intensity = max(u.sun_dir_and_intensity.w, 0.0);
    float rayleigh_strength = max(u.atmosphere_scatter.x, 0.0);
    float mie_strength = max(u.atmosphere_scatter.y, 0.0);
    float mie_g = u.atmosphere_scatter.z;
    float sky_lum_scale = max(u.atmosphere_scatter.w, 0.0);

    float cos_theta = dot(ray_dir, sun_dir);
    float phase = dual_lobe_phase(cos_theta, mie_g);

    float sun_elev = saturate(sun_dir.y * 2.5 + 0.15);
    float3 sun_warm = lerp(float3(1.0, 0.55, 0.28), float3(1.0, 0.96, 0.90), sun_elev);
    float3 sun_light = sun_warm * sun_intensity * (1.0 + 0.65 * mie_strength) * max(sky_lum_scale, 0.01);
    float3 sky_zenith = float3(0.22, 0.45, 0.85) * max(u.zenith_tint_and_cov.xyz, float3(0.0)) * max(rayleigh_strength, 0.1);
    float3 sky_horizon = float3(0.65, 0.78, 0.92) * max(u.horizon_tint_and_density.xyz, float3(0.0)) * max(rayleigh_strength, 0.1);
    float3 ambient_top = sky_zenith * max(sky_lum_scale, 0.01) * (0.28 + 0.25 * sun_elev);
    float3 ambient_bottom = sky_horizon * max(sky_lum_scale, 0.01) * (0.14 + 0.12 * sun_elev);

    float3 radiance = float3(0.0, 0.0, 0.0);
    float transmittance = 1.0;
    bool use_detail = u.shell_and_march.w > 0.001;
    float shadow_step_len = max((shell_max - shell_min) * 0.18 / float(shadow_steps), 40.0);

    for (uint i = 0u; i < primary_steps; ++i) {
        if (transmittance < 0.01) {
            break;
        }
        float t = t_enter + (float(i) + jitter) * step_len;
        float3 pos = cam_pos + ray_dir * t;
        float density = sample_cloud_density(u, pos, r_planet, shell_min, shell_max, use_detail);
        if (density > 1e-4) {
            float optical_depth_sun = 0.0;
            for (uint s = 0u; s < shadow_steps; ++s) {
                float3 sp = pos + sun_dir * ((float(s) + 0.5) * shadow_step_len);
                optical_depth_sun += sample_cloud_density(u, sp, r_planet, shell_min, shell_max, false) * shadow_step_len;
            }
            float sigma_s = 0.0065;
            float beer = exp(-optical_depth_sun * sigma_s);
            float powder = 1.0 - exp(-optical_depth_sun * sigma_s * 2.0);
            float light_energy = max(beer * (0.35 + 0.65 * powder), exp(-optical_depth_sun * sigma_s * 0.25) * 0.25);

            float h_frac = saturate((pos.y - shell_min) / max(shell_max - shell_min, 1.0));
            float3 ambient = lerp(ambient_bottom, ambient_top, h_frac);
            float3 scatter_light = sun_light * light_energy * (0.35 + 2.4 * phase) + ambient;

            float step_tau = density * sigma_s * step_len;
            float step_t = exp(-step_tau);
            float3 step_integ = scatter_light * (1.0 - step_t);
            radiance += transmittance * step_integ;
            transmittance *= step_t;
        }
    }

    float horizon_fade = 1.0 - smoothstep(max_march_dist * 0.65, max_march_dist, t_enter);
    radiance *= horizon_fade;
    transmittance = lerp(1.0, clamp(transmittance, 0.0, 1.0), horizon_fade);

    if (any(isnan(radiance)) || any(isinf(radiance))) {
        radiance = float3(0.0, 0.0, 0.0);
    }
    if (isnan(transmittance) || isinf(transmittance)) {
        transmittance = 1.0;
    }

    return float4(max(radiance, float3(0.0)), clamp(transmittance, 0.0, 1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.cloud_width || tid.y >= pc.cloud_height) {
        return;
    }

    CloudUniform u = load_cloud_uniform(pc.uniform_buf_handle);
    float2 uv = (float2(tid.xy) + 0.5) / float2(float(pc.cloud_width), float(pc.cloud_height));

    uint bayer_dim = u.flags.z;
    bool force_full = (u.flags.w != 0u) || !is_valid_handle(pc.prev_history_handle);
    bool should_trace = force_full || (bayer_dim <= 1u);

    if (!should_trace) {
        if (bayer_dim == 2u) {
            uint2 active = BAYER_2X2[pc.frame_index & 3u];
            should_trace = all((tid.xy & 1u) == active);
        } else {
            uint2 active = BAYER_4X4[pc.frame_index & 15u];
            should_trace = all((tid.xy & 3u) == active);
        }
    }

    float4 result;
    if (should_trace) {
        float repr_dist = 1500.0;
        float4 traced = trace_cloud_ray(u, uv, tid.xy, repr_dist);
        if (!force_full && pc.history_blend_weight > 0.0) {
            float3 cam_pos = u.camera_pos_and_planet_r.xyz;
            float2 ndc = uv_to_ndc(uv);
            float4 far_world = mul_col_major(u.inv_vp_c0, u.inv_vp_c1, u.inv_vp_c2, u.inv_vp_c3, float4(ndc.x, ndc.y, 0.0, 1.0));
            float sw = (abs(far_world.w) > 1e-6) ? far_world.w : 1.0;
            float3 ray_dir = normalize(far_world.xyz / sw - cam_pos);
            float3 cloud_world = cam_pos + ray_dir * repr_dist;
            float4 prev_clip = mul_col_major(u.prev_vp_c0, u.prev_vp_c1, u.prev_vp_c2, u.prev_vp_c3, float4(cloud_world, 1.0));
            if (prev_clip.w > 1e-5) {
                float2 prev_uv = ndc_to_uv(prev_clip.xy / prev_clip.w);
                if (all(prev_uv >= float2(0.0)) && all(prev_uv <= float2(1.0))) {
                    float4 prev_val = sample_bindless_2d_lod(
                        g_textures_2d,
                        g_samplers,
                        pc.prev_history_handle,
                        pc.clamp_sampler_handle,
                        prev_uv,
                        0.0,
                        traced
                    );
                    if (!any(isnan(prev_val)) && !any(isinf(prev_val))) {
                        float blend = clamp(pc.history_blend_weight * 0.35, 0.0, 0.5);
                        traced = lerp(traced, float4(max(prev_val.rgb, float3(0.0)), clamp(prev_val.a, 0.0, 1.0)), blend);
                    }
                }
            }
        }
        result = traced;
    } else {
        float3 cam_pos = u.camera_pos_and_planet_r.xyz;
        float2 ndc = uv_to_ndc(uv);
        float4 far_world = mul_col_major(u.inv_vp_c0, u.inv_vp_c1, u.inv_vp_c2, u.inv_vp_c3, float4(ndc.x, ndc.y, 0.0, 1.0));
        float sw = (abs(far_world.w) > 1e-6) ? far_world.w : 1.0;
        float3 ray_dir = normalize(far_world.xyz / sw - cam_pos);
        float repr_dist = max(0.5 * (u.shell_and_march.x + u.shell_and_march.y), 1500.0);
        float3 cloud_world = cam_pos + ray_dir * repr_dist;
        float4 prev_clip = mul_col_major(u.prev_vp_c0, u.prev_vp_c1, u.prev_vp_c2, u.prev_vp_c3, float4(cloud_world, 1.0));
        bool valid_reproj = false;
        float4 prev_val = float4(0.0, 0.0, 0.0, 1.0);
        if (prev_clip.w > 1e-5) {
            float2 prev_uv = ndc_to_uv(prev_clip.xy / prev_clip.w);
            if (all(prev_uv >= float2(0.0)) && all(prev_uv <= float2(1.0))) {
                prev_val = sample_bindless_2d_lod(
                    g_textures_2d,
                    g_samplers,
                    pc.prev_history_handle,
                    pc.clamp_sampler_handle,
                    prev_uv,
                    0.0,
                    float4(0.0, 0.0, 0.0, 1.0)
                );
                valid_reproj = !any(isnan(prev_val)) && !any(isinf(prev_val));
            }
        }
        if (valid_reproj) {
            result = float4(max(prev_val.rgb, float3(0.0)), clamp(prev_val.a, 0.0, 1.0));
        } else {
            float fallback_dist = 1500.0;
            result = trace_cloud_ray(u, uv, tid.xy, fallback_dist);
        }
    }

    store_bindless_rw_2d(g_rw_2d, pc.out_history_handle, int2(tid.xy), result);
}
