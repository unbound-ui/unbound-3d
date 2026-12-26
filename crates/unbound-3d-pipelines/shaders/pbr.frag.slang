// PBR 主通道片元着色器（Slang）：支持完整 PBR + IBL + CSM 多级联 PCF 阴影 + 多光源（点光/聚光）+ 12 种诊断着色模式。

import unbound.bindless;
import unbound.csm_shadow;
import unbound.gi;
import unbound.gi_reflection_probe;
import unbound.gi_sh9_volume;
import unbound.lighting;

import unbound.pbr_extensions;

struct FrameUniform {
    float4x4 view_proj;
    float4x4 view;
    float4x4 light_view_proj;
    float4 camera_pos_exposure;
    float4 light_dir_intensity;
    float4 light_color_env_intensity;
    float4 env_params;
    float4 shadow_params;
    float4 debug_params;
    float4 wireframe_color_opacity;
    float4 material_override_params;
};

struct PbrPushConstants {
    uint debug_mode;
};

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniform> frame_ubo;

[[vk::binding(3, 0)]]
Sampler2D u_shadow_map;

[[vk::binding(4, 0)]]
Sampler2D u_matcap_tex;

[[vk::binding(6, 0)]]
ConstantBuffer<CsmShadowUniform> csm_ubo;

[[vk::binding(7, 0)]]
ConstantBuffer<LightBuffer> light_ubo;

[[vk::binding(8, 0)]]
ConstantBuffer<EnvironmentConstants> env_ubo;

[[vk::binding(0, 1)]]
ConstantBuffer<PbrMaterialSlot> mat_ubo;

[[vk::binding(1, 1)]]
Sampler2D u_base_color_tex;

[[vk::binding(2, 1)]]
Sampler2D u_normal_tex;

[[vk::binding(3, 1)]]
Sampler2D u_orm_tex;

[[vk::binding(4, 1)]]
Sampler2D u_emissive_tex;

[[vk::binding(0, 2)]]
Texture2D bindless_textures[];

[[vk::binding(1, 2)]]
SamplerState bindless_samplers[];

[[vk::binding(2, 2)]]
StructuredBuffer<GpuSh9Probe> bindless_sh9_probes[];

[[vk::binding(2, 2)]]
StructuredBuffer<GpuReflectionProbe> bindless_reflection_probes[];

struct GpuCloudShadowBinding {
    float4 world_to_uv_c0;
    float4 world_to_uv_c1;
    float4 world_to_uv_c2;
    float4 world_to_uv_c3;
    float4 anchor_and_extent;
    float4 basis_right_and_edge_fade;
    float4 basis_up_and_strength;
    float4 sun_dir_and_min_transmittance;
    uint shadow_tex_handle;
    uint linear_sampler_handle;
    uint flags;
    float intensity;
};

static const uint ENV_FLAG_CLOUD_SHADOW = 1u << 16u;
static const uint CLOUD_SHADOW_FLAG_ENABLED = 1u << 0u;

[[vk::binding(2, 2)]]
StructuredBuffer<GpuSh9VolumeDesc> bindless_sh9_volumes[];

[[vk::binding(2, 2)]]
StructuredBuffer<GpuCloudShadowBinding> bindless_cloud_shadows[];

[[vk::binding(4, 2)]]
TextureCube bindless_cubemaps[];

[[vk::push_constant]]
PbrPushConstants pc;

struct FsInput {
    [[vk::location(0)]] float3 v_world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 v_normal : TEXCOORD1;
    [[vk::location(2)]] float4 v_tangent : TEXCOORD2;
    [[vk::location(3)]] float2 v_uv0 : TEXCOORD3;
    [[vk::location(4)]] float3 v_color : TEXCOORD4;
    [[vk::location(5)]] float4 v_inst_color : TEXCOORD5;
    [[vk::location(6)]] float4 v_inst_mat_params : TEXCOORD6;
};

static const float PI = 3.14159265359;

// 通过全局 Bindless Set 2 采样双槽位预滤波镜面反射 Cubemap，并在 `env_blend > 0` 时平滑过渡。
float3 sample_ibl_prefilter(float3 dir, float roughness) {
    float max_lod = max(env_ubo.max_prefilter_lod, 0.0);
    float lod = clamp(roughness, 0.0, 1.0) * max_lod;
    float3 pre_a = sample_bindless_cube_lod(
        bindless_cubemaps,
        bindless_samplers,
        env_ubo.env_id_a,
        env_ubo.env_sampler_id,
        dir,
        lod,
        float4(0.0, 0.0, 0.0, 1.0)
    ).rgb;
    float blend = saturate(env_ubo.env_blend);
    if (blend > 1e-4 && is_valid_handle(env_ubo.env_id_b)) {
        float3 pre_b = sample_bindless_cube_lod(
            bindless_cubemaps,
            bindless_samplers,
            env_ubo.env_id_b,
            env_ubo.env_sampler_id,
            dir,
            lod,
            float4(0.0, 0.0, 0.0, 1.0)
        ).rgb;
        return lerp(pre_a, pre_b, blend);
    }
    return pre_a;
}

// Loads the dual-slot global sky SH9 probe from Bindless Set 2 SSBOs.
GpuSh9Probe sample_sky_sh9_probe() {
    GpuSh9Probe probe_a = sh9_probe_zero();
    if (is_valid_handle(env_ubo.sh9_id_a)) {
        probe_a = bindless_sh9_probes[NonUniformResourceIndex(env_ubo.sh9_id_a)][0];
    }
    float blend = saturate(env_ubo.env_blend);
    if (blend > 1e-4 && is_valid_handle(env_ubo.sh9_id_b)) {
        GpuSh9Probe probe_b = bindless_sh9_probes[NonUniformResourceIndex(env_ubo.sh9_id_b)][0];
        return sh9_probe_lerp(probe_a, probe_b, blend);
    }
    return probe_a;
}

// Evaluates indirect diffuse irradiance E(n) from SH9 Light Probe Volumes when bound,
// smoothly falling back to the global dual-slot sky SH9 probe with zero overhead when unbound.
float3 sample_ibl_irradiance(float3 world_pos, float3 world_normal, float3 n_env) {
    GpuSh9Probe sky_probe = sample_sky_sh9_probe();
    if (!is_valid_handle(env_ubo.sh9_volume_buffer_handle) || env_ubo.sh9_volume_count == 0u) {
        return eval_sh9_irradiance(sky_probe, n_env);
    }

    uint vol_count = min(env_ubo.sh9_volume_count, 8u);
    int best_priority = -2147483647 - 1;
    float best_edge = 0.0;
    int best_idx = -1;

    for (uint i = 0u; i < vol_count; ++i) {
        GpuSh9VolumeDesc desc =
            bindless_sh9_volumes[NonUniformResourceIndex(env_ubo.sh9_volume_buffer_handle)][i];
        if (!is_valid_handle(desc.probe_buffer_handle)) {
            continue;
        }
        float edge_w = sh9_volume_edge_weight(desc, world_pos);
        if (edge_w <= 1e-6) {
            continue;
        }
        if (best_idx < 0 || desc.priority > best_priority ||
            (desc.priority == best_priority && edge_w > best_edge)) {
            best_idx = int(i);
            best_priority = desc.priority;
            best_edge = edge_w;
        }
    }

    if (best_idx < 0) {
        return eval_sh9_irradiance(sky_probe, n_env);
    }

    GpuSh9VolumeDesc chosen =
        bindless_sh9_volumes[NonUniformResourceIndex(env_ubo.sh9_volume_buffer_handle)][uint(best_idx)];
    GpuSh9Probe resolved = sample_sh9_volume(
        chosen,
        bindless_sh9_probes[NonUniformResourceIndex(chosen.probe_buffer_handle)],
        world_pos,
        world_normal,
        sky_probe
    );
    return eval_sh9_irradiance(resolved, world_normal);
}

// 通过全局 Bindless Set 2 采样单例 Split-Sum BRDF LUT。
float2 sample_ibl_brdf_lut(float ndotv, float roughness) {
    float2 uv = float2(clamp(ndotv, 1e-4, 1.0), clamp(roughness, 1e-3, 1.0));
    return sample_bindless_2d_lod(
        bindless_textures,
        bindless_samplers,
        env_ubo.brdf_lut_id,
        env_ubo.brdf_sampler_id,
        uv,
        0.0,
        float4(1.0, 0.0, 0.0, 1.0)
    ).rg;
}

// 与 GLSL mod(x, y) 语义保持一致（非截断取余，避免负 UV 棋盘格翻转）。
float glsl_mod(float x, float y) {
    return x - y * floor(x / y);
}

float3 srgb_to_linear(float3 c) {
    float3 x = clamp(c, float3(0.0), float3(1.0));
    float3 lo = x / 12.92;
    float3 hi = pow((x + 0.055) / 1.055, float3(2.4));
    return lerp(lo, hi, step(float3(0.04045), x));
}

float3 rotate_y(float3 v, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return float3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometry_schlick_ggx(float ndotx, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-5);
}

float geometry_smith(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

float3 fresnel_schlick_roughness(float cos_theta, float3 f0, float roughness) {
    return f0 + (max(float3(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// 计算单盏光源的 Cook-Torrance GGX 直接光贡献（复用 `unbound.lighting` 的 Fresnel 与安全归一化）。
float3 eval_pbr_direct(
    float3 n,
    float3 v,
    float3 l,
    float3 radiance,
    float3 albedo,
    float metallic,
    float roughness,
    float3 f0
) {
    float ndotl = lambert_diffuse(n, l);
    if (ndotl <= 0.0) {
        return float3(0.0);
    }
    float3 h = safe_normalize(v + l, l);
    float ndotv = max(dot(n, v), 1e-4);
    float ndoth = max(dot(n, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);

    float d = distribution_ggx(ndoth, roughness);
    float g = geometry_smith(ndotv, ndotl, roughness);
    float3 f = fresnel_schlick(hdotv, f0);

    float3 specular = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    float3 kd = (float3(1.0) - f) * (1.0 - metallic);
    float3 diffuse = kd * albedo / PI;
    return (diffuse + specular) * radiance * ndotl;
}

// 在合并采样器 `u_shadow_map` 上执行画风中立 `unbound.csm_shadow` 单级联 2D Atlas PCF 采样。
float sample_csm_cascade_combined(
    uint cascade_idx,
    float3 world_pos,
    float3 world_normal,
    float ndotl
) {
    uint safe_idx = min(cascade_idx, csm_active_cascade_count(csm_ubo) - 1u);
    float3 biased_pos = csm_apply_normal_bias(csm_ubo, safe_idx, world_pos, world_normal, ndotl);
    float3 proj = csm_project_to_cascade_local(csm_ubo, safe_idx, biased_pos);

    if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }

    float compare_depth = proj.z - csm_compute_depth_bias(csm_ubo, ndotl);
    int half_w = csm_pcf_half_width(csm_ubo);
    if (half_w == 0) {
        float2 atlas_uv = csm_local_uv_to_atlas_uv(csm_ubo, safe_idx, proj.xy);
        float map_depth = u_shadow_map.SampleLevel(atlas_uv, 0.0).r;
        return (compare_depth <= map_depth) ? 1.0 : 0.0;
    }

    float step_local = max(csm_ubo.filter_params.x, 0.0) * max(csm_ubo.filter_params.y, 0.0);
    float lit = 0.0;
    float total_taps = 0.0;
    for (int dy = -half_w; dy <= half_w; ++dy) {
        for (int dx = -half_w; dx <= half_w; ++dx) {
            float2 local_uv = saturate(proj.xy + float2(float(dx), float(dy)) * step_local);
            float2 atlas_uv = csm_local_uv_to_atlas_uv(csm_ubo, safe_idx, local_uv);
            float map_depth = u_shadow_map.SampleLevel(atlas_uv, 0.0).r;
            lit += (compare_depth <= map_depth) ? 1.0 : 0.0;
            total_taps += 1.0;
        }
    }
    return lit / max(total_taps, 1.0);
}

// 通过全局 Bindless Set 2 采样 2D 体积云投影阴影图，未绑定或关闭时零开销早退返回 1.0。
float sample_cloud_shadow(float3 world_pos) {
    if ((env_ubo.flags & ENV_FLAG_CLOUD_SHADOW) == 0u || !is_valid_handle(env_ubo._pad0)) {
        return 1.0;
    }
    GpuCloudShadowBinding cs = bindless_cloud_shadows[NonUniformResourceIndex(env_ubo._pad0)][0];
    float intensity = saturate(cs.intensity);
    if ((cs.flags & CLOUD_SHADOW_FLAG_ENABLED) == 0u
        || !is_valid_handle(cs.shadow_tex_handle)
        || !is_valid_handle(cs.linear_sampler_handle)
        || !isfinite(intensity)
        || intensity <= 0.0) {
        return 1.0;
    }

    float2 uv = float2(
        cs.world_to_uv_c0.x * world_pos.x
            + cs.world_to_uv_c1.x * world_pos.y
            + cs.world_to_uv_c2.x * world_pos.z
            + cs.world_to_uv_c3.x,
        cs.world_to_uv_c0.y * world_pos.x
            + cs.world_to_uv_c1.y * world_pos.y
            + cs.world_to_uv_c2.y * world_pos.z
            + cs.world_to_uv_c3.y
    );
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0) {
        return 1.0;
    }

    float raw_t = sample_bindless_2d_lod(
        bindless_textures,
        bindless_samplers,
        cs.shadow_tex_handle,
        cs.linear_sampler_handle,
        uv,
        0.0,
        float4(1.0, 0.0, 1.0, 1.0)
    ).r;
    if (!isfinite(raw_t)) {
        return 1.0;
    }

    float min_t = saturate(cs.sun_dir_and_min_transmittance.w);
    float edge_fade = clamp(cs.basis_right_and_edge_fade.w, 1e-4, 0.5);
    float edge_dist = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    float edge_weight = smoothstep(0.0, edge_fade, edge_dist);
    float clamped_t = clamp(raw_t, min_t, 1.0);
    return lerp(1.0, clamped_t, edge_weight * intensity);
}

// 主光 CSM 级联阴影采样（自动级联选择、级联过渡带平滑混合，并保留单级联向后兼容回退）。
float sample_shadow_pcf(float3 world_pos, float3 n_geom, float ndotl, float linear_view_depth) {
    if (frame_ubo.shadow_params.x < 0.5) {
        return 1.0;
    }

    if (csm_ubo.filter_params.z >= 1.0) {
        CsmCascadeSelection sel = csm_select_cascade(csm_ubo, linear_view_depth);
        if (!sel.in_range) {
            return 1.0;
        }
        float vis_primary = sample_csm_cascade_combined(sel.cascade_index, world_pos, n_geom, ndotl);
        if (sel.blend_weight <= 1e-4 || sel.next_cascade_index == sel.cascade_index) {
            return vis_primary;
        }
        float vis_next = sample_csm_cascade_combined(sel.next_cascade_index, world_pos, n_geom, ndotl);
        return lerp(vis_primary, vis_next, sel.blend_weight);
    }

    float normal_bias = frame_ubo.shadow_params.w;
    float4 light_clip = mul(frame_ubo.light_view_proj, float4(world_pos + n_geom * normal_bias, 1.0));
    float3 proj = light_clip.xyz / max(light_clip.w, 1e-5);
    float2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    float base_bias = frame_ubo.shadow_params.z;
    float slope_bias = base_bias * (1.0 + (1.0 - clamp(ndotl, 0.0, 1.0)) * 2.0);
    float texel_step = frame_ubo.shadow_params.y;

    float lit = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 offset = float2(float(dx), float(dy)) * texel_step;
            float map_depth = u_shadow_map.SampleLevel(uv + offset, 0.0).r;
            lit += ((proj.z - slope_bias) <= map_depth) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

// Split-Specular-IBL fragment output: SV_Target0 carries full HDR color (unchanged for
// single-MRT pipelines), and SV_Target1 exports specular IBL after Reflection Probes,
// Clearcoat, env_intensity, and AO for energy-conserving SSR compositing.
struct FsOutput {
    float4 color : SV_Target0;
    float4 spec_ibl : SV_Target1;
};

FsOutput make_debug_output(float4 color) {
    FsOutput out_fs;
    out_fs.color = color;
    out_fs.spec_ibl = float4(0.0, 0.0, 0.0, 1.0);
    return out_fs;
}

[shader("fragment")]
FsOutput main(
    FsInput input,
    float4 frag_coord : SV_Position,
    bool is_front_face : SV_IsFrontFace
) {
    // 10: Overdraw heatmap (early return to avoid lighting cost).
    if (pc.debug_mode == 10u) {
        return make_debug_output(float4(0.18, 0.06, 0.02, 1.0));
    }

    // 1: Wireframe shading.
    if (pc.debug_mode == 1u) {
        float wire_alpha = clamp(frame_ubo.wireframe_color_opacity.a, 0.0, 1.0);
        float3 wire_rgb = max(frame_ubo.wireframe_color_opacity.rgb, float3(0.0));
        return make_debug_output(float4(wire_rgb, wire_alpha));
    }

    // 3: PointCloud shading.
    if (pc.debug_mode == 3u) {
        return make_debug_output(float4(1.0, 0.72, 0.12, 1.0));
    }

    // sRGB BaseColor 解码至线性空间，并叠加每实例线性颜色/透明度调制因子。
    float3 albedo = srgb_to_linear(mat_ubo.base_color.rgb)
        * srgb_to_linear(input.v_color)
        * max(input.v_inst_color.rgb, float3(0.0));
    float alpha = mat_ubo.base_color.a * clamp(input.v_inst_color.a, 0.0, 1.0);
    if (mat_ubo.alpha_flags.y > 0.5) {
        float4 tex_bc = u_base_color_tex.Sample(input.v_uv0);
        albedo *= srgb_to_linear(tex_bc.rgb);
        alpha *= tex_bc.a;
    }

    // Alpha Mask 裁剪。
    float alpha_cutoff = mat_ubo.alpha_flags.x;
    if (alpha_cutoff >= 0.0 && alpha < alpha_cutoff) {
        discard;
    }

    // 切线空间正交基（TBN + 手性 tangent.w）。
    float3 n_geom = safe_normalize(input.v_normal, float3(0.0, 1.0, 0.0));
    if (!is_front_face) {
        n_geom = -n_geom;
    }
    float3 t_raw = input.v_tangent.xyz - n_geom * dot(n_geom, input.v_tangent.xyz);
    float3 t_fallback = (abs(n_geom.y) < 0.999)
        ? safe_normalize(cross(float3(0.0, 1.0, 0.0), n_geom), float3(1.0, 0.0, 0.0))
        : float3(1.0, 0.0, 0.0);
    float3 t_vec = safe_normalize(t_raw, t_fallback);
    float handedness = (input.v_tangent.w < 0.0) ? -1.0 : 1.0;
    float3 b_vec = cross(n_geom, t_vec) * handedness;

    float normal_scale = mat_ubo.pbr_params.z;
    float3 n = n_geom;
    if (mat_ubo.alpha_flags.z > 0.5) {
        float3 n_map = u_normal_tex.Sample(input.v_uv0).xyz * 2.0 - 1.0;
        n_map.xy *= normal_scale;
        // 按列基向量展开 TBN * n_map，避免矩阵构造行列主序歧义。
        n = safe_normalize(t_vec * n_map.x + b_vec * n_map.y + n_geom * n_map.z, n_geom);
    }

    // 2: Normals world-space visualization.
    if (pc.debug_mode == 2u) {
        return make_debug_output(float4(srgb_to_linear(n * 0.5 + 0.5), 1.0));
    }

    // 4: Faceted screen-space derivative flat shading.
    if (pc.debug_mode == 4u) {
        float3 dfx = ddx(input.v_world_pos);
        float3 dfy = ddy(input.v_world_pos);
        float3 n_flat = safe_normalize(cross(dfx, dfy), n_geom);
        if (dot(n_flat, n_geom) < 0.0) {
            n_flat = -n_flat;
        }
        float3 l_dir = safe_normalize(frame_ubo.light_dir_intensity.xyz, float3(0.55, 0.78, 0.55));
        float ndl = max(dot(n_flat, l_dir), 0.0);
        float3 flat_col = float3(0.12) + float3(0.78) * ndl;
        return make_debug_output(float4(flat_col, 1.0));
    }

    // 6: UvChecker checkerboard diagnostic.
    if (pc.debug_mode == 6u) {
        float2 cell = floor(input.v_uv0 * 8.0);
        float checker = glsl_mod(cell.x + cell.y, 2.0);
        float3 tint = float3(frac(input.v_uv0.x), frac(input.v_uv0.y), 0.35);
        float3 col = lerp(float3(0.08, 0.08, 0.12), tint, checker);
        return make_debug_output(float4(col, 1.0));
    }

    // 7: Tangent vector and handedness diagnostic.
    if (pc.debug_mode == 7u) {
        float3 t_col = t_vec * 0.5 + 0.5;
        float h_tint = (handedness < 0.0) ? 0.55 : 1.0;
        return make_debug_output(float4(srgb_to_linear(t_col * h_tint), 1.0));
    }

    // 8: VertexColor raw passthrough.
    if (pc.debug_mode == 8u) {
        return make_debug_output(float4(srgb_to_linear(input.v_color), 1.0));
    }

    // 9: Depth Reverse-Z linear visualization.
    if (pc.debug_mode == 9u) {
        float d = clamp(frag_coord.z, 0.0, 1.0);
        float near_p = max(frame_ubo.env_params.z, 1e-6);
        float far_p = max(frame_ubo.env_params.w, near_p * 1.001 + 1e-6);
        float norm_d;
        if (frame_ubo.debug_params.z > 0.5) {
            norm_d = 1.0 - d;
        } else {
            float linear = (near_p * far_p) / max(near_p + d * (far_p - near_p), 1e-12);
            norm_d = clamp((linear - near_p) / (far_p - near_p), 0.0, 1.0);
        }
        float vis = 1.0 - norm_d;
        return make_debug_output(float4(float3(vis), 1.0));
    }

    // 11: MatCap spherical environment mapping.
    if (pc.debug_mode == 11u) {
        float3 view_n = safe_normalize(mul(frame_ubo.view, float4(n, 0.0)).xyz, float3(0.0, 0.0, 1.0));
        float2 matcap_uv = float2(view_n.x * 0.49 + 0.5, 0.5 - view_n.y * 0.49);
        float3 mc = srgb_to_linear(u_matcap_tex.Sample(matcap_uv).rgb);
        return make_debug_output(float4(mc, alpha));
    }

    // 0 (SolidLit) / 5 (SolidWithWireframe 首遍): 完整 PBR + IBL + CSM 主光阴影 + 多点光/聚光直接光照。
    float metallic = clamp(mat_ubo.pbr_params.x + input.v_inst_mat_params.y, 0.0, 1.0);
    float roughness = clamp(mat_ubo.pbr_params.y * max(input.v_inst_mat_params.x, 0.0), 0.04, 1.0);
    float occlusion_strength = clamp(mat_ubo.pbr_params.w, 0.0, 1.0);
    float ao = 1.0;

    if (mat_ubo.alpha_flags.w > 0.5) {
        float3 orm = u_orm_tex.Sample(input.v_uv0).rgb;
        ao = lerp(1.0, orm.r, occlusion_strength);
        roughness = clamp(roughness * orm.g, 0.04, 1.0);
        metallic = clamp(metallic * orm.b, 0.0, 1.0);
    }
    if (frame_ubo.material_override_params.x >= 0.0) {
        roughness = clamp(frame_ubo.material_override_params.x, 0.04, 1.0);
    }
    if (frame_ubo.material_override_params.y >= 0.0) {
        metallic = clamp(frame_ubo.material_override_params.y, 0.0, 1.0);
    }

    float3 v = safe_normalize(frame_ubo.camera_pos_exposure.xyz - input.v_world_pos, float3(0.0, 0.0, 1.0));
    float3 l = safe_normalize(frame_ubo.light_dir_intensity.xyz, float3(0.55, 0.78, 0.55));
    float3 h = safe_normalize(v + l, l);
    float ndotv = max(dot(n, v), 1e-4);
    float ndotl = max(dot(n, l), 0.0);
    float ndoth = max(dot(n, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);
    float3 f0 = lerp(float3(0.04), albedo, metallic);

    uint mat_flags = pbr_material_flags(mat_ubo.extra_flags);
    bool has_pbr_ext = pbr_has_any_extension(mat_flags);

    float3 f = fresnel_schlick(hdotv, f0);
    float3 specular;
    if (has_pbr_ext && ((mat_flags & MAT_FLAG_ANISOTROPY) != 0u)) {
        specular = evaluate_anisotropic_ggx_specular(
            mat_ubo.anisotropy_params,
            t_vec,
            b_vec,
            n,
            v,
            l,
            h,
            roughness,
            f,
            ndotv,
            ndotl
        );
    } else {
        float d = distribution_ggx(ndoth, roughness);
        float g = geometry_smith(ndotv, ndotl, roughness);
        specular = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    }

    float3 kd = (float3(1.0) - f) * (1.0 - metallic);
    float3 diffuse = kd * albedo / PI;
    float4 view_pos = mul(frame_ubo.view, float4(input.v_world_pos, 1.0));
    float linear_view_depth = max(-view_pos.z, 0.0);

    float3 radiance = max(frame_ubo.light_color_env_intensity.rgb, float3(0.0))
        * max(frame_ubo.light_dir_intensity.w, 0.0);
    float shadow = sample_shadow_pcf(input.v_world_pos, n_geom, ndotl, linear_view_depth)
        * sample_cloud_shadow(input.v_world_pos);
    float3 direct = (diffuse + specular) * radiance * ndotl * shadow;

    // 累加多点光源与聚光灯直接 PBR 光照（复用 `unbound.lighting` 公共模块）。
    uint point_count = min(light_ubo.header.point_count, MAX_POINT_LIGHTS);
    for (uint i = 0u; i < point_count; ++i) {
        LightSample s = sample_point_light(light_ubo.point_lights[i], input.v_world_pos);
        if (s.attenuation > 0.0) {
            direct += eval_pbr_direct(n, v, s.dir_to_light, s.radiance, albedo, metallic, roughness, f0);
        }
    }
    uint spot_count = min(light_ubo.header.spot_count, MAX_SPOT_LIGHTS);
    for (uint i = 0u; i < spot_count; ++i) {
        LightSample s = sample_spot_light(light_ubo.spot_lights[i], input.v_world_pos);
        if (s.attenuation > 0.0) {
            direct += eval_pbr_direct(n, v, s.dir_to_light, s.radiance, albedo, metallic, roughness, f0);
        }
    }

    float env_intensity = max(frame_ubo.light_color_env_intensity.w, 0.0);
    float env_rot = frame_ubo.env_params.x;
    float3 n_env = rotate_y(n, env_rot);
    float3 r_world = reflect(-v, n);
    float3 r_env = rotate_y(r_world, env_rot);

    float3 irradiance = sample_ibl_irradiance(input.v_world_pos, n, n_env);
    float3 sky_prefiltered = sample_ibl_prefilter(r_env, roughness);

    // Evaluate Reflection Probes once per fragment and share selection with Clearcoat.
    bool has_reflection_probes =
        is_valid_handle(env_ubo.probe_buffer_handle) && env_ubo.probe_count > 0u;
    ProbeSelection probe_sel;
    probe_sel.first.index = -1;
    probe_sel.first.priority = -2147483647 - 1;
    probe_sel.first.weight = 0.0;
    probe_sel.second = probe_sel.first;
    probe_sel.total_weight = 0.0;

    float3 prefiltered = sky_prefiltered;
    if (has_reflection_probes) {
        probe_sel = select_top2_probes(
            bindless_reflection_probes[NonUniformResourceIndex(env_ubo.probe_buffer_handle)],
            env_ubo.probe_count,
            input.v_world_pos
        );
        ProbeEvalResult base_probe = eval_reflection_probes_and_fallback(
            bindless_cubemaps,
            bindless_samplers,
            bindless_reflection_probes[NonUniformResourceIndex(env_ubo.probe_buffer_handle)],
            probe_sel,
            input.v_world_pos,
            r_world,
            roughness,
            sky_prefiltered
        );
        prefiltered = base_probe.final_ibl;
    }

    float2 env_brdf = sample_ibl_brdf_lut(ndotv, roughness);
    IblSplitResult ibl_split = eval_ibl_multiscatter_brdf_split(
        f0,
        metallic,
        albedo,
        env_brdf,
        irradiance,
        prefiltered
    );
    float3 ibl_diffuse = ibl_split.diffuse * env_intensity * ao;
    float3 spec_ibl_after_probe = ibl_split.specular * env_intensity * ao;

    // Advanced PBR material extension hooks (zero read / zero ALU early exit when disabled).
    if (has_pbr_ext) {
        if ((mat_flags & MAT_FLAG_SUBSURFACE) != 0u) {
            direct += evaluate_subsurface_scattering(
                mat_ubo.sss_color_strength,
                mat_ubo.sss_params,
                albedo,
                radiance,
                n,
                v,
                l,
                metallic
            );
        }
        if ((mat_flags & MAT_FLAG_CLEARCOAT) != 0u) {
            ClearcoatDirectResult cc = evaluate_clearcoat_direct(
                mat_ubo.clearcoat_params,
                mat_ubo.clearcoat_tint_pad,
                n_geom,
                v,
                l,
                h
            );
            float ndotl_cc = max(dot(n_geom, l), 0.0);
            direct = direct * cc.base_attenuation
                + cc.clearcoat_specular * radiance * ndotl_cc * shadow;

            float cc_roughness = clamp(mat_ubo.clearcoat_params.y, 0.045, 1.0);
            float cc_ndotv = max(dot(n_geom, v), 1e-4);
            float3 r_cc_world = reflect(-v, n_geom);
            float3 r_cc_env = rotate_y(r_cc_world, env_rot);
            float3 cc_sky_prefiltered = sample_ibl_prefilter(r_cc_env, cc_roughness);
            float3 cc_prefiltered = cc_sky_prefiltered;
            if (has_reflection_probes) {
                ProbeEvalResult cc_probe = eval_reflection_probes_and_fallback(
                    bindless_cubemaps,
                    bindless_samplers,
                    bindless_reflection_probes[NonUniformResourceIndex(env_ubo.probe_buffer_handle)],
                    probe_sel,
                    input.v_world_pos,
                    r_cc_world,
                    cc_roughness,
                    cc_sky_prefiltered
                );
                cc_prefiltered = cc_probe.final_ibl;
            }
            float2 cc_env_brdf = sample_ibl_brdf_lut(cc_ndotv, cc_roughness);
            float3 cc_tint = max(mat_ubo.clearcoat_tint_pad.rgb, float3(0.0));
            float3 cc_ibl = cc_prefiltered
                * (cc.view_fresnel * cc_env_brdf.x + saturate(mat_ubo.clearcoat_params.x) * cc_env_brdf.y)
                * cc_tint
                * env_intensity
                * ao;
            float cc_attenuation = 1.0 - cc.view_fresnel;
            ibl_diffuse *= cc_attenuation;
            spec_ibl_after_probe = spec_ibl_after_probe * cc_attenuation + cc_ibl;
        }
    }

    float3 ambient = ibl_diffuse + spec_ibl_after_probe;

    float3 emissive = srgb_to_linear(mat_ubo.emissive_strength.rgb)
        * max(mat_ubo.emissive_strength.w, 0.0)
        * max(input.v_inst_mat_params.z, 0.0);
    if (mat_ubo.extra_flags.x > 0.5) {
        emissive *= srgb_to_linear(u_emissive_tex.Sample(input.v_uv0).rgb);
    }

    FsOutput out_fs;
    out_fs.color = float4(direct + ambient + emissive, alpha);
    out_fs.spec_ibl = float4(max(spec_ibl_after_probe, float3(0.0)), 1.0);
    return out_fs;
}
