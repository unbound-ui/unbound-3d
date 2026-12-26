// 卡通（Toon）不透明主着色片元着色器：零 PBR 硬编码，完整复用共享 CSM、GTAO、多光源与高度雾模块。

import unbound.bindless;
import unbound.camera;
import unbound.lighting;
import unbound.csm_shadow;
import unbound.gi;
import unbound.gi_sh9_volume;
import unbound.gtao;
import unbound.height_fog;
import unbound.toon_shading;

// Set 0：统一共享帧布局（相机、多光源、CSM 级联阴影、GTAO 环境遮蔽与高度雾）。
[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniform> g_camera;

[[vk::binding(1, 0)]]
ConstantBuffer<LightBuffer> g_lights;

[[vk::binding(2, 0)]]
ConstantBuffer<CsmShadowUniform> g_csm;

[[vk::binding(3, 0)]]
Texture2DArray g_csm_shadow_map;

[[vk::binding(4, 0)]]
SamplerState g_shadow_sampler;

[[vk::binding(5, 0)]]
Texture2D g_gtao_texture;

[[vk::binding(6, 0)]]
SamplerState g_linear_sampler;

[[vk::binding(7, 0)]]
ConstantBuffer<HeightFogParams> g_height_fog;

// Environment constants carrying Bindless SH9 Sky and SH9 Light Probe Volume handles
// (never expands Push Constants beyond the 128B budget).
[[vk::binding(8, 0)]]
ConstantBuffer<EnvironmentConstants> g_env;

// Global Bindless Set 2 SSBO arrays for SH9 probes and SH9 volume descriptors.
[[vk::binding(2, 2)]]
StructuredBuffer<GpuSh9Probe> bindless_sh9_probes[];

[[vk::binding(2, 2)]]
StructuredBuffer<GpuSh9VolumeDesc> bindless_sh9_volumes[];

// Set 1：策略私有卡通材质布局（独立于写实 PBR 材质绑定）。
[[vk::binding(0, 1)]]
ConstantBuffer<ToonMaterialParams> g_toon_material;

[[vk::binding(1, 1)]]
Texture2D g_base_color_tex;

[[vk::binding(2, 1)]]
Texture2D g_ramp_tex;

[[vk::binding(3, 1)]]
Texture2D g_normal_tex;

[[vk::binding(4, 1)]]
SamplerState g_material_sampler;

struct FragmentInput {
    float4 clip_pos     : SV_Position;
    [[vk::location(0)]] float3 world_pos    : TEXCOORD0;
    [[vk::location(1)]] float3 world_normal : TEXCOORD1;
    [[vk::location(2)]] float4 world_tangent: TEXCOORD2;
    [[vk::location(3)]] float2 uv0          : TEXCOORD3;
    [[vk::location(4)]] float3 vertex_color : TEXCOORD4;
    [[vk::location(5)]] float  linear_depth : TEXCOORD5;
};

// Resolves the active SH9 probe for stylized Toon ambient lighting when RECEIVE_IBL is set.
bool resolve_toon_sh9_probe(float3 world_pos, float3 world_normal, out GpuSh9Probe out_probe) {
    out_probe = sh9_probe_zero();
    bool has_sky = is_valid_handle(g_env.sh9_id_a);
    if (has_sky) {
        GpuSh9Probe sky_a = bindless_sh9_probes[NonUniformResourceIndex(g_env.sh9_id_a)][0];
        float blend = saturate(g_env.env_blend);
        if (blend > 1e-4 && is_valid_handle(g_env.sh9_id_b)) {
            GpuSh9Probe sky_b = bindless_sh9_probes[NonUniformResourceIndex(g_env.sh9_id_b)][0];
            out_probe = sh9_probe_lerp(sky_a, sky_b, blend);
        } else {
            out_probe = sky_a;
        }
    }

    if (!is_valid_handle(g_env.sh9_volume_buffer_handle) || g_env.sh9_volume_count == 0u) {
        return has_sky;
    }

    uint vol_count = min(g_env.sh9_volume_count, 8u);
    int best_priority = -2147483647 - 1;
    float best_edge = 0.0;
    int best_idx = -1;

    for (uint i = 0u; i < vol_count; ++i) {
        GpuSh9VolumeDesc desc =
            bindless_sh9_volumes[NonUniformResourceIndex(g_env.sh9_volume_buffer_handle)][i];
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
        return has_sky;
    }

    GpuSh9VolumeDesc chosen =
        bindless_sh9_volumes[NonUniformResourceIndex(g_env.sh9_volume_buffer_handle)][uint(best_idx)];
    out_probe = sample_sh9_volume(
        chosen,
        bindless_sh9_probes[NonUniformResourceIndex(chosen.probe_buffer_handle)],
        world_pos,
        world_normal,
        out_probe
    );
    return true;
}

[shader("fragment")]
float4 main(FragmentInput input) : SV_Target0 {
    float3 n = toon_safe_normalize(input.world_normal, float3(0.0, 1.0, 0.0));
    float3 v = view_direction(g_camera, input.world_pos);
    float3 cam_pos = camera_position(g_camera);

    // 采样卡通主反照率纹理并与顶点色、材质基础色相乘。
    float4 sampled_base = g_base_color_tex.Sample(g_material_sampler, input.uv0);
    ToonMaterialParams mat = g_toon_material;
    mat.base_color = float4(
        max(mat.base_color.rgb * sampled_base.rgb * input.vertex_color, float3(0.0, 0.0, 0.0)),
        saturate(mat.base_color.a * sampled_base.a)
    );

    uint shading_flags = asuint(mat.reception_weights.w);

    // 主方向光采样（来自共享 LightBuffer，无方向光时安全回退至默认顶光）。
    float3 sun_dir = float3(0.0, 1.0, 0.0);
    float3 sun_radiance = float3(0.0, 0.0, 0.0);
    if (g_lights.header.directional_count > 0u) {
        LightSample sun = sample_directional_light(g_lights.directional_lights[0]);
        sun_dir = sun.dir_to_light;
        sun_radiance = sun.radiance;
    }
    float ndotl = max(dot(n, sun_dir), 0.0);

    // 共享 CSM 级联阴影采样（受材质 reception_weights.x 与 RECEIVE_SHADOWS 独立调制）。
    float shadow_vis = 1.0;
    if ((shading_flags & SURFACE_FLAG_RECEIVE_SHADOWS) != 0u && mat.reception_weights.x > 1e-4) {
        shadow_vis = csm_sample_visibility_array(
            g_csm,
            g_csm_shadow_map,
            g_shadow_sampler,
            input.world_pos,
            n,
            ndotl,
            input.linear_depth
        );
    }

    // 共享屏幕空间 GTAO 采样（受材质 reception_weights.y 与 RECEIVE_AO 独立调制）。
    float2 viewport_size = max(g_camera.clip_and_viewport.zw, float2(1.0, 1.0));
    float2 screen_uv = saturate(input.clip_pos.xy / viewport_size);
    float raw_ao = 1.0;
    if ((shading_flags & SURFACE_FLAG_RECEIVE_AO) != 0u && mat.reception_weights.y > 1e-4) {
        raw_ao = sample_screen_ao(g_gtao_texture, g_linear_sampler, screen_uv);
    }

    // Primary directional cel bands, stepped specular, rim lighting, and SH9-gated ambient.
    float3 fallback_ambient = max(sun_radiance * 0.22, float3(0.08, 0.08, 0.10));
    float3 ambient_radiance = fallback_ambient;
    float3 effective_sun_dir = sun_dir;
    if ((shading_flags & SURFACE_FLAG_RECEIVE_IBL) != 0u) {
        GpuSh9Probe sh9_probe;
        if (resolve_toon_sh9_probe(input.world_pos, n, sh9_probe)) {
            ambient_radiance = eval_toon_sh9_ambient(sh9_probe, shading_flags, fallback_ambient);
            if (g_lights.header.directional_count == 0u) {
                effective_sun_dir = eval_sh9_dominant_direction_with_fallback(sh9_probe, sun_dir);
            }
        }
    }
    float3 hdr_color = toon_shade_directional(
        mat,
        n,
        v,
        effective_sun_dir,
        sun_radiance,
        ambient_radiance,
        shadow_vis,
        raw_ao
    );

    // 可选多局部光源色阶累积（点光源与聚光灯）。
    if ((shading_flags & SURFACE_FLAG_RECEIVE_LOCAL_LIGHTS) != 0u) {
        float3 local_cel = accumulate_local_cel(
            g_lights,
            input.world_pos,
            n,
            mat.cel_and_specular_params.x,
            mat.cel_and_specular_params.y
        );
        hdr_color += mat.base_color.rgb * local_cel;
    }

    // 可选按材质独立权重调制共享高度雾。
    if ((shading_flags & SURFACE_FLAG_RECEIVE_FOG) != 0u && mat.reception_weights.z > 1e-4) {
        HeightFogEval fog = eval_height_fog(input.world_pos, cam_pos, sun_dir, g_height_fog);
        fog.fog_factor = toon_apply_fog_reception(fog.fog_factor, mat.reception_weights.z, shading_flags);
        hdr_color = apply_height_fog(hdr_color, fog);
    }

    // 防御性清理非有限值，确保输出零 NaN/Inf。
    hdr_color = float3(
        isfinite(hdr_color.x) ? max(hdr_color.x, 0.0) : 0.0,
        isfinite(hdr_color.y) ? max(hdr_color.y, 0.0) : 0.0,
        isfinite(hdr_color.z) ? max(hdr_color.z, 0.0) : 0.0
    );
    return float4(hdr_color, mat.base_color.a);
}
