// 卡通（Toon）不透明主着色片元着色器：零 PBR 硬编码，完整复用共享 CSM、GTAO、多光源与高度雾模块。

import unbound.camera;
import unbound.lighting;
import unbound.csm_shadow;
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

    // 主方向光卡通色阶、阶梯高光、边缘光与环境光着色。
    float3 ambient_radiance = max(sun_radiance * 0.22, float3(0.08, 0.08, 0.10));
    float3 hdr_color = toon_shade_directional(
        mat,
        n,
        v,
        sun_dir,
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
