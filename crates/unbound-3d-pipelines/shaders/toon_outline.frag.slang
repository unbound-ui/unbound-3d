// 卡通反面外扩描边片元着色器：输出线性 HDR 描边色并按材质权重调制共享高度雾。

import unbound.camera;
import unbound.lighting;
import unbound.height_fog;
import unbound.toon_shading;

// Set 0：统一共享帧布局。
[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniform> g_camera;

[[vk::binding(1, 0)]]
ConstantBuffer<LightBuffer> g_lights;

[[vk::binding(7, 0)]]
ConstantBuffer<HeightFogParams> g_height_fog;

// Set 1：策略私有卡通材质参数。
[[vk::binding(0, 1)]]
ConstantBuffer<ToonMaterialParams> g_toon_material;

struct FragmentInput {
    float4 clip_pos  : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
};

[shader("fragment")]
float4 main(FragmentInput input) : SV_Target0 {
    uint shading_flags = asuint(g_toon_material.reception_weights.w);
    if ((shading_flags & SURFACE_FLAG_CAST_OUTLINE) == 0u) {
        discard;
    }

    float3 outline_rgb = max(g_toon_material.outline_color.rgb, float3(0.0, 0.0, 0.0));
    float outline_alpha = saturate(g_toon_material.outline_color.a);

    if ((shading_flags & SURFACE_FLAG_RECEIVE_FOG) != 0u
        && g_toon_material.reception_weights.z > 1e-4)
    {
        float3 sun_dir = float3(0.0, 1.0, 0.0);
        if (g_lights.header.directional_count > 0u) {
            LightSample sun = sample_directional_light(g_lights.directional_lights[0]);
            sun_dir = sun.dir_to_light;
        }
        HeightFogEval fog = eval_height_fog(
            input.world_pos,
            camera_position(g_camera),
            sun_dir,
            g_height_fog
        );
        fog.fog_factor = toon_apply_fog_reception(
            fog.fog_factor,
            g_toon_material.reception_weights.z,
            shading_flags
        );
        outline_rgb = apply_height_fog(outline_rgb, fog);
    }

    outline_rgb = float3(
        isfinite(outline_rgb.x) ? max(outline_rgb.x, 0.0) : 0.0,
        isfinite(outline_rgb.y) ? max(outline_rgb.y, 0.0) : 0.0,
        isfinite(outline_rgb.z) ? max(outline_rgb.z, 0.0) : 0.0
    );
    return float4(outline_rgb, outline_alpha);
}
