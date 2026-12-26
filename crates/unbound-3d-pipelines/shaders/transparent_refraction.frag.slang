// 半透明与基础屏幕空间折射片元着色器。
// - 基于表面投影法线、IOR 与 thickness 偏移采样 scene_color_opaque_copy；
// - 通过不透明深度快照对比当前片元深度（Reverse-Z: sampled_depth > frag_depth），
//   自动拦截前景遮挡物并回退原始屏幕 UV，杜绝前景渗色；
// - 在片元输出末段预留指数高度雾积分挂点（fog_density > 0 时生效）。

struct TransparentPushConstants {
    float4x4 mvp;
    float4 base_color;
    float4 refraction_params;
    float4 fog_color_density;
    float4 fog_height_params;
};

[[vk::push_constant]]
ConstantBuffer<TransparentPushConstants> pc;

[[vk::binding(0, 0)]] Texture2D<float4> u_scene_color_copy;
[[vk::binding(1, 0)]] Texture2D<float> u_scene_depth_copy;
[[vk::binding(2, 0)]] SamplerState u_linear_sampler;

struct FragmentInput {
    float4 frag_coord : SV_Position;
    [[vk::location(0)]] float4 clip_pos : TEXCOORD0;
    [[vk::location(1)]] float3 clip_normal : TEXCOORD1;
    [[vk::location(2)]] float3 vertex_color : COLOR0;
    [[vk::location(3)]] float world_y : TEXCOORD2;
};

[shader("fragment")]
float4 main(FragmentInput input) : SV_Target0 {
    float inv_w = 1.0 / max(abs(input.clip_pos.w), 1e-6);
    float2 ndc = input.clip_pos.xy * inv_w;
    float2 screen_uv = clamp(ndc * 0.5 + 0.5, float2(0.0, 0.0), float2(1.0, 1.0));

    float3 surface_rgb = input.vertex_color * pc.base_color.rgb;
    float base_alpha = clamp(pc.base_color.a, 0.0, 1.0);
    float transmission = clamp(pc.refraction_params.x, 0.0, 1.0);
    float ior = clamp(pc.refraction_params.y, 1.0, 3.0);
    float thickness = max(pc.refraction_params.z, 0.0);
    float depth_sign = pc.refraction_params.w;

    float3 shaded_rgb = surface_rgb;
    float out_alpha = base_alpha;

    if (transmission > 1e-4) {
        float n_len = length(input.clip_normal);
        float2 n_xy = (n_len > 1e-5) ? (input.clip_normal.xy / n_len) : float2(0.0, 0.0);
        float ior_delta = max(ior - 1.0, 0.0);
        float2 uv_offset = n_xy * (ior_delta * thickness * 0.15);
        float2 refracted_uv = clamp(screen_uv + uv_offset, float2(0.001, 0.001), float2(0.999, 0.999));

        float sampled_depth = u_scene_depth_copy.Sample(u_linear_sampler, refracted_uv).r;
        float frag_depth = input.frag_coord.z;
        bool is_foreground = (depth_sign >= 0.0)
            ? (sampled_depth > frag_depth + 1e-4)
            : (sampled_depth < frag_depth - 1e-4);
        float2 final_uv = is_foreground ? screen_uv : refracted_uv;

        float3 bg_color = u_scene_color_copy.Sample(u_linear_sampler, final_uv).rgb;
        float3 transmitted = bg_color * surface_rgb;
        shaded_rgb = lerp(surface_rgb, transmitted, transmission);
        out_alpha = max(base_alpha, transmission);
    }

    // 预留片元级指数高度雾挂点（fog_density > 0 时按距离与高度衰减叠加雾色）。
    if (pc.fog_color_density.w > 0.0) {
        float view_dist = max(input.clip_pos.w, 0.0);
        float eff_dist = max(view_dist - pc.fog_height_params.z, 0.0);
        float height_term = exp(-pc.fog_height_params.x * max(input.world_y - pc.fog_height_params.y, 0.0));
        float fog_factor = clamp(
            1.0 - exp(-pc.fog_color_density.w * eff_dist * height_term),
            0.0,
            pc.fog_height_params.w
        );
        shaded_rgb = lerp(shaded_rgb, pc.fog_color_density.xyz, fog_factor);
    }

    return float4(shaded_rgb, out_alpha);
}
