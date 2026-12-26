// 全屏相机深度重投影速度图片元着色器（输出 `Rg16Float`）。
//
// 严格复用 `unbound.camera` 冻结符号契约：`mv = curr_uv - prev_uv`（`prev_uv = curr_uv - mv`，未抖动）。

import unbound.camera;

[[vk::binding(0, 0)]]
Texture2D<float> u_depth;

[[vk::binding(1, 0)]]
SamplerState u_sampler;

struct CameraMotionPushConstants {
    float4x4 curr_clip_to_prev_clip;
    float4 jitter_and_flags; // xy = curr_jitter_ndc, z = has_history, w = reverse_z
};

[[vk::push_constant]]
CameraMotionPushConstants pc;

[shader("fragment")]
float2 main(
    [[vk::location(0)]] float2 uv : TEXCOORD0,
    float4 frag_coord : SV_Position
) : SV_Target0 {
    if (pc.jitter_and_flags.z < 0.5) {
        return float2(0.0, 0.0);
    }

    float depth = u_depth.Load(int3(int2(frag_coord.xy), 0)).r;
    float2 curr_ndc_xy = uv_to_ndc(uv) - pc.jitter_and_flags.xy;
    float4 curr_clip = float4(curr_ndc_xy, depth, 1.0);
    float4 prev_clip = mul(pc.curr_clip_to_prev_clip, curr_clip);
    float2 mv = compute_motion_vector_from_clip(curr_clip, prev_clip);
    if (any(isnan(mv)) || any(isinf(mv))) {
        return float2(0.0, 0.0);
    }
    return mv;
}
