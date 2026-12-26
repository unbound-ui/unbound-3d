// 距离与指数高度雾全屏后处理片元着色器（`HeightFogPart`）。
//
// 在线性 HDR 空间消费 `hdr_color`（binding 0）与 Reverse-Z `prepass_depth`（binding 1）：
// - 对几何片元（`depth > HEIGHT_FOG_SKY_DEPTH_THRESHOLD`）重建世界位置并调用 `unbound.height_fog::eval_height_fog`；
// - 对天空背景片元（`depth <= HEIGHT_FOG_SKY_DEPTH_THRESHOLD`）按视线仰角调用 `eval_sky_horizon_fog` 做地平线柔化；
// - 严禁覆写输入 Alpha，完整保留下游合成通道。

import unbound.height_fog;

[[vk::binding(0, 0)]]
Texture2D u_hdr_color;

[[vk::binding(1, 0)]]
Texture2D u_depth;

/// 与 Rust 侧 `HeightFogPushConstants`（128 字节）逐字节对齐。
struct HeightFogPushConstants {
    /// `xyz` = 相机世界位置，`w` = 近裁剪面距离 `near`。
    float4 cam_pos_near;
    /// `xyz` = 缩放后相机右轴（`right * half_x`），`w` = 远裁剪面距离 `far`。
    float4 cam_right_far;
    /// `xyz` = 缩放后相机上轴（`up * half_y`），`w` = 投影模式标志（`> 0.5` 正交，`<= 0.5` 透视）。
    float4 cam_up_ortho;
    /// `xyz` = 相机单位前向向量，`w` = 保留。
    float4 cam_forward_pad;
    /// 64 字节共享高度雾参数块。
    HeightFogParams fog;
};

[[vk::push_constant]]
HeightFogPushConstants pc;

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    uint color_w = 1u;
    uint color_h = 1u;
    u_hdr_color.GetDimensions(color_w, color_h);
    int2 color_coord = clamp(
        int2(uv * float2(float(color_w), float(color_h))),
        int2(0, 0),
        int2(int(color_w) - 1, int(color_h) - 1)
    );
    float4 hdr_sample = u_hdr_color.Load(int3(color_coord, 0));

    uint depth_w = 1u;
    uint depth_h = 1u;
    u_depth.GetDimensions(depth_w, depth_h);
    int2 depth_coord = clamp(
        int2(uv * float2(float(depth_w), float(depth_h))),
        int2(0, 0),
        int2(int(depth_w) - 1, int(depth_h) - 1)
    );
    float ndc_depth = u_depth.Load(int3(depth_coord, 0)).r;

    float2 ndc_xy = uv * 2.0 - 1.0;
    float3 cam_pos = pc.cam_pos_near.xyz;
    float near_plane = max(pc.cam_pos_near.w, 1e-5);
    float far_plane = max(pc.cam_right_far.w, near_plane + 1e-4);
    bool is_ortho = pc.cam_up_ortho.w > 0.5;

    float3 offset_xy = pc.cam_right_far.xyz * ndc_xy.x + pc.cam_up_ortho.xyz * ndc_xy.y;
    float3 ray_vec = is_ortho ? pc.cam_forward_pad.xyz : (pc.cam_forward_pad.xyz + offset_xy);
    float3 ray_dir = height_fog_safe_normalize(ray_vec, float3(0.0, 0.0, -1.0));

    HeightFogEval fog_eval;
    if (isnan(ndc_depth) || isinf(ndc_depth) || ndc_depth <= HEIGHT_FOG_SKY_DEPTH_THRESHOLD) {
        fog_eval = eval_sky_horizon_fog(ray_dir, cam_pos, pc.fog);
    } else {
        float clamped_d = clamp(ndc_depth, 0.0, 1.0);
        float3 world_pos;
        if (is_ortho) {
            float linear_z = far_plane - clamped_d * (far_plane - near_plane);
            world_pos = cam_pos + offset_xy + pc.cam_forward_pad.xyz * linear_z;
        } else {
            float denom = max(near_plane + clamped_d * (far_plane - near_plane), 1e-6);
            float linear_z = (near_plane * far_plane) / denom;
            world_pos = cam_pos + (pc.cam_forward_pad.xyz + offset_xy) * linear_z;
        }
        fog_eval = eval_height_fog(world_pos, cam_pos, pc.fog.sun_dir_and_horizon.xyz, pc.fog);
    }

    float3 final_rgb = apply_height_fog(hdr_sample.rgb, fog_eval);
    return float4(final_rgb, hdr_sample.a);
}
