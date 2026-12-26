// 动态实例覆盖速度图顶点着色器（独立 128B PushConstant，不挤占 Prepass 预算）。
//
// 输出未抖动当前帧与历史帧裁剪空间坐标，交由片元着色器计算 `mv = curr_uv - prev_uv`。

struct VsIn {
    [[vk::location(0)]] float3 position : POSITION;
};

struct VsOut {
    float4 position : SV_Position;
    [[vk::location(0)]] float4 curr_clip : TEXCOORD0;
    [[vk::location(1)]] float4 prev_clip : TEXCOORD1;
};

struct DynamicMotionPushConstants {
    float4x4 curr_mvp;
    float4x4 prev_mvp;
};

[[vk::push_constant]]
DynamicMotionPushConstants pc;

[shader("vertex")]
VsOut main(VsIn input) {
    float4 pos = float4(input.position, 1.0);
    float4 curr_clip = mul(pc.curr_mvp, pos);
    float4 prev_clip = mul(pc.prev_mvp, pos);
    VsOut out;
    out.position = curr_clip;
    out.curr_clip = curr_clip;
    out.prev_clip = prev_clip;
    return out;
}
