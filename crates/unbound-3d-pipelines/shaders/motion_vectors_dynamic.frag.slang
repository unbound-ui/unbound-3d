// 动态实例覆盖速度图片元着色器（输出 `Rg16Float`）。
//
// 严格复用 `unbound.camera` 冻结符号契约：`mv = curr_uv - prev_uv`（`prev_uv = curr_uv - mv`，未抖动）。

import unbound.camera;

struct FsIn {
    [[vk::location(0)]] float4 curr_clip : TEXCOORD0;
    [[vk::location(1)]] float4 prev_clip : TEXCOORD1;
};

[shader("fragment")]
float2 main(FsIn input) : SV_Target0 {
    float2 mv = compute_motion_vector_from_clip(input.curr_clip, input.prev_clip);
    if (any(isnan(mv)) || any(isinf(mv))) {
        return float2(0.0, 0.0);
    }
    return mv;
}
