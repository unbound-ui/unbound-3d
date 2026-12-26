// SMAA Pass 2：纯解析梯形覆盖面积混合权重计算片元着色器（零外部 AreaTex/SearchTex 文件依赖）。

[[vk::binding(0, 0)]]
Texture2D<float4> u_edges;

[[vk::binding(1, 0)]]
SamplerState u_sampler;

struct SmaaWeightPushConstants {
    float2 inv_screen_size;
    float max_search_steps;
    float _pad;
};

[[vk::push_constant]]
SmaaWeightPushConstants pc;

float2 sample_edge(float2 uv, float2 offset_px) {
    return u_edges.Sample(u_sampler, uv + offset_px * pc.inv_screen_size).rg;
}

float2 analytic_area(
    float d_neg,
    float d_pos,
    float neg_side_a,
    float neg_side_b,
    float pos_side_a,
    float pos_side_b
) {
    float span = d_neg + d_pos + 1.0;
    float d_min = min(d_neg, d_pos);
    float coverage = clamp(0.5 - (d_min + 0.5) / max(span, 1.0), 0.0, 0.5);

    bool near_neg = d_neg <= d_pos;
    float side_a = near_neg ? neg_side_a : pos_side_a;
    float side_b = near_neg ? neg_side_b : pos_side_b;

    float w_a = (side_a > 0.5) ? coverage : 0.0;
    float w_b = (side_b > 0.5) ? coverage : 0.0;

    if (w_a == 0.0 && w_b == 0.0 && (neg_side_a + neg_side_b + pos_side_a + pos_side_b) > 0.5) {
        float fallback = coverage * 0.5;
        w_a = ((neg_side_a + pos_side_a) > 0.5) ? fallback : 0.0;
        w_b = ((neg_side_b + pos_side_b) > 0.5) ? fallback : 0.0;
    }
    return float2(w_a, w_b);
}

[shader("fragment")]
float4 main([[vk::location(0)]] float2 uv : TEXCOORD0) : SV_Target0 {
    float2 e = sample_edge(uv, float2(0.0, 0.0));
    int max_steps = int(clamp(pc.max_search_steps, 1.0, 32.0));
    float4 weights = float4(0.0, 0.0, 0.0, 0.0);

    if (e.g > 0.5) {
        float d_left = 0.0;
        for (int i = 1; i <= 32; ++i) {
            if (i > max_steps) break;
            if (sample_edge(uv, float2(-float(i), 0.0)).g < 0.5) break;
            d_left = float(i);
        }
        float d_right = 0.0;
        for (int i = 1; i <= 32; ++i) {
            if (i > max_steps) break;
            if (sample_edge(uv, float2(float(i), 0.0)).g < 0.5) break;
            d_right = float(i);
        }

        float left_top = sample_edge(uv, float2(-d_left, -1.0)).r;
        float left_bot = sample_edge(uv, float2(-d_left,  0.0)).r;
        float right_top = sample_edge(uv, float2(d_right + 1.0, -1.0)).r;
        float right_bot = sample_edge(uv, float2(d_right + 1.0,  0.0)).r;

        weights.rg = analytic_area(d_left, d_right, left_top, left_bot, right_top, right_bot);
    }

    if (e.r > 0.5) {
        float d_up = 0.0;
        for (int i = 1; i <= 32; ++i) {
            if (i > max_steps) break;
            if (sample_edge(uv, float2(0.0, -float(i))).r < 0.5) break;
            d_up = float(i);
        }
        float d_down = 0.0;
        for (int i = 1; i <= 32; ++i) {
            if (i > max_steps) break;
            if (sample_edge(uv, float2(0.0, float(i))).r < 0.5) break;
            d_down = float(i);
        }

        float up_left = sample_edge(uv, float2(-1.0, -d_up)).g;
        float up_right = sample_edge(uv, float2(0.0, -d_up)).g;
        float down_left = sample_edge(uv, float2(-1.0, d_down + 1.0)).g;
        float down_right = sample_edge(uv, float2(0.0, d_down + 1.0)).g;

        weights.ba = analytic_area(d_up, d_down, up_left, up_right, down_left, down_right);
    }

    return weights;
}
