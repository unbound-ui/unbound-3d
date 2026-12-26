[[vk::binding(0, 0)]] Texture2D<float4> u_cloud_history;
[[vk::binding(1, 0)]] Texture2D<float> u_scene_depth;
[[vk::binding(2, 0)]] SamplerState u_linear_sampler;

struct CloudCompositePushConstants {
    float2 cloud_inv_size;
    float sky_depth_threshold;
    float bilateral_depth_sigma;
};

[[vk::push_constant]] CloudCompositePushConstants pc;

struct FsIn {
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("fragment")]
float4 main(FsIn input) : SV_Target0 {
    float center_depth = u_scene_depth.SampleLevel(u_linear_sampler, input.uv, 0.0);
    if (isnan(center_depth) || isinf(center_depth)) {
        center_depth = 0.0;
    }

    float2 inv_sz = max(pc.cloud_inv_size, float2(1e-5, 1e-5));
    float2 cloud_size = 1.0 / inv_sz;
    float2 texel = input.uv * cloud_size - 0.5;
    float2 f = frac(texel);
    float2 base_uv = (floor(texel) + 0.5) * inv_sz;

    float2 offsets[4] = {
        float2(0.0, 0.0),
        float2(inv_sz.x, 0.0),
        float2(0.0, inv_sz.y),
        float2(inv_sz.x, inv_sz.y),
    };
    float spatial_w[4] = {
        (1.0 - f.x) * (1.0 - f.y),
        f.x * (1.0 - f.y),
        (1.0 - f.x) * f.y,
        f.x * f.y,
    };

    float sigma = max(pc.bilateral_depth_sigma, 1e-4);
    bool center_is_sky = center_depth <= pc.sky_depth_threshold;

    float4 accum = float4(0.0, 0.0, 0.0, 0.0);
    float weight_sum = 0.0;

    for (int i = 0; i < 4; ++i) {
        float2 suv = clamp(base_uv + offsets[i], float2(0.0, 0.0), float2(1.0, 1.0));
        float sd = u_scene_depth.SampleLevel(u_linear_sampler, suv, 0.0);
        if (isnan(sd) || isinf(sd)) {
            sd = 0.0;
        }
        bool sample_is_sky = sd <= pc.sky_depth_threshold;
        if (center_is_sky != sample_is_sky) {
            continue;
        }
        float depth_w = center_is_sky ? 1.0 : exp(-abs(sd - center_depth) / sigma);
        float w = spatial_w[i] * depth_w;
        float4 c = u_cloud_history.SampleLevel(u_linear_sampler, suv, 0.0);
        if (!any(isnan(c)) && !any(isinf(c))) {
            accum += float4(max(c.rgb, float3(0.0)), clamp(c.a, 0.0, 1.0)) * w;
            weight_sum += w;
        }
    }

    float4 cloud;
    if (weight_sum > 1e-5) {
        cloud = accum / weight_sum;
    } else if (center_is_sky) {
        float4 fallback = u_cloud_history.SampleLevel(u_linear_sampler, input.uv, 0.0);
        if (any(isnan(fallback)) || any(isinf(fallback))) {
            cloud = float4(0.0, 0.0, 0.0, 1.0);
        } else {
            cloud = float4(max(fallback.rgb, float3(0.0)), clamp(fallback.a, 0.0, 1.0));
        }
    } else {
        cloud = float4(0.0, 0.0, 0.0, 1.0);
    }

    return float4(max(cloud.rgb, float3(0.0)), clamp(cloud.a, 0.0, 1.0));
}
