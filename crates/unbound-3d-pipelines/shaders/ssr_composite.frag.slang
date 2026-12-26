// Energy-conserving Split-Specular-IBL SSR composite fragment shader.
//
// Replaces only the specular environment contribution (`spec_ibl_after_probe`)
// via `lerp(spec_ibl_after_probe, ssr_radiance, w_ssr)` instead of additive
// blending, strictly preventing double energy accumulation.

[[vk::binding(0, 0)]] Texture2D<float4> u_scene_hdr;
[[vk::binding(1, 0)]] Texture2D<float4> u_spec_ibl;
[[vk::binding(2, 0)]] Texture2D<float4> u_ssr_result;
[[vk::binding(3, 0)]] SamplerState u_linear_sampler;

struct FsIn {
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

[shader("fragment")]
float4 main(FsIn input) : SV_Target0 {
    float4 scene = u_scene_hdr.SampleLevel(u_linear_sampler, input.uv, 0.0);
    float3 spec_ibl = u_spec_ibl.SampleLevel(u_linear_sampler, input.uv, 0.0).rgb;
    float4 ssr = u_ssr_result.SampleLevel(u_linear_sampler, input.uv, 0.0);

    float3 safe_scene = (any(isnan(scene.rgb)) || any(isinf(scene.rgb))) ? float3(0.0) : max(scene.rgb, float3(0.0));
    float3 safe_spec = (any(isnan(spec_ibl)) || any(isinf(spec_ibl))) ? float3(0.0) : max(spec_ibl, float3(0.0));
    float3 safe_ssr = (any(isnan(ssr.rgb)) || any(isinf(ssr.rgb))) ? float3(0.0) : max(ssr.rgb, float3(0.0));
    float w_ssr = (!isfinite(ssr.a)) ? 0.0 : saturate(ssr.a);

    float3 base_without_spec_ibl = max(safe_scene - safe_spec, float3(0.0));
    float3 final_spec_env = lerp(safe_spec, safe_ssr, w_ssr);
    return float4(base_without_spec_ibl + final_spec_env, scene.a);
}
