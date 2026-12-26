// Energy-conserving SSGI composite compute shader.
//
// Fuses near-field SSGI irradiance with base diffuse GI (DDGI or standalone R4 SH9)
// via `unbound.gi::blend_ssgi_energy_conserving` (strict lerp, never additive),
// while re-enforcing the [FOW-08] Toon surface flag gate at full resolution.

import unbound.gi;
import unbound.gtao;

[[vk::binding(0, 0)]] Texture2D<float4> u_base_diffuse_gi;
[[vk::binding(1, 0)]] Texture2D<float4> u_ssgi_filtered;
[[vk::binding(2, 0)]] Texture2D<float4> u_prepass_normal;
[[vk::binding(3, 0)]] SamplerState u_linear_sampler;
[[vk::binding(4, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> u_gi_output;

struct SsgiCompositePushConstants {
    float4 viewport_params;
    float4 blend_params;
};

[[vk::push_constant]] SsgiCompositePushConstants pc;

bool is_toon_suppressed(uint surface_flags) {
    return ((surface_flags & PREPASS_SURFACE_FLAG_CAST_OUTLINE) != 0u)
        || ((surface_flags & PREPASS_SURFACE_FLAG_RECEIVE_IBL) == 0u);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint out_w = uint(pc.viewport_params.x + 0.5);
    uint out_h = uint(pc.viewport_params.y + 0.5);
    if (tid.x >= out_w || tid.y >= out_h) {
        return;
    }

    int2 out_coord = int2(int(tid.x), int(tid.y));
    float2 uv = (float2(tid.xy) + 0.5) * pc.viewport_params.zw;

    float4 base_raw = u_base_diffuse_gi.Load(int3(out_coord, 0));
    float3 base_gi = all(isfinite(base_raw.rgb)) ? max(base_raw.rgb, float3(0.0)) : float3(0.0);

    float4 gbuf_raw = u_prepass_normal.Load(int3(out_coord, 0));
    float3 world_n;
    float roughness;
    uint surface_flags;
    prepass_decode_gbuffer(gbuf_raw, world_n, roughness, surface_flags);

    float4 ssgi_raw = u_ssgi_filtered.SampleLevel(u_linear_sampler, uv, 0.0);
    float3 ssgi_gi = all(isfinite(ssgi_raw.rgb)) ? max(ssgi_raw.rgb, float3(0.0)) : float3(0.0);
    float w_ssgi = isfinite(ssgi_raw.a) ? saturate(ssgi_raw.a * clamp(pc.blend_params.x, 0.0, 1.0)) : 0.0;

    if (is_toon_suppressed(surface_flags)) {
        w_ssgi = 0.0;
    }

    float3 fused = blend_ssgi_energy_conserving(base_gi, ssgi_gi, w_ssgi);
    if (!all(isfinite(fused))) {
        fused = base_gi;
        w_ssgi = 0.0;
    }

    u_gi_output[out_coord] = float4(fused, w_ssgi);
}
