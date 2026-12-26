struct InstancedPrepassPushConstants {
    float4x4 view_proj;
    float default_roughness;
    float packed_surface_flags;
    uint encoding_mode;
    uint _pad0;
};

[[vk::push_constant]]
ConstantBuffer<InstancedPrepassPushConstants> pc;

float2 oct_wrap(float2 v) {
    float2 sign_not_zero = float2((v.x >= 0.0) ? 1.0 : -1.0, (v.y >= 0.0) ? 1.0 : -1.0);
    return (1.0 - abs(v.yx)) * sign_not_zero;
}

float2 encode_oct_normal(float3 n) {
    float len_sq = dot(n, n);
    float3 unit_n = (len_sq > 1e-8 && !isnan(len_sq) && !isinf(len_sq))
        ? (n * rsqrt(len_sq))
        : float3(0.0, 1.0, 0.0);
    float l1 = abs(unit_n.x) + abs(unit_n.y) + abs(unit_n.z);
    float3 p = (l1 > 1e-8) ? (unit_n / l1) : float3(0.0, 1.0, 0.0);
    float2 oct = (p.z >= 0.0) ? p.xy : oct_wrap(p.xy);
    return saturate(oct * 0.5 + 0.5);
}

[shader("fragment")]
float4 main([[vk::location(0)]] float3 in_world_normal : TEXCOORD0) : SV_Target0 {
    if (pc.encoding_mode == 0u) {
        float len_sq = dot(in_world_normal, in_world_normal);
        float3 unit_n = (len_sq > 1e-8 && !isnan(len_sq) && !isinf(len_sq))
            ? (in_world_normal * rsqrt(len_sq))
            : float3(0.0, 1.0, 0.0);
        return float4(unit_n * 0.5 + 0.5, 1.0);
    }
    float2 oct01 = encode_oct_normal(in_world_normal);
    float roughness = clamp(pc.default_roughness, 0.0, 1.0);
    float packed_flags = max(pc.packed_surface_flags, 0.0);
    return float4(oct01.x, oct01.y, roughness, packed_flags);
}
