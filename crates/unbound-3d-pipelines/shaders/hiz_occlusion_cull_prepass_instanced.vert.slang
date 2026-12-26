struct InstancedPrepassPushConstants {
    float4x4 view_proj;
    float default_roughness;
    float packed_surface_flags;
    uint encoding_mode;
    uint _pad0;
};

[[vk::push_constant]]
ConstantBuffer<InstancedPrepassPushConstants> pc;

struct VsInput {
    [[vk::location(0)]] float3 in_pos : POSITION;
    [[vk::location(1)]] float3 in_normal : NORMAL;
    [[vk::location(5)]] float4 inst_model_0 : TEXCOORD5;
    [[vk::location(6)]] float4 inst_model_1 : TEXCOORD6;
    [[vk::location(7)]] float4 inst_model_2 : TEXCOORD7;
    [[vk::location(8)]] float4 inst_model_3 : TEXCOORD8;
    [[vk::location(9)]] float4 inst_color_tint : COLOR1;
    [[vk::location(10)]] float4 inst_mat_params : TEXCOORD9;
};

struct VsOutput {
    [[vk::location(0)]] float3 v_world_normal : TEXCOORD0;
    float4 position : SV_Position;
};

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;
    float4 world_pos4 = input.inst_model_0 * input.in_pos.x
        + input.inst_model_1 * input.in_pos.y
        + input.inst_model_2 * input.in_pos.z
        + input.inst_model_3;

    float3 m0 = input.inst_model_0.xyz;
    float3 m1 = input.inst_model_1.xyz;
    float3 m2 = input.inst_model_2.xyz;
    float3 n0 = cross(m1, m2);
    float3 n1 = cross(m2, m0);
    float3 n2 = cross(m0, m1);
    float3 world_normal = n0 * input.in_normal.x
        + n1 * input.in_normal.y
        + n2 * input.in_normal.z;
    float det_sign = (dot(m0, n0) < 0.0) ? -1.0 : 1.0;

    output.v_world_normal = world_normal * det_sign;
    output.position = mul(pc.view_proj, world_pos4);
    return output;
}
