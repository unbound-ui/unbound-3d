import unbound.bindless;

struct MainPbrMdiPushConstants {
    uint frame_globals_buf_handle;
    uint material_buf_handle;
    uint instance_data_buf_handle;
    uint visible_meta_buf_handle;
    uint cmd_offset;
    uint material_count;
    uint default_material_slot;
    uint flags;
};

[[vk::push_constant]]
ConstantBuffer<MainPbrMdiPushConstants> pc;

[[vk::binding(2, 0)]]
ByteAddressBuffer bindless_storage_buffers[];

struct VsInput {
    [[vk::location(0)]] float3 in_pos : POSITION;
    [[vk::location(1)]] float3 in_normal : NORMAL;
    [[vk::location(2)]] float4 in_tangent : TANGENT;
    [[vk::location(3)]] float2 in_uv0 : TEXCOORD0;
    [[vk::location(4)]] float3 in_color : COLOR0;
    uint draw_id : SV_DrawIndex;
    uint instance_id : SV_InstanceID;
    uint base_instance : SV_StartInstanceLocation;
};

struct VsOutput {
    [[vk::location(0)]] float3 v_world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 v_normal : TEXCOORD1;
    [[vk::location(2)]] float4 v_tangent : TEXCOORD2;
    [[vk::location(3)]] float2 v_uv0 : TEXCOORD3;
    [[vk::location(4)]] float3 v_color : TEXCOORD4;
    [[vk::location(5)]] float4 v_inst_color : TEXCOORD5;
    [[vk::location(6)]] float4 v_inst_mat_params : TEXCOORD6;
    [[vk::location(7)]] nointerpolation uint v_material_slot : TEXCOORD7;
    float4 position : SV_Position;
};

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;

    uint instance_data_idx = input.base_instance + input.instance_id;
    uint material_slot = pc.default_material_slot;

    if (is_valid_handle(pc.visible_meta_buf_handle)) {
        ByteAddressBuffer meta_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.visible_meta_buf_handle)];
        uint dst_slot = pc.cmd_offset + input.draw_id;
        uint4 meta = meta_buf.Load4(dst_slot * 16u);
        instance_data_idx = meta.x + input.instance_id;
        material_slot = meta.z;
    }

    float4 m0 = float4(1.0, 0.0, 0.0, 0.0);
    float4 m1 = float4(0.0, 1.0, 0.0, 0.0);
    float4 m2 = float4(0.0, 0.0, 1.0, 0.0);
    float4 m3 = float4(0.0, 0.0, 0.0, 1.0);
    float4 inst_color = float4(1.0, 1.0, 1.0, 1.0);
    float4 inst_mat_params = float4(0.0, 0.5, 0.0, 1.0);

    if (is_valid_handle(pc.instance_data_buf_handle)) {
        ByteAddressBuffer inst_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.instance_data_buf_handle)];
        uint inst_base = instance_data_idx * 96u;
        m0 = asfloat(inst_buf.Load4(inst_base + 0u));
        m1 = asfloat(inst_buf.Load4(inst_base + 16u));
        m2 = asfloat(inst_buf.Load4(inst_base + 32u));
        m3 = asfloat(inst_buf.Load4(inst_base + 48u));
        inst_color = asfloat(inst_buf.Load4(inst_base + 64u));
        inst_mat_params = asfloat(inst_buf.Load4(inst_base + 80u));
    }

    float4 world_pos4 = m0 * input.in_pos.x
        + m1 * input.in_pos.y
        + m2 * input.in_pos.z
        + m3;

    float3 c0 = m0.xyz;
    float3 c1 = m1.xyz;
    float3 c2 = m2.xyz;
    float3 n0 = cross(c1, c2);
    float3 n1 = cross(c2, c0);
    float3 n2 = cross(c0, c1);
    float3 world_normal = n0 * input.in_normal.x
        + n1 * input.in_normal.y
        + n2 * input.in_normal.z;
    float3 world_tangent = c0 * input.in_tangent.x
        + c1 * input.in_tangent.y
        + c2 * input.in_tangent.z;
    float det_sign = (dot(c0, n0) < 0.0) ? -1.0 : 1.0;

    float4 clip_pos = world_pos4;
    if (is_valid_handle(pc.frame_globals_buf_handle)) {
        ByteAddressBuffer globals_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.frame_globals_buf_handle)];
        float4 vp0 = asfloat(globals_buf.Load4(0u));
        float4 vp1 = asfloat(globals_buf.Load4(16u));
        float4 vp2 = asfloat(globals_buf.Load4(32u));
        float4 vp3 = asfloat(globals_buf.Load4(48u));
        clip_pos = vp0 * world_pos4.x
            + vp1 * world_pos4.y
            + vp2 * world_pos4.z
            + vp3 * world_pos4.w;
    }

    output.v_world_pos = world_pos4.xyz;
    output.v_normal = world_normal * det_sign;
    output.v_tangent = float4(world_tangent, input.in_tangent.w * det_sign);
    output.v_uv0 = input.in_uv0;
    output.v_color = input.in_color;
    output.v_inst_color = inst_color;
    output.v_inst_mat_params = inst_mat_params;
    output.v_material_slot = material_slot;
    output.position = clip_pos;
    return output;
}
