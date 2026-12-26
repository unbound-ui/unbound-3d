// 卡通（Toon）不透明主着色顶点着色器：支持 GPU Instancing 与蒙皮流，直接复用无绑定公共模块。

import unbound.camera;
import unbound.skinning;

/// 逐实例变换与蒙皮索引元数据（Set 0 共享实例缓冲）。
struct ToonInstanceData {
    float4x4 model;
    float4x4 normal_matrix;
    uint skin_palette_offset;
    uint skin_joint_count;
    uint material_index;
    uint layer_mask_low;
};

struct DrawPushConstants {
    uint first_instance;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

[[vk::push_constant]]
ConstantBuffer<DrawPushConstants> g_push;

// Set 0：统一共享帧布局（与写实 PBR 共享相机、实例与蒙皮调色板）。
[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniform> g_camera;

[[vk::binding(8, 0)]]
StructuredBuffer<ToonInstanceData> g_instances;

[[vk::binding(9, 0)]]
StructuredBuffer<SkinMat3x4> g_skin_matrices;

struct VertexInput {
    [[vk::location(0)]] float3 position : POSITION;
    [[vk::location(1)]] float3 normal   : NORMAL;
    [[vk::location(2)]] float2 uv0      : TEXCOORD0;
    [[vk::location(3)]] float4 tangent  : TANGENT;
    [[vk::location(4)]] float3 color    : COLOR0;
    [[vk::location(5)]] uint4  joints   : BLENDINDICES;
    [[vk::location(6)]] float4 weights  : BLENDWEIGHT;
};

struct VertexOutput {
    float4 clip_pos     : SV_Position;
    [[vk::location(0)]] float3 world_pos    : TEXCOORD0;
    [[vk::location(1)]] float3 world_normal : TEXCOORD1;
    [[vk::location(2)]] float4 world_tangent: TEXCOORD2;
    [[vk::location(3)]] float2 uv0          : TEXCOORD3;
    [[vk::location(4)]] float3 vertex_color : TEXCOORD4;
    [[vk::location(5)]] float  linear_depth : TEXCOORD5;
};

[shader("vertex")]
VertexOutput main(VertexInput input, uint instance_id : SV_InstanceID) {
    ToonInstanceData inst = g_instances[g_push.first_instance + instance_id];

    float3 local_pos = input.position;
    float3 local_normal = input.normal;
    float4 local_tangent = input.tangent;

    if (inst.skin_joint_count > 0u) {
        SkinnedPose posed = skin_vertex_pose(
            g_skin_matrices,
            inst.skin_palette_offset,
            input.joints,
            input.weights,
            local_pos,
            local_normal,
            local_tangent
        );
        local_pos = posed.position;
        local_normal = posed.normal;
        local_tangent = posed.tangent;
    }

    float4 world_pos4 = mul(inst.model, float4(local_pos, 1.0));
    float3 world_pos = world_pos4.xyz;
    float3 world_normal = normalize(mul((float3x3)inst.normal_matrix, local_normal));
    float3 world_tangent_xyz = normalize(mul((float3x3)inst.normal_matrix, local_tangent.xyz));

    float3 view_pos = world_to_view(g_camera, world_pos);

    VertexOutput output;
    output.clip_pos = world_to_clip(g_camera, world_pos);
    output.world_pos = world_pos;
    output.world_normal = world_normal;
    output.world_tangent = float4(world_tangent_xyz, local_tangent.w);
    output.uv0 = input.uv0;
    output.vertex_color = input.color;
    output.linear_depth = max(-view_pos.z, 0.0);
    return output;
}
