// 卡通反面外扩描边顶点着色器：支持平滑法线外扩、视距钳制、GPU Instancing 与蒙皮流。

import unbound.camera;
import unbound.skinning;
import unbound.toon_shading;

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

// Set 0：统一共享帧布局。
[[vk::binding(0, 0)]]
ConstantBuffer<CameraUniform> g_camera;

[[vk::binding(8, 0)]]
StructuredBuffer<ToonInstanceData> g_instances;

[[vk::binding(9, 0)]]
StructuredBuffer<SkinMat3x4> g_skin_matrices;

// Set 1：策略私有卡通材质参数（读取描边宽度、视距钳制与 CAST_OUTLINE 标记）。
[[vk::binding(0, 1)]]
ConstantBuffer<ToonMaterialParams> g_toon_material;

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
    float4 clip_pos  : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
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

    float3 world_pos = mul(inst.model, float4(local_pos, 1.0)).xyz;
    float3 smooth_world_normal = toon_safe_normalize(
        mul((float3x3)inst.normal_matrix, local_normal),
        float3(0.0, 1.0, 0.0)
    );

    uint shading_flags = asuint(g_toon_material.reception_weights.w);
    float base_width = ((shading_flags & SURFACE_FLAG_CAST_OUTLINE) != 0u)
        ? g_toon_material.outline_params.x
        : 0.0;

    float3 extruded_world_pos = toon_extrude_outline_world_pos(
        world_pos,
        smooth_world_normal,
        camera_position(g_camera),
        base_width,
        g_toon_material.outline_params.y,
        g_toon_material.outline_params.z
    );

    VertexOutput output;
    output.clip_pos = world_to_clip(g_camera, extruded_world_pos);
    output.world_pos = extruded_world_pos;
    return output;
}
