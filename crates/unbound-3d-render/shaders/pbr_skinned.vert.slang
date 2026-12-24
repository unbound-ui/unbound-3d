// PBR 主通道 GPU 蒙皮顶点着色器（Slang）：
// - Binding 0：64B 静态 PBR 顶点流（loc 0..=4）；
// - Binding 1：24B 分离蒙皮顶点流（loc 11 JOINTS_0, loc 12 WEIGHTS_0）；
// - Binding 2：96B GPU Instancing 流（loc 5..=10 模型/染色/材质参数 + loc 13 实例骨骼池偏移）；
// - Set 0 Binding 5：每帧环形全局 SSBO 48B Mat3x4 骨骼矩阵池（std430 布局）；
// - 含骨骼与实例两级非均匀缩放/镜像的 3x3 伴随矩阵法线变换。

struct FrameUniform {
    float4x4 view_proj;
    float4x4 view;
    float4x4 light_view_proj;
    float4 camera_pos_exposure;
    float4 light_dir_intensity;
    float4 light_color_env_intensity;
    float4 env_params;
    float4 shadow_params;
    float4 debug_params;
    float4 wireframe_color_opacity;
    float4 material_override_params;
};

struct Mat3x4 {
    float4 row0;
    float4 row1;
    float4 row2;
};

struct PbrPushConstants {
    uint debug_mode;
};

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniform> frame_ubo;

[[vk::binding(5, 0)]]
StructuredBuffer<Mat3x4> skin_matrices;

[[vk::push_constant]]
PbrPushConstants pc;

struct VsInput {
    [[vk::location(0)]] float3 in_pos : POSITION;
    [[vk::location(1)]] float3 in_normal : NORMAL;
    [[vk::location(2)]] float4 in_tangent : TANGENT;
    [[vk::location(3)]] float2 in_uv0 : TEXCOORD0;
    [[vk::location(4)]] float3 in_color : COLOR0;
    [[vk::location(5)]] float4 inst_model_0 : TEXCOORD5;
    [[vk::location(6)]] float4 inst_model_1 : TEXCOORD6;
    [[vk::location(7)]] float4 inst_model_2 : TEXCOORD7;
    [[vk::location(8)]] float4 inst_model_3 : TEXCOORD8;
    [[vk::location(9)]] float4 inst_color_tint : COLOR1;
    [[vk::location(10)]] float4 inst_mat_params : TEXCOORD9;
    [[vk::location(11)]] uint4 in_joints : BLENDINDICES0;
    [[vk::location(12)]] float4 in_weights : BLENDWEIGHT0;
    [[vk::location(13)]] uint inst_skin_offset : TEXCOORD10;
};

struct VsOutput {
    [[vk::location(0)]] float3 v_world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 v_normal : TEXCOORD1;
    [[vk::location(2)]] float4 v_tangent : TEXCOORD2;
    [[vk::location(3)]] float2 v_uv0 : TEXCOORD3;
    [[vk::location(4)]] float3 v_color : TEXCOORD4;
    [[vk::location(5)]] float4 v_inst_color : TEXCOORD5;
    [[vk::location(6)]] float4 v_inst_mat_params : TEXCOORD6;
    float4 position : SV_Position;
    float point_size : SV_PointSize;
};

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;

    // 1) 4 骨骼线性混合蒙皮（LBS），按有效权重归一化防止退化全零。
    float4 raw_w = max(input.in_weights, float4(0.0, 0.0, 0.0, 0.0));
    float w_sum = raw_w.x + raw_w.y + raw_w.z + raw_w.w;
    float4 w = (w_sum > 1e-5) ? (raw_w / w_sum) : float4(1.0, 0.0, 0.0, 0.0);

    uint base_idx = input.inst_skin_offset;
    Mat3x4 jm0 = skin_matrices[base_idx + input.in_joints.x];
    Mat3x4 jm1 = skin_matrices[base_idx + input.in_joints.y];
    Mat3x4 jm2 = skin_matrices[base_idx + input.in_joints.z];
    Mat3x4 jm3 = skin_matrices[base_idx + input.in_joints.w];

    float4 srow0 = jm0.row0 * w.x + jm1.row0 * w.y + jm2.row0 * w.z + jm3.row0 * w.w;
    float4 srow1 = jm0.row1 * w.x + jm1.row1 * w.y + jm2.row1 * w.z + jm3.row1 * w.w;
    float4 srow2 = jm0.row2 * w.x + jm1.row2 * w.y + jm2.row2 * w.z + jm3.row2 * w.w;

    float4 local_pos4 = float4(input.in_pos, 1.0);
    float3 skinned_pos = float3(
        dot(srow0, local_pos4),
        dot(srow1, local_pos4),
        dot(srow2, local_pos4)
    );

    // 骨骼级 3x3 伴随矩阵（逆转置等价）法线变换，确保非均匀缩放与镜像下法线方向正确。
    float3 s0 = float3(srow0.x, srow1.x, srow2.x);
    float3 s1 = float3(srow0.y, srow1.y, srow2.y);
    float3 s2 = float3(srow0.z, srow1.z, srow2.z);
    float3 sn0 = cross(s1, s2);
    float3 sn1 = cross(s2, s0);
    float3 sn2 = cross(s0, s1);
    float skin_det_sign = (dot(s0, sn0) < 0.0) ? -1.0 : 1.0;
    float3 skinned_normal = (sn0 * input.in_normal.x
        + sn1 * input.in_normal.y
        + sn2 * input.in_normal.z) * skin_det_sign;
    float3 skinned_tangent = s0 * input.in_tangent.x
        + s1 * input.in_tangent.y
        + s2 * input.in_tangent.z;
    float skinned_handedness = input.in_tangent.w * skin_det_sign;

    // 2) 实例级世界变换矩阵与 3x3 伴随法线变换。
    float4 world_pos4 = input.inst_model_0 * skinned_pos.x
        + input.inst_model_1 * skinned_pos.y
        + input.inst_model_2 * skinned_pos.z
        + input.inst_model_3;

    float3 m0 = input.inst_model_0.xyz;
    float3 m1 = input.inst_model_1.xyz;
    float3 m2 = input.inst_model_2.xyz;
    float3 n0 = cross(m1, m2);
    float3 n1 = cross(m2, m0);
    float3 n2 = cross(m0, m1);
    float3 world_normal = n0 * skinned_normal.x
        + n1 * skinned_normal.y
        + n2 * skinned_normal.z;
    float3 world_tangent = m0 * skinned_tangent.x
        + m1 * skinned_tangent.y
        + m2 * skinned_tangent.z;
    float det_sign = (dot(m0, n0) < 0.0) ? -1.0 : 1.0;

    output.v_world_pos = world_pos4.xyz;
    output.v_normal = world_normal * det_sign;
    output.v_tangent = float4(world_tangent, skinned_handedness * det_sign);
    output.v_uv0 = input.in_uv0;
    output.v_color = input.in_color;
    output.v_inst_color = input.inst_color_tint;
    output.v_inst_mat_params = float4(input.inst_mat_params.xyz, 0.0);
    output.position = mul(frame_ubo.view_proj, world_pos4);
    output.point_size = (pc.debug_mode == 3u) ? frame_ubo.debug_params.x : 1.0;
    return output;
}
