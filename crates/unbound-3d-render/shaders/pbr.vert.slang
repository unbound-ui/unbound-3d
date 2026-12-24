// PBR 主通道顶点着色器（Slang）：支持 GPU Instancing 模型矩阵变换、每实例材质/颜色参数与点云模式点径设置。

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

struct PbrPushConstants {
    uint debug_mode;
};

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniform> frame_ubo;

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
    // 按列向量组合计算世界坐标，避免矩阵构造行列主序歧义。
    float4 world_pos4 = input.inst_model_0 * input.in_pos.x
        + input.inst_model_1 * input.in_pos.y
        + input.inst_model_2 * input.in_pos.z
        + input.inst_model_3;

    // 通过 3x3 伴随矩阵列向量变换法线，确保非均匀缩放与镜像变换下法线方向正确。
    float3 m0 = input.inst_model_0.xyz;
    float3 m1 = input.inst_model_1.xyz;
    float3 m2 = input.inst_model_2.xyz;
    float3 n0 = cross(m1, m2);
    float3 n1 = cross(m2, m0);
    float3 n2 = cross(m0, m1);
    float3 world_normal = n0 * input.in_normal.x
        + n1 * input.in_normal.y
        + n2 * input.in_normal.z;
    float3 world_tangent = m0 * input.in_tangent.x
        + m1 * input.in_tangent.y
        + m2 * input.in_tangent.z;
    float det_sign = (dot(m0, n0) < 0.0) ? -1.0 : 1.0;

    output.v_world_pos = world_pos4.xyz;
    output.v_normal = world_normal * det_sign;
    output.v_tangent = float4(world_tangent, input.in_tangent.w * det_sign);
    output.v_uv0 = input.in_uv0;
    output.v_color = input.in_color;
    output.v_inst_color = input.inst_color_tint;
    output.v_inst_mat_params = input.inst_mat_params;
    output.position = mul(frame_ubo.view_proj, world_pos4);
    // 点云调试模式（3）使用宿主下发的点大小参数，其余模式保持默认 1.0。
    output.point_size = (pc.debug_mode == 3u) ? frame_ubo.debug_params.x : 1.0;
    return output;
}
