// PBR 主通道顶点着色器（Slang）：输出世界空间几何属性并支持点云模式点径设置。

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
};

struct VsOutput {
    [[vk::location(0)]] float3 v_world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 v_normal : TEXCOORD1;
    [[vk::location(2)]] float4 v_tangent : TEXCOORD2;
    [[vk::location(3)]] float2 v_uv0 : TEXCOORD3;
    [[vk::location(4)]] float3 v_color : TEXCOORD4;
    float4 position : SV_Position;
    float point_size : SV_PointSize;
};

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;
    output.v_world_pos = input.in_pos;
    output.v_normal = input.in_normal;
    output.v_tangent = input.in_tangent;
    output.v_uv0 = input.in_uv0;
    output.v_color = input.in_color;
    output.position = mul(frame_ubo.view_proj, float4(input.in_pos, 1.0));
    // 点云调试模式（3）使用宿主下发的点大小参数，其余模式保持默认 1.0。
    output.point_size = (pc.debug_mode == 3u) ? frame_ubo.debug_params.x : 1.0;
    return output;
}
