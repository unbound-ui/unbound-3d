// 方向光阴影深度通道顶点着色器（Slang）：支持 GPU Instancing 模型矩阵变换。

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

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniform> frame_ubo;

struct VsInput {
    [[vk::location(0)]] float3 in_pos : POSITION;
    [[vk::location(5)]] float4 inst_model_0 : TEXCOORD5;
    [[vk::location(6)]] float4 inst_model_1 : TEXCOORD6;
    [[vk::location(7)]] float4 inst_model_2 : TEXCOORD7;
    [[vk::location(8)]] float4 inst_model_3 : TEXCOORD8;
};

struct VsOutput {
    float4 position : SV_Position;
};

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;
    float4 world_pos4 = input.inst_model_0 * input.in_pos.x
        + input.inst_model_1 * input.in_pos.y
        + input.inst_model_2 * input.in_pos.z
        + input.inst_model_3;
    output.position = mul(frame_ubo.light_view_proj, world_pos4);
    return output;
}
