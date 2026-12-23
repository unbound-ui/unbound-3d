// 方向光阴影深度通道顶点着色器（Slang）。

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
};

struct VsOutput {
    float4 position : SV_Position;
};

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;
    output.position = mul(frame_ubo.light_view_proj, float4(input.in_pos, 1.0));
    return output;
}
