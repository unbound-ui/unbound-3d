// 方向光阴影深度通道顶点着色器（Slang）：
// - `main`：向后兼容既有单阴影贴图管线（消费 `frame_ubo.light_view_proj`，零 Push Constants）。
// - `main_csm`：支持 CSM 多级联 `light_view_proj` 切片/视口与 2D Atlas 象限渲染（消费 Push Constants）。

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

/// CSM 多级联阴影深度通道 Push Constants（80 字节）。
struct CsmCascadePushConstants {
    /// 当前级联的正交光空间视图投影矩阵（列主序，`[0, 1]` 深度）。
    float4x4 light_view_proj;
    /// Atlas NDC 视口变换 `(scale_x, scale_y, offset_x, offset_y)`；
    /// 独立切片渲染传 `(1.0, 1.0, 0.0, 0.0)`，2x2 Atlas 象限传 `(0.5, 0.5, ±0.5, ±0.5)`。
    float4 atlas_ndc_transform;
};

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniform> frame_ubo;

[[vk::push_constant]]
CsmCascadePushConstants csm_pc;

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

float4 compute_instanced_world_pos(VsInput input) {
    return input.inst_model_0 * input.in_pos.x
        + input.inst_model_1 * input.in_pos.y
        + input.inst_model_2 * input.in_pos.z
        + input.inst_model_3;
}

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;
    float4 world_pos4 = compute_instanced_world_pos(input);
    output.position = mul(frame_ubo.light_view_proj, world_pos4);
    return output;
}

[shader("vertex")]
VsOutput main_csm(VsInput input) {
    VsOutput output;
    float4 world_pos4 = compute_instanced_world_pos(input);
    float4 clip = mul(csm_pc.light_view_proj, world_pos4);
    // 将当前级联裁剪空间 XY 映射至目标切片或 2D Atlas 象限视口。
    clip.xy = clip.xy * csm_pc.atlas_ndc_transform.xy + csm_pc.atlas_ndc_transform.zw * clip.w;
    output.position = clip;
    return output;
}
