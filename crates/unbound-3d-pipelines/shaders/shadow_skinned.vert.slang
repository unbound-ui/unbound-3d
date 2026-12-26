// 方向光阴影深度通道 GPU 蒙皮顶点着色器（Slang）：
// 与 PBR 主通道严格共享同一套 48B Mat3x4 SSBO 骨骼池与实例偏移索引，确保阴影与主体姿态同步。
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

struct Mat3x4 {
    float4 row0;
    float4 row1;
    float4 row2;
};

[[vk::binding(0, 0)]]
ConstantBuffer<FrameUniform> frame_ubo;

[[vk::binding(5, 0)]]
StructuredBuffer<Mat3x4> skin_matrices;

[[vk::push_constant]]
CsmCascadePushConstants csm_pc;

struct VsInput {
    [[vk::location(0)]] float3 in_pos : POSITION;
    [[vk::location(5)]] float4 inst_model_0 : TEXCOORD5;
    [[vk::location(6)]] float4 inst_model_1 : TEXCOORD6;
    [[vk::location(7)]] float4 inst_model_2 : TEXCOORD7;
    [[vk::location(8)]] float4 inst_model_3 : TEXCOORD8;
    [[vk::location(11)]] uint4 in_joints : BLENDINDICES0;
    [[vk::location(12)]] float4 in_weights : BLENDWEIGHT0;
    [[vk::location(13)]] uint inst_skin_offset : TEXCOORD10;
};

struct VsOutput {
    float4 position : SV_Position;
};

float4 compute_skinned_world_pos(VsInput input) {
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

    return input.inst_model_0 * skinned_pos.x
        + input.inst_model_1 * skinned_pos.y
        + input.inst_model_2 * skinned_pos.z
        + input.inst_model_3;
}

[shader("vertex")]
VsOutput main(VsInput input) {
    VsOutput output;
    float4 world_pos4 = compute_skinned_world_pos(input);
    output.position = mul(frame_ubo.light_view_proj, world_pos4);
    return output;
}

[shader("vertex")]
VsOutput main_csm(VsInput input) {
    VsOutput output;
    float4 world_pos4 = compute_skinned_world_pos(input);
    float4 clip = mul(csm_pc.light_view_proj, world_pos4);
    clip.xy = clip.xy * csm_pc.atlas_ndc_transform.xy + csm_pc.atlas_ndc_transform.zw * clip.w;
    output.position = clip;
    return output;
}
