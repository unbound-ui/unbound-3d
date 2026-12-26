// 程序化大气天空盒全屏顶点着色器（Slang）：
// 使用单三角形覆盖裁剪空间，并将深度固定在远平面（Reverse-Z 为 0.0，Standard-Z 为 1.0）。

struct SkyAtmospherePushConstants {
    // xyz = camera_right * tan(fov_x / 2)，w = far_plane_ndc_z（Reverse-Z 为 0.0，Standard-Z 为 1.0）
    float4 camera_right_far_z;
    // xyz = camera_up * tan(fov_y / 2)，w = sun_disc_cos_angle
    float4 camera_up_sun_cos;
    // xyz = camera_forward（归一化），w = sun_intensity
    float4 camera_forward_sun_intensity;
    // xyz = sun_direction（指向太阳方向，归一化），w = rayleigh_strength
    float4 sun_dir_rayleigh;
    // xyz = zenith_tint（线性 RGB），w = mie_strength
    float4 zenith_tint_mie;
    // xyz = horizon_tint（线性 RGB），w = mie_anisotropy
    float4 horizon_tint_mie_g;
    // xyz = ground_color（线性 RGB），w = sun_disc_intensity
    float4 ground_color_disc_intensity;
    // x = exposure，y = horizon_falloff，z = sky_luminance_scale，w = reserved
    float4 atmosphere_params;
};

[[vk::push_constant]]
SkyAtmospherePushConstants pc;

struct VsOutput {
    [[vk::location(0)]] float2 v_ndc : TEXCOORD0;
    float4 position : SV_Position;
};

[shader("vertex")]
VsOutput main(uint vertex_index : SV_VertexID) {
    VsOutput output;
    float2 pos = float2(
        (vertex_index == 2u) ? 3.0 : -1.0,
        (vertex_index == 1u) ? 3.0 : -1.0
    );
    output.v_ndc = pos;
    output.position = float4(pos, pc.camera_right_far_z.w, 1.0);
    return output;
}
