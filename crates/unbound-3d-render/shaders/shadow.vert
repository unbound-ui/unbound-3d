#version 460

layout(location = 0) in vec3 in_pos;

layout(set = 0, binding = 0, std140) uniform FrameUniform {
    mat4 view_proj;
    mat4 view;
    mat4 light_view_proj;
    vec4 camera_pos_exposure;
    vec4 light_dir_intensity;
    vec4 light_color_env_intensity;
    vec4 env_params;
    vec4 shadow_params;
    vec4 debug_params;
} frame_ubo;

void main() {
    gl_Position = frame_ubo.light_view_proj * vec4(in_pos, 1.0);
}
