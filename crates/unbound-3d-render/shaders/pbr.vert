#version 460

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec4 in_tangent;
layout(location = 3) in vec2 in_uv0;
layout(location = 4) in vec3 in_color;

layout(set = 0, binding = 0, std140) uniform FrameUniform {
    mat4 view_proj;
    vec4 camera_pos_exposure;
    vec4 light_dir_intensity;
    vec4 light_color_env_intensity;
    vec4 env_params;
} frame_ubo;

layout(location = 0) out vec3 v_world_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec4 v_tangent;
layout(location = 3) out vec2 v_uv0;
layout(location = 4) out vec3 v_color;

void main() {
    v_world_pos = in_pos;
    v_normal = in_normal;
    v_tangent = in_tangent;
    v_uv0 = in_uv0;
    v_color = in_color;
    gl_Position = frame_ubo.view_proj * vec4(in_pos, 1.0);
}
