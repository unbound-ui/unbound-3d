#version 460

layout(location = 0) in vec2 v_uv;

layout(set = 0, binding = 0) uniform sampler2D u_hdr_color;

layout(push_constant) uniform TonemapPushConstants {
    float exposure;
} pc;

layout(location = 0) out vec4 out_srgb_color;

vec3 aces_filmic_tonemap(vec3 x) {
    vec3 v = max(x, vec3(0.0));
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((v * (a * v + b)) / (v * (c * v + d) + e), vec3(0.0), vec3(1.0));
}

vec3 linear_to_srgb(vec3 c) {
    vec3 x = clamp(c, vec3(0.0), vec3(1.0));
    vec3 lo = x * 12.92;
    vec3 hi = 1.055 * pow(x, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), x));
}

void main() {
    vec4 hdr = texture(u_hdr_color, v_uv);
    vec3 exposed = max(hdr.rgb, vec3(0.0)) * max(pc.exposure, 0.0);
    vec3 mapped = aces_filmic_tonemap(exposed);
    out_srgb_color = vec4(linear_to_srgb(mapped), clamp(hdr.a, 0.0, 1.0));
}
