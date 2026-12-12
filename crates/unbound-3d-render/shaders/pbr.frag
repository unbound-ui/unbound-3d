#version 460

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec4 v_tangent;
layout(location = 3) in vec2 v_uv0;
layout(location = 4) in vec3 v_color;

layout(set = 0, binding = 0, std140) uniform FrameUniform {
    mat4 view_proj;
    vec4 camera_pos_exposure;
    vec4 light_dir_intensity;
    vec4 light_color_env_intensity;
    vec4 env_params;
} frame_ubo;

layout(set = 0, binding = 1) uniform sampler2D u_brdf_lut;
layout(set = 0, binding = 2) uniform samplerCube u_prefilter_env;

layout(set = 1, binding = 0, std140) uniform MaterialUniform {
    vec4 base_color;
    vec4 emissive_strength;
    vec4 pbr_params;
    vec4 alpha_flags;
    vec4 extra_flags;
} mat_ubo;

layout(set = 1, binding = 1) uniform sampler2D u_base_color_tex;
layout(set = 1, binding = 2) uniform sampler2D u_normal_tex;
layout(set = 1, binding = 3) uniform sampler2D u_orm_tex;
layout(set = 1, binding = 4) uniform sampler2D u_emissive_tex;

layout(location = 0) out vec4 out_hdr_color;

const float PI = 3.14159265359;
const float MAX_PREFILTER_LOD = 4.0;

vec3 safe_normalize(vec3 v, vec3 fallback) {
    float len = length(v);
    return (len > 1e-5) ? (v / len) : fallback;
}

vec3 srgb_to_linear(vec3 c) {
    vec3 x = clamp(c, vec3(0.0), vec3(1.0));
    vec3 lo = x / 12.92;
    vec3 hi = pow((x + 0.055) / 1.055, vec3(2.4));
    return mix(lo, hi, step(vec3(0.04045), x));
}

vec3 rotate_y(vec3 v, float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-5);
}

float geometry_schlick_ggx(float ndotx, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) * 0.125;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-5);
}

float geometry_smith(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

vec3 fresnel_schlick(float cos_theta, vec3 f0) {
    return f0 + (vec3(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

vec3 fresnel_schlick_roughness(float cos_theta, vec3 f0, float roughness) {
    return f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

void main() {
    // sRGB BaseColor 解码至线性空间。
    vec3 albedo = srgb_to_linear(mat_ubo.base_color.rgb) * srgb_to_linear(v_color);
    float alpha = mat_ubo.base_color.a;
    if (mat_ubo.alpha_flags.y > 0.5) {
        vec4 tex_bc = texture(u_base_color_tex, v_uv0);
        albedo *= srgb_to_linear(tex_bc.rgb);
        alpha *= tex_bc.a;
    }

    // Alpha Mask 裁剪。
    float alpha_cutoff = mat_ubo.alpha_flags.x;
    if (alpha_cutoff >= 0.0 && alpha < alpha_cutoff) {
        discard;
    }

    // 统一线性 ORM 采样（R=AO, G=Roughness, B=Metallic）。
    float metallic = clamp(mat_ubo.pbr_params.x, 0.0, 1.0);
    float roughness = clamp(mat_ubo.pbr_params.y, 0.04, 1.0);
    float normal_scale = mat_ubo.pbr_params.z;
    float occlusion_strength = clamp(mat_ubo.pbr_params.w, 0.0, 1.0);
    float ao = 1.0;

    if (mat_ubo.alpha_flags.w > 0.5) {
        vec3 orm = texture(u_orm_tex, v_uv0).rgb;
        ao = mix(1.0, orm.r, occlusion_strength);
        roughness = clamp(roughness * orm.g, 0.04, 1.0);
        metallic = clamp(metallic * orm.b, 0.0, 1.0);
    }

    // 切线空间法线映射（TBN + 手性 tangent.w）。
    vec3 n_geom = safe_normalize(v_normal, vec3(0.0, 1.0, 0.0));
    if (!gl_FrontFacing) {
        n_geom = -n_geom;
    }
    vec3 t_raw = v_tangent.xyz - n_geom * dot(n_geom, v_tangent.xyz);
    vec3 t_fallback = (abs(n_geom.y) < 0.999)
        ? safe_normalize(cross(vec3(0.0, 1.0, 0.0), n_geom), vec3(1.0, 0.0, 0.0))
        : vec3(1.0, 0.0, 0.0);
    vec3 t_vec = safe_normalize(t_raw, t_fallback);
    float handedness = (v_tangent.w < 0.0) ? -1.0 : 1.0;
    vec3 b_vec = cross(n_geom, t_vec) * handedness;

    vec3 n = n_geom;
    if (mat_ubo.alpha_flags.z > 0.5) {
        vec3 n_map = texture(u_normal_tex, v_uv0).xyz * 2.0 - 1.0;
        n_map.xy *= normal_scale;
        n = safe_normalize(mat3(t_vec, b_vec, n_geom) * n_map, n_geom);
    }

    vec3 v = safe_normalize(frame_ubo.camera_pos_exposure.xyz - v_world_pos, vec3(0.0, 0.0, 1.0));
    vec3 l = safe_normalize(frame_ubo.light_dir_intensity.xyz, vec3(0.55, 0.78, 0.55));
    vec3 h = safe_normalize(v + l, l);

    float ndotv = max(dot(n, v), 1e-4);
    float ndotl = max(dot(n, l), 0.0);
    float ndoth = max(dot(n, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);

    vec3 f0 = mix(vec3(0.04), albedo, metallic);

    // Cook-Torrance GGX 直接光 BRDF。
    float d = distribution_ggx(ndoth, roughness);
    float g = geometry_smith(ndotv, ndotl, roughness);
    vec3 f = fresnel_schlick(hdotv, f0);

    vec3 specular = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
    vec3 diffuse = kd * albedo / PI;
    vec3 radiance = max(frame_ubo.light_color_env_intensity.rgb, vec3(0.0))
        * max(frame_ubo.light_dir_intensity.w, 0.0);
    vec3 direct = (diffuse + specular) * radiance * ndotl;

    // 程序化棚拍 IBL（预积分 BRDF LUT + 预滤波环境球）。
    float env_intensity = max(frame_ubo.light_color_env_intensity.w, 0.0);
    float env_rot = frame_ubo.env_params.x;
    vec3 n_env = rotate_y(n, env_rot);
    vec3 r_env = rotate_y(reflect(-v, n), env_rot);

    vec3 f_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
    vec3 kd_ibl = (vec3(1.0) - f_ibl) * (1.0 - metallic);
    vec3 irradiance = textureLod(u_prefilter_env, n_env, MAX_PREFILTER_LOD).rgb;
    vec3 ibl_diffuse = kd_ibl * irradiance * albedo;

    vec3 prefiltered = textureLod(u_prefilter_env, r_env, roughness * MAX_PREFILTER_LOD).rgb;
    vec2 env_brdf = texture(u_brdf_lut, vec2(ndotv, roughness)).rg;
    vec3 ibl_specular = prefiltered * (f_ibl * env_brdf.x + env_brdf.y);
    vec3 ambient = (ibl_diffuse + ibl_specular) * env_intensity * ao;

    // 自发光（sRGB 解码至线性空间并乘以强度倍率）。
    vec3 emissive = srgb_to_linear(mat_ubo.emissive_strength.rgb)
        * max(mat_ubo.emissive_strength.w, 0.0);
    if (mat_ubo.extra_flags.x > 0.5) {
        emissive *= srgb_to_linear(texture(u_emissive_tex, v_uv0).rgb);
    }

    out_hdr_color = vec4(direct + ambient + emissive, alpha);
}
