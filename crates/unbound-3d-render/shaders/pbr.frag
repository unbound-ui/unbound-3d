#version 460

layout(location = 0) in vec3 v_world_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec4 v_tangent;
layout(location = 3) in vec2 v_uv0;
layout(location = 4) in vec3 v_color;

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
    vec4 wireframe_color_opacity;
    vec4 material_override_params;
} frame_ubo;

layout(set = 0, binding = 1) uniform sampler2D u_brdf_lut;
layout(set = 0, binding = 2) uniform samplerCube u_prefilter_env;
layout(set = 0, binding = 3) uniform sampler2D u_shadow_map;
layout(set = 0, binding = 4) uniform sampler2D u_matcap_tex;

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

layout(push_constant) uniform PbrPushConstants {
    uint debug_mode;
} pc;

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

float sample_shadow_pcf(vec3 world_pos, vec3 n_geom, float ndotl) {
    if (frame_ubo.shadow_params.x < 0.5) {
        return 1.0;
    }
    float normal_bias = frame_ubo.shadow_params.w;
    vec4 light_clip = frame_ubo.light_view_proj * vec4(world_pos + n_geom * normal_bias, 1.0);
    vec3 proj = light_clip.xyz / max(light_clip.w, 1e-5);
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z <= 0.0 || proj.z >= 1.0) {
        return 1.0;
    }
    float base_bias = frame_ubo.shadow_params.z;
    float slope_bias = base_bias * (1.0 + (1.0 - clamp(ndotl, 0.0, 1.0)) * 2.0);
    float texel_step = frame_ubo.shadow_params.y;

    float lit = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            vec2 offset = vec2(float(dx), float(dy)) * texel_step;
            float map_depth = texture(u_shadow_map, uv + offset).r;
            lit += ((proj.z - slope_bias) <= map_depth) ? 1.0 : 0.0;
        }
    }
    return lit / 9.0;
}

void main() {
    // 10: Overdraw 叠加过度绘制热力图（尽早输出避免丢弃或光照开销）。
    if (pc.debug_mode == 10u) {
        out_hdr_color = vec4(0.18, 0.06, 0.02, 1.0);
        return;
    }

    // 1: Wireframe 线框着色（消费宿主同步的线框颜色与不透明度）。
    if (pc.debug_mode == 1u) {
        float wire_alpha = clamp(frame_ubo.wireframe_color_opacity.a, 0.0, 1.0);
        vec3 wire_rgb = max(frame_ubo.wireframe_color_opacity.rgb, vec3(0.0));
        out_hdr_color = vec4(wire_rgb, wire_alpha);
        return;
    }

    // 3: PointCloud 点云着色。
    if (pc.debug_mode == 3u) {
        out_hdr_color = vec4(1.0, 0.72, 0.12, 1.0);
        return;
    }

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

    // 切线空间正交基（TBN + 手性 tangent.w）。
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

    float normal_scale = mat_ubo.pbr_params.z;
    vec3 n = n_geom;
    if (mat_ubo.alpha_flags.z > 0.5) {
        vec3 n_map = texture(u_normal_tex, v_uv0).xyz * 2.0 - 1.0;
        n_map.xy *= normal_scale;
        n = safe_normalize(mat3(t_vec, b_vec, n_geom) * n_map, n_geom);
    }

    // 2: Normals 世界空间法线可视化。
    if (pc.debug_mode == 2u) {
        out_hdr_color = vec4(srgb_to_linear(n * 0.5 + 0.5), 1.0);
        return;
    }

    // 4: Faceted 屏幕空间导数平直刻面着色。
    if (pc.debug_mode == 4u) {
        vec3 dfx = dFdx(v_world_pos);
        vec3 dfy = dFdy(v_world_pos);
        vec3 n_flat = safe_normalize(cross(dfx, dfy), n_geom);
        if (dot(n_flat, n_geom) < 0.0) {
            n_flat = -n_flat;
        }
        vec3 l_dir = safe_normalize(frame_ubo.light_dir_intensity.xyz, vec3(0.55, 0.78, 0.55));
        float ndl = max(dot(n_flat, l_dir), 0.0);
        vec3 flat_col = vec3(0.12) + vec3(0.78) * ndl;
        out_hdr_color = vec4(flat_col, 1.0);
        return;
    }

    // 6: UvChecker 棋盘格 UV 诊断。
    if (pc.debug_mode == 6u) {
        vec2 cell = floor(v_uv0 * 8.0);
        float checker = mod(cell.x + cell.y, 2.0);
        vec3 tint = vec3(fract(v_uv0.x), fract(v_uv0.y), 0.35);
        vec3 col = mix(vec3(0.08, 0.08, 0.12), tint, checker);
        out_hdr_color = vec4(col, 1.0);
        return;
    }

    // 7: Tangent 切线向量与手性可视化。
    if (pc.debug_mode == 7u) {
        vec3 t_col = t_vec * 0.5 + 0.5;
        float h_tint = (handedness < 0.0) ? 0.55 : 1.0;
        out_hdr_color = vec4(srgb_to_linear(t_col * h_tint), 1.0);
        return;
    }

    // 8: VertexColor 原始顶点色直出。
    if (pc.debug_mode == 8u) {
        out_hdr_color = vec4(srgb_to_linear(v_color), 1.0);
        return;
    }

    // 9: Depth Reverse-Z 线性化深度可视化（近亮远暗：near -> 1.0, far -> 0.0）。
    if (pc.debug_mode == 9u) {
        float d = clamp(gl_FragCoord.z, 0.0, 1.0);
        float near_p = max(frame_ubo.env_params.z, 1e-6);
        float far_p = max(frame_ubo.env_params.w, near_p * 1.001 + 1e-6);
        float norm_d;
        if (frame_ubo.debug_params.z > 0.5) {
            norm_d = 1.0 - d;
        } else {
            float linear = (near_p * far_p) / max(near_p + d * (far_p - near_p), 1e-12);
            norm_d = clamp((linear - near_p) / (far_p - near_p), 0.0, 1.0);
        }
        float vis = 1.0 - norm_d;
        out_hdr_color = vec4(vec3(vis), 1.0);
        return;
    }

    // 11: MatCap 单槽球面环境映射。
    if (pc.debug_mode == 11u) {
        vec3 view_n = safe_normalize(mat3(frame_ubo.view) * n, vec3(0.0, 0.0, 1.0));
        vec2 matcap_uv = vec2(view_n.x * 0.49 + 0.5, 0.5 - view_n.y * 0.49);
        vec3 mc = srgb_to_linear(texture(u_matcap_tex, matcap_uv).rgb);
        out_hdr_color = vec4(mc, alpha);
        return;
    }

    // 0 (SolidLit) / 5 (SolidWithWireframe 首遍): 完整 PBR + IBL + 主光阴影。
    float metallic = clamp(mat_ubo.pbr_params.x, 0.0, 1.0);
    float roughness = clamp(mat_ubo.pbr_params.y, 0.04, 1.0);
    float occlusion_strength = clamp(mat_ubo.pbr_params.w, 0.0, 1.0);
    float ao = 1.0;

    if (mat_ubo.alpha_flags.w > 0.5) {
        vec3 orm = texture(u_orm_tex, v_uv0).rgb;
        ao = mix(1.0, orm.r, occlusion_strength);
        roughness = clamp(roughness * orm.g, 0.04, 1.0);
        metallic = clamp(metallic * orm.b, 0.0, 1.0);
    }
    if (frame_ubo.material_override_params.x >= 0.0) {
        roughness = clamp(frame_ubo.material_override_params.x, 0.04, 1.0);
    }
    if (frame_ubo.material_override_params.y >= 0.0) {
        metallic = clamp(frame_ubo.material_override_params.y, 0.0, 1.0);
    }

    vec3 v = safe_normalize(frame_ubo.camera_pos_exposure.xyz - v_world_pos, vec3(0.0, 0.0, 1.0));
    vec3 l = safe_normalize(frame_ubo.light_dir_intensity.xyz, vec3(0.55, 0.78, 0.55));
    vec3 h = safe_normalize(v + l, l);

    float ndotv = max(dot(n, v), 1e-4);
    float ndotl = max(dot(n, l), 0.0);
    float ndoth = max(dot(n, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);

    vec3 f0 = mix(vec3(0.04), albedo, metallic);

    float d = distribution_ggx(ndoth, roughness);
    float g = geometry_smith(ndotv, ndotl, roughness);
    vec3 f = fresnel_schlick(hdotv, f0);

    vec3 specular = (d * g * f) / max(4.0 * ndotv * ndotl, 1e-4);
    vec3 kd = (vec3(1.0) - f) * (1.0 - metallic);
    vec3 diffuse = kd * albedo / PI;
    vec3 radiance = max(frame_ubo.light_color_env_intensity.rgb, vec3(0.0))
        * max(frame_ubo.light_dir_intensity.w, 0.0);
    float shadow = sample_shadow_pcf(v_world_pos, n_geom, ndotl);
    vec3 direct = (diffuse + specular) * radiance * ndotl * shadow;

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

    vec3 emissive = srgb_to_linear(mat_ubo.emissive_strength.rgb)
        * max(mat_ubo.emissive_strength.w, 0.0);
    if (mat_ubo.extra_flags.x > 0.5) {
        emissive *= srgb_to_linear(texture(u_emissive_tex, v_uv0).rgb);
    }

    out_hdr_color = vec4(direct + ambient + emissive, alpha);
}
