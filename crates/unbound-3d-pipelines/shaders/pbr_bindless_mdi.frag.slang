import unbound.bindless;
import unbound.lighting;

static const float PI = 3.14159265359;
static const uint BINDLESS_PBR_MAT_FLAG_ALPHA_MASK = 1u << 0u;
static const uint BINDLESS_PBR_MAT_FLAG_UNLIT = 1u << 1u;

struct MainPbrMdiPushConstants {
    uint frame_globals_buf_handle;
    uint material_buf_handle;
    uint instance_data_buf_handle;
    uint visible_meta_buf_handle;
    uint cmd_offset;
    uint material_count;
    uint default_material_slot;
    uint flags;
};

[[vk::push_constant]]
ConstantBuffer<MainPbrMdiPushConstants> pc;

[[vk::binding(0, 0)]]
Texture2D bindless_textures[];

[[vk::binding(1, 0)]]
SamplerState bindless_samplers[];

[[vk::binding(2, 0)]]
ByteAddressBuffer bindless_storage_buffers[];

struct FsInput {
    [[vk::location(0)]] float3 v_world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 v_normal : TEXCOORD1;
    [[vk::location(2)]] float4 v_tangent : TEXCOORD2;
    [[vk::location(3)]] float2 v_uv0 : TEXCOORD3;
    [[vk::location(4)]] float3 v_color : TEXCOORD4;
    [[vk::location(5)]] float4 v_inst_color : TEXCOORD5;
    [[vk::location(6)]] float4 v_inst_mat_params : TEXCOORD6;
    [[vk::location(7)]] nointerpolation uint v_material_slot : TEXCOORD7;
};

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = (ndoth * ndoth) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometry_schlick_ggx(float ndotx, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-6);
}

float geometry_smith(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

[shader("fragment")]
float4 main(FsInput input) : SV_Target0 {
    float4 camera_pos_exposure = float4(0.0, 0.0, 5.0, 1.0);
    float4 sun_dir_intensity = float4(0.0, 1.0, 0.0, 3.0);
    float4 sun_color_ambient = float4(1.0, 1.0, 1.0, 0.25);
    float4 ambient_sky = float4(0.35, 0.45, 0.65, 1.0);
    float4 ambient_ground = float4(0.15, 0.12, 0.10, 0.0);
    uint default_sampler = INVALID_BINDLESS_HANDLE;

    if (is_valid_handle(pc.frame_globals_buf_handle)) {
        ByteAddressBuffer globals_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.frame_globals_buf_handle)];
        camera_pos_exposure = asfloat(globals_buf.Load4(64u));
        sun_dir_intensity = asfloat(globals_buf.Load4(80u));
        sun_color_ambient = asfloat(globals_buf.Load4(96u));
        ambient_sky = asfloat(globals_buf.Load4(112u));
        ambient_ground = asfloat(globals_buf.Load4(128u));
        uint4 buf_handles = globals_buf.Load4(144u);
        default_sampler = buf_handles.w;
    }

    float4 base_color_factor = float4(1.0, 1.0, 1.0, 1.0);
    float4 emissive_and_cutoff = float4(0.0, 0.0, 0.0, 0.5);
    float4 pbr_factors = float4(0.0, 0.5, 1.0, 1.0);
    uint4 tex_handles = uint4(
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE
    );
    uint4 samp_flags = uint4(
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        INVALID_BINDLESS_HANDLE,
        0u
    );

    if (is_valid_handle(pc.material_buf_handle) && pc.material_count > 0u) {
        uint mat_slot = (input.v_material_slot < pc.material_count)
            ? input.v_material_slot
            : min(pc.default_material_slot, pc.material_count - 1u);
        ByteAddressBuffer mat_buf =
            bindless_storage_buffers[NonUniformResourceIndex(pc.material_buf_handle)];
        uint mat_base = mat_slot * 80u;
        base_color_factor = asfloat(mat_buf.Load4(mat_base + 0u));
        emissive_and_cutoff = asfloat(mat_buf.Load4(mat_base + 16u));
        pbr_factors = asfloat(mat_buf.Load4(mat_base + 32u));
        tex_handles = mat_buf.Load4(mat_base + 48u);
        samp_flags = mat_buf.Load4(mat_base + 64u);
    }

    uint albedo_samp = is_valid_handle(samp_flags.x) ? samp_flags.x : default_sampler;
    uint normal_samp = is_valid_handle(samp_flags.y) ? samp_flags.y : default_sampler;
    uint orm_samp = is_valid_handle(samp_flags.z) ? samp_flags.z : default_sampler;
    uint mat_flags = samp_flags.w;

    float4 albedo_tex = sample_bindless_2d(
        bindless_textures,
        bindless_samplers,
        tex_handles.x,
        albedo_samp,
        input.v_uv0,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float alpha = saturate(base_color_factor.a * albedo_tex.a * input.v_inst_color.a);
    if ((mat_flags & BINDLESS_PBR_MAT_FLAG_ALPHA_MASK) != 0u && alpha < emissive_and_cutoff.w) {
        discard;
    }

    float3 base_color = max(
        base_color_factor.rgb * albedo_tex.rgb * input.v_color * input.v_inst_color.rgb,
        float3(0.0, 0.0, 0.0)
    );

    float4 orm_tex = sample_bindless_2d(
        bindless_textures,
        bindless_samplers,
        tex_handles.z,
        orm_samp,
        input.v_uv0,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float metallic = saturate(pbr_factors.x * orm_tex.b);
    float roughness = clamp(pbr_factors.y * orm_tex.g, 0.04, 1.0);
    float ao = lerp(1.0, saturate(orm_tex.r), saturate(pbr_factors.z));

    float4 emissive_tex = sample_bindless_2d(
        bindless_textures,
        bindless_samplers,
        tex_handles.w,
        albedo_samp,
        input.v_uv0,
        float4(1.0, 1.0, 1.0, 1.0)
    );
    float3 emissive = max(emissive_and_cutoff.rgb * emissive_tex.rgb, float3(0.0, 0.0, 0.0));

    if ((mat_flags & BINDLESS_PBR_MAT_FLAG_UNLIT) != 0u) {
        float3 unlit_rgb = (base_color + emissive) * max(camera_pos_exposure.w, 0.0);
        return float4(max(unlit_rgb, float3(0.0, 0.0, 0.0)), alpha);
    }

    float3 n = safe_normalize(input.v_normal, float3(0.0, 1.0, 0.0));
    if (is_valid_handle(tex_handles.y) && is_valid_handle(normal_samp)) {
        float3 t = safe_normalize(
            input.v_tangent.xyz - n * dot(input.v_tangent.xyz, n),
            float3(1.0, 0.0, 0.0)
        );
        float3 b = cross(n, t) * ((input.v_tangent.w < 0.0) ? -1.0 : 1.0);
        float3 map_n = sample_bindless_2d(
            bindless_textures,
            bindless_samplers,
            tex_handles.y,
            normal_samp,
            input.v_uv0,
            float4(0.5, 0.5, 1.0, 1.0)
        ).xyz * 2.0 - 1.0;
        map_n.xy *= pbr_factors.w;
        n = safe_normalize(t * map_n.x + b * map_n.y + n * map_n.z, n);
    }

    float3 v = safe_normalize(camera_pos_exposure.xyz - input.v_world_pos, float3(0.0, 0.0, 1.0));
    float3 l = safe_normalize(sun_dir_intensity.xyz, float3(0.0, 1.0, 0.0));
    float3 h = safe_normalize(v + l, n);

    float ndotv = max(dot(n, v), 1e-4);
    float ndotl = max(dot(n, l), 0.0);
    float ndoth = max(dot(n, h), 0.0);
    float hdotv = max(dot(h, v), 0.0);

    float3 f0 = lerp(float3(0.04, 0.04, 0.04), base_color, metallic);
    float3 fresnel = fresnel_schlick(hdotv, f0);
    float ndf = distribution_ggx(ndoth, roughness);
    float geom = geometry_smith(ndotv, ndotl, roughness);
    float3 specular = (ndf * geom * fresnel) / max(4.0 * ndotv * ndotl, 1e-4);
    float3 kd = (float3(1.0, 1.0, 1.0) - fresnel) * (1.0 - metallic);
    float3 diffuse = kd * base_color / PI;

    float3 sun_radiance = max(sun_color_ambient.rgb, float3(0.0, 0.0, 0.0))
        * max(sun_dir_intensity.w, 0.0);
    float3 direct_rgb = (diffuse + specular) * sun_radiance * ndotl;

    float hemi = saturate(n.y * 0.5 + 0.5);
    float3 hemi_color = lerp(ambient_ground.rgb, ambient_sky.rgb, hemi);
    float3 ambient_rgb = hemi_color
        * max(sun_color_ambient.w, 0.0)
        * ao
        * (base_color * (1.0 - metallic) + f0 * 0.25);

    float3 final_rgb = (direct_rgb + ambient_rgb + emissive) * max(camera_pos_exposure.w, 0.0);
    if (any(isnan(final_rgb)) || any(isinf(final_rgb))) {
        final_rgb = float3(0.0, 0.0, 0.0);
    }
    return float4(max(final_rgb, float3(0.0, 0.0, 0.0)), alpha);
}
