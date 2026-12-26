// Compute 3：环境 Cubemap -> GGX 预滤波镜面反射 Cubemap（256^2x6 RGBA16F，6 级 Mip）。

struct PrefilterPushConstants {
    uint mip_size;
    float roughness;
    uint sample_count;
    float src_face_size;
};

[[vk::binding(0, 0)]]
TextureCube<float4> src_env_cube;

[[vk::binding(1, 0)]]
SamplerState src_sampler;

[[vk::binding(2, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2DArray<float4> out_prefilter_mip;

[[vk::push_constant]]
PrefilterPushConstants pc;

static const float PI = 3.14159265359;

float3 cubemap_face_dir(uint face, float u, float v) {
    if (face == 0u) return normalize(float3( 1.0,   -v,   -u));
    if (face == 1u) return normalize(float3(-1.0,   -v,    u));
    if (face == 2u) return normalize(float3(   u,  1.0,    v));
    if (face == 3u) return normalize(float3(   u, -1.0,   -v));
    if (face == 4u) return normalize(float3(   u,   -v,  1.0));
    return normalize(float3(-u, -v, -1.0));
}

float radical_inverse_vdc(uint bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10;
}

float2 hammersley(uint i, uint n) {
    return float2(float(i) / float(n), radical_inverse_vdc(i));
}

float distribution_ggx(float ndoth, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float3 importance_sample_ggx(float2 xi, float3 n, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cos_theta = sqrt(clamp((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0, 1.0));
    float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    float3 h_local = float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    float3 up = (abs(n.z) < 0.999) ? float3(0.0, 0.0, 1.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(up, n));
    float3 bitangent = cross(n, tangent);
    return normalize(tangent * h_local.x + bitangent * h_local.y + n * h_local.z);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= pc.mip_size || gid.y >= pc.mip_size || gid.z >= 6u) {
        return;
    }

    float u = ((float(gid.x) + 0.5) / float(pc.mip_size)) * 2.0 - 1.0;
    float v = ((float(gid.y) + 0.5) / float(pc.mip_size)) * 2.0 - 1.0;
    float3 n = cubemap_face_dir(gid.z, u, v);
    float3 r = n;
    float3 view = r;

    if (pc.roughness <= 1e-4) {
        float3 mirror = src_env_cube.SampleLevel(src_sampler, r, 0.0).rgb;
        mirror = max(mirror, float3(0.0));
        out_prefilter_mip[uint3(gid.x, gid.y, gid.z)] = float4(mirror, 1.0);
        return;
    }

    float sa_texel = (4.0 * PI) / max(6.0 * pc.src_face_size * pc.src_face_size, 1.0);
    uint count = max(pc.sample_count, 1u);
    float3 prefiltered = float3(0.0);
    float total_weight = 0.0;

    for (uint i = 0u; i < count; ++i) {
        float2 xi = hammersley(i, count);
        float3 h = importance_sample_ggx(xi, n, pc.roughness);
        float3 l = normalize(2.0 * dot(view, h) * h - view);

        float ndotl = max(dot(n, l), 0.0);
        if (ndotl > 0.0) {
            float ndoth = max(dot(n, h), 0.0);
            float hdotv = max(dot(h, view), 0.0);
            float d = distribution_ggx(ndoth, pc.roughness);
            float pdf = (d * ndoth) / max(4.0 * hdotv, 1e-5) + 1e-4;
            float sa_sample = 1.0 / (float(count) * pdf + 1e-4);
            float mip_level = clamp(0.5 * log2(max(sa_sample / sa_texel, 1.0)), 0.0, 8.0);

            float3 sample_rgb = src_env_cube.SampleLevel(src_sampler, l, mip_level).rgb;
            sample_rgb = float3(
                (isfinite(sample_rgb.x) && sample_rgb.x > 0.0) ? sample_rgb.x : 0.0,
                (isfinite(sample_rgb.y) && sample_rgb.y > 0.0) ? sample_rgb.y : 0.0,
                (isfinite(sample_rgb.z) && sample_rgb.z > 0.0) ? sample_rgb.z : 0.0
            );
            prefiltered += sample_rgb * ndotl;
            total_weight += ndotl;
        }
    }

    float3 result = prefiltered / max(total_weight, 1e-4);
    out_prefilter_mip[uint3(gid.x, gid.y, gid.z)] = float4(result, 1.0);
}
