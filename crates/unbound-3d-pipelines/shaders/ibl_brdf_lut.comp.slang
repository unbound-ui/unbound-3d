// Compute 0：全局单例 Split-Sum BRDF LUT 烘焙（256x256 R16G16_SFLOAT，默认 1024 次 GGX 重要性采样）。

struct BrdfLutPushConstants {
    uint width;
    uint height;
    uint sample_count;
    uint _pad;
};

[[vk::binding(0, 0)]]
[[vk::image_format("rg16f")]]
RWTexture2D<float2> out_brdf_lut;

[[vk::push_constant]]
BrdfLutPushConstants pc;

static const float PI = 3.14159265359;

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

float3 importance_sample_ggx(float2 xi, float roughness) {
    float a = roughness * roughness;
    float phi = 2.0 * PI * xi.x;
    float cos_theta = sqrt(clamp((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0, 1.0));
    float sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    return float3(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

float geometry_schlick_ggx_ibl(float ndotx, float roughness) {
    float a = roughness;
    float k = (a * a) * 0.5;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-5);
}

float geometry_smith_ibl(float ndotv, float ndotl, float roughness) {
    return geometry_schlick_ggx_ibl(ndotv, roughness) * geometry_schlick_ggx_ibl(ndotl, roughness);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= pc.width || gid.y >= pc.height) {
        return;
    }

    float ndotv = max((float(gid.x) + 0.5) / float(pc.width), 1e-4);
    float roughness = max((float(gid.y) + 0.5) / float(pc.height), 1e-3);

    float3 v = float3(sqrt(max(1.0 - ndotv * ndotv, 0.0)), 0.0, ndotv);
    float accum_a = 0.0;
    float accum_b = 0.0;

    uint count = max(pc.sample_count, 1u);
    for (uint i = 0u; i < count; ++i) {
        float2 xi = hammersley(i, count);
        float3 h = importance_sample_ggx(xi, roughness);
        float3 l = normalize(2.0 * dot(v, h) * h - v);

        float ndotl = max(l.z, 0.0);
        float ndoth = max(h.z, 0.0);
        float vdoth = max(dot(v, h), 0.0);

        if (ndotl > 0.0) {
            float g = geometry_smith_ibl(ndotv, ndotl, roughness);
            float g_vis = (g * vdoth) / max(ndoth * ndotv, 1e-5);
            float fc = pow(clamp(1.0 - vdoth, 0.0, 1.0), 5.0);
            accum_a += (1.0 - fc) * g_vis;
            accum_b += fc * g_vis;
        }
    }

    float inv_n = 1.0 / float(count);
    float2 res = clamp(float2(accum_a * inv_n, accum_b * inv_n), float2(0.0), float2(1.0));
    out_brdf_lut[gid.xy] = res;
}
