// Compute 1：等距柱状 HDR 贴图转 512^2x6 RGBA16F 环境 Cubemap，附带可配置 `max_radiance` 防尖峰钳制。

struct EquirectToCubePushConstants {
    uint face_size;
    float max_radiance;
    uint _pad0;
    uint _pad1;
};

[[vk::binding(0, 0)]]
Texture2D<float4> src_equirect;

[[vk::binding(1, 0)]]
SamplerState src_sampler;

[[vk::binding(2, 0)]]
[[vk::image_format("rgba16f")]]
RWTexture2DArray<float4> out_env_cube;

[[vk::push_constant]]
EquirectToCubePushConstants pc;

static const float PI = 3.14159265359;
static const float TWO_PI = 6.28318530718;

float3 cubemap_face_dir(uint face, float u, float v) {
    if (face == 0u) return normalize(float3( 1.0,   -v,   -u)); // +X
    if (face == 1u) return normalize(float3(-1.0,   -v,    u)); // -X
    if (face == 2u) return normalize(float3(   u,  1.0,    v)); // +Y
    if (face == 3u) return normalize(float3(   u, -1.0,   -v)); // -Y
    if (face == 4u) return normalize(float3(   u,   -v,  1.0)); // +Z
    return normalize(float3(-u, -v, -1.0));                      // -Z
}

float3 sanitize_and_clamp_radiance(float3 rgb, float max_rad) {
    // 过滤 NaN / Inf 并钳制负值。
    float3 clean = float3(
        (isfinite(rgb.x) && rgb.x > 0.0) ? rgb.x : 0.0,
        (isfinite(rgb.y) && rgb.y > 0.0) ? rgb.y : 0.0,
        (isfinite(rgb.z) && rgb.z > 0.0) ? rgb.z : 0.0
    );
    if (max_rad > 0.0) {
        float peak = max(clean.x, max(clean.y, clean.z));
        if (peak > max_rad) {
            clean *= (max_rad / peak);
        }
    }
    return clean;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= pc.face_size || gid.y >= pc.face_size || gid.z >= 6u) {
        return;
    }

    float u = ((float(gid.x) + 0.5) / float(pc.face_size)) * 2.0 - 1.0;
    float v = ((float(gid.y) + 0.5) / float(pc.face_size)) * 2.0 - 1.0;
    float3 dir = cubemap_face_dir(gid.z, u, v);

    float phi = atan2(dir.z, dir.x);
    float theta = acos(clamp(dir.y, -1.0, 1.0));
    float2 eq_uv = float2(phi / TWO_PI + 0.5, theta / PI);

    float3 hdr = src_equirect.SampleLevel(src_sampler, eq_uv, 0.0).rgb;
    float3 clamped = sanitize_and_clamp_radiance(hdr, pc.max_radiance);
    out_env_cube[uint3(gid.x, gid.y, gid.z)] = float4(clamped, 1.0);
}
