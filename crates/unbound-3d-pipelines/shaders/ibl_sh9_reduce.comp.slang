// Compute 2：环境 Cubemap -> L2 球谐漫反射（SH9）并行归约，输出 112 字节 `GpuSh9Probe` SSBO。

import unbound.gi;

struct Sh9ReducePushConstants {
    uint sample_face_size;
    float sample_mip;
    uint _pad0;
    uint _pad1;
};

[[vk::binding(0, 0)]]
TextureCube<float4> src_env_cube;

[[vk::binding(1, 0)]]
SamplerState src_sampler;

[[vk::binding(2, 0)]]
RWStructuredBuffer<GpuSh9Probe> out_probe;

[[vk::push_constant]]
Sh9ReducePushConstants pc;

static const float PI = 3.14159265359;
static const float SH_C0 = 0.28209479177387814;
static const float SH_C1 = 0.4886025119029199;
static const float SH_C2_XY = 1.0925484305920792;
static const float SH_C2_ZZ = 0.31539156525252005;
static const float SH_C2_XX = 0.5462742152960396;

// Ramamoorthi-Hanrahan 漫反射余弦核卷积系数。
static const float COS_A0 = 3.14159265359;      // pi
static const float COS_A1 = 2.09439510239;      // 2 * pi / 3
static const float COS_A2 = 0.78539816340;      // pi / 4

groupshared float4 gs_r01[64];
groupshared float4 gs_r2a[64];
groupshared float4 gs_g01[64];
groupshared float4 gs_g2a[64];
groupshared float4 gs_b01[64];
groupshared float4 gs_b2a[64];
groupshared float4 gs_rgb8_w[64];

float3 cubemap_face_dir(uint face, float u, float v) {
    if (face == 0u) return normalize(float3( 1.0,   -v,   -u));
    if (face == 1u) return normalize(float3(-1.0,   -v,    u));
    if (face == 2u) return normalize(float3(   u,  1.0,    v));
    if (face == 3u) return normalize(float3(   u, -1.0,   -v));
    if (face == 4u) return normalize(float3(   u,   -v,  1.0));
    return normalize(float3(-u, -v, -1.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 lid : SV_GroupThreadID, uint flat_idx : SV_GroupIndex) {
    uint face_size = max(pc.sample_face_size, 8u);
    float inv_size = 1.0 / float(face_size);
    float texel_area = 4.0 * inv_size * inv_size;

    float4 r01 = float4(0.0);
    float4 r2a = float4(0.0);
    float4 g01 = float4(0.0);
    float4 g2a = float4(0.0);
    float4 b01 = float4(0.0);
    float4 b2a = float4(0.0);
    float4 rgb8_w = float4(0.0);

    for (uint face = 0u; face < 6u; ++face) {
        for (uint y = lid.y; y < face_size; y += 8u) {
            float v = (float(y) + 0.5) * inv_size * 2.0 - 1.0;
            for (uint x = lid.x; x < face_size; x += 8u) {
                float u = (float(x) + 0.5) * inv_size * 2.0 - 1.0;
                float3 dir = cubemap_face_dir(face, u, v);
                float tmp = 1.0 + u * u + v * v;
                float d_omega = texel_area / (tmp * sqrt(tmp));

                float3 rad = src_env_cube.SampleLevel(src_sampler, dir, pc.sample_mip).rgb;
                rad = float3(
                    (isfinite(rad.x) && rad.x > 0.0) ? rad.x : 0.0,
                    (isfinite(rad.y) && rad.y > 0.0) ? rad.y : 0.0,
                    (isfinite(rad.z) && rad.z > 0.0) ? rad.z : 0.0
                );

                float4 y01 = float4(SH_C0, SH_C1 * dir.y, SH_C1 * dir.z, SH_C1 * dir.x) * d_omega;
                float4 y2a = float4(
                    SH_C2_XY * dir.x * dir.y,
                    SH_C2_XY * dir.y * dir.z,
                    SH_C2_ZZ * (3.0 * dir.z * dir.z - 1.0),
                    SH_C2_XY * dir.x * dir.z
                ) * d_omega;
                float y2_8 = SH_C2_XX * (dir.x * dir.x - dir.y * dir.y) * d_omega;

                r01 += rad.x * y01;
                r2a += rad.x * y2a;
                g01 += rad.y * y01;
                g2a += rad.y * y2a;
                b01 += rad.z * y01;
                b2a += rad.z * y2a;
                rgb8_w += float4(rad * y2_8, d_omega);
            }
        }
    }

    gs_r01[flat_idx] = r01;
    gs_r2a[flat_idx] = r2a;
    gs_g01[flat_idx] = g01;
    gs_g2a[flat_idx] = g2a;
    gs_b01[flat_idx] = b01;
    gs_b2a[flat_idx] = b2a;
    gs_rgb8_w[flat_idx] = rgb8_w;
    GroupMemoryBarrierWithGroupSync();

    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (flat_idx < stride) {
            gs_r01[flat_idx] += gs_r01[flat_idx + stride];
            gs_r2a[flat_idx] += gs_r2a[flat_idx + stride];
            gs_g01[flat_idx] += gs_g01[flat_idx + stride];
            gs_g2a[flat_idx] += gs_g2a[flat_idx + stride];
            gs_b01[flat_idx] += gs_b01[flat_idx + stride];
            gs_b2a[flat_idx] += gs_b2a[flat_idx + stride];
            gs_rgb8_w[flat_idx] += gs_rgb8_w[flat_idx + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (flat_idx == 0u) {
        float total_w = max(gs_rgb8_w[0].w, 1e-6);
        float norm = (4.0 * PI) / total_w;
        float4 conv01 = float4(COS_A0, COS_A1, COS_A1, COS_A1) * norm;
        float conv2 = COS_A2 * norm;

        GpuSh9Probe probe;
        probe.r_l0_l1 = gs_r01[0] * conv01;
        probe.r_l2_a = gs_r2a[0] * conv2;
        probe.g_l0_l1 = gs_g01[0] * conv01;
        probe.g_l2_a = gs_g2a[0] * conv2;
        probe.b_l0_l1 = gs_b01[0] * conv01;
        probe.b_l2_a = gs_b2a[0] * conv2;
        probe.rgb_l2_8_validity = float4(gs_rgb8_w[0].xyz * conv2, 1.0);
        out_probe[0] = probe;
    }
}
