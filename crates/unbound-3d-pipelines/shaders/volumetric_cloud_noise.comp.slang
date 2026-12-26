import unbound.bindless;

[[vk::binding(6, 0)]] RWTexture2D<float4> g_rw_2d[];
[[vk::binding(7, 0)]] RWTexture3D<float4> g_rw_3d[];

struct CloudNoisePushConstants {
    uint rw_handle;
    uint mode;
    uint dim_x;
    uint dim_y;
    uint dim_z;
    uint seed;
    uint _pad0;
    uint _pad1;
};

[[vk::push_constant]] CloudNoisePushConstants pc;

float3 hash33(float3 p, uint seed) {
    float3 q = float3(
        dot(p, float3(127.1, 311.7, 74.7)),
        dot(p, float3(269.5, 183.3, 246.1)),
        dot(p, float3(113.5, 271.9, 124.6))
    ) + float(seed) * 0.137;
    return frac(sin(q) * 43758.5453123);
}

float hash31(float3 p, uint seed) {
    float h = dot(p, float3(127.1, 311.7, 74.7)) + float(seed) * 0.173;
    return frac(sin(h) * 43758.5453123);
}

float2 hash22(float2 p, uint seed) {
    float2 q = float2(
        dot(p, float2(127.1, 311.7)),
        dot(p, float2(269.5, 183.3))
    ) + float(seed) * 0.193;
    return frac(sin(q) * 43758.5453123);
}

float tileable_value_noise_3d(float3 uvw, float freq, uint seed) {
    float3 p = uvw * freq;
    float3 ip = floor(p);
    float3 fp = frac(p);
    float3 u = fp * fp * (3.0 - 2.0 * fp);

    float n000 = hash31(fmod(ip + float3(0.0, 0.0, 0.0), freq), seed);
    float n100 = hash31(fmod(ip + float3(1.0, 0.0, 0.0), freq), seed);
    float n010 = hash31(fmod(ip + float3(0.0, 1.0, 0.0), freq), seed);
    float n110 = hash31(fmod(ip + float3(1.0, 1.0, 0.0), freq), seed);
    float n001 = hash31(fmod(ip + float3(0.0, 0.0, 1.0), freq), seed);
    float n101 = hash31(fmod(ip + float3(1.0, 0.0, 1.0), freq), seed);
    float n011 = hash31(fmod(ip + float3(0.0, 1.0, 1.0), freq), seed);
    float n111 = hash31(fmod(ip + float3(1.0, 1.0, 1.0), freq), seed);

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

float tileable_perlin_fbm_3d(float3 uvw, float base_freq, uint seed) {
    float total = 0.0;
    float amp = 0.5;
    float freq = base_freq;
    float norm = 0.0;
    for (int i = 0; i < 4; ++i) {
        total += tileable_value_noise_3d(uvw, freq, seed + uint(i) * 17u) * amp;
        norm += amp;
        freq *= 2.0;
        amp *= 0.5;
    }
    return total / max(norm, 1e-5);
}

float tileable_worley_3d(float3 uvw, float freq, uint seed) {
    float3 p = uvw * freq;
    float3 cell = floor(p);
    float3 local_p = frac(p);
    float min_dist_sq = 10.0;

    for (int z = -1; z <= 1; ++z) {
        for (int y = -1; y <= 1; ++y) {
            for (int x = -1; x <= 1; ++x) {
                float3 offset = float3(float(x), float(y), float(z));
                float3 wrapped = fmod(cell + offset + freq, freq);
                float3 feature = offset + hash33(wrapped, seed) - local_p;
                float d2 = dot(feature, feature);
                min_dist_sq = min(min_dist_sq, d2);
            }
        }
    }
    return saturate(1.0 - sqrt(min_dist_sq));
}

float tileable_worley_fbm_3d(float3 uvw, float base_freq, uint seed) {
    float w0 = tileable_worley_3d(uvw, base_freq, seed);
    float w1 = tileable_worley_3d(uvw, base_freq * 2.0, seed + 31u);
    float w2 = tileable_worley_3d(uvw, base_freq * 4.0, seed + 67u);
    return saturate(w0 * 0.625 + w1 * 0.25 + w2 * 0.125);
}

float tileable_value_noise_2d(float2 uv, float freq, uint seed) {
    float2 p = uv * freq;
    float2 ip = floor(p);
    float2 fp = frac(p);
    float2 u = fp * fp * (3.0 - 2.0 * fp);

    float n00 = hash22(fmod(ip + float2(0.0, 0.0), freq), seed).x;
    float n10 = hash22(fmod(ip + float2(1.0, 0.0), freq), seed).x;
    float n01 = hash22(fmod(ip + float2(0.0, 1.0), freq), seed).x;
    float n11 = hash22(fmod(ip + float2(1.0, 1.0), freq), seed).x;

    return lerp(lerp(n00, n10, u.x), lerp(n01, n11, u.x), u.y);
}

float tileable_fbm_2d(float2 uv, float base_freq, uint seed) {
    float total = 0.0;
    float amp = 0.5;
    float freq = base_freq;
    float norm = 0.0;
    for (int i = 0; i < 4; ++i) {
        total += tileable_value_noise_2d(uv, freq, seed + uint(i) * 23u) * amp;
        norm += amp;
        freq *= 2.0;
        amp *= 0.5;
    }
    return total / max(norm, 1e-5);
}

float remap_clamped(float val, float lo0, float hi0, float lo1, float hi1) {
    float t = saturate((val - lo0) / max(hi0 - lo0, 1e-5));
    return lerp(lo1, hi1, t);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (pc.mode == 2u) {
        if (tid.z > 0u || tid.x >= pc.dim_x || tid.y >= pc.dim_y) {
            return;
        }
        float2 uv = (float2(tid.xy) + 0.5) / float2(float(pc.dim_x), float(pc.dim_y));
        float cov_base = tileable_fbm_2d(uv, 4.0, pc.seed + 101u);
        float cov_detail = tileable_fbm_2d(uv + float2(0.37, 0.19), 8.0, pc.seed + 211u);
        float coverage = saturate(remap_clamped(cov_base * 0.7 + cov_detail * 0.3, 0.22, 0.82, 0.15, 0.98));
        float precipitation = saturate(0.35 + 0.65 * tileable_fbm_2d(uv + float2(0.61, 0.43), 3.0, pc.seed + 307u));
        float cloud_type = saturate(tileable_fbm_2d(uv + float2(0.13, 0.77), 2.0, pc.seed + 409u));
        store_bindless_rw_2d(g_rw_2d, pc.rw_handle, int2(tid.xy), float4(coverage, precipitation, cloud_type, 1.0));
        return;
    }

    if (tid.x >= pc.dim_x || tid.y >= pc.dim_y || tid.z >= pc.dim_z) {
        return;
    }

    float3 uvw = (float3(tid) + 0.5) / float3(float(pc.dim_x), float(pc.dim_y), float(pc.dim_z));
    if (pc.mode == 0u) {
        float perlin = tileable_perlin_fbm_3d(uvw, 4.0, pc.seed + 7u);
        float w0 = tileable_worley_fbm_3d(uvw, 4.0, pc.seed + 19u);
        float w1 = tileable_worley_fbm_3d(uvw, 8.0, pc.seed + 43u);
        float w2 = tileable_worley_fbm_3d(uvw, 16.0, pc.seed + 89u);
        float perlin_worley = remap_clamped(perlin, 1.0 - w0, 1.0, 0.0, 1.0);
        store_bindless_rw_3d(g_rw_3d, pc.rw_handle, int3(tid), float4(perlin_worley, w0, w1, w2));
    } else {
        float d0 = tileable_worley_fbm_3d(uvw, 4.0, pc.seed + 131u);
        float d1 = tileable_worley_fbm_3d(uvw, 8.0, pc.seed + 167u);
        float d2 = tileable_worley_fbm_3d(uvw, 16.0, pc.seed + 199u);
        store_bindless_rw_3d(g_rw_3d, pc.rw_handle, int3(tid), float4(d0, d1, d2, 1.0));
    }
}
