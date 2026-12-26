// 可选公共模块 `unbound.gi`：画风中立、无绑定布局假设的 L2 球谐漫反射（SH9）与能量守恒多散射 IBL 评估模块。
//
// 所有函数均以纯数据结构体与标量/向量参数传递，不写死任何 Descriptor Set 或 Binding 编号，
// 以便任意自定义 `RenderStrategy` 复用于 PBR、风格化或混合管线。

module gi;

public static const float GI_PI = 3.14159265359;
public static const float DEFAULT_MAX_PREFILTER_LOD = 5.0;

// 实球谐 L2 归一化基函数常数。
static const float SH_C0 = 0.28209479177387814; // 1 / (2 * sqrt(pi))
static const float SH_C1 = 0.4886025119029199;  // sqrt(3 / (4 * pi))
static const float SH_C2_XY = 1.0925484305920792; // sqrt(15 / (4 * pi))
static const float SH_C2_ZZ = 0.31539156525252005; // sqrt(5 / (16 * pi))
static const float SH_C2_XX = 0.5462742152960396;  // sqrt(15 / (16 * pi))

/// 112 字节紧致通道打包的 L2 球谐辐照度探针（与 Rust 侧 `GpuSh9Probe` 100% 字节对齐）。
///
/// 系数已预先与 Ramamoorthi-Hanrahan 余弦核 `(A0 = pi, A1 = 2*pi/3, A2 = pi/4)` 卷积，
/// 评估结果直接为物理辐照度 `E(n)`（均匀白炉 `L_i = (1, 1, 1)` 下 `E(n) = pi`）。
public struct GpuSh9Probe {
    public float4 r_l0_l1;          // (R0, R1, R2, R3)
    public float4 r_l2_a;           // (R4, R5, R6, R7)
    public float4 g_l0_l1;          // (G0, G1, G2, G3)
    public float4 g_l2_a;           // (G4, G5, G6, G7)
    public float4 b_l0_l1;          // (B0, B1, B2, B3)
    public float4 b_l2_a;           // (B4, B5, B6, B7)
    public float4 rgb_l2_8_validity; // (R8, G8, B8, validity)
};

/// 64-byte runtime environment bindless indices, dual-slot blend, and GI probe handles
/// (byte-exact match with Rust `EnvironmentConstants`).
public struct EnvironmentConstants {
    public uint env_id_a;
    public uint env_id_b;
    public uint sh9_id_a;
    public uint sh9_id_b;
    public uint brdf_lut_id;
    public uint brdf_sampler_id;
    public uint env_sampler_id;
    public uint flags;
    public float env_blend;
    public float max_prefilter_lod;
    /// Bindless `binding = 2` SSBO handle for `GpuReflectionProbe[]` (`INVALID_BINDLESS_HANDLE` when unused).
    public uint probe_buffer_handle;
    /// Active reflection probe count stored in `probe_buffer_handle`.
    public uint probe_count;
    /// Bindless `binding = 2` SSBO handle for `GpuSh9VolumeDesc[]` (`INVALID_BINDLESS_HANDLE` when unused).
    public uint sh9_volume_buffer_handle;
    /// Active SH9 light probe volume count stored in `sh9_volume_buffer_handle`.
    public uint sh9_volume_count;
    public uint _pad0;
    public uint _pad1;
};

/// 评估世界空间法线 `normal` 方向上的 L2 球谐漫反射辐照度 `E(n)`（非负钳制）。
public float3 eval_sh9_irradiance(GpuSh9Probe probe, float3 normal) {
    float len_sq = dot(normal, normal);
    float3 n = (len_sq > 1e-12) ? (normal * rsqrt(len_sq)) : float3(0.0, 1.0, 0.0);

    float4 b01 = float4(SH_C0, SH_C1 * n.y, SH_C1 * n.z, SH_C1 * n.x);
    float4 b2a = float4(
        SH_C2_XY * n.x * n.y,
        SH_C2_XY * n.y * n.z,
        SH_C2_ZZ * (3.0 * n.z * n.z - 1.0),
        SH_C2_XY * n.x * n.z
    );
    float b2_8 = SH_C2_XX * (n.x * n.x - n.y * n.y);

    float r = dot(probe.r_l0_l1, b01) + dot(probe.r_l2_a, b2a) + probe.rgb_l2_8_validity.x * b2_8;
    float g = dot(probe.g_l0_l1, b01) + dot(probe.g_l2_a, b2a) + probe.rgb_l2_8_validity.y * b2_8;
    float b = dot(probe.b_l0_l1, b01) + dot(probe.b_l2_a, b2a) + probe.rgb_l2_8_validity.z * b2_8;
    return max(float3(r, g, b), float3(0.0));
}

/// 返回探针 L0 各向同性平均环境辐射度（等于 `E_0 / pi`，均匀白炉 `L_i = 1` 下恒为 `1.0`）。
public float3 eval_sh9_ambient_l0(GpuSh9Probe probe) {
    float3 e0 = float3(probe.r_l0_l1.x, probe.g_l0_l1.x, probe.b_l0_l1.x) * SH_C0;
    return max(e0 / GI_PI, float3(0.0));
}

/// 从 L1 球谐亮度梯度提取环境主导光照方向（指向最亮半球；全向均匀场回退至 `+Y`）。
public float3 eval_sh9_dominant_direction(GpuSh9Probe probe) {
    float3 luma_w = float3(0.2126, 0.7152, 0.0722);
    // Y1 ~ y, Y2 ~ z, Y3 ~ x
    float dy = dot(float3(probe.r_l0_l1.y, probe.g_l0_l1.y, probe.b_l0_l1.y), luma_w);
    float dz = dot(float3(probe.r_l0_l1.z, probe.g_l0_l1.z, probe.b_l0_l1.z), luma_w);
    float dx = dot(float3(probe.r_l0_l1.w, probe.g_l0_l1.w, probe.b_l0_l1.w), luma_w);
    float3 dir = float3(dx, dy, dz);
    float len_sq = dot(dir, dir);
    if (len_sq <= 1e-10) {
        return float3(0.0, 1.0, 0.0);
    }
    return dir * rsqrt(len_sq);
}

/// Split diffuse and specular results of Fdez-Aguera (2019) multi-scattering IBL evaluation.
public struct IblSplitResult {
    public float3 diffuse;
    public float3 specular;
};

/// Evaluates Fdez-Aguera (2019) energy-conserving multi-scattering Split-Sum IBL,
/// returning diffuse and specular contributions separately for Split-Specular-IBL SSR compositing.
public IblSplitResult eval_ibl_multiscatter_brdf_split(
    float3 f0,
    float metallic,
    float3 albedo,
    float2 env_brdf,
    float3 irradiance,
    float3 prefiltered
) {
    float2 brdf = clamp(env_brdf, float2(0.0), float2(1.0));
    float3 fss_ess = f0 * brdf.x + brdf.y;
    float ess = clamp(brdf.x + brdf.y, 0.0, 1.0);
    float ems = max(1.0 - ess, 0.0);
    float3 favg = f0 + (float3(1.0) - f0) / 21.0;
    float3 fms_ems = fss_ess * favg / max(float3(1.0) - favg * ems, float3(1e-4)) * ems;
    float3 kd = max(float3(1.0) - (fss_ess + fms_ems), float3(0.0)) * (1.0 - metallic);

    IblSplitResult res;
    res.diffuse = kd * albedo * (max(irradiance, float3(0.0)) / GI_PI);
    res.specular = max(prefiltered, float3(0.0)) * (fss_ess + fms_ems);
    return res;
}

/// Combined diffuse + specular Fdez-Aguera (2019) multi-scattering Split-Sum IBL evaluation.
public float3 eval_ibl_multiscatter_brdf(
    float3 f0,
    float metallic,
    float3 albedo,
    float2 env_brdf,
    float3 irradiance,
    float3 prefiltered
) {
    IblSplitResult split = eval_ibl_multiscatter_brdf_split(
        f0,
        metallic,
        albedo,
        env_brdf,
        irradiance,
        prefiltered
    );
    return split.diffuse + split.specular;
}

public static const uint GI_SURFACE_FLAG_RECEIVE_IBL = 1u << 3u;
public static const uint INDIRECT_DIFFUSE_SOURCE_CONSTANT = 0u;
public static const uint INDIRECT_DIFFUSE_SOURCE_SH9_VOLUME = 1u;
public static const uint INDIRECT_DIFFUSE_SOURCE_DDGI_ATLAS = 2u;

static const uint GI_INVALID_HANDLE = 0xFFFFFFFFu;
static const uint GI_SH9_VOLUME_FLAG_ENABLED = 1u << 0u;

public struct GiSh9VolumeDesc {
    public float3 aabb_min;
    public float blend_distance;
    public float3 inv_cell_size;
    public int priority;
    public uint3 grid_dims;
    public uint probe_offset;
    public uint probe_buffer_handle;
    public uint flags;
    public uint2 reserved;
};

public struct IndirectDiffuseSample {
    public float3 irradiance;
    public float confidence;
    public uint source_kind;
};

static float gi_sh9_volume_edge_weight(GiSh9VolumeDesc desc, float3 world_pos) {
    if ((desc.flags & GI_SH9_VOLUME_FLAG_ENABLED) == 0u) {
        return 0.0;
    }
    if (desc.grid_dims.x == 0u || desc.grid_dims.y == 0u || desc.grid_dims.z == 0u) {
        return 0.0;
    }

    float min_dist = 1e30;
    bool has_bounded_axis = false;

    if (desc.grid_dims.x > 1u && desc.inv_cell_size.x > 1e-8) {
        float extent_x = float(desc.grid_dims.x - 1u) / desc.inv_cell_size.x;
        float rel_x = world_pos.x - desc.aabb_min.x;
        min_dist = min(min_dist, min(rel_x, extent_x - rel_x));
        has_bounded_axis = true;
    }
    if (desc.grid_dims.y > 1u && desc.inv_cell_size.y > 1e-8) {
        float extent_y = float(desc.grid_dims.y - 1u) / desc.inv_cell_size.y;
        float rel_y = world_pos.y - desc.aabb_min.y;
        min_dist = min(min_dist, min(rel_y, extent_y - rel_y));
        has_bounded_axis = true;
    }
    if (desc.grid_dims.z > 1u && desc.inv_cell_size.z > 1e-8) {
        float extent_z = float(desc.grid_dims.z - 1u) / desc.inv_cell_size.z;
        float rel_z = world_pos.z - desc.aabb_min.z;
        min_dist = min(min_dist, min(rel_z, extent_z - rel_z));
        has_bounded_axis = true;
    }

    if (!has_bounded_axis) {
        return 1.0;
    }
    if (min_dist < 0.0) {
        return 0.0;
    }
    if (desc.blend_distance <= 1e-6) {
        return 1.0;
    }
    return saturate(min_dist / desc.blend_distance);
}

public IndirectDiffuseSample eval_sh9_volume_indirect_diffuse(
    GiSh9VolumeDesc vol,
    uint probe_buf_handle,
    float3 world_pos,
    float3 world_normal,
    uint surface_flags
) {
    IndirectDiffuseSample out_sample;
    out_sample.irradiance = float3(0.0);
    out_sample.confidence = 0.0;
    out_sample.source_kind = INDIRECT_DIFFUSE_SOURCE_CONSTANT;

    if ((surface_flags & GI_SURFACE_FLAG_RECEIVE_IBL) == 0u) {
        return out_sample;
    }
    if (probe_buf_handle == GI_INVALID_HANDLE) {
        return out_sample;
    }
    if (dot(world_normal, world_normal) <= 1e-12) {
        return out_sample;
    }

    float edge_w = gi_sh9_volume_edge_weight(vol, world_pos);
    if (edge_w <= 1e-6) {
        return out_sample;
    }

    out_sample.confidence = edge_w;
    out_sample.source_kind = INDIRECT_DIFFUSE_SOURCE_SH9_VOLUME;
    return out_sample;
}

public IndirectDiffuseSample eval_ddgi_indirect_diffuse(
    uint irradiance_tex_handle,
    uint distance_tex_handle,
    uint sampler_handle,
    float3 world_pos,
    float3 world_normal,
    float3 view_dir,
    float3 grid_origin,
    float3 probe_spacing,
    uint3 probe_counts,
    float normal_bias,
    float view_bias
) {
    IndirectDiffuseSample out_sample;
    out_sample.irradiance = float3(0.0);
    out_sample.confidence = 0.0;
    out_sample.source_kind = INDIRECT_DIFFUSE_SOURCE_CONSTANT;

    bool handles_valid = (irradiance_tex_handle != GI_INVALID_HANDLE)
        && (distance_tex_handle != GI_INVALID_HANDLE)
        && (sampler_handle != GI_INVALID_HANDLE);
    bool grid_valid = (probe_counts.x > 0u)
        && (probe_counts.y > 0u)
        && (probe_counts.z > 0u)
        && (probe_spacing.x > 1e-6)
        && (probe_spacing.y > 1e-6)
        && (probe_spacing.z > 1e-6);
    if (!handles_valid || !grid_valid) {
        return out_sample;
    }

    float n_len_sq = dot(world_normal, world_normal);
    float3 n = (n_len_sq > 1e-12) ? (world_normal * rsqrt(n_len_sq)) : float3(0.0, 1.0, 0.0);
    float v_len_sq = dot(view_dir, view_dir);
    float3 v = (v_len_sq > 1e-12) ? (view_dir * rsqrt(v_len_sq)) : float3(0.0, 0.0, 1.0);
    float3 biased_pos = world_pos + n * max(normal_bias, 0.0) + v * max(view_bias, 0.0);
    float3 grid_extent = float3(probe_counts - uint3(1u, 1u, 1u)) * probe_spacing;
    float3 rel = biased_pos - grid_origin;
    bool inside = all(rel >= float3(0.0)) && all(rel <= grid_extent);
    if (inside) {
        out_sample.source_kind = INDIRECT_DIFFUSE_SOURCE_DDGI_ATLAS;
    }
    return out_sample;
}

public float3 blend_ssgi_energy_conserving(
    float3 base_irradiance,
    float3 ssgi_irradiance,
    float w_ssgi_near
) {
    float w = saturate(w_ssgi_near);
    return lerp(max(base_irradiance, float3(0.0)), max(ssgi_irradiance, float3(0.0)), w);
}
