// 可选公共模块 `unbound.height_fog`：提供画风中立、Compute 友好的距离与指数高度雾解析积分、
// 太阳方向前向散射（inscattering）与天空地平线仰角柔化函数。
//
// 设计约束：
// 1. 零资源槽位绑定声明，仅定义纯数据结构与数学函数，
//    可供全屏后处理 Pass、半透明前向着色器、风格化 Toon/Cel 着色器及 Compute 管线直接 `import unbound.height_fog;` 复用。
// 2. Compute 友好：不使用任何隐式屏幕空间偏导或隐式纹理采样。
// 3. 数值安全：全部输入经过 `NaN`/`Inf` 清洗与指数钳制，在 `height_falloff == 0`、水平视线（`ray_dir.y == 0`）
//    及极端海拔差下保持连续有限输出，绝不产生 `NaN`/`Inf`。

module height_fog;

/// Reverse-Z 深度下判定天空背景像素的阈值（`depth <= 1e-6` 视为远平面天空）。
public static const float HEIGHT_FOG_SKY_DEPTH_THRESHOLD = 1e-6;

/// 指数高度雾解析参数块（64 字节，std140/std430 16 字节对齐）。
///
/// 布局与 Rust 侧 `unbound_3d_pipelines::passes::height_fog::HeightFogUniform` 逐字节一致。
public struct HeightFogParams {
    /// `xyz` 为雾效基础线性 RGB 颜色，`w` 为基础雾密度系数 `density`（`[0.0, 10.0]`）。
    public float4 fog_color_and_density;
    /// `xyz` 为朝向主光源的前向散射线性 RGB 颜色，`w` 为方向散射锐度指数 `inscattering_exponent`（`[1.0, 64.0]`）。
    public float4 inscattering_color_and_exponent;
    /// `x` 为高度指数衰减系数 `height_falloff`，`y` 为基准高度 `base_height`，
    /// `z` 为雾效起始距离 `start_distance`，`w` 为最大不透明度上限 `max_opacity`。
    public float4 height_and_distance;
    /// `xyz` 为指向主光源（太阳）的世界空间方向，`w` 为天空地平线柔化强度 `sky_horizon_blend`（`[0.0, 1.0]`）。
    public float4 sun_dir_and_horizon;
};

/// 单次高度雾求值结果（不透明度因子与线性 RGB 雾色）。
public struct HeightFogEval {
    /// 雾效不透明度（`[0.0, max_opacity]`，`0.0` 为无雾，`1.0` 为完全被雾遮蔽）。
    public float fog_factor;
    /// 融合基础雾色与太阳前向散射后的线性 RGB 雾色。
    public float3 fog_color;
};

/// 清洗单个 HDR 标量，消除 `NaN`/`±Inf` 并钳制至半精度安全非负区间。
public float height_fog_sanitize_scalar(float value) {
    if (isnan(value) || isinf(value)) {
        return 0.0;
    }
    return clamp(value, 0.0, 65000.0);
}

/// 清洗线性 HDR RGB 颜色，防止异常像素污染高度雾混合结果。
public float3 height_fog_sanitize_hdr(float3 color) {
    return float3(
        height_fog_sanitize_scalar(color.r),
        height_fog_sanitize_scalar(color.g),
        height_fog_sanitize_scalar(color.b)
    );
}

/// 归一化三维方向向量，退化输入时回退至 `fallback`。
public float3 height_fog_safe_normalize(float3 v, float3 fallback) {
    float len = length(v);
    if (isnan(len) || isinf(len) || len <= 1e-6) {
        return fallback;
    }
    return v / len;
}

/// 计算融合太阳方向前向散射（inscattering）后的线性 RGB 雾色。
public float3 eval_fog_inscattering_color(
    float3 ray_dir,
    float3 sun_dir,
    float3 base_fog_color,
    float3 inscattering_color,
    float inscattering_exponent
) {
    float3 safe_ray = height_fog_safe_normalize(ray_dir, float3(0.0, 0.0, -1.0));
    float3 safe_sun = height_fog_safe_normalize(sun_dir, float3(0.0, 1.0, 0.0));
    float cos_theta = saturate(dot(safe_ray, safe_sun));
    float exponent = clamp(inscattering_exponent, 1.0, 64.0);
    float scatter_weight = pow(cos_theta, exponent);
    float3 base_rgb = height_fog_sanitize_hdr(base_fog_color);
    float3 scatter_rgb = height_fog_sanitize_hdr(inscattering_color);
    return lerp(base_rgb, scatter_rgb, scatter_weight);
}

/// 在世界空间解析积分计算从 `cam_pos` 至 `world_pos` 的指数高度雾不透明度与散射雾色。
///
/// 密度模型：`\rho(y) = density * exp(-height_falloff * (y - base_height))`。
/// 沿有效视线区间 `[start_distance, distance]` 解析积分得到光学厚度 `\tau`，
/// 并在 `|height_falloff * delta_y| < 1e-4` 时采用二阶泰勒展开保证水平视线平滑无奇点。
public HeightFogEval eval_height_fog(
    float3 world_pos,
    float3 cam_pos,
    float3 sun_dir,
    HeightFogParams cfg
) {
    HeightFogEval result;
    float density = clamp(cfg.fog_color_and_density.w, 0.0, 10.0);
    float height_falloff = clamp(cfg.height_and_distance.x, 0.0, 10.0);
    float base_height = cfg.height_and_distance.y;
    float start_distance = max(cfg.height_and_distance.z, 0.0);
    float max_opacity = saturate(cfg.height_and_distance.w);

    float3 delta = world_pos - cam_pos;
    float total_dist = length(delta);
    float3 ray_dir = height_fog_safe_normalize(delta, float3(0.0, 0.0, -1.0));
    result.fog_color = eval_fog_inscattering_color(
        ray_dir,
        sun_dir,
        cfg.fog_color_and_density.rgb,
        cfg.inscattering_color_and_exponent.rgb,
        cfg.inscattering_color_and_exponent.w
    );

    if (density <= 1e-6 || max_opacity <= 1e-6 || total_dist <= start_distance + 1e-5) {
        result.fog_factor = 0.0;
        return result;
    }

    float eff_dist = max(total_dist - start_distance, 0.0);
    float seg_start_y = cam_pos.y + ray_dir.y * start_distance;
    float delta_y = world_pos.y - seg_start_y;
    float start_exp = clamp(-height_falloff * (seg_start_y - base_height), -40.0, 20.0);
    float u = height_falloff * delta_y;

    float height_integral;
    if (abs(u) < 1e-4) {
        height_integral = exp(start_exp) * (1.0 - 0.5 * u + (u * u) / 6.0);
    } else {
        float end_exp = clamp(start_exp - u, -40.0, 20.0);
        height_integral = (exp(start_exp) - exp(end_exp)) / u;
    }

    float optical_depth = clamp(density * eff_dist * max(height_integral, 0.0), 0.0, 60.0);
    float fog_amount = 1.0 - exp(-optical_depth);
    result.fog_factor = clamp(fog_amount, 0.0, max_opacity);
    return result;
}

/// 对 Reverse-Z 远平面天空像素按视线仰角 `abs(ray_dir.y)` 与 `sky_horizon_blend` 计算地平线柔化雾效。
///
/// 高仰角区域（含太阳盘与高空大气散射）指数衰减至近零，仅在地平线附近自然衔接远景雾带。
public HeightFogEval eval_sky_horizon_fog(
    float3 ray_dir,
    float3 cam_pos,
    HeightFogParams cfg
) {
    HeightFogEval result;
    float3 safe_ray = height_fog_safe_normalize(ray_dir, float3(0.0, 0.0, -1.0));
    float density = clamp(cfg.fog_color_and_density.w, 0.0, 10.0);
    float height_falloff = clamp(cfg.height_and_distance.x, 0.0, 10.0);
    float base_height = cfg.height_and_distance.y;
    float max_opacity = saturate(cfg.height_and_distance.w);
    float sky_horizon_blend = saturate(cfg.sun_dir_and_horizon.w);

    result.fog_color = eval_fog_inscattering_color(
        safe_ray,
        cfg.sun_dir_and_horizon.xyz,
        cfg.fog_color_and_density.rgb,
        cfg.inscattering_color_and_exponent.rgb,
        cfg.inscattering_color_and_exponent.w
    );

    if (density <= 1e-6 || max_opacity <= 1e-6 || sky_horizon_blend <= 1e-6) {
        result.fog_factor = 0.0;
        return result;
    }

    float elevation = abs(safe_ray.y);
    float cam_above_base = max(cam_pos.y - base_height, 0.0);
    float altitude_atten = exp(-clamp(height_falloff * cam_above_base, 0.0, 20.0));
    float horizon_band = exp(-elevation * (8.0 + height_falloff * 12.0));
    float density_weight = 1.0 - exp(-clamp(density * 50.0 * altitude_atten, 0.0, 60.0));

    result.fog_factor = clamp(sky_horizon_blend * horizon_band * density_weight, 0.0, max_opacity);
    return result;
}

/// 在线性 HDR 空间将高度雾求值结果叠加至片元场景颜色（保持输入物理亮度与数值安全）。
public float3 apply_height_fog(float3 scene_hdr, HeightFogEval fog) {
    float3 safe_scene = height_fog_sanitize_hdr(scene_hdr);
    float3 safe_fog = height_fog_sanitize_hdr(fog.fog_color);
    return lerp(safe_scene, safe_fog, saturate(fog.fog_factor));
}
