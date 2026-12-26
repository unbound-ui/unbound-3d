//! 确定性 CPU 视锥光源裁剪、距离/亮度综合评分、严格全序排序与槽位预算截断。
//!
//! 100% 纯 CPU 无头可测，零非确定性集合，对候选光源输入顺序严格比特级无关；
//! 对非有限或退化输入（`NaN`、`±Inf`、零长度方向、非正衰减半径/强度）自动清洗或安全剔除。

use core::cmp::Ordering;
use core::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use unbound_3d_core::{
    GpuDirectionalLight, GpuLightBuffer, GpuPointLight, GpuSpotLight, LightingConfig,
    MAX_GPU_DIRECTIONAL_LIGHTS, MAX_GPU_POINT_LIGHTS, MAX_GPU_SPOT_LIGHTS, MAX_LIGHT_INTENSITY,
    MAX_LIGHT_RANGE, MIN_LIGHT_DIRECTION_LEN_SQ, MIN_SPOT_CONE_ANGLE_RAD, PointLightDesc,
    SpotLightDesc, Vec3, ViewFrustumPlanes, canonical_f32_bits, sanitize_linear_color,
};

use crate::passes::CsmShadowConfig;

/// 单帧默认保留的最大方向光数量。
pub const DEFAULT_MAX_DIRECTIONAL_LIGHTS: usize = 4;
/// 单帧默认保留的最大局部光源（点光 + 聚光灯）数量。
pub const DEFAULT_MAX_LOCAL_LIGHTS: usize = 64;
/// 单帧默认保留的最大活跃光源总数。
pub const DEFAULT_MAX_TOTAL_LIGHTS: usize = 68;

const MIN_DIRECTION_LEN_SQ: f32 = MIN_LIGHT_DIRECTION_LEN_SQ;
const MIN_CONE_ANGLE_RAD: f32 = MIN_SPOT_CONE_ANGLE_RAD;
const DEFAULT_MIN_EFFECTIVE_INTENSITY: f32 = 1e-4;
const DEFAULT_MAX_CULL_DISTANCE: f32 = 500.0;

/// CPU 裁剪与预算排序支持的解析光源类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum LightKind {
    /// 无限远平行方向光（如太阳/月亮）。
    #[default]
    Directional = 0,
    /// 受 `range` 约束的全向局部点光源。
    Point = 1,
    /// 受 `range` 与 `outer_cone_angle_rad` 约束的锥形局部聚光灯。
    Spot = 2,
}

/// 光源裁剪阈值与活跃槽位预算配置。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightCullingConfig {
    /// 排序后保留的最大方向光数量。
    pub max_directional_lights: usize,
    /// 排序后保留的最大局部光源（点光 + 聚光灯）数量。
    pub max_local_lights: usize,
    /// 活跃光源总数的硬上限（方向光 + 局部光源）。
    pub max_total_lights: usize,
    /// 保留光源所需的最低亮度加权有效强度。
    pub min_effective_intensity: f32,
    /// 局部光源外包边界距相机的最大裁剪距离；`0.0` 表示禁用距离裁剪。
    pub max_cull_distance: f32,
}

impl Default for LightCullingConfig {
    fn default() -> Self {
        Self {
            max_directional_lights: DEFAULT_MAX_DIRECTIONAL_LIGHTS,
            max_local_lights: DEFAULT_MAX_LOCAL_LIGHTS,
            max_total_lights: DEFAULT_MAX_TOTAL_LIGHTS,
            min_effective_intensity: DEFAULT_MIN_EFFECTIVE_INTENSITY,
            max_cull_distance: DEFAULT_MAX_CULL_DISTANCE,
        }
    }
}

impl LightCullingConfig {
    /// 设置方向光槽位预算。
    #[must_use]
    pub const fn with_max_directional_lights(mut self, count: usize) -> Self {
        self.max_directional_lights = count;
        self
    }

    /// 设置局部光源（点光 + 聚光灯）槽位预算。
    #[must_use]
    pub const fn with_max_local_lights(mut self, count: usize) -> Self {
        self.max_local_lights = count;
        self
    }

    /// 设置活跃光源总数硬上限。
    #[must_use]
    pub const fn with_max_total_lights(mut self, count: usize) -> Self {
        self.max_total_lights = count;
        self
    }

    /// 设置最低有效亮度阈值。
    #[must_use]
    pub const fn with_min_effective_intensity(mut self, min_intensity: f32) -> Self {
        self.min_effective_intensity = min_intensity;
        self
    }

    /// 设置局部光源最大裁剪距离（`0.0` 禁用距离裁剪）。
    #[must_use]
    pub const fn with_max_cull_distance(mut self, max_distance: f32) -> Self {
        self.max_cull_distance = max_distance;
        self
    }

    /// 返回将全部浮点阈值清洗至有限非负区间的安全副本。
    #[must_use]
    pub fn sanitized(self) -> Self {
        let min_effective_intensity =
            if self.min_effective_intensity.is_finite() && self.min_effective_intensity >= 0.0 {
                self.min_effective_intensity
            } else {
                DEFAULT_MIN_EFFECTIVE_INTENSITY
            };
        let max_cull_distance =
            if self.max_cull_distance.is_finite() && self.max_cull_distance >= 0.0 {
                self.max_cull_distance
            } else {
                DEFAULT_MAX_CULL_DISTANCE
            };
        Self {
            max_directional_lights: self.max_directional_lights,
            max_local_lights: self.max_local_lights,
            max_total_lights: self.max_total_lights,
            min_effective_intensity,
            max_cull_distance,
        }
    }
}

/// 提交至 [`LightCullingPipeline`] 的候选光源。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightInput {
    /// 稳定的光源唯一标识（用于严格全序平局决胜）。
    pub light_id: u32,
    /// 解析光源类型（`Directional` / `Point` / `Spot`）。
    pub kind: LightKind,
    /// 世界空间位置（`Point` 与 `Spot` 使用，`Directional` 忽略）。
    pub position: Vec3,
    /// 世界空间光线传播方向（`Directional` 与 `Spot` 使用，`Point` 忽略）。
    pub direction: Vec3,
    /// 线性 RGB 颜色（`[0.0, 1.0]`）。
    pub color: [f32; 3],
    /// 辐射强度倍乘因子（需为有限正数）。
    pub intensity: f32,
    /// 衰减半径（世界单位，`Point` 与 `Spot` 使用）。
    pub range: f32,
    /// 聚光灯内锥半角（弧度，钳制至 `[0.0, outer_cone_angle_rad]`）。
    pub inner_cone_angle_rad: f32,
    /// 聚光灯外锥半角（弧度，需有限为正且钳制至 `PI / 2`）。
    pub outer_cone_angle_rad: f32,
    /// 是否投射阴影。
    pub cast_shadows: bool,
    /// 粗粒度启用开关。
    pub enabled: bool,
}

impl LightInput {
    /// 构造默认启用的方向光。
    #[must_use]
    pub const fn directional(
        light_id: u32,
        direction: Vec3,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        Self {
            light_id,
            kind: LightKind::Directional,
            position: Vec3::ZERO,
            direction,
            color,
            intensity,
            range: 0.0,
            inner_cone_angle_rad: 0.0,
            outer_cone_angle_rad: 0.0,
            cast_shadows: true,
            enabled: true,
        }
    }

    /// 构造默认启用的点光源。
    #[must_use]
    pub const fn point(
        light_id: u32,
        position: Vec3,
        range: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        Self {
            light_id,
            kind: LightKind::Point,
            position,
            direction: Vec3::NEG_Y,
            color,
            intensity,
            range,
            inner_cone_angle_rad: 0.0,
            outer_cone_angle_rad: 0.0,
            cast_shadows: false,
            enabled: true,
        }
    }

    /// 构造默认启用的聚光灯。
    #[must_use]
    #[expect(clippy::too_many_arguments)]
    pub const fn spot(
        light_id: u32,
        position: Vec3,
        direction: Vec3,
        range: f32,
        inner_cone_angle_rad: f32,
        outer_cone_angle_rad: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        Self {
            light_id,
            kind: LightKind::Spot,
            position,
            direction,
            color,
            intensity,
            range,
            inner_cone_angle_rad,
            outer_cone_angle_rad,
            cast_shadows: false,
            enabled: true,
        }
    }

    /// 设置是否投射阴影。
    #[must_use]
    pub const fn with_cast_shadows(mut self, cast_shadows: bool) -> Self {
        self.cast_shadows = cast_shadows;
        self
    }

    /// 设置粗粒度启用开关。
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// 由核心 [`PointLightDesc`] 构造裁剪管线候选点光源。
    #[must_use]
    pub const fn from_point_desc(light_id: u32, desc: PointLightDesc) -> Self {
        Self {
            light_id,
            kind: LightKind::Point,
            position: Vec3::from_array(desc.position),
            direction: Vec3::NEG_Y,
            color: desc.color,
            intensity: desc.intensity,
            range: desc.range,
            inner_cone_angle_rad: 0.0,
            outer_cone_angle_rad: 0.0,
            cast_shadows: desc.cast_shadows,
            enabled: desc.enabled,
        }
    }

    /// 由核心 [`SpotLightDesc`] 构造裁剪管线候选聚光灯。
    #[must_use]
    pub const fn from_spot_desc(light_id: u32, desc: SpotLightDesc) -> Self {
        Self {
            light_id,
            kind: LightKind::Spot,
            position: Vec3::from_array(desc.position),
            direction: Vec3::from_array(desc.direction),
            color: desc.color,
            intensity: desc.intensity,
            range: desc.range,
            inner_cone_angle_rad: desc.inner_cone_angle_rad,
            outer_cone_angle_rad: desc.outer_cone_angle_rad,
            cast_shadows: desc.cast_shadows,
            enabled: desc.enabled,
        }
    }
}

/// 经清洗、裁剪、评分与排序后的活跃光源，可直接用于着色器槽位上传。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CulledLight {
    /// 稳定的光源唯一标识。
    pub light_id: u32,
    /// 解析光源类型。
    pub kind: LightKind,
    /// 清洗后的世界空间位置（方向光固定为 `Vec3::ZERO`）。
    pub position: Vec3,
    /// 单位长度清洗方向（点光固定为 `Vec3::NEG_Y`）。
    pub direction: Vec3,
    /// 清洗后的线性 RGB 颜色（`[0.0, 1.0]`）。
    pub color: [f32; 3],
    /// 清洗后的有限正数强度。
    pub intensity: f32,
    /// 清洗后的衰减半径（方向光固定为 `0.0`）。
    pub range: f32,
    /// 清洗后的聚光灯内锥半角（非聚光灯固定为 `0.0`）。
    pub inner_cone_angle_rad: f32,
    /// 清洗后的聚光灯外锥半角（非聚光灯固定为 `0.0`）。
    pub outer_cone_angle_rad: f32,
    /// 光源到相机的距离（方向光固定为 `0.0`）。
    pub distance_to_camera: f32,
    /// 确定性重要性评分（越高越靠前）。
    pub score: f32,
    /// 是否投射阴影。
    pub cast_shadows: bool,
}

impl CulledLight {
    /// 将方向光裁剪结果同步至 [`LightingConfig`] 主光字段。
    ///
    /// 方向约定对齐：`CulledLight::direction` 为光线传播方向（从光源指向场景），
    /// 而 `LightingConfig::key_light_direction` 为指向光源的方向向量，因此取反映射。
    /// 非方向光调用时保持 `base` 不变。
    #[must_use]
    pub fn apply_to_lighting_config(&self, mut base: LightingConfig) -> LightingConfig {
        if self.kind == LightKind::Directional {
            base.key_light_direction = (-self.direction).to_array();
            base.key_light_color = self.color;
            base.key_light_intensity = self.intensity;
        }
        base
    }

    /// 将裁剪后的方向光转换为 std140/std430 对齐的 [`GpuDirectionalLight`]（方向取反为指向光源）。
    #[must_use]
    pub fn to_gpu_directional(&self) -> Option<GpuDirectionalLight> {
        if self.kind != LightKind::Directional {
            return None;
        }
        Some(GpuDirectionalLight::new(
            (-self.direction).to_array(),
            self.intensity,
            self.color,
            0.0,
        ))
    }

    /// 将裁剪后的点光源转换为 std140/std430 对齐的 [`GpuPointLight`]。
    #[must_use]
    pub fn to_gpu_point(&self) -> Option<GpuPointLight> {
        if self.kind != LightKind::Point {
            return None;
        }
        Some(GpuPointLight::from_sanitized(
            self.position.to_array(),
            self.range,
            self.color,
            self.intensity,
        ))
    }

    /// 将裁剪后的聚光灯转换为 std140/std430 对齐的 [`GpuSpotLight`]。
    #[must_use]
    pub fn to_gpu_spot(&self) -> Option<GpuSpotLight> {
        if self.kind != LightKind::Spot {
            return None;
        }
        Some(GpuSpotLight::from_sanitized(
            self.position.to_array(),
            self.direction.to_array(),
            self.range,
            self.color,
            self.intensity,
            self.inner_cone_angle_rad,
            self.outer_cone_angle_rad,
            self.cast_shadows,
        ))
    }
}

/// [`GpuLightBuffer`] 打包统计信息（用于观测固定容量截断情况）。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GpuLightPackStats {
    /// 写入 GPU 缓冲的方向光数量。
    pub packed_directional_lights: usize,
    /// 写入 GPU 缓冲的点光源数量。
    pub packed_point_lights: usize,
    /// 写入 GPU 缓冲的聚光灯数量。
    pub packed_spot_lights: usize,
    /// 因超出 GPU 固定缓冲容量被截断丢弃的光源总数。
    pub dropped_by_gpu_capacity: usize,
}

/// 将裁剪排序后的活跃光源切片打包为与 `unbound/lighting.slang` 字节一致的 [`GpuLightBuffer`]。
#[must_use]
pub fn pack_gpu_light_buffer_from_culled(
    lights: &[CulledLight],
) -> (GpuLightBuffer, GpuLightPackStats) {
    let mut buffer = GpuLightBuffer::empty();
    let mut stats = GpuLightPackStats::default();
    for light in lights {
        match light.kind {
            LightKind::Directional => {
                if let Some(gpu) = light.to_gpu_directional() {
                    if buffer.push_directional(gpu) {
                        stats.packed_directional_lights += 1;
                    } else {
                        stats.dropped_by_gpu_capacity += 1;
                    }
                }
            }
            LightKind::Point => {
                if let Some(gpu) = light.to_gpu_point() {
                    if buffer.push_point(gpu) {
                        stats.packed_point_lights += 1;
                    } else {
                        stats.dropped_by_gpu_capacity += 1;
                    }
                }
            }
            LightKind::Spot => {
                if let Some(gpu) = light.to_gpu_spot() {
                    if buffer.push_spot(gpu) {
                        stats.packed_spot_lights += 1;
                    } else {
                        stats.dropped_by_gpu_capacity += 1;
                    }
                }
            }
        }
    }
    debug_assert!(stats.packed_directional_lights <= MAX_GPU_DIRECTIONAL_LIGHTS);
    debug_assert!(stats.packed_point_lights <= MAX_GPU_POINT_LIGHTS);
    debug_assert!(stats.packed_spot_lights <= MAX_GPU_SPOT_LIGHTS);
    (buffer, stats)
}

/// [`LightCullingPipeline::cull_and_sort`] 产出的单帧诊断统计。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LightCullingStats {
    /// 本帧提交的候选光源总数。
    pub total_candidates: usize,
    /// 因 `enabled == false` 被跳过的光源数。
    pub culled_by_disabled: usize,
    /// 因非有限、零向量或退化参数被拒绝的光源数。
    pub culled_by_invalid_input: usize,
    /// 被视锥裁剪剔除的局部光源数。
    pub culled_by_frustum: usize,
    /// 被 `max_cull_distance` 剔除的局部光源数。
    pub culled_by_distance: usize,
    /// 因方向光、局部光或总槽位预算截断而丢弃的可见光源数。
    pub culled_by_budget: usize,
    /// 保留的方向光数量。
    pub active_directional_lights: usize,
    /// 保留的点光源数量。
    pub active_point_lights: usize,
    /// 保留的聚光灯数量。
    pub active_spot_lights: usize,
    /// 保留的活跃光源总数。
    pub active_total_lights: usize,
}

/// 确定性 CPU 光源裁剪与预算排序管线。
#[derive(Debug, Clone)]
pub struct LightCullingPipeline {
    config: LightCullingConfig,
    active_lights: Vec<CulledLight>,
    last_stats: LightCullingStats,
    frame_count: u64,
}

impl Default for LightCullingPipeline {
    fn default() -> Self {
        Self::new(LightCullingConfig::default())
    }
}

impl LightCullingPipeline {
    /// 使用清洗后的配置创建光源裁剪管线。
    #[must_use]
    pub fn new(config: LightCullingConfig) -> Self {
        Self {
            config: config.sanitized(),
            active_lights: Vec::new(),
            last_stats: LightCullingStats::default(),
            frame_count: 0,
        }
    }

    /// 返回当前生效的清洗后配置。
    #[inline]
    #[must_use]
    pub const fn config(&self) -> LightCullingConfig {
        self.config
    }

    /// 更新裁剪配置（立即执行清洗）。
    pub fn set_config(&mut self, config: LightCullingConfig) {
        self.config = config.sanitized();
    }

    /// 返回最近一帧经排序与预算截断后的活跃光源切片。
    #[inline]
    #[must_use]
    pub fn active_lights(&self) -> &[CulledLight] {
        &self.active_lights
    }

    /// 按确定性优先级迭代保留的方向光。
    pub fn directional_lights(&self) -> impl Iterator<Item = &CulledLight> {
        self.active_lights
            .iter()
            .filter(|light| light.kind == LightKind::Directional)
    }

    /// 按确定性优先级迭代保留的局部光源（点光 + 聚光灯）。
    pub fn local_lights(&self) -> impl Iterator<Item = &CulledLight> {
        self.active_lights
            .iter()
            .filter(|light| light.kind != LightKind::Directional)
    }

    /// 返回按确定性优先级排序后的主方向光（若存在）。
    #[must_use]
    pub fn primary_directional_light(&self) -> Option<&CulledLight> {
        self.directional_lights().next()
    }

    /// 返回按确定性优先级排序后且开启阴影投射的主方向光（若存在）。
    #[must_use]
    pub fn primary_shadow_caster(&self) -> Option<&CulledLight> {
        self.directional_lights().find(|light| light.cast_shadows)
    }

    /// 将当前帧裁剪排序后的主方向光接通至 [`LightingConfig`]；若无方向光则原样返回 `base`。
    #[must_use]
    pub fn to_lighting_config(&self, base: LightingConfig) -> LightingConfig {
        self.primary_directional_light()
            .map_or(base, |light| light.apply_to_lighting_config(base))
    }

    /// 将当前帧开启阴影投射的主方向光方向同步至 [`CsmShadowConfig`]。
    ///
    /// 方向约定对齐：`CulledLight::direction` 与 `CsmShadowConfig::light_direction` 均为从光源指向场景。
    /// 若本帧无投射阴影的方向光，返回 `None`。
    #[must_use]
    pub fn to_csm_shadow_config(&self, mut base: CsmShadowConfig) -> Option<CsmShadowConfig> {
        let caster = self.primary_shadow_caster()?;
        base.light_direction = caster.direction.to_array();
        Some(base)
    }

    /// 将当前帧裁剪排序后的活跃光源打包为 std140/std430 对齐的 [`GpuLightBuffer`]。
    #[must_use]
    pub fn pack_gpu_light_buffer(&self) -> GpuLightBuffer {
        self.pack_gpu_light_buffer_with_stats().0
    }

    /// 将当前帧活跃光源打包为 [`GpuLightBuffer`] 并返回打包截断统计。
    #[must_use]
    pub fn pack_gpu_light_buffer_with_stats(&self) -> (GpuLightBuffer, GpuLightPackStats) {
        pack_gpu_light_buffer_from_culled(&self.active_lights)
    }

    /// 返回最近一次 [`Self::cull_and_sort`] 的统计信息。
    #[inline]
    #[must_use]
    pub const fn last_stats(&self) -> &LightCullingStats {
        &self.last_stats
    }

    /// 返回自创建或上次重置以来已处理的帧数。
    #[inline]
    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

    /// 对候选光源执行确定性视锥裁剪、距离/亮度评分、严格全序排序与预算截断。
    pub fn cull_and_sort(
        &mut self,
        frustum: &ViewFrustumPlanes,
        camera_pos: Vec3,
        candidates: &[LightInput],
    ) -> LightCullingStats {
        self.active_lights.clear();
        self.frame_count = self.frame_count.saturating_add(1);

        let cfg = self.config.sanitized();
        let mut stats = LightCullingStats {
            total_candidates: candidates.len(),
            ..LightCullingStats::default()
        };

        if !camera_pos.is_finite() {
            stats.culled_by_invalid_input = candidates.len();
            self.last_stats = stats;
            return stats;
        }

        if !frustum.is_valid() {
            stats.culled_by_frustum = candidates.len();
            self.last_stats = stats;
            return stats;
        }

        let mut directional_pool = Vec::new();
        let mut local_pool = Vec::new();

        for input in candidates {
            if !input.enabled {
                stats.culled_by_disabled += 1;
                continue;
            }

            if !input.intensity.is_finite() || input.intensity <= 0.0 {
                stats.culled_by_invalid_input += 1;
                continue;
            }
            let intensity = input.intensity.min(MAX_LIGHT_INTENSITY);

            let color = sanitize_linear_color(input.color);
            let luminance = linear_luminance(color);
            let effective_intensity = intensity * luminance;
            if !effective_intensity.is_finite() || effective_intensity < cfg.min_effective_intensity
            {
                stats.culled_by_invalid_input += 1;
                continue;
            }

            match input.kind {
                LightKind::Directional => {
                    let Some(direction) = normalize_finite(input.direction) else {
                        stats.culled_by_invalid_input += 1;
                        continue;
                    };
                    directional_pool.push(CulledLight {
                        light_id: input.light_id,
                        kind: LightKind::Directional,
                        position: Vec3::ZERO,
                        direction,
                        color,
                        intensity,
                        range: 0.0,
                        inner_cone_angle_rad: 0.0,
                        outer_cone_angle_rad: 0.0,
                        distance_to_camera: 0.0,
                        score: effective_intensity,
                        cast_shadows: input.cast_shadows,
                    });
                }
                LightKind::Point => {
                    if !input.position.is_finite() || !input.range.is_finite() || input.range <= 0.0
                    {
                        stats.culled_by_invalid_input += 1;
                        continue;
                    }
                    let range = input.range.min(MAX_LIGHT_RANGE);
                    let distance = (input.position - camera_pos).length();
                    if !distance.is_finite() {
                        stats.culled_by_invalid_input += 1;
                        continue;
                    }
                    if cfg.max_cull_distance > 0.0 && (distance - range) > cfg.max_cull_distance {
                        stats.culled_by_distance += 1;
                        continue;
                    }
                    if !frustum.intersects_sphere(input.position, range) {
                        stats.culled_by_frustum += 1;
                        continue;
                    }
                    let score = compute_local_light_score(effective_intensity, distance, range);
                    local_pool.push(CulledLight {
                        light_id: input.light_id,
                        kind: LightKind::Point,
                        position: input.position,
                        direction: Vec3::NEG_Y,
                        color,
                        intensity,
                        range,
                        inner_cone_angle_rad: 0.0,
                        outer_cone_angle_rad: 0.0,
                        distance_to_camera: distance,
                        score,
                        cast_shadows: input.cast_shadows,
                    });
                }
                LightKind::Spot => {
                    if !input.position.is_finite() || !input.range.is_finite() || input.range <= 0.0
                    {
                        stats.culled_by_invalid_input += 1;
                        continue;
                    }
                    let Some(direction) = normalize_finite(input.direction) else {
                        stats.culled_by_invalid_input += 1;
                        continue;
                    };
                    if !input.outer_cone_angle_rad.is_finite()
                        || input.outer_cone_angle_rad <= MIN_CONE_ANGLE_RAD
                    {
                        stats.culled_by_invalid_input += 1;
                        continue;
                    }
                    let range = input.range.min(MAX_LIGHT_RANGE);
                    let outer = input
                        .outer_cone_angle_rad
                        .clamp(MIN_CONE_ANGLE_RAD, FRAC_PI_2);
                    let inner = if input.inner_cone_angle_rad.is_finite() {
                        input.inner_cone_angle_rad.clamp(0.0, outer)
                    } else {
                        0.0
                    };

                    let distance = (input.position - camera_pos).length();
                    if !distance.is_finite() {
                        stats.culled_by_invalid_input += 1;
                        continue;
                    }
                    if cfg.max_cull_distance > 0.0 && (distance - range) > cfg.max_cull_distance {
                        stats.culled_by_distance += 1;
                        continue;
                    }

                    let (sphere_center, sphere_radius) =
                        spot_bounding_sphere(input.position, direction, range, outer);
                    if !frustum.intersects_sphere(sphere_center, sphere_radius) {
                        stats.culled_by_frustum += 1;
                        continue;
                    }

                    let score = compute_local_light_score(effective_intensity, distance, range);
                    local_pool.push(CulledLight {
                        light_id: input.light_id,
                        kind: LightKind::Spot,
                        position: input.position,
                        direction,
                        color,
                        intensity,
                        range,
                        inner_cone_angle_rad: inner,
                        outer_cone_angle_rad: outer,
                        distance_to_camera: distance,
                        score,
                        cast_shadows: input.cast_shadows,
                    });
                }
            }
        }

        // 严格全序排序：高分优先，平局按稳定 `light_id` 升序。
        directional_pool.sort_by(cmp_culled_lights);
        local_pool.sort_by(cmp_culled_lights);

        let dir_cap = cfg.max_directional_lights.min(cfg.max_total_lights);
        let kept_dir = directional_pool.len().min(dir_cap);
        stats.culled_by_budget += directional_pool.len().saturating_sub(kept_dir);

        let remaining_total = cfg.max_total_lights.saturating_sub(kept_dir);
        let local_cap = cfg.max_local_lights.min(remaining_total);
        let kept_local = local_pool.len().min(local_cap);
        stats.culled_by_budget += local_pool.len().saturating_sub(kept_local);

        self.active_lights.reserve(kept_dir + kept_local);
        self.active_lights
            .extend(directional_pool.into_iter().take(kept_dir));
        self.active_lights
            .extend(local_pool.into_iter().take(kept_local));

        for light in &self.active_lights {
            match light.kind {
                LightKind::Directional => stats.active_directional_lights += 1,
                LightKind::Point => stats.active_point_lights += 1,
                LightKind::Spot => stats.active_spot_lights += 1,
            }
        }
        stats.active_total_lights = self.active_lights.len();
        self.last_stats = stats;
        stats
    }

    /// 计算涵盖活跃光源、统计信息与帧计数器的确定性 64 位 FNV-1a 哈希。
    #[must_use]
    pub fn state_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        fnv_u64(&mut h, self.frame_count);
        fnv_u64(&mut h, self.last_stats.total_candidates as u64);
        fnv_u64(&mut h, self.last_stats.culled_by_disabled as u64);
        fnv_u64(&mut h, self.last_stats.culled_by_invalid_input as u64);
        fnv_u64(&mut h, self.last_stats.culled_by_frustum as u64);
        fnv_u64(&mut h, self.last_stats.culled_by_distance as u64);
        fnv_u64(&mut h, self.last_stats.culled_by_budget as u64);
        fnv_u64(&mut h, self.active_lights.len() as u64);
        for light in &self.active_lights {
            fnv_u64(&mut h, u64::from(light.light_id));
            fnv_u64(&mut h, light.kind as u64);
            fnv_vec3(&mut h, light.position);
            fnv_vec3(&mut h, light.direction);
            for ch in light.color {
                fnv_f32(&mut h, ch);
            }
            fnv_f32(&mut h, light.intensity);
            fnv_f32(&mut h, light.range);
            fnv_f32(&mut h, light.inner_cone_angle_rad);
            fnv_f32(&mut h, light.outer_cone_angle_rad);
            fnv_f32(&mut h, light.distance_to_camera);
            fnv_f32(&mut h, light.score);
            fnv_u64(&mut h, u64::from(light.cast_shadows));
        }
        h
    }

    /// 清空活跃光源、统计计数与帧计数器（用于场景硬重置）。
    pub fn reset(&mut self) {
        self.active_lights.clear();
        self.last_stats = LightCullingStats::default();
        self.frame_count = 0;
    }
}

#[inline]
fn cmp_culled_lights(a: &CulledLight, b: &CulledLight) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| a.light_id.cmp(&b.light_id))
        .then_with(|| a.kind.cmp(&b.kind))
}

#[inline]
fn linear_luminance(color: [f32; 3]) -> f32 {
    0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
}

#[inline]
fn compute_local_light_score(effective_intensity: f32, distance: f32, range: f32) -> f32 {
    let range_weight = 1.0 + range * 0.01;
    let denom = 1.0 + distance * distance;
    let score = (effective_intensity * range_weight) / denom;
    if score.is_finite() && score > 0.0 {
        score
    } else {
        0.0
    }
}

#[inline]
fn normalize_finite(v: Vec3) -> Option<Vec3> {
    if !v.is_finite() {
        return None;
    }
    let len_sq = v.length_squared();
    if !len_sq.is_finite() || len_sq <= MIN_DIRECTION_LEN_SQ {
        return None;
    }
    let normalized = v * len_sq.sqrt().recip();
    if normalized.is_finite() {
        Some(normalized)
    } else {
        None
    }
}

/// 计算紧密包覆聚光灯圆锥的保守外接包围球。
#[inline]
fn spot_bounding_sphere(
    apex: Vec3,
    unit_dir: Vec3,
    range: f32,
    outer_half_angle_rad: f32,
) -> (Vec3, f32) {
    let (sin_a, cos_a) = outer_half_angle_rad.sin_cos();
    if outer_half_angle_rad > FRAC_PI_4 {
        let center = apex + unit_dir * (range * cos_a);
        let radius = range * sin_a;
        (center, radius)
    } else {
        let radius = range / (2.0 * cos_a);
        let center = apex + unit_dir * radius;
        (center, radius)
    }
}

#[inline]
fn fnv_u64(hash: &mut u64, value: u64) {
    for b in value.to_le_bytes() {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

#[inline]
fn fnv_f32(hash: &mut u64, value: f32) {
    fnv_u64(hash, u64::from(canonical_f32_bits(value)));
}

#[inline]
fn fnv_vec3(hash: &mut u64, v: Vec3) {
    fnv_f32(hash, v.x);
    fnv_f32(hash, v.y);
    fnv_f32(hash, v.z);
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{LightingConfig, RenderLayerMask, Vec3, ViewFrustumPlanes};
    use unbound_3d_render::{look_at_rh_glam, perspective_rh_zo_glam};

    use super::{LightCullingConfig, LightCullingPipeline, LightInput};
    use crate::passes::CsmShadowConfig;

    #[test]
    fn light_culling_pipeline_sorts_deterministically_and_syncs_csm_and_lighting() {
        let cam_pos = Vec3::new(0.0, 2.0, 10.0);
        let view = look_at_rh_glam(cam_pos, Vec3::ZERO, Vec3::Y);
        let proj = perspective_rh_zo_glam(core::f32::consts::FRAC_PI_4, 16.0 / 9.0, 0.1, 200.0);
        let frustum = ViewFrustumPlanes::from_view_proj(proj * view);

        let sun_dir = Vec3::new(-0.3, -1.0, -0.4);
        let candidates = [
            LightInput::directional(1, Vec3::new(0.5, -1.0, 0.2), [0.4, 0.5, 0.7], 0.8)
                .with_cast_shadows(false),
            LightInput::directional(2, sun_dir, [1.0, 0.95, 0.85], 3.0).with_cast_shadows(true),
            LightInput::point(3, Vec3::new(0.0, 1.0, 0.0), 10.0, [1.0, 0.6, 0.2], 5.0),
            LightInput::point(4, Vec3::new(0.0, 0.0, 100.0), 2.0, [1.0, 1.0, 1.0], 5.0),
        ];

        let mut pipe = LightCullingPipeline::new(LightCullingConfig::default());
        let stats = pipe.cull_and_sort(&frustum, cam_pos, &candidates);
        assert_eq!(stats.active_directional_lights, 2);
        assert_eq!(stats.active_point_lights, 1);
        assert_eq!(stats.culled_by_frustum, 1);

        let lighting = pipe.to_lighting_config(LightingConfig::default());
        assert_eq!(lighting.key_light_intensity, 3.0);

        let csm = pipe
            .to_csm_shadow_config(CsmShadowConfig::standard(
                [0.0, -1.0, 0.0],
                RenderLayerMask::DEFAULT,
            ))
            .expect("shadow caster must produce csm config");
        let expected_dir = sun_dir.normalize();
        assert!((Vec3::from_array(csm.light_direction) - expected_dir).length() < 1e-5);

        pipe.reset();
        assert!(pipe.active_lights().is_empty());
        assert_eq!(pipe.frame_count(), 0);
    }
}
