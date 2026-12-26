use core::cmp::Ordering;
use core::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use unbound_3d_core::{
    GpuDirectionalLight, GpuLightBuffer, GpuPointLight, GpuSpotLight, LightingConfig,
    MAX_GPU_DIRECTIONAL_LIGHTS, MAX_GPU_POINT_LIGHTS, MAX_GPU_SPOT_LIGHTS, MAX_LIGHT_INTENSITY,
    MAX_LIGHT_RANGE, MIN_LIGHT_DIRECTION_LEN_SQ, MIN_SPOT_CONE_ANGLE_RAD, PointLightDesc,
    SpotLightDesc, Vec3, ViewFrustumPlanes, canonical_f32_bits, sanitize_linear_color,
};

use crate::passes::CsmShadowConfig;

pub const DEFAULT_MAX_DIRECTIONAL_LIGHTS: usize = 4;
pub const DEFAULT_MAX_LOCAL_LIGHTS: usize = 64;
pub const DEFAULT_MAX_TOTAL_LIGHTS: usize = 68;

const MIN_DIRECTION_LEN_SQ: f32 = MIN_LIGHT_DIRECTION_LEN_SQ;
const MIN_CONE_ANGLE_RAD: f32 = MIN_SPOT_CONE_ANGLE_RAD;
const DEFAULT_MIN_EFFECTIVE_INTENSITY: f32 = 1e-4;
const DEFAULT_MAX_CULL_DISTANCE: f32 = 500.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum LightKind {
    #[default]
    Directional = 0,
    Point = 1,
    Spot = 2,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightCullingConfig {
    pub max_directional_lights: usize,
    pub max_local_lights: usize,
    pub max_total_lights: usize,
    pub min_effective_intensity: f32,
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
    #[must_use]
    pub const fn with_max_directional_lights(mut self, count: usize) -> Self {
        self.max_directional_lights = count;
        self
    }

    #[must_use]
    pub const fn with_max_local_lights(mut self, count: usize) -> Self {
        self.max_local_lights = count;
        self
    }

    #[must_use]
    pub const fn with_max_total_lights(mut self, count: usize) -> Self {
        self.max_total_lights = count;
        self
    }

    #[must_use]
    pub const fn with_min_effective_intensity(mut self, min_intensity: f32) -> Self {
        self.min_effective_intensity = min_intensity;
        self
    }

    #[must_use]
    pub const fn with_max_cull_distance(mut self, max_distance: f32) -> Self {
        self.max_cull_distance = max_distance;
        self
    }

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightInput {
    pub light_id: u32,
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone_angle_rad: f32,
    pub outer_cone_angle_rad: f32,
    pub cast_shadows: bool,
    pub enabled: bool,
}

impl LightInput {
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

    #[must_use]
    pub const fn with_cast_shadows(mut self, cast_shadows: bool) -> Self {
        self.cast_shadows = cast_shadows;
        self
    }

    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CulledLight {
    pub light_id: u32,
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone_angle_rad: f32,
    pub outer_cone_angle_rad: f32,
    pub distance_to_camera: f32,
    pub score: f32,
    pub cast_shadows: bool,
}

impl CulledLight {
    #[must_use]
    pub fn apply_to_lighting_config(&self, mut base: LightingConfig) -> LightingConfig {
        if self.kind == LightKind::Directional {
            base.key_light_direction = (-self.direction).to_array();
            base.key_light_color = self.color;
            base.key_light_intensity = self.intensity;
        }
        base
    }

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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GpuLightPackStats {
    pub packed_directional_lights: usize,
    pub packed_point_lights: usize,
    pub packed_spot_lights: usize,
    pub dropped_by_gpu_capacity: usize,
}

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

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LightCullingStats {
    pub total_candidates: usize,
    pub culled_by_disabled: usize,
    pub culled_by_invalid_input: usize,
    pub culled_by_frustum: usize,
    pub culled_by_distance: usize,
    pub culled_by_budget: usize,
    pub active_directional_lights: usize,
    pub active_point_lights: usize,
    pub active_spot_lights: usize,
    pub active_total_lights: usize,
}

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
    #[must_use]
    pub fn new(config: LightCullingConfig) -> Self {
        Self {
            config: config.sanitized(),
            active_lights: Vec::new(),
            last_stats: LightCullingStats::default(),
            frame_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn config(&self) -> LightCullingConfig {
        self.config
    }

    pub fn set_config(&mut self, config: LightCullingConfig) {
        self.config = config.sanitized();
    }

    #[inline]
    #[must_use]
    pub fn active_lights(&self) -> &[CulledLight] {
        &self.active_lights
    }

    pub fn directional_lights(&self) -> impl Iterator<Item = &CulledLight> {
        self.active_lights
            .iter()
            .filter(|light| light.kind == LightKind::Directional)
    }

    pub fn local_lights(&self) -> impl Iterator<Item = &CulledLight> {
        self.active_lights
            .iter()
            .filter(|light| light.kind != LightKind::Directional)
    }

    #[must_use]
    pub fn primary_directional_light(&self) -> Option<&CulledLight> {
        self.directional_lights().next()
    }

    #[must_use]
    pub fn primary_shadow_caster(&self) -> Option<&CulledLight> {
        self.directional_lights().find(|light| light.cast_shadows)
    }

    #[must_use]
    pub fn to_lighting_config(&self, base: LightingConfig) -> LightingConfig {
        self.primary_directional_light()
            .map_or(base, |light| light.apply_to_lighting_config(base))
    }

    #[must_use]
    pub fn to_csm_shadow_config(&self, mut base: CsmShadowConfig) -> Option<CsmShadowConfig> {
        let caster = self.primary_shadow_caster()?;
        base.light_direction = caster.direction.to_array();
        Some(base)
    }

    #[must_use]
    pub fn pack_gpu_light_buffer(&self) -> GpuLightBuffer {
        self.pack_gpu_light_buffer_with_stats().0
    }

    #[must_use]
    pub fn pack_gpu_light_buffer_with_stats(&self) -> (GpuLightBuffer, GpuLightPackStats) {
        pack_gpu_light_buffer_from_culled(&self.active_lights)
    }

    #[inline]
    #[must_use]
    pub const fn last_stats(&self) -> &LightCullingStats {
        &self.last_stats
    }

    #[inline]
    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame_count
    }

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
