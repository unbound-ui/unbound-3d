use core::f32::consts::FRAC_PI_2;
use core::fmt;

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::material::sanitize_linear_color;

pub const MAX_LIGHT_INTENSITY: f32 = 1_000_000.0;
pub const MAX_LIGHT_RANGE: f32 = 100_000.0;
pub const MIN_SPOT_CONE_ANGLE_RAD: f32 = 1e-4;
pub const MAX_SPOT_CONE_ANGLE_RAD: f32 = FRAC_PI_2;
pub const MIN_LIGHT_DIRECTION_LEN_SQ: f32 = 1e-10;
const MIN_CONE_COS_DELTA: f32 = 1e-4;

pub const MAX_GPU_DIRECTIONAL_LIGHTS: usize = 4;
pub const MAX_GPU_POINT_LIGHTS: usize = 64;
pub const MAX_GPU_SPOT_LIGHTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightValidationError {
    NonFinitePosition,
    NonFiniteDirection,
    ZeroLengthDirection,
    InvalidColor,
    InvalidIntensity,
    InvalidRange,
    InvalidConeAngle,
    InvertedConeAngles,
}

impl fmt::Display for LightValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinitePosition => f.write_str("light position must be finite"),
            Self::NonFiniteDirection => f.write_str("light direction must be finite"),
            Self::ZeroLengthDirection => f.write_str("light direction must be non-zero"),
            Self::InvalidColor => f.write_str("light color components must be finite and >= 0"),
            Self::InvalidIntensity => f.write_str("light intensity must be finite and > 0"),
            Self::InvalidRange => f.write_str("light range must be finite and > 0"),
            Self::InvalidConeAngle => f.write_str("spot light cone angle is out of valid range"),
            Self::InvertedConeAngles => {
                f.write_str("spot light inner cone angle must not exceed outer cone angle")
            }
        }
    }
}

impl std::error::Error for LightValidationError {}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLightDesc {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub cast_shadows: bool,
    pub enabled: bool,
}

impl Default for PointLightDesc {
    fn default() -> Self {
        Self {
            position: [0.0, 2.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 10.0,
            cast_shadows: false,
            enabled: true,
        }
    }
}

impl PointLightDesc {
    #[must_use]
    pub const fn new(position: [f32; 3], color: [f32; 3], intensity: f32, range: f32) -> Self {
        Self {
            position,
            color,
            intensity,
            range,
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

    pub fn validate(&self) -> Result<(), LightValidationError> {
        if !vec3_is_finite(self.position) {
            return Err(LightValidationError::NonFinitePosition);
        }
        if !color_is_valid(self.color) {
            return Err(LightValidationError::InvalidColor);
        }
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return Err(LightValidationError::InvalidIntensity);
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(LightValidationError::InvalidRange);
        }
        Ok(())
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }

    #[must_use]
    pub fn sanitized(&self) -> Option<Self> {
        if !self.enabled {
            return None;
        }
        if !vec3_is_finite(self.position) {
            return None;
        }
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return None;
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return None;
        }
        let color = sanitize_linear_color(self.color);
        Some(Self {
            position: self.position,
            color,
            intensity: self.intensity.min(MAX_LIGHT_INTENSITY),
            range: self.range.min(MAX_LIGHT_RANGE),
            cast_shadows: self.cast_shadows,
            enabled: true,
        })
    }

    #[must_use]
    pub fn to_gpu(&self) -> Option<GpuPointLight> {
        let clean = self.sanitized()?;
        Some(GpuPointLight::from_sanitized(
            clean.position,
            clean.range,
            clean.color,
            clean.intensity,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpotLightDesc {
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone_angle_rad: f32,
    pub outer_cone_angle_rad: f32,
    pub cast_shadows: bool,
    pub enabled: bool,
}

impl Default for SpotLightDesc {
    fn default() -> Self {
        Self {
            position: [0.0, 4.0, 0.0],
            direction: [0.0, -1.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 2.0,
            range: 15.0,
            inner_cone_angle_rad: 0.35,
            outer_cone_angle_rad: 0.65,
            cast_shadows: false,
            enabled: true,
        }
    }
}

impl SpotLightDesc {
    #[must_use]
    pub const fn new(
        position: [f32; 3],
        direction: [f32; 3],
        color: [f32; 3],
        intensity: f32,
        range: f32,
        inner_cone_angle_rad: f32,
        outer_cone_angle_rad: f32,
    ) -> Self {
        Self {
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

    pub fn validate(&self) -> Result<(), LightValidationError> {
        if !vec3_is_finite(self.position) {
            return Err(LightValidationError::NonFinitePosition);
        }
        if !vec3_is_finite(self.direction) {
            return Err(LightValidationError::NonFiniteDirection);
        }
        if normalize_vec3(self.direction).is_none() {
            return Err(LightValidationError::ZeroLengthDirection);
        }
        if !color_is_valid(self.color) {
            return Err(LightValidationError::InvalidColor);
        }
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return Err(LightValidationError::InvalidIntensity);
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(LightValidationError::InvalidRange);
        }
        if !self.outer_cone_angle_rad.is_finite()
            || self.outer_cone_angle_rad <= MIN_SPOT_CONE_ANGLE_RAD
            || self.outer_cone_angle_rad > MAX_SPOT_CONE_ANGLE_RAD
        {
            return Err(LightValidationError::InvalidConeAngle);
        }
        if !self.inner_cone_angle_rad.is_finite() || self.inner_cone_angle_rad < 0.0 {
            return Err(LightValidationError::InvalidConeAngle);
        }
        if self.inner_cone_angle_rad > self.outer_cone_angle_rad {
            return Err(LightValidationError::InvertedConeAngles);
        }
        Ok(())
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }

    #[must_use]
    pub fn sanitized(&self) -> Option<Self> {
        if !self.enabled {
            return None;
        }
        if !vec3_is_finite(self.position) {
            return None;
        }
        let direction = normalize_vec3(self.direction)?;
        if !self.intensity.is_finite() || self.intensity <= 0.0 {
            return None;
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return None;
        }
        if !self.outer_cone_angle_rad.is_finite()
            || self.outer_cone_angle_rad <= MIN_SPOT_CONE_ANGLE_RAD
        {
            return None;
        }
        let outer = self
            .outer_cone_angle_rad
            .clamp(MIN_SPOT_CONE_ANGLE_RAD, MAX_SPOT_CONE_ANGLE_RAD);
        let inner = if self.inner_cone_angle_rad.is_finite() {
            self.inner_cone_angle_rad.clamp(0.0, outer)
        } else {
            0.0
        };
        let color = sanitize_linear_color(self.color);
        Some(Self {
            position: self.position,
            direction,
            color,
            intensity: self.intensity.min(MAX_LIGHT_INTENSITY),
            range: self.range.min(MAX_LIGHT_RANGE),
            inner_cone_angle_rad: inner,
            outer_cone_angle_rad: outer,
            cast_shadows: self.cast_shadows,
            enabled: true,
        })
    }

    #[must_use]
    pub fn cone_cosines(&self) -> (f32, f32) {
        let outer = if self.outer_cone_angle_rad.is_finite() {
            self.outer_cone_angle_rad
                .clamp(MIN_SPOT_CONE_ANGLE_RAD, MAX_SPOT_CONE_ANGLE_RAD)
        } else {
            MAX_SPOT_CONE_ANGLE_RAD
        };
        let inner = if self.inner_cone_angle_rad.is_finite() {
            self.inner_cone_angle_rad.clamp(0.0, outer)
        } else {
            0.0
        };
        (inner.cos(), outer.cos())
    }

    #[must_use]
    pub fn to_gpu(&self) -> Option<GpuSpotLight> {
        let clean = self.sanitized()?;
        Some(GpuSpotLight::from_sanitized(
            clean.position,
            clean.direction,
            clean.range,
            clean.color,
            clean.intensity,
            clean.inner_cone_angle_rad,
            clean.outer_cone_angle_rad,
            clean.cast_shadows,
        ))
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuDirectionalLight {
    pub dir_intensity: [f32; 4],
    pub color_ambient: [f32; 4],
}

impl GpuDirectionalLight {
    #[must_use]
    pub const fn new(
        dir_to_light: [f32; 3],
        intensity: f32,
        color: [f32; 3],
        ambient_weight: f32,
    ) -> Self {
        Self {
            dir_intensity: [dir_to_light[0], dir_to_light[1], dir_to_light[2], intensity],
            color_ambient: [color[0], color[1], color[2], ambient_weight],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuPointLight {
    pub pos_radius: [f32; 4],
    pub color_intensity: [f32; 4],
}

impl GpuPointLight {
    #[must_use]
    pub const fn from_sanitized(
        position: [f32; 3],
        range: f32,
        color: [f32; 3],
        intensity: f32,
    ) -> Self {
        Self {
            pos_radius: [position[0], position[1], position[2], range],
            color_intensity: [color[0], color[1], color[2], intensity],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
pub struct GpuSpotLight {
    pub pos_radius: [f32; 4],
    pub dir_inner_cos: [f32; 4],
    pub color_intensity: [f32; 4],
    pub cone_params: [f32; 4],
}

impl GpuSpotLight {
    #[must_use]
    #[expect(clippy::too_many_arguments)]
    pub fn from_sanitized(
        position: [f32; 3],
        unit_direction: [f32; 3],
        range: f32,
        color: [f32; 3],
        intensity: f32,
        inner_cone_angle_rad: f32,
        outer_cone_angle_rad: f32,
        cast_shadows: bool,
    ) -> Self {
        let outer = outer_cone_angle_rad.clamp(MIN_SPOT_CONE_ANGLE_RAD, MAX_SPOT_CONE_ANGLE_RAD);
        let inner = inner_cone_angle_rad.clamp(0.0, outer);
        let cos_inner = inner.cos();
        let cos_outer = outer.cos();
        let angle_scale = 1.0 / (cos_inner - cos_outer).max(MIN_CONE_COS_DELTA);
        let angle_offset = -cos_outer * angle_scale;
        Self {
            pos_radius: [position[0], position[1], position[2], range],
            dir_inner_cos: [
                unit_direction[0],
                unit_direction[1],
                unit_direction[2],
                cos_inner,
            ],
            color_intensity: [color[0], color[1], color[2], intensity],
            cone_params: [
                cos_outer,
                angle_scale,
                angle_offset,
                if cast_shadows { 1.0 } else { 0.0 },
            ],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Pod, Zeroable)]
pub struct GpuLightBufferHeader {
    pub directional_count: u32,
    pub point_count: u32,
    pub spot_count: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuLightBuffer {
    pub header: GpuLightBufferHeader,
    pub directional_lights: [GpuDirectionalLight; MAX_GPU_DIRECTIONAL_LIGHTS],
    pub point_lights: [GpuPointLight; MAX_GPU_POINT_LIGHTS],
    pub spot_lights: [GpuSpotLight; MAX_GPU_SPOT_LIGHTS],
}

impl Default for GpuLightBuffer {
    fn default() -> Self {
        Self::empty()
    }
}

impl GpuLightBuffer {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            header: GpuLightBufferHeader {
                directional_count: 0,
                point_count: 0,
                spot_count: 0,
                flags: 0,
            },
            directional_lights: [GpuDirectionalLight {
                dir_intensity: [0.0; 4],
                color_ambient: [0.0; 4],
            }; MAX_GPU_DIRECTIONAL_LIGHTS],
            point_lights: [GpuPointLight {
                pos_radius: [0.0; 4],
                color_intensity: [0.0; 4],
            }; MAX_GPU_POINT_LIGHTS],
            spot_lights: [GpuSpotLight {
                pos_radius: [0.0; 4],
                dir_inner_cos: [0.0; 4],
                color_intensity: [0.0; 4],
                cone_params: [0.0; 4],
            }; MAX_GPU_SPOT_LIGHTS],
        }
    }

    pub fn push_directional(&mut self, light: GpuDirectionalLight) -> bool {
        let idx = self.header.directional_count as usize;
        if idx >= MAX_GPU_DIRECTIONAL_LIGHTS {
            return false;
        }
        self.directional_lights[idx] = light;
        self.header.directional_count += 1;
        true
    }

    pub fn push_point(&mut self, light: GpuPointLight) -> bool {
        let idx = self.header.point_count as usize;
        if idx >= MAX_GPU_POINT_LIGHTS {
            return false;
        }
        self.point_lights[idx] = light;
        self.header.point_count += 1;
        true
    }

    pub fn push_spot(&mut self, light: GpuSpotLight) -> bool {
        let idx = self.header.spot_count as usize;
        if idx >= MAX_GPU_SPOT_LIGHTS {
            return false;
        }
        self.spot_lights[idx] = light;
        self.header.spot_count += 1;
        true
    }

    #[must_use]
    pub fn directional_lights(&self) -> &[GpuDirectionalLight] {
        let count = (self.header.directional_count as usize).min(MAX_GPU_DIRECTIONAL_LIGHTS);
        &self.directional_lights[..count]
    }

    #[must_use]
    pub fn point_lights(&self) -> &[GpuPointLight] {
        let count = (self.header.point_count as usize).min(MAX_GPU_POINT_LIGHTS);
        &self.point_lights[..count]
    }

    #[must_use]
    pub fn spot_lights(&self) -> &[GpuSpotLight] {
        let count = (self.header.spot_count as usize).min(MAX_GPU_SPOT_LIGHTS);
        &self.spot_lights[..count]
    }

    #[must_use]
    pub const fn total_active_lights(&self) -> usize {
        self.header.directional_count as usize
            + self.header.point_count as usize
            + self.header.spot_count as usize
    }

    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

#[inline]
#[must_use]
pub fn smooth_distance_attenuation(dist_sq: f32, radius: f32) -> f32 {
    if !dist_sq.is_finite() || dist_sq < 0.0 || !radius.is_finite() || radius <= 0.0 {
        return 0.0;
    }
    let safe_radius = radius.max(1e-4);
    let ratio_sq = dist_sq / (safe_radius * safe_radius);
    let window = (1.0 - ratio_sq * ratio_sq).clamp(0.0, 1.0);
    (window * window) / dist_sq.max(1e-4)
}

#[inline]
#[must_use]
pub fn point_light_attenuation(light: &GpuPointLight, world_pos: [f32; 3]) -> f32 {
    let dx = light.pos_radius[0] - world_pos[0];
    let dy = light.pos_radius[1] - world_pos[1];
    let dz = light.pos_radius[2] - world_pos[2];
    let dist_sq = dx * dx + dy * dy + dz * dz;
    smooth_distance_attenuation(dist_sq, light.pos_radius[3])
}

#[inline]
#[must_use]
pub fn spot_cone_attenuation(light: &GpuSpotLight, light_to_point_dir: [f32; 3]) -> f32 {
    let Some(spot_dir) = normalize_vec3([
        light.dir_inner_cos[0],
        light.dir_inner_cos[1],
        light.dir_inner_cos[2],
    ]) else {
        return 0.0;
    };
    let cd = spot_dir[0] * light_to_point_dir[0]
        + spot_dir[1] * light_to_point_dir[1]
        + spot_dir[2] * light_to_point_dir[2];
    let t = (cd * light.cone_params[1] + light.cone_params[2]).clamp(0.0, 1.0);
    t * t
}

#[inline]
#[must_use]
pub fn spot_light_attenuation(light: &GpuSpotLight, world_pos: [f32; 3]) -> f32 {
    let dx = world_pos[0] - light.pos_radius[0];
    let dy = world_pos[1] - light.pos_radius[1];
    let dz = world_pos[2] - light.pos_radius[2];
    let dist_sq = dx * dx + dy * dy + dz * dz;
    let dist_atten = smooth_distance_attenuation(dist_sq, light.pos_radius[3]);
    if dist_atten <= 0.0 {
        return 0.0;
    }
    let Some(light_to_point_dir) = normalize_vec3([dx, dy, dz]) else {
        return dist_atten;
    };
    dist_atten * spot_cone_attenuation(light, light_to_point_dir)
}

#[inline]
fn vec3_is_finite(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn color_is_valid(c: [f32; 3]) -> bool {
    c[0].is_finite()
        && c[1].is_finite()
        && c[2].is_finite()
        && c[0] >= 0.0
        && c[1] >= 0.0
        && c[2] >= 0.0
}

#[inline]
fn normalize_vec3(v: [f32; 3]) -> Option<[f32; 3]> {
    if !vec3_is_finite(v) {
        return None;
    }
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= MIN_LIGHT_DIRECTION_LEN_SQ {
        return None;
    }
    let inv_len = len_sq.sqrt().recip();
    let out = [v[0] * inv_len, v[1] * inv_len, v[2] * inv_len];
    if vec3_is_finite(out) { Some(out) } else { None }
}
