use serde::{Deserialize, Serialize};

use crate::geometry::canonicalize_f32;
use crate::render_layer::RenderLayerMask;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RenderQualityTier {
    Preview,
    #[default]
    Studio,
    Ultra,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShadowSettings {
    pub enabled: bool,
    pub resolution: u32,
    pub pcf_radius: f32,
    pub depth_bias: f32,
}

impl RenderQualityTier {
    #[must_use]
    pub const fn shadow_settings(self) -> ShadowSettings {
        match self {
            Self::Preview => ShadowSettings {
                enabled: true,
                resolution: 1024,
                pcf_radius: 1.25,
                depth_bias: 0.0008,
            },
            Self::Studio => ShadowSettings {
                enabled: true,
                resolution: 2048,
                pcf_radius: 1.5,
                depth_bias: 0.0006,
            },
            Self::Ultra => ShadowSettings {
                enabled: true,
                resolution: 4096,
                pcf_radius: 2.0,
                depth_bias: 0.0005,
            },
        }
    }

    #[must_use]
    pub const fn msaa_samples(self) -> u32 {
        match self {
            Self::Preview => 1,
            Self::Studio | Self::Ultra => 4,
        }
    }

    #[must_use]
    pub const fn render_scale(self) -> f32 {
        match self {
            Self::Preview => 0.75,
            Self::Studio | Self::Ultra => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DebugShadingMode {
    #[default]
    SolidLit,
    Wireframe,
    Normals,
    PointCloud,
    Faceted,
    SolidWithWireframe,
    UvChecker,
    Tangent,
    VertexColor,
    Depth,
    Overdraw,
    MatCap,
}

impl DebugShadingMode {
    pub const ALL: [Self; 12] = [
        Self::SolidLit,
        Self::Wireframe,
        Self::Normals,
        Self::PointCloud,
        Self::Faceted,
        Self::SolidWithWireframe,
        Self::UvChecker,
        Self::Tangent,
        Self::VertexColor,
        Self::Depth,
        Self::Overdraw,
        Self::MatCap,
    ];

    #[must_use]
    pub const fn shader_mode_id(self) -> u32 {
        match self {
            Self::SolidLit => 0,
            Self::Wireframe => 1,
            Self::Normals => 2,
            Self::PointCloud => 3,
            Self::Faceted => 4,
            Self::SolidWithWireframe => 5,
            Self::UvChecker => 6,
            Self::Tangent => 7,
            Self::VertexColor => 8,
            Self::Depth => 9,
            Self::Overdraw => 10,
            Self::MatCap => 11,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CullMode {
    None,
    Front,
    #[default]
    Back,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum FrontFace {
    #[default]
    CounterClockwise,
    Clockwise,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EnvironmentSource {
    ProceduralStudio {
        intensity: f32,
        rotation_rad: f32,
    },
    ExternalCubemap {
        cubemap_id: u32,
        intensity: f32,
        rotation_rad: f32,
    },
}

impl Default for EnvironmentSource {
    fn default() -> Self {
        Self::ProceduralStudio {
            intensity: 1.0,
            rotation_rad: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightingConfig {
    pub key_light_direction: [f32; 3],
    pub key_light_color: [f32; 3],
    pub key_light_intensity: f32,
    pub environment: EnvironmentSource,
    pub exposure: f32,
}

impl Default for LightingConfig {
    fn default() -> Self {
        Self {
            key_light_direction: [0.55, 0.78, 0.55],
            key_light_color: [1.0, 0.99, 0.97],
            key_light_intensity: 2.2,
            environment: EnvironmentSource::default(),
            exposure: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CameraProjection {
    Perspective { fov_y_rad: f32 },
    Orthographic { half_height: f32 },
}

impl Default for CameraProjection {
    fn default() -> Self {
        Self::Perspective {
            fov_y_rad: core::f32::consts::FRAC_PI_4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraState {
    pub position: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub near: f32,
    pub far: f32,
    pub projection: CameraProjection,
}

impl Default for CameraState {
    fn default() -> Self {
        Self {
            position: [0.0, 1.5, 4.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            near: 0.05,
            far: 1000.0,
            projection: CameraProjection::default(),
        }
    }
}

impl CameraState {
    #[must_use]
    pub fn forward(&self) -> [f32; 3] {
        let dx = self.target[0] - self.position[0];
        let dy = self.target[1] - self.position[1];
        let dz = self.target[2] - self.position[2];
        let len_sq = dx * dx + dy * dy + dz * dz;
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return [0.0, 0.0, -1.0];
        }
        let inv = len_sq.sqrt().recip();
        [dx * inv, dy * inv, dz * inv]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GtaoConfig {
    pub enabled: bool,
    pub layer_mask: RenderLayerMask,
    pub half_res: bool,
    pub radius: f32,
    pub slice_count: u32,
    pub steps_per_slice: u32,
    pub falloff: f32,
    pub intensity: f32,
    pub bilateral_blur_enabled: bool,
}

impl Default for GtaoConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            layer_mask: RenderLayerMask::ALL,
            half_res: true,
            radius: 0.5,
            slice_count: 3,
            steps_per_slice: 3,
            falloff: 0.6,
            intensity: 1.0,
            bilateral_blur_enabled: true,
        }
    }
}

impl GtaoConfig {
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.radius.is_finite()
            && (0.05..=10.0).contains(&self.radius)
            && (1..=8).contains(&self.slice_count)
            && (1..=8).contains(&self.steps_per_slice)
            && self.falloff.is_finite()
            && (0.05..=1.0).contains(&self.falloff)
            && self.intensity.is_finite()
            && (0.0..=4.0).contains(&self.intensity)
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        Self {
            enabled: self.enabled,
            layer_mask: self.layer_mask,
            half_res: self.half_res,
            radius: sanitize_clamped(self.radius, 0.05, 10.0, defaults.radius),
            slice_count: self.slice_count.clamp(1, 8),
            steps_per_slice: self.steps_per_slice.clamp(1, 8),
            falloff: sanitize_clamped(self.falloff, 0.05, 1.0, defaults.falloff),
            intensity: sanitize_clamped(self.intensity, 0.0, 4.0, defaults.intensity),
            bilateral_blur_enabled: self.bilateral_blur_enabled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HeightFogConfig {
    pub enabled: bool,
    pub fog_color: [f32; 3],
    pub density: f32,
    pub height_falloff: f32,
    pub base_height: f32,
    pub start_distance: f32,
    pub max_opacity: f32,
    pub inscattering_color: [f32; 3],
    pub inscattering_exponent: f32,
    pub sky_horizon_blend: f32,
    pub layer_mask: RenderLayerMask,
}

impl Default for HeightFogConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            fog_color: [0.65, 0.75, 0.88],
            density: 0.02,
            height_falloff: 0.15,
            base_height: 0.0,
            start_distance: 5.0,
            max_opacity: 1.0,
            inscattering_color: [1.0, 0.92, 0.8],
            inscattering_exponent: 8.0,
            sky_horizon_blend: 0.5,
            layer_mask: RenderLayerMask::ALL,
        }
    }
}

impl HeightFogConfig {
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.fog_color.iter().all(|c| c.is_finite() && *c >= 0.0)
            && self.density.is_finite()
            && (0.0..=10.0).contains(&self.density)
            && self.height_falloff.is_finite()
            && (0.0..=10.0).contains(&self.height_falloff)
            && self.base_height.is_finite()
            && self.start_distance.is_finite()
            && self.start_distance >= 0.0
            && self.max_opacity.is_finite()
            && (0.0..=1.0).contains(&self.max_opacity)
            && self
                .inscattering_color
                .iter()
                .all(|c| c.is_finite() && *c >= 0.0)
            && self.inscattering_exponent.is_finite()
            && (1.0..=64.0).contains(&self.inscattering_exponent)
            && self.sky_horizon_blend.is_finite()
            && (0.0..=1.0).contains(&self.sky_horizon_blend)
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        Self {
            enabled: self.enabled,
            fog_color: sanitize_rgb_non_negative(self.fog_color, defaults.fog_color),
            density: sanitize_clamped(self.density, 0.0, 10.0, defaults.density),
            height_falloff: sanitize_clamped(
                self.height_falloff,
                0.0,
                10.0,
                defaults.height_falloff,
            ),
            base_height: sanitize_finite(self.base_height, defaults.base_height),
            start_distance: sanitize_non_negative(self.start_distance, defaults.start_distance),
            max_opacity: sanitize_clamped(self.max_opacity, 0.0, 1.0, defaults.max_opacity),
            inscattering_color: sanitize_rgb_non_negative(
                self.inscattering_color,
                defaults.inscattering_color,
            ),
            inscattering_exponent: sanitize_clamped(
                self.inscattering_exponent,
                1.0,
                64.0,
                defaults.inscattering_exponent,
            ),
            sky_horizon_blend: sanitize_clamped(
                self.sky_horizon_blend,
                0.0,
                1.0,
                defaults.sky_horizon_blend,
            ),
            layer_mask: self.layer_mask,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AntiAliasingMode {
    #[default]
    #[serde(alias = "None")]
    Off,
    Fxaa,
    Smaa,
    Taa,
}

impl AntiAliasingMode {
    pub const NONE: Self = Self::Off;

    #[inline]
    #[must_use]
    pub const fn is_taa(self) -> bool {
        matches!(self, Self::Taa)
    }

    #[inline]
    #[must_use]
    pub const fn uses_ldr_post_aa(self) -> bool {
        matches!(self, Self::Fxaa | Self::Smaa)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AntiAliasingConfig {
    pub mode: AntiAliasingMode,
    pub fxaa_subpixel_quality: f32,
    pub smaa_edge_threshold: f32,
}

impl Default for AntiAliasingConfig {
    fn default() -> Self {
        Self {
            mode: AntiAliasingMode::Off,
            fxaa_subpixel_quality: 0.75,
            smaa_edge_threshold: 0.1,
        }
    }
}

impl AntiAliasingConfig {
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        !matches!(self.mode, AntiAliasingMode::Off)
    }

    #[inline]
    #[must_use]
    pub const fn uses_taa(&self) -> bool {
        self.mode.is_taa()
    }

    #[inline]
    #[must_use]
    pub const fn uses_ldr_post_aa(&self) -> bool {
        self.mode.uses_ldr_post_aa()
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.fxaa_subpixel_quality.is_finite()
            && (0.0..=1.0).contains(&self.fxaa_subpixel_quality)
            && self.smaa_edge_threshold.is_finite()
            && (0.01..=0.5).contains(&self.smaa_edge_threshold)
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        let defaults = Self::default();
        Self {
            mode: self.mode,
            fxaa_subpixel_quality: sanitize_clamped(
                self.fxaa_subpixel_quality,
                0.0,
                1.0,
                defaults.fxaa_subpixel_quality,
            ),
            smaa_edge_threshold: sanitize_clamped(
                self.smaa_edge_threshold,
                0.01,
                0.5,
                defaults.smaa_edge_threshold,
            ),
        }
    }
}

#[inline]
fn sanitize_clamped(v: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v.clamp(min, max))
    } else {
        canonicalize_f32(fallback)
    }
}

#[inline]
fn sanitize_non_negative(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v.max(0.0))
    } else {
        canonicalize_f32(fallback)
    }
}

#[inline]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        canonicalize_f32(v)
    } else {
        canonicalize_f32(fallback)
    }
}

#[inline]
fn sanitize_rgb_non_negative(rgb: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    [
        sanitize_non_negative(rgb[0], fallback[0]),
        sanitize_non_negative(rgb[1], fallback[1]),
        sanitize_non_negative(rgb[2], fallback[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::{AntiAliasingConfig, AntiAliasingMode, GtaoConfig, HeightFogConfig};
    use crate::render_layer::RenderLayerMask;

    #[test]
    fn gtao_config_sanitizes_extremes_and_deserializes_with_defaults() {
        let default_cfg = GtaoConfig::default();
        assert!(default_cfg.is_valid());
        assert!(!default_cfg.enabled);
        assert_eq!(default_cfg.layer_mask, RenderLayerMask::ALL);

        let dirty = GtaoConfig {
            enabled: true,
            layer_mask: RenderLayerMask::layer(2),
            half_res: false,
            radius: f32::NAN,
            slice_count: 0,
            steps_per_slice: 99,
            falloff: -0.5,
            intensity: f32::INFINITY,
            bilateral_blur_enabled: true,
        };
        assert!(!dirty.is_valid());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        assert_eq!(clean.radius, default_cfg.radius);
        assert_eq!(clean.slice_count, 1);
        assert_eq!(clean.steps_per_slice, 8);
        assert_eq!(clean.falloff, 0.05);
        assert_eq!(clean.intensity, default_cfg.intensity);
        assert_eq!(clean.sanitized(), clean);

        let partial: GtaoConfig =
            serde_json::from_str(r#"{"enabled":true}"#).expect("partial json");
        assert!(partial.enabled);
        assert_eq!(partial.radius, default_cfg.radius);
        assert_eq!(partial.slice_count, default_cfg.slice_count);
    }

    #[test]
    fn height_fog_config_sanitizes_extremes_and_deserializes_with_defaults() {
        let default_cfg = HeightFogConfig::default();
        assert!(default_cfg.is_valid());
        assert!(!default_cfg.enabled);

        let dirty = HeightFogConfig {
            enabled: true,
            fog_color: [-1.0, f32::NAN, -0.0],
            density: 100.0,
            height_falloff: f32::NEG_INFINITY,
            base_height: f32::INFINITY,
            start_distance: -5.0,
            max_opacity: 2.0,
            inscattering_color: [f32::NAN, -0.2, 1.5],
            inscattering_exponent: 0.2,
            sky_horizon_blend: f32::NAN,
            layer_mask: RenderLayerMask::DEFAULT,
        };
        assert!(!dirty.is_valid());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        assert_eq!(clean.fog_color[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.fog_color[1], default_cfg.fog_color[1]);
        assert_eq!(clean.fog_color[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.density, 10.0);
        assert_eq!(clean.height_falloff, default_cfg.height_falloff);
        assert_eq!(clean.base_height, default_cfg.base_height);
        assert_eq!(clean.start_distance.to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.max_opacity, 1.0);
        assert_eq!(
            clean.inscattering_color[0],
            default_cfg.inscattering_color[0]
        );
        assert_eq!(clean.inscattering_color[1].to_bits(), 0.0_f32.to_bits());
        assert_eq!(clean.inscattering_color[2], 1.5);
        assert_eq!(clean.inscattering_exponent, 1.0);
        assert_eq!(clean.sky_horizon_blend, default_cfg.sky_horizon_blend);
        assert_eq!(clean.sanitized(), clean);

        let partial: HeightFogConfig =
            serde_json::from_str(r#"{"enabled":true,"density":0.05}"#).expect("partial json");
        assert!(partial.enabled);
        assert_eq!(partial.density, 0.05);
        assert_eq!(partial.fog_color, default_cfg.fog_color);
    }

    #[test]
    fn anti_aliasing_config_sanitizes_extremes_and_roundtrips_serde() {
        let default_cfg = AntiAliasingConfig::default();
        assert!(default_cfg.is_valid());
        assert!(!default_cfg.is_enabled());
        assert_eq!(default_cfg.mode, AntiAliasingMode::Off);

        let dirty = AntiAliasingConfig {
            mode: AntiAliasingMode::Smaa,
            fxaa_subpixel_quality: f32::NAN,
            smaa_edge_threshold: 0.0,
        };
        assert!(!dirty.is_valid());
        assert!(dirty.is_enabled());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        assert_eq!(
            clean.fxaa_subpixel_quality,
            default_cfg.fxaa_subpixel_quality
        );
        assert_eq!(clean.smaa_edge_threshold, 0.01);

        let json = serde_json::to_string(&clean).expect("serialize aa config");
        let decoded: AntiAliasingConfig =
            serde_json::from_str(&json).expect("deserialize aa config");
        assert_eq!(decoded, clean);

        let partial: AntiAliasingConfig =
            serde_json::from_str(r#"{"mode":"Fxaa"}"#).expect("partial aa json");
        assert_eq!(partial.mode, AntiAliasingMode::Fxaa);
        assert!(partial.uses_ldr_post_aa());
        assert!(!partial.uses_taa());
        assert_eq!(
            partial.fxaa_subpixel_quality,
            default_cfg.fxaa_subpixel_quality
        );

        let taa_cfg: AntiAliasingConfig =
            serde_json::from_str(r#"{"mode":"Taa"}"#).expect("taa aa json");
        assert_eq!(taa_cfg.mode, AntiAliasingMode::Taa);
        assert!(taa_cfg.is_enabled());
        assert!(taa_cfg.uses_taa());
        assert!(!taa_cfg.uses_ldr_post_aa());

        let none_alias: AntiAliasingConfig =
            serde_json::from_str(r#"{"mode":"None"}"#).expect("none alias aa json");
        assert_eq!(none_alias.mode, AntiAliasingMode::Off);
        assert_eq!(AntiAliasingMode::NONE, AntiAliasingMode::Off);
    }
}
