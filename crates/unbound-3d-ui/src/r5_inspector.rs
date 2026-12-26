use core::fmt;

use unbound_3d_core::RenderQualityTier;

use crate::viewport_3d_debug_panel::{DEBUG_INSPECTOR_MAX_OPTIONS, DebugBufferOption};

pub const R5_PRESET_SCHEMA_VERSION: u32 = 1;
pub const R5_MIN_INTENSITY_SCALE: f32 = 0.0;
pub const R5_MAX_INTENSITY_SCALE: f32 = 2.0;
pub const R5_DEFAULT_INTENSITY_SCALE: f32 = 1.0;
pub const R5_MIN_RESOLUTION_SCALE: f32 = 0.25;
pub const R5_MAX_RESOLUTION_SCALE: f32 = 1.0;
pub const R5_DEFAULT_RESOLUTION_SCALE: f32 = 1.0;

#[inline]
fn normalize_zero(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

#[inline]
fn sanitize_clamped(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        normalize_zero(value.clamp(min, max))
    } else {
        normalize_zero(fallback)
    }
}

#[inline]
fn sanitize_non_negative(value: f32) -> f32 {
    if value.is_finite() && value > 0.0 {
        normalize_zero(value)
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum R5FeatureId {
    Ddgi,
    Ssgi,
    VolumetricFog,
    VolumetricCloud,
    Decals,
    SkyAtmosphere,
    GpuParticles,
}

impl R5FeatureId {
    pub const ALL: [Self; 7] = [
        Self::Ddgi,
        Self::Ssgi,
        Self::VolumetricFog,
        Self::VolumetricCloud,
        Self::Decals,
        Self::SkyAtmosphere,
        Self::GpuParticles,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Ddgi => 0,
            Self::Ssgi => 1,
            Self::VolumetricFog => 2,
            Self::VolumetricCloud => 3,
            Self::Decals => 4,
            Self::SkyAtmosphere => 5,
            Self::GpuParticles => 6,
        }
    }

    #[must_use]
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Ddgi => "ddgi",
            Self::Ssgi => "ssgi",
            Self::VolumetricFog => "volumetric_fog",
            Self::VolumetricCloud => "volumetric_cloud",
            Self::Decals => "decals",
            Self::SkyAtmosphere => "sky_atmosphere",
            Self::GpuParticles => "gpu_particles",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "ddgi" => Some(Self::Ddgi),
            "ssgi" => Some(Self::Ssgi),
            "volumetric_fog" => Some(Self::VolumetricFog),
            "volumetric_cloud" => Some(Self::VolumetricCloud),
            "decals" => Some(Self::Decals),
            "sky_atmosphere" => Some(Self::SkyAtmosphere),
            "gpu_particles" => Some(Self::GpuParticles),
            _ => None,
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Ddgi => "DDGI",
            Self::Ssgi => "SSGI",
            Self::VolumetricFog => "Volumetric Fog",
            Self::VolumetricCloud => "Volumetric Cloud",
            Self::Decals => "Clustered Decals",
            Self::SkyAtmosphere => "Sky Atmosphere",
            Self::GpuParticles => "GPU Particles",
        }
    }

    #[must_use]
    pub const fn canonical_pass_name(self) -> &'static str {
        match self {
            Self::Ddgi => "ddgi_c0_update",
            Self::Ssgi => "ssgi_composite",
            Self::VolumetricFog => "volumetric_fog_integrate",
            Self::VolumetricCloud => "volumetric_cloud_trace",
            Self::Decals => "decal_cluster_cull",
            Self::SkyAtmosphere => "sky_atmosphere",
            Self::GpuParticles => "vfx_render",
        }
    }

    #[must_use]
    pub const fn canonical_canvas_name(self) -> &'static str {
        match self {
            Self::Ddgi => "ddgi_irradiance",
            Self::Ssgi => "diffuse_gi_fused",
            Self::VolumetricFog => "volumetric_fog_scatter",
            Self::VolumetricCloud => "volumetric_cloud_history",
            Self::Decals => "decal_cluster_grid",
            Self::SkyAtmosphere => "sky_atmosphere_hdr",
            Self::GpuParticles => "vfx_particles_hdr",
        }
    }

    #[must_use]
    pub const fn primary_diagnostic_view(self) -> R5DiagnosticViewId {
        match self {
            Self::Ddgi => R5DiagnosticViewId::DdgiIrradianceAtlas,
            Self::Ssgi => R5DiagnosticViewId::SsgiFusedDiffuseGi,
            Self::VolumetricFog => R5DiagnosticViewId::VolumetricFogScatter,
            Self::VolumetricCloud => R5DiagnosticViewId::VolumetricCloudHistory,
            Self::Decals => R5DiagnosticViewId::DecalClusterHeatmap,
            Self::SkyAtmosphere => R5DiagnosticViewId::SkyAtmosphereRadiance,
            Self::GpuParticles => R5DiagnosticViewId::GpuParticlesOverdraw,
        }
    }

    #[must_use]
    pub const fn diagnostic_views(self) -> &'static [R5DiagnosticViewId] {
        match self {
            Self::Ddgi => &[
                R5DiagnosticViewId::DdgiIrradianceAtlas,
                R5DiagnosticViewId::DdgiVisibilityAtlas,
            ],
            Self::Ssgi => &[
                R5DiagnosticViewId::SsgiRawTrace,
                R5DiagnosticViewId::SsgiFusedDiffuseGi,
            ],
            Self::VolumetricFog => &[
                R5DiagnosticViewId::VolumetricFogScatter,
                R5DiagnosticViewId::VolumetricFogComposite,
            ],
            Self::VolumetricCloud => &[R5DiagnosticViewId::VolumetricCloudHistory],
            Self::Decals => &[R5DiagnosticViewId::DecalClusterHeatmap],
            Self::SkyAtmosphere => &[R5DiagnosticViewId::SkyAtmosphereRadiance],
            Self::GpuParticles => &[R5DiagnosticViewId::GpuParticlesOverdraw],
        }
    }

    #[must_use]
    pub const fn baseline_vram_mb(self, quality: R5QualityLevel) -> f32 {
        match (self, quality) {
            (_, R5QualityLevel::Off) => 0.0,
            (Self::Ddgi, R5QualityLevel::Low) => 4.0,
            (Self::Ddgi, R5QualityLevel::Medium) => 8.0,
            (Self::Ddgi, R5QualityLevel::High) => 16.0,
            (Self::Ddgi, R5QualityLevel::Ultra) => 24.0,
            (Self::Ssgi, R5QualityLevel::Low) => 4.0,
            (Self::Ssgi, R5QualityLevel::Medium) => 6.0,
            (Self::Ssgi, R5QualityLevel::High) => 9.0,
            (Self::Ssgi, R5QualityLevel::Ultra) => 12.0,
            (Self::VolumetricFog, R5QualityLevel::Low) => 4.0,
            (Self::VolumetricFog, R5QualityLevel::Medium) => 8.0,
            (Self::VolumetricFog, R5QualityLevel::High) => 14.0,
            (Self::VolumetricFog, R5QualityLevel::Ultra) => 20.0,
            (Self::VolumetricCloud, R5QualityLevel::Low) => 3.0,
            (Self::VolumetricCloud, R5QualityLevel::Medium) => 6.0,
            (Self::VolumetricCloud, R5QualityLevel::High) => 10.0,
            (Self::VolumetricCloud, R5QualityLevel::Ultra) => 16.0,
            (Self::Decals, R5QualityLevel::Low) => 1.0,
            (Self::Decals, R5QualityLevel::Medium) => 2.0,
            (Self::Decals, R5QualityLevel::High) => 4.0,
            (Self::Decals, R5QualityLevel::Ultra) => 6.0,
            (Self::SkyAtmosphere, R5QualityLevel::Low) => 1.0,
            (Self::SkyAtmosphere, R5QualityLevel::Medium) => 2.0,
            (Self::SkyAtmosphere, R5QualityLevel::High) => 3.0,
            (Self::SkyAtmosphere, R5QualityLevel::Ultra) => 4.0,
            (Self::GpuParticles, R5QualityLevel::Low) => 2.0,
            (Self::GpuParticles, R5QualityLevel::Medium) => 4.0,
            (Self::GpuParticles, R5QualityLevel::High) => 8.0,
            (Self::GpuParticles, R5QualityLevel::Ultra) => 16.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum R5QualityLevel {
    Off,
    Low,
    #[default]
    Medium,
    High,
    Ultra,
}

impl R5QualityLevel {
    pub const ALL: [Self; 5] = [Self::Off, Self::Low, Self::Medium, Self::High, Self::Ultra];

    #[must_use]
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Ultra => "ultra",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "off" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "ultra" => Some(Self::Ultra),
            _ => None,
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::High => "High",
            Self::Ultra => "Ultra",
        }
    }

    #[must_use]
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    #[must_use]
    pub const fn from_render_quality_tier(tier: RenderQualityTier) -> Self {
        match tier {
            RenderQualityTier::Preview => Self::Low,
            RenderQualityTier::Studio => Self::High,
            RenderQualityTier::Ultra => Self::Ultra,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum R5DiagnosticViewId {
    DdgiIrradianceAtlas,
    DdgiVisibilityAtlas,
    SsgiRawTrace,
    SsgiFusedDiffuseGi,
    VolumetricFogScatter,
    VolumetricFogComposite,
    VolumetricCloudHistory,
    DecalClusterHeatmap,
    SkyAtmosphereRadiance,
    GpuParticlesOverdraw,
}

impl R5DiagnosticViewId {
    pub const ALL: [Self; 10] = [
        Self::DdgiIrradianceAtlas,
        Self::DdgiVisibilityAtlas,
        Self::SsgiRawTrace,
        Self::SsgiFusedDiffuseGi,
        Self::VolumetricFogScatter,
        Self::VolumetricFogComposite,
        Self::VolumetricCloudHistory,
        Self::DecalClusterHeatmap,
        Self::SkyAtmosphereRadiance,
        Self::GpuParticlesOverdraw,
    ];

    #[must_use]
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::DdgiIrradianceAtlas => "ddgi_irradiance_atlas",
            Self::DdgiVisibilityAtlas => "ddgi_visibility_atlas",
            Self::SsgiRawTrace => "ssgi_raw_trace",
            Self::SsgiFusedDiffuseGi => "ssgi_fused_diffuse_gi",
            Self::VolumetricFogScatter => "volumetric_fog_scatter",
            Self::VolumetricFogComposite => "volumetric_fog_composite",
            Self::VolumetricCloudHistory => "volumetric_cloud_history",
            Self::DecalClusterHeatmap => "decal_cluster_heatmap",
            Self::SkyAtmosphereRadiance => "sky_atmosphere_radiance",
            Self::GpuParticlesOverdraw => "gpu_particles_overdraw",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "ddgi_irradiance_atlas" => Some(Self::DdgiIrradianceAtlas),
            "ddgi_visibility_atlas" => Some(Self::DdgiVisibilityAtlas),
            "ssgi_raw_trace" => Some(Self::SsgiRawTrace),
            "ssgi_fused_diffuse_gi" => Some(Self::SsgiFusedDiffuseGi),
            "volumetric_fog_scatter" => Some(Self::VolumetricFogScatter),
            "volumetric_fog_composite" => Some(Self::VolumetricFogComposite),
            "volumetric_cloud_history" => Some(Self::VolumetricCloudHistory),
            "decal_cluster_heatmap" => Some(Self::DecalClusterHeatmap),
            "sky_atmosphere_radiance" => Some(Self::SkyAtmosphereRadiance),
            "gpu_particles_overdraw" => Some(Self::GpuParticlesOverdraw),
            _ => None,
        }
    }

    #[must_use]
    pub const fn feature(self) -> R5FeatureId {
        match self {
            Self::DdgiIrradianceAtlas | Self::DdgiVisibilityAtlas => R5FeatureId::Ddgi,
            Self::SsgiRawTrace | Self::SsgiFusedDiffuseGi => R5FeatureId::Ssgi,
            Self::VolumetricFogScatter | Self::VolumetricFogComposite => R5FeatureId::VolumetricFog,
            Self::VolumetricCloudHistory => R5FeatureId::VolumetricCloud,
            Self::DecalClusterHeatmap => R5FeatureId::Decals,
            Self::SkyAtmosphereRadiance => R5FeatureId::SkyAtmosphere,
            Self::GpuParticlesOverdraw => R5FeatureId::GpuParticles,
        }
    }

    #[must_use]
    pub const fn metadata(self) -> R5DiagnosticViewMetadata {
        match self {
            Self::DdgiIrradianceAtlas => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::Ddgi,
                id: "ddgi_c0_update::ddgi_irradiance::0",
                label: "DDGI Irradiance Atlas",
                pass_name: "ddgi_c0_update",
                canvas_name: "ddgi_irradiance",
                remap_label: "HDR False Color",
                array_layers: 1,
            },
            Self::DdgiVisibilityAtlas => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::Ddgi,
                id: "ddgi_c0_update::ddgi_visibility::0",
                label: "DDGI Visibility Atlas",
                pass_name: "ddgi_c0_update",
                canvas_name: "ddgi_visibility",
                remap_label: "Linear Depth",
                array_layers: 1,
            },
            Self::SsgiRawTrace => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::Ssgi,
                id: "ssgi_trace::ssgi_raw::0",
                label: "SSGI Raw Trace",
                pass_name: "ssgi_trace",
                canvas_name: "ssgi_raw",
                remap_label: "HDR False Color",
                array_layers: 1,
            },
            Self::SsgiFusedDiffuseGi => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::Ssgi,
                id: "ssgi_composite::diffuse_gi_fused::0",
                label: "SSGI Fused Diffuse GI",
                pass_name: "ssgi_composite",
                canvas_name: "diffuse_gi_fused",
                remap_label: "HDR False Color",
                array_layers: 1,
            },
            Self::VolumetricFogScatter => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::VolumetricFog,
                id: "volumetric_fog_integrate::volumetric_fog_scatter::0",
                label: "Volumetric Fog Scatter",
                pass_name: "volumetric_fog_integrate",
                canvas_name: "volumetric_fog_scatter",
                remap_label: "HDR False Color",
                array_layers: 1,
            },
            Self::VolumetricFogComposite => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::VolumetricFog,
                id: "volumetric_fog_composite::scene_hdr_volumetric_fog::0",
                label: "Volumetric Fog Composite",
                pass_name: "volumetric_fog_composite",
                canvas_name: "scene_hdr_volumetric_fog",
                remap_label: "RGB",
                array_layers: 1,
            },
            Self::VolumetricCloudHistory => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::VolumetricCloud,
                id: "volumetric_cloud_trace::volumetric_cloud_history::0",
                label: "Volumetric Cloud History",
                pass_name: "volumetric_cloud_trace",
                canvas_name: "volumetric_cloud_history",
                remap_label: "RGB",
                array_layers: 1,
            },
            Self::DecalClusterHeatmap => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::Decals,
                id: "decal_cluster_cull::decal_cluster_grid::0",
                label: "Decal Cluster Heatmap",
                pass_name: "decal_cluster_cull",
                canvas_name: "decal_cluster_grid",
                remap_label: "HDR False Color",
                array_layers: 1,
            },
            Self::SkyAtmosphereRadiance => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::SkyAtmosphere,
                id: "sky_atmosphere::sky_atmosphere_hdr::0",
                label: "Sky Atmosphere Radiance",
                pass_name: "sky_atmosphere",
                canvas_name: "sky_atmosphere_hdr",
                remap_label: "HDR False Color",
                array_layers: 1,
            },
            Self::GpuParticlesOverdraw => R5DiagnosticViewMetadata {
                view: self,
                feature: R5FeatureId::GpuParticles,
                id: "vfx_render::vfx_particles_hdr::0",
                label: "GPU Particles Overdraw",
                pass_name: "vfx_render",
                canvas_name: "vfx_particles_hdr",
                remap_label: "Alpha",
                array_layers: 1,
            },
        }
    }

    #[must_use]
    pub fn to_debug_buffer_option(self, inspectable: bool) -> DebugBufferOption {
        self.metadata().to_debug_buffer_option(inspectable)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct R5DiagnosticViewMetadata {
    pub view: R5DiagnosticViewId,
    pub feature: R5FeatureId,
    pub id: &'static str,
    pub label: &'static str,
    pub pass_name: &'static str,
    pub canvas_name: &'static str,
    pub remap_label: &'static str,
    pub array_layers: u32,
}

impl R5DiagnosticViewMetadata {
    #[must_use]
    pub fn to_debug_buffer_option(&self, inspectable: bool) -> DebugBufferOption {
        DebugBufferOption {
            id: self.id.to_owned(),
            label: self.label.to_owned(),
            pass_name: Some(self.pass_name.to_owned()),
            canvas_name: Some(self.canvas_name.to_owned()),
            remap_label: self.remap_label.to_owned(),
            array_layer: 0,
            array_layers: self.array_layers,
            inspectable,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum R5FeatureDiagnosticStatus {
    #[default]
    Disabled,
    Active,
    Fallback,
    Unavailable,
}

impl R5FeatureDiagnosticStatus {
    #[must_use]
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Active => "active",
            Self::Fallback => "fallback",
            Self::Unavailable => "unavailable",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "disabled" => Some(Self::Disabled),
            "active" => Some(Self::Active),
            "fallback" => Some(Self::Fallback),
            "unavailable" => Some(Self::Unavailable),
            _ => None,
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Disabled => "Disabled",
            Self::Active => "Active",
            Self::Fallback => "Fallback",
            Self::Unavailable => "Unavailable",
        }
    }

    #[must_use]
    pub const fn is_inspectable(self) -> bool {
        matches!(self, Self::Active | Self::Fallback)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct R5FeatureToggleState {
    pub enabled: bool,
    pub quality: R5QualityLevel,
    pub intensity_scale: f32,
    pub resolution_scale: f32,
}

impl Default for R5FeatureToggleState {
    fn default() -> Self {
        Self {
            enabled: false,
            quality: R5QualityLevel::Off,
            intensity_scale: R5_DEFAULT_INTENSITY_SCALE,
            resolution_scale: R5_DEFAULT_RESOLUTION_SCALE,
        }
    }
}

impl R5FeatureToggleState {
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            quality: R5QualityLevel::Off,
            intensity_scale: R5_DEFAULT_INTENSITY_SCALE,
            resolution_scale: R5_DEFAULT_RESOLUTION_SCALE,
        }
    }

    #[must_use]
    pub const fn new(
        enabled: bool,
        quality: R5QualityLevel,
        intensity_scale: f32,
        resolution_scale: f32,
    ) -> Self {
        Self {
            enabled,
            quality,
            intensity_scale,
            resolution_scale,
        }
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        let quality_consistent = !self.enabled || self.quality.is_enabled();
        quality_consistent
            && self.intensity_scale.is_finite()
            && (R5_MIN_INTENSITY_SCALE..=R5_MAX_INTENSITY_SCALE).contains(&self.intensity_scale)
            && self.resolution_scale.is_finite()
            && (R5_MIN_RESOLUTION_SCALE..=R5_MAX_RESOLUTION_SCALE).contains(&self.resolution_scale)
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        let enabled = self.enabled && self.quality.is_enabled();
        let quality = self.quality;
        Self {
            enabled,
            quality,
            intensity_scale: sanitize_clamped(
                self.intensity_scale,
                R5_MIN_INTENSITY_SCALE,
                R5_MAX_INTENSITY_SCALE,
                R5_DEFAULT_INTENSITY_SCALE,
            ),
            resolution_scale: sanitize_clamped(
                self.resolution_scale,
                R5_MIN_RESOLUTION_SCALE,
                R5_MAX_RESOLUTION_SCALE,
                R5_DEFAULT_RESOLUTION_SCALE,
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum R5InspectorPresetId {
    Performance,
    Balanced,
    StudioLookdev,
    CinematicUltra,
    AtmosphereShowcase,
    GiDiagnostics,
}

impl R5InspectorPresetId {
    pub const ALL: [Self; 6] = [
        Self::Performance,
        Self::Balanced,
        Self::StudioLookdev,
        Self::CinematicUltra,
        Self::AtmosphereShowcase,
        Self::GiDiagnostics,
    ];

    #[must_use]
    pub const fn as_key(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::StudioLookdev => "studio_lookdev",
            Self::CinematicUltra => "cinematic_ultra",
            Self::AtmosphereShowcase => "atmosphere_showcase",
            Self::GiDiagnostics => "gi_diagnostics",
        }
    }

    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        match key {
            "performance" => Some(Self::Performance),
            "balanced" => Some(Self::Balanced),
            "studio_lookdev" => Some(Self::StudioLookdev),
            "cinematic_ultra" => Some(Self::CinematicUltra),
            "atmosphere_showcase" => Some(Self::AtmosphereShowcase),
            "gi_diagnostics" => Some(Self::GiDiagnostics),
            _ => None,
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Performance => "Performance",
            Self::Balanced => "Balanced",
            Self::StudioLookdev => "Studio Lookdev",
            Self::CinematicUltra => "Cinematic Ultra",
            Self::AtmosphereShowcase => "Atmosphere Showcase",
            Self::GiDiagnostics => "GI Diagnostics",
        }
    }

    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            Self::Performance => "Lightweight sky, decals, and particles for high frame rate.",
            Self::Balanced => "Medium-quality GI, fog, decals, sky, and GPU particles.",
            Self::StudioLookdev => "High-precision DDGI and SSGI lighting for asset inspection.",
            Self::CinematicUltra => {
                "All volumetric, atmospheric, GI, decal, and VFX passes at ultra quality."
            }
            Self::AtmosphereShowcase => {
                "High-detail sky atmosphere, volumetric fog, and volumetric clouds."
            }
            Self::GiDiagnostics => {
                "Focused DDGI and SSGI setup paired with fused GI buffer inspection."
            }
        }
    }

    #[must_use]
    pub const fn recommended_diagnostic_view(self) -> Option<R5DiagnosticViewId> {
        match self {
            Self::Performance | Self::Balanced | Self::StudioLookdev | Self::CinematicUltra => None,
            Self::AtmosphereShowcase => Some(R5DiagnosticViewId::VolumetricFogScatter),
            Self::GiDiagnostics => Some(R5DiagnosticViewId::SsgiFusedDiffuseGi),
        }
    }

    #[must_use]
    pub const fn build_settings(self) -> R5InspectorSettings {
        match self {
            Self::Performance => R5InspectorSettings {
                preset: Some(self),
                ddgi: R5FeatureToggleState::disabled(),
                ssgi: R5FeatureToggleState::disabled(),
                volumetric_fog: R5FeatureToggleState::disabled(),
                volumetric_cloud: R5FeatureToggleState::disabled(),
                decals: R5FeatureToggleState::new(true, R5QualityLevel::Low, 1.0, 1.0),
                sky_atmosphere: R5FeatureToggleState::new(true, R5QualityLevel::Low, 1.0, 1.0),
                gpu_particles: R5FeatureToggleState::new(true, R5QualityLevel::Low, 1.0, 0.75),
                active_diagnostic_view: None,
            },
            Self::Balanced => R5InspectorSettings {
                preset: Some(self),
                ddgi: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 0.75),
                ssgi: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 0.5),
                volumetric_fog: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 0.75),
                volumetric_cloud: R5FeatureToggleState::disabled(),
                decals: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 1.0),
                sky_atmosphere: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 1.0),
                gpu_particles: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 1.0),
                active_diagnostic_view: None,
            },
            Self::StudioLookdev => R5InspectorSettings {
                preset: Some(self),
                ddgi: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.0, 1.0),
                ssgi: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.0, 0.75),
                volumetric_fog: R5FeatureToggleState::disabled(),
                volumetric_cloud: R5FeatureToggleState::disabled(),
                decals: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.0, 1.0),
                sky_atmosphere: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.0, 1.0),
                gpu_particles: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 1.0),
                active_diagnostic_view: None,
            },
            Self::CinematicUltra => R5InspectorSettings {
                preset: Some(self),
                ddgi: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                ssgi: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                volumetric_fog: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                volumetric_cloud: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                decals: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                sky_atmosphere: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                gpu_particles: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                active_diagnostic_view: None,
            },
            Self::AtmosphereShowcase => R5InspectorSettings {
                preset: Some(self),
                ddgi: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 0.75),
                ssgi: R5FeatureToggleState::disabled(),
                volumetric_fog: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.15, 0.75),
                volumetric_cloud: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.1, 0.75),
                decals: R5FeatureToggleState::new(true, R5QualityLevel::Low, 1.0, 1.0),
                sky_atmosphere: R5FeatureToggleState::new(true, R5QualityLevel::Ultra, 1.0, 1.0),
                gpu_particles: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 1.0),
                active_diagnostic_view: Some(R5DiagnosticViewId::VolumetricFogScatter),
            },
            Self::GiDiagnostics => R5InspectorSettings {
                preset: Some(self),
                ddgi: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.0, 1.0),
                ssgi: R5FeatureToggleState::new(true, R5QualityLevel::High, 1.0, 0.75),
                volumetric_fog: R5FeatureToggleState::disabled(),
                volumetric_cloud: R5FeatureToggleState::disabled(),
                decals: R5FeatureToggleState::disabled(),
                sky_atmosphere: R5FeatureToggleState::new(true, R5QualityLevel::Medium, 1.0, 1.0),
                gpu_particles: R5FeatureToggleState::disabled(),
                active_diagnostic_view: Some(R5DiagnosticViewId::SsgiFusedDiffuseGi),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct R5InspectorSettings {
    pub preset: Option<R5InspectorPresetId>,
    pub ddgi: R5FeatureToggleState,
    pub ssgi: R5FeatureToggleState,
    pub volumetric_fog: R5FeatureToggleState,
    pub volumetric_cloud: R5FeatureToggleState,
    pub decals: R5FeatureToggleState,
    pub sky_atmosphere: R5FeatureToggleState,
    pub gpu_particles: R5FeatureToggleState,
    pub active_diagnostic_view: Option<R5DiagnosticViewId>,
}

impl Default for R5InspectorSettings {
    fn default() -> Self {
        R5InspectorPresetId::Balanced.build_settings()
    }
}

impl R5InspectorSettings {
    #[must_use]
    pub const fn from_preset(preset: R5InspectorPresetId) -> Self {
        preset.build_settings()
    }

    #[must_use]
    pub const fn from_render_quality_tier(tier: RenderQualityTier) -> Self {
        match tier {
            RenderQualityTier::Preview => Self::from_preset(R5InspectorPresetId::Performance),
            RenderQualityTier::Studio => Self::from_preset(R5InspectorPresetId::StudioLookdev),
            RenderQualityTier::Ultra => Self::from_preset(R5InspectorPresetId::CinematicUltra),
        }
    }

    #[must_use]
    pub const fn feature_state(&self, feature: R5FeatureId) -> R5FeatureToggleState {
        match feature {
            R5FeatureId::Ddgi => self.ddgi,
            R5FeatureId::Ssgi => self.ssgi,
            R5FeatureId::VolumetricFog => self.volumetric_fog,
            R5FeatureId::VolumetricCloud => self.volumetric_cloud,
            R5FeatureId::Decals => self.decals,
            R5FeatureId::SkyAtmosphere => self.sky_atmosphere,
            R5FeatureId::GpuParticles => self.gpu_particles,
        }
    }

    pub fn set_feature_state(&mut self, feature: R5FeatureId, state: R5FeatureToggleState) {
        let sanitized = state.sanitized();
        match feature {
            R5FeatureId::Ddgi => self.ddgi = sanitized,
            R5FeatureId::Ssgi => self.ssgi = sanitized,
            R5FeatureId::VolumetricFog => self.volumetric_fog = sanitized,
            R5FeatureId::VolumetricCloud => self.volumetric_cloud = sanitized,
            R5FeatureId::Decals => self.decals = sanitized,
            R5FeatureId::SkyAtmosphere => self.sky_atmosphere = sanitized,
            R5FeatureId::GpuParticles => self.gpu_particles = sanitized,
        }
        self.preset = None;
    }

    pub fn set_feature_enabled(&mut self, feature: R5FeatureId, enabled: bool) {
        let mut current = self.feature_state(feature);
        current.enabled = enabled;
        if enabled && !current.quality.is_enabled() {
            current.quality = R5QualityLevel::Medium;
        }
        self.set_feature_state(feature, current);
    }

    pub fn set_feature_quality(&mut self, feature: R5FeatureId, quality: R5QualityLevel) {
        let mut current = self.feature_state(feature);
        current.quality = quality;
        current.enabled = quality.is_enabled();
        self.set_feature_state(feature, current);
    }

    #[must_use]
    pub fn is_valid(&self) -> bool {
        R5FeatureId::ALL
            .iter()
            .all(|feature| self.feature_state(*feature).is_valid())
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            preset: self.preset,
            ddgi: self.ddgi.sanitized(),
            ssgi: self.ssgi.sanitized(),
            volumetric_fog: self.volumetric_fog.sanitized(),
            volumetric_cloud: self.volumetric_cloud.sanitized(),
            decals: self.decals.sanitized(),
            sky_atmosphere: self.sky_atmosphere.sanitized(),
            gpu_particles: self.gpu_particles.sanitized(),
            active_diagnostic_view: self.active_diagnostic_view,
        }
    }

    #[must_use]
    pub fn to_preset_text(&self) -> String {
        let clean = self.sanitized();
        let mut lines = Vec::with_capacity(R5FeatureId::ALL.len() + 3);
        lines.push(format!("schema_version={R5_PRESET_SCHEMA_VERSION}"));
        lines.push(format!(
            "preset={}",
            clean.preset.map_or("custom", R5InspectorPresetId::as_key)
        ));
        lines.push(format!(
            "active_view={}",
            clean
                .active_diagnostic_view
                .map_or("none", R5DiagnosticViewId::as_key)
        ));
        for feature in R5FeatureId::ALL {
            let state = clean.feature_state(feature);
            lines.push(format!(
                "{}={},{},{:.4},{:.4}",
                feature.as_key(),
                if state.enabled { "on" } else { "off" },
                state.quality.as_key(),
                state.intensity_scale,
                state.resolution_scale,
            ));
        }
        lines.join("\n")
    }

    pub fn from_preset_text(input: &str) -> Result<Self, R5PresetParseError> {
        let mut settings = Self {
            preset: None,
            active_diagnostic_view: None,
            ..Self::default()
        };
        let mut saw_version = false;

        for (idx, raw_line) in input.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(R5PresetParseError::InvalidFormat { line: idx + 1 });
            };
            let key = key.trim();
            let value = value.trim();

            match key {
                "schema_version" => {
                    let parsed =
                        value
                            .parse::<u32>()
                            .map_err(|_| R5PresetParseError::InvalidValue {
                                key: key.to_owned(),
                                value: value.to_owned(),
                            })?;
                    if parsed != R5_PRESET_SCHEMA_VERSION {
                        return Err(R5PresetParseError::UnsupportedVersion {
                            found: parsed,
                            expected: R5_PRESET_SCHEMA_VERSION,
                        });
                    }
                    saw_version = true;
                }
                "preset" => {
                    if value == "custom" {
                        settings.preset = None;
                    } else if let Some(preset) = R5InspectorPresetId::from_key(value) {
                        settings.preset = Some(preset);
                    } else {
                        return Err(R5PresetParseError::InvalidValue {
                            key: key.to_owned(),
                            value: value.to_owned(),
                        });
                    }
                }
                "active_view" => {
                    if value == "none" {
                        settings.active_diagnostic_view = None;
                    } else if let Some(view) = R5DiagnosticViewId::from_key(value) {
                        settings.active_diagnostic_view = Some(view);
                    } else {
                        return Err(R5PresetParseError::InvalidValue {
                            key: key.to_owned(),
                            value: value.to_owned(),
                        });
                    }
                }
                _ => {
                    let Some(feature) = R5FeatureId::from_key(key) else {
                        return Err(R5PresetParseError::UnknownKey {
                            key: key.to_owned(),
                        });
                    };
                    let state = parse_feature_toggle_value(key, value)?;
                    match feature {
                        R5FeatureId::Ddgi => settings.ddgi = state,
                        R5FeatureId::Ssgi => settings.ssgi = state,
                        R5FeatureId::VolumetricFog => settings.volumetric_fog = state,
                        R5FeatureId::VolumetricCloud => settings.volumetric_cloud = state,
                        R5FeatureId::Decals => settings.decals = state,
                        R5FeatureId::SkyAtmosphere => settings.sky_atmosphere = state,
                        R5FeatureId::GpuParticles => settings.gpu_particles = state,
                    }
                }
            }
        }

        if !saw_version {
            return Err(R5PresetParseError::MissingVersion);
        }

        Ok(settings)
    }
}

fn parse_feature_toggle_value(
    key: &str,
    value: &str,
) -> Result<R5FeatureToggleState, R5PresetParseError> {
    let mut parts = value.split(',');
    let enabled_raw = parts
        .next()
        .ok_or_else(|| R5PresetParseError::InvalidValue {
            key: key.to_owned(),
            value: value.to_owned(),
        })?;
    let quality_raw = parts
        .next()
        .ok_or_else(|| R5PresetParseError::InvalidValue {
            key: key.to_owned(),
            value: value.to_owned(),
        })?;
    let intensity_raw = parts
        .next()
        .ok_or_else(|| R5PresetParseError::InvalidValue {
            key: key.to_owned(),
            value: value.to_owned(),
        })?;
    let resolution_raw = parts
        .next()
        .ok_or_else(|| R5PresetParseError::InvalidValue {
            key: key.to_owned(),
            value: value.to_owned(),
        })?;
    if parts.next().is_some() {
        return Err(R5PresetParseError::InvalidValue {
            key: key.to_owned(),
            value: value.to_owned(),
        });
    }

    let enabled = match enabled_raw.trim() {
        "on" => true,
        "off" => false,
        _ => {
            return Err(R5PresetParseError::InvalidValue {
                key: key.to_owned(),
                value: value.to_owned(),
            });
        }
    };
    let quality = R5QualityLevel::from_key(quality_raw.trim()).ok_or_else(|| {
        R5PresetParseError::InvalidValue {
            key: key.to_owned(),
            value: value.to_owned(),
        }
    })?;
    let intensity_scale =
        intensity_raw
            .trim()
            .parse::<f32>()
            .map_err(|_| R5PresetParseError::InvalidValue {
                key: key.to_owned(),
                value: value.to_owned(),
            })?;
    let resolution_scale =
        resolution_raw
            .trim()
            .parse::<f32>()
            .map_err(|_| R5PresetParseError::InvalidValue {
                key: key.to_owned(),
                value: value.to_owned(),
            })?;

    let state = R5FeatureToggleState::new(enabled, quality, intensity_scale, resolution_scale);
    if !state.is_valid() {
        return Err(R5PresetParseError::OutOfBounds {
            key: key.to_owned(),
            value: value.to_owned(),
        });
    }

    Ok(state.sanitized())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum R5PresetParseError {
    MissingVersion,
    UnsupportedVersion { found: u32, expected: u32 },
    InvalidFormat { line: usize },
    UnknownKey { key: String },
    InvalidValue { key: String, value: String },
    OutOfBounds { key: String, value: String },
}

impl fmt::Display for R5PresetParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingVersion => write!(f, "missing schema_version field"),
            Self::UnsupportedVersion { found, expected } => {
                write!(
                    f,
                    "unsupported preset schema_version {found}, expected {expected}"
                )
            }
            Self::InvalidFormat { line } => write!(f, "invalid key=value syntax on line {line}"),
            Self::UnknownKey { key } => write!(f, "unknown preset key '{key}'"),
            Self::InvalidValue { key, value } => {
                write!(f, "invalid value '{value}' for preset key '{key}'")
            }
            Self::OutOfBounds { key, value } => {
                write!(f, "out-of-bounds value '{value}' for preset key '{key}'")
            }
        }
    }
}

impl std::error::Error for R5PresetParseError {}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct R5FeatureDiagnosticEntry {
    pub feature: R5FeatureId,
    pub enabled: bool,
    pub quality: R5QualityLevel,
    pub status: R5FeatureDiagnosticStatus,
    pub gpu_time_ms: f32,
    pub estimated_vram_mb: f32,
    pub primary_view: R5DiagnosticViewId,
}

impl R5FeatureDiagnosticEntry {
    #[must_use]
    pub fn from_feature_state(feature: R5FeatureId, state: R5FeatureToggleState) -> Self {
        let clean = state.sanitized();
        let active_quality = if clean.enabled {
            clean.quality
        } else {
            R5QualityLevel::Off
        };
        let status = if clean.enabled {
            R5FeatureDiagnosticStatus::Active
        } else {
            R5FeatureDiagnosticStatus::Disabled
        };
        let estimated_vram_mb =
            normalize_zero(feature.baseline_vram_mb(active_quality) * clean.resolution_scale);
        Self {
            feature,
            enabled: clean.enabled,
            quality: clean.quality,
            status,
            gpu_time_ms: 0.0,
            estimated_vram_mb,
            primary_view: feature.primary_diagnostic_view(),
        }
    }

    #[must_use]
    pub fn with_runtime_telemetry(
        mut self,
        status: R5FeatureDiagnosticStatus,
        gpu_time_ms: f32,
        estimated_vram_mb: f32,
    ) -> Self {
        self.status = status;
        self.gpu_time_ms = sanitize_non_negative(gpu_time_ms);
        self.estimated_vram_mb = sanitize_non_negative(estimated_vram_mb);
        self
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        Self {
            feature: self.feature,
            enabled: self.enabled && self.quality.is_enabled(),
            quality: self.quality,
            status: self.status,
            gpu_time_ms: sanitize_non_negative(self.gpu_time_ms),
            estimated_vram_mb: sanitize_non_negative(self.estimated_vram_mb),
            primary_view: self.feature.primary_diagnostic_view(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct R5DiagnosticSnapshot {
    pub active_preset: Option<R5InspectorPresetId>,
    pub active_view: Option<R5DiagnosticViewId>,
    pub entries: [R5FeatureDiagnosticEntry; 7],
}

impl Default for R5DiagnosticSnapshot {
    fn default() -> Self {
        Self::from_settings(&R5InspectorSettings::default())
    }
}

impl R5DiagnosticSnapshot {
    #[must_use]
    pub fn from_settings(settings: &R5InspectorSettings) -> Self {
        let clean = settings.sanitized();
        let entries = [
            R5FeatureDiagnosticEntry::from_feature_state(R5FeatureId::Ddgi, clean.ddgi),
            R5FeatureDiagnosticEntry::from_feature_state(R5FeatureId::Ssgi, clean.ssgi),
            R5FeatureDiagnosticEntry::from_feature_state(
                R5FeatureId::VolumetricFog,
                clean.volumetric_fog,
            ),
            R5FeatureDiagnosticEntry::from_feature_state(
                R5FeatureId::VolumetricCloud,
                clean.volumetric_cloud,
            ),
            R5FeatureDiagnosticEntry::from_feature_state(R5FeatureId::Decals, clean.decals),
            R5FeatureDiagnosticEntry::from_feature_state(
                R5FeatureId::SkyAtmosphere,
                clean.sky_atmosphere,
            ),
            R5FeatureDiagnosticEntry::from_feature_state(
                R5FeatureId::GpuParticles,
                clean.gpu_particles,
            ),
        ];
        Self {
            active_preset: clean.preset,
            active_view: clean.active_diagnostic_view,
            entries,
        }
    }

    #[must_use]
    pub const fn entry(&self, feature: R5FeatureId) -> &R5FeatureDiagnosticEntry {
        &self.entries[feature.index()]
    }

    pub fn entry_mut(&mut self, feature: R5FeatureId) -> &mut R5FeatureDiagnosticEntry {
        &mut self.entries[feature.index()]
    }

    #[must_use]
    pub fn enabled_feature_count(&self) -> usize {
        self.entries.iter().filter(|entry| entry.enabled).count()
    }

    #[must_use]
    pub fn total_gpu_time_ms(&self) -> f32 {
        normalize_zero(
            self.entries
                .iter()
                .map(|entry| sanitize_non_negative(entry.gpu_time_ms))
                .sum(),
        )
    }

    #[must_use]
    pub fn total_estimated_vram_mb(&self) -> f32 {
        normalize_zero(
            self.entries
                .iter()
                .map(|entry| sanitize_non_negative(entry.estimated_vram_mb))
                .sum(),
        )
    }

    #[must_use]
    pub fn is_view_inspectable(&self, view: R5DiagnosticViewId) -> bool {
        let entry = self.entry(view.feature());
        entry.enabled && entry.status.is_inspectable()
    }

    #[must_use]
    pub fn build_debug_buffer_options(&self) -> Vec<DebugBufferOption> {
        let mut options = Vec::with_capacity(
            (R5DiagnosticViewId::ALL.len() + 1).min(DEBUG_INSPECTOR_MAX_OPTIONS),
        );
        options.push(DebugBufferOption::beauty());
        for view in R5DiagnosticViewId::ALL {
            if options.len() >= DEBUG_INSPECTOR_MAX_OPTIONS {
                break;
            }
            options.push(view.to_debug_buffer_option(self.is_view_inspectable(view)));
        }
        options
    }

    #[must_use]
    pub fn find_view_for_buffer_option(option: &DebugBufferOption) -> Option<R5DiagnosticViewId> {
        if option.is_beauty() {
            return None;
        }
        for view in R5DiagnosticViewId::ALL {
            let meta = view.metadata();
            if option.id == meta.id {
                return Some(view);
            }
            if option.pass_name.as_deref() == Some(meta.pass_name)
                && option.canvas_name.as_deref() == Some(meta.canvas_name)
            {
                return Some(view);
            }
        }
        None
    }

    #[must_use]
    pub fn sanitized(mut self) -> Self {
        for entry in &mut self.entries {
            *entry = entry.sanitized();
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use unbound_3d_core::RenderQualityTier;

    use super::{
        R5_MAX_INTENSITY_SCALE, R5_MAX_RESOLUTION_SCALE, R5_MIN_INTENSITY_SCALE,
        R5_MIN_RESOLUTION_SCALE, R5DiagnosticSnapshot, R5DiagnosticViewId,
        R5FeatureDiagnosticStatus, R5FeatureId, R5FeatureToggleState, R5InspectorPresetId,
        R5InspectorSettings, R5PresetParseError, R5QualityLevel,
    };
    use crate::viewport_3d_debug_panel::{DebugBufferOption, Viewport3DDebugInspectorPanel};

    #[test]
    fn all_r5_presets_are_valid_complete_and_roundtrip_preset_text() {
        let mut preset_keys = HashSet::new();
        for preset in R5InspectorPresetId::ALL {
            assert!(
                preset_keys.insert(preset.as_key()),
                "duplicate preset key {}",
                preset.as_key()
            );
            assert!(!preset.display_name().is_empty());
            assert!(!preset.summary().is_empty());
            assert_eq!(R5InspectorPresetId::from_key(preset.as_key()), Some(preset));

            let settings = R5InspectorSettings::from_preset(preset);
            assert!(settings.is_valid(), "preset {preset:?} must be valid");
            assert_eq!(settings.sanitized(), settings);
            assert_eq!(settings.preset, Some(preset));
            assert_eq!(
                settings.active_diagnostic_view,
                preset.recommended_diagnostic_view()
            );

            let encoded = settings.to_preset_text();
            let decoded =
                R5InspectorSettings::from_preset_text(&encoded).expect("preset text roundtrip");
            assert_eq!(decoded, settings);
        }

        let ultra = R5InspectorSettings::from_preset(R5InspectorPresetId::CinematicUltra);
        for feature in R5FeatureId::ALL {
            let state = ultra.feature_state(feature);
            assert!(state.enabled, "CinematicUltra must enable {feature:?}");
            assert_eq!(state.quality, R5QualityLevel::Ultra);
        }

        assert_eq!(
            R5InspectorSettings::from_render_quality_tier(RenderQualityTier::Preview),
            R5InspectorSettings::from_preset(R5InspectorPresetId::Performance)
        );
        assert_eq!(
            R5InspectorSettings::from_render_quality_tier(RenderQualityTier::Studio),
            R5InspectorSettings::from_preset(R5InspectorPresetId::StudioLookdev)
        );
        assert_eq!(
            R5InspectorSettings::from_render_quality_tier(RenderQualityTier::Ultra),
            R5InspectorSettings::from_preset(R5InspectorPresetId::CinematicUltra)
        );
    }

    #[test]
    fn feature_toggle_and_settings_sanitize_extreme_bounds() {
        let dirty = R5FeatureToggleState::new(true, R5QualityLevel::Off, f32::NAN, -5.0);
        assert!(!dirty.is_valid());
        let clean = dirty.sanitized();
        assert!(clean.is_valid());
        assert!(!clean.enabled);
        assert_eq!(clean.quality, R5QualityLevel::Off);
        assert_eq!(clean.intensity_scale, 1.0);
        assert_eq!(clean.resolution_scale, R5_MIN_RESOLUTION_SCALE);

        let high = R5FeatureToggleState::new(true, R5QualityLevel::High, 99.0, 4.5);
        assert!(!high.is_valid());
        let clean_high = high.sanitized();
        assert!(clean_high.is_valid());
        assert_eq!(clean_high.intensity_scale, R5_MAX_INTENSITY_SCALE);
        assert_eq!(clean_high.resolution_scale, R5_MAX_RESOLUTION_SCALE);

        let negative_zero = R5FeatureToggleState::new(false, R5QualityLevel::Low, -0.0, 0.5);
        let clean_zero = negative_zero.sanitized();
        assert_eq!(
            clean_zero.intensity_scale.to_bits(),
            R5_MIN_INTENSITY_SCALE.to_bits()
        );

        let mut settings = R5InspectorSettings::from_preset(R5InspectorPresetId::Performance);
        assert_eq!(settings.preset, Some(R5InspectorPresetId::Performance));
        settings.set_feature_enabled(R5FeatureId::Ddgi, true);
        assert_eq!(settings.preset, None);
        assert!(settings.ddgi.enabled);
        assert_eq!(settings.ddgi.quality, R5QualityLevel::Medium);

        settings.set_feature_quality(R5FeatureId::Ddgi, R5QualityLevel::Off);
        assert!(!settings.ddgi.enabled);
        assert_eq!(settings.ddgi.quality, R5QualityLevel::Off);
    }

    #[test]
    fn preset_text_parser_rejects_invalid_schema_keys_and_bounds() {
        assert_eq!(
            R5InspectorSettings::from_preset_text("preset=balanced"),
            Err(R5PresetParseError::MissingVersion)
        );
        assert_eq!(
            R5InspectorSettings::from_preset_text("schema_version=99"),
            Err(R5PresetParseError::UnsupportedVersion {
                found: 99,
                expected: 1,
            })
        );
        assert_eq!(
            R5InspectorSettings::from_preset_text("schema_version=1\nbad_line_without_equals"),
            Err(R5PresetParseError::InvalidFormat { line: 2 })
        );
        assert_eq!(
            R5InspectorSettings::from_preset_text("schema_version=1\nunknown_feature=on,high,1,1"),
            Err(R5PresetParseError::UnknownKey {
                key: "unknown_feature".to_owned(),
            })
        );
        assert!(matches!(
            R5InspectorSettings::from_preset_text("schema_version=1\nddgi=on,off,1.0,1.0"),
            Err(R5PresetParseError::OutOfBounds { .. })
        ));
        assert!(matches!(
            R5InspectorSettings::from_preset_text("schema_version=1\nssgi=on,high,3.5,1.0"),
            Err(R5PresetParseError::OutOfBounds { .. })
        ));
        assert!(matches!(
            R5InspectorSettings::from_preset_text("schema_version=1\nssgi=on,high,1.0,0.1"),
            Err(R5PresetParseError::OutOfBounds { .. })
        ));
        assert!(matches!(
            R5InspectorSettings::from_preset_text("schema_version=1\ndecals=maybe,high,1.0,1.0"),
            Err(R5PresetParseError::InvalidValue { .. })
        ));
    }

    #[test]
    fn diagnostic_views_cover_all_seven_r5_features_and_map_buffer_options() {
        let mut seen_view_ids = HashSet::new();
        let mut seen_option_ids = HashSet::new();
        let mut covered_features = HashSet::new();

        for view in R5DiagnosticViewId::ALL {
            assert!(
                seen_view_ids.insert(view.as_key()),
                "duplicate view key {}",
                view.as_key()
            );
            assert_eq!(R5DiagnosticViewId::from_key(view.as_key()), Some(view));

            let meta = view.metadata();
            assert_eq!(meta.view, view);
            assert_eq!(meta.feature, view.feature());
            assert!(
                seen_option_ids.insert(meta.id),
                "duplicate buffer option id {}",
                meta.id
            );
            assert!(!meta.label.is_empty());
            assert!(!meta.pass_name.is_empty());
            assert!(!meta.canvas_name.is_empty());
            assert!(!meta.remap_label.is_empty());
            covered_features.insert(meta.feature);

            let opt = view.to_debug_buffer_option(true);
            assert_eq!(
                R5DiagnosticSnapshot::find_view_for_buffer_option(&opt),
                Some(view)
            );

            let by_pass_canvas = DebugBufferOption {
                id: "custom-alias-id".to_owned(),
                ..opt
            };
            assert_eq!(
                R5DiagnosticSnapshot::find_view_for_buffer_option(&by_pass_canvas),
                Some(view)
            );
        }

        for feature in R5FeatureId::ALL {
            assert!(
                covered_features.contains(&feature),
                "missing diagnostic view coverage for {feature:?}"
            );
            assert!(
                feature
                    .diagnostic_views()
                    .contains(&feature.primary_diagnostic_view())
            );
            assert_eq!(R5FeatureId::from_key(feature.as_key()), Some(feature));
            assert!(!feature.canonical_pass_name().is_empty());
            assert!(!feature.canonical_canvas_name().is_empty());
        }

        assert_eq!(
            R5DiagnosticSnapshot::find_view_for_buffer_option(&DebugBufferOption::beauty()),
            None
        );
    }

    #[test]
    fn diagnostic_snapshot_binds_to_debug_inspector_panel_and_aggregates_telemetry() {
        let settings = R5InspectorSettings::from_preset(R5InspectorPresetId::GiDiagnostics);
        let mut snapshot = R5DiagnosticSnapshot::from_settings(&settings);

        assert_eq!(snapshot.enabled_feature_count(), 3);
        assert!(snapshot.is_view_inspectable(R5DiagnosticViewId::DdgiIrradianceAtlas));
        assert!(snapshot.is_view_inspectable(R5DiagnosticViewId::SsgiFusedDiffuseGi));
        assert!(!snapshot.is_view_inspectable(R5DiagnosticViewId::VolumetricFogScatter));
        assert!(!snapshot.is_view_inspectable(R5DiagnosticViewId::GpuParticlesOverdraw));

        *snapshot.entry_mut(R5FeatureId::Ddgi) = snapshot
            .entry(R5FeatureId::Ddgi)
            .with_runtime_telemetry(R5FeatureDiagnosticStatus::Active, 1.25, 16.0);
        *snapshot.entry_mut(R5FeatureId::Ssgi) = snapshot
            .entry(R5FeatureId::Ssgi)
            .with_runtime_telemetry(R5FeatureDiagnosticStatus::Fallback, 0.75, 6.75);
        *snapshot.entry_mut(R5FeatureId::SkyAtmosphere) = snapshot
            .entry(R5FeatureId::SkyAtmosphere)
            .with_runtime_telemetry(R5FeatureDiagnosticStatus::Unavailable, f32::NAN, -2.0);

        assert!(!snapshot.is_view_inspectable(R5DiagnosticViewId::SkyAtmosphereRadiance));
        assert!((snapshot.total_gpu_time_ms() - 2.0).abs() < 1e-6);
        assert!((snapshot.total_estimated_vram_mb() - 22.75).abs() < 1e-6);

        let options = snapshot.build_debug_buffer_options();
        assert_eq!(options.len(), R5DiagnosticViewId::ALL.len() + 1);
        assert!(options[0].is_beauty());

        let panel = Viewport3DDebugInspectorPanel::new().with_r5_diagnostic_snapshot(&snapshot);
        assert_eq!(
            panel.buffer_options.len(),
            R5DiagnosticViewId::ALL.len() + 1
        );
        let selected = panel.selected_buffer().expect("selected buffer");
        assert_eq!(
            R5DiagnosticSnapshot::find_view_for_buffer_option(selected),
            Some(R5DiagnosticViewId::SsgiFusedDiffuseGi)
        );
    }
}
