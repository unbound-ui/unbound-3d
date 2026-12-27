use core::mem::{offset_of, size_of};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CameraState, CullMode, FrontFace};
use unbound_3d_render::math::{camera_view_proj, dot3, normalize3, viewport_aspect};
use unbound_3d_render::vk_helpers::{
    GpuImage, ImageDesc, cmd_transition_image, create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessSamplerDesc, BindlessSamplerHandle, BindlessStorageImage2dHandle,
    BindlessTexture3dHandle, BindlessTextureHandle, BlendFactor, BlendOp, BlendState,
    CAMERA_HISTORY_VALID, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId,
    CanvasLifetime, CanvasUsage, ColorAttachmentDesc, ColorWriteMask, ComputePipelineDesc,
    DepthState, DeviceContext, DispatchComputeCommand, DrawCommand, DrawPrimitive,
    GraphicsPipelineDesc, HistoryResetReason, ImageBarrierDesc, LoadOp, PassBufferAccess,
    PassBufferBinding, PassCommand, PassDesc, PassKind, PassQueueHint, PassResourceAccess,
    PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError, RenderResult,
    ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilState, StoreOp,
    StrategyFramePlan, VertexInputLayout, VulkanBindlessPool,
};

use crate::ibl_bake::EnvironmentConstants;
use crate::passes::shaders_spv::FULLSCREEN_UV_VERT_SPV;
use crate::passes::sky_atmosphere::{SkyAtmosphereConfig, SkyAtmosphereCouplingParams};
use crate::passes::volumetric_cloud_spv::{
    VOLUMETRIC_CLOUD_COMPOSITE_FRAG_SPV, VOLUMETRIC_CLOUD_NOISE_COMP_SPV,
    VOLUMETRIC_CLOUD_SHADOW_COMP_SPV, VOLUMETRIC_CLOUD_TRACE_COMP_SPV,
};

pub const VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE: [u32; 3] = [4, 4, 4];
pub const VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE: [u32; 3] = [8, 8, 1];
pub const VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE: [u32; 3] = [8, 8, 1];

pub const DEFAULT_CLOUD_SHADOW_RESOLUTION: u32 = 256;
pub const DEFAULT_CLOUD_SHADOW_EXTENT_M: f32 = 40_000.0;
pub const DEFAULT_CLOUD_SHADOW_EDGE_FADE: f32 = 0.15;
pub const DEFAULT_CLOUD_SHADOW_STRENGTH: f32 = 1.0;
pub const DEFAULT_CLOUD_SHADOW_MIN_TRANSMITTANCE: f32 = 0.15;
pub const DEFAULT_CLOUD_SHADOW_MARCH_STEPS: u32 = 8;
pub const MIN_CLOUD_SHADOW_SUN_ELEVATION: f32 = 0.08;
pub const VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE: u32 = u32::MAX;
pub const VOLUMETRIC_CLOUD_SHADOW_BINDING_FLAG_ENABLED: u32 = 1 << 0;
pub const ENVIRONMENT_FLAG_CLOUD_SHADOW: u32 = 1 << 16;

pub const CLOUD_SHAPE_NOISE_DIM: u32 = 64;
pub const CLOUD_DETAIL_NOISE_DIM: u32 = 32;
pub const CLOUD_WEATHER_MAP_DIM: u32 = 256;

pub const CLOUD_SHAPE_NOISE_BYTES: usize =
    (CLOUD_SHAPE_NOISE_DIM * CLOUD_SHAPE_NOISE_DIM * CLOUD_SHAPE_NOISE_DIM * 4) as usize;
pub const CLOUD_DETAIL_NOISE_BYTES: usize =
    (CLOUD_DETAIL_NOISE_DIM * CLOUD_DETAIL_NOISE_DIM * CLOUD_DETAIL_NOISE_DIM * 4) as usize;
pub const CLOUD_WEATHER_MAP_BYTES: usize =
    (CLOUD_WEATHER_MAP_DIM * CLOUD_WEATHER_MAP_DIM * 4) as usize;
pub const CLOUD_TOTAL_NOISE_BYTES: usize =
    CLOUD_SHAPE_NOISE_BYTES + CLOUD_DETAIL_NOISE_BYTES + CLOUD_WEATHER_MAP_BYTES;

pub const DEFAULT_PLANET_RADIUS_M: f32 = 6_360_000.0;
pub const DEFAULT_CLOUD_SHELL_MIN_M: f32 = 1_500.0;
pub const DEFAULT_CLOUD_SHELL_MAX_M: f32 = 4_000.0;
pub const DEFAULT_CLOUD_MAX_MARCH_DISTANCE_M: f32 = 60_000.0;
pub const DEFAULT_CLOUD_SKY_DEPTH_THRESHOLD: f32 = 1e-6;
pub const DEFAULT_CLOUD_BILATERAL_DEPTH_SIGMA: f32 = 0.05;

pub const BAYER_2X2_OFFSETS: [[u32; 2]; 4] = [[0, 0], [1, 1], [1, 0], [0, 1]];

pub const BAYER_4X4_OFFSETS: [[u32; 2]; 16] = [
    [0, 0],
    [2, 2],
    [2, 0],
    [0, 2],
    [1, 1],
    [3, 3],
    [3, 1],
    [1, 3],
    [1, 0],
    [3, 2],
    [3, 0],
    [1, 2],
    [0, 1],
    [2, 3],
    [2, 1],
    [0, 3],
];

const _: () = {
    assert!(CLOUD_SHAPE_NOISE_BYTES == 1_048_576);
    assert!(CLOUD_DETAIL_NOISE_BYTES == 131_072);
    assert!(CLOUD_WEATHER_MAP_BYTES == 262_144);
    assert!(CLOUD_TOTAL_NOISE_BYTES == 1_441_792);
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum VolumetricCloudQuality {
    LavapipeCi,
    Preview,
    #[default]
    Studio,
    Ultra,
}

impl VolumetricCloudQuality {
    #[inline]
    #[must_use]
    pub const fn scale_milli(self) -> u32 {
        match self {
            Self::LavapipeCi | Self::Preview => 250,
            Self::Studio | Self::Ultra => 500,
        }
    }

    #[inline]
    #[must_use]
    pub const fn canvas_extent(self) -> CanvasExtent {
        let scale = self.scale_milli();
        CanvasExtent::ViewportRelative {
            scale_x_milli: scale,
            scale_y_milli: scale,
        }
    }

    #[inline]
    #[must_use]
    pub const fn resolve_extent(self, viewport_width: u32, viewport_height: u32) -> (u32, u32) {
        self.canvas_extent()
            .resolve(viewport_width, viewport_height)
    }

    #[inline]
    #[must_use]
    pub const fn primary_steps(self) -> u32 {
        match self {
            Self::LavapipeCi => 16,
            Self::Preview => 24,
            Self::Studio => 48,
            Self::Ultra => 64,
        }
    }

    #[inline]
    #[must_use]
    pub const fn shadow_steps(self) -> u32 {
        match self {
            Self::LavapipeCi => 2,
            Self::Preview => 4,
            Self::Studio => 6,
            Self::Ultra => 8,
        }
    }

    #[inline]
    #[must_use]
    pub const fn bayer_dim(self) -> u32 {
        match self {
            Self::LavapipeCi => 1,
            Self::Preview => 4,
            Self::Studio | Self::Ultra => 2,
        }
    }

    #[inline]
    #[must_use]
    pub const fn detail_erosion_strength(self) -> f32 {
        match self {
            Self::LavapipeCi => 0.0,
            Self::Preview => 0.25,
            Self::Studio => 0.65,
            Self::Ultra => 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VolumetricCloudAtmosphereInput {
    pub sun_direction: [f32; 3],
    pub sun_intensity: f32,
    pub rayleigh_strength: f32,
    pub mie_strength: f32,
    pub mie_anisotropy: f32,
    pub zenith_tint: [f32; 3],
    pub horizon_tint: [f32; 3],
    pub sky_luminance_scale: f32,
}

impl Default for VolumetricCloudAtmosphereInput {
    fn default() -> Self {
        Self {
            sun_direction: normalize3([0.15, 0.92, -0.36], [0.0, 1.0, 0.0]),
            sun_intensity: 1.0,
            rayleigh_strength: 1.0,
            mie_strength: 0.35,
            mie_anisotropy: 0.76,
            zenith_tint: [1.0, 1.0, 1.0],
            horizon_tint: [1.0, 1.0, 1.0],
            sky_luminance_scale: 1.0,
        }
    }
}

impl VolumetricCloudAtmosphereInput {
    #[must_use]
    pub fn from_sky_config(cfg: &SkyAtmosphereConfig) -> Self {
        Self {
            sun_direction: cfg.normalized_sun_direction(),
            sun_intensity: cfg.sun_intensity,
            rayleigh_strength: cfg.rayleigh_strength,
            mie_strength: cfg.mie_strength,
            mie_anisotropy: cfg.mie_anisotropy,
            zenith_tint: cfg.zenith_tint,
            horizon_tint: cfg.horizon_tint,
            sky_luminance_scale: cfg.sky_luminance_scale,
        }
    }

    #[must_use]
    pub fn from_sky_coupling(coupling: &SkyAtmosphereCouplingParams) -> Self {
        let sun_dir = normalize3(coupling.sun_direction, [0.0, 1.0, 0.0]);
        let direct_luma = (coupling.sun_direct_radiance[0]
            + coupling.sun_direct_radiance[1]
            + coupling.sun_direct_radiance[2])
            / 3.0;
        let transmittance_luma = ((coupling.sun_transmittance[0]
            + coupling.sun_transmittance[1]
            + coupling.sun_transmittance[2])
            / 3.0)
            .max(1e-4);
        let scale = coupling.sky_luminance_scale.max(1e-4);
        let inferred_sun_intensity = if coupling.sun_above_horizon > 1e-4 {
            (direct_luma / (transmittance_luma * coupling.sun_above_horizon * scale)).max(0.0)
        } else {
            0.0
        };
        Self {
            sun_direction: sun_dir,
            sun_intensity: inferred_sun_intensity,
            rayleigh_strength: 1.0,
            mie_strength: 0.35,
            mie_anisotropy: coupling.mie_anisotropy.clamp(-0.95, 0.95),
            zenith_tint: [1.0, 1.0, 1.0],
            horizon_tint: [1.0, 1.0, 1.0],
            sky_luminance_scale: coupling.sky_luminance_scale.max(0.0),
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if !self.sun_direction.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud sun_direction must contain only finite values".to_owned(),
            ));
        }
        let len_sq = dot3(self.sun_direction, self.sun_direction);
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud sun_direction must be non-zero".to_owned(),
            ));
        }
        if !self.sun_intensity.is_finite() || self.sun_intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud sun_intensity ({}) must be finite and >= 0.0",
                self.sun_intensity
            )));
        }
        if !self.rayleigh_strength.is_finite() || self.rayleigh_strength < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud rayleigh_strength ({}) must be finite and >= 0.0",
                self.rayleigh_strength
            )));
        }
        if !self.mie_strength.is_finite() || self.mie_strength < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud mie_strength ({}) must be finite and >= 0.0",
                self.mie_strength
            )));
        }
        if !self.mie_anisotropy.is_finite() || !(-0.99..=0.99).contains(&self.mie_anisotropy) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud mie_anisotropy ({}) must be finite and within [-0.99, 0.99]",
                self.mie_anisotropy
            )));
        }
        if !self.zenith_tint.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud zenith_tint must be finite and non-negative".to_owned(),
            ));
        }
        if !self.horizon_tint.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud horizon_tint must be finite and non-negative".to_owned(),
            ));
        }
        if !self.sky_luminance_scale.is_finite() || self.sky_luminance_scale < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud sky_luminance_scale ({}) must be finite and >= 0.0",
                self.sky_luminance_scale
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumetricCloudConfig {
    pub enabled: bool,
    pub quality: VolumetricCloudQuality,
    pub planet_radius_m: f32,
    pub shell_min_altitude_m: f32,
    pub shell_max_altitude_m: f32,
    pub max_march_distance_m: f32,
    pub global_coverage: f32,
    pub global_density: f32,
    pub wind_velocity_mps: [f32; 3],
    pub history_blend_weight: f32,
    pub sky_depth_threshold: f32,
    pub bilateral_depth_sigma: f32,
    pub bayer_override: Option<u32>,
    pub trace_pass_name: String,
    pub composite_pass_name: String,
    pub history_canvas_name: String,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for VolumetricCloudConfig {
    fn default() -> Self {
        Self::studio()
    }
}

impl VolumetricCloudConfig {
    #[must_use]
    pub fn with_quality(quality: VolumetricCloudQuality) -> Self {
        Self {
            enabled: true,
            quality,
            planet_radius_m: DEFAULT_PLANET_RADIUS_M,
            shell_min_altitude_m: DEFAULT_CLOUD_SHELL_MIN_M,
            shell_max_altitude_m: DEFAULT_CLOUD_SHELL_MAX_M,
            max_march_distance_m: DEFAULT_CLOUD_MAX_MARCH_DISTANCE_M,
            global_coverage: 0.65,
            global_density: 0.75,
            wind_velocity_mps: [12.0, 0.0, 4.0],
            history_blend_weight: 0.85,
            sky_depth_threshold: DEFAULT_CLOUD_SKY_DEPTH_THRESHOLD,
            bilateral_depth_sigma: DEFAULT_CLOUD_BILATERAL_DEPTH_SIGMA,
            bayer_override: None,
            trace_pass_name: "volumetric_cloud_trace".to_owned(),
            composite_pass_name: "volumetric_cloud_composite".to_owned(),
            history_canvas_name: "volumetric_cloud_history".to_owned(),
            side_effect: false,
            capture_output: true,
        }
    }

    #[must_use]
    pub fn lavapipe_ci() -> Self {
        Self::with_quality(VolumetricCloudQuality::LavapipeCi)
    }

    #[must_use]
    pub fn preview() -> Self {
        Self::with_quality(VolumetricCloudQuality::Preview)
    }

    #[must_use]
    pub fn studio() -> Self {
        Self::with_quality(VolumetricCloudQuality::Studio)
    }

    #[must_use]
    pub fn ultra() -> Self {
        Self::with_quality(VolumetricCloudQuality::Ultra)
    }

    #[inline]
    #[must_use]
    pub const fn effective_bayer_dim(&self) -> u32 {
        match self.bayer_override {
            Some(dim) => dim,
            None => self.quality.bayer_dim(),
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.trace_pass_name.is_empty() || self.composite_pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud pass names must not be empty".to_owned(),
            ));
        }
        if self.history_canvas_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud history_canvas_name must not be empty".to_owned(),
            ));
        }
        if !self.planet_radius_m.is_finite() || self.planet_radius_m <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud planet_radius_m ({}) must be finite and > 0.0",
                self.planet_radius_m
            )));
        }
        if !self.shell_min_altitude_m.is_finite()
            || !self.shell_max_altitude_m.is_finite()
            || self.shell_min_altitude_m < 0.0
            || self.shell_min_altitude_m >= self.shell_max_altitude_m
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud shell altitude [{}, {}] must satisfy 0.0 <= min < max",
                self.shell_min_altitude_m, self.shell_max_altitude_m
            )));
        }
        if !self.max_march_distance_m.is_finite() || self.max_march_distance_m <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud max_march_distance_m ({}) must be finite and > 0.0",
                self.max_march_distance_m
            )));
        }
        if !self.global_coverage.is_finite() || !(0.0..=1.0).contains(&self.global_coverage) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud global_coverage ({}) must be in [0.0, 1.0]",
                self.global_coverage
            )));
        }
        if !self.global_density.is_finite() || self.global_density < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud global_density ({}) must be finite and >= 0.0",
                self.global_density
            )));
        }
        if !self.wind_velocity_mps.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud wind_velocity_mps must contain only finite values".to_owned(),
            ));
        }
        if !self.history_blend_weight.is_finite()
            || !(0.0..=1.0).contains(&self.history_blend_weight)
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud history_blend_weight ({}) must be in [0.0, 1.0]",
                self.history_blend_weight
            )));
        }
        if !self.sky_depth_threshold.is_finite() || self.sky_depth_threshold < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud sky_depth_threshold ({}) must be finite and >= 0.0",
                self.sky_depth_threshold
            )));
        }
        if !self.bilateral_depth_sigma.is_finite() || self.bilateral_depth_sigma <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud bilateral_depth_sigma ({}) must be finite and > 0.0",
                self.bilateral_depth_sigma
            )));
        }
        if let Some(dim) = self.bayer_override
            && !matches!(dim, 1 | 2 | 4)
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud bayer_override ({dim}) must be 1, 2, or 4"
            )));
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricCloudUniform {
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_pos_and_planet_r: [f32; 4],
    pub shell_and_march: [f32; 4],
    pub sun_dir_and_intensity: [f32; 4],
    pub atmosphere_scatter: [f32; 4],
    pub zenith_tint_and_cov: [f32; 4],
    pub horizon_tint_and_density: [f32; 4],
    pub wind_and_time: [f32; 4],
    pub flags: [u32; 4],
}

const _: () = {
    assert!(size_of::<VolumetricCloudUniform>() == 256);
    assert!(offset_of!(VolumetricCloudUniform, inv_view_proj) == 0);
    assert!(offset_of!(VolumetricCloudUniform, prev_view_proj) == 64);
    assert!(offset_of!(VolumetricCloudUniform, camera_pos_and_planet_r) == 128);
    assert!(offset_of!(VolumetricCloudUniform, shell_and_march) == 144);
    assert!(offset_of!(VolumetricCloudUniform, sun_dir_and_intensity) == 160);
    assert!(offset_of!(VolumetricCloudUniform, atmosphere_scatter) == 176);
    assert!(offset_of!(VolumetricCloudUniform, zenith_tint_and_cov) == 192);
    assert!(offset_of!(VolumetricCloudUniform, horizon_tint_and_density) == 208);
    assert!(offset_of!(VolumetricCloudUniform, wind_and_time) == 224);
    assert!(offset_of!(VolumetricCloudUniform, flags) == 240);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VolumetricCloudNoisePushConstants {
    pub rw_handle: u32,
    pub mode: u32,
    pub dim_x: u32,
    pub dim_y: u32,
    pub dim_z: u32,
    pub seed: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

const _: () = assert!(size_of::<VolumetricCloudNoisePushConstants>() == 32);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricCloudTracePushConstants {
    pub uniform_buf_handle: u32,
    pub shape_noise_handle: u32,
    pub detail_noise_handle: u32,
    pub weather_map_handle: u32,
    pub prev_history_handle: u32,
    pub out_history_handle: u32,
    pub depth_tex_handle: u32,
    pub repeat_sampler_handle: u32,
    pub clamp_sampler_handle: u32,
    pub cloud_width: u32,
    pub cloud_height: u32,
    pub frame_index: u32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub history_blend_weight: f32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<VolumetricCloudTracePushConstants>() == 64);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricCloudCompositePushConstants {
    pub cloud_inv_size: [f32; 2],
    pub sky_depth_threshold: f32,
    pub bilateral_depth_sigma: f32,
}

const _: () = assert!(size_of::<VolumetricCloudCompositePushConstants>() == 16);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumetricCloudNoiseHandles {
    pub shape_noise_3d: BindlessTexture3dHandle,
    pub detail_noise_3d: BindlessTexture3dHandle,
    pub weather_map_2d: BindlessTextureHandle,
    pub repeat_sampler: BindlessSamplerHandle,
    pub clamp_sampler: BindlessSamplerHandle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumetricCloudBindlessHandles {
    pub uniform_buffer: BindlessBufferHandle,
    pub noise: VolumetricCloudNoiseHandles,
    pub prev_history_tex: BindlessTextureHandle,
    pub out_history_rw: BindlessStorageImage2dHandle,
    pub depth_tex: BindlessTextureHandle,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumetricCloudFrameInput {
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_position: [f32; 3],
    pub near_plane: f32,
    pub far_plane: f32,
    pub elapsed_time_sec: f32,
    pub frame_index: u32,
    pub history_flags: u32,
    pub history_reset: HistoryResetReason,
    pub atmosphere: VolumetricCloudAtmosphereInput,
}

impl VolumetricCloudFrameInput {
    #[expect(
        clippy::too_many_arguments,
        reason = "explicit frame parameters avoid hidden global camera or history defaults"
    )]
    #[must_use]
    pub fn from_camera(
        camera: &CameraState,
        prev_view_proj: Option<[[f32; 4]; 4]>,
        viewport_width: u32,
        viewport_height: u32,
        elapsed_time_sec: f32,
        frame_index: u32,
        history_reset: HistoryResetReason,
        atmosphere: VolumetricCloudAtmosphereInput,
    ) -> Self {
        let aspect = viewport_aspect(viewport_width as f32, viewport_height as f32);
        let vp_arr = camera_view_proj(camera, aspect);
        let vp = Mat4::from_cols_array_2d(&vp_arr);
        let inv_vp = vp.inverse().to_cols_array_2d();
        let has_prev = prev_view_proj.is_some() && history_reset.is_empty();
        Self {
            inv_view_proj: inv_vp,
            prev_view_proj: prev_view_proj.unwrap_or(vp_arr),
            camera_position: camera.position,
            near_plane: camera.near.max(1e-4),
            far_plane: camera.far.max(camera.near + 1e-3),
            elapsed_time_sec,
            frame_index,
            history_flags: if has_prev { CAMERA_HISTORY_VALID } else { 0 },
            history_reset,
            atmosphere,
        }
    }

    #[inline]
    #[must_use]
    pub const fn should_force_full_frame(&self) -> bool {
        !self.history_reset.is_empty() || (self.history_flags & CAMERA_HISTORY_VALID) == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumetricCloudInputs {
    pub target_hdr: CanvasId,
    pub scene_depth: CanvasId,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumetricCloudShadowConfig {
    pub enabled: bool,
    pub resolution: u32,
    pub coverage_extent_m: f32,
    pub edge_fade_fraction: f32,
    pub shadow_strength: f32,
    pub min_transmittance: f32,
    pub march_steps: u32,
    pub shadow_pass_name: String,
    pub shadow_canvas_name: String,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for VolumetricCloudShadowConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            resolution: DEFAULT_CLOUD_SHADOW_RESOLUTION,
            coverage_extent_m: DEFAULT_CLOUD_SHADOW_EXTENT_M,
            edge_fade_fraction: DEFAULT_CLOUD_SHADOW_EDGE_FADE,
            shadow_strength: DEFAULT_CLOUD_SHADOW_STRENGTH,
            min_transmittance: DEFAULT_CLOUD_SHADOW_MIN_TRANSMITTANCE,
            march_steps: DEFAULT_CLOUD_SHADOW_MARCH_STEPS,
            shadow_pass_name: "volumetric_cloud_shadow".to_owned(),
            shadow_canvas_name: "volumetric_cloud_shadow_map".to_owned(),
            side_effect: false,
            capture_output: true,
        }
    }
}

impl VolumetricCloudShadowConfig {
    #[must_use]
    pub fn lavapipe_ci() -> Self {
        Self {
            resolution: 128,
            march_steps: 6,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.shadow_pass_name.is_empty() || self.shadow_canvas_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud_shadow pass and canvas names must not be empty".to_owned(),
            ));
        }
        if !(32..=2048).contains(&self.resolution) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud_shadow resolution ({}) must be in 32..=2048",
                self.resolution
            )));
        }
        if !self.coverage_extent_m.is_finite() || self.coverage_extent_m <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud_shadow coverage_extent_m ({}) must be finite and > 0.0",
                self.coverage_extent_m
            )));
        }
        if !self.edge_fade_fraction.is_finite()
            || self.edge_fade_fraction <= 0.0
            || self.edge_fade_fraction > 0.5
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud_shadow edge_fade_fraction ({}) must be in (0.0, 0.5]",
                self.edge_fade_fraction
            )));
        }
        if !self.shadow_strength.is_finite() || self.shadow_strength < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud_shadow shadow_strength ({}) must be finite and >= 0.0",
                self.shadow_strength
            )));
        }
        if !self.min_transmittance.is_finite() || !(0.0..=1.0).contains(&self.min_transmittance) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud_shadow min_transmittance ({}) must be in [0.0, 1.0]",
                self.min_transmittance
            )));
        }
        if !(2..=32).contains(&self.march_steps) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud_shadow march_steps ({}) must be in 2..=32",
                self.march_steps
            )));
        }
        Ok(())
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VolumetricCloudShadowProjection {
    pub world_to_shadow_uv: [[f32; 4]; 4],
    pub anchor_and_extent: [f32; 4],
    pub basis_right_and_edge_fade: [f32; 4],
    pub basis_up_and_strength: [f32; 4],
    pub sun_dir_and_min_transmittance: [f32; 4],
}

const _: () = {
    assert!(size_of::<VolumetricCloudShadowProjection>() == 128);
    assert!(offset_of!(VolumetricCloudShadowProjection, world_to_shadow_uv) == 0);
    assert!(offset_of!(VolumetricCloudShadowProjection, anchor_and_extent) == 64);
    assert!(offset_of!(VolumetricCloudShadowProjection, basis_right_and_edge_fade) == 80);
    assert!(offset_of!(VolumetricCloudShadowProjection, basis_up_and_strength) == 96);
    assert!(
        offset_of!(
            VolumetricCloudShadowProjection,
            sun_dir_and_min_transmittance
        ) == 112
    );
};

impl VolumetricCloudShadowProjection {
    pub fn from_anchor_and_sun(
        anchor_world: [f32; 3],
        sun_direction: [f32; 3],
        config: &VolumetricCloudShadowConfig,
    ) -> RenderResult<Self> {
        config.validate()?;
        if !anchor_world.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud_shadow anchor_world must contain only finite values".to_owned(),
            ));
        }
        if !sun_direction.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud_shadow sun_direction must contain only finite values".to_owned(),
            ));
        }
        let len_sq = dot3(sun_direction, sun_direction);
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud_shadow sun_direction must be non-zero".to_owned(),
            ));
        }

        let raw_sun = normalize3(sun_direction, [0.0, 1.0, 0.0]);
        let effective_sun = normalize3(
            [
                raw_sun[0],
                raw_sun[1].max(MIN_CLOUD_SHADOW_SUN_ELEVATION),
                raw_sun[2],
            ],
            [0.0, 1.0, 0.0],
        );
        let ref_up = if effective_sun[1].abs() > 0.98 {
            [0.0, 0.0, -1.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let basis_right = normalize3(cross3(ref_up, effective_sun), [1.0, 0.0, 0.0]);
        let basis_up = normalize3(cross3(effective_sun, basis_right), [0.0, 0.0, 1.0]);

        let inv_extent = 1.0 / config.coverage_extent_m;
        let rx = basis_right[0] * inv_extent;
        let ry = basis_right[1] * inv_extent;
        let rz = basis_right[2] * inv_extent;
        let ux = basis_up[0] * inv_extent;
        let uy = basis_up[1] * inv_extent;
        let uz = basis_up[2] * inv_extent;
        let sx = effective_sun[0] * inv_extent;
        let sy = effective_sun[1] * inv_extent;
        let sz = effective_sun[2] * inv_extent;

        let tx = 0.5 - (rx * anchor_world[0] + ry * anchor_world[1] + rz * anchor_world[2]);
        let ty = 0.5 - (ux * anchor_world[0] + uy * anchor_world[1] + uz * anchor_world[2]);
        let tz = 0.5 - (sx * anchor_world[0] + sy * anchor_world[1] + sz * anchor_world[2]);

        let world_to_shadow_uv = [
            [rx, ux, sx, 0.0],
            [ry, uy, sy, 0.0],
            [rz, uz, sz, 0.0],
            [tx, ty, tz, 1.0],
        ];

        Ok(Self {
            world_to_shadow_uv,
            anchor_and_extent: [
                anchor_world[0],
                anchor_world[1],
                anchor_world[2],
                config.coverage_extent_m,
            ],
            basis_right_and_edge_fade: [
                basis_right[0],
                basis_right[1],
                basis_right[2],
                config.edge_fade_fraction,
            ],
            basis_up_and_strength: [
                basis_up[0],
                basis_up[1],
                basis_up[2],
                config.shadow_strength,
            ],
            sun_dir_and_min_transmittance: [
                effective_sun[0],
                effective_sun[1],
                effective_sun[2],
                config.min_transmittance,
            ],
        })
    }

    #[must_use]
    pub fn project_world_to_uv(&self, world_pos: [f32; 3]) -> [f32; 2] {
        let m = self.world_to_shadow_uv;
        let u = m[0][0] * world_pos[0] + m[1][0] * world_pos[1] + m[2][0] * world_pos[2] + m[3][0];
        let v = m[0][1] * world_pos[0] + m[1][1] * world_pos[1] + m[2][1] * world_pos[2] + m[3][1];
        [u, v]
    }

    #[must_use]
    pub fn evaluate_edge_fade(&self, uv: [f32; 2]) -> f32 {
        let fade = self.basis_right_and_edge_fade[3].clamp(1e-4, 0.5);
        let dist_u = uv[0].min(1.0 - uv[0]);
        let dist_v = uv[1].min(1.0 - uv[1]);
        let edge_dist = dist_u.min(dist_v);
        smoothstep_f32(0.0, fade, edge_dist)
    }

    #[must_use]
    pub fn evaluate_shadow_transmittance(&self, uv: [f32; 2], optical_depth: f32) -> f32 {
        let edge_weight = self.evaluate_edge_fade(uv);
        let tau = if optical_depth.is_finite() {
            optical_depth.max(0.0)
        } else {
            0.0
        };
        let strength = self.basis_up_and_strength[3].max(0.0);
        let min_t = self.sun_dir_and_min_transmittance[3].clamp(0.0, 1.0);
        let raw_t = (-tau * strength).exp();
        let clamped_t = raw_t.max(min_t);
        (1.0 + (clamped_t - 1.0) * edge_weight).clamp(min_t, 1.0)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricCloudShadowUniform {
    pub projection: VolumetricCloudShadowProjection,
    pub shell_and_density: [f32; 4],
    pub wind_and_time: [f32; 4],
    pub shadow_params: [f32; 4],
    pub flags: [u32; 4],
}

const _: () = {
    assert!(size_of::<VolumetricCloudShadowUniform>() == 192);
    assert!(offset_of!(VolumetricCloudShadowUniform, projection) == 0);
    assert!(offset_of!(VolumetricCloudShadowUniform, shell_and_density) == 128);
    assert!(offset_of!(VolumetricCloudShadowUniform, wind_and_time) == 144);
    assert!(offset_of!(VolumetricCloudShadowUniform, shadow_params) == 160);
    assert!(offset_of!(VolumetricCloudShadowUniform, flags) == 176);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct VolumetricCloudShadowPushConstants {
    pub uniform_buf_handle: u32,
    pub shape_noise_handle: u32,
    pub detail_noise_handle: u32,
    pub weather_map_handle: u32,
    pub out_shadow_rw_handle: u32,
    pub repeat_sampler_handle: u32,
    pub shadow_width: u32,
    pub shadow_height: u32,
}

const _: () = assert!(size_of::<VolumetricCloudShadowPushConstants>() == 32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumetricCloudShadowBindlessHandles {
    pub uniform_buffer: BindlessBufferHandle,
    pub noise: VolumetricCloudNoiseHandles,
    pub out_shadow_rw: BindlessStorageImage2dHandle,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VolumetricCloudShadowOutputs {
    pub pass_name: String,
    pub shadow_canvas: CanvasId,
    pub shadow_pipeline: ShaderPipelineHandle,
    pub shadow_extent: [u32; 2],
    pub dispatch_groups: [u32; 3],
    pub projection: VolumetricCloudShadowProjection,
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricCloudShadowConsumerUniform {
    pub projection: VolumetricCloudShadowProjection,
    pub shadow_tex_handle: u32,
    pub linear_sampler_handle: u32,
    pub flags: u32,
    pub intensity: f32,
}

const _: () = {
    assert!(size_of::<VolumetricCloudShadowConsumerUniform>() == 144);
    assert!(offset_of!(VolumetricCloudShadowConsumerUniform, projection) == 0);
    assert!(offset_of!(VolumetricCloudShadowConsumerUniform, shadow_tex_handle) == 128);
    assert!(offset_of!(VolumetricCloudShadowConsumerUniform, linear_sampler_handle) == 132);
    assert!(offset_of!(VolumetricCloudShadowConsumerUniform, flags) == 136);
    assert!(offset_of!(VolumetricCloudShadowConsumerUniform, intensity) == 140);
};

impl VolumetricCloudShadowConsumerUniform {
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            projection: VolumetricCloudShadowProjection::zeroed(),
            shadow_tex_handle: VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE,
            linear_sampler_handle: VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE,
            flags: 0,
            intensity: 0.0,
        }
    }

    pub fn new(
        projection: VolumetricCloudShadowProjection,
        shadow_tex_handle: u32,
        linear_sampler_handle: u32,
        intensity: f32,
    ) -> RenderResult<Self> {
        if !intensity.is_finite() || !(0.0..=1.0).contains(&intensity) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric cloud shadow intensity must be in [0.0, 1.0], got {intensity}"
            )));
        }
        let handles_valid = shadow_tex_handle != VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE
            && linear_sampler_handle != VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE;
        let flags = if handles_valid && intensity > 0.0 {
            VOLUMETRIC_CLOUD_SHADOW_BINDING_FLAG_ENABLED
        } else {
            0
        };
        Ok(Self {
            projection,
            shadow_tex_handle,
            linear_sampler_handle,
            flags,
            intensity,
        })
    }

    pub fn from_shadow_outputs(
        outputs: &VolumetricCloudShadowOutputs,
        shadow_tex_handle: BindlessTextureHandle,
        linear_sampler_handle: BindlessSamplerHandle,
        intensity: f32,
    ) -> RenderResult<Self> {
        Self::new(
            outputs.projection,
            shadow_tex_handle.raw(),
            linear_sampler_handle.raw(),
            intensity,
        )
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        (self.flags & VOLUMETRIC_CLOUD_SHADOW_BINDING_FLAG_ENABLED) != 0
            && self.shadow_tex_handle != VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE
            && self.linear_sampler_handle != VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE
    }

    #[must_use]
    pub const fn apply_to_environment(
        mut env: EnvironmentConstants,
        consumer_buf_handle: u32,
    ) -> EnvironmentConstants {
        if consumer_buf_handle != VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE {
            env.flags |= ENVIRONMENT_FLAG_CLOUD_SHADOW;
            env._pad0 = consumer_buf_handle;
        } else {
            env.flags &= !ENVIRONMENT_FLAG_CLOUD_SHADOW;
            env._pad0 = 0;
        }
        env
    }

    #[must_use]
    pub const fn clear_from_environment(mut env: EnvironmentConstants) -> EnvironmentConstants {
        env.flags &= !ENVIRONMENT_FLAG_CLOUD_SHADOW;
        env._pad0 = 0;
        env
    }

    #[must_use]
    pub fn evaluate_cpu(&self, world_pos: [f32; 3], sampled_transmittance: f32) -> f32 {
        if !self.is_enabled() || !self.intensity.is_finite() || self.intensity <= 0.0 {
            return 1.0;
        }
        let uv = self.projection.project_world_to_uv(world_pos);
        if uv[0] <= 0.0 || uv[0] >= 1.0 || uv[1] <= 0.0 || uv[1] >= 1.0 {
            return 1.0;
        }
        if !sampled_transmittance.is_finite() {
            return 1.0;
        }
        let min_t = self.projection.sun_dir_and_min_transmittance[3].clamp(0.0, 1.0);
        let edge_weight = self.projection.evaluate_edge_fade(uv);
        let clamped_t = sampled_transmittance.clamp(min_t, 1.0);
        let weight = edge_weight * self.intensity.clamp(0.0, 1.0);
        1.0 + (clamped_t - 1.0) * weight
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VolumetricCloudOutputs {
    pub trace_pass_name: String,
    pub composite_pass_name: String,
    pub history_canvas: CanvasId,
    pub trace_pipeline: ShaderPipelineHandle,
    pub composite_pipeline: ShaderPipelineHandle,
    pub cloud_extent: [u32; 2],
    pub dispatch_groups: [u32; 3],
}

pub struct VolumetricCloudNoiseResources {
    pub shape_image: GpuImage,
    pub detail_image: GpuImage,
    pub weather_image: GpuImage,
    pub handles: VolumetricCloudNoiseHandles,
    destroyed: bool,
}

impl VolumetricCloudNoiseResources {
    pub fn generate_on_gpu(
        ctx: &DeviceContext,
        command_pool: vk::CommandPool,
        pool: &mut VulkanBindlessPool,
        seed: u32,
    ) -> RenderResult<Self> {
        let shape_image = GpuImage::new_3d(
            ctx,
            CLOUD_SHAPE_NOISE_DIM,
            CLOUD_SHAPE_NOISE_DIM,
            CLOUD_SHAPE_NOISE_DIM,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
        )?;
        let detail_image = match GpuImage::new_3d(
            ctx,
            CLOUD_DETAIL_NOISE_DIM,
            CLOUD_DETAIL_NOISE_DIM,
            CLOUD_DETAIL_NOISE_DIM,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
        ) {
            Ok(img) => img,
            Err(err) => {
                let mut s = shape_image;
                s.destroy(&ctx.device);
                return Err(err);
            }
        };
        let weather_image = match GpuImage::new(
            ctx,
            ImageDesc {
                width: CLOUD_WEATHER_MAP_DIM,
                height: CLOUD_WEATHER_MAP_DIM,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R8G8B8A8_UNORM,
                usage: vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        ) {
            Ok(img) => img,
            Err(err) => {
                let mut s = shape_image;
                let mut d = detail_image;
                s.destroy(&ctx.device);
                d.destroy(&ctx.device);
                return Err(err);
            }
        };

        let rw_shape = pool.register_external_storage_image_3d(shape_image.view)?;
        let rw_detail = pool.register_external_storage_image_3d(detail_image.view)?;
        let rw_weather = pool.register_external_storage_image_2d(weather_image.view)?;

        let shader_module = create_shader_module(
            &ctx.device,
            bytemuck::cast_slice(VOLUMETRIC_CLOUD_NOISE_COMP_SPV),
        )?;
        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(size_of::<VolumetricCloudNoisePushConstants>() as u32);
        let set_layout = pool.descriptor_set_layout();
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(core::slice::from_ref(&set_layout))
            .push_constant_ranges(core::slice::from_ref(&push_range));
        // SAFETY: Device, descriptor set layout, and push constant range are valid.
        let pipeline_layout = unsafe { ctx.device.create_pipeline_layout(&layout_info, None)? };

        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let pipe_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(pipeline_layout);
        // SAFETY: Compute pipeline create info references valid shader module and pipeline layout.
        let pipeline = match unsafe {
            ctx.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[pipe_info], None)
        } {
            Ok(pipes) => pipes[0],
            Err((_, err)) => {
                // SAFETY: Cleaning up temporary Vulkan objects on error.
                unsafe {
                    ctx.device.destroy_pipeline_layout(pipeline_layout, None);
                    ctx.device.destroy_shader_module(shader_module, None);
                }
                let _ = pool.unregister_storage_image_3d(rw_shape);
                let _ = pool.unregister_storage_image_3d(rw_detail);
                let _ = pool.unregister_storage_image_2d(rw_weather);
                let mut s = shape_image;
                let mut d = detail_image;
                let mut w = weather_image;
                s.destroy(&ctx.device);
                d.destroy(&ctx.device);
                w.destroy(&ctx.device);
                return Err(RenderError::from(err));
            }
        };

        let descriptor_set = pool.descriptor_set();
        let submit_res = submit_one_time(ctx, command_pool, |cmd| {
            for image in [shape_image.image, detail_image.image, weather_image.image] {
                cmd_transition_image(
                    &ctx.device,
                    cmd,
                    ImageBarrierDesc {
                        image,
                        aspect: vk::ImageAspectFlags::COLOR,
                        mip_levels: 1,
                        array_layers: 1,
                        old_layout: vk::ImageLayout::UNDEFINED,
                        new_layout: vk::ImageLayout::GENERAL,
                        src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                        src_access: vk::AccessFlags2::NONE,
                        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                        dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    },
                );
            }

            // SAFETY: Command buffer is recording and pipeline/descriptor set are valid.
            unsafe {
                ctx.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline_layout,
                    0,
                    core::slice::from_ref(&descriptor_set),
                    &[],
                );
            }

            let dispatches = [
                (
                    VolumetricCloudNoisePushConstants {
                        rw_handle: rw_shape.raw(),
                        mode: 0,
                        dim_x: CLOUD_SHAPE_NOISE_DIM,
                        dim_y: CLOUD_SHAPE_NOISE_DIM,
                        dim_z: CLOUD_SHAPE_NOISE_DIM,
                        seed,
                        _pad0: 0,
                        _pad1: 0,
                    },
                    [
                        CLOUD_SHAPE_NOISE_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[0]),
                        CLOUD_SHAPE_NOISE_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[1]),
                        CLOUD_SHAPE_NOISE_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[2]),
                    ],
                ),
                (
                    VolumetricCloudNoisePushConstants {
                        rw_handle: rw_detail.raw(),
                        mode: 1,
                        dim_x: CLOUD_DETAIL_NOISE_DIM,
                        dim_y: CLOUD_DETAIL_NOISE_DIM,
                        dim_z: CLOUD_DETAIL_NOISE_DIM,
                        seed: seed.wrapping_add(13),
                        _pad0: 0,
                        _pad1: 0,
                    },
                    [
                        CLOUD_DETAIL_NOISE_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[0]),
                        CLOUD_DETAIL_NOISE_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[1]),
                        CLOUD_DETAIL_NOISE_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[2]),
                    ],
                ),
                (
                    VolumetricCloudNoisePushConstants {
                        rw_handle: rw_weather.raw(),
                        mode: 2,
                        dim_x: CLOUD_WEATHER_MAP_DIM,
                        dim_y: CLOUD_WEATHER_MAP_DIM,
                        dim_z: 1,
                        seed: seed.wrapping_add(29),
                        _pad0: 0,
                        _pad1: 0,
                    },
                    [
                        CLOUD_WEATHER_MAP_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[0]),
                        CLOUD_WEATHER_MAP_DIM.div_ceil(VOLUMETRIC_CLOUD_NOISE_WORKGROUP_SIZE[1]),
                        1,
                    ],
                ),
            ];

            for (pc, groups) in dispatches {
                // SAFETY: Push constant payload matches pipeline layout size and dispatch bounds are valid.
                unsafe {
                    ctx.device.cmd_push_constants(
                        cmd,
                        pipeline_layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytemuck::bytes_of(&pc),
                    );
                    ctx.device
                        .cmd_dispatch(cmd, groups[0], groups[1], groups[2]);
                }
            }

            for image in [shape_image.image, detail_image.image, weather_image.image] {
                cmd_transition_image(
                    &ctx.device,
                    cmd,
                    ImageBarrierDesc {
                        image,
                        aspect: vk::ImageAspectFlags::COLOR,
                        mip_levels: 1,
                        array_layers: 1,
                        old_layout: vk::ImageLayout::GENERAL,
                        new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                        src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                        src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                        dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER
                            | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                        dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                    },
                );
            }
            Ok(())
        });

        // SAFETY: One-time submission completed and waited on queue idle before destroying temporary pipeline objects.
        unsafe {
            ctx.device.destroy_pipeline(pipeline, None);
            ctx.device.destroy_pipeline_layout(pipeline_layout, None);
            ctx.device.destroy_shader_module(shader_module, None);
        }
        let _ = pool.unregister_storage_image_3d(rw_shape);
        let _ = pool.unregister_storage_image_3d(rw_detail);
        let _ = pool.unregister_storage_image_2d(rw_weather);

        submit_res?;

        let shape_noise_3d = pool.register_external_texture_3d(shape_image.view)?;
        let detail_noise_3d = pool.register_external_texture_3d(detail_image.view)?;
        let weather_map_2d = pool.register_external_texture_2d(weather_image.view)?;
        let repeat_sampler = pool.create_sampler(BindlessSamplerDesc {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: vk::SamplerAddressMode::REPEAT,
            address_mode_v: vk::SamplerAddressMode::REPEAT,
            address_mode_w: vk::SamplerAddressMode::REPEAT,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            max_anisotropy: None,
        })?;
        let clamp_sampler = pool.create_sampler(BindlessSamplerDesc::linear_clamp())?;

        Ok(Self {
            shape_image,
            detail_image,
            weather_image,
            handles: VolumetricCloudNoiseHandles {
                shape_noise_3d,
                detail_noise_3d,
                weather_map_2d,
                repeat_sampler,
                clamp_sampler,
            },
            destroyed: false,
        })
    }

    #[must_use]
    pub const fn total_byte_budget() -> usize {
        CLOUD_TOTAL_NOISE_BYTES
    }

    pub fn destroy(&mut self, ctx: &DeviceContext, pool: &mut VulkanBindlessPool) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        let _ = pool.unregister_texture_3d(self.handles.shape_noise_3d);
        let _ = pool.unregister_texture_3d(self.handles.detail_noise_3d);
        let _ = pool.unregister_texture_2d(self.handles.weather_map_2d);
        let _ = pool.destroy_sampler(self.handles.repeat_sampler);
        let _ = pool.destroy_sampler(self.handles.clamp_sampler);
        self.shape_image.destroy(&ctx.device);
        self.detail_image.destroy(&ctx.device);
        self.weather_image.destroy(&ctx.device);
    }
}

#[derive(Debug, Clone)]
pub struct VolumetricCloudPart {
    config: VolumetricCloudConfig,
}

impl VolumetricCloudPart {
    pub fn new(config: VolumetricCloudConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &VolumetricCloudConfig {
        &self.config
    }

    #[must_use]
    pub const fn noise_shader_spirv() -> &'static [u32] {
        VOLUMETRIC_CLOUD_NOISE_COMP_SPV
    }

    #[must_use]
    pub const fn trace_shader_spirv() -> &'static [u32] {
        VOLUMETRIC_CLOUD_TRACE_COMP_SPV
    }

    #[must_use]
    pub const fn composite_shader_spirv() -> &'static [u32] {
        VOLUMETRIC_CLOUD_COMPOSITE_FRAG_SPV
    }

    #[must_use]
    pub const fn shadow_shader_spirv() -> &'static [u32] {
        VOLUMETRIC_CLOUD_SHADOW_COMP_SPV
    }

    #[must_use]
    pub const fn composite_blend_state() -> BlendState {
        BlendState {
            enabled: true,
            src_color: BlendFactor::One,
            dst_color: BlendFactor::SrcAlpha,
            color_op: BlendOp::Add,
            src_alpha: BlendFactor::Zero,
            dst_alpha: BlendFactor::One,
            alpha_op: BlendOp::Add,
            write_mask: ColorWriteMask::ALL,
        }
    }

    pub fn build_uniform(
        &self,
        frame: &VolumetricCloudFrameInput,
    ) -> RenderResult<VolumetricCloudUniform> {
        frame.atmosphere.validate()?;
        let sun_dir = normalize3(frame.atmosphere.sun_direction, [0.0, 1.0, 0.0]);
        let force_full = u32::from(frame.should_force_full_frame());
        Ok(VolumetricCloudUniform {
            inv_view_proj: frame.inv_view_proj,
            prev_view_proj: frame.prev_view_proj,
            camera_pos_and_planet_r: [
                frame.camera_position[0],
                frame.camera_position[1],
                frame.camera_position[2],
                self.config.planet_radius_m,
            ],
            shell_and_march: [
                self.config.shell_min_altitude_m,
                self.config.shell_max_altitude_m,
                self.config.max_march_distance_m,
                self.config.quality.detail_erosion_strength(),
            ],
            sun_dir_and_intensity: [
                sun_dir[0],
                sun_dir[1],
                sun_dir[2],
                frame.atmosphere.sun_intensity,
            ],
            atmosphere_scatter: [
                frame.atmosphere.rayleigh_strength,
                frame.atmosphere.mie_strength,
                frame.atmosphere.mie_anisotropy,
                frame.atmosphere.sky_luminance_scale,
            ],
            zenith_tint_and_cov: [
                frame.atmosphere.zenith_tint[0],
                frame.atmosphere.zenith_tint[1],
                frame.atmosphere.zenith_tint[2],
                self.config.global_coverage,
            ],
            horizon_tint_and_density: [
                frame.atmosphere.horizon_tint[0],
                frame.atmosphere.horizon_tint[1],
                frame.atmosphere.horizon_tint[2],
                self.config.global_density,
            ],
            wind_and_time: [
                self.config.wind_velocity_mps[0],
                self.config.wind_velocity_mps[1],
                self.config.wind_velocity_mps[2],
                frame.elapsed_time_sec,
            ],
            flags: [
                self.config.quality.primary_steps(),
                self.config.quality.shadow_steps(),
                self.config.effective_bayer_dim(),
                force_full,
            ],
        })
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        viewport_width: u32,
        viewport_height: u32,
        inputs: VolumetricCloudInputs,
        frame: &VolumetricCloudFrameInput,
        bindless: VolumetricCloudBindlessHandles,
    ) -> RenderResult<Option<VolumetricCloudOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        frame.atmosphere.validate()?;
        if !inputs.target_hdr.is_valid() || !inputs.scene_depth.is_valid() {
            return Err(RenderError::InvalidInput(
                "volumetric_cloud requires valid target_hdr and scene_depth canvas ids".to_owned(),
            ));
        }

        let (cloud_w, cloud_h) = self
            .config
            .quality
            .resolve_extent(viewport_width.max(1), viewport_height.max(1));

        let history_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.history_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: self.config.quality.canvas_extent(),
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let trace_push_size = size_of::<VolumetricCloudTracePushConstants>() as u32;
        let trace_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: VOLUMETRIC_CLOUD_TRACE_COMP_SPV.to_vec(),
                source_label: "volumetric_cloud_trace.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: trace_push_size,
                    workgroup_size: VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE,
                    bindings: vec![
                        ShaderBindingDesc {
                            set: 0,
                            binding: 0,
                            kind: ShaderBindingKind::SampledImage,
                            count: 4096,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 1,
                            kind: ShaderBindingKind::Sampler,
                            count: 128,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 2,
                            kind: ShaderBindingKind::StorageBuffer,
                            count: 1024,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 5,
                            kind: ShaderBindingKind::SampledImage,
                            count: 256,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 6,
                            kind: ShaderBindingKind::StorageImage,
                            count: 256,
                            stage_mask: 0b100,
                        },
                    ],
                },
            },
            push_constant_size: trace_push_size,
            workgroup_size: VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE,
        }));

        let trace_pc = VolumetricCloudTracePushConstants {
            uniform_buf_handle: bindless.uniform_buffer.raw(),
            shape_noise_handle: bindless.noise.shape_noise_3d.raw(),
            detail_noise_handle: bindless.noise.detail_noise_3d.raw(),
            weather_map_handle: bindless.noise.weather_map_2d.raw(),
            prev_history_handle: bindless.prev_history_tex.raw(),
            out_history_handle: bindless.out_history_rw.raw(),
            depth_tex_handle: bindless.depth_tex.raw(),
            repeat_sampler_handle: bindless.noise.repeat_sampler.raw(),
            clamp_sampler_handle: bindless.noise.clamp_sampler.raw(),
            cloud_width: cloud_w,
            cloud_height: cloud_h,
            frame_index: frame.frame_index,
            near_plane: frame.near_plane,
            far_plane: frame.far_plane,
            history_blend_weight: self.config.history_blend_weight,
            reserved: 0,
        };

        let dispatch_groups = [
            cloud_w.div_ceil(VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE[0]),
            cloud_h.div_ceil(VOLUMETRIC_CLOUD_TRACE_WORKGROUP_SIZE[1]),
            1,
        ];

        let mut buffer_accesses = Vec::new();
        if bindless.uniform_buffer.is_valid() {
            buffer_accesses.push(PassBufferBinding::whole(
                bindless.uniform_buffer,
                PassBufferAccess::ShaderRead,
            ));
        }

        plan.add_pass(PassDesc {
            name: self.config.trace_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: inputs.scene_depth,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: history_canvas,
                    access: PassResourceAccess::HistoryPreviousRead,
                },
                PassResourceBinding {
                    canvas: history_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses,
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: trace_pipeline,
                push_constants: bytemuck::bytes_of(&trace_pc).to_vec(),
                group_count: dispatch_groups,
            })],
        });

        let composite_push_size = size_of::<VolumetricCloudCompositePushConstants>() as u32;
        let composite_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                vertex_shader: ShaderModuleDesc {
                    stage: ShaderStage::Vertex,
                    entry_point: "main".to_owned(),
                    spirv_words: FULLSCREEN_UV_VERT_SPV.to_vec(),
                    source_label: "volumetric_cloud_composite.vert".to_owned(),
                    reflection: ShaderReflectionDesc::default(),
                },
                fragment_shader: Some(ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: VOLUMETRIC_CLOUD_COMPOSITE_FRAG_SPV.to_vec(),
                    source_label: "volumetric_cloud_composite.frag".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: composite_push_size,
                        workgroup_size: [0, 0, 0],
                        bindings: vec![
                            ShaderBindingDesc {
                                set: 0,
                                binding: 0,
                                kind: ShaderBindingKind::SampledImage,
                                count: 1,
                                stage_mask: 0b010,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 1,
                                kind: ShaderBindingKind::SampledImage,
                                count: 1,
                                stage_mask: 0b010,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 2,
                                kind: ShaderBindingKind::Sampler,
                                count: 1,
                                stage_mask: 0b010,
                            },
                        ],
                    },
                }),
                vertex_layout: VertexInputLayout::default(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                depth_state: DepthState::DISABLED,
                stencil_state: StencilState::default(),
                blend_states: vec![Self::composite_blend_state()],
                color_formats: vec![CanvasFormat::Rgba16Float],
                depth_stencil_format: None,
                msaa_samples: 1,
                push_constant_size: composite_push_size,
            }));

        let composite_pc = VolumetricCloudCompositePushConstants {
            cloud_inv_size: [1.0 / (cloud_w as f32), 1.0 / (cloud_h as f32)],
            sky_depth_threshold: self.config.sky_depth_threshold,
            bilateral_depth_sigma: self.config.bilateral_depth_sigma,
        };

        plan.add_pass(PassDesc {
            name: self.config.composite_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: history_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.scene_depth,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.target_hdr,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: inputs.target_hdr,
                load_op: LoadOp::Load,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: composite_pipeline,
                push_constants: bytemuck::bytes_of(&composite_pc).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        Ok(Some(VolumetricCloudOutputs {
            trace_pass_name: self.config.trace_pass_name.clone(),
            composite_pass_name: self.config.composite_pass_name.clone(),
            history_canvas,
            trace_pipeline,
            composite_pipeline,
            cloud_extent: [cloud_w, cloud_h],
            dispatch_groups,
        }))
    }

    pub fn build_shadow_uniform(
        &self,
        shadow_config: &VolumetricCloudShadowConfig,
        anchor_world: [f32; 3],
        sun_direction: [f32; 3],
        elapsed_time_sec: f32,
    ) -> RenderResult<VolumetricCloudShadowUniform> {
        if !elapsed_time_sec.is_finite() {
            return Err(RenderError::InvalidInput(format!(
                "volumetric_cloud_shadow elapsed_time_sec ({elapsed_time_sec}) must be finite"
            )));
        }
        let projection = VolumetricCloudShadowProjection::from_anchor_and_sun(
            anchor_world,
            sun_direction,
            shadow_config,
        )?;
        Ok(VolumetricCloudShadowUniform {
            projection,
            shell_and_density: [
                self.config.shell_min_altitude_m,
                self.config.shell_max_altitude_m,
                self.config.global_coverage,
                self.config.global_density,
            ],
            wind_and_time: [
                self.config.wind_velocity_mps[0],
                self.config.wind_velocity_mps[1],
                self.config.wind_velocity_mps[2],
                elapsed_time_sec,
            ],
            shadow_params: [
                self.config.planet_radius_m,
                self.config.quality.detail_erosion_strength(),
                0.0,
                0.0,
            ],
            flags: [
                shadow_config.march_steps,
                shadow_config.resolution,
                shadow_config.resolution,
                0,
            ],
        })
    }

    pub fn attach_shadow_map(
        &self,
        plan: &mut StrategyFramePlan,
        shadow_config: &VolumetricCloudShadowConfig,
        anchor_world: [f32; 3],
        sun_direction: [f32; 3],
        bindless: VolumetricCloudShadowBindlessHandles,
    ) -> RenderResult<Option<VolumetricCloudShadowOutputs>> {
        if !self.config.enabled || !shadow_config.enabled {
            return Ok(None);
        }
        let projection = VolumetricCloudShadowProjection::from_anchor_and_sun(
            anchor_world,
            sun_direction,
            shadow_config,
        )?;
        let res = shadow_config.resolution;
        let shadow_canvas = plan.add_canvas(CanvasDesc {
            name: shadow_config.shadow_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::Absolute {
                width: res,
                height: res,
            },
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let shadow_push_size = size_of::<VolumetricCloudShadowPushConstants>() as u32;
        let shadow_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: VOLUMETRIC_CLOUD_SHADOW_COMP_SPV.to_vec(),
                source_label: "volumetric_cloud_shadow.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: shadow_push_size,
                    workgroup_size: VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE,
                    bindings: vec![
                        ShaderBindingDesc {
                            set: 0,
                            binding: 0,
                            kind: ShaderBindingKind::SampledImage,
                            count: 4096,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 1,
                            kind: ShaderBindingKind::Sampler,
                            count: 128,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 2,
                            kind: ShaderBindingKind::StorageBuffer,
                            count: 1024,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 5,
                            kind: ShaderBindingKind::SampledImage,
                            count: 256,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 6,
                            kind: ShaderBindingKind::StorageImage,
                            count: 256,
                            stage_mask: 0b100,
                        },
                    ],
                },
            },
            push_constant_size: shadow_push_size,
            workgroup_size: VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE,
        }));

        let shadow_pc = VolumetricCloudShadowPushConstants {
            uniform_buf_handle: bindless.uniform_buffer.raw(),
            shape_noise_handle: bindless.noise.shape_noise_3d.raw(),
            detail_noise_handle: bindless.noise.detail_noise_3d.raw(),
            weather_map_handle: bindless.noise.weather_map_2d.raw(),
            out_shadow_rw_handle: bindless.out_shadow_rw.raw(),
            repeat_sampler_handle: bindless.noise.repeat_sampler.raw(),
            shadow_width: res,
            shadow_height: res,
        };

        let dispatch_groups = [
            res.div_ceil(VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE[0]),
            res.div_ceil(VOLUMETRIC_CLOUD_SHADOW_WORKGROUP_SIZE[1]),
            1,
        ];

        let mut buffer_accesses = Vec::new();
        if bindless.uniform_buffer.is_valid() {
            buffer_accesses.push(PassBufferBinding::whole(
                bindless.uniform_buffer,
                PassBufferAccess::ShaderRead,
            ));
        }

        plan.add_pass(PassDesc {
            name: shadow_config.shadow_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![PassResourceBinding {
                canvas: shadow_canvas,
                access: PassResourceAccess::StorageWrite,
            }],
            buffer_accesses,
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: shadow_config.side_effect,
            capture_output: shadow_config.capture_output,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: shadow_pipeline,
                push_constants: bytemuck::bytes_of(&shadow_pc).to_vec(),
                group_count: dispatch_groups,
            })],
        });

        plan.set_pass_queue_hint(
            shadow_config.shadow_pass_name.clone(),
            PassQueueHint::AsyncCompute,
        );

        Ok(Some(VolumetricCloudShadowOutputs {
            pass_name: shadow_config.shadow_pass_name.clone(),
            shadow_canvas,
            shadow_pipeline,
            shadow_extent: [res, res],
            dispatch_groups,
            projection,
        }))
    }
}

#[must_use]
pub fn intersect_shifted_sphere_cpu(
    h: f32,
    h_layer: f32,
    r_planet: f32,
    ray_y: f32,
) -> Option<(f32, f32)> {
    let b = (r_planet + h) * ray_y;
    let c = (h - h_layer) * (2.0 * r_planet + h + h_layer);
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sqrt_disc = disc.max(0.0).sqrt();
    let q = -b - if b >= 0.0 { sqrt_disc } else { -sqrt_disc };
    let r0 = if q.abs() > 1e-6 {
        c / q
    } else {
        -b - sqrt_disc
    };
    let r1 = if q.abs() > 1e-6 { q } else { -b + sqrt_disc };
    Some((r0.min(r1), r0.max(r1)))
}

#[must_use]
pub fn compute_cloud_shell_interval_cpu(
    h: f32,
    shell_min: f32,
    shell_max: f32,
    r_planet: f32,
    max_march_dist: f32,
    ray_y: f32,
) -> Option<(f32, f32)> {
    let hit_min = intersect_shifted_sphere_cpu(h, shell_min, r_planet, ray_y);
    let (_, t_max1) = intersect_shifted_sphere_cpu(h, shell_max, r_planet, ray_y)?;
    let (t_max0, _) = intersect_shifted_sphere_cpu(h, shell_max, r_planet, ray_y)?;
    if t_max1 <= 0.0 {
        return None;
    }
    let (t_enter, t_exit) = if h < shell_min {
        let (_, t_min1) = hit_min?;
        if t_min1 <= 0.0 {
            return None;
        }
        if let Some((t_g0, _)) = intersect_shifted_sphere_cpu(h, 0.0, r_planet, ray_y)
            && t_g0 > 0.0
            && t_g0 < t_min1
        {
            return None;
        }
        let enter = t_min1.max(0.0);
        (enter, t_max1.min(enter + max_march_dist))
    } else if h <= shell_max {
        let exit = if let Some((t_min0, _)) = hit_min
            && t_min0 > 0.0
        {
            t_min0.min(max_march_dist)
        } else {
            t_max1.min(max_march_dist)
        };
        (0.0, exit)
    } else {
        let enter = t_max0.max(0.0);
        let exit = if let Some((t_min0, _)) = hit_min
            && t_min0 > 0.0
        {
            t_min0.min(enter + max_march_dist)
        } else {
            t_max1.min(enter + max_march_dist)
        };
        (enter, exit)
    };

    if t_exit > t_enter + 1.0 {
        Some((t_enter, t_exit))
    } else {
        None
    }
}

#[inline]
#[must_use]
pub fn dual_lobe_phase_cpu(cos_theta: f32, mie_anisotropy: f32) -> f32 {
    let hg = |g: f32| -> f32 {
        let g2 = g * g;
        let denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-4);
        (1.0 - g2) / (4.0 * core::f32::consts::PI * denom.powf(1.5))
    };
    let g_fwd = mie_anisotropy.clamp(0.10, 0.90);
    let g_back = -0.30;
    let back = hg(g_back);
    let fwd = hg(g_fwd);
    back + (fwd - back) * 0.72
}

#[inline]
#[must_use]
pub const fn bayer_offset_cpu(bayer_dim: u32, frame_index: u32) -> [u32; 2] {
    match bayer_dim {
        2 => BAYER_2X2_OFFSETS[(frame_index & 3) as usize],
        4 => BAYER_4X4_OFFSETS[(frame_index & 15) as usize],
        _ => [0, 0],
    }
}

#[inline]
#[must_use]
pub const fn cloud_history_memory_bytes(width: u32, height: u32) -> usize {
    (width as usize) * (height as usize) * 8 * 2
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atmosphere_adapter_preserves_all_8_fields() {
        let mut sky = SkyAtmosphereConfig::sunset();
        sky.sun_direction = [0.3, 0.4, -0.866_025_4];
        sky.sun_intensity = 2.75;
        sky.rayleigh_strength = 1.45;
        sky.mie_strength = 0.62;
        sky.mie_anisotropy = 0.84;
        sky.zenith_tint = [0.7, 0.85, 1.15];
        sky.horizon_tint = [1.2, 0.9, 0.65];
        sky.sky_luminance_scale = 1.35;

        let adapted = VolumetricCloudAtmosphereInput::from_sky_config(&sky);
        assert_eq!(adapted.sun_direction, sky.normalized_sun_direction());
        assert_eq!(adapted.sun_intensity, sky.sun_intensity);
        assert_eq!(adapted.rayleigh_strength, sky.rayleigh_strength);
        assert_eq!(adapted.mie_strength, sky.mie_strength);
        assert_eq!(adapted.mie_anisotropy, sky.mie_anisotropy);
        assert_eq!(adapted.zenith_tint, sky.zenith_tint);
        assert_eq!(adapted.horizon_tint, sky.horizon_tint);
        assert_eq!(adapted.sky_luminance_scale, sky.sky_luminance_scale);
        assert!(adapted.validate().is_ok());

        let standalone = VolumetricCloudAtmosphereInput::default();
        assert!(standalone.validate().is_ok());
    }

    #[test]
    fn config_validation_rejects_invalid_shell_and_planet() {
        assert!(VolumetricCloudPart::new(VolumetricCloudConfig::lavapipe_ci()).is_ok());
        assert!(VolumetricCloudPart::new(VolumetricCloudConfig::preview()).is_ok());
        assert!(VolumetricCloudPart::new(VolumetricCloudConfig::studio()).is_ok());
        assert!(VolumetricCloudPart::new(VolumetricCloudConfig::ultra()).is_ok());

        let mut bad_shell = VolumetricCloudConfig::studio();
        bad_shell.shell_min_altitude_m = 4_000.0;
        bad_shell.shell_max_altitude_m = 1_500.0;
        assert!(VolumetricCloudPart::new(bad_shell).is_err());

        let mut bad_planet = VolumetricCloudConfig::studio();
        bad_planet.planet_radius_m = 0.0;
        assert!(VolumetricCloudPart::new(bad_planet).is_err());

        let mut bad_bayer = VolumetricCloudConfig::studio();
        bad_bayer.bayer_override = Some(3);
        assert!(VolumetricCloudPart::new(bad_bayer).is_err());
    }

    #[test]
    fn quality_tiers_match_resolution_and_history_memory_budgets() {
        assert_eq!(
            VolumetricCloudQuality::LavapipeCi.resolve_extent(1920, 1080),
            (480, 270)
        );
        assert_eq!(
            VolumetricCloudQuality::Preview.resolve_extent(1920, 1080),
            (480, 270)
        );
        assert_eq!(
            VolumetricCloudQuality::Studio.resolve_extent(1920, 1080),
            (960, 540)
        );
        assert_eq!(
            VolumetricCloudQuality::Ultra.resolve_extent(1920, 1080),
            (960, 540)
        );
        assert_eq!(cloud_history_memory_bytes(480, 270), 2_073_600);
        assert_eq!(cloud_history_memory_bytes(960, 540), 8_294_400);
    }

    #[test]
    fn shifted_sphere_intersection_matches_f64_reference_without_cancellation() {
        let r = DEFAULT_PLANET_RADIUS_M;
        let ray_y = 5.0_f32.to_radians().sin();
        let (enter, exit) = compute_cloud_shell_interval_cpu(
            0.0,
            DEFAULT_CLOUD_SHELL_MIN_M,
            DEFAULT_CLOUD_SHELL_MAX_M,
            r,
            DEFAULT_CLOUD_MAX_MARCH_DISTANCE_M,
            ray_y,
        )
        .expect("ground upward 5 deg intersects cloud shell");
        assert!((enter - 16_953.34).abs() < 0.5, "enter={enter}");
        assert!((exit - 44_150.97).abs() < 0.5, "exit={exit}");

        let (in_enter, in_exit) = compute_cloud_shell_interval_cpu(
            2_500.0,
            DEFAULT_CLOUD_SHELL_MIN_M,
            DEFAULT_CLOUD_SHELL_MAX_M,
            r,
            DEFAULT_CLOUD_MAX_MARCH_DISTANCE_M,
            15.0_f32.to_radians().sin(),
        )
        .expect("inside shell upward intersects upper shell");
        assert_eq!(in_enter, 0.0);
        assert!((in_exit - 5_786.07).abs() < 0.5, "in_exit={in_exit}");
    }

    #[test]
    fn disabled_part_skips_history_canvas_registration() {
        let mut cfg = VolumetricCloudConfig::lavapipe_ci();
        cfg.enabled = false;
        let part = VolumetricCloudPart::new(cfg).expect("valid disabled config");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let depth = plan.add_canvas(CanvasDesc {
            name: "scene_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let initial_canvases = plan.canvases.len();
        let frame = VolumetricCloudFrameInput::from_camera(
            &CameraState::default(),
            None,
            480,
            270,
            0.0,
            0,
            HistoryResetReason::FIRST_FRAME,
            VolumetricCloudAtmosphereInput::default(),
        );
        let bindless = VolumetricCloudBindlessHandles {
            uniform_buffer: BindlessBufferHandle::INVALID,
            noise: VolumetricCloudNoiseHandles {
                shape_noise_3d: BindlessTexture3dHandle::INVALID,
                detail_noise_3d: BindlessTexture3dHandle::INVALID,
                weather_map_2d: BindlessTextureHandle::INVALID,
                repeat_sampler: BindlessSamplerHandle::INVALID,
                clamp_sampler: BindlessSamplerHandle::INVALID,
            },
            prev_history_tex: BindlessTextureHandle::INVALID,
            out_history_rw: BindlessStorageImage2dHandle::INVALID,
            depth_tex: BindlessTextureHandle::INVALID,
        };
        let target_hdr = plan.output_canvas;
        let out = part
            .attach(
                &mut plan,
                480,
                270,
                VolumetricCloudInputs {
                    target_hdr,
                    scene_depth: depth,
                },
                &frame,
                bindless,
            )
            .expect("disabled attach succeeds");
        assert!(out.is_none());
        assert_eq!(plan.canvases.len(), initial_canvases);
    }

    #[test]
    fn bayer_2x2_and_4x4_cover_every_subpixel_exactly_once() {
        let mut seen2 = [[false; 2]; 2];
        for f in 0..4 {
            let [x, y] = bayer_offset_cpu(2, f);
            seen2[y as usize][x as usize] = true;
        }
        assert!(seen2.iter().flatten().all(|v| *v));

        let mut seen4 = [[false; 4]; 4];
        for f in 0..16 {
            let [x, y] = bayer_offset_cpu(4, f);
            seen4[y as usize][x as usize] = true;
        }
        assert!(seen4.iter().flatten().all(|v| *v));
    }

    #[test]
    fn dual_lobe_phase_peaks_in_forward_sun_direction() {
        let forward = dual_lobe_phase_cpu(0.99, 0.76);
        let side = dual_lobe_phase_cpu(0.0, 0.76);
        let back = dual_lobe_phase_cpu(-0.99, 0.76);
        assert!(forward > side * 4.0);
        assert!(forward > back * 4.0);
    }

    #[test]
    fn cloud_shadow_projection_is_invariant_along_sun_ray_and_fades_at_edges() {
        let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
        assert!(shadow_cfg.validate().is_ok());

        let anchor = [120.0, 0.0, -80.0];
        let sun = [0.25, 0.85, -0.46];
        let proj = VolumetricCloudShadowProjection::from_anchor_and_sun(anchor, sun, &shadow_cfg)
            .expect("valid cloud shadow projection");

        let center_uv = proj.project_world_to_uv(anchor);
        assert!((center_uv[0] - 0.5).abs() < 1e-5);
        assert!((center_uv[1] - 0.5).abs() < 1e-5);

        let eff_sun = [
            proj.sun_dir_and_min_transmittance[0],
            proj.sun_dir_and_min_transmittance[1],
            proj.sun_dir_and_min_transmittance[2],
        ];
        let p0 = [1_500.0, 10.0, -2_300.0];
        let p1 = [
            p0[0] + eff_sun[0] * 3_200.0,
            p0[1] + eff_sun[1] * 3_200.0,
            p0[2] + eff_sun[2] * 3_200.0,
        ];
        let uv0 = proj.project_world_to_uv(p0);
        let uv1 = proj.project_world_to_uv(p1);
        assert!((uv0[0] - uv1[0]).abs() < 1e-4, "uv0={uv0:?}, uv1={uv1:?}");
        assert!((uv0[1] - uv1[1]).abs() < 1e-4, "uv0={uv0:?}, uv1={uv1:?}");

        assert!((proj.evaluate_edge_fade([0.5, 0.5]) - 1.0).abs() < 1e-6);
        assert!(proj.evaluate_edge_fade([0.0, 0.5]) <= 1e-6);
        assert!(proj.evaluate_edge_fade([1.0, 0.5]) <= 1e-6);
        assert!(proj.evaluate_edge_fade([0.5, 0.0]) <= 1e-6);
        assert!(proj.evaluate_edge_fade([0.5, 1.0]) <= 1e-6);

        let center_t = proj.evaluate_shadow_transmittance([0.5, 0.5], 2.0);
        let border_t = proj.evaluate_shadow_transmittance([0.0, 0.5], 2.0);
        assert!(center_t < 0.50 && center_t >= shadow_cfg.min_transmittance);
        assert!((border_t - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cloud_shadow_attach_validates_plan_and_respects_disabled_flag() {
        let part = VolumetricCloudPart::new(VolumetricCloudConfig::lavapipe_ci())
            .expect("valid cloud part");
        let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let bindless = VolumetricCloudShadowBindlessHandles {
            uniform_buffer: BindlessBufferHandle::INVALID,
            noise: VolumetricCloudNoiseHandles {
                shape_noise_3d: BindlessTexture3dHandle::INVALID,
                detail_noise_3d: BindlessTexture3dHandle::INVALID,
                weather_map_2d: BindlessTextureHandle::INVALID,
                repeat_sampler: BindlessSamplerHandle::INVALID,
                clamp_sampler: BindlessSamplerHandle::INVALID,
            },
            out_shadow_rw: BindlessStorageImage2dHandle::INVALID,
        };

        let mut disabled_cfg = shadow_cfg.clone();
        disabled_cfg.enabled = false;
        let initial_canvases = plan.canvases.len();
        let skipped = part
            .attach_shadow_map(
                &mut plan,
                &disabled_cfg,
                [0.0, 0.0, 0.0],
                [0.15, 0.92, -0.36],
                bindless,
            )
            .expect("disabled shadow attach succeeds");
        assert!(skipped.is_none());
        assert_eq!(plan.canvases.len(), initial_canvases);

        let outputs = part
            .attach_shadow_map(
                &mut plan,
                &shadow_cfg,
                [0.0, 0.0, 0.0],
                [0.15, 0.92, -0.36],
                bindless,
            )
            .expect("enabled shadow attach succeeds")
            .expect("enabled shadow outputs");
        assert_eq!(outputs.pass_name, "volumetric_cloud_shadow");
        assert_eq!(outputs.shadow_extent, [128, 128]);
        assert_eq!(outputs.dispatch_groups, [16, 16, 1]);
        assert!(!VolumetricCloudPart::shadow_shader_spirv().is_empty());
        assert!(plan.validate().is_ok());

        let coupling = SkyAtmosphereConfig::noon().to_coupling_params();
        let adapted = VolumetricCloudAtmosphereInput::from_sky_coupling(&coupling);
        assert!(adapted.validate().is_ok());
    }

    #[test]
    fn cloud_shadow_consumer_uniform_binding_and_cpu_eval() {
        let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
        let proj = VolumetricCloudShadowProjection::from_anchor_and_sun(
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            &shadow_cfg,
        )
        .expect("valid projection");

        let disabled = VolumetricCloudShadowConsumerUniform::disabled();
        assert!(!disabled.is_enabled());
        assert!((disabled.evaluate_cpu([0.0, 0.0, 0.0], 0.2) - 1.0).abs() < 1e-6);

        let enabled = VolumetricCloudShadowConsumerUniform::new(proj, 17, 3, 1.0)
            .expect("valid consumer uniform");
        assert!(enabled.is_enabled());
        let center = enabled.evaluate_cpu([0.0, 0.0, 0.0], 0.25);
        assert!((center - 0.25).abs() < 1e-6);
        let outside = enabled.evaluate_cpu([100_000.0, 0.0, 0.0], 0.25);
        assert!((outside - 1.0).abs() < 1e-6);

        let zero_int = VolumetricCloudShadowConsumerUniform::new(proj, 17, 3, 0.0)
            .expect("zero intensity consumer uniform");
        assert!(!zero_int.is_enabled());
        assert!((zero_int.evaluate_cpu([0.0, 0.0, 0.0], 0.25) - 1.0).abs() < 1e-6);
        assert!(VolumetricCloudShadowConsumerUniform::new(proj, 17, 3, 1.5).is_err());

        let base_env = EnvironmentConstants::zeroed();
        let bound_env = VolumetricCloudShadowConsumerUniform::apply_to_environment(base_env, 42);
        assert_ne!(bound_env.flags & ENVIRONMENT_FLAG_CLOUD_SHADOW, 0);
        assert_eq!(bound_env._pad0, 42);
        let cleared_env = VolumetricCloudShadowConsumerUniform::clear_from_environment(bound_env);
        assert_eq!(cleared_env.flags & ENVIRONMENT_FLAG_CLOUD_SHADOW, 0);
        assert_eq!(cleared_env._pad0, 0);
    }
}
