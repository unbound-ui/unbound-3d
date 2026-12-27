use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace, HeightFogConfig};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, ComputePipelineDesc, DepthState, DispatchComputeCommand,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, HistoryResetReason, LoadOp, PassCommand,
    PassDesc, PassKind, PassQueueHint, PassResourceAccess, PassResourceBinding, PolygonMode,
    PrimitiveTopology, RenderError, RenderResult, ShaderBindingDesc, ShaderBindingKind,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage,
    StencilState, StoreOp, StrategyFramePlan, VertexInputLayout,
};

use crate::passes::ddgi::{
    DDGI_INVALID_HANDLE, DDGI_IRRADIANCE_BINDING_FLAG_VALID, DdgiIrradianceVolumeBinding,
};
use crate::passes::height_fog::{HeightFogEvalCpu, eval_height_fog_cpu, eval_sky_horizon_fog_cpu};
use crate::passes::shaders_spv::FULLSCREEN_UV_VERT_SPV;
use crate::passes::volumetric_fog_spv::{
    VOLUMETRIC_FOG_COMPOSITE_FRAG_SPV, VOLUMETRIC_FOG_INJECT_COMP_SPV,
    VOLUMETRIC_FOG_INTEGRATE_COMP_SPV,
};

pub const VOLUMETRIC_FOG_INJECT_WORKGROUP_SIZE: [u32; 3] = [8, 8, 4];
pub const VOLUMETRIC_FOG_INTEGRATE_WORKGROUP_SIZE: [u32; 3] = [8, 8, 1];
pub const VOLUMETRIC_FOG_BYTES_PER_VOXEL: u64 = 8;
pub const VOLUMETRIC_FOG_VOLUME_COUNT: u64 = 3;
pub const VOLUMETRIC_FOG_NOISE_DIM: u32 = 64;
pub const VOLUMETRIC_FOG_NOISE_BYTES: u64 = 64 * 64 * 64;

pub const VOLUMETRIC_FOG_DEFAULT_NEAR: f32 = 0.1;
pub const VOLUMETRIC_FOG_DEFAULT_FAR: f32 = 120.0;
pub const VOLUMETRIC_FOG_DEFAULT_HISTORY_WEIGHT: f32 = 0.9;
pub const VOLUMETRIC_FOG_DEFAULT_PHASE_G: f32 = 0.5;
pub const VOLUMETRIC_FOG_DEFAULT_EXTINCTION_SCALE: f32 = 1.0;
pub const VOLUMETRIC_FOG_DEFAULT_GI_INDIRECT_WEIGHT: f32 = 0.0;
pub const VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT: f32 = 4.0;

pub const VOLUMETRIC_FOG_FLAG_ENABLED: u32 = 1 << 0;
pub const VOLUMETRIC_FOG_FLAG_USE_CSM: u32 = 1 << 1;
pub const VOLUMETRIC_FOG_FLAG_USE_NOISE: u32 = 1 << 2;
pub const VOLUMETRIC_FOG_FLAG_DISTANT_HEIGHT_FOG: u32 = 1 << 3;
pub const VOLUMETRIC_FOG_FLAG_USE_DDGI: u32 = 1 << 4;
pub const VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW: u32 = 1 << 5;
pub const VOLUMETRIC_FOG_INVALID_HANDLE: u32 = u32::MAX;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum VolumetricFogTier {
    LavapipeCi,
    Preview,
    #[default]
    Studio,
    Ultra,
}

impl VolumetricFogTier {
    #[must_use]
    pub const fn grid_dims(self) -> [u32; 3] {
        match self {
            Self::LavapipeCi => [64, 36, 32],
            Self::Preview => [96, 54, 48],
            Self::Studio => [160, 90, 64],
            Self::Ultra => [240, 135, 128],
        }
    }

    #[must_use]
    pub const fn voxel_count(self) -> u64 {
        let [w, h, d] = self.grid_dims();
        (w as u64) * (h as u64) * (d as u64)
    }

    #[must_use]
    pub const fn single_volume_bytes(self) -> u64 {
        self.voxel_count() * VOLUMETRIC_FOG_BYTES_PER_VOXEL
    }

    #[must_use]
    pub const fn total_volume_bytes(self) -> u64 {
        self.single_volume_bytes() * VOLUMETRIC_FOG_VOLUME_COUNT
    }

    #[must_use]
    pub const fn inject_dispatch_groups(self) -> [u32; 3] {
        let [w, h, d] = self.grid_dims();
        [
            w.div_ceil(VOLUMETRIC_FOG_INJECT_WORKGROUP_SIZE[0]),
            h.div_ceil(VOLUMETRIC_FOG_INJECT_WORKGROUP_SIZE[1]),
            d.div_ceil(VOLUMETRIC_FOG_INJECT_WORKGROUP_SIZE[2]),
        ]
    }

    #[must_use]
    pub const fn integrate_dispatch_groups(self) -> [u32; 3] {
        let [w, h, _] = self.grid_dims();
        [
            w.div_ceil(VOLUMETRIC_FOG_INTEGRATE_WORKGROUP_SIZE[0]),
            h.div_ceil(VOLUMETRIC_FOG_INTEGRATE_WORKGROUP_SIZE[1]),
            1,
        ]
    }

    #[must_use]
    pub const fn max_directional_lights(self) -> u32 {
        match self {
            Self::LavapipeCi | Self::Preview => 1,
            Self::Studio => 2,
            Self::Ultra => 4,
        }
    }

    #[must_use]
    pub const fn max_local_lights(self) -> u32 {
        match self {
            Self::LavapipeCi => 8,
            Self::Preview => 12,
            Self::Studio => 24,
            Self::Ultra => 48,
        }
    }

    #[must_use]
    pub const fn csm_enabled_by_default(self) -> bool {
        !matches!(self, Self::Preview)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum FogMode {
    #[default]
    AnalyticOnly,
    VolumetricOnly,
    VolumetricWithDistantHeightFog {
        fog_far: f32,
    },
}

impl FogMode {
    #[must_use]
    pub const fn uses_volumetric(self) -> bool {
        !matches!(self, Self::AnalyticOnly)
    }

    #[must_use]
    pub const fn uses_distant_height_fog(self) -> bool {
        matches!(self, Self::VolumetricWithDistantHeightFog { .. })
    }

    #[must_use]
    pub fn effective_distant_start(self, height_fog_start: f32) -> Option<f32> {
        let safe_start = if height_fog_start.is_finite() {
            height_fog_start.max(0.0)
        } else {
            0.0
        };
        match self {
            Self::AnalyticOnly => Some(safe_start),
            Self::VolumetricOnly => None,
            Self::VolumetricWithDistantHeightFog { fog_far } => {
                let safe_far = if fog_far.is_finite() {
                    fog_far.max(0.0)
                } else {
                    0.0
                };
                Some(safe_start.max(safe_far))
            }
        }
    }

    #[must_use]
    pub fn effective_height_fog_config(self, base: &HeightFogConfig) -> Option<HeightFogConfig> {
        let effective_start = self.effective_distant_start(base.start_distance)?;
        let mut cfg = base.sanitized();
        cfg.start_distance = effective_start;
        Some(cfg)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VolumetricFogConfig {
    pub enabled: bool,
    pub tier: VolumetricFogTier,
    pub fog_mode: FogMode,
    pub fog_near: f32,
    pub fog_far: f32,
    pub history_weight: f32,
    pub phase_g: f32,
    pub extinction_scale: f32,
    #[serde(default)]
    pub gi_indirect_weight: f32,
    pub use_csm: bool,
    pub use_noise: bool,
    pub inscatter_tint: [f32; 3],
    pub transmittance_floor: f32,
    pub inject_pass_name: String,
    pub integrate_pass_name: String,
    pub composite_pass_name: String,
    pub history_volume_canvas_name: String,
    pub scatter_volume_canvas_name: String,
    pub output_hdr_canvas_name: String,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for VolumetricFogConfig {
    fn default() -> Self {
        Self::for_tier(VolumetricFogTier::Studio)
    }
}

impl VolumetricFogConfig {
    #[must_use]
    pub fn for_tier(tier: VolumetricFogTier) -> Self {
        Self {
            enabled: true,
            tier,
            fog_mode: FogMode::VolumetricWithDistantHeightFog {
                fog_far: VOLUMETRIC_FOG_DEFAULT_FAR,
            },
            fog_near: VOLUMETRIC_FOG_DEFAULT_NEAR,
            fog_far: VOLUMETRIC_FOG_DEFAULT_FAR,
            history_weight: VOLUMETRIC_FOG_DEFAULT_HISTORY_WEIGHT,
            phase_g: VOLUMETRIC_FOG_DEFAULT_PHASE_G,
            extinction_scale: VOLUMETRIC_FOG_DEFAULT_EXTINCTION_SCALE,
            gi_indirect_weight: VOLUMETRIC_FOG_DEFAULT_GI_INDIRECT_WEIGHT,
            use_csm: tier.csm_enabled_by_default(),
            use_noise: false,
            inscatter_tint: [1.0, 1.0, 1.0],
            transmittance_floor: 0.0,
            inject_pass_name: "volumetric_fog_inject".to_owned(),
            integrate_pass_name: "volumetric_fog_integrate".to_owned(),
            composite_pass_name: "volumetric_fog_composite".to_owned(),
            history_volume_canvas_name: "volumetric_fog_history".to_owned(),
            scatter_volume_canvas_name: "volumetric_fog_scatter".to_owned(),
            output_hdr_canvas_name: "scene_hdr_volumetric_fog".to_owned(),
            side_effect: false,
            capture_output: true,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.inject_pass_name.is_empty()
            || self.integrate_pass_name.is_empty()
            || self.composite_pass_name.is_empty()
        {
            return Err(RenderError::InvalidInput(
                "volumetric fog pass names must not be empty".to_owned(),
            ));
        }
        if self.history_volume_canvas_name.is_empty()
            || self.scatter_volume_canvas_name.is_empty()
            || self.output_hdr_canvas_name.is_empty()
        {
            return Err(RenderError::InvalidInput(
                "volumetric fog canvas names must not be empty".to_owned(),
            ));
        }
        if !self.fog_near.is_finite()
            || !self.fog_far.is_finite()
            || self.fog_near <= 0.0
            || self.fog_far <= self.fog_near
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog depth range [{}, {}] must satisfy 0 < near < far",
                self.fog_near, self.fog_far
            )));
        }
        if !self.history_weight.is_finite() || !(0.0..=0.99).contains(&self.history_weight) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog history_weight must be in [0.0, 0.99], got {}",
                self.history_weight
            )));
        }
        if !self.phase_g.is_finite() || !(-0.95..=0.95).contains(&self.phase_g) {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog phase_g must be in [-0.95, 0.95], got {}",
                self.phase_g
            )));
        }
        if !self.extinction_scale.is_finite() || self.extinction_scale < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog extinction_scale must be non-negative and finite, got {}",
                self.extinction_scale
            )));
        }
        if !self.gi_indirect_weight.is_finite()
            || !(0.0..=VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT).contains(&self.gi_indirect_weight)
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog gi_indirect_weight must be in [0.0, {VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT}], got {}",
                self.gi_indirect_weight
            )));
        }
        if !self.transmittance_floor.is_finite() || !(0.0..=1.0).contains(&self.transmittance_floor)
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog transmittance_floor must be in [0.0, 1.0], got {}",
                self.transmittance_floor
            )));
        }
        if let FogMode::VolumetricWithDistantHeightFog { fog_far } = self.fog_mode
            && (!fog_far.is_finite() || fog_far <= self.fog_near)
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog distant handoff fog_far must be > fog_near, got {fog_far}"
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn flags_bits(&self) -> u32 {
        let mut flags = 0_u32;
        if self.enabled && self.fog_mode.uses_volumetric() {
            flags |= VOLUMETRIC_FOG_FLAG_ENABLED;
        }
        if self.use_csm {
            flags |= VOLUMETRIC_FOG_FLAG_USE_CSM;
        }
        if self.use_noise {
            flags |= VOLUMETRIC_FOG_FLAG_USE_NOISE;
        }
        if self.fog_mode.uses_distant_height_fog() {
            flags |= VOLUMETRIC_FOG_FLAG_DISTANT_HEIGHT_FOG;
        }
        if self.gi_indirect_weight > 0.0 {
            flags |= VOLUMETRIC_FOG_FLAG_USE_DDGI;
        }
        flags
    }

    #[must_use]
    pub fn build_uniform(
        &self,
        camera_near: f32,
        scatter_tex_handle: u32,
        history_prev_handle: u32,
        noise_tex_handle: u32,
    ) -> VolumetricFogUniform {
        let [w, h, d] = self.tier.grid_dims();
        let z_near = camera_near.max(self.fog_near).max(1e-4);
        let z_far = match self.fog_mode {
            FogMode::VolumetricWithDistantHeightFog { fog_far } => fog_far.max(z_near + 1e-3),
            FogMode::AnalyticOnly | FogMode::VolumetricOnly => self.fog_far.max(z_near + 1e-3),
        };
        let log_ratio = (z_far / z_near).ln().max(1e-6);
        let distant_start = match self.fog_mode {
            FogMode::VolumetricWithDistantHeightFog { fog_far } => fog_far.max(z_near),
            FogMode::AnalyticOnly | FogMode::VolumetricOnly => z_far,
        };
        VolumetricFogUniform {
            grid_dims_and_inv_depth: [w as f32, h as f32, d as f32, 1.0 / (d as f32)],
            depth_params: [z_near, z_far, log_ratio, 1.0 / log_ratio],
            handle_and_flags: [
                scatter_tex_handle,
                history_prev_handle,
                noise_tex_handle,
                self.flags_bits(),
            ],
            blend_params: [
                self.history_weight,
                self.phase_g,
                self.extinction_scale,
                distant_start,
            ],
        }
    }

    #[must_use]
    pub fn build_uniform_with_cloud_shadow(
        &self,
        camera_near: f32,
        scatter_tex_handle: u32,
        history_prev_handle: u32,
        noise_tex_handle: u32,
        cloud_shadow_binding_buf_handle: u32,
    ) -> VolumetricFogUniform {
        self.build_uniform(
            camera_near,
            scatter_tex_handle,
            history_prev_handle,
            noise_tex_handle,
        )
        .with_cloud_shadow_binding_buf(cloud_shadow_binding_buf_handle)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricFogUniform {
    pub grid_dims_and_inv_depth: [f32; 4],
    pub depth_params: [f32; 4],
    pub handle_and_flags: [u32; 4],
    pub blend_params: [f32; 4],
}

const _: () = {
    assert!(size_of::<VolumetricFogUniform>() == 64);
    assert!(offset_of!(VolumetricFogUniform, grid_dims_and_inv_depth) == 0);
    assert!(offset_of!(VolumetricFogUniform, depth_params) == 16);
    assert!(offset_of!(VolumetricFogUniform, handle_and_flags) == 32);
    assert!(offset_of!(VolumetricFogUniform, blend_params) == 48);
};

impl VolumetricFogUniform {
    #[must_use]
    pub const fn with_cloud_shadow_binding_buf(
        mut self,
        cloud_shadow_binding_buf_handle: u32,
    ) -> Self {
        if cloud_shadow_binding_buf_handle != VOLUMETRIC_FOG_INVALID_HANDLE {
            self.handle_and_flags[1] = cloud_shadow_binding_buf_handle;
            self.handle_and_flags[3] |= VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW;
        } else {
            self.handle_and_flags[3] &= !VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW;
        }
        self
    }

    #[must_use]
    pub const fn cloud_shadow_binding_buf_handle(&self) -> u32 {
        if (self.handle_and_flags[3] & VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW) != 0 {
            self.handle_and_flags[1]
        } else {
            VOLUMETRIC_FOG_INVALID_HANDLE
        }
    }

    #[must_use]
    pub const fn uses_cloud_shadow(&self) -> bool {
        (self.handle_and_flags[3] & VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW) != 0
            && self.handle_and_flags[1] != VOLUMETRIC_FOG_INVALID_HANDLE
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricFogDispatchPC {
    pub frame_and_budgets: [u32; 4],
    pub jitter_and_dt: [f32; 4],
}

const _: () = {
    assert!(size_of::<VolumetricFogDispatchPC>() == 32);
    assert!(offset_of!(VolumetricFogDispatchPC, frame_and_budgets) == 0);
    assert!(offset_of!(VolumetricFogDispatchPC, jitter_and_dt) == 16);
};

impl VolumetricFogDispatchPC {
    #[must_use]
    pub fn build(
        tier: VolumetricFogTier,
        frame_index: u32,
        history_reset: HistoryResetReason,
        dt: f32,
    ) -> Self {
        let jitter = volumetric_fog_halton_3d_cpu(frame_index);
        let safe_dt = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        Self {
            frame_and_budgets: [
                frame_index,
                history_reset.bits(),
                tier.max_directional_lights(),
                tier.max_local_lights(),
            ],
            jitter_and_dt: [jitter[0], jitter[1], jitter[2], safe_dt],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricFogInjectPushConstants {
    pub dispatch: VolumetricFogDispatchPC,
    pub buf_handles: [u32; 4],
    pub aux_handles: [u32; 4],
    pub extra_handles: [u32; 4],
}

const _: () = {
    assert!(size_of::<VolumetricFogInjectPushConstants>() == 80);
};

impl VolumetricFogInjectPushConstants {
    #[must_use]
    pub const fn with_ddgi_coupling_buf(mut self, ddgi_coupling_buf_handle: u32) -> Self {
        self.extra_handles[3] = ddgi_coupling_buf_handle;
        self
    }

    #[must_use]
    pub const fn ddgi_coupling_buf_handle(&self) -> u32 {
        self.extra_handles[3]
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricFogDdgiCouplingUniform {
    pub volume_params_buf_handle: u32,
    pub probe_meta_buf_handle: u32,
    pub irradiance_tex_handle: u32,
    pub visibility_tex_handle: u32,
    pub linear_sampler_handle: u32,
    pub flags: u32,
    pub gi_indirect_weight: f32,
    pub _pad0: f32,
}

const _: () = {
    assert!(size_of::<VolumetricFogDdgiCouplingUniform>() == 32);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, volume_params_buf_handle) == 0);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, probe_meta_buf_handle) == 4);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, irradiance_tex_handle) == 8);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, visibility_tex_handle) == 12);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, linear_sampler_handle) == 16);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, flags) == 20);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, gi_indirect_weight) == 24);
    assert!(offset_of!(VolumetricFogDdgiCouplingUniform, _pad0) == 28);
};

impl VolumetricFogDdgiCouplingUniform {
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            volume_params_buf_handle: DDGI_INVALID_HANDLE,
            probe_meta_buf_handle: DDGI_INVALID_HANDLE,
            irradiance_tex_handle: DDGI_INVALID_HANDLE,
            visibility_tex_handle: DDGI_INVALID_HANDLE,
            linear_sampler_handle: DDGI_INVALID_HANDLE,
            flags: 0,
            gi_indirect_weight: 0.0,
            _pad0: 0.0,
        }
    }

    pub fn from_ddgi_binding(
        binding: &DdgiIrradianceVolumeBinding,
        gi_indirect_weight: f32,
    ) -> RenderResult<Self> {
        binding.validate()?;
        if !gi_indirect_weight.is_finite()
            || !(0.0..=VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT).contains(&gi_indirect_weight)
        {
            return Err(RenderError::InvalidInput(format!(
                "volumetric fog gi_indirect_weight must be in [0.0, {VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT}], got {gi_indirect_weight}"
            )));
        }
        let flags = if gi_indirect_weight > 0.0 {
            binding.flags | DDGI_IRRADIANCE_BINDING_FLAG_VALID
        } else {
            binding.flags & !DDGI_IRRADIANCE_BINDING_FLAG_VALID
        };
        Ok(Self {
            volume_params_buf_handle: binding.volume_params_buf_handle,
            probe_meta_buf_handle: binding.probe_meta_buf_handle,
            irradiance_tex_handle: binding.irradiance_tex_handle,
            visibility_tex_handle: binding.visibility_tex_handle,
            linear_sampler_handle: binding.linear_sampler_handle,
            flags,
            gi_indirect_weight,
            _pad0: 0.0,
        })
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricFogIntegratePushConstants {
    pub fog_ubo_buf: u32,
    pub src_rw3d_handle: u32,
    pub dst_rw3d_handle: u32,
    pub flags: u32,
    pub grid_w: u32,
    pub grid_h: u32,
    pub grid_d: u32,
    pub _pad0: u32,
}

const _: () = {
    assert!(size_of::<VolumetricFogIntegratePushConstants>() == 32);
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricFogCompositePushConstants {
    pub tex_handles: [u32; 4],
    pub buf_handles: [u32; 4],
    pub tint_and_floor: [f32; 4],
}

const _: () = {
    assert!(size_of::<VolumetricFogCompositePushConstants>() == 48);
};

#[inline]
#[must_use]
pub fn volumetric_fog_depth_to_slice_w_cpu(linear_depth: f32, z_near: f32, z_far: f32) -> f32 {
    let near = z_near.max(1e-4);
    let far = z_far.max(near + 1e-3);
    let clamped = linear_depth.clamp(near, far);
    let inv_log_ratio = 1.0 / (far / near).ln();
    ((clamped / near).ln() * inv_log_ratio).clamp(0.0, 1.0)
}

#[inline]
#[must_use]
pub fn volumetric_fog_slice_w_to_depth_cpu(slice_w: f32, z_near: f32, z_far: f32) -> f32 {
    let near = z_near.max(1e-4);
    let far = z_far.max(near + 1e-3);
    let log_ratio = (far / near).ln();
    near * (slice_w.clamp(0.0, 1.0) * log_ratio).exp()
}

#[inline]
#[must_use]
pub fn volumetric_fog_depth_to_slice_index_cpu(
    linear_depth: f32,
    z_near: f32,
    z_far: f32,
    slice_count: u32,
) -> f32 {
    volumetric_fog_depth_to_slice_w_cpu(linear_depth, z_near, z_far) * (slice_count.max(1) as f32)
}

#[inline]
#[must_use]
pub fn volumetric_fog_slice_index_to_depth_cpu(
    slice_k: f32,
    z_near: f32,
    z_far: f32,
    slice_count: u32,
) -> f32 {
    let inv_d = 1.0 / (slice_count.max(1) as f32);
    volumetric_fog_slice_w_to_depth_cpu(slice_k * inv_d, z_near, z_far)
}

#[inline]
#[must_use]
pub fn volumetric_fog_halton_cpu(index_1based: u32, base_val: u32) -> f32 {
    let safe_base = base_val.max(2);
    let mut f = 1.0_f32;
    let mut r = 0.0_f32;
    let mut i = index_1based;
    while i > 0 {
        f /= safe_base as f32;
        r += f * ((i % safe_base) as f32);
        i /= safe_base;
    }
    r
}

#[inline]
#[must_use]
pub fn volumetric_fog_halton_3d_cpu(frame_index: u32) -> [f32; 3] {
    let idx = (frame_index % 16) + 1;
    [
        volumetric_fog_halton_cpu(idx, 2) - 0.5,
        volumetric_fog_halton_cpu(idx, 3) - 0.5,
        volumetric_fog_halton_cpu(idx, 5) - 0.5,
    ]
}

#[inline]
#[must_use]
pub fn volumetric_fog_henyey_greenstein_cpu(cos_theta: f32, g: f32) -> f32 {
    let safe_g = g.clamp(-0.95, 0.95);
    let g2 = safe_g * safe_g;
    let denom = (1.0 + g2 - 2.0 * safe_g * cos_theta.clamp(-1.0, 1.0)).max(1e-4);
    (1.0 - g2) / (4.0 * core::f32::consts::PI * denom.powf(1.5))
}

#[inline]
#[must_use]
fn sanitize_scalar(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 65000.0)
    } else {
        0.0
    }
}

#[inline]
#[must_use]
fn sanitize_rgb(rgb: [f32; 3]) -> [f32; 3] {
    [
        sanitize_scalar(rgb[0]),
        sanitize_scalar(rgb[1]),
        sanitize_scalar(rgb[2]),
    ]
}

#[inline]
#[must_use]
pub fn volumetric_fog_ddgi_inscatter_cpu(
    irradiance_rgb: [f32; 3],
    confidence: f32,
    gi_indirect_weight: f32,
) -> [f32; 3] {
    let safe_irr = sanitize_rgb(irradiance_rgb);
    let safe_conf = sanitize_scalar(confidence).clamp(0.0, 1.0);
    let safe_weight =
        sanitize_scalar(gi_indirect_weight).clamp(0.0, VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT);
    let scale = (safe_weight * safe_conf) / core::f32::consts::PI;
    [
        sanitize_scalar(safe_irr[0] * scale),
        sanitize_scalar(safe_irr[1] * scale),
        sanitize_scalar(safe_irr[2] * scale),
    ]
}

#[inline]
#[must_use]
pub fn volumetric_fog_integrate_slice_cpu(
    accum_scatter: [f32; 3],
    accum_transmittance: f32,
    slice_scatter: [f32; 3],
    slice_sigma_t: f32,
    slice_thickness: f32,
) -> [f32; 4] {
    let sigma_t = sanitize_scalar(slice_sigma_t);
    let dt = sanitize_scalar(slice_thickness);
    let safe_scatter = sanitize_rgb(slice_scatter);
    let slice_trans = (-(sigma_t * dt).clamp(0.0, 60.0)).exp();
    let weight = if sigma_t > 1e-5 {
        (1.0 - slice_trans) / sigma_t
    } else {
        dt
    };
    let safe_t = sanitize_scalar(accum_transmittance).clamp(0.0, 1.0);
    [
        sanitize_scalar(accum_scatter[0] + safe_t * safe_scatter[0] * weight),
        sanitize_scalar(accum_scatter[1] + safe_t * safe_scatter[1] * weight),
        sanitize_scalar(accum_scatter[2] + safe_t * safe_scatter[2] * weight),
        (safe_t * slice_trans).clamp(0.0, 1.0),
    ]
}

#[inline]
#[must_use]
pub fn apply_volumetric_fog_cpu(scene_rgb: [f32; 3], fog_scatter_trans: [f32; 4]) -> [f32; 3] {
    let s = sanitize_rgb(scene_rgb);
    let f = sanitize_rgb([
        fog_scatter_trans[0],
        fog_scatter_trans[1],
        fog_scatter_trans[2],
    ]);
    let t = sanitize_scalar(fog_scatter_trans[3]).clamp(0.0, 1.0);
    [s[0] * t + f[0], s[1] * t + f[1], s[2] * t + f[2]]
}

#[inline]
#[must_use]
pub fn apply_volumetric_fog_premultiplied_cpu(
    premul_rgba: [f32; 4],
    fog_scatter_trans: [f32; 4],
) -> [f32; 4] {
    let s = sanitize_rgb([premul_rgba[0], premul_rgba[1], premul_rgba[2]]);
    let a = sanitize_scalar(premul_rgba[3]).clamp(0.0, 1.0);
    let f = sanitize_rgb([
        fog_scatter_trans[0],
        fog_scatter_trans[1],
        fog_scatter_trans[2],
    ]);
    let t = sanitize_scalar(fog_scatter_trans[3]).clamp(0.0, 1.0);
    [
        s[0] * t + f[0] * a,
        s[1] * t + f[1] * a,
        s[2] * t + f[2] * a,
        a,
    ]
}

#[inline]
#[must_use]
pub fn apply_volumetric_fog_additive_cpu(
    additive_rgb: [f32; 3],
    fog_scatter_trans: [f32; 4],
) -> [f32; 3] {
    let s = sanitize_rgb(additive_rgb);
    let t = sanitize_scalar(fog_scatter_trans[3]).clamp(0.0, 1.0);
    [s[0] * t, s[1] * t, s[2] * t]
}

#[inline]
#[must_use]
pub fn apply_volumetric_fog_forward_cpu(
    surface_rgba: [f32; 4],
    fog_scatter_trans: [f32; 4],
) -> [f32; 4] {
    apply_volumetric_fog_premultiplied_cpu(surface_rgba, fog_scatter_trans)
}

#[inline]
#[must_use]
pub fn apply_volumetric_fog_stylized_cpu(
    scene_rgb: [f32; 3],
    fog_scatter_trans: [f32; 4],
    inscatter_tint: [f32; 3],
    transmittance_floor: f32,
) -> [f32; 3] {
    let s = sanitize_rgb(scene_rgb);
    let f = sanitize_rgb([
        fog_scatter_trans[0],
        fog_scatter_trans[1],
        fog_scatter_trans[2],
    ]);
    let tint = sanitize_rgb(inscatter_tint);
    let floor_t = sanitize_scalar(transmittance_floor).clamp(0.0, 1.0);
    let t = sanitize_scalar(fog_scatter_trans[3])
        .clamp(0.0, 1.0)
        .max(floor_t);
    [
        s[0] * t + f[0] * tint[0],
        s[1] * t + f[1] * tint[1],
        s[2] * t + f[2] * tint[2],
    ]
}

#[must_use]
pub fn eval_distant_height_fog_for_mode_cpu(
    mode: FogMode,
    world_pos: [f32; 3],
    cam_pos: [f32; 3],
    sun_dir: [f32; 3],
    base_config: &HeightFogConfig,
) -> HeightFogEvalCpu {
    match mode.effective_height_fog_config(base_config) {
        Some(cfg) => eval_height_fog_cpu(world_pos, cam_pos, sun_dir, &cfg),
        None => HeightFogEvalCpu {
            fog_factor: 0.0,
            fog_color: base_config.sanitized().fog_color,
        },
    }
}

#[must_use]
pub fn eval_sky_horizon_fog_for_mode_cpu(
    mode: FogMode,
    ray_dir: [f32; 3],
    cam_pos: [f32; 3],
    sun_dir: [f32; 3],
    base_config: &HeightFogConfig,
) -> HeightFogEvalCpu {
    match mode.effective_height_fog_config(base_config) {
        Some(cfg) => eval_sky_horizon_fog_cpu(ray_dir, cam_pos, sun_dir, &cfg),
        None => HeightFogEvalCpu {
            fog_factor: 0.0,
            fog_color: base_config.sanitized().fog_color,
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VolumetricFogInputs {
    pub scene_hdr: CanvasId,
    pub scene_depth: CanvasId,
    pub inject_push_constants: VolumetricFogInjectPushConstants,
    pub integrate_push_constants: VolumetricFogIntegratePushConstants,
    pub composite_push_constants: VolumetricFogCompositePushConstants,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VolumetricFogOutputs {
    pub inject_pass_name: String,
    pub integrate_pass_name: String,
    pub composite_pass_name: String,
    pub history_volume_canvas: CanvasId,
    pub scatter_volume_canvas: CanvasId,
    pub output_hdr_canvas: CanvasId,
    pub inject_pipeline: ShaderPipelineHandle,
    pub integrate_pipeline: ShaderPipelineHandle,
    pub composite_pipeline: ShaderPipelineHandle,
    pub grid_dims: [u32; 3],
    pub inject_dispatch_groups: [u32; 3],
    pub integrate_dispatch_groups: [u32; 3],
}

#[derive(Debug, Clone)]
pub struct VolumetricFogPart {
    config: VolumetricFogConfig,
}

impl VolumetricFogPart {
    pub fn new(config: VolumetricFogConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &VolumetricFogConfig {
        &self.config
    }

    #[must_use]
    pub const fn inject_shader_spirv() -> &'static [u32] {
        VOLUMETRIC_FOG_INJECT_COMP_SPV
    }

    #[must_use]
    pub const fn integrate_shader_spirv() -> &'static [u32] {
        VOLUMETRIC_FOG_INTEGRATE_COMP_SPV
    }

    #[must_use]
    pub const fn composite_shader_spirv() -> &'static [u32] {
        VOLUMETRIC_FOG_COMPOSITE_FRAG_SPV
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        inputs: VolumetricFogInputs,
        history_reset: HistoryResetReason,
        frame_index: u32,
        dt: f32,
    ) -> RenderResult<Option<VolumetricFogOutputs>> {
        if !self.config.enabled || !self.config.fog_mode.uses_volumetric() {
            return Ok(None);
        }
        if !inputs.scene_hdr.is_valid() || !inputs.scene_depth.is_valid() {
            return Err(RenderError::InvalidInput(
                "volumetric fog scene_hdr and scene_depth canvases must be valid".to_owned(),
            ));
        }

        let [grid_w, grid_h, grid_d] = self.config.tier.grid_dims();
        let history_volume_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.history_volume_canvas_name.clone(),
            dimension: CanvasDimension::D3 { depth: grid_d },
            format: CanvasFormat::Rgba16Float,
            extent: CanvasExtent::Absolute {
                width: grid_w,
                height: grid_h,
            },
            mip_levels: 1,
            msaa_samples: 1,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
            lifetime: CanvasLifetime::History,
        });
        let scatter_volume_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.scatter_volume_canvas_name.clone(),
            dimension: CanvasDimension::D3 { depth: grid_d },
            format: CanvasFormat::Rgba16Float,
            extent: CanvasExtent::Absolute {
                width: grid_w,
                height: grid_h,
            },
            mip_levels: 1,
            msaa_samples: 1,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
            lifetime: CanvasLifetime::Transient,
        });
        let output_hdr_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.output_hdr_canvas_name.clone(),
            dimension: CanvasDimension::D2,
            format: CanvasFormat::Rgba16Float,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
            lifetime: CanvasLifetime::Transient,
        });

        let inject_pc_size = size_of::<VolumetricFogInjectPushConstants>() as u32;
        let inject_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: VOLUMETRIC_FOG_INJECT_COMP_SPV.to_vec(),
                source_label: "volumetric_fog_inject.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: inject_pc_size,
                    workgroup_size: VOLUMETRIC_FOG_INJECT_WORKGROUP_SIZE,
                    bindings: vec![
                        ShaderBindingDesc {
                            set: 0,
                            binding: 0,
                            kind: ShaderBindingKind::SampledImage,
                            count: 1024,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 1,
                            kind: ShaderBindingKind::Sampler,
                            count: 64,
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
                            count: 128,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 7,
                            kind: ShaderBindingKind::StorageImage,
                            count: 128,
                            stage_mask: 0b100,
                        },
                    ],
                },
            },
            push_constant_size: inject_pc_size,
            workgroup_size: VOLUMETRIC_FOG_INJECT_WORKGROUP_SIZE,
        }));

        let integrate_pc_size = size_of::<VolumetricFogIntegratePushConstants>() as u32;
        let integrate_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "main".to_owned(),
                    spirv_words: VOLUMETRIC_FOG_INTEGRATE_COMP_SPV.to_vec(),
                    source_label: "volumetric_fog_integrate.comp".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: integrate_pc_size,
                        workgroup_size: VOLUMETRIC_FOG_INTEGRATE_WORKGROUP_SIZE,
                        bindings: vec![
                            ShaderBindingDesc {
                                set: 0,
                                binding: 2,
                                kind: ShaderBindingKind::StorageBuffer,
                                count: 1024,
                                stage_mask: 0b100,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 7,
                                kind: ShaderBindingKind::StorageImage,
                                count: 128,
                                stage_mask: 0b100,
                            },
                        ],
                    },
                },
                push_constant_size: integrate_pc_size,
                workgroup_size: VOLUMETRIC_FOG_INTEGRATE_WORKGROUP_SIZE,
            }));

        let composite_pc_size = size_of::<VolumetricFogCompositePushConstants>() as u32;
        let composite_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                vertex_shader: ShaderModuleDesc {
                    stage: ShaderStage::Vertex,
                    entry_point: "main".to_owned(),
                    spirv_words: FULLSCREEN_UV_VERT_SPV.to_vec(),
                    source_label: "fullscreen_uv.vert".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: 0,
                        workgroup_size: [1, 1, 1],
                        bindings: Vec::new(),
                    },
                },
                fragment_shader: Some(ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: VOLUMETRIC_FOG_COMPOSITE_FRAG_SPV.to_vec(),
                    source_label: "volumetric_fog_composite.frag".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: composite_pc_size,
                        workgroup_size: [1, 1, 1],
                        bindings: vec![
                            ShaderBindingDesc {
                                set: 0,
                                binding: 0,
                                kind: ShaderBindingKind::SampledImage,
                                count: 1024,
                                stage_mask: 0b010,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 1,
                                kind: ShaderBindingKind::Sampler,
                                count: 64,
                                stage_mask: 0b010,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 2,
                                kind: ShaderBindingKind::StorageBuffer,
                                count: 1024,
                                stage_mask: 0b010,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 5,
                                kind: ShaderBindingKind::SampledImage,
                                count: 128,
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
                blend_states: vec![BlendState::OPAQUE],
                color_formats: vec![CanvasFormat::Rgba16Float],
                depth_stencil_format: None,
                msaa_samples: 1,
                push_constant_size: composite_pc_size,
            }));

        let mut inject_pc = inputs.inject_push_constants;
        inject_pc.dispatch =
            VolumetricFogDispatchPC::build(self.config.tier, frame_index, history_reset, dt);

        let inject_groups = self.config.tier.inject_dispatch_groups();
        let integrate_groups = self.config.tier.integrate_dispatch_groups();

        plan.add_pass(PassDesc {
            name: self.config.inject_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding::new(
                    history_volume_canvas,
                    PassResourceAccess::HistoryPreviousRead,
                ),
                PassResourceBinding::new(history_volume_canvas, PassResourceAccess::StorageWrite),
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: false,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: inject_pipeline,
                push_constants: bytemuck::bytes_of(&inject_pc).to_vec(),
                group_count: inject_groups,
            })],
        });
        plan.set_pass_queue_hint(
            self.config.inject_pass_name.clone(),
            PassQueueHint::AsyncCompute,
        );

        let mut integrate_pc = inputs.integrate_push_constants;
        integrate_pc.grid_w = grid_w;
        integrate_pc.grid_h = grid_h;
        integrate_pc.grid_d = grid_d;

        plan.add_pass(PassDesc {
            name: self.config.integrate_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding::new(
                    history_volume_canvas,
                    PassResourceAccess::StorageReadWrite,
                ),
                PassResourceBinding::new(scatter_volume_canvas, PassResourceAccess::StorageWrite),
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: false,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: integrate_pipeline,
                push_constants: bytemuck::bytes_of(&integrate_pc).to_vec(),
                group_count: integrate_groups,
            })],
        });

        let mut composite_pc = inputs.composite_push_constants;
        composite_pc.tint_and_floor = [
            self.config.inscatter_tint[0],
            self.config.inscatter_tint[1],
            self.config.inscatter_tint[2],
            self.config.transmittance_floor,
        ];

        plan.add_pass(PassDesc {
            name: self.config.composite_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding::new(inputs.scene_hdr, PassResourceAccess::SampledRead),
                PassResourceBinding::new(inputs.scene_depth, PassResourceAccess::SampledRead),
                PassResourceBinding::new(scatter_volume_canvas, PassResourceAccess::SampledRead),
                PassResourceBinding::new(
                    output_hdr_canvas,
                    PassResourceAccess::ColorAttachmentWrite,
                ),
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: output_hdr_canvas,
                load_op: LoadOp::DontCare,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: composite_pipeline,
                primitive: DrawPrimitive::FullscreenTriangle,
                push_constants: bytemuck::bytes_of(&composite_pc).to_vec(),
            })],
        });

        Ok(Some(VolumetricFogOutputs {
            inject_pass_name: self.config.inject_pass_name.clone(),
            integrate_pass_name: self.config.integrate_pass_name.clone(),
            composite_pass_name: self.config.composite_pass_name.clone(),
            history_volume_canvas,
            scatter_volume_canvas,
            output_hdr_canvas,
            inject_pipeline,
            integrate_pipeline,
            composite_pipeline,
            grid_dims: [grid_w, grid_h, grid_d],
            inject_dispatch_groups: inject_groups,
            integrate_dispatch_groups: integrate_groups,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::ddgi::{
        DDGI_IRRADIANCE_BINDING_FLAG_HAS_PROBE_META,
        DDGI_IRRADIANCE_BINDING_FLAG_PROBE_RELOCATION_ENABLED, DdgiProbeRelocationConfig,
    };

    #[test]
    fn volumetric_fog_ddgi_coupling_defaults_backward_compatible() {
        let cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
        assert_eq!(cfg.gi_indirect_weight, 0.0);
        assert_eq!(cfg.flags_bits() & VOLUMETRIC_FOG_FLAG_USE_DDGI, 0);
        assert!(cfg.validate().is_ok());

        let mut enabled_cfg = cfg.clone();
        enabled_cfg.gi_indirect_weight = 1.25;
        assert_ne!(enabled_cfg.flags_bits() & VOLUMETRIC_FOG_FLAG_USE_DDGI, 0);
        assert!(enabled_cfg.validate().is_ok());

        let mut invalid_neg = cfg.clone();
        invalid_neg.gi_indirect_weight = -0.1;
        assert!(invalid_neg.validate().is_err());

        let mut invalid_over = cfg;
        invalid_over.gi_indirect_weight = VOLUMETRIC_FOG_MAX_GI_INDIRECT_WEIGHT + 0.5;
        assert!(invalid_over.validate().is_err());
    }

    #[test]
    fn volumetric_fog_ddgi_coupling_uniform_and_cpu_reference() {
        let binding = DdgiIrradianceVolumeBinding {
            volume_params_buf_handle: 21,
            probe_meta_buf_handle: 22,
            irradiance_tex_handle: 23,
            visibility_tex_handle: 24,
            linear_sampler_handle: 25,
            cascade_idx: 0,
            probe_counts: [8, 4, 8],
            probe_spacing_ws: [0.6, 0.6, 0.6],
            origin_ws: [-2.1, 0.2, -2.1],
            scroll_offset: [0, 0, 0],
            normal_bias: 0.06,
            view_bias: 0.09,
            relocation: DdgiProbeRelocationConfig::default(),
            flags: DDGI_IRRADIANCE_BINDING_FLAG_VALID
                | DDGI_IRRADIANCE_BINDING_FLAG_HAS_PROBE_META
                | DDGI_IRRADIANCE_BINDING_FLAG_PROBE_RELOCATION_ENABLED,
        };
        let ubo = VolumetricFogDdgiCouplingUniform::from_ddgi_binding(&binding, 1.5)
            .expect("valid coupling uniform");
        assert_eq!(ubo.volume_params_buf_handle, 21);
        assert_eq!(ubo.irradiance_tex_handle, 23);
        assert_ne!(ubo.flags & DDGI_IRRADIANCE_BINDING_FLAG_VALID, 0);
        assert!((ubo.gi_indirect_weight - 1.5).abs() < 1e-6);

        let zero_ubo = VolumetricFogDdgiCouplingUniform::from_ddgi_binding(&binding, 0.0)
            .expect("zero weight coupling uniform");
        assert_eq!(zero_ubo.flags & DDGI_IRRADIANCE_BINDING_FLAG_VALID, 0);

        let e0 = volumetric_fog_ddgi_inscatter_cpu([3.0, 1.5, 0.6], 1.0, 0.0);
        let e1 = volumetric_fog_ddgi_inscatter_cpu([3.0, 1.5, 0.6], 1.0, 0.5);
        let e2 = volumetric_fog_ddgi_inscatter_cpu([3.0, 1.5, 0.6], 1.0, 1.5);
        assert_eq!(e0, [0.0, 0.0, 0.0]);
        assert!(e1[0] > 0.0 && e2[0] > e1[0]);
        assert!((e2[0] / e1[0] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn volumetric_fog_cloud_shadow_binding_defaults_and_opt_in() {
        let cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
        let default_ubo = cfg.build_uniform(0.1, 1, 2, 3);
        assert!(!default_ubo.uses_cloud_shadow());
        assert_eq!(
            default_ubo.cloud_shadow_binding_buf_handle(),
            VOLUMETRIC_FOG_INVALID_HANDLE
        );
        assert_eq!(
            default_ubo.handle_and_flags[3] & VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW,
            0
        );

        let bound_ubo = cfg.build_uniform_with_cloud_shadow(0.1, 1, 2, 3, 29);
        assert!(bound_ubo.uses_cloud_shadow());
        assert_eq!(bound_ubo.cloud_shadow_binding_buf_handle(), 29);
        assert_ne!(
            bound_ubo.handle_and_flags[3] & VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW,
            0
        );

        let unbound_ubo = bound_ubo.with_cloud_shadow_binding_buf(VOLUMETRIC_FOG_INVALID_HANDLE);
        assert!(!unbound_ubo.uses_cloud_shadow());
        assert_eq!(
            unbound_ubo.cloud_shadow_binding_buf_handle(),
            VOLUMETRIC_FOG_INVALID_HANDLE
        );
    }
}
