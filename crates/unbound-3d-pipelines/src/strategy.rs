use serde::{Deserialize, Serialize};
use unbound_3d_core::{
    AntiAliasingConfig, AntiAliasingMode, DebugShadingMode, GpuLightBuffer, GtaoConfig,
    HeightFogConfig, RenderLayerMask, RenderQualityTier, SurfaceShadingFlags,
};
use unbound_3d_render::contract::strategy::ViewportRole;
use unbound_3d_render::math::camera_view_and_proj;
use unbound_3d_render::{
    BindlessBufferHandle, BindlessSamplerHandle, BindlessTextureHandle, CanvasDesc,
    CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage, ColorAttachmentDesc,
    DepthStencilAttachmentDesc, DrawCommand, HistoryResetReason, LoadOp, OutputColorContract,
    PassBufferAccess, PassBufferBinding, PassCommand, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, RenderError, RenderResult, RenderStrategy, ShaderPipelineDesc,
    ShaderPipelineHandle, StoreOp, StrategyFrameInput, StrategyFramePlan,
};

use crate::ibl_bake::{EnvironmentConstants, GiProbeBindings};
use crate::passes::anti_aliasing::{AntiAliasingPart, AntiAliasingPassConfig};
use crate::passes::bloom_tonemap::{BloomTonemapConfig, BloomTonemapPart, MAX_BLOOM_MIP_LEVELS};
use crate::passes::csm_shadow::{CsmPcfKernel, CsmShadowConfig, CsmShadowPart};
use crate::passes::ddgi::{DdgiPart, DdgiPassConfig, DdgiProbeRelocationConfig};
use crate::passes::decal_cluster::{
    DecalClusterConfig, DecalClusterCullPushConstants, DecalClusterPart,
};
use crate::passes::depth_normal_prepass::{
    DepthNormalIndirectBucket, DepthNormalPrepassConfig, DepthNormalPrepassPart,
    DepthNormalPrepassTarget, PrepassStencilWriteGroup,
};
use crate::passes::gpu_particles::{
    ComputeVfxBuffers, ComputeVfxConfig, ComputeVfxFrameParams, ComputeVfxPart,
};
use crate::passes::gtao::{GtaoCameraParams, GtaoPart, GtaoPassConfig};
use crate::passes::height_fog::{HeightFogPart, HeightFogPassConfig};
use crate::passes::hiz_occlusion_cull::{
    HiZCullBucketMeta, HiZCullBufferSet, HiZOcclusionCullConfig, HiZOcclusionCullPart,
    MdiBatchMeta, MdiCompactionBufferSet,
};
use crate::passes::hiz_pyramid::{HiZPyramidConfig, HiZPyramidPart};
use crate::passes::main_pbr_mdi::{MainPbrMdiBindings, MainPbrMdiPart};
use crate::passes::motion_vectors::{
    DynamicMotionDraw, MotionVectorsConfig, MotionVectorsFrameParams, MotionVectorsPart,
};
use crate::passes::scene_snapshot::{SceneSnapshotConfig, SceneSnapshotPart};
use crate::passes::sky_atmosphere::{
    SkyAtmosphereConfig, SkyAtmosphereCouplingParams, SkyAtmospherePart,
};
use crate::passes::ssgi::{SsgiConfig, SsgiFrameParams, SsgiInputs, SsgiPart};
use crate::passes::ssr::{SsrConfig, SsrFrameParams, SsrInputs, SsrPart};
use crate::passes::transparent_refraction::{
    TransparentHeightFogHook, TransparentRefractionConfig, TransparentRefractionMaterialParams,
    TransparentRefractionPart,
};
use crate::passes::visibility_buffer::{VisibilityBufferConfig, VisibilityBufferPart};
use crate::passes::volumetric_cloud::{
    VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE, VolumetricCloudAtmosphereInput,
    VolumetricCloudBindlessHandles, VolumetricCloudConfig, VolumetricCloudFrameInput,
    VolumetricCloudInputs, VolumetricCloudPart, VolumetricCloudShadowBindlessHandles,
    VolumetricCloudShadowConfig, VolumetricCloudShadowConsumerUniform,
    VolumetricCloudShadowProjection,
};
use crate::passes::volumetric_fog::{
    FogMode, VOLUMETRIC_FOG_FLAG_USE_DDGI, VOLUMETRIC_FOG_INVALID_HANDLE,
    VolumetricFogCompositePushConstants, VolumetricFogConfig, VolumetricFogInjectPushConstants,
    VolumetricFogInputs, VolumetricFogIntegratePushConstants, VolumetricFogPart,
    VolumetricFogUniform,
};
use crate::shadow_cascades::vsm::{VsmPageTableConfig, VsmPart};

pub const DEFAULT_PBR_STRATEGY_NAME: &str = "default_pbr";

const IDENTITY_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn mul_mat4_col_major(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0_f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] = a[0][row] * b[col][0]
                + a[1][row] * b[col][1]
                + a[2][row] * b[col][2]
                + a[3][row] * b[col][3];
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PbrGeometryPath {
    #[default]
    ClassicMainPbr,
    VisibilityBuffer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PbrShadowPath {
    #[default]
    Csm,
    Vsm,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefaultPbrConfig {
    pub quality_tier: RenderQualityTier,

    pub shadows_enabled: bool,

    pub debug_mode: DebugShadingMode,

    pub gtao: GtaoConfig,

    pub height_fog: HeightFogConfig,

    pub anti_aliasing: AntiAliasingConfig,

    pub transparent_refraction_enabled: bool,

    pub motion_vectors_enabled: bool,
}

impl Default for DefaultPbrConfig {
    fn default() -> Self {
        Self {
            quality_tier: RenderQualityTier::Studio,
            shadows_enabled: true,
            debug_mode: DebugShadingMode::SolidLit,
            gtao: GtaoConfig::default(),
            height_fog: HeightFogConfig::default(),
            anti_aliasing: AntiAliasingConfig::default(),
            transparent_refraction_enabled: false,
            motion_vectors_enabled: false,
        }
    }
}

impl DefaultPbrConfig {
    #[must_use]
    pub const fn effective_shadow_resolution(&self) -> u32 {
        if !self.shadows_enabled {
            return 0;
        }
        let settings = self.quality_tier.shadow_settings();
        if settings.enabled {
            settings.resolution
        } else {
            0
        }
    }

    #[must_use]
    pub const fn requested_msaa_samples(&self) -> u8 {
        match self.quality_tier {
            RenderQualityTier::Preview => 1,
            RenderQualityTier::Studio | RenderQualityTier::Ultra => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct R5HiZCullRuntime {
    pub buffers: HiZCullBufferSet,
    pub instance_buffer: BindlessBufferHandle,
    pub buckets: Vec<HiZCullBucketMeta>,
    pub instance_count: u32,
    pub roughness: f32,
    pub surface_flags: SurfaceShadingFlags,
}

#[derive(Debug, Clone, Copy)]
pub struct R5DdgiRuntime {
    pub cascade_idx: usize,
    pub probe_meta_buf: BindlessBufferHandle,
    pub ray_payload_buf: BindlessBufferHandle,
    pub active_list_buf: BindlessBufferHandle,
    pub trace_args_buf: BindlessBufferHandle,
    pub update_args_buf: BindlessBufferHandle,
    pub irradiance_atlas_extent: (u32, u32),
    pub visibility_atlas_extent: (u32, u32),
    pub shared_secondary_ddgi: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct R5VolumetricFogRuntime {
    pub inject_push_constants: VolumetricFogInjectPushConstants,
    pub integrate_push_constants: VolumetricFogIntegratePushConstants,
    pub composite_push_constants: VolumetricFogCompositePushConstants,
    pub history_reset: HistoryResetReason,
    pub frame_index: u32,
    pub dt: f32,
}

#[derive(Debug, Clone)]
pub struct R5VolumetricCloudRuntime {
    pub frame: VolumetricCloudFrameInput,
    pub bindless: VolumetricCloudBindlessHandles,
}

#[derive(Debug, Clone)]
pub struct R5ComputeVfxRuntime {
    pub buffers: ComputeVfxBuffers,
    pub params: ComputeVfxFrameParams,
}

#[derive(Debug, Clone)]
pub struct R6HiZMdiRuntime {
    pub mdi_buffers: MdiCompactionBufferSet,
    pub mdi_batches: Vec<MdiBatchMeta>,
    pub mdi_draw_indirect_buf: BindlessBufferHandle,
    pub mdi_batch_counters_buf: BindlessBufferHandle,
}

impl R6HiZMdiRuntime {
    #[must_use]
    pub fn new(
        mdi_buffers: MdiCompactionBufferSet,
        mdi_batches: Vec<MdiBatchMeta>,
        mdi_draw_indirect_buf: BindlessBufferHandle,
        mdi_batch_counters_buf: BindlessBufferHandle,
    ) -> Self {
        Self {
            mdi_buffers,
            mdi_batches,
            mdi_draw_indirect_buf,
            mdi_batch_counters_buf,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        self.mdi_buffers.validate()?;
        if !self.mdi_draw_indirect_buf.is_valid() || !self.mdi_batch_counters_buf.is_valid() {
            return Err(RenderError::InvalidInput(
                "R6HiZMdiRuntime requires valid mdi_draw_indirect_buf and mdi_batch_counters_buf"
                    .to_owned(),
            ));
        }
        if self.mdi_batches.is_empty() {
            return Err(RenderError::InvalidInput(
                "R6HiZMdiRuntime requires at least one MdiBatchMeta".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct R6VolumetricCloudShadowRuntime {
    pub shadow_handles: VolumetricCloudShadowBindlessHandles,
    pub shadow_world_center: [f32; 3],
    pub consumer_buf_handle: Option<BindlessBufferHandle>,
    pub shadow_tex_handle: Option<BindlessTextureHandle>,
    pub linear_sampler_handle: Option<BindlessSamplerHandle>,
    pub intensity_override: Option<f32>,
}

impl R6VolumetricCloudShadowRuntime {
    #[must_use]
    pub const fn new(
        shadow_handles: VolumetricCloudShadowBindlessHandles,
        shadow_world_center: [f32; 3],
    ) -> Self {
        Self {
            shadow_handles,
            shadow_world_center,
            consumer_buf_handle: None,
            shadow_tex_handle: None,
            linear_sampler_handle: None,
            intensity_override: None,
        }
    }

    #[must_use]
    pub const fn with_consumer_bindings(
        mut self,
        consumer_buf_handle: BindlessBufferHandle,
        shadow_tex_handle: BindlessTextureHandle,
    ) -> Self {
        self.consumer_buf_handle = Some(consumer_buf_handle);
        self.shadow_tex_handle = Some(shadow_tex_handle);
        self
    }

    #[must_use]
    pub const fn with_linear_sampler(
        mut self,
        linear_sampler_handle: BindlessSamplerHandle,
    ) -> Self {
        self.linear_sampler_handle = Some(linear_sampler_handle);
        self
    }

    #[must_use]
    pub const fn with_intensity_override(mut self, intensity: f32) -> Self {
        self.intensity_override = Some(intensity);
        self
    }

    pub fn validate(&self) -> RenderResult<()> {
        if let Some(buf) = self.consumer_buf_handle
            && !buf.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "R6VolumetricCloudShadowRuntime consumer_buf_handle must be valid".to_owned(),
            ));
        }
        if let Some(tex) = self.shadow_tex_handle
            && !tex.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "R6VolumetricCloudShadowRuntime shadow_tex_handle must be valid".to_owned(),
            ));
        }
        if let Some(sampler) = self.linear_sampler_handle
            && !sampler.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "R6VolumetricCloudShadowRuntime linear_sampler_handle must be valid".to_owned(),
            ));
        }
        if let Some(intensity) = self.intensity_override
            && (!intensity.is_finite() || !(0.0..=1.0).contains(&intensity))
        {
            return Err(RenderError::InvalidInput(format!(
                "R6VolumetricCloudShadowRuntime intensity_override must be in [0.0, 1.0], got {intensity}"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct R6CloudShadowFrameBinding {
    pub consumer_uniform: VolumetricCloudShadowConsumerUniform,
    pub consumer_buf_handle: Option<BindlessBufferHandle>,
    pub projection: VolumetricCloudShadowProjection,
}

impl R6CloudShadowFrameBinding {
    #[must_use]
    pub const fn active_consumer_buf_handle(&self) -> Option<BindlessBufferHandle> {
        if self.consumer_uniform.is_enabled() {
            self.consumer_buf_handle
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct R5AssemblyConfig {
    #[serde(default)]
    pub hiz_cull: Option<HiZOcclusionCullConfig>,
    #[serde(default)]
    pub decal_cluster: Option<DecalClusterConfig>,
    #[serde(default)]
    pub ddgi: Option<DdgiPassConfig>,
    #[serde(default)]
    pub ssgi: Option<SsgiConfig>,
    #[serde(default)]
    pub volumetric_fog: Option<VolumetricFogConfig>,
    #[serde(default)]
    pub volumetric_cloud: Option<VolumetricCloudConfig>,
    #[serde(default)]
    pub compute_vfx: Option<ComputeVfxConfig>,
    #[serde(default)]
    pub stencil_bit_table_enabled: bool,
    #[serde(default)]
    pub decal_receiver_mask: Option<RenderLayerMask>,
    #[serde(default)]
    pub stencil_write_groups: Vec<PrepassStencilWriteGroup>,
    #[serde(default)]
    pub hiz_mdi_enabled: bool,
    #[serde(default)]
    pub sky_cloud_coupling_enabled: bool,
    #[serde(default)]
    pub volumetric_cloud_shadow: Option<VolumetricCloudShadowConfig>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct MainPbrPassInjection {
    pub pipelines: Vec<ShaderPipelineDesc>,
    pub commands: Vec<PassCommand>,
    pub buffer_accesses: Vec<PassBufferBinding>,
    pub extra_canvas_accesses: Vec<PassResourceBinding>,
    pub clear_color: Option<[f32; 4]>,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl MainPbrPassInjection {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pipelines: Vec::new(),
            commands: Vec::new(),
            buffer_accesses: Vec::new(),
            extra_canvas_accesses: Vec::new(),
            clear_color: None,
            side_effect: false,
            capture_output: false,
        }
    }

    pub fn add_pipeline(&mut self, desc: ShaderPipelineDesc) -> ShaderPipelineHandle {
        let handle = ShaderPipelineHandle::new(self.pipelines.len() as u32);
        self.pipelines.push(desc);
        handle
    }

    pub fn add_draw_command(&mut self, cmd: DrawCommand) -> &mut Self {
        self.commands.push(PassCommand::Draw(cmd));
        self
    }

    pub fn add_buffer_access(&mut self, binding: PassBufferBinding) -> &mut Self {
        self.buffer_accesses.push(binding);
        self
    }

    pub fn add_canvas_access(&mut self, binding: PassResourceBinding) -> &mut Self {
        self.extra_canvas_accesses.push(binding);
        self
    }

    #[must_use]
    pub const fn with_clear_color(mut self, color: [f32; 4]) -> Self {
        self.clear_color = Some(color);
        self
    }

    #[must_use]
    pub const fn with_side_effect(mut self, side_effect: bool) -> Self {
        self.side_effect = side_effect;
        self
    }

    #[must_use]
    pub const fn with_capture_output(mut self, capture_output: bool) -> Self {
        self.capture_output = capture_output;
        self
    }

    pub fn from_main_pbr_mdi(
        part: &MainPbrMdiPart,
        bindings: &MainPbrMdiBindings,
        batches: &[MdiBatchMeta],
    ) -> RenderResult<Option<Self>> {
        part.build_injection(bindings, batches)
    }

    pub fn validate(&self) -> RenderResult<()> {
        for (idx, pipe) in self.pipelines.iter().enumerate() {
            if !matches!(pipe, ShaderPipelineDesc::Graphics(_)) {
                return Err(RenderError::InvalidInput(format!(
                    "MainPbrPassInjection pipeline[{idx}] must be a graphics pipeline"
                )));
            }
            pipe.validate()?;
        }
        for (idx, cmd) in self.commands.iter().enumerate() {
            let PassCommand::Draw(draw) = cmd else {
                return Err(RenderError::InvalidInput(format!(
                    "MainPbrPassInjection command[{idx}] must be a PassCommand::Draw"
                )));
            };
            if (draw.pipeline.raw() as usize) >= self.pipelines.len() {
                return Err(RenderError::InvalidInput(format!(
                    "MainPbrPassInjection command[{idx}] references out-of-bounds local pipeline handle {} (declared {})",
                    draw.pipeline.raw(),
                    self.pipelines.len()
                )));
            }
        }
        for (idx, binding) in self.buffer_accesses.iter().enumerate() {
            if !binding.buffer.is_valid() {
                return Err(RenderError::InvalidInput(format!(
                    "MainPbrPassInjection buffer_accesses[{idx}] has invalid BindlessBufferHandle"
                )));
            }
        }
        if let Some(color) = self.clear_color
            && !color.iter().all(|c| c.is_finite())
        {
            return Err(RenderError::InvalidInput(
                "MainPbrPassInjection clear_color must contain finite values".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct DefaultPbrStrategy {
    config: DefaultPbrConfig,
    clear_color: [f32; 4],
    main_pbr_injection: Option<MainPbrPassInjection>,
    csm_config: CsmShadowConfig,
    light_buffer: GpuLightBuffer,
    gi_probe_bindings: GiProbeBindings,
    hiz_config: Option<HiZPyramidConfig>,
    ssr_config: Option<SsrConfig>,
    sky_atmosphere: Option<SkyAtmosphereConfig>,
    bloom_config: BloomTonemapConfig,
    active_layers: RenderLayerMask,
    transparent_material: TransparentRefractionMaterialParams,
    dynamic_motion_draws: Vec<DynamicMotionDraw>,
    r5: R5AssemblyConfig,
    r5_hiz_cull_runtime: Option<R5HiZCullRuntime>,
    r5_decal_cluster_pc: Option<DecalClusterCullPushConstants>,
    r5_ddgi_runtime: Option<R5DdgiRuntime>,
    r5_volumetric_fog_runtime: Option<R5VolumetricFogRuntime>,
    r5_volumetric_cloud_runtime: Option<R5VolumetricCloudRuntime>,
    r5_compute_vfx_runtime: Option<R5ComputeVfxRuntime>,
    r6_hiz_mdi_runtime: Option<R6HiZMdiRuntime>,
    r6_cloud_shadow_runtime: Option<R6VolumetricCloudShadowRuntime>,
    r6_last_cloud_shadow_binding: Option<R6CloudShadowFrameBinding>,
    r6_ddgi_relocation: Option<DdgiProbeRelocationConfig>,
    r6_volumetric_fog_ddgi_coupling_buf: Option<BindlessBufferHandle>,
    geometry_path: PbrGeometryPath,
    shadow_path: PbrShadowPath,
    r8_visibility_buffer_config: Option<VisibilityBufferConfig>,
    r8_vsm_config: Option<VsmPageTableConfig>,
    last_extent: Option<(u32, u32)>,
    detach_count: u64,
}

impl Default for DefaultPbrStrategy {
    fn default() -> Self {
        Self::with_config(DefaultPbrConfig::default())
    }
}

impl DefaultPbrStrategy {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_config(config: DefaultPbrConfig) -> Self {
        let mut csm_config = CsmShadowConfig::standard([-0.35, -0.82, -0.45], RenderLayerMask::ALL);
        csm_config.atlas_layout = true;
        Self {
            config,
            clear_color: [0.02, 0.02, 0.03, 1.0],
            main_pbr_injection: None,
            csm_config,
            light_buffer: GpuLightBuffer::default(),
            gi_probe_bindings: GiProbeBindings::disabled(),
            hiz_config: None,
            ssr_config: None,
            sky_atmosphere: Some(SkyAtmosphereConfig::noon()),
            bloom_config: BloomTonemapConfig::with_bloom(1.0, 0.25, 1.0),
            active_layers: RenderLayerMask::ALL,
            transparent_material: TransparentRefractionMaterialParams::default(),
            dynamic_motion_draws: Vec::new(),
            r5: R5AssemblyConfig::default(),
            r5_hiz_cull_runtime: None,
            r5_decal_cluster_pc: None,
            r5_ddgi_runtime: None,
            r5_volumetric_fog_runtime: None,
            r5_volumetric_cloud_runtime: None,
            r5_compute_vfx_runtime: None,
            r6_hiz_mdi_runtime: None,
            r6_cloud_shadow_runtime: None,
            r6_last_cloud_shadow_binding: None,
            r6_ddgi_relocation: None,
            r6_volumetric_fog_ddgi_coupling_buf: None,
            geometry_path: PbrGeometryPath::ClassicMainPbr,
            shadow_path: PbrShadowPath::Csm,
            r8_visibility_buffer_config: None,
            r8_vsm_config: None,
            last_extent: None,
            detach_count: 0,
        }
    }

    #[must_use]
    pub const fn clear_color(&self) -> [f32; 4] {
        self.clear_color
    }

    pub fn set_clear_color(&mut self, color: [f32; 4]) {
        self.clear_color = [
            if color[0].is_finite() {
                color[0].max(0.0)
            } else {
                0.0
            },
            if color[1].is_finite() {
                color[1].max(0.0)
            } else {
                0.0
            },
            if color[2].is_finite() {
                color[2].max(0.0)
            } else {
                0.0
            },
            if color[3].is_finite() {
                color[3].clamp(0.0, 1.0)
            } else {
                1.0
            },
        ];
    }

    #[must_use]
    pub const fn main_pbr_injection(&self) -> Option<&MainPbrPassInjection> {
        self.main_pbr_injection.as_ref()
    }

    pub fn set_main_pbr_injection(
        &mut self,
        injection: Option<MainPbrPassInjection>,
    ) -> RenderResult<()> {
        if let Some(ref inj) = injection {
            inj.validate()?;
        }
        self.main_pbr_injection = injection;
        Ok(())
    }

    pub fn clear_main_pbr_injection(&mut self) {
        self.main_pbr_injection = None;
    }

    pub fn set_main_pbr_mdi(
        &mut self,
        part: &MainPbrMdiPart,
        bindings: &MainPbrMdiBindings,
        batches: &[MdiBatchMeta],
    ) -> RenderResult<bool> {
        let injection = part.build_injection(bindings, batches)?;
        let active = injection.is_some();
        self.set_main_pbr_injection(injection)?;
        Ok(active)
    }

    #[must_use]
    pub const fn geometry_path(&self) -> PbrGeometryPath {
        self.geometry_path
    }

    pub fn set_geometry_path(&mut self, path: PbrGeometryPath) {
        self.geometry_path = path;
    }

    #[must_use]
    pub const fn shadow_path(&self) -> PbrShadowPath {
        self.shadow_path
    }

    pub fn set_shadow_path(&mut self, path: PbrShadowPath) {
        self.shadow_path = path;
    }

    #[must_use]
    pub const fn r8_visibility_buffer_config(&self) -> Option<&VisibilityBufferConfig> {
        self.r8_visibility_buffer_config.as_ref()
    }

    pub fn set_r8_visibility_buffer(
        &mut self,
        config: Option<VisibilityBufferConfig>,
    ) -> RenderResult<()> {
        if let Some(ref cfg) = config {
            cfg.validate()?;
            self.geometry_path = PbrGeometryPath::VisibilityBuffer;
        }
        self.r8_visibility_buffer_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn r8_vsm_config(&self) -> Option<&VsmPageTableConfig> {
        self.r8_vsm_config.as_ref()
    }

    pub fn set_r8_vsm(&mut self, config: Option<VsmPageTableConfig>) -> RenderResult<()> {
        if let Some(ref cfg) = config {
            cfg.validate()
                .map_err(|err| RenderError::InvalidInput(err.to_string()))?;
            self.shadow_path = PbrShadowPath::Vsm;
        }
        self.r8_vsm_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn r5_config(&self) -> &R5AssemblyConfig {
        &self.r5
    }

    pub fn set_r5_hiz_cull(
        &mut self,
        config: Option<HiZOcclusionCullConfig>,
        runtime: Option<R5HiZCullRuntime>,
    ) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.r5.hiz_cull = config;
        self.r5_hiz_cull_runtime = runtime;
        Ok(())
    }

    pub fn set_r5_decal_cluster(
        &mut self,
        config: Option<DecalClusterConfig>,
        push_constants: Option<DecalClusterCullPushConstants>,
    ) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.r5.decal_cluster = config;
        self.r5_decal_cluster_pc = push_constants;
        Ok(())
    }

    pub fn set_r5_ddgi(
        &mut self,
        config: Option<DdgiPassConfig>,
        runtime: Option<R5DdgiRuntime>,
    ) -> RenderResult<()> {
        self.r5.ddgi = config;
        self.r5_ddgi_runtime = runtime;
        Ok(())
    }

    pub fn set_r5_ssgi(&mut self, config: Option<SsgiConfig>) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.r5.ssgi = config;
        Ok(())
    }

    pub fn set_r5_volumetric_fog(
        &mut self,
        config: Option<VolumetricFogConfig>,
        runtime: Option<R5VolumetricFogRuntime>,
    ) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.r5.volumetric_fog = config;
        self.r5_volumetric_fog_runtime = runtime;
        Ok(())
    }

    pub fn set_r5_volumetric_cloud(
        &mut self,
        config: Option<VolumetricCloudConfig>,
        runtime: Option<R5VolumetricCloudRuntime>,
    ) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.r5.volumetric_cloud = config;
        self.r5_volumetric_cloud_runtime = runtime;
        Ok(())
    }

    pub fn set_r5_compute_vfx(
        &mut self,
        config: Option<ComputeVfxConfig>,
        runtime: Option<R5ComputeVfxRuntime>,
    ) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.r5.compute_vfx = config;
        self.r5_compute_vfx_runtime = runtime;
        Ok(())
    }

    pub fn set_r5_stencil_bit_table(
        &mut self,
        enabled: bool,
        decal_receiver_mask: Option<RenderLayerMask>,
        stencil_write_groups: Vec<PrepassStencilWriteGroup>,
    ) {
        self.r5.stencil_bit_table_enabled = enabled;
        self.r5.decal_receiver_mask = decal_receiver_mask;
        self.r5.stencil_write_groups = stencil_write_groups;
    }

    pub fn set_r6_hiz_mdi(
        &mut self,
        enabled: bool,
        runtime: Option<R6HiZMdiRuntime>,
    ) -> RenderResult<()> {
        if let Some(rt) = &runtime {
            rt.validate()?;
        }
        self.r5.hiz_mdi_enabled = enabled;
        self.r6_hiz_mdi_runtime = runtime;
        Ok(())
    }

    pub fn set_r6_sky_cloud_coupling_enabled(&mut self, enabled: bool) {
        self.r5.sky_cloud_coupling_enabled = enabled;
    }

    pub fn set_r6_volumetric_cloud_shadow(
        &mut self,
        config: Option<VolumetricCloudShadowConfig>,
        runtime: Option<R6VolumetricCloudShadowRuntime>,
    ) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        if let Some(rt) = &runtime {
            rt.validate()?;
        }
        self.r5.volumetric_cloud_shadow = config;
        self.r6_cloud_shadow_runtime = runtime;
        self.r6_last_cloud_shadow_binding = None;
        Ok(())
    }

    #[must_use]
    pub const fn last_cloud_shadow_binding(&self) -> Option<R6CloudShadowFrameBinding> {
        self.r6_last_cloud_shadow_binding
    }

    #[must_use]
    pub fn active_cloud_shadow_consumer_buf(&self) -> Option<BindlessBufferHandle> {
        self.r6_last_cloud_shadow_binding
            .and_then(|binding| binding.active_consumer_buf_handle())
            .filter(|h| h.is_valid())
    }

    #[must_use]
    pub fn build_volumetric_fog_uniform(
        &self,
        camera_near: f32,
        scatter_tex_handle: u32,
        history_prev_handle: u32,
        noise_tex_handle: u32,
    ) -> Option<VolumetricFogUniform> {
        let vf_cfg = self.r5.volumetric_fog.as_ref()?;
        if let Some(cs_buf) = self.active_cloud_shadow_consumer_buf() {
            Some(vf_cfg.build_uniform_with_cloud_shadow(
                camera_near,
                scatter_tex_handle,
                history_prev_handle,
                noise_tex_handle,
                cs_buf.raw(),
            ))
        } else {
            Some(vf_cfg.build_uniform(
                camera_near,
                scatter_tex_handle,
                history_prev_handle,
                noise_tex_handle,
            ))
        }
    }

    #[must_use]
    pub fn apply_cloud_shadow_to_volumetric_fog_uniform(
        &self,
        uniform: VolumetricFogUniform,
    ) -> VolumetricFogUniform {
        match self.active_cloud_shadow_consumer_buf() {
            Some(cs_buf) => uniform.with_cloud_shadow_binding_buf(cs_buf.raw()),
            None => uniform.with_cloud_shadow_binding_buf(VOLUMETRIC_FOG_INVALID_HANDLE),
        }
    }

    #[must_use]
    pub fn apply_cloud_shadow_to_environment(
        &self,
        env: EnvironmentConstants,
    ) -> EnvironmentConstants {
        match self.active_cloud_shadow_consumer_buf() {
            Some(cs_buf) => {
                VolumetricCloudShadowConsumerUniform::apply_to_environment(env, cs_buf.raw())
            }
            None => VolumetricCloudShadowConsumerUniform::clear_from_environment(env),
        }
    }

    pub fn set_r6_ddgi_relocation(
        &mut self,
        relocation: Option<DdgiProbeRelocationConfig>,
    ) -> RenderResult<()> {
        if let Some(reloc) = &relocation {
            reloc.validate()?;
        }
        self.r6_ddgi_relocation = relocation;
        Ok(())
    }

    #[must_use]
    pub const fn r6_ddgi_relocation(&self) -> Option<DdgiProbeRelocationConfig> {
        self.r6_ddgi_relocation
    }

    pub fn set_r6_volumetric_fog_ddgi_coupling_buf(
        &mut self,
        buf: Option<BindlessBufferHandle>,
    ) -> RenderResult<()> {
        if let Some(handle) = buf
            && !handle.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "volumetric fog DDGI coupling buffer handle must be valid".to_owned(),
            ));
        }
        self.r6_volumetric_fog_ddgi_coupling_buf = buf;
        Ok(())
    }

    #[must_use]
    pub const fn r6_volumetric_fog_ddgi_coupling_buf(&self) -> Option<BindlessBufferHandle> {
        self.r6_volumetric_fog_ddgi_coupling_buf
    }

    #[must_use]
    pub fn effective_hiz_mdi_enabled_for_role(&self, role: ViewportRole) -> bool {
        self.effective_hiz_cull_enabled_for_role(role)
            && self.r5.hiz_mdi_enabled
            && self.r6_hiz_mdi_runtime.is_some()
    }

    #[must_use]
    pub fn effective_volumetric_cloud_shadow_enabled_for_role(&self, role: ViewportRole) -> bool {
        self.effective_volumetric_cloud_enabled_for_role(role)
            && self
                .r5
                .volumetric_cloud_shadow
                .as_ref()
                .is_some_and(|c| c.enabled)
            && self.r6_cloud_shadow_runtime.is_some()
    }

    #[must_use]
    pub fn effective_volumetric_fog_ddgi_coupling_enabled_for_role(
        &self,
        role: ViewportRole,
    ) -> bool {
        let ddgi_available = self.effective_ddgi_update_enabled_for_role(role)
            || self.effective_ddgi_shared_read_for_role(role);
        ddgi_available
            && self.effective_volumetric_fog_enabled_for_role(role)
            && self
                .r5
                .volumetric_fog
                .as_ref()
                .is_some_and(|c| c.gi_indirect_weight > 0.0)
            && self
                .r6_volumetric_fog_ddgi_coupling_buf
                .is_some_and(BindlessBufferHandle::is_valid)
    }

    #[must_use]
    pub fn effective_hiz_cull_enabled_for_role(&self, role: ViewportRole) -> bool {
        role.is_primary()
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self.r5.hiz_cull.as_ref().is_some_and(|c| c.enabled)
            && self.r5_hiz_cull_runtime.is_some()
    }

    #[must_use]
    pub fn effective_decal_cluster_enabled(&self) -> bool {
        self.config.debug_mode == DebugShadingMode::SolidLit
            && self.r5.decal_cluster.as_ref().is_some_and(|c| c.enabled)
            && self.r5_decal_cluster_pc.is_some()
    }

    #[must_use]
    pub fn effective_ddgi_update_enabled_for_role(&self, role: ViewportRole) -> bool {
        role.is_primary()
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self.r5.ddgi.as_ref().is_some_and(|c| c.enabled)
            && self.r5_ddgi_runtime.is_some()
    }

    #[must_use]
    pub fn effective_ddgi_shared_read_for_role(&self, role: ViewportRole) -> bool {
        role.is_secondary()
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self.r5.ddgi.as_ref().is_some_and(|c| c.enabled)
            && self
                .r5_ddgi_runtime
                .as_ref()
                .is_some_and(|r| r.shared_secondary_ddgi)
    }

    #[must_use]
    pub fn effective_ssgi_enabled_for_role(&self, role: ViewportRole) -> bool {
        !role.is_preview()
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self.r5.ssgi.as_ref().is_some_and(|c| c.enabled)
    }

    #[must_use]
    pub fn effective_fog_mode_for_role(&self, role: ViewportRole) -> FogMode {
        if role.is_primary()
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && let Some(vf) = &self.r5.volumetric_fog
            && vf.enabled
        {
            vf.fog_mode
        } else {
            FogMode::AnalyticOnly
        }
    }

    #[must_use]
    pub fn effective_volumetric_fog_enabled_for_role(&self, role: ViewportRole) -> bool {
        role.is_primary()
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self
                .r5
                .volumetric_fog
                .as_ref()
                .is_some_and(|c| c.enabled && c.fog_mode.uses_volumetric())
            && self.r5_volumetric_fog_runtime.is_some()
    }

    #[must_use]
    pub fn effective_volumetric_cloud_enabled_for_role(&self, role: ViewportRole) -> bool {
        role.is_primary()
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self.r5.volumetric_cloud.as_ref().is_some_and(|c| c.enabled)
            && self.r5_volumetric_cloud_runtime.is_some()
    }

    #[must_use]
    pub fn effective_compute_vfx_enabled(&self) -> bool {
        self.config.debug_mode == DebugShadingMode::SolidLit
            && self.r5.compute_vfx.as_ref().is_some_and(|c| c.enabled)
            && self.r5_compute_vfx_runtime.is_some()
    }

    #[must_use]
    pub const fn config(&self) -> DefaultPbrConfig {
        self.config
    }

    pub fn set_quality_tier(&mut self, tier: RenderQualityTier) {
        self.config.quality_tier = tier;
    }

    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        self.config.shadows_enabled = enabled;
    }

    pub fn set_debug_mode(&mut self, mode: DebugShadingMode) {
        self.config.debug_mode = mode;
    }

    #[must_use]
    pub const fn csm_config(&self) -> &CsmShadowConfig {
        &self.csm_config
    }

    pub fn set_csm_config(&mut self, config: CsmShadowConfig) -> RenderResult<()> {
        config.validate()?;
        self.csm_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn light_buffer(&self) -> &GpuLightBuffer {
        &self.light_buffer
    }

    pub fn set_light_buffer(&mut self, light_buffer: GpuLightBuffer) {
        self.light_buffer = light_buffer;
    }

    #[must_use]
    pub const fn gi_probe_bindings(&self) -> GiProbeBindings {
        self.gi_probe_bindings
    }

    pub fn set_gi_probe_bindings(&mut self, bindings: GiProbeBindings) {
        self.gi_probe_bindings = bindings;
    }

    #[must_use]
    pub const fn hiz_config(&self) -> Option<&HiZPyramidConfig> {
        self.hiz_config.as_ref()
    }

    pub fn set_hiz_config(&mut self, config: Option<HiZPyramidConfig>) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.hiz_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn ssr_config(&self) -> Option<&SsrConfig> {
        self.ssr_config.as_ref()
    }

    pub fn set_ssr_config(&mut self, config: Option<SsrConfig>) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.ssr_config = config;
        Ok(())
    }

    #[must_use]
    pub fn effective_ssr_enabled(&self) -> bool {
        self.ssr_config.as_ref().is_some_and(|cfg| cfg.enabled)
            && self.config.debug_mode == DebugShadingMode::SolidLit
    }

    #[must_use]
    pub fn effective_hiz_enabled(&self) -> bool {
        self.effective_ssr_enabled() || self.hiz_config.as_ref().is_some_and(|cfg| cfg.enabled)
    }

    #[must_use]
    pub const fn sky_atmosphere(&self) -> Option<&SkyAtmosphereConfig> {
        self.sky_atmosphere.as_ref()
    }

    #[must_use]
    pub fn sky_coupling_params(&self) -> Option<SkyAtmosphereCouplingParams> {
        self.sky_atmosphere
            .as_ref()
            .map(SkyAtmosphereConfig::to_coupling_params)
    }

    pub fn set_sky_atmosphere(&mut self, config: Option<SkyAtmosphereConfig>) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.sky_atmosphere = config;
        Ok(())
    }

    #[must_use]
    pub const fn bloom_config(&self) -> &BloomTonemapConfig {
        &self.bloom_config
    }

    pub fn set_bloom_config(&mut self, config: BloomTonemapConfig) -> RenderResult<()> {
        config.validate()?;
        self.bloom_config = config;
        Ok(())
    }

    #[must_use]
    pub const fn gtao_config(&self) -> GtaoConfig {
        self.config.gtao
    }

    pub fn set_gtao_config(&mut self, config: GtaoConfig) -> RenderResult<()> {
        GtaoPassConfig::standard(config).validate()?;
        self.config.gtao = config;
        Ok(())
    }

    #[must_use]
    pub const fn height_fog_config(&self) -> HeightFogConfig {
        self.config.height_fog
    }

    pub fn set_height_fog_config(&mut self, config: HeightFogConfig) -> RenderResult<()> {
        HeightFogPassConfig::new(config).validate()?;
        self.config.height_fog = config;
        Ok(())
    }

    #[must_use]
    pub const fn anti_aliasing_config(&self) -> AntiAliasingConfig {
        self.config.anti_aliasing
    }

    pub fn set_anti_aliasing_config(&mut self, config: AntiAliasingConfig) -> RenderResult<()> {
        AntiAliasingPassConfig::from_aa_config(config).validate()?;
        self.config.anti_aliasing = config;
        Ok(())
    }

    #[must_use]
    pub const fn transparent_refraction_enabled(&self) -> bool {
        self.config.transparent_refraction_enabled
    }

    pub fn set_transparent_refraction_enabled(&mut self, enabled: bool) {
        self.config.transparent_refraction_enabled = enabled;
    }

    #[must_use]
    pub const fn transparent_material(&self) -> TransparentRefractionMaterialParams {
        self.transparent_material
    }

    pub fn set_transparent_material(&mut self, material: TransparentRefractionMaterialParams) {
        self.transparent_material = material.sanitized();
    }

    #[must_use]
    pub const fn motion_vectors_enabled(&self) -> bool {
        self.config.motion_vectors_enabled
    }

    pub fn set_motion_vectors_enabled(&mut self, enabled: bool) {
        self.config.motion_vectors_enabled = enabled;
    }

    pub fn set_dynamic_motion_draws(&mut self, draws: Vec<DynamicMotionDraw>) -> RenderResult<()> {
        for draw in &draws {
            draw.validate()?;
        }
        self.dynamic_motion_draws = draws;
        Ok(())
    }

    #[must_use]
    pub const fn active_layers(&self) -> RenderLayerMask {
        self.active_layers
    }

    pub fn set_active_layers(&mut self, layers: RenderLayerMask) {
        self.active_layers = layers;
    }

    #[must_use]
    pub fn effective_gtao_enabled(&self) -> bool {
        self.config.gtao.enabled
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self.config.gtao.layer_mask.intersects(self.active_layers)
    }

    #[must_use]
    pub fn effective_motion_vectors_enabled(&self) -> bool {
        self.config.motion_vectors_enabled && self.config.debug_mode == DebugShadingMode::SolidLit
    }

    #[must_use]
    pub fn effective_prepass_enabled(&self) -> bool {
        self.effective_gtao_enabled() || self.effective_motion_vectors_enabled()
    }

    #[must_use]
    pub fn effective_height_fog_enabled(&self) -> bool {
        self.config.height_fog.enabled
            && self.config.debug_mode == DebugShadingMode::SolidLit
            && self
                .config
                .height_fog
                .layer_mask
                .intersects(self.active_layers)
    }

    #[must_use]
    pub fn effective_transparent_refraction_enabled(&self) -> bool {
        self.config.transparent_refraction_enabled
            && self.config.debug_mode == DebugShadingMode::SolidLit
    }

    #[must_use]
    pub fn effective_anti_aliasing_mode(&self) -> AntiAliasingMode {
        match self.config.debug_mode {
            DebugShadingMode::SolidLit | DebugShadingMode::SolidWithWireframe => {
                self.config.anti_aliasing.mode
            }
            _ => AntiAliasingMode::Off,
        }
    }

    #[must_use]
    pub const fn effective_csm_cascade_count(&self) -> u32 {
        if self.config.effective_shadow_resolution() == 0 {
            return 0;
        }
        match self.config.quality_tier {
            RenderQualityTier::Preview => {
                if self.csm_config.cascade_count > 2 {
                    2
                } else {
                    self.csm_config.cascade_count
                }
            }
            RenderQualityTier::Studio => {
                if self.csm_config.cascade_count > 3 {
                    3
                } else {
                    self.csm_config.cascade_count
                }
            }
            RenderQualityTier::Ultra => 4,
        }
    }

    #[must_use]
    pub fn effective_bloom_enabled(&self) -> bool {
        self.bloom_config.bloom_enabled
            && self.config.quality_tier != RenderQualityTier::Preview
            && self.config.debug_mode == DebugShadingMode::SolidLit
    }

    #[must_use]
    pub fn effective_sky_enabled(&self) -> bool {
        self.sky_atmosphere.is_some() && self.config.debug_mode == DebugShadingMode::SolidLit
    }

    #[must_use]
    pub const fn last_extent(&self) -> Option<(u32, u32)> {
        self.last_extent
    }

    #[must_use]
    pub const fn detach_count(&self) -> u64 {
        self.detach_count
    }
}

impl RenderStrategy for DefaultPbrStrategy {
    fn name(&self) -> &str {
        DEFAULT_PBR_STRATEGY_NAME
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn on_resize(&mut self, width: u32, height: u32) {
        self.last_extent = Some((width.max(1), height.max(1)));
    }

    fn on_detach(&mut self) {
        self.last_extent = None;
        self.r6_last_cloud_shadow_binding = None;
        self.detach_count = self.detach_count.saturating_add(1);
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let viewport_width = input.viewport_width.max(1);
        let viewport_height = input.viewport_height.max(1);
        let aspect = (viewport_width as f32) / (viewport_height as f32);

        let output_desc = CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        };
        let mut plan = StrategyFramePlan::new(output_desc);
        let output_id = plan.output_canvas;

        let role = input.viewport_role;
        let gtao_enabled = self.effective_gtao_enabled();
        let sky_enabled = self.effective_sky_enabled();
        let ssr_enabled = self.effective_ssr_enabled();
        let hiz_cull_enabled = self.effective_hiz_cull_enabled_for_role(role);
        let hiz_mdi_enabled = self.effective_hiz_mdi_enabled_for_role(role);
        let volumetric_cloud_shadow_enabled =
            self.effective_volumetric_cloud_shadow_enabled_for_role(role);
        let decal_cluster_enabled = self.effective_decal_cluster_enabled();
        let ddgi_update_enabled = self.effective_ddgi_update_enabled_for_role(role);
        let ddgi_shared_read = self.effective_ddgi_shared_read_for_role(role);
        let ssgi_enabled = self.effective_ssgi_enabled_for_role(role);
        let effective_fog_mode = self.effective_fog_mode_for_role(role);
        let volumetric_fog_enabled = self.effective_volumetric_fog_enabled_for_role(role);
        let volumetric_cloud_enabled = self.effective_volumetric_cloud_enabled_for_role(role);
        let compute_vfx_enabled = self.effective_compute_vfx_enabled();
        let stencil_enabled = self.r5.stencil_bit_table_enabled
            || decal_cluster_enabled
            || self.r5.decal_receiver_mask.is_some()
            || !self.r5.stencil_write_groups.is_empty();
        let hiz_enabled = (self.effective_hiz_enabled() || ssgi_enabled) && !hiz_cull_enabled;
        let camera_uniform = input.build_camera_uniform();
        let motion_vectors_enabled =
            self.effective_motion_vectors_enabled() || ssr_enabled || ssgi_enabled;
        let prepass_enabled = gtao_enabled
            || motion_vectors_enabled
            || ssr_enabled
            || hiz_cull_enabled
            || decal_cluster_enabled
            || ssgi_enabled
            || stencil_enabled;
        let effective_height_fog_cfg = effective_fog_mode
            .effective_height_fog_config(&self.config.height_fog)
            .filter(|cfg| {
                cfg.enabled
                    && self.config.debug_mode == DebugShadingMode::SolidLit
                    && cfg.layer_mask.intersects(self.active_layers)
            });
        let height_fog_enabled = effective_height_fog_cfg.is_some();
        let transparent_refraction_enabled = self.effective_transparent_refraction_enabled();
        let effective_aa_mode = self.effective_anti_aliasing_mode();

        let camera_params = if prepass_enabled || transparent_refraction_enabled {
            Some(GtaoCameraParams::from_camera_state(
                &input.camera,
                viewport_width,
                viewport_height,
            ))
        } else {
            None
        };
        let camera_view_proj = if ssr_enabled || ssgi_enabled || hiz_cull_enabled {
            camera_view_and_proj(&input.camera, aspect).1
        } else {
            camera_params
                .as_ref()
                .map(|cam| mul_mat4_col_major(cam.proj, cam.view))
                .unwrap_or(IDENTITY_MAT4)
        };

        let shadow_res = self.config.effective_shadow_resolution();
        let csm_shadow_canvases = if shadow_res > 0 {
            match self.shadow_path {
                PbrShadowPath::Csm => {
                    let mut effective_csm = self.csm_config.clone();
                    effective_csm.resolution = shadow_res;
                    effective_csm.cascade_count = self.effective_csm_cascade_count().max(1);
                    effective_csm.pcf_kernel = match self.config.quality_tier {
                        RenderQualityTier::Ultra => CsmPcfKernel::Pcf5x5,
                        RenderQualityTier::Preview | RenderQualityTier::Studio => {
                            self.csm_config.pcf_kernel
                        }
                    };
                    let csm_part = CsmShadowPart::new(effective_csm)?;
                    let csm_outputs = csm_part.attach_with_aspect(
                        &mut plan,
                        &input.camera,
                        aspect,
                        IDENTITY_MAT4,
                    )?;
                    csm_outputs.shadow_canvases
                }
                PbrShadowPath::Vsm => {
                    let vsm_cfg = self.r8_vsm_config.unwrap_or_default();
                    let vsm_ids = VsmPart::attach_to_plan(&mut plan, &vsm_cfg)
                        .map_err(|err| RenderError::InvalidInput(err.to_string()))?;
                    vec![vsm_ids.physical_pool_canvas]
                }
            }
        } else {
            Vec::new()
        };

        let mut gtao_ao_canvas = None;
        let mut prepass_out = None;
        let mut motion_out = None;
        let mut two_pass_hiz_out = None;
        if prepass_enabled {
            let prepass_layers = if ssr_enabled || ssgi_enabled || hiz_cull_enabled {
                RenderLayerMask::ALL
            } else {
                self.active_layers
            };
            let depth_post_compute_read = volumetric_cloud_enabled || volumetric_fog_enabled;
            let mut prepass_cfg = if stencil_enabled || depth_post_compute_read {
                DepthNormalPrepassConfig::standard_with_stencil(prepass_layers)
            } else {
                DepthNormalPrepassConfig::standard(prepass_layers)
            };
            if stencil_enabled {
                prepass_cfg.decal_receiver_mask = self.r5.decal_receiver_mask;
                prepass_cfg.stencil_write_groups = self.r5.stencil_write_groups.clone();
            }
            let prepass_part = DepthNormalPrepassPart::new(prepass_cfg)?;

            let prepass_outputs = if hiz_mdi_enabled
                && let Some(hiz_cull_cfg) = &self.r5.hiz_cull
                && let Some(rt) = &self.r5_hiz_cull_runtime
                && let Some(mdi_rt) = &self.r6_hiz_mdi_runtime
            {
                let hiz_cull_part = HiZOcclusionCullPart::new(hiz_cull_cfg.clone())?;
                let pass1_idx = plan.passes.len();
                let _mdi_cull = hiz_cull_part
                    .attach_mdi_compaction_pass(
                        &mut plan,
                        "hiz_cull_mdi_compact",
                        &mdi_rt.mdi_buffers,
                        None,
                        rt.instance_count,
                    )?
                    .ok_or_else(|| {
                        RenderError::InvalidInput(
                            "hiz_cull_mdi_compact unexpectedly returned None while enabled"
                                .to_owned(),
                        )
                    })?;
                let mdi_buckets: Vec<DepthNormalIndirectBucket> = mdi_rt
                    .mdi_batches
                    .iter()
                    .map(|b| {
                        b.to_indirect_bucket(
                            mdi_rt.mdi_draw_indirect_buf,
                            mdi_rt.mdi_batch_counters_buf,
                        )
                    })
                    .collect();
                let prepass_mdi = prepass_part.attach_instanced_indirect_count(
                    &mut plan,
                    "prepass_mdi",
                    DepthNormalPrepassTarget::ClearNewCanvases,
                    camera_view_proj,
                    rt.instance_buffer,
                    &mdi_buckets,
                    rt.roughness,
                    rt.surface_flags,
                )?;
                let mut final_hiz_cfg = HiZPyramidConfig::standard();
                final_hiz_cfg.source_depth_canvas = prepass_part.config().depth_canvas_name.clone();
                final_hiz_cfg.target_hiz_canvas = hiz_cull_cfg.final_hiz_canvas_name.clone();
                final_hiz_cfg.is_history = true;
                final_hiz_cfg.pass_name_prefix = hiz_cull_cfg.final_hiz_pass_prefix.clone();
                final_hiz_cfg.side_effect = hiz_cull_cfg.side_effect;
                final_hiz_cfg.capture_output = hiz_cull_cfg.capture_output;
                let hiz_final_part = HiZPyramidPart::new(final_hiz_cfg)?;
                let hiz_final = hiz_final_part
                    .attach(
                        &mut plan,
                        prepass_mdi.depth_canvas,
                        viewport_width,
                        viewport_height,
                    )?
                    .ok_or_else(|| {
                        RenderError::InvalidInput(
                            "hiz_build_final unexpectedly disabled in MDI path".to_owned(),
                        )
                    })?;
                if input.history_valid
                    && let Some(pass1) = plan.passes.get_mut(pass1_idx)
                {
                    pass1.accesses.push(PassResourceBinding::new(
                        hiz_final.hiz_canvas,
                        PassResourceAccess::HistoryPreviousRead,
                    ));
                }
                two_pass_hiz_out = Some(hiz_final);
                prepass_mdi
            } else if hiz_cull_enabled
                && let Some(hiz_cull_cfg) = &self.r5.hiz_cull
                && let Some(rt) = &self.r5_hiz_cull_runtime
            {
                let hiz_cull_part = HiZOcclusionCullPart::new(hiz_cull_cfg.clone())?;
                let pass1_idx = plan.passes.len();
                let loop_out = hiz_cull_part
                    .attach_two_pass_prepass_loop(
                        &mut plan,
                        &prepass_part,
                        &rt.buffers,
                        rt.instance_buffer,
                        &rt.buckets,
                        rt.instance_count,
                        camera_view_proj,
                        viewport_width,
                        viewport_height,
                        None,
                        rt.roughness,
                        rt.surface_flags,
                    )?
                    .ok_or_else(|| {
                        RenderError::InvalidInput(
                            "hiz_occlusion_cull unexpectedly returned None while enabled"
                                .to_owned(),
                        )
                    })?;
                if input.history_valid
                    && let Some(pass1) = plan.passes.get_mut(pass1_idx)
                {
                    pass1.accesses.push(PassResourceBinding::new(
                        loop_out.hiz_final.hiz_canvas,
                        PassResourceAccess::HistoryPreviousRead,
                    ));
                }
                let final_prepass = loop_out.prepass_pass2;
                two_pass_hiz_out = Some(loop_out.hiz_final);
                final_prepass
            } else {
                prepass_part.attach(&mut plan, camera_view_proj, IDENTITY_MAT4)?
            };

            if gtao_enabled && let Some(cam) = &camera_params {
                let gtao_part = GtaoPart::new(GtaoPassConfig::standard(self.config.gtao))?;
                let gtao_outputs = gtao_part.attach(
                    &mut plan,
                    prepass_outputs.depth_canvas,
                    prepass_outputs.normal_canvas,
                    cam,
                    viewport_width,
                    viewport_height,
                    self.active_layers,
                )?;
                gtao_ao_canvas = gtao_outputs.ao_canvas;
            }

            if motion_vectors_enabled {
                let mv_part = MotionVectorsPart::new(MotionVectorsConfig::standard())?;
                let mv_params = MotionVectorsFrameParams::from_frame_input(camera_view_proj, input);
                let mv_outputs = mv_part.attach(
                    &mut plan,
                    prepass_outputs.depth_canvas,
                    &mv_params,
                    &self.dynamic_motion_draws,
                )?;
                motion_out = Some(mv_outputs);
            }

            prepass_out = Some(prepass_outputs);
        }

        let mut decal_fragment_buffer_accesses = Vec::new();
        if decal_cluster_enabled
            && let Some(decal_cfg) = &self.r5.decal_cluster
            && let Some(decal_pc) = self.r5_decal_cluster_pc
        {
            let decal_part = DecalClusterPart::new(decal_cfg.clone())?;
            if decal_part.attach(&mut plan, decal_pc)?.is_some() {
                decal_fragment_buffer_accesses.extend_from_slice(
                    &DecalClusterPart::fragment_read_buffer_accesses(
                        BindlessBufferHandle::new(decal_pc.decal_buffer_handle),
                        BindlessBufferHandle::new(decal_pc.cluster_header_buffer_handle),
                        BindlessBufferHandle::new(decal_pc.cluster_index_buffer_handle),
                    ),
                );
            }
        }

        let mut ddgi_irradiance_canvas = None;
        if ddgi_update_enabled
            && let Some(ddgi_cfg) = &self.r5.ddgi
            && let Some(rt) = &self.r5_ddgi_runtime
        {
            let ddgi_part = DdgiPart::new(ddgi_cfg.clone());
            let (irr_w, irr_h) = rt.irradiance_atlas_extent;
            let (vis_w, vis_h) = rt.visibility_atlas_extent;
            let irr_prev = plan.add_canvas(CanvasDesc {
                name: "ddgi_irradiance_prev".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: irr_w.max(1),
                    height: irr_h.max(1),
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
            });
            let vis_prev = plan.add_canvas(CanvasDesc {
                name: "ddgi_visibility_prev".to_owned(),
                format: CanvasFormat::Rg16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: vis_w.max(1),
                    height: vis_h.max(1),
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_DST,
            });
            let irr_curr = plan.add_canvas(CanvasDesc {
                name: "ddgi_irradiance".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: irr_w.max(1),
                    height: irr_h.max(1),
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::History,
                usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
            });
            let vis_curr = plan.add_canvas(CanvasDesc {
                name: "ddgi_visibility".to_owned(),
                format: CanvasFormat::Rg16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: vis_w.max(1),
                    height: vis_h.max(1),
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::History,
                usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
            });
            let _ddgi_out = ddgi_part.attach_with_relocation(
                &mut plan,
                rt.cascade_idx,
                true,
                irr_prev,
                vis_prev,
                irr_curr,
                vis_curr,
                rt.probe_meta_buf,
                rt.ray_payload_buf,
                rt.active_list_buf,
                rt.trace_args_buf,
                rt.update_args_buf,
                self.r6_ddgi_relocation.unwrap_or_default(),
            )?;
            ddgi_irradiance_canvas = Some(irr_curr);
        } else if ddgi_shared_read && let Some(rt) = &self.r5_ddgi_runtime {
            let (irr_w, irr_h) = rt.irradiance_atlas_extent;
            let shared_irr = plan.add_canvas(CanvasDesc {
                name: "ddgi_irradiance".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: irr_w.max(1),
                    height: irr_h.max(1),
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::SAMPLED,
            });
            ddgi_irradiance_canvas = Some(shared_irr);
        }

        let hdr_color_id = plan.add_canvas(CanvasDesc {
            name: "hdr_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let spec_ibl_id = if ssr_enabled {
            Some(plan.add_canvas(CanvasDesc {
                name: "spec_ibl_after_probe".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            }))
        } else {
            None
        };
        let reuse_prepass_depth = prepass_out.is_some()
            && (ssr_enabled
                || hiz_cull_enabled
                || decal_cluster_enabled
                || ssgi_enabled
                || stencil_enabled);
        let hdr_depth_id = if reuse_prepass_depth && let Some(ref prepass) = prepass_out {
            prepass.depth_canvas
        } else {
            plan.add_canvas(CanvasDesc {
                name: "hdr_depth".to_owned(),
                format: if stencil_enabled {
                    CanvasFormat::D32FloatS8Uint
                } else {
                    CanvasFormat::D32Float
                },
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
            })
        };

        let sky_coupling = if self.r5.sky_cloud_coupling_enabled {
            self.sky_coupling_params()
        } else {
            None
        };

        self.r6_last_cloud_shadow_binding = None;
        let mut cloud_shadow_canvas = None;
        let mut cloud_shadow_consumer_buf = None;
        if volumetric_cloud_shadow_enabled
            && let Some(cloud_cfg) = &self.r5.volumetric_cloud
            && let Some(shadow_cfg) = &self.r5.volumetric_cloud_shadow
            && let Some(shadow_rt) = &self.r6_cloud_shadow_runtime
        {
            let sun_dir = sky_coupling.map_or_else(
                || {
                    self.sky_atmosphere
                        .as_ref()
                        .map_or([0.28, 0.88, -0.38], |sky| sky.sun_direction)
                },
                |coupling| coupling.sun_direction,
            );
            let cloud_part = VolumetricCloudPart::new(cloud_cfg.clone())?;
            if let Some(shadow_out) = cloud_part.attach_shadow_map(
                &mut plan,
                shadow_cfg,
                shadow_rt.shadow_world_center,
                sun_dir,
                shadow_rt.shadow_handles,
            )? {
                let intensity = shadow_rt
                    .intensity_override
                    .unwrap_or_else(|| shadow_cfg.shadow_strength.clamp(0.0, 1.0));
                let linear_sampler = shadow_rt
                    .linear_sampler_handle
                    .unwrap_or(shadow_rt.shadow_handles.noise.clamp_sampler);
                let consumer_uniform = if let Some(shadow_tex) = shadow_rt.shadow_tex_handle
                    && shadow_tex.is_valid()
                    && linear_sampler.is_valid()
                {
                    VolumetricCloudShadowConsumerUniform::from_shadow_outputs(
                        &shadow_out,
                        shadow_tex,
                        linear_sampler,
                        intensity,
                    )?
                } else {
                    VolumetricCloudShadowConsumerUniform::new(
                        shadow_out.projection,
                        VOLUMETRIC_CLOUD_SHADOW_INVALID_HANDLE,
                        linear_sampler.raw(),
                        0.0,
                    )?
                };
                let active_buf = if consumer_uniform.is_enabled() {
                    shadow_rt.consumer_buf_handle.filter(|h| h.is_valid())
                } else {
                    None
                };
                cloud_shadow_consumer_buf = active_buf;
                self.r6_last_cloud_shadow_binding = Some(R6CloudShadowFrameBinding {
                    consumer_uniform,
                    consumer_buf_handle: active_buf,
                    projection: shadow_out.projection,
                });
                cloud_shadow_canvas = Some(shadow_out.shadow_canvas);
            }
        }

        let mut main_accesses = Vec::with_capacity(
            csm_shadow_canvases.len()
                + usize::from(gtao_ao_canvas.is_some())
                + usize::from(ddgi_irradiance_canvas.is_some())
                + usize::from(cloud_shadow_canvas.is_some())
                + 3,
        );
        for &shadow_canvas in &csm_shadow_canvases {
            main_accesses.push(PassResourceBinding {
                canvas: shadow_canvas,
                access: PassResourceAccess::SampledRead,
            });
        }
        if let Some(ao_canvas) = gtao_ao_canvas {
            main_accesses.push(PassResourceBinding {
                canvas: ao_canvas,
                access: PassResourceAccess::SampledRead,
            });
        }
        if let Some(ddgi_irr) = ddgi_irradiance_canvas {
            main_accesses.push(PassResourceBinding {
                canvas: ddgi_irr,
                access: PassResourceAccess::SampledRead,
            });
        }
        if let Some(cs_canvas) = cloud_shadow_canvas {
            main_accesses.push(PassResourceBinding {
                canvas: cs_canvas,
                access: PassResourceAccess::SampledRead,
            });
        }
        main_accesses.push(PassResourceBinding {
            canvas: hdr_color_id,
            access: PassResourceAccess::ColorAttachmentWrite,
        });
        if let Some(spec_id) = spec_ibl_id {
            main_accesses.push(PassResourceBinding {
                canvas: spec_id,
                access: PassResourceAccess::ColorAttachmentWrite,
            });
        }
        let main_depth_read_only =
            reuse_prepass_depth && !(volumetric_cloud_enabled || volumetric_fog_enabled);
        main_accesses.push(PassResourceBinding {
            canvas: hdr_depth_id,
            access: if main_depth_read_only {
                PassResourceAccess::DepthStencilRead
            } else {
                PassResourceAccess::DepthStencilWrite
            },
        });

        let main_clear_color = self
            .main_pbr_injection
            .as_ref()
            .and_then(|inj| inj.clear_color)
            .unwrap_or(self.clear_color);
        let mut main_color_attachments = vec![ColorAttachmentDesc {
            canvas: hdr_color_id,
            load_op: LoadOp::Clear(main_clear_color),
            store_op: StoreOp::Store,
            resolve_target: None,
        }];
        if let Some(spec_id) = spec_ibl_id {
            main_color_attachments.push(ColorAttachmentDesc {
                canvas: spec_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            });
        }

        let keep_hdr_depth = sky_enabled
            || height_fog_enabled
            || volumetric_fog_enabled
            || volumetric_cloud_enabled
            || transparent_refraction_enabled
            || compute_vfx_enabled
            || hiz_enabled
            || reuse_prepass_depth;
        let mut main_buffer_accesses = decal_fragment_buffer_accesses;
        if let Some(cs_buf) = cloud_shadow_consumer_buf {
            main_buffer_accesses.push(PassBufferBinding::whole(
                cs_buf,
                PassBufferAccess::ShaderRead,
            ));
        }
        let mut main_commands = Vec::new();
        let mut main_side_effect = false;
        let mut main_capture_output = false;
        if let Some(injection) = &self.main_pbr_injection {
            let mut remapped_handles = Vec::with_capacity(injection.pipelines.len());
            for pipe in &injection.pipelines {
                remapped_handles.push(plan.add_pipeline(pipe.clone()));
            }
            for cmd in &injection.commands {
                if let PassCommand::Draw(draw) = cmd {
                    let mut remapped = draw.clone();
                    remapped.pipeline = remapped_handles[draw.pipeline.raw() as usize];
                    main_commands.push(PassCommand::Draw(remapped));
                }
            }
            for binding in &injection.buffer_accesses {
                if !main_buffer_accesses.contains(binding) {
                    main_buffer_accesses.push(*binding);
                }
            }
            for access in &injection.extra_canvas_accesses {
                if !main_accesses.contains(access) {
                    main_accesses.push(*access);
                }
            }
            main_side_effect = injection.side_effect;
            main_capture_output = injection.capture_output;
        }
        if self.geometry_path == PbrGeometryPath::VisibilityBuffer {
            if let Some(hdr_canvas) = plan.canvases.get_mut(hdr_color_id.raw() as usize) {
                hdr_canvas.usage = hdr_canvas.usage | CanvasUsage::STORAGE;
            }
            let visbuf_cfg = self.r8_visibility_buffer_config.clone().unwrap_or_else(|| {
                VisibilityBufferConfig::standard(viewport_width, viewport_height)
            });
            let _ = VisibilityBufferPart::attach_to_plan(
                &mut plan,
                hdr_color_id,
                hdr_depth_id,
                &csm_shadow_canvases,
                &visbuf_cfg,
            )?;
        } else {
            plan.add_pass(PassDesc {
                name: "main_hdr_pbr".to_owned(),
                kind: PassKind::Graphics,
                accesses: main_accesses,
                buffer_accesses: main_buffer_accesses,
                color_attachments: main_color_attachments,
                depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                    canvas: hdr_depth_id,
                    depth_load_op: if reuse_prepass_depth {
                        LoadOp::Load
                    } else {
                        LoadOp::Clear(0.0)
                    },
                    depth_store_op: if keep_hdr_depth {
                        StoreOp::Store
                    } else {
                        StoreOp::DontCare
                    },
                    stencil_load_op: if reuse_prepass_depth && stencil_enabled {
                        LoadOp::Load
                    } else {
                        LoadOp::DontCare
                    },
                    stencil_store_op: if keep_hdr_depth && stencil_enabled {
                        StoreOp::Store
                    } else {
                        StoreOp::DontCare
                    },
                    read_only: main_depth_read_only,
                }),
                side_effect: main_side_effect,
                capture_output: main_capture_output,
                commands: main_commands,
            });
        }

        let hiz_out = if let Some(hiz) = two_pass_hiz_out {
            Some(hiz)
        } else if hiz_enabled {
            let mut hiz_cfg = self
                .hiz_config
                .clone()
                .unwrap_or_else(HiZPyramidConfig::standard);
            hiz_cfg.enabled = true;
            let hiz_part = HiZPyramidPart::new(hiz_cfg)?;
            hiz_part.attach(&mut plan, hdr_depth_id, viewport_width, viewport_height)?
        } else {
            None
        };

        let active_hdr_color_id = if ssr_enabled
            && let Some(ssr_cfg) = &self.ssr_config
            && let Some(ref prepass) = prepass_out
            && let Some(ref mv) = motion_out
            && let Some(ref hiz) = hiz_out
            && let Some(spec_id) = spec_ibl_id
        {
            let ssr_part = SsrPart::new(ssr_cfg.clone())?;
            let ssr_frame = SsrFrameParams::from_camera(
                &input.camera,
                viewport_width,
                viewport_height,
                hiz.mip_levels,
                camera_uniform.is_history_valid(),
            );
            let ssr_inputs = SsrInputs {
                hiz_depth: hiz.hiz_canvas,
                prepass_normal: prepass.normal_canvas,
                motion_vectors: mv.motion_canvas,
                prev_hdr: None,
                prev_hdr_is_history: false,
                scene_hdr: hdr_color_id,
                spec_ibl_after_probe: spec_id,
            };
            if let Some(ssr_out) = ssr_part.attach(
                &mut plan,
                ssr_inputs,
                ssr_frame,
                viewport_width,
                viewport_height,
            )? {
                ssr_out.output_hdr_canvas
            } else {
                hdr_color_id
            }
        } else {
            hdr_color_id
        };

        if ssgi_enabled
            && let Some(ssgi_cfg) = &self.r5.ssgi
            && let Some(ref prepass) = prepass_out
            && let Some(ref mv) = motion_out
            && let Some(ref hiz) = hiz_out
        {
            let ssgi_part = SsgiPart::new(ssgi_cfg.clone())?;
            let ssgi_params = SsgiFrameParams::from_camera(
                &input.camera,
                viewport_width,
                viewport_height,
                hiz.mip_levels,
                camera_uniform.is_history_valid(),
                0,
            );
            let ssgi_inputs = SsgiInputs {
                hiz_depth: hiz.hiz_canvas,
                prepass_normal: prepass.normal_canvas,
                motion_vectors: mv.motion_canvas,
                prev_hdr: active_hdr_color_id,
                prev_hdr_is_history: false,
                base_diffuse_gi: ddgi_irradiance_canvas.unwrap_or(active_hdr_color_id),
            };
            let _ssgi_out = ssgi_part.attach(
                &mut plan,
                ssgi_inputs,
                ssgi_params,
                viewport_width,
                viewport_height,
            )?;
        }

        if sky_enabled && let Some(sky_cfg) = &self.sky_atmosphere {
            let mut effective_sky = sky_cfg.clone();
            effective_sky.reverse_z = true;
            effective_sky.load_existing_color = true;
            let sky_part = SkyAtmospherePart::new(effective_sky)?;
            let _sky_outputs = sky_part.attach(
                &mut plan,
                active_hdr_color_id,
                Some(hdr_depth_id),
                &input.camera,
                viewport_width,
                viewport_height,
            )?;
            if (volumetric_cloud_enabled || volumetric_fog_enabled)
                && let Some(sky_pass) = plan.passes.last_mut()
            {
                for binding in &mut sky_pass.accesses {
                    if binding.canvas == hdr_depth_id
                        && binding.access == PassResourceAccess::DepthStencilRead
                    {
                        binding.access = PassResourceAccess::DepthStencilWrite;
                    }
                }
                if let Some(ds) = &mut sky_pass.depth_stencil_attachment
                    && ds.canvas == hdr_depth_id
                {
                    ds.read_only = false;
                }
            }
        }

        let mut post_hdr_canvas = active_hdr_color_id;
        if volumetric_cloud_enabled
            && let Some(cloud_cfg) = &self.r5.volumetric_cloud
            && let Some(rt) = &self.r5_volumetric_cloud_runtime
        {
            let cloud_part = VolumetricCloudPart::new(cloud_cfg.clone())?;
            let mut effective_frame = rt.frame;
            if let Some(coupling) = &sky_coupling {
                effective_frame.atmosphere =
                    VolumetricCloudAtmosphereInput::from_sky_coupling(coupling);
            }
            let _cloud_out = cloud_part.attach(
                &mut plan,
                viewport_width,
                viewport_height,
                VolumetricCloudInputs {
                    target_hdr: post_hdr_canvas,
                    scene_depth: hdr_depth_id,
                },
                &effective_frame,
                rt.bindless,
            )?;
        }

        if volumetric_fog_enabled
            && let Some(vf_cfg) = &self.r5.volumetric_fog
            && let Some(rt) = &self.r5_volumetric_fog_runtime
        {
            let vf_part = VolumetricFogPart::new(vf_cfg.clone())?;
            let ddgi_coupling_buf =
                if ddgi_irradiance_canvas.is_some() && vf_cfg.gi_indirect_weight > 0.0 {
                    self.r6_volumetric_fog_ddgi_coupling_buf
                        .filter(|h| h.is_valid())
                } else {
                    None
                };
            let mut inject_pc = rt.inject_push_constants;
            let mut integrate_pc = rt.integrate_push_constants;
            if let Some(buf) = ddgi_coupling_buf {
                inject_pc = inject_pc.with_ddgi_coupling_buf(buf.raw());
                integrate_pc.flags |= VOLUMETRIC_FOG_FLAG_USE_DDGI;
            }
            if let Some(vf_out) = vf_part.attach(
                &mut plan,
                VolumetricFogInputs {
                    scene_hdr: post_hdr_canvas,
                    scene_depth: hdr_depth_id,
                    inject_push_constants: inject_pc,
                    integrate_push_constants: integrate_pc,
                    composite_push_constants: rt.composite_push_constants,
                },
                rt.history_reset,
                rt.frame_index,
                rt.dt,
            )? {
                if let Some(inject_pass) = plan
                    .passes
                    .iter_mut()
                    .find(|p| p.name == vf_out.inject_pass_name)
                {
                    if let Some(cs_canvas) = cloud_shadow_canvas {
                        inject_pass.accesses.push(PassResourceBinding::new(
                            cs_canvas,
                            PassResourceAccess::SampledRead,
                        ));
                    }
                    if let Some(cs_buf) = cloud_shadow_consumer_buf {
                        inject_pass.buffer_accesses.push(PassBufferBinding::whole(
                            cs_buf,
                            PassBufferAccess::ShaderRead,
                        ));
                    }
                    if let (Some(ddgi_irr), Some(buf)) = (ddgi_irradiance_canvas, ddgi_coupling_buf)
                    {
                        inject_pass.accesses.push(PassResourceBinding::new(
                            ddgi_irr,
                            PassResourceAccess::SampledRead,
                        ));
                        inject_pass
                            .buffer_accesses
                            .push(PassBufferBinding::whole(buf, PassBufferAccess::ShaderRead));
                    }
                }
                post_hdr_canvas = vf_out.output_hdr_canvas;
            }
        }

        if let Some(hf_cfg) = effective_height_fog_cfg {
            let sun_dir = self
                .sky_atmosphere
                .as_ref()
                .map_or([0.28, 0.88, -0.38], |sky| sky.sun_direction);
            let fog_part = HeightFogPart::from_fog(hf_cfg)?;
            let fog_outputs = fog_part.attach_transient(
                &mut plan,
                post_hdr_canvas,
                hdr_depth_id,
                &input.camera,
                sun_dir,
                viewport_width,
                viewport_height,
            )?;
            post_hdr_canvas = fog_outputs.output_canvas;
        }

        if transparent_refraction_enabled {
            let mut snapshot_cfg = SceneSnapshotConfig::full_resolution();
            snapshot_cfg.depth_snapshot_enabled = true;
            let snapshot_part = SceneSnapshotPart::new(snapshot_cfg)?;
            if let Some(snapshot_outputs) = snapshot_part.attach_if_needed(
                &mut plan,
                post_hdr_canvas,
                Some(hdr_depth_id),
                true,
            )? {
                let mut fog_hook = TransparentHeightFogHook::from_height_fog_config(
                    &effective_height_fog_cfg.unwrap_or(self.config.height_fog),
                );
                if !height_fog_enabled {
                    fog_hook.enabled = false;
                }
                let sampled_depth = snapshot_outputs.depth_canvas.unwrap_or(hdr_depth_id);
                let refraction_part = TransparentRefractionPart::new(
                    TransparentRefractionConfig::standard(self.active_layers),
                )?;
                let _refraction_outputs = refraction_part.attach_if_needed(
                    &mut plan,
                    post_hdr_canvas,
                    hdr_depth_id,
                    snapshot_outputs.color_canvas,
                    sampled_depth,
                    camera_view_proj,
                    self.transparent_material,
                    fog_hook,
                    true,
                )?;
            }
        }

        if compute_vfx_enabled
            && let Some(vfx_cfg) = &self.r5.compute_vfx
            && let Some(rt) = &self.r5_compute_vfx_runtime
        {
            let vfx_part = ComputeVfxPart::new(vfx_cfg.clone())?;
            let _vfx_out = vfx_part.attach(
                &mut plan,
                post_hdr_canvas,
                hdr_depth_id,
                None,
                &rt.buffers,
                &rt.params,
            )?;
        }
        let mut effective_bloom = self.bloom_config.clone();
        effective_bloom.bloom_enabled = self.effective_bloom_enabled();
        effective_bloom.apply_srgb_encoding = true;
        if self.config.quality_tier == RenderQualityTier::Ultra {
            effective_bloom.mip_levels = effective_bloom.mip_levels.clamp(5, MAX_BLOOM_MIP_LEVELS);
        }
        let bloom_part = BloomTonemapPart::new(effective_bloom)?;
        if matches!(
            effective_aa_mode,
            AntiAliasingMode::Fxaa | AntiAliasingMode::Smaa
        ) {
            let tonemap_ldr_id = plan.add_canvas(CanvasDesc {
                name: "tonemap_ldr".to_owned(),
                format: input.output_format,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            });
            let _bloom_outputs = bloom_part.attach(
                &mut plan,
                post_hdr_canvas,
                tonemap_ldr_id,
                viewport_width,
                viewport_height,
            )?;
            let mut effective_aa = self.config.anti_aliasing;
            effective_aa.mode = effective_aa_mode;
            let aa_part = AntiAliasingPart::from_aa_config(effective_aa)?;
            let _aa_outputs = aa_part.attach(
                &mut plan,
                tonemap_ldr_id,
                output_id,
                viewport_width,
                viewport_height,
            )?;
        } else {
            let _bloom_outputs = bloom_part.attach(
                &mut plan,
                post_hdr_canvas,
                output_id,
                viewport_width,
                viewport_height,
            )?;
        }

        plan.validate()?;
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use bytemuck::Zeroable;
    use unbound_3d_render::{BindlessStorageImage2dHandle, BindlessTexture3dHandle, CanvasFormat};

    use super::*;
    use crate::passes::volumetric_cloud::{
        ENVIRONMENT_FLAG_CLOUD_SHADOW, VolumetricCloudNoiseHandles,
    };
    use crate::passes::volumetric_fog::{VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW, VolumetricFogTier};

    fn sample_frame_input(role: ViewportRole) -> StrategyFrameInput {
        let mut input = StrategyFrameInput::new(320, 180);
        input.output_format = CanvasFormat::Rgba8Unorm;
        input.viewport_role = role;
        input
    }

    fn sample_cloud_noise_handles() -> VolumetricCloudNoiseHandles {
        VolumetricCloudNoiseHandles {
            shape_noise_3d: BindlessTexture3dHandle::new(51),
            detail_noise_3d: BindlessTexture3dHandle::new(52),
            weather_map_2d: BindlessTextureHandle::new(53),
            repeat_sampler: BindlessSamplerHandle::new(54),
            clamp_sampler: BindlessSamplerHandle::new(57),
        }
    }

    fn configure_cloud_and_fog(
        strategy: &mut DefaultPbrStrategy,
        shadow_cfg: Option<VolumetricCloudShadowConfig>,
        shadow_rt: Option<R6VolumetricCloudShadowRuntime>,
    ) {
        let noise = sample_cloud_noise_handles();
        let cloud_cfg = VolumetricCloudConfig::lavapipe_ci();
        let cloud_rt = R5VolumetricCloudRuntime {
            frame: VolumetricCloudFrameInput {
                inv_view_proj: IDENTITY_MAT4,
                prev_view_proj: IDENTITY_MAT4,
                camera_position: [0.0, 2.0, 6.0],
                near_plane: 0.1,
                far_plane: 120.0,
                elapsed_time_sec: 1.0,
                frame_index: 0,
                history_flags: 0,
                history_reset: HistoryResetReason::NONE,
                atmosphere: VolumetricCloudAtmosphereInput::default(),
            },
            bindless: VolumetricCloudBindlessHandles {
                uniform_buffer: BindlessBufferHandle::new(50),
                noise,
                prev_history_tex: BindlessTextureHandle::new(56),
                out_history_rw: BindlessStorageImage2dHandle::new(58),
                depth_tex: BindlessTextureHandle::new(55),
            },
        };
        strategy
            .set_r5_volumetric_cloud(Some(cloud_cfg), Some(cloud_rt))
            .expect("valid volumetric cloud");

        let mut fog_cfg = VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi);
        fog_cfg.fog_mode = FogMode::VolumetricOnly;
        let fog_rt = R5VolumetricFogRuntime {
            inject_push_constants: VolumetricFogInjectPushConstants::zeroed(),
            integrate_push_constants: VolumetricFogIntegratePushConstants::zeroed(),
            composite_push_constants: VolumetricFogCompositePushConstants::zeroed(),
            history_reset: HistoryResetReason::NONE,
            frame_index: 0,
            dt: 1.0 / 60.0,
        };
        strategy
            .set_r5_volumetric_fog(Some(fog_cfg), Some(fog_rt))
            .expect("valid volumetric fog");

        strategy
            .set_r6_volumetric_cloud_shadow(shadow_cfg, shadow_rt)
            .expect("valid cloud shadow config");
    }

    #[test]
    fn cloud_shadow_disabled_by_default_keeps_zero_overhead_and_compat() {
        let mut strategy = DefaultPbrStrategy::new();
        configure_cloud_and_fog(&mut strategy, None, None);

        let plan = strategy
            .build_frame_plan(&sample_frame_input(ViewportRole::Primary))
            .expect("build frame plan without cloud shadow");

        assert!(strategy.last_cloud_shadow_binding().is_none());
        assert!(strategy.active_cloud_shadow_consumer_buf().is_none());

        let fog_ubo = strategy
            .build_volumetric_fog_uniform(0.1, 10, 11, 12)
            .expect("fog uniform built");
        assert!(!fog_ubo.uses_cloud_shadow());
        assert_eq!(
            fog_ubo.cloud_shadow_binding_buf_handle(),
            VOLUMETRIC_FOG_INVALID_HANDLE
        );
        assert_eq!(
            fog_ubo.handle_and_flags[3] & VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW,
            0
        );

        let pre_bound_env = VolumetricCloudShadowConsumerUniform::apply_to_environment(
            EnvironmentConstants::zeroed(),
            99,
        );
        let env = strategy.apply_cloud_shadow_to_environment(pre_bound_env);
        assert_eq!(env.flags & ENVIRONMENT_FLAG_CLOUD_SHADOW, 0);
        assert_eq!(env._pad0, 0);

        let main_pass = plan
            .passes
            .iter()
            .find(|p| p.name == "main_hdr_pbr")
            .expect("main_hdr_pbr pass");
        assert!(main_pass.buffer_accesses.is_empty());

        let inject_pass = plan
            .passes
            .iter()
            .find(|p| p.name == "volumetric_fog_inject")
            .expect("volumetric_fog_inject pass");
        assert!(inject_pass.buffer_accesses.is_empty());
    }

    #[test]
    fn cloud_shadow_enabled_auto_wires_fog_and_main_pbr_bindings() {
        let mut strategy = DefaultPbrStrategy::new();
        let noise = sample_cloud_noise_handles();
        let consumer_buf = BindlessBufferHandle::new(201);
        let shadow_tex = BindlessTextureHandle::new(202);
        let custom_sampler = BindlessSamplerHandle::new(203);
        let shadow_cfg = VolumetricCloudShadowConfig::lavapipe_ci();
        let shadow_rt = R6VolumetricCloudShadowRuntime::new(
            VolumetricCloudShadowBindlessHandles {
                uniform_buffer: BindlessBufferHandle::new(150),
                noise,
                out_shadow_rw: BindlessStorageImage2dHandle::new(151),
            },
            [12.0, 0.0, -8.0],
        )
        .with_consumer_bindings(consumer_buf, shadow_tex)
        .with_linear_sampler(custom_sampler)
        .with_intensity_override(0.75);

        configure_cloud_and_fog(&mut strategy, Some(shadow_cfg), Some(shadow_rt));

        let plan = strategy
            .build_frame_plan(&sample_frame_input(ViewportRole::Primary))
            .expect("build frame plan with cloud shadow");

        let binding = strategy
            .last_cloud_shadow_binding()
            .expect("cloud shadow frame binding produced");
        assert!(binding.consumer_uniform.is_enabled());
        assert_eq!(binding.consumer_uniform.shadow_tex_handle, shadow_tex.raw());
        assert_eq!(
            binding.consumer_uniform.linear_sampler_handle,
            custom_sampler.raw()
        );
        assert!((binding.consumer_uniform.intensity - 0.75).abs() < 1e-6);
        assert_eq!(binding.consumer_uniform.projection, binding.projection);
        assert_eq!(
            strategy.active_cloud_shadow_consumer_buf(),
            Some(consumer_buf)
        );

        let fog_ubo = strategy
            .build_volumetric_fog_uniform(0.1, 10, 11, 12)
            .expect("fog uniform built");
        assert!(fog_ubo.uses_cloud_shadow());
        assert_eq!(
            fog_ubo.cloud_shadow_binding_buf_handle(),
            consumer_buf.raw()
        );
        assert_ne!(
            fog_ubo.handle_and_flags[3] & VOLUMETRIC_FOG_FLAG_USE_CLOUD_SHADOW,
            0
        );

        let patched_fog = strategy.apply_cloud_shadow_to_volumetric_fog_uniform(
            VolumetricFogConfig::for_tier(VolumetricFogTier::LavapipeCi)
                .build_uniform(0.1, 10, 11, 12),
        );
        assert!(patched_fog.uses_cloud_shadow());
        assert_eq!(
            patched_fog.cloud_shadow_binding_buf_handle(),
            consumer_buf.raw()
        );

        let env = strategy.apply_cloud_shadow_to_environment(EnvironmentConstants::zeroed());
        assert_ne!(env.flags & ENVIRONMENT_FLAG_CLOUD_SHADOW, 0);
        assert_eq!(env._pad0, consumer_buf.raw());

        let main_pass = plan
            .passes
            .iter()
            .find(|p| p.name == "main_hdr_pbr")
            .expect("main_hdr_pbr pass");
        assert!(
            main_pass
                .buffer_accesses
                .iter()
                .any(|b| { b.buffer == consumer_buf && b.access == PassBufferAccess::ShaderRead })
        );

        let inject_pass = plan
            .passes
            .iter()
            .find(|p| p.name == "volumetric_fog_inject")
            .expect("volumetric_fog_inject pass");
        assert!(
            inject_pass
                .buffer_accesses
                .iter()
                .any(|b| { b.buffer == consumer_buf && b.access == PassBufferAccess::ShaderRead })
        );

        let secondary_plan = strategy
            .build_frame_plan(&sample_frame_input(ViewportRole::Secondary))
            .expect("secondary viewport plan");
        assert!(strategy.last_cloud_shadow_binding().is_none());
        assert!(strategy.active_cloud_shadow_consumer_buf().is_none());
        let cleared_env = strategy.apply_cloud_shadow_to_environment(env);
        assert_eq!(cleared_env.flags & ENVIRONMENT_FLAG_CLOUD_SHADOW, 0);
        assert_eq!(cleared_env._pad0, 0);
        let cleared_fog = strategy.apply_cloud_shadow_to_volumetric_fog_uniform(fog_ubo);
        assert!(!cleared_fog.uses_cloud_shadow());
        let secondary_main = secondary_plan
            .passes
            .iter()
            .find(|p| p.name == "main_hdr_pbr")
            .expect("secondary main_hdr_pbr pass");
        assert!(secondary_main.buffer_accesses.is_empty());

        let _ = strategy
            .build_frame_plan(&sample_frame_input(ViewportRole::Primary))
            .expect("rebuild primary plan");
        assert!(strategy.active_cloud_shadow_consumer_buf().is_some());
        strategy.on_detach();
        assert!(strategy.last_cloud_shadow_binding().is_none());
    }

    #[test]
    fn cloud_shadow_runtime_validation_rejects_invalid_handles_and_intensity() {
        let mut strategy = DefaultPbrStrategy::new();
        let base_rt = R6VolumetricCloudShadowRuntime::new(
            VolumetricCloudShadowBindlessHandles {
                uniform_buffer: BindlessBufferHandle::new(150),
                noise: sample_cloud_noise_handles(),
                out_shadow_rw: BindlessStorageImage2dHandle::new(151),
            },
            [0.0, 0.0, 0.0],
        );
        let cfg = Some(VolumetricCloudShadowConfig::lavapipe_ci());

        assert!(
            strategy
                .set_r6_volumetric_cloud_shadow(
                    cfg.clone(),
                    Some(base_rt.with_consumer_bindings(
                        BindlessBufferHandle::INVALID,
                        BindlessTextureHandle::new(10),
                    )),
                )
                .is_err()
        );
        assert!(
            strategy
                .set_r6_volumetric_cloud_shadow(
                    cfg.clone(),
                    Some(base_rt.with_consumer_bindings(
                        BindlessBufferHandle::new(10),
                        BindlessTextureHandle::INVALID,
                    )),
                )
                .is_err()
        );
        assert!(
            strategy
                .set_r6_volumetric_cloud_shadow(
                    cfg.clone(),
                    Some(base_rt.with_linear_sampler(BindlessSamplerHandle::INVALID)),
                )
                .is_err()
        );
        assert!(
            strategy
                .set_r6_volumetric_cloud_shadow(cfg, Some(base_rt.with_intensity_override(1.5)))
                .is_err()
        );
    }
}
