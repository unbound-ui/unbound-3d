use unbound_3d_core::{
    AntiAliasingConfig, AntiAliasingMode, DebugShadingMode, GpuLightBuffer, GtaoConfig,
    HeightFogConfig, RenderLayerMask, RenderQualityTier,
};
use unbound_3d_render::math::camera_view_and_proj;
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, LoadOp, OutputColorContract, PassDesc,
    PassKind, PassResourceAccess, PassResourceBinding, RenderResult, RenderStrategy, StoreOp,
    StrategyFrameInput, StrategyFramePlan,
};

use crate::ibl_bake::GiProbeBindings;
use crate::passes::anti_aliasing::{AntiAliasingPart, AntiAliasingPassConfig};
use crate::passes::bloom_tonemap::{BloomTonemapConfig, BloomTonemapPart, MAX_BLOOM_MIP_LEVELS};
use crate::passes::csm_shadow::{CsmPcfKernel, CsmShadowConfig, CsmShadowPart};
use crate::passes::depth_normal_prepass::{DepthNormalPrepassConfig, DepthNormalPrepassPart};
use crate::passes::gtao::{GtaoCameraParams, GtaoPart, GtaoPassConfig};
use crate::passes::height_fog::{HeightFogPart, HeightFogPassConfig};
use crate::passes::hiz_pyramid::{HiZPyramidConfig, HiZPyramidPart};
use crate::passes::motion_vectors::{
    DynamicMotionDraw, MotionVectorsConfig, MotionVectorsFrameParams, MotionVectorsPart,
};
use crate::passes::scene_snapshot::{SceneSnapshotConfig, SceneSnapshotPart};
use crate::passes::sky_atmosphere::{SkyAtmosphereConfig, SkyAtmospherePart};
use crate::passes::ssr::{SsrConfig, SsrFrameParams, SsrInputs, SsrPart};
use crate::passes::transparent_refraction::{
    TransparentHeightFogHook, TransparentRefractionConfig, TransparentRefractionMaterialParams,
    TransparentRefractionPart,
};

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
pub struct DefaultPbrStrategy {
    config: DefaultPbrConfig,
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
            last_extent: None,
            detach_count: 0,
        }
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
            RenderQualityTier::Preview => 0,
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

        let gtao_enabled = self.effective_gtao_enabled();
        let sky_enabled = self.effective_sky_enabled();
        let ssr_enabled = self.effective_ssr_enabled();
        let hiz_enabled = self.effective_hiz_enabled();
        let camera_uniform = input.build_camera_uniform();
        let motion_vectors_enabled = self.effective_motion_vectors_enabled() || ssr_enabled;
        let prepass_enabled = gtao_enabled || motion_vectors_enabled || ssr_enabled;
        let height_fog_enabled = self.effective_height_fog_enabled();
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
        let camera_view_proj = if ssr_enabled {
            camera_view_and_proj(&input.camera, aspect).1
        } else {
            camera_params
                .as_ref()
                .map(|cam| mul_mat4_col_major(cam.proj, cam.view))
                .unwrap_or(IDENTITY_MAT4)
        };

        let mut gtao_ao_canvas = None;
        let mut prepass_out = None;
        let mut motion_out = None;
        if prepass_enabled {
            let prepass_layers = if ssr_enabled {
                RenderLayerMask::ALL
            } else {
                self.active_layers
            };
            let prepass_part =
                DepthNormalPrepassPart::new(DepthNormalPrepassConfig::standard(prepass_layers))?;
            let prepass_outputs =
                prepass_part.attach(&mut plan, camera_view_proj, IDENTITY_MAT4)?;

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

        let shadow_res = self.config.effective_shadow_resolution();
        let csm_shadow_canvases = if shadow_res > 0 {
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
            let csm_outputs =
                csm_part.attach_with_aspect(&mut plan, &input.camera, aspect, IDENTITY_MAT4)?;
            csm_outputs.shadow_canvases
        } else {
            Vec::new()
        };

        let hdr_color_id = plan.add_canvas(CanvasDesc {
            name: "hdr_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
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
        let reuse_prepass_depth = ssr_enabled && prepass_out.is_some();
        let hdr_depth_id = if reuse_prepass_depth && let Some(ref prepass) = prepass_out {
            prepass.depth_canvas
        } else {
            plan.add_canvas(CanvasDesc {
                name: "hdr_depth".to_owned(),
                format: CanvasFormat::D32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
            })
        };

        let mut main_accesses = Vec::with_capacity(
            csm_shadow_canvases.len() + usize::from(gtao_ao_canvas.is_some()) + 3,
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
        main_accesses.push(PassResourceBinding {
            canvas: hdr_depth_id,
            access: if prepass_out.is_some() {
                PassResourceAccess::DepthStencilRead
            } else {
                PassResourceAccess::DepthStencilWrite
            },
        });

        let mut main_color_attachments = vec![ColorAttachmentDesc {
            canvas: hdr_color_id,
            load_op: LoadOp::Clear([0.02, 0.02, 0.03, 1.0]),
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
            || transparent_refraction_enabled
            || hiz_enabled
            || reuse_prepass_depth;
        plan.add_pass(PassDesc {
            name: "main_hdr_pbr".to_owned(),
            kind: PassKind::Graphics,
            accesses: main_accesses,
            buffer_accesses: Vec::new(),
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
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: reuse_prepass_depth,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        let hiz_out = if hiz_enabled {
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
        }

        let mut post_hdr_canvas = active_hdr_color_id;
        if height_fog_enabled {
            let sun_dir = self
                .sky_atmosphere
                .as_ref()
                .map_or([0.28, 0.88, -0.38], |sky| sky.sun_direction);
            let fog_part = HeightFogPart::from_fog(self.config.height_fog)?;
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
                let mut fog_hook =
                    TransparentHeightFogHook::from_height_fog_config(&self.config.height_fog);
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
