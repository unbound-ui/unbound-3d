use unbound_3d_core::{DebugShadingMode, GpuLightBuffer, RenderLayerMask, RenderQualityTier};
use unbound_3d_render::math::camera_view_and_proj;
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, LoadOp, OutputColorContract, PassDesc,
    PassKind, PassResourceAccess, PassResourceBinding, RenderResult, RenderStrategy, StoreOp,
    StrategyFrameInput, StrategyFramePlan,
};

use crate::ibl_bake::GiProbeBindings;
use crate::passes::bloom_tonemap::{BloomTonemapConfig, BloomTonemapPart, MAX_BLOOM_MIP_LEVELS};
use crate::passes::csm_shadow::{CsmPcfKernel, CsmShadowConfig, CsmShadowPart};
use crate::passes::depth_normal_prepass::{DepthNormalPrepassConfig, DepthNormalPrepassPart};
use crate::passes::hiz_pyramid::{HiZPyramidConfig, HiZPyramidPart};
use crate::passes::motion_vectors::{
    MotionVectorsConfig, MotionVectorsFrameParams, MotionVectorsPart,
};
use crate::passes::sky_atmosphere::{SkyAtmosphereConfig, SkyAtmospherePart};
use crate::passes::ssr::{SsrConfig, SsrFrameParams, SsrInputs, SsrPart};

pub const DEFAULT_PBR_STRATEGY_NAME: &str = "default_pbr";

const IDENTITY_MAT4: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefaultPbrConfig {
    pub quality_tier: RenderQualityTier,
    pub shadows_enabled: bool,
    pub debug_mode: DebugShadingMode,
}

impl Default for DefaultPbrConfig {
    fn default() -> Self {
        Self {
            quality_tier: RenderQualityTier::Studio,
            shadows_enabled: true,
            debug_mode: DebugShadingMode::SolidLit,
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

    /// Updates the multi-light GPU light buffer snapshot.
    pub fn set_light_buffer(&mut self, light_buffer: GpuLightBuffer) {
        self.light_buffer = light_buffer;
    }

    /// Returns the currently bound Reflection Probe and SH9 Volume bindless handles.
    #[must_use]
    pub const fn gi_probe_bindings(&self) -> GiProbeBindings {
        self.gi_probe_bindings
    }

    /// Updates Reflection Probe and SH9 Volume bindless handles forwarded into `EnvironmentConstants`.
    pub fn set_gi_probe_bindings(&mut self, bindings: GiProbeBindings) {
        self.gi_probe_bindings = bindings;
    }

    /// Returns the optional Hi-Z depth pyramid configuration (`None` disables Hi-Z).
    #[must_use]
    pub const fn hiz_config(&self) -> Option<&HiZPyramidConfig> {
        self.hiz_config.as_ref()
    }

    /// Updates the optional Hi-Z depth pyramid configuration (Fail-Fast validated).
    pub fn set_hiz_config(&mut self, config: Option<HiZPyramidConfig>) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.hiz_config = config;
        Ok(())
    }

    /// Returns the optional SSR configuration (`None` disables SSR).
    #[must_use]
    pub const fn ssr_config(&self) -> Option<&SsrConfig> {
        self.ssr_config.as_ref()
    }

    /// Updates the optional SSR configuration (Fail-Fast validated).
    pub fn set_ssr_config(&mut self, config: Option<SsrConfig>) -> RenderResult<()> {
        if let Some(cfg) = &config {
            cfg.validate()?;
        }
        self.ssr_config = config;
        Ok(())
    }

    /// Returns whether SSR passes will be attached for the current configuration and debug mode.
    #[must_use]
    pub fn effective_ssr_enabled(&self) -> bool {
        self.ssr_config.as_ref().is_some_and(|cfg| cfg.enabled)
            && self.config.debug_mode == DebugShadingMode::SolidLit
    }

    /// Returns whether Hi-Z pyramid passes will be attached for the current configuration.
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

        // Stage 2: Forward PBR main pass (linear HDR color, optional Split-Specular-IBL MRT,
        // and Reverse-Z depth). When SSR is enabled, attach DepthNormalPrepass + MotionVectors +
        // Hi-Z Pyramid and route `spec_ibl_after_probe` into `SsrPart`.
        let sky_enabled = self.effective_sky_enabled();
        let ssr_enabled = self.effective_ssr_enabled();
        let hiz_enabled = self.effective_hiz_enabled();
        let camera_uniform = input.build_camera_uniform();

        let (prepass_out, motion_out) = if ssr_enabled {
            let (_view, view_proj) = camera_view_and_proj(&input.camera, aspect);
            let prepass_part = DepthNormalPrepassPart::new(DepthNormalPrepassConfig::standard(
                RenderLayerMask::ALL,
            ))?;
            let prepass = prepass_part.attach(&mut plan, view_proj, IDENTITY_MAT4)?;
            let mv_part = MotionVectorsPart::new(MotionVectorsConfig::standard())?;
            let mv_params = MotionVectorsFrameParams::from_frame_input(view_proj, input);
            let mv = mv_part.attach(&mut plan, prepass.depth_canvas, &mv_params, &[])?;
            (Some(prepass), Some(mv))
        } else {
            (None, None)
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
        let hdr_depth_id = if let Some(ref prepass) = prepass_out {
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

        let mut main_accesses = Vec::with_capacity(csm_shadow_canvases.len() + 3);
        for &shadow_canvas in &csm_shadow_canvases {
            main_accesses.push(PassResourceBinding {
                canvas: shadow_canvas,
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

        plan.add_pass(PassDesc {
            name: "main_hdr_pbr".to_owned(),
            kind: PassKind::Graphics,
            accesses: main_accesses,
            color_attachments: main_color_attachments,
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: hdr_depth_id,
                depth_load_op: if prepass_out.is_some() {
                    LoadOp::Load
                } else {
                    LoadOp::Clear(0.0)
                },
                depth_store_op: if sky_enabled || hiz_enabled || prepass_out.is_some() {
                    StoreOp::Store
                } else {
                    StoreOp::DontCare
                },
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: prepass_out.is_some(),
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        // Optional Stage 2b: Hi-Z depth pyramid and SSR energy-conserving composite.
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

        // Stage 3: Procedural sky atmosphere (SolidLit only, Reverse-Z read-only depth test).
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

        // Stage 4: HDR Bloom downsample/upsample chain + ACES Filmic Tonemap (SrgbEncodedUnorm8).
        let mut effective_bloom = self.bloom_config.clone();
        effective_bloom.bloom_enabled = self.effective_bloom_enabled();
        effective_bloom.apply_srgb_encoding = true;
        if self.config.quality_tier == RenderQualityTier::Ultra {
            effective_bloom.mip_levels = effective_bloom.mip_levels.clamp(5, MAX_BLOOM_MIP_LEVELS);
        }
        let bloom_part = BloomTonemapPart::new(effective_bloom)?;
        let _bloom_outputs = bloom_part.attach(
            &mut plan,
            active_hdr_color_id,
            output_id,
            viewport_width,
            viewport_height,
        )?;

        plan.validate()?;
        Ok(plan)
    }
}
