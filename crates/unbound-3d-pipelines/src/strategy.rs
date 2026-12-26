use unbound_3d_core::{DebugShadingMode, GpuLightBuffer, RenderLayerMask, RenderQualityTier};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, LoadOp, OutputColorContract, PassDesc,
    PassKind, PassResourceAccess, PassResourceBinding, RenderResult, RenderStrategy, StoreOp,
    StrategyFrameInput, StrategyFramePlan,
};

use crate::passes::bloom_tonemap::{BloomTonemapConfig, BloomTonemapPart, MAX_BLOOM_MIP_LEVELS};
use crate::passes::csm_shadow::{CsmPcfKernel, CsmShadowConfig, CsmShadowPart};
use crate::passes::sky_atmosphere::{SkyAtmosphereConfig, SkyAtmospherePart};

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

    pub fn set_light_buffer(&mut self, light_buffer: GpuLightBuffer) {
        self.light_buffer = light_buffer;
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

        let sky_enabled = self.effective_sky_enabled();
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
        let hdr_depth_id = plan.add_canvas(CanvasDesc {
            name: "hdr_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        let mut main_accesses = Vec::with_capacity(csm_shadow_canvases.len() + 2);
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
        main_accesses.push(PassResourceBinding {
            canvas: hdr_depth_id,
            access: PassResourceAccess::DepthStencilWrite,
        });

        plan.add_pass(PassDesc {
            name: "main_hdr_pbr".to_owned(),
            kind: PassKind::Graphics,
            accesses: main_accesses,
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_color_id,
                load_op: LoadOp::Clear([0.02, 0.02, 0.03, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: hdr_depth_id,
                depth_load_op: LoadOp::Clear(0.0),
                depth_store_op: if sky_enabled {
                    StoreOp::Store
                } else {
                    StoreOp::DontCare
                },
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        if sky_enabled && let Some(sky_cfg) = &self.sky_atmosphere {
            let mut effective_sky = sky_cfg.clone();
            effective_sky.reverse_z = true;
            effective_sky.load_existing_color = true;
            let sky_part = SkyAtmospherePart::new(effective_sky)?;
            let _sky_outputs = sky_part.attach(
                &mut plan,
                hdr_color_id,
                Some(hdr_depth_id),
                &input.camera,
                viewport_width,
                viewport_height,
            )?;
        }

        let mut effective_bloom = self.bloom_config.clone();
        effective_bloom.bloom_enabled = self.effective_bloom_enabled();
        effective_bloom.apply_srgb_encoding = true;
        if self.config.quality_tier == RenderQualityTier::Ultra {
            effective_bloom.mip_levels = effective_bloom.mip_levels.clamp(5, MAX_BLOOM_MIP_LEVELS);
        }
        let bloom_part = BloomTonemapPart::new(effective_bloom)?;
        let _bloom_outputs = bloom_part.attach(
            &mut plan,
            hdr_color_id,
            output_id,
            viewport_width,
            viewport_height,
        )?;

        plan.validate()?;
        Ok(plan)
    }
}
