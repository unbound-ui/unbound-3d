use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{
    CullMode, FrontFace, GtaoConfig, HeightFogConfig, PbrVertex, RenderLayerMask,
    SurfaceShadingFlags, ToonMaterial,
};
use unbound_3d_render::contract::pass_desc::AlphaModeFilter;
use unbound_3d_render::math::{camera_view_and_proj, dot3, normalize3, viewport_aspect};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, DepthState, DepthStencilAttachmentDesc, DrawCommand,
    DrawPrimitive, DrawSortMode, GraphicsPipelineDesc, LoadOp, OutputColorContract, PassCommand,
    PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology,
    RenderError, RenderResult, RenderStrategy, ShaderBindingDesc, ShaderBindingKind,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage,
    StencilState, StoreOp, StrategyFrameInput, StrategyFramePlan, VertexAttributeDesc,
    VertexAttributeFormat, VertexBindingDesc, VertexInputLayout,
};

use crate::ibl_bake::GiProbeBindings;
use crate::mixed_style_spv::{
    MIXED_OUTLINE_FRAG_SPV, MIXED_OUTLINE_VERT_SPV, MIXED_PBR_FRAG_SPV, MIXED_PBR_VERT_SPV,
    MIXED_TOON_FRAG_SPV, MIXED_TOON_VERT_SPV,
};
use crate::passes::depth_normal_prepass::{
    PrepassStencilWriteGroup, STENCIL_SHADING_MODEL_PBR, STENCIL_SHADING_MODEL_TAG,
    STENCIL_SHADING_MODEL_TOON, stencil_outline_exclude_test_state, stencil_test_bits_equal,
};
use crate::passes::{
    BloomTonemapConfig, BloomTonemapPart, CsmShadowConfig, CsmShadowPart, DepthNormalPrepassConfig,
    DepthNormalPrepassPart, GtaoCameraParams, GtaoPart, GtaoPassConfig, HeightFogPart,
    HeightFogPassConfig, HiZPyramidConfig, HiZPyramidPart, MotionVectorsConfig,
    MotionVectorsFrameParams, MotionVectorsPart, SkyAtmosphereConfig, SkyAtmospherePart, SsrConfig,
    SsrFrameParams, SsrInputs, SsrPart,
};

pub const MIXED_STYLE_STRATEGY_NAME: &str = "mixed_style";

pub const MIXED_HDR_PBR_PASS_NAME: &str = "hdr_pbr_opaque";

pub const MIXED_HDR_TOON_PASS_NAME: &str = "hdr_toon_opaque";

pub const MIXED_HDR_OUTLINE_PASS_NAME: &str = "hdr_toon_outline";

pub const MIXED_HDR_COLOR_CANVAS_NAME: &str = "mixed_hdr_color";

pub const DEFAULT_MIXED_PBR_LAYER: RenderLayerMask = RenderLayerMask::layer(0);

pub const DEFAULT_MIXED_TOON_LAYER: RenderLayerMask = RenderLayerMask::layer(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MixedStyleLayerConfig {
    pub prepass_mask: RenderLayerMask,
    pub shadow_caster_mask: RenderLayerMask,
    pub pbr_mask: RenderLayerMask,
    pub toon_mask: RenderLayerMask,
    pub outline_mask: RenderLayerMask,
}

impl Default for MixedStyleLayerConfig {
    fn default() -> Self {
        let combined = DEFAULT_MIXED_PBR_LAYER.union(DEFAULT_MIXED_TOON_LAYER);
        Self {
            prepass_mask: combined,
            shadow_caster_mask: combined,
            pbr_mask: DEFAULT_MIXED_PBR_LAYER,
            toon_mask: DEFAULT_MIXED_TOON_LAYER,
            outline_mask: DEFAULT_MIXED_TOON_LAYER,
        }
    }
}

impl MixedStyleLayerConfig {
    #[must_use]
    pub const fn new(
        prepass_mask: RenderLayerMask,
        shadow_caster_mask: RenderLayerMask,
        pbr_mask: RenderLayerMask,
        toon_mask: RenderLayerMask,
        outline_mask: RenderLayerMask,
    ) -> Self {
        Self {
            prepass_mask,
            shadow_caster_mask,
            pbr_mask,
            toon_mask,
            outline_mask,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.prepass_mask.is_empty() {
            return Err(RenderError::InvalidInput(
                "mixed_style prepass_mask must not be empty".to_owned(),
            ));
        }
        if self.pbr_mask.is_empty() && self.toon_mask.is_empty() {
            return Err(RenderError::InvalidInput(
                "mixed_style requires at least one non-empty shading mask (pbr_mask or toon_mask)"
                    .to_owned(),
            ));
        }
        if self.pbr_mask.intersects(self.toon_mask) {
            return Err(RenderError::InvalidInput(
                "mixed_style pbr_mask and toon_mask must be disjoint to avoid double shading"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ToonLayerOverride {
    pub layer_mask: RenderLayerMask,
    pub material: ToonMaterial,
}

impl ToonLayerOverride {
    #[must_use]
    pub const fn new(layer_mask: RenderLayerMask, material: ToonMaterial) -> Self {
        Self {
            layer_mask,
            material,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MixedStylePbrSettings {
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
}

impl Default for MixedStylePbrSettings {
    fn default() -> Self {
        Self {
            base_color: [0.78, 0.76, 0.72],
            metallic: 0.05,
            roughness: 0.55,
        }
    }
}

impl MixedStylePbrSettings {
    pub fn validate(&self) -> RenderResult<()> {
        if !self.base_color.iter().all(|c| c.is_finite() && *c >= 0.0) {
            return Err(RenderError::InvalidInput(
                "mixed_style pbr_settings base_color must be finite and >= 0.0".to_owned(),
            ));
        }
        if !self.metallic.is_finite() || !(0.0..=1.0).contains(&self.metallic) {
            return Err(RenderError::InvalidInput(format!(
                "mixed_style pbr_settings metallic ({}) must be finite and in [0.0, 1.0]",
                self.metallic
            )));
        }
        if !self.roughness.is_finite() || !(0.0..=1.0).contains(&self.roughness) {
            return Err(RenderError::InvalidInput(format!(
                "mixed_style pbr_settings roughness ({}) must be finite and in [0.0, 1.0]",
                self.roughness
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixedStyleConfig {
    pub layers: MixedStyleLayerConfig,
    pub sun_direction: [f32; 3],
    pub sun_intensity: f32,
    pub clear_color: [f32; 4],
    pub pbr_settings: MixedStylePbrSettings,
    pub default_toon_material: ToonMaterial,
    pub toon_layer_overrides: Vec<ToonLayerOverride>,
    pub csm_config: CsmShadowConfig,
    pub gtao_config: GtaoPassConfig,
    pub sky_config: SkyAtmosphereConfig,
    pub height_fog_config: HeightFogPassConfig,
    pub bloom_tonemap_config: BloomTonemapConfig,
    pub sky_enabled: bool,
    pub capture_output: bool,
    #[serde(default)]
    pub gi_probe_bindings: GiProbeBindings,
    #[serde(default)]
    pub hiz_config: Option<HiZPyramidConfig>,
    #[serde(default)]
    pub ssr_config: Option<SsrConfig>,
    #[serde(default)]
    pub outline_exclude_mask: RenderLayerMask,
    #[serde(default)]
    pub decal_receiver_mask: Option<RenderLayerMask>,
}

impl Default for MixedStyleConfig {
    fn default() -> Self {
        let layers = MixedStyleLayerConfig::default();
        let sun_direction = [0.35, 0.78, 0.52];
        let light_travel_dir = [-sun_direction[0], -sun_direction[1], -sun_direction[2]];

        let mut csm_config = CsmShadowConfig::standard(light_travel_dir, layers.shadow_caster_mask);
        csm_config.cascade_count = 2;
        csm_config.split_lambda = 0.40;
        csm_config.resolution = 2048;
        csm_config.far_plane = 40.0;
        csm_config.capture_output = true;

        let gtao_inner = GtaoConfig {
            enabled: true,
            half_res: false,
            layer_mask: layers.prepass_mask,
            ..Default::default()
        };
        let mut gtao_config = GtaoPassConfig::standard(gtao_inner);
        gtao_config.capture_output = true;

        let mut sky_config = SkyAtmosphereConfig::from_sun_direction(sun_direction);
        sky_config.load_existing_color = true;
        sky_config.capture_output = true;

        let fog_inner = HeightFogConfig {
            enabled: true,
            density: 0.008,
            start_distance: 6.0,
            ..Default::default()
        };
        let mut height_fog_config = HeightFogPassConfig::new(fog_inner);
        height_fog_config.capture_output = true;

        let bloom_tonemap_config = BloomTonemapConfig::with_bloom(1.2, 0.12, 1.0);

        Self {
            layers,
            sun_direction,
            sun_intensity: 2.6,
            clear_color: [0.02, 0.02, 0.03, 1.0],
            pbr_settings: MixedStylePbrSettings::default(),
            default_toon_material: ToonMaterial::default(),
            toon_layer_overrides: Vec::new(),
            csm_config,
            gtao_config,
            sky_config,
            height_fog_config,
            bloom_tonemap_config,
            sky_enabled: true,
            capture_output: true,
            gi_probe_bindings: GiProbeBindings::disabled(),
            hiz_config: None,
            ssr_config: None,
            outline_exclude_mask: RenderLayerMask::EMPTY,
            decal_receiver_mask: None,
        }
    }
}

impl MixedStyleConfig {
    #[must_use]
    pub fn normalized_sun_direction(&self) -> [f32; 3] {
        normalize3(self.sun_direction, [0.0, 1.0, 0.0])
    }

    pub fn validate(&self) -> RenderResult<()> {
        self.layers.validate()?;
        if !self.sun_direction.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "mixed_style sun_direction must contain only finite values".to_owned(),
            ));
        }
        let sun_len_sq = dot3(self.sun_direction, self.sun_direction);
        if !sun_len_sq.is_finite() || sun_len_sq <= 1e-12 {
            return Err(RenderError::InvalidInput(
                "mixed_style sun_direction must be non-zero".to_owned(),
            ));
        }
        if !self.sun_intensity.is_finite() || self.sun_intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "mixed_style sun_intensity ({}) must be finite and >= 0.0",
                self.sun_intensity
            )));
        }
        if !self.clear_color.iter().all(|c| c.is_finite() && *c >= 0.0) {
            return Err(RenderError::InvalidInput(
                "mixed_style clear_color must contain only finite values >= 0.0".to_owned(),
            ));
        }
        self.pbr_settings.validate()?;
        if !self.default_toon_material.is_valid() {
            return Err(RenderError::InvalidInput(
                "mixed_style default_toon_material is invalid".to_owned(),
            ));
        }
        for (idx, item) in self.toon_layer_overrides.iter().enumerate() {
            if item.layer_mask.is_empty() {
                return Err(RenderError::InvalidInput(format!(
                    "mixed_style toon_layer_overrides[{idx}] layer_mask must not be empty"
                )));
            }
            if !self.layers.toon_mask.contains(item.layer_mask) {
                return Err(RenderError::InvalidInput(format!(
                    "mixed_style toon_layer_overrides[{idx}] layer_mask must be a subset of toon_mask"
                )));
            }
            if !item.material.is_valid() {
                return Err(RenderError::InvalidInput(format!(
                    "mixed_style toon_layer_overrides[{idx}] material is invalid"
                )));
            }
        }
        self.csm_config.validate()?;
        self.gtao_config.validate()?;
        self.sky_config.validate()?;
        self.height_fog_config.validate()?;
        self.bloom_tonemap_config.validate()?;
        if let Some(hiz) = &self.hiz_config {
            hiz.validate()?;
        }
        if let Some(ssr) = &self.ssr_config {
            ssr.validate()?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MixedStyleFrameTopology {
    pub prepass_pass_name: String,
    pub prepass_depth_canvas: CanvasId,
    pub prepass_normal_canvas: CanvasId,
    pub csm_pass_names: Vec<String>,
    pub gtao_compute_pass_name: Option<String>,
    pub gtao_blur_pass_name: Option<String>,
    pub hdr_color_canvas: CanvasId,
    pub post_fog_hdr_canvas: CanvasId,
    pub hiz_pass_name: Option<String>,
    pub ssr_trace_pass_name: Option<String>,
    pub ssr_composite_pass_name: Option<String>,
    pub bloom_tonemap_pass_names: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixedStylePassCounts {
    pub depth_normal_prepass: usize,
    pub csm_shadow_root: usize,
    pub gtao_compute: usize,
    pub hdr_pbr_opaque: usize,
    pub hdr_toon_opaque: usize,
    pub hdr_toon_outline: usize,
    pub sky_atmosphere: usize,
    pub height_fog: usize,
    pub bloom_tonemap_final: usize,
}

#[derive(Debug, Clone)]
pub struct MixedStyleStrategy {
    config: MixedStyleConfig,
    prepass: DepthNormalPrepassPart,
    csm: CsmShadowPart,
    gtao: GtaoPart,
    sky: SkyAtmospherePart,
    height_fog: HeightFogPart,
    bloom_tonemap: BloomTonemapPart,
    last_extent: Option<(u32, u32)>,
    detach_count: u64,
    last_topology: Option<MixedStyleFrameTopology>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct MixedPbrPushConstants {
    view_proj: [[f32; 4]; 4],
    light_dir_and_intensity: [f32; 4],
    shadow_offset_and_sxy: [f32; 4],
    albedo_and_sz: [f32; 4],
    material_and_flags: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct MixedToonPushConstants {
    view_proj: [[f32; 4]; 4],
    light_dir_and_intensity: [f32; 4],
    shadow_offset_and_sxy: [f32; 4],
    base_color_and_sz: [f32; 4],
    reception_and_cel: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct MixedOutlinePushConstants {
    view_proj: [[f32; 4]; 4],
    camera_pos_and_width: [f32; 4],
    outline_color: [f32; 4],
    distance_clamp: [f32; 4],
}

impl MixedStyleStrategy {
    pub fn new() -> RenderResult<Self> {
        Self::with_config(MixedStyleConfig::default())
    }

    pub fn with_config(mut config: MixedStyleConfig) -> RenderResult<Self> {
        let sun_dir = config.normalized_sun_direction();
        config.sun_direction = sun_dir;
        config.csm_config.light_direction = [-sun_dir[0], -sun_dir[1], -sun_dir[2]];
        config.csm_config.layer_mask = config.layers.shadow_caster_mask;
        config.sky_config.sun_direction = sun_dir;
        config.sky_config.load_existing_color = true;
        config.validate()?;

        let mut prepass_cfg =
            DepthNormalPrepassConfig::standard_with_stencil(config.layers.prepass_mask);
        prepass_cfg.front_face = FrontFace::CounterClockwise;
        prepass_cfg.capture_output = config.capture_output;
        prepass_cfg.stencil_write_groups = build_mixed_style_stencil_groups(&config);
        let prepass = DepthNormalPrepassPart::new(prepass_cfg)?;
        let csm = CsmShadowPart::new(config.csm_config.clone())?;
        let gtao = GtaoPart::new(config.gtao_config.clone())?;
        let sky = SkyAtmospherePart::new(config.sky_config.clone())?;
        let height_fog = HeightFogPart::new(config.height_fog_config.clone())?;
        let bloom_tonemap = BloomTonemapPart::new(config.bloom_tonemap_config.clone())?;

        Ok(Self {
            config,
            prepass,
            csm,
            gtao,
            sky,
            height_fog,
            bloom_tonemap,
            last_extent: None,
            detach_count: 0,
            last_topology: None,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &MixedStyleConfig {
        &self.config
    }

    #[must_use]
    pub const fn last_topology(&self) -> Option<&MixedStyleFrameTopology> {
        self.last_topology.as_ref()
    }

    #[must_use]
    pub const fn last_extent(&self) -> Option<(u32, u32)> {
        self.last_extent
    }

    #[must_use]
    pub const fn detach_count(&self) -> u64 {
        self.detach_count
    }

    #[must_use]
    pub fn audit_pass_counts(
        plan: &StrategyFramePlan,
        config: &MixedStyleConfig,
    ) -> MixedStylePassCounts {
        let csm_first = format!("{}_cascade_0", config.csm_config.pass_name_prefix);
        let mut counts = MixedStylePassCounts {
            depth_normal_prepass: 0,
            csm_shadow_root: 0,
            gtao_compute: 0,
            hdr_pbr_opaque: 0,
            hdr_toon_opaque: 0,
            hdr_toon_outline: 0,
            sky_atmosphere: 0,
            height_fog: 0,
            bloom_tonemap_final: 0,
        };
        for pass in &plan.passes {
            if pass.name == "depth_normal_prepass" {
                counts.depth_normal_prepass += 1;
            } else if pass.name == csm_first {
                counts.csm_shadow_root += 1;
            } else if pass.name == config.gtao_config.compute_pass_name {
                counts.gtao_compute += 1;
            } else if pass.name == MIXED_HDR_PBR_PASS_NAME {
                counts.hdr_pbr_opaque += 1;
            } else if pass.name == MIXED_HDR_TOON_PASS_NAME {
                counts.hdr_toon_opaque += 1;
            } else if pass.name == MIXED_HDR_OUTLINE_PASS_NAME {
                counts.hdr_toon_outline += 1;
            } else if pass.name == config.sky_config.pass_name {
                counts.sky_atmosphere += 1;
            } else if pass.name == config.height_fog_config.pass_name {
                counts.height_fog += 1;
            } else if pass.name == config.bloom_tonemap_config.tonemap_pass_name {
                counts.bloom_tonemap_final += 1;
            }
        }
        counts
    }
}

impl RenderStrategy for MixedStyleStrategy {
    fn name(&self) -> &str {
        MIXED_STYLE_STRATEGY_NAME
    }

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn on_resize(&mut self, width: u32, height: u32) {
        self.last_extent = Some((width.max(1), height.max(1)));
    }

    fn on_detach(&mut self) {
        self.last_extent = None;
        self.last_topology = None;
        self.detach_count = self.detach_count.saturating_add(1);
    }

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan> {
        let width = input.viewport_width.max(1);
        let height = input.viewport_height.max(1);
        let aspect = viewport_aspect(width as f32, height as f32);
        let (_view, view_proj) = camera_view_and_proj(&input.camera, aspect);
        let identity = Mat4::IDENTITY.to_cols_array_2d();
        let sun_dir = self.config.normalized_sun_direction();

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: input.output_canvas_name.clone(),
            format: input.output_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let output_canvas = plan.output_canvas;

        let prepass_out = self.prepass.attach(&mut plan, view_proj, identity)?;

        let csm_start_idx = plan.passes.len();
        let csm_out = self
            .csm
            .attach_with_aspect(&mut plan, &input.camera, aspect, identity)?;
        for pass in &mut plan.passes[csm_start_idx..] {
            for cmd in &mut pass.commands {
                if let PassCommand::Draw(draw) = cmd {
                    draw.primitive = DrawPrimitive::FilteredSortedInstances {
                        layer_mask: self.config.layers.shadow_caster_mask,
                        material_override: None,
                        pass_bucket: None,
                        sort_mode: DrawSortMode::BatchCoherent,
                        cast_shadow_only: true,
                        alpha_filter: Some(AlphaModeFilter::OpaqueOrMask),
                    };
                }
            }
        }

        let gtao_cam = GtaoCameraParams::from_camera_state(&input.camera, width, height);
        let gtao_out = self.gtao.attach(
            &mut plan,
            prepass_out.depth_canvas,
            prepass_out.normal_canvas,
            &gtao_cam,
            width,
            height,
            self.config.layers.prepass_mask,
        )?;

        let shadow_cascade0_canvas = csm_out.shadow_canvases[0];
        let (shadow_offset_and_sxy, shadow_sz) =
            extract_cascade0_ortho_params(&csm_out.shadow_uniform.light_view_proj[0], sun_dir);
        let ao_canvas_for_sampling = gtao_out.ao_canvas.unwrap_or(prepass_out.normal_canvas);
        let ao_active_f32 = if gtao_out.active { 1.0_f32 } else { 0.0_f32 };

        let hdr_color_canvas = plan.add_canvas(CanvasDesc {
            name: MIXED_HDR_COLOR_CANVAS_NAME.to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let mut hdr_initialized = false;

        if !self.config.layers.pbr_mask.is_empty() {
            let pbr_pipeline = register_layered_shading_pipeline(
                &mut plan,
                "mixed_pbr_opaque",
                MIXED_PBR_VERT_SPV,
                MIXED_PBR_FRAG_SPV,
                size_of::<MixedPbrPushConstants>() as u32,
                CullMode::Back,
                true,
                stencil_test_bits_equal(STENCIL_SHADING_MODEL_TAG, STENCIL_SHADING_MODEL_PBR),
            );
            let pbr_push = MixedPbrPushConstants {
                view_proj,
                light_dir_and_intensity: [
                    sun_dir[0],
                    sun_dir[1],
                    sun_dir[2],
                    self.config.sun_intensity,
                ],
                shadow_offset_and_sxy,
                albedo_and_sz: [
                    self.config.pbr_settings.base_color[0],
                    self.config.pbr_settings.base_color[1],
                    self.config.pbr_settings.base_color[2],
                    shadow_sz,
                ],
                material_and_flags: [
                    self.config.pbr_settings.metallic,
                    self.config.pbr_settings.roughness,
                    ao_active_f32,
                    1.0,
                ],
            };
            plan.add_pass(PassDesc {
                name: MIXED_HDR_PBR_PASS_NAME.to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: shadow_cascade0_canvas,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: ao_canvas_for_sampling,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: hdr_color_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                    PassResourceBinding {
                        canvas: prepass_out.depth_canvas,
                        access: PassResourceAccess::DepthStencilRead,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: hdr_color_canvas,
                    load_op: LoadOp::Clear(self.config.clear_color),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: Some(shared_readonly_depth_attachment(
                    prepass_out.depth_canvas,
                )),
                side_effect: false,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: pbr_pipeline,
                    push_constants: bytemuck::bytes_of(&pbr_push).to_vec(),
                    primitive: DrawPrimitive::FilteredSortedInstances {
                        layer_mask: self.config.layers.pbr_mask,
                        material_override: None,
                        pass_bucket: None,
                        sort_mode: DrawSortMode::FrontToBack,
                        cast_shadow_only: false,
                        alpha_filter: Some(AlphaModeFilter::OpaqueOrMask),
                    },
                })],
            });
            hdr_initialized = true;
        }

        if !self.config.layers.toon_mask.is_empty() {
            let toon_pipeline = register_layered_shading_pipeline(
                &mut plan,
                "mixed_toon_opaque",
                MIXED_TOON_VERT_SPV,
                MIXED_TOON_FRAG_SPV,
                size_of::<MixedToonPushConstants>() as u32,
                CullMode::Back,
                true,
                stencil_test_bits_equal(STENCIL_SHADING_MODEL_TAG, STENCIL_SHADING_MODEL_TOON),
            );
            let mut toon_commands = Vec::new();
            if self.config.toon_layer_overrides.is_empty() {
                toon_commands.push(build_toon_draw_command(
                    toon_pipeline,
                    self.config.layers.toon_mask,
                    &self.config.default_toon_material,
                    view_proj,
                    sun_dir,
                    self.config.sun_intensity,
                    shadow_offset_and_sxy,
                    shadow_sz,
                    gtao_out.active,
                ));
            } else {
                for entry in &self.config.toon_layer_overrides {
                    toon_commands.push(build_toon_draw_command(
                        toon_pipeline,
                        entry.layer_mask,
                        &entry.material,
                        view_proj,
                        sun_dir,
                        self.config.sun_intensity,
                        shadow_offset_and_sxy,
                        shadow_sz,
                        gtao_out.active,
                    ));
                }
            }
            let toon_load_op = if hdr_initialized {
                LoadOp::Load
            } else {
                LoadOp::Clear(self.config.clear_color)
            };
            plan.add_pass(PassDesc {
                name: MIXED_HDR_TOON_PASS_NAME.to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: shadow_cascade0_canvas,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: ao_canvas_for_sampling,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: hdr_color_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                    PassResourceBinding {
                        canvas: prepass_out.depth_canvas,
                        access: PassResourceAccess::DepthStencilRead,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: hdr_color_canvas,
                    load_op: toon_load_op,
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: Some(shared_readonly_depth_attachment(
                    prepass_out.depth_canvas,
                )),
                side_effect: false,
                capture_output: self.config.capture_output,
                commands: toon_commands,
            });
            hdr_initialized = true;
        }

        if !self.config.layers.outline_mask.is_empty() {
            let outline_pipeline = register_layered_shading_pipeline(
                &mut plan,
                "mixed_toon_outline",
                MIXED_OUTLINE_VERT_SPV,
                MIXED_OUTLINE_FRAG_SPV,
                size_of::<MixedOutlinePushConstants>() as u32,
                CullMode::Front,
                false,
                stencil_outline_exclude_test_state(),
            );
            let mat = &self.config.default_toon_material;
            let effective_width = if mat
                .shading_flags
                .contains(SurfaceShadingFlags::CAST_OUTLINE)
            {
                mat.outline_width.max(0.0)
            } else {
                0.0
            };
            let outline_push = MixedOutlinePushConstants {
                view_proj,
                camera_pos_and_width: [
                    input.camera.position[0],
                    input.camera.position[1],
                    input.camera.position[2],
                    effective_width,
                ],
                outline_color: mat.outline_color,
                distance_clamp: [
                    mat.outline_min_distance.max(1e-4),
                    mat.outline_max_distance
                        .max(mat.outline_min_distance.max(1e-4)),
                    0.0,
                    0.0,
                ],
            };
            let outline_load_op = if hdr_initialized {
                LoadOp::Load
            } else {
                LoadOp::Clear(self.config.clear_color)
            };
            plan.add_pass(PassDesc {
                name: MIXED_HDR_OUTLINE_PASS_NAME.to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: hdr_color_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                    PassResourceBinding {
                        canvas: prepass_out.depth_canvas,
                        access: PassResourceAccess::DepthStencilRead,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: hdr_color_canvas,
                    load_op: outline_load_op,
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: Some(shared_readonly_depth_attachment(
                    prepass_out.depth_canvas,
                )),
                side_effect: false,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: outline_pipeline,
                    push_constants: bytemuck::bytes_of(&outline_push).to_vec(),
                    primitive: DrawPrimitive::FilteredSortedInstances {
                        layer_mask: self.config.layers.outline_mask,
                        material_override: None,
                        pass_bucket: None,
                        sort_mode: DrawSortMode::BatchCoherent,
                        cast_shadow_only: false,
                        alpha_filter: Some(AlphaModeFilter::OpaqueOrMask),
                    },
                })],
            });
        }

        let ssr_enabled = self.config.ssr_config.as_ref().is_some_and(|c| c.enabled);
        let hiz_enabled = ssr_enabled || self.config.hiz_config.as_ref().is_some_and(|c| c.enabled);
        let hiz_out = if hiz_enabled {
            let mut hiz_cfg = self
                .config
                .hiz_config
                .clone()
                .unwrap_or_else(HiZPyramidConfig::standard);
            hiz_cfg.enabled = true;
            hiz_cfg.capture_output = self.config.capture_output;
            let hiz_part = HiZPyramidPart::new(hiz_cfg)?;
            hiz_part.attach(&mut plan, prepass_out.depth_canvas, width, height)?
        } else {
            None
        };

        let (post_ssr_hdr_canvas, ssr_trace_pass_name, ssr_composite_pass_name) = if ssr_enabled
            && let Some(ssr_cfg) = &self.config.ssr_config
            && let Some(ref hiz) = hiz_out
        {
            let camera_uniform = input.build_camera_uniform();
            let mv_part = MotionVectorsPart::new(MotionVectorsConfig::standard())?;
            let mv_params = MotionVectorsFrameParams::from_frame_input(view_proj, input);
            let mv_out = mv_part.attach(&mut plan, prepass_out.depth_canvas, &mv_params, &[])?;

            let spec_ibl_canvas = plan.add_canvas(CanvasDesc {
                name: "mixed_spec_ibl_after_probe".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            });
            plan.add_pass(PassDesc {
                name: "mixed_ssr_spec_ibl_init".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: spec_ibl_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                }],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: spec_ibl_canvas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: false,
                commands: Vec::new(),
            });

            let ssr_part = SsrPart::new(ssr_cfg.clone())?;
            let ssr_frame = SsrFrameParams::from_camera(
                &input.camera,
                width,
                height,
                hiz.mip_levels,
                camera_uniform.is_history_valid(),
            );
            let ssr_inputs = SsrInputs {
                hiz_depth: hiz.hiz_canvas,
                prepass_normal: prepass_out.normal_canvas,
                motion_vectors: mv_out.motion_canvas,
                prev_hdr: None,
                prev_hdr_is_history: false,
                scene_hdr: hdr_color_canvas,
                spec_ibl_after_probe: spec_ibl_canvas,
            };
            if let Some(ssr_out) =
                ssr_part.attach(&mut plan, ssr_inputs, ssr_frame, width, height)?
            {
                (
                    ssr_out.output_hdr_canvas,
                    Some(ssr_out.trace_pass_name),
                    Some(ssr_out.composite_pass_name),
                )
            } else {
                (hdr_color_canvas, None, None)
            }
        } else {
            (hdr_color_canvas, None, None)
        };

        if self.config.sky_enabled {
            let _sky_out = self.sky.attach(
                &mut plan,
                post_ssr_hdr_canvas,
                Some(prepass_out.depth_canvas),
                &input.camera,
                width,
                height,
            )?;
        }

        let fog_out = self.height_fog.attach_transient(
            &mut plan,
            post_ssr_hdr_canvas,
            prepass_out.depth_canvas,
            &input.camera,
            sun_dir,
            width,
            height,
        )?;

        let bloom_out = self.bloom_tonemap.attach(
            &mut plan,
            fog_out.output_canvas,
            output_canvas,
            width,
            height,
        )?;

        plan.validate()?;
        self.last_topology = Some(MixedStyleFrameTopology {
            prepass_pass_name: prepass_out.pass_name,
            prepass_depth_canvas: prepass_out.depth_canvas,
            prepass_normal_canvas: prepass_out.normal_canvas,
            csm_pass_names: csm_out.pass_names,
            gtao_compute_pass_name: gtao_out.compute_pass_name,
            gtao_blur_pass_name: gtao_out.blur_pass_name,
            hdr_color_canvas,
            post_fog_hdr_canvas: fog_out.output_canvas,
            hiz_pass_name: hiz_out.map(|h| h.pass_name),
            ssr_trace_pass_name,
            ssr_composite_pass_name,
            bloom_tonemap_pass_names: bloom_out.pass_names,
        });
        Ok(plan)
    }
}

fn build_mixed_style_stencil_groups(config: &MixedStyleConfig) -> Vec<PrepassStencilWriteGroup> {
    let decal_receivers = config.decal_receiver_mask.unwrap_or(config.layers.pbr_mask);
    let outline_excl = config.outline_exclude_mask;
    let prepass = config.layers.prepass_mask;
    let pbr = prepass.intersection(config.layers.pbr_mask);
    let toon = prepass.intersection(config.layers.toon_mask);
    let other = prepass.difference(pbr.union(toon));

    let mut groups = Vec::with_capacity(6);
    let push_partition =
        |groups: &mut Vec<PrepassStencilWriteGroup>, subset: RenderLayerMask, model_bits: u8| {
            if subset.is_empty() {
                return;
            }
            let recv = subset.intersection(decal_receivers);
            let norecv = subset.difference(decal_receivers);
            for (mask_part, receives_decals) in [(recv, true), (norecv, false)] {
                if mask_part.is_empty() {
                    continue;
                }
                let excl = mask_part.intersection(outline_excl);
                let incl = mask_part.difference(outline_excl);
                if !incl.is_empty() {
                    groups.push(PrepassStencilWriteGroup::for_surface(
                        incl,
                        model_bits,
                        receives_decals,
                        false,
                    ));
                }
                if !excl.is_empty() {
                    groups.push(PrepassStencilWriteGroup::for_surface(
                        excl,
                        model_bits,
                        receives_decals,
                        true,
                    ));
                }
            }
        };

    push_partition(&mut groups, pbr, STENCIL_SHADING_MODEL_PBR);
    push_partition(&mut groups, toon, STENCIL_SHADING_MODEL_TOON);
    push_partition(&mut groups, other, STENCIL_SHADING_MODEL_PBR);
    groups
}

const fn shared_readonly_depth_attachment(depth_canvas: CanvasId) -> DepthStencilAttachmentDesc {
    DepthStencilAttachmentDesc {
        canvas: depth_canvas,
        depth_load_op: LoadOp::Load,
        depth_store_op: StoreOp::Store,
        stencil_load_op: LoadOp::Load,
        stencil_store_op: StoreOp::Store,
        read_only: true,
    }
}

fn full_pbr_vertex_layout() -> VertexInputLayout {
    VertexInputLayout {
        bindings: vec![VertexBindingDesc {
            binding: 0,
            stride: size_of::<PbrVertex>() as u32,
            per_instance: false,
        }],
        attributes: vec![
            VertexAttributeDesc {
                location: 0,
                binding: 0,
                offset: offset_of!(PbrVertex, position) as u32,
                format: VertexAttributeFormat::Float3,
            },
            VertexAttributeDesc {
                location: 1,
                binding: 0,
                offset: offset_of!(PbrVertex, normal) as u32,
                format: VertexAttributeFormat::Float3,
            },
            VertexAttributeDesc {
                location: 2,
                binding: 0,
                offset: offset_of!(PbrVertex, uv0) as u32,
                format: VertexAttributeFormat::Float2,
            },
            VertexAttributeDesc {
                location: 3,
                binding: 0,
                offset: offset_of!(PbrVertex, tangent) as u32,
                format: VertexAttributeFormat::Float4,
            },
            VertexAttributeDesc {
                location: 4,
                binding: 0,
                offset: offset_of!(PbrVertex, color) as u32,
                format: VertexAttributeFormat::Float3,
            },
        ],
    }
}

#[expect(clippy::too_many_arguments)]
fn register_layered_shading_pipeline(
    plan: &mut StrategyFramePlan,
    label: &str,
    vert_spv: &[u32],
    frag_spv: &[u32],
    push_constant_size: u32,
    cull_mode: CullMode,
    bind_shadow_and_ao: bool,
    stencil_state: StencilState,
) -> ShaderPipelineHandle {
    let frag_bindings = if bind_shadow_and_ao {
        vec![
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
        ]
    } else {
        Vec::new()
    };

    plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: vert_spv.to_vec(),
            source_label: format!("{label}.vert"),
            reflection: ShaderReflectionDesc {
                push_constant_size,
                bindings: Vec::new(),
                workgroup_size: [0, 0, 0],
            },
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: frag_spv.to_vec(),
            source_label: format!("{label}.frag"),
            reflection: ShaderReflectionDesc {
                push_constant_size,
                bindings: frag_bindings,
                workgroup_size: [0, 0, 0],
            },
        }),
        vertex_layout: full_pbr_vertex_layout(),
        topology: PrimitiveTopology::TriangleList,
        polygon_mode: PolygonMode::Fill,
        cull_mode,
        front_face: FrontFace::CounterClockwise,
        depth_state: DepthState::REVERSE_Z_READ_ONLY,
        stencil_state,
        color_formats: vec![CanvasFormat::Rgba16Float],
        blend_states: vec![BlendState::OPAQUE],
        depth_stencil_format: Some(CanvasFormat::D32FloatS8Uint),
        msaa_samples: 1,
        push_constant_size,
    }))
}

#[expect(clippy::too_many_arguments)]
fn build_toon_draw_command(
    pipeline: ShaderPipelineHandle,
    layer_mask: RenderLayerMask,
    material: &ToonMaterial,
    view_proj: [[f32; 4]; 4],
    sun_dir: [f32; 3],
    sun_intensity: f32,
    shadow_offset_and_sxy: [f32; 4],
    shadow_sz: f32,
    gtao_active: bool,
) -> PassCommand {
    let eff_flags = if gtao_active {
        material.shading_flags.sanitized()
    } else {
        material
            .shading_flags
            .sanitized()
            .without(SurfaceShadingFlags::RECEIVE_AO)
    };
    let eff_weights = material.reception_weights.effective_with_flags(eff_flags);
    let push = MixedToonPushConstants {
        view_proj,
        light_dir_and_intensity: [sun_dir[0], sun_dir[1], sun_dir[2], sun_intensity],
        shadow_offset_and_sxy,
        base_color_and_sz: [
            material.base_color[0].max(0.0),
            material.base_color[1].max(0.0),
            material.base_color[2].max(0.0),
            shadow_sz,
        ],
        reception_and_cel: [
            eff_weights.shadow,
            eff_weights.ao,
            material.cel_threshold.clamp(0.0, 1.0),
            f32::from_bits(eff_flags.bits()),
        ],
    };
    PassCommand::Draw(DrawCommand {
        pipeline,
        push_constants: bytemuck::bytes_of(&push).to_vec(),
        primitive: DrawPrimitive::FilteredSortedInstances {
            layer_mask,
            material_override: None,
            pass_bucket: None,
            sort_mode: DrawSortMode::FrontToBack,
            cast_shadow_only: false,
            alpha_filter: Some(AlphaModeFilter::OpaqueOrMask),
        },
    })
}

fn extract_cascade0_ortho_params(
    light_view_proj: &[[f32; 4]; 4],
    dir_to_sun: [f32; 3],
) -> ([f32; 4], f32) {
    let light_fwd = -Vec3::from_array(dir_to_sun).normalize_or(Vec3::NEG_Y);
    let up_hint = if light_fwd.y.abs() > 0.99 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let light_right = light_fwd.cross(up_hint).normalize_or(Vec3::X);
    let row0 = Vec3::new(
        light_view_proj[0][0],
        light_view_proj[1][0],
        light_view_proj[2][0],
    );
    let row2 = Vec3::new(
        light_view_proj[0][2],
        light_view_proj[1][2],
        light_view_proj[2][2],
    );
    let s_xy = row0.dot(light_right);
    let s_z = row2.dot(light_fwd);
    let tx = light_view_proj[3][0];
    let ty = light_view_proj[3][1];
    let tz = light_view_proj[3][2];
    ([tx, ty, tz, s_xy], s_z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use unbound_3d_core::MaterialReceptionWeights;

    #[test]
    fn mixed_style_default_plan_has_zero_pass_duplication_and_shared_depth() {
        let mut strategy = MixedStyleStrategy::new().expect("default mixed style strategy");
        assert_eq!(strategy.name(), MIXED_STYLE_STRATEGY_NAME);
        assert_eq!(
            strategy.output_color_contract(),
            OutputColorContract::SrgbEncodedUnorm8
        );

        let input = StrategyFrameInput::new(320, 180);
        let plan = strategy
            .build_frame_plan(&input)
            .expect("build mixed style frame plan");
        plan.validate().expect("plan must validate");

        let counts = MixedStyleStrategy::audit_pass_counts(&plan, strategy.config());
        assert_eq!(counts.depth_normal_prepass, 1);
        assert_eq!(counts.csm_shadow_root, 1);
        assert_eq!(counts.gtao_compute, 1);
        assert_eq!(counts.hdr_pbr_opaque, 1);
        assert_eq!(counts.hdr_toon_opaque, 1);
        assert_eq!(counts.hdr_toon_outline, 1);
        assert_eq!(counts.sky_atmosphere, 1);
        assert_eq!(counts.height_fog, 1);
        assert_eq!(counts.bloom_tonemap_final, 1);

        for canvas in &plan.canvases {
            assert_eq!(
                canvas.msaa_samples, 1,
                "canvas {} must use msaa_samples = 1",
                canvas.name
            );
        }

        let topo = strategy.last_topology().expect("topology recorded");
        for pass_name in [
            MIXED_HDR_PBR_PASS_NAME,
            MIXED_HDR_TOON_PASS_NAME,
            MIXED_HDR_OUTLINE_PASS_NAME,
        ] {
            let pass = plan
                .passes
                .iter()
                .find(|p| p.name == pass_name)
                .expect("layered pass exists");
            let ds = pass
                .depth_stencil_attachment
                .expect("shared depth attached");
            assert_eq!(ds.canvas, topo.prepass_depth_canvas);
            assert_eq!(ds.depth_load_op, LoadOp::Load);
            assert!(ds.read_only);
        }

        for csm_name in &topo.csm_pass_names {
            let pass = plan
                .passes
                .iter()
                .find(|p| &p.name == csm_name)
                .expect("csm pass exists");
            for cmd in &pass.commands {
                match cmd {
                    PassCommand::Draw(draw) => match draw.primitive {
                        DrawPrimitive::FilteredSortedInstances {
                            cast_shadow_only, ..
                        } => assert!(cast_shadow_only),
                        _ => panic!("csm pass must use FilteredSortedInstances"),
                    },
                    PassCommand::DispatchCompute(_) | PassCommand::DispatchComputeIndirect(_) => {
                        panic!("csm pass must be graphics")
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_style_rejects_overlapping_pbr_and_toon_layers() {
        let mut cfg = MixedStyleConfig::default();
        cfg.layers.toon_mask = cfg.layers.pbr_mask;
        assert!(MixedStyleStrategy::with_config(cfg).is_err());
    }

    #[test]
    fn mixed_style_supports_multi_material_toon_overrides_in_single_pass() {
        let face_layer = RenderLayerMask::layer(1);
        let cloth_layer = RenderLayerMask::layer(2);
        let mut cfg = MixedStyleConfig::default();
        cfg.layers.toon_mask = face_layer.union(cloth_layer);
        cfg.layers.outline_mask = cfg.layers.toon_mask;
        cfg.layers.prepass_mask = cfg.layers.pbr_mask.union(cfg.layers.toon_mask);
        cfg.layers.shadow_caster_mask = cfg.layers.prepass_mask;
        cfg.toon_layer_overrides = vec![
            ToonLayerOverride::new(
                face_layer,
                ToonMaterial::default().with_reception_weights(MaterialReceptionWeights::TOON_FACE),
            ),
            ToonLayerOverride::new(
                cloth_layer,
                ToonMaterial::default()
                    .with_reception_weights(MaterialReceptionWeights::TOON_CLOTH),
            ),
        ];

        let mut strategy = MixedStyleStrategy::with_config(cfg).expect("multi-toon strategy");
        let plan = strategy
            .build_frame_plan(&StrategyFrameInput::new(256, 256))
            .expect("build plan");
        let counts = MixedStyleStrategy::audit_pass_counts(&plan, strategy.config());
        assert_eq!(counts.hdr_toon_opaque, 1);

        let toon_pass = plan
            .passes
            .iter()
            .find(|p| p.name == MIXED_HDR_TOON_PASS_NAME)
            .expect("hdr_toon_opaque exists");
        assert_eq!(toon_pass.commands.len(), 2);
    }
}
