use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CameraProjection, CameraState, CullMode, FrontFace};
use unbound_3d_render::math::{dot3, look_at_rh, normalize3, viewport_aspect};
use unbound_3d_render::{
    BlendState, CanvasId, ColorAttachmentDesc, CompareOp, DepthState, DepthStencilAttachmentDesc,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError,
    RenderResult, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc,
    ShaderStage, StencilState, StoreOp, StrategyFramePlan, VertexInputLayout,
};

use crate::ibl::SkyIblParams;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct SkyAtmospherePushConstants {
    camera_right_far_z: [f32; 4],
    camera_up_sun_cos: [f32; 4],
    camera_forward_sun_intensity: [f32; 4],
    sun_dir_rayleigh: [f32; 4],
    zenith_tint_mie: [f32; 4],
    horizon_tint_mie_g: [f32; 4],
    ground_color_disc_intensity: [f32; 4],
    atmosphere_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct SkyAtmosphereCouplingParams {
    pub sun_direction: [f32; 3],
    pub sun_elevation: f32,
    pub sun_transmittance: [f32; 3],
    pub sun_above_horizon: f32,
    pub sun_direct_radiance: [f32; 3],
    pub day_factor: f32,
    pub ambient_zenith_radiance: [f32; 3],
    pub twilight_factor: f32,
    pub ambient_horizon_radiance: [f32; 3],
    pub mie_anisotropy: f32,
    pub ambient_ground_radiance: [f32; 3],
    pub sky_luminance_scale: f32,
}

const _: () = {
    assert!(size_of::<SkyAtmosphereCouplingParams>() == 96);
    assert!(offset_of!(SkyAtmosphereCouplingParams, sun_direction) == 0);
    assert!(offset_of!(SkyAtmosphereCouplingParams, sun_transmittance) == 16);
    assert!(offset_of!(SkyAtmosphereCouplingParams, sun_direct_radiance) == 32);
    assert!(offset_of!(SkyAtmosphereCouplingParams, ambient_zenith_radiance) == 48);
    assert!(offset_of!(SkyAtmosphereCouplingParams, ambient_horizon_radiance) == 64);
    assert!(offset_of!(SkyAtmosphereCouplingParams, ambient_ground_radiance) == 80);
};

impl SkyAtmosphereCouplingParams {
    pub fn validate(&self) -> RenderResult<()> {
        if !self.sun_direction.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "sky_atmosphere coupling sun_direction must be finite".to_owned(),
            ));
        }
        let len_sq = dot3(self.sun_direction, self.sun_direction);
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return Err(RenderError::InvalidInput(
                "sky_atmosphere coupling sun_direction must be non-zero".to_owned(),
            ));
        }
        for (label, rgb) in [
            ("sun_transmittance", self.sun_transmittance),
            ("sun_direct_radiance", self.sun_direct_radiance),
            ("ambient_zenith_radiance", self.ambient_zenith_radiance),
            ("ambient_horizon_radiance", self.ambient_horizon_radiance),
            ("ambient_ground_radiance", self.ambient_ground_radiance),
        ] {
            if !rgb.iter().all(|c| c.is_finite() && *c >= 0.0) {
                return Err(RenderError::InvalidInput(format!(
                    "sky_atmosphere coupling {label} ({rgb:?}) must be finite and >= 0.0"
                )));
            }
        }
        if !self.sun_transmittance.iter().all(|c| *c <= 1.0) {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere coupling sun_transmittance ({:?}) must be <= 1.0",
                self.sun_transmittance
            )));
        }
        for (label, scalar) in [
            ("sun_above_horizon", self.sun_above_horizon),
            ("day_factor", self.day_factor),
            ("twilight_factor", self.twilight_factor),
        ] {
            if !scalar.is_finite() || !(0.0..=1.0).contains(&scalar) {
                return Err(RenderError::InvalidInput(format!(
                    "sky_atmosphere coupling {label} ({scalar}) must be in [0.0, 1.0]"
                )));
            }
        }
        if !self.sun_elevation.is_finite() || !(-1.0..=1.0).contains(&self.sun_elevation) {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere coupling sun_elevation ({}) must be in [-1.0, 1.0]",
                self.sun_elevation
            )));
        }
        if !self.mie_anisotropy.is_finite() || !(-0.99..=0.99).contains(&self.mie_anisotropy) {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere coupling mie_anisotropy ({}) must be in [-0.99, 0.99]",
                self.mie_anisotropy
            )));
        }
        if !self.sky_luminance_scale.is_finite() || self.sky_luminance_scale < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere coupling sky_luminance_scale ({}) must be finite and >= 0.0",
                self.sky_luminance_scale
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn sample_ambient_hemisphere(&self, normal_y: f32) -> [f32; 3] {
        let ny = if normal_y.is_finite() {
            normal_y.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        if ny >= 0.0 {
            lerp3(
                self.ambient_horizon_radiance,
                self.ambient_zenith_radiance,
                ny,
            )
        } else {
            lerp3(
                self.ambient_horizon_radiance,
                self.ambient_ground_radiance,
                -ny,
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkyAtmosphereConfig {
    pub pass_name: String,
    pub sun_direction: [f32; 3],
    pub sun_intensity: f32,
    pub sun_angular_radius_rad: f32,
    pub sun_disc_intensity: f32,
    pub rayleigh_strength: f32,
    pub mie_strength: f32,
    pub mie_anisotropy: f32,
    pub zenith_tint: [f32; 3],
    pub horizon_tint: [f32; 3],
    pub ground_color: [f32; 3],
    pub horizon_falloff: f32,
    pub exposure: f32,
    pub sky_luminance_scale: f32,
    pub reverse_z: bool,
    pub load_existing_color: bool,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl SkyAtmosphereConfig {
    #[must_use]
    pub fn from_sun_direction(sun_direction: [f32; 3]) -> Self {
        Self {
            pass_name: "sky_atmosphere".to_owned(),
            sun_direction,
            sun_intensity: 1.0,
            sun_angular_radius_rad: 0.032,
            sun_disc_intensity: 18.0,
            rayleigh_strength: 1.0,
            mie_strength: 0.35,
            mie_anisotropy: 0.76,
            zenith_tint: [1.0, 1.0, 1.0],
            horizon_tint: [1.0, 1.0, 1.0],
            ground_color: [0.16, 0.15, 0.14],
            horizon_falloff: 2.8,
            exposure: 1.0,
            sky_luminance_scale: 1.0,
            reverse_z: true,
            load_existing_color: true,
            side_effect: false,
            capture_output: true,
        }
    }

    #[must_use]
    pub fn noon() -> Self {
        Self::from_sun_direction([0.15, 0.92, -0.36])
    }

    #[must_use]
    pub fn sunset() -> Self {
        Self::from_sun_direction([0.10, 0.08, -0.99])
    }

    #[must_use]
    pub fn normalized_sun_direction(&self) -> [f32; 3] {
        normalize3(self.sun_direction, [0.0, 1.0, 0.0])
    }

    #[must_use]
    pub fn to_coupling_params(&self) -> SkyAtmosphereCouplingParams {
        evaluate_sky_coupling(self)
    }

    #[must_use]
    pub fn to_ibl_params(&self) -> SkyIblParams {
        let sun_dir = self.normalized_sun_direction();
        let mut params = SkyIblParams::from_sun_direction(sun_dir, self.sun_intensity.max(0.0));
        params.zenith_color = [
            params.zenith_color[0] * self.zenith_tint[0].max(0.0),
            params.zenith_color[1] * self.zenith_tint[1].max(0.0),
            params.zenith_color[2] * self.zenith_tint[2].max(0.0),
        ];
        params.horizon_color = [
            params.horizon_color[0] * self.horizon_tint[0].max(0.0),
            params.horizon_color[1] * self.horizon_tint[1].max(0.0),
            params.horizon_color[2] * self.horizon_tint[2].max(0.0),
        ];
        let ground_day = 0.14 + 0.86 * smoothstep(-0.12, 0.32, sun_dir[1]);
        params.ground_color = [
            self.ground_color[0].max(0.0) * ground_day,
            self.ground_color[1].max(0.0) * ground_day,
            self.ground_color[2].max(0.0) * ground_day,
        ];
        params.ambient_scale = (self.exposure * self.sky_luminance_scale).max(0.0);
        params
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "sky_atmosphere pass_name must not be empty".to_owned(),
            ));
        }
        if !self.sun_direction.iter().all(|v| v.is_finite()) {
            return Err(RenderError::InvalidInput(
                "sky_atmosphere sun_direction must contain only finite values".to_owned(),
            ));
        }
        let sun_len_sq = dot3(self.sun_direction, self.sun_direction);
        if !sun_len_sq.is_finite() || sun_len_sq <= 1e-12 {
            return Err(RenderError::InvalidInput(
                "sky_atmosphere sun_direction must be non-zero".to_owned(),
            ));
        }
        if !self.sun_intensity.is_finite() || self.sun_intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere sun_intensity ({}) must be finite and >= 0.0",
                self.sun_intensity
            )));
        }
        if !self.sun_angular_radius_rad.is_finite()
            || self.sun_angular_radius_rad <= 0.0
            || self.sun_angular_radius_rad > core::f32::consts::FRAC_PI_4
        {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere sun_angular_radius_rad ({}) must be finite and in (0, PI/4]",
                self.sun_angular_radius_rad
            )));
        }
        if !self.sun_disc_intensity.is_finite() || self.sun_disc_intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere sun_disc_intensity ({}) must be finite and >= 0.0",
                self.sun_disc_intensity
            )));
        }
        if !self.rayleigh_strength.is_finite() || self.rayleigh_strength < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere rayleigh_strength ({}) must be finite and >= 0.0",
                self.rayleigh_strength
            )));
        }
        if !self.mie_strength.is_finite() || self.mie_strength < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere mie_strength ({}) must be finite and >= 0.0",
                self.mie_strength
            )));
        }
        if !self.mie_anisotropy.is_finite()
            || self.mie_anisotropy <= -0.99
            || self.mie_anisotropy >= 0.99
        {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere mie_anisotropy ({}) must be finite and in (-0.99, 0.99)",
                self.mie_anisotropy
            )));
        }
        if !self.horizon_falloff.is_finite() || self.horizon_falloff <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere horizon_falloff ({}) must be finite and > 0.0",
                self.horizon_falloff
            )));
        }
        if !self.exposure.is_finite() || self.exposure <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere exposure ({}) must be finite and > 0.0",
                self.exposure
            )));
        }
        if !self.sky_luminance_scale.is_finite() || self.sky_luminance_scale < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere sky_luminance_scale ({}) must be finite and >= 0.0",
                self.sky_luminance_scale
            )));
        }
        for (label, color) in [
            ("zenith_tint", self.zenith_tint),
            ("horizon_tint", self.horizon_tint),
            ("ground_color", self.ground_color),
        ] {
            if !color.iter().all(|c| c.is_finite() && *c >= 0.0) {
                return Err(RenderError::InvalidInput(format!(
                    "sky_atmosphere {label} ({color:?}) must be finite and >= 0.0"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkyAtmosphereOutputs {
    pub pass_name: String,
    pub hdr_canvas: CanvasId,
    pub depth_canvas: Option<CanvasId>,
    pub pipeline: ShaderPipelineHandle,
}

#[derive(Debug, Clone)]
pub struct SkyAtmospherePart {
    config: SkyAtmosphereConfig,
}

impl SkyAtmospherePart {
    pub fn new(config: SkyAtmosphereConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &SkyAtmosphereConfig {
        &self.config
    }

    #[must_use]
    pub fn coupling_params(&self) -> SkyAtmosphereCouplingParams {
        evaluate_sky_coupling(&self.config)
    }

    pub fn set_sun_direction(&mut self, sun_direction: [f32; 3]) -> RenderResult<()> {
        let mut next = self.config.clone();
        next.sun_direction = sun_direction;
        next.validate()?;
        self.config = next;
        Ok(())
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        hdr_canvas: CanvasId,
        depth_canvas: Option<CanvasId>,
        camera: &CameraState,
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<SkyAtmosphereOutputs> {
        let hdr_format = plan
            .canvases
            .get(hdr_canvas.raw() as usize)
            .map(|c| c.format)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "sky_atmosphere hdr_canvas {} out of bounds",
                    hdr_canvas.raw()
                ))
            })?;
        if hdr_format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "sky_atmosphere hdr_canvas format {hdr_format:?} must be a color format"
            )));
        }

        let depth_format = if let Some(depth_id) = depth_canvas {
            let fmt = plan
                .canvases
                .get(depth_id.raw() as usize)
                .map(|c| c.format)
                .ok_or_else(|| {
                    RenderError::InvalidInput(format!(
                        "sky_atmosphere depth_canvas {} out of bounds",
                        depth_id.raw()
                    ))
                })?;
            if !fmt.has_depth() {
                return Err(RenderError::InvalidInput(format!(
                    "sky_atmosphere depth_canvas format {fmt:?} must be a depth format"
                )));
            }
            Some(fmt)
        } else {
            None
        };

        let depth_state = if depth_format.is_some() {
            if self.config.reverse_z {
                DepthState::REVERSE_Z_READ_ONLY
            } else {
                DepthState {
                    test_enabled: true,
                    write_enabled: false,
                    compare_op: CompareOp::LessOrEqual,
                }
            }
        } else {
            DepthState::DISABLED
        };

        let push_size = core::mem::size_of::<SkyAtmospherePushConstants>() as u32;
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: SKY_ATMOSPHERE_VERT_SPV.to_vec(),
                source_label: "pluggable_sky_atmosphere.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "main".to_owned(),
                spirv_words: SKY_ATMOSPHERE_FRAG_SPV.to_vec(),
                source_label: "pluggable_sky_atmosphere.frag".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            }),
            vertex_layout: VertexInputLayout::default(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            depth_state,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::OPAQUE],
            color_formats: vec![hdr_format],
            depth_stencil_format: depth_format,
            msaa_samples: 1,
            push_constant_size: push_size,
        }));

        let push_payload =
            build_push_constants(&self.config, camera, viewport_width, viewport_height);
        let mut accesses = vec![PassResourceBinding {
            canvas: hdr_canvas,
            access: PassResourceAccess::ColorAttachmentWrite,
        }];
        let depth_stencil_attachment = if let Some(depth_id) = depth_canvas {
            accesses.push(PassResourceBinding {
                canvas: depth_id,
                access: PassResourceAccess::DepthStencilRead,
            });
            Some(DepthStencilAttachmentDesc {
                canvas: depth_id,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::Load,
                stencil_store_op: StoreOp::Store,
                read_only: true,
            })
        } else {
            None
        };

        let color_load_op = if self.config.load_existing_color {
            LoadOp::Load
        } else {
            LoadOp::Clear([0.0, 0.0, 0.0, 1.0])
        };

        plan.add_pass(PassDesc {
            name: self.config.pass_name.clone(),
            kind: PassKind::Graphics,
            accesses,
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: hdr_canvas,
                load_op: color_load_op,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline,
                push_constants: bytemuck::bytes_of(&push_payload).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        Ok(SkyAtmosphereOutputs {
            pass_name: self.config.pass_name.clone(),
            hdr_canvas,
            depth_canvas,
            pipeline,
        })
    }
}

#[must_use]
pub fn evaluate_sky_transmittance(sun_direction: [f32; 3]) -> [f32; 3] {
    let sun_dir = normalize3(sun_direction, [0.0, 1.0, 0.0]);
    let sun_air_mass = 1.0 / (sun_dir[1].max(0.0) + 0.14);
    [
        (-0.058 * sun_air_mass * 0.55).exp(),
        (-0.135 * sun_air_mass * 0.55).exp(),
        (-0.331 * sun_air_mass * 0.55).exp(),
    ]
}

#[must_use]
pub fn evaluate_sky_coupling(config: &SkyAtmosphereConfig) -> SkyAtmosphereCouplingParams {
    let sun_dir = config.normalized_sun_direction();
    let sun_elev = sun_dir[1].clamp(-1.0, 1.0);
    let day_factor = smoothstep(-0.12, 0.32, sun_elev);
    let twilight_factor =
        smoothstep(-0.22, 0.05, sun_elev) * (1.0 - smoothstep(0.08, 0.50, sun_elev));
    let sun_above_horizon = smoothstep(-0.04, 0.04, sun_elev);
    let sun_transmittance = evaluate_sky_transmittance(sun_dir);

    let noon_zenith = [
        config.zenith_tint[0].max(0.0) * 0.14,
        config.zenith_tint[1].max(0.0) * 0.38,
        config.zenith_tint[2].max(0.0) * 0.92,
    ];
    let twilight_zenith = [
        config.zenith_tint[0].max(0.0) * 0.08,
        config.zenith_tint[1].max(0.0) * 0.12,
        config.zenith_tint[2].max(0.0) * 0.30,
    ];
    let base_zenith = lerp3([0.012, 0.018, 0.045], noon_zenith, day_factor);
    let zenith_color = [
        base_zenith[0] + twilight_zenith[0] * twilight_factor * 0.65,
        base_zenith[1] + twilight_zenith[1] * twilight_factor * 0.65,
        base_zenith[2] + twilight_zenith[2] * twilight_factor * 0.65,
    ];

    let day_horizon = [
        config.horizon_tint[0].max(0.0) * 0.55,
        config.horizon_tint[1].max(0.0) * 0.72,
        config.horizon_tint[2].max(0.0) * 0.92,
    ];
    let sunset_horizon = [
        config.horizon_tint[0].max(0.0) * 1.35,
        config.horizon_tint[1].max(0.0) * 0.52,
        config.horizon_tint[2].max(0.0) * 0.18,
    ];
    let base_horizon = lerp3([0.025, 0.032, 0.060], day_horizon, day_factor);
    let horizon_color = [
        base_horizon[0] + sunset_horizon[0] * twilight_factor * 1.15,
        base_horizon[1] + sunset_horizon[1] * twilight_factor * 1.15,
        base_horizon[2] + sunset_horizon[2] * twilight_factor * 1.15,
    ];

    let rayleigh_strength = config.rayleigh_strength.max(0.0);
    let sun_intensity = config.sun_intensity.max(0.0);
    let scale = config.exposure.max(0.0) * config.sky_luminance_scale.max(0.0);
    let direct_scale = sun_intensity * sun_above_horizon * scale;
    let sky_scale = rayleigh_strength * sun_intensity * scale;
    let ground_day = 0.12 + 0.88 * day_factor;

    SkyAtmosphereCouplingParams {
        sun_direction: sun_dir,
        sun_elevation: sun_elev,
        sun_transmittance,
        sun_above_horizon,
        sun_direct_radiance: [
            (sun_transmittance[0] * direct_scale).max(0.0),
            (sun_transmittance[1] * direct_scale).max(0.0),
            (sun_transmittance[2] * direct_scale).max(0.0),
        ],
        day_factor,
        ambient_zenith_radiance: [
            (zenith_color[0] * sky_scale).max(0.0),
            (zenith_color[1] * sky_scale).max(0.0),
            (zenith_color[2] * sky_scale).max(0.0),
        ],
        twilight_factor,
        ambient_horizon_radiance: [
            (horizon_color[0] * sky_scale).max(0.0),
            (horizon_color[1] * sky_scale).max(0.0),
            (horizon_color[2] * sky_scale).max(0.0),
        ],
        mie_anisotropy: config.mie_anisotropy.clamp(-0.95, 0.95),
        ambient_ground_radiance: [
            (config.ground_color[0].max(0.0)
                * ground_day
                * (0.45 + 0.55 * sun_transmittance[0])
                * sun_intensity
                * scale)
                .max(0.0),
            (config.ground_color[1].max(0.0)
                * ground_day
                * (0.45 + 0.55 * sun_transmittance[1])
                * sun_intensity
                * scale)
                .max(0.0),
            (config.ground_color[2].max(0.0)
                * ground_day
                * (0.45 + 0.55 * sun_transmittance[2])
                * sun_intensity
                * scale)
                .max(0.0),
        ],
        sky_luminance_scale: scale,
    }
}

#[must_use]
pub fn evaluate_sky_radiance(config: &SkyAtmosphereConfig, view_dir: [f32; 3]) -> [f32; 3] {
    let dir = normalize3(view_dir, [0.0, 0.0, -1.0]);
    let sun_dir = config.normalized_sun_direction();

    let sun_elev = sun_dir[1];
    let view_y = dir[1];
    let cos_theta = dot3(dir, sun_dir).clamp(-1.0, 1.0);

    let day_factor = smoothstep(-0.12, 0.32, sun_elev);
    let twilight_factor =
        smoothstep(-0.22, 0.05, sun_elev) * (1.0 - smoothstep(0.08, 0.50, sun_elev));
    let sun_above_horizon = smoothstep(-0.04, 0.04, sun_elev);

    let sun_air_mass = 1.0 / (sun_elev.max(0.0) + 0.14);
    let sun_transmittance = [
        (-0.058 * sun_air_mass * 0.55).exp(),
        (-0.135 * sun_air_mass * 0.55).exp(),
        (-0.331 * sun_air_mass * 0.55).exp(),
    ];

    let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    };

    let noon_zenith = [
        config.zenith_tint[0] * 0.14,
        config.zenith_tint[1] * 0.38,
        config.zenith_tint[2] * 0.92,
    ];
    let twilight_zenith = [
        config.zenith_tint[0] * 0.08,
        config.zenith_tint[1] * 0.12,
        config.zenith_tint[2] * 0.30,
    ];
    let base_zenith = lerp3([0.012, 0.018, 0.045], noon_zenith, day_factor);
    let zenith_color = [
        base_zenith[0] + twilight_zenith[0] * twilight_factor * 0.65,
        base_zenith[1] + twilight_zenith[1] * twilight_factor * 0.65,
        base_zenith[2] + twilight_zenith[2] * twilight_factor * 0.65,
    ];

    let day_horizon = [
        config.horizon_tint[0] * 0.55,
        config.horizon_tint[1] * 0.72,
        config.horizon_tint[2] * 0.92,
    ];
    let sunset_horizon = [
        config.horizon_tint[0] * 1.35,
        config.horizon_tint[1] * 0.52,
        config.horizon_tint[2] * 0.18,
    ];
    let base_horizon = lerp3([0.025, 0.032, 0.060], day_horizon, day_factor);
    let horizon_color = [
        base_horizon[0] + sunset_horizon[0] * twilight_factor * 1.15,
        base_horizon[1] + sunset_horizon[1] * twilight_factor * 1.15,
        base_horizon[2] + sunset_horizon[2] * twilight_factor * 1.15,
    ];

    let horizon_falloff = config.horizon_falloff.max(0.5);
    let rayleigh_strength = config.rayleigh_strength.max(0.0);
    let mie_strength = config.mie_strength.max(0.0);
    let sun_intensity = config.sun_intensity.max(0.0);

    let up_y = view_y.max(0.0);
    let horizon_blend = (1.0 - up_y).clamp(0.0, 1.0).powf(horizon_falloff);
    let rayleigh_phase = 0.75 * (1.0 + cos_theta * cos_theta);
    let g = config.mie_anisotropy.clamp(-0.95, 0.95);
    let g2 = g * g;
    let mie_denom = (1.0 + g2 - 2.0 * g * cos_theta).max(1e-4);
    let mie_phase = (1.0 - g2) / (4.0 * core::f32::consts::PI * mie_denom.powf(1.5));

    let sky_base = lerp3(zenith_color, horizon_color, horizon_blend);
    let rayleigh_factor = (0.65 + 0.35 * rayleigh_phase) * rayleigh_strength;
    let mie_factor = mie_phase * mie_strength * (0.35 + 1.45 * horizon_blend) * sun_above_horizon;

    let sun_cos = config.sun_angular_radius_rad.cos();
    let disc_mask = smoothstep(sun_cos - 0.0012, sun_cos + 0.0003, cos_theta);
    let corona = cos_theta.max(0.0).powf(48.0) * 0.25;
    let disc_factor = (disc_mask * config.sun_disc_intensity.max(0.0) + corona) * sun_above_horizon;

    let upper_sky = [
        (sky_base[0] * rayleigh_factor + sun_transmittance[0] * (mie_factor + disc_factor))
            * sun_intensity,
        (sky_base[1] * rayleigh_factor + sun_transmittance[1] * (mie_factor + disc_factor))
            * sun_intensity,
        (sky_base[2] * rayleigh_factor + sun_transmittance[2] * (mie_factor + disc_factor))
            * sun_intensity,
    ];

    let ground_t = smoothstep(0.0, 0.35, (-view_y).max(0.0));
    let ground_day = 0.12 + 0.88 * day_factor;
    let ground_lit = [
        config.ground_color[0] * ground_day * (0.45 + 0.55 * sun_transmittance[0]) * sun_intensity,
        config.ground_color[1] * ground_day * (0.45 + 0.55 * sun_transmittance[1]) * sun_intensity,
        config.ground_color[2] * ground_day * (0.45 + 0.55 * sun_transmittance[2]) * sun_intensity,
    ];
    let horizon_seam = [
        horizon_color[0] * rayleigh_strength * 0.85 * sun_intensity,
        horizon_color[1] * rayleigh_strength * 0.85 * sun_intensity,
        horizon_color[2] * rayleigh_strength * 0.85 * sun_intensity,
    ];
    let lower_hemisphere = lerp3(horizon_seam, ground_lit, ground_t);

    let hemi_blend = smoothstep(-0.02, 0.02, view_y);
    let radiance = lerp3(lower_hemisphere, upper_sky, hemi_blend);
    let scale = config.exposure.max(0.0) * config.sky_luminance_scale.max(0.0);
    [
        (radiance[0] * scale).max(0.0),
        (radiance[1] * scale).max(0.0),
        (radiance[2] * scale).max(0.0),
    ]
}

fn build_push_constants(
    config: &SkyAtmosphereConfig,
    camera: &CameraState,
    viewport_width: u32,
    viewport_height: u32,
) -> SkyAtmospherePushConstants {
    let view = look_at_rh(camera.position, camera.target, camera.up);
    let right = [view[0][0], view[1][0], view[2][0]];
    let up = [view[0][1], view[1][1], view[2][1]];
    let forward = [-view[0][2], -view[1][2], -view[2][2]];

    let aspect = viewport_aspect(viewport_width as f32, viewport_height as f32);
    let fov_y_rad = match camera.projection {
        CameraProjection::Perspective { fov_y_rad } if fov_y_rad.is_finite() => {
            fov_y_rad.clamp(0.05, core::f32::consts::PI - 0.05)
        }
        CameraProjection::Perspective { .. } | CameraProjection::Orthographic { .. } => {
            core::f32::consts::FRAC_PI_4
        }
    };
    let tan_half_y = (fov_y_rad * 0.5).tan();
    let tan_half_x = tan_half_y * aspect;

    let sun_dir = config.normalized_sun_direction();
    let far_z = if config.reverse_z { 0.0 } else { 1.0 };

    SkyAtmospherePushConstants {
        camera_right_far_z: [
            right[0] * tan_half_x,
            right[1] * tan_half_x,
            right[2] * tan_half_x,
            far_z,
        ],
        camera_up_sun_cos: [
            up[0] * tan_half_y,
            up[1] * tan_half_y,
            up[2] * tan_half_y,
            config.sun_angular_radius_rad.cos(),
        ],
        camera_forward_sun_intensity: [forward[0], forward[1], forward[2], config.sun_intensity],
        sun_dir_rayleigh: [sun_dir[0], sun_dir[1], sun_dir[2], config.rayleigh_strength],
        zenith_tint_mie: [
            config.zenith_tint[0],
            config.zenith_tint[1],
            config.zenith_tint[2],
            config.mie_strength,
        ],
        horizon_tint_mie_g: [
            config.horizon_tint[0],
            config.horizon_tint[1],
            config.horizon_tint[2],
            config.mie_anisotropy,
        ],
        ground_color_disc_intensity: [
            config.ground_color[0],
            config.ground_color[1],
            config.ground_color[2],
            config.sun_disc_intensity,
        ],
        atmosphere_params: [
            config.exposure,
            config.horizon_falloff,
            config.sky_luminance_scale,
            0.0,
        ],
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() <= 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

const SKY_ATMOSPHERE_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x00000029, 0x00000000, 0x00020011, 0x0000114b, 0x00020011,
    0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x000a000f, 0x00000000, 0x00000001, 0x6e69616d,
    0x00000000, 0x00000002, 0x00000003, 0x00000004, 0x00000005, 0x00000006, 0x00030003, 0x0000000b,
    0x00000001, 0x00030005, 0x00000007, 0x00736f70, 0x000b0005, 0x00000008, 0x41796b53, 0x736f6d74,
    0x72656870, 0x73755065, 0x6e6f4368, 0x6e617473, 0x735f7374, 0x33346474, 0x00000030, 0x00080006,
    0x00000008, 0x00000000, 0x656d6163, 0x725f6172, 0x74686769, 0x7261665f, 0x00007a5f, 0x00080006,
    0x00000008, 0x00000001, 0x656d6163, 0x755f6172, 0x75735f70, 0x6f635f6e, 0x00000073, 0x000b0006,
    0x00000008, 0x00000002, 0x656d6163, 0x665f6172, 0x6177726f, 0x735f6472, 0x695f6e75, 0x6e65746e,
    0x79746973, 0x00000000, 0x00080006, 0x00000008, 0x00000003, 0x5f6e7573, 0x5f726964, 0x6c796172,
    0x68676965, 0x00000000, 0x00070006, 0x00000008, 0x00000004, 0x696e657a, 0x745f6874, 0x5f746e69,
    0x0065696d, 0x00080006, 0x00000008, 0x00000005, 0x69726f68, 0x5f6e6f7a, 0x746e6974, 0x65696d5f,
    0x0000675f, 0x000a0006, 0x00000008, 0x00000006, 0x756f7267, 0x635f646e, 0x726f6c6f, 0x7369645f,
    0x6e695f63, 0x736e6574, 0x00797469, 0x00080006, 0x00000008, 0x00000007, 0x6f6d7461, 0x65687073,
    0x705f6572, 0x6d617261, 0x00000073, 0x00030005, 0x00000002, 0x00006370, 0x00090005, 0x00000003,
    0x72746e65, 0x696f5079, 0x6150746e, 0x5f6d6172, 0x6e69616d, 0x6e5f762e, 0x00006364, 0x00040005,
    0x00000001, 0x6e69616d, 0x00000000, 0x00040047, 0x00000006, 0x0000000b, 0x00001148, 0x00040047,
    0x00000005, 0x0000000b, 0x0000002a, 0x00030047, 0x00000008, 0x00000002, 0x00050048, 0x00000008,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000008, 0x00000001, 0x00000023, 0x00000010,
    0x00050048, 0x00000008, 0x00000002, 0x00000023, 0x00000020, 0x00050048, 0x00000008, 0x00000003,
    0x00000023, 0x00000030, 0x00050048, 0x00000008, 0x00000004, 0x00000023, 0x00000040, 0x00050048,
    0x00000008, 0x00000005, 0x00000023, 0x00000050, 0x00050048, 0x00000008, 0x00000006, 0x00000023,
    0x00000060, 0x00050048, 0x00000008, 0x00000007, 0x00000023, 0x00000070, 0x00040047, 0x00000003,
    0x0000001e, 0x00000000, 0x00040047, 0x00000004, 0x0000000b, 0x00000000, 0x00020013, 0x00000009,
    0x00030021, 0x0000000a, 0x00000009, 0x00030016, 0x0000000b, 0x00000020, 0x00040017, 0x0000000c,
    0x0000000b, 0x00000002, 0x00040017, 0x0000000d, 0x0000000b, 0x00000004, 0x00040015, 0x0000000e,
    0x00000020, 0x00000001, 0x00040020, 0x0000000f, 0x00000001, 0x0000000e, 0x00040015, 0x00000010,
    0x00000020, 0x00000000, 0x00020014, 0x00000011, 0x0004002b, 0x00000010, 0x00000012, 0x00000002,
    0x0004002b, 0x0000000b, 0x00000013, 0xbf800000, 0x0004002b, 0x0000000b, 0x00000014, 0x40400000,
    0x0004002b, 0x00000010, 0x00000015, 0x00000001, 0x0004002b, 0x0000000e, 0x00000016, 0x00000000,
    0x000a001e, 0x00000008, 0x0000000d, 0x0000000d, 0x0000000d, 0x0000000d, 0x0000000d, 0x0000000d,
    0x0000000d, 0x0000000d, 0x00040020, 0x00000017, 0x00000009, 0x00000008, 0x00040020, 0x00000018,
    0x00000009, 0x0000000d, 0x0004002b, 0x0000000b, 0x00000019, 0x3f800000, 0x00040020, 0x0000001a,
    0x00000003, 0x0000000c, 0x00040020, 0x0000001b, 0x00000003, 0x0000000d, 0x0004003b, 0x0000000f,
    0x00000006, 0x00000001, 0x0004003b, 0x0000000f, 0x00000005, 0x00000001, 0x0004003b, 0x00000017,
    0x00000002, 0x00000009, 0x0004003b, 0x0000001a, 0x00000003, 0x00000003, 0x0004003b, 0x0000001b,
    0x00000004, 0x00000003, 0x00050036, 0x00000009, 0x00000001, 0x00000000, 0x0000000a, 0x000200f8,
    0x0000001c, 0x0004003d, 0x0000000e, 0x0000001d, 0x00000006, 0x0004003d, 0x0000000e, 0x0000001e,
    0x00000005, 0x00050082, 0x0000000e, 0x0000001f, 0x0000001e, 0x0000001d, 0x0004007c, 0x00000010,
    0x00000020, 0x0000001f, 0x000500aa, 0x00000011, 0x00000021, 0x00000020, 0x00000012, 0x000600a9,
    0x0000000b, 0x00000022, 0x00000021, 0x00000014, 0x00000013, 0x000500aa, 0x00000011, 0x00000023,
    0x00000020, 0x00000015, 0x000600a9, 0x0000000b, 0x00000024, 0x00000023, 0x00000014, 0x00000013,
    0x00050050, 0x0000000c, 0x00000007, 0x00000022, 0x00000024, 0x00050041, 0x00000018, 0x00000025,
    0x00000002, 0x00000016, 0x0004003d, 0x0000000d, 0x00000026, 0x00000025, 0x00050051, 0x0000000b,
    0x00000027, 0x00000026, 0x00000003, 0x00060050, 0x0000000d, 0x00000028, 0x00000007, 0x00000027,
    0x00000019, 0x0003003e, 0x00000003, 0x00000007, 0x0003003e, 0x00000004, 0x00000028, 0x000100fd,
    0x00010038,
];

const SKY_ATMOSPHERE_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x00280000, 0x000000f8, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00000004, 0x00000005,
    0x00030010, 0x00000002, 0x00000007, 0x00030003, 0x0000000b, 0x00000001, 0x000b0005, 0x00000006,
    0x41796b53, 0x736f6d74, 0x72656870, 0x73755065, 0x6e6f4368, 0x6e617473, 0x735f7374, 0x33346474,
    0x00000030, 0x00080006, 0x00000006, 0x00000000, 0x656d6163, 0x725f6172, 0x74686769, 0x7261665f,
    0x00007a5f, 0x00080006, 0x00000006, 0x00000001, 0x656d6163, 0x755f6172, 0x75735f70, 0x6f635f6e,
    0x00000073, 0x000b0006, 0x00000006, 0x00000002, 0x656d6163, 0x665f6172, 0x6177726f, 0x735f6472,
    0x695f6e75, 0x6e65746e, 0x79746973, 0x00000000, 0x00080006, 0x00000006, 0x00000003, 0x5f6e7573,
    0x5f726964, 0x6c796172, 0x68676965, 0x00000000, 0x00070006, 0x00000006, 0x00000004, 0x696e657a,
    0x745f6874, 0x5f746e69, 0x0065696d, 0x00080006, 0x00000006, 0x00000005, 0x69726f68, 0x5f6e6f7a,
    0x746e6974, 0x65696d5f, 0x0000675f, 0x000a0006, 0x00000006, 0x00000006, 0x756f7267, 0x635f646e,
    0x726f6c6f, 0x7369645f, 0x6e695f63, 0x736e6574, 0x00797469, 0x00080006, 0x00000006, 0x00000007,
    0x6f6d7461, 0x65687073, 0x705f6572, 0x6d617261, 0x00000073, 0x00030005, 0x00000003, 0x00006370,
    0x00050005, 0x00000005, 0x75706e69, 0x5f762e74, 0x0063646e, 0x00040005, 0x00000007, 0x5f776172,
    0x00796172, 0x00050005, 0x00000008, 0x5f6e7573, 0x76656c65, 0x00000000, 0x00040005, 0x00000009,
    0x77656976, 0x0000795f, 0x00060005, 0x0000000a, 0x6c697774, 0x74686769, 0x6361665f, 0x00726f74,
    0x00050005, 0x0000000b, 0x6e6f6f6e, 0x6e657a5f, 0x00687469, 0x00060005, 0x0000000c, 0x6c697774,
    0x74686769, 0x6e657a5f, 0x00687469, 0x00060005, 0x0000000d, 0x696e657a, 0x635f6874, 0x726f6c6f,
    0x00000000, 0x00050005, 0x0000000e, 0x5f796164, 0x69726f68, 0x006e6f7a, 0x00060005, 0x0000000f,
    0x736e7573, 0x685f7465, 0x7a69726f, 0x00006e6f, 0x00060005, 0x00000010, 0x69726f68, 0x5f6e6f7a,
    0x6f6c6f63, 0x00000072, 0x00070005, 0x00000011, 0x6c796172, 0x68676965, 0x6163735f, 0x72657474,
    0x00000000, 0x00050005, 0x00000012, 0x5f65696d, 0x74616373, 0x00726574, 0x00040005, 0x00000013,
    0x5f6e7573, 0x00736f63, 0x00040005, 0x00000014, 0x6f726f63, 0x0000616e, 0x00050005, 0x00000015,
    0x5f6e7573, 0x63736964, 0x00000000, 0x00050005, 0x00000016, 0x65707075, 0x6b735f72, 0x00000079,
    0x00050005, 0x00000017, 0x756f7267, 0x6c5f646e, 0x00007469, 0x00060005, 0x00000018, 0x69726f68,
    0x5f6e6f7a, 0x6d616573, 0x00000000, 0x00040005, 0x00000019, 0x6c616373, 0x00000065, 0x00080005,
    0x00000004, 0x72746e65, 0x696f5079, 0x6150746e, 0x5f6d6172, 0x6e69616d, 0x00000000, 0x00040005,
    0x00000002, 0x6e69616d, 0x00000000, 0x00030047, 0x00000006, 0x00000002, 0x00050048, 0x00000006,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000006, 0x00000001, 0x00000023, 0x00000010,
    0x00050048, 0x00000006, 0x00000002, 0x00000023, 0x00000020, 0x00050048, 0x00000006, 0x00000003,
    0x00000023, 0x00000030, 0x00050048, 0x00000006, 0x00000004, 0x00000023, 0x00000040, 0x00050048,
    0x00000006, 0x00000005, 0x00000023, 0x00000050, 0x00050048, 0x00000006, 0x00000006, 0x00000023,
    0x00000060, 0x00050048, 0x00000006, 0x00000007, 0x00000023, 0x00000070, 0x00040047, 0x00000005,
    0x0000001e, 0x00000000, 0x00040047, 0x00000004, 0x0000001e, 0x00000000, 0x00020013, 0x0000001a,
    0x00030021, 0x0000001b, 0x0000001a, 0x00030016, 0x0000001c, 0x00000020, 0x00040017, 0x0000001d,
    0x0000001c, 0x00000004, 0x000a001e, 0x00000006, 0x0000001d, 0x0000001d, 0x0000001d, 0x0000001d,
    0x0000001d, 0x0000001d, 0x0000001d, 0x0000001d, 0x00040020, 0x0000001e, 0x00000009, 0x00000006,
    0x00040015, 0x0000001f, 0x00000020, 0x00000001, 0x0004002b, 0x0000001f, 0x00000020, 0x00000002,
    0x00040020, 0x00000021, 0x00000009, 0x0000001d, 0x00040017, 0x00000022, 0x0000001c, 0x00000003,
    0x0004002b, 0x0000001f, 0x00000023, 0x00000000, 0x00040017, 0x00000024, 0x0000001c, 0x00000002,
    0x00040020, 0x00000025, 0x00000001, 0x00000024, 0x0004002b, 0x0000001f, 0x00000026, 0x00000001,
    0x00020014, 0x00000027, 0x0004002b, 0x0000001c, 0x00000028, 0x2b8cbccc, 0x0004002b, 0x0000001c,
    0x00000029, 0x00000000, 0x0004002b, 0x0000001c, 0x0000002a, 0xbf800000, 0x0006002c, 0x00000022,
    0x0000002b, 0x00000029, 0x00000029, 0x0000002a, 0x0004002b, 0x0000001f, 0x0000002c, 0x00000003,
    0x0004002b, 0x0000001c, 0x0000002d, 0x3f800000, 0x0006002c, 0x00000022, 0x0000002e, 0x00000029,
    0x0000002d, 0x00000029, 0x0004002b, 0x0000001c, 0x0000002f, 0xbdf5c28f, 0x0004002b, 0x0000001c,
    0x00000030, 0x3ea3d70a, 0x0004002b, 0x0000001c, 0x00000031, 0xbe6147ae, 0x0004002b, 0x0000001c,
    0x00000032, 0x3d4ccccd, 0x0004002b, 0x0000001c, 0x00000033, 0x3da3d70a, 0x0004002b, 0x0000001c,
    0x00000034, 0x3f000000, 0x0004002b, 0x0000001c, 0x00000035, 0xbd23d70a, 0x0004002b, 0x0000001c,
    0x00000036, 0x3d23d70a, 0x0004002b, 0x0000001c, 0x00000037, 0x3e0f5c29, 0x0004002b, 0x0000001c,
    0x00000038, 0x3f0ccccd, 0x0004002b, 0x0000001f, 0x00000039, 0x00000004, 0x0004002b, 0x0000001c,
    0x0000003a, 0x3ec28f5c, 0x0004002b, 0x0000001c, 0x0000003b, 0x3f6b851f, 0x0006002c, 0x00000022,
    0x0000003c, 0x00000037, 0x0000003a, 0x0000003b, 0x0004002b, 0x0000001c, 0x0000003d, 0x3df5c28f,
    0x0004002b, 0x0000001c, 0x0000003e, 0x3e99999a, 0x0006002c, 0x00000022, 0x0000003f, 0x00000033,
    0x0000003d, 0x0000003e, 0x0004002b, 0x0000001c, 0x00000040, 0x3c449ba6, 0x0004002b, 0x0000001c,
    0x00000041, 0x3c9374bc, 0x0004002b, 0x0000001c, 0x00000042, 0x3d3851ec, 0x0006002c, 0x00000022,
    0x00000043, 0x00000040, 0x00000041, 0x00000042, 0x0004002b, 0x0000001c, 0x00000044, 0x3f266666,
    0x0004002b, 0x0000001f, 0x00000045, 0x00000005, 0x0004002b, 0x0000001c, 0x00000046, 0x3f3851ec,
    0x0006002c, 0x00000022, 0x00000047, 0x00000038, 0x00000046, 0x0000003b, 0x0004002b, 0x0000001c,
    0x00000048, 0x3faccccd, 0x0004002b, 0x0000001c, 0x00000049, 0x3f051eb8, 0x0004002b, 0x0000001c,
    0x0000004a, 0x3e3851ec, 0x0006002c, 0x00000022, 0x0000004b, 0x00000048, 0x00000049, 0x0000004a,
    0x0004002b, 0x0000001c, 0x0000004c, 0x3ccccccd, 0x0004002b, 0x0000001c, 0x0000004d, 0x3d03126f,
    0x0004002b, 0x0000001c, 0x0000004e, 0x3d75c28f, 0x0006002c, 0x00000022, 0x0000004f, 0x0000004c,
    0x0000004d, 0x0000004e, 0x0004002b, 0x0000001c, 0x00000050, 0x3f933333, 0x0004002b, 0x0000001f,
    0x00000051, 0x00000007, 0x0004002b, 0x0000001c, 0x00000052, 0xbf733333, 0x0004002b, 0x0000001c,
    0x00000053, 0x3f733333, 0x0004002b, 0x0000001c, 0x00000054, 0x40000000, 0x0004002b, 0x0000001c,
    0x00000055, 0x38d1b717, 0x0004002b, 0x0000001c, 0x00000056, 0x3fc00000, 0x0004002b, 0x0000001c,
    0x00000057, 0x41490fdb, 0x0004002b, 0x0000001c, 0x00000058, 0x3eb33333, 0x0004002b, 0x0000001c,
    0x00000059, 0x3fb9999a, 0x0004002b, 0x0000001c, 0x0000005a, 0x3a9d4952, 0x0004002b, 0x0000001c,
    0x0000005b, 0x399d4952, 0x0004002b, 0x0000001c, 0x0000005c, 0x42400000, 0x0004002b, 0x0000001c,
    0x0000005d, 0x3e800000, 0x0004002b, 0x0000001f, 0x0000005e, 0x00000006, 0x0004002b, 0x0000001c,
    0x0000005f, 0x3f6147ae, 0x0004002b, 0x0000001c, 0x00000060, 0x3ee66666, 0x0004002b, 0x0000001c,
    0x00000061, 0x3f59999a, 0x0004002b, 0x0000001c, 0x00000062, 0xbca3d70a, 0x0004002b, 0x0000001c,
    0x00000063, 0x3ca3d70a, 0x0006002c, 0x00000022, 0x00000064, 0x00000029, 0x00000029, 0x00000029,
    0x00040020, 0x00000065, 0x00000003, 0x0000001d, 0x0004003b, 0x0000001e, 0x00000003, 0x00000009,
    0x0004003b, 0x00000025, 0x00000005, 0x00000001, 0x0004003b, 0x00000065, 0x00000004, 0x00000003,
    0x00040015, 0x00000066, 0x00000020, 0x00000000, 0x0004002b, 0x00000066, 0x00000067, 0x00000000,
    0x0004002b, 0x0000001c, 0x00000068, 0xbd6d9168, 0x0004002b, 0x0000001c, 0x00000069, 0xbe0a3d71,
    0x0004002b, 0x0000001c, 0x0000006a, 0xbea978d5, 0x0006002c, 0x00000022, 0x0000006b, 0x00000068,
    0x00000069, 0x0000006a, 0x0006002c, 0x00000022, 0x0000006c, 0x00000060, 0x00000060, 0x00000060,
    0x0004002b, 0x0000001c, 0x0000006d, 0x3e866666, 0x00050036, 0x0000001a, 0x00000002, 0x00000000,
    0x0000001b, 0x000200f8, 0x0000006e, 0x00050041, 0x00000021, 0x0000006f, 0x00000003, 0x00000020,
    0x0004003d, 0x0000001d, 0x00000070, 0x0000006f, 0x0008004f, 0x00000022, 0x00000071, 0x00000070,
    0x00000070, 0x00000000, 0x00000001, 0x00000002, 0x00050041, 0x00000021, 0x00000072, 0x00000003,
    0x00000023, 0x0004003d, 0x0000001d, 0x00000073, 0x00000072, 0x0008004f, 0x00000022, 0x00000074,
    0x00000073, 0x00000073, 0x00000000, 0x00000001, 0x00000002, 0x0004003d, 0x00000024, 0x00000075,
    0x00000005, 0x00050051, 0x0000001c, 0x00000076, 0x00000075, 0x00000000, 0x0005008e, 0x00000022,
    0x00000077, 0x00000074, 0x00000076, 0x00050081, 0x00000022, 0x00000078, 0x00000071, 0x00000077,
    0x00050041, 0x00000021, 0x00000079, 0x00000003, 0x00000026, 0x0004003d, 0x0000001d, 0x0000007a,
    0x00000079, 0x0008004f, 0x00000022, 0x0000007b, 0x0000007a, 0x0000007a, 0x00000000, 0x00000001,
    0x00000002, 0x00050051, 0x0000001c, 0x0000007c, 0x00000075, 0x00000001, 0x0005008e, 0x00000022,
    0x0000007d, 0x0000007b, 0x0000007c, 0x00050083, 0x00000022, 0x00000007, 0x00000078, 0x0000007d,
    0x000300f7, 0x0000007e, 0x00000000, 0x000300fb, 0x00000067, 0x0000007f, 0x000200f8, 0x0000007f,
    0x00050094, 0x0000001c, 0x00000080, 0x00000007, 0x00000007, 0x000500ba, 0x00000027, 0x00000081,
    0x00000080, 0x00000028, 0x000300f7, 0x00000082, 0x00000000, 0x000400fa, 0x00000081, 0x00000083,
    0x00000082, 0x000200f8, 0x00000083, 0x0006000c, 0x0000001c, 0x00000084, 0x00000001, 0x00000020,
    0x00000080, 0x0005008e, 0x00000022, 0x00000085, 0x00000007, 0x00000084, 0x000200f9, 0x0000007e,
    0x000200f8, 0x00000082, 0x000200f9, 0x0000007e, 0x000200f8, 0x0000007e, 0x000700f5, 0x00000022,
    0x00000086, 0x00000085, 0x00000083, 0x0000002b, 0x00000082, 0x00050041, 0x00000021, 0x00000087,
    0x00000003, 0x0000002c, 0x0004003d, 0x0000001d, 0x00000088, 0x00000087, 0x0008004f, 0x00000022,
    0x00000089, 0x00000088, 0x00000088, 0x00000000, 0x00000001, 0x00000002, 0x000300f7, 0x0000008a,
    0x00000000, 0x000300fb, 0x00000067, 0x0000008b, 0x000200f8, 0x0000008b, 0x00050094, 0x0000001c,
    0x0000008c, 0x00000089, 0x00000089, 0x000500ba, 0x00000027, 0x0000008d, 0x0000008c, 0x00000028,
    0x000300f7, 0x0000008e, 0x00000000, 0x000400fa, 0x0000008d, 0x0000008f, 0x0000008e, 0x000200f8,
    0x0000008f, 0x0006000c, 0x0000001c, 0x00000090, 0x00000001, 0x00000020, 0x0000008c, 0x0005008e,
    0x00000022, 0x00000091, 0x00000089, 0x00000090, 0x000200f9, 0x0000008a, 0x000200f8, 0x0000008e,
    0x000200f9, 0x0000008a, 0x000200f8, 0x0000008a, 0x000700f5, 0x00000022, 0x00000092, 0x00000091,
    0x0000008f, 0x0000002e, 0x0000008e, 0x00050051, 0x0000001c, 0x00000008, 0x00000092, 0x00000001,
    0x00050051, 0x0000001c, 0x00000009, 0x00000086, 0x00000001, 0x00050094, 0x0000001c, 0x00000093,
    0x00000086, 0x00000092, 0x0008000c, 0x0000001c, 0x00000094, 0x00000001, 0x0000002b, 0x00000093,
    0x0000002a, 0x0000002d, 0x0008000c, 0x0000001c, 0x00000095, 0x00000001, 0x00000031, 0x0000002f,
    0x00000030, 0x00000008, 0x0008000c, 0x0000001c, 0x00000096, 0x00000001, 0x00000031, 0x00000031,
    0x00000032, 0x00000008, 0x0008000c, 0x0000001c, 0x00000097, 0x00000001, 0x00000031, 0x00000033,
    0x00000034, 0x00000008, 0x00050083, 0x0000001c, 0x00000098, 0x0000002d, 0x00000097, 0x00050085,
    0x0000001c, 0x0000000a, 0x00000096, 0x00000098, 0x0008000c, 0x0000001c, 0x00000099, 0x00000001,
    0x00000031, 0x00000035, 0x00000036, 0x00000008, 0x0007000c, 0x0000001c, 0x0000009a, 0x00000001,
    0x00000050, 0x00000008, 0x00000029, 0x00050081, 0x0000001c, 0x0000009b, 0x0000009a, 0x00000037,
    0x00050088, 0x0000001c, 0x0000009c, 0x00000038, 0x0000009b, 0x0005008e, 0x00000022, 0x0000009d,
    0x0000006b, 0x0000009c, 0x0006000c, 0x00000022, 0x0000009e, 0x00000001, 0x0000001b, 0x0000009d,
    0x00050041, 0x00000021, 0x0000009f, 0x00000003, 0x00000039, 0x0004003d, 0x0000001d, 0x000000a0,
    0x0000009f, 0x0008004f, 0x00000022, 0x000000a1, 0x000000a0, 0x000000a0, 0x00000000, 0x00000001,
    0x00000002, 0x00050085, 0x00000022, 0x0000000b, 0x000000a1, 0x0000003c, 0x00050085, 0x00000022,
    0x0000000c, 0x000000a1, 0x0000003f, 0x00060050, 0x00000022, 0x000000a2, 0x00000095, 0x00000095,
    0x00000095, 0x0008000c, 0x00000022, 0x000000a3, 0x00000001, 0x0000002e, 0x00000043, 0x0000000b,
    0x000000a2, 0x00050085, 0x0000001c, 0x000000a4, 0x0000000a, 0x00000044, 0x0005008e, 0x00000022,
    0x000000a5, 0x0000000c, 0x000000a4, 0x00050081, 0x00000022, 0x0000000d, 0x000000a3, 0x000000a5,
    0x00050041, 0x00000021, 0x000000a6, 0x00000003, 0x00000045, 0x0004003d, 0x0000001d, 0x000000a7,
    0x000000a6, 0x0008004f, 0x00000022, 0x000000a8, 0x000000a7, 0x000000a7, 0x00000000, 0x00000001,
    0x00000002, 0x00050085, 0x00000022, 0x0000000e, 0x000000a8, 0x00000047, 0x00050085, 0x00000022,
    0x0000000f, 0x000000a8, 0x0000004b, 0x0008000c, 0x00000022, 0x000000a9, 0x00000001, 0x0000002e,
    0x0000004f, 0x0000000e, 0x000000a2, 0x00050085, 0x0000001c, 0x000000aa, 0x0000000a, 0x00000050,
    0x0005008e, 0x00000022, 0x000000ab, 0x0000000f, 0x000000aa, 0x00050081, 0x00000022, 0x00000010,
    0x000000a9, 0x000000ab, 0x00050041, 0x00000021, 0x000000ac, 0x00000003, 0x00000051, 0x0004003d,
    0x0000001d, 0x000000ad, 0x000000ac, 0x00050051, 0x0000001c, 0x000000ae, 0x000000ad, 0x00000001,
    0x0007000c, 0x0000001c, 0x000000af, 0x00000001, 0x00000050, 0x000000ae, 0x00000034, 0x00050051,
    0x0000001c, 0x000000b0, 0x00000088, 0x00000003, 0x0007000c, 0x0000001c, 0x000000b1, 0x00000001,
    0x00000050, 0x000000b0, 0x00000029, 0x00050051, 0x0000001c, 0x000000b2, 0x000000a0, 0x00000003,
    0x0007000c, 0x0000001c, 0x000000b3, 0x00000001, 0x00000050, 0x000000b2, 0x00000029, 0x00050051,
    0x0000001c, 0x000000b4, 0x00000070, 0x00000003, 0x0007000c, 0x0000001c, 0x000000b5, 0x00000001,
    0x00000050, 0x000000b4, 0x00000029, 0x0007000c, 0x0000001c, 0x000000b6, 0x00000001, 0x00000050,
    0x00000009, 0x00000029, 0x00050083, 0x0000001c, 0x000000b7, 0x0000002d, 0x000000b6, 0x0008000c,
    0x0000001c, 0x000000b8, 0x00000001, 0x0000002b, 0x000000b7, 0x00000029, 0x0000002d, 0x0007000c,
    0x0000001c, 0x000000b9, 0x00000001, 0x0000001a, 0x000000b8, 0x000000af, 0x00050085, 0x0000001c,
    0x000000ba, 0x00000094, 0x00000094, 0x00050081, 0x0000001c, 0x000000bb, 0x0000002d, 0x000000ba,
    0x00050051, 0x0000001c, 0x000000bc, 0x000000a7, 0x00000003, 0x0008000c, 0x0000001c, 0x000000bd,
    0x00000001, 0x0000002b, 0x000000bc, 0x00000052, 0x00000053, 0x00050085, 0x0000001c, 0x000000be,
    0x000000bd, 0x000000bd, 0x00050081, 0x0000001c, 0x000000bf, 0x0000002d, 0x000000be, 0x00050085,
    0x0000001c, 0x000000c0, 0x00000054, 0x000000bd, 0x00050085, 0x0000001c, 0x000000c1, 0x000000c0,
    0x00000094, 0x00050083, 0x0000001c, 0x000000c2, 0x000000bf, 0x000000c1, 0x0007000c, 0x0000001c,
    0x000000c3, 0x00000001, 0x00000050, 0x000000c2, 0x00000055, 0x00050083, 0x0000001c, 0x000000c4,
    0x0000002d, 0x000000be, 0x0007000c, 0x0000001c, 0x000000c5, 0x00000001, 0x0000001a, 0x000000c3,
    0x00000056, 0x00050085, 0x0000001c, 0x000000c6, 0x00000057, 0x000000c5, 0x00050088, 0x0000001c,
    0x000000c7, 0x000000c4, 0x000000c6, 0x00060050, 0x00000022, 0x000000c8, 0x000000b9, 0x000000b9,
    0x000000b9, 0x0008000c, 0x00000022, 0x000000c9, 0x00000001, 0x0000002e, 0x0000000d, 0x00000010,
    0x000000c8, 0x00050085, 0x0000001c, 0x000000ca, 0x000000bb, 0x0000006d, 0x00050081, 0x0000001c,
    0x000000cb, 0x00000044, 0x000000ca, 0x0005008e, 0x00000022, 0x000000cc, 0x000000c9, 0x000000cb,
    0x0005008e, 0x00000022, 0x00000011, 0x000000cc, 0x000000b1, 0x00050085, 0x0000001c, 0x000000cd,
    0x000000c7, 0x000000b3, 0x00050085, 0x0000001c, 0x000000ce, 0x00000059, 0x000000b9, 0x00050081,
    0x0000001c, 0x000000cf, 0x00000058, 0x000000ce, 0x00050085, 0x0000001c, 0x000000d0, 0x000000cd,
    0x000000cf, 0x0005008e, 0x00000022, 0x000000d1, 0x0000009e, 0x000000d0, 0x0005008e, 0x00000022,
    0x00000012, 0x000000d1, 0x00000099, 0x00050051, 0x0000001c, 0x00000013, 0x0000007a, 0x00000003,
    0x00050083, 0x0000001c, 0x000000d2, 0x00000013, 0x0000005a, 0x00050081, 0x0000001c, 0x000000d3,
    0x00000013, 0x0000005b, 0x0008000c, 0x0000001c, 0x000000d4, 0x00000001, 0x00000031, 0x000000d2,
    0x000000d3, 0x00000094, 0x0007000c, 0x0000001c, 0x000000d5, 0x00000001, 0x00000050, 0x00000094,
    0x00000029, 0x0007000c, 0x0000001c, 0x000000d6, 0x00000001, 0x0000001a, 0x000000d5, 0x0000005c,
    0x00050085, 0x0000001c, 0x00000014, 0x000000d6, 0x0000005d, 0x00050041, 0x00000021, 0x000000d7,
    0x00000003, 0x0000005e, 0x0004003d, 0x0000001d, 0x000000d8, 0x000000d7, 0x00050051, 0x0000001c,
    0x000000d9, 0x000000d8, 0x00000003, 0x0007000c, 0x0000001c, 0x000000da, 0x00000001, 0x00000050,
    0x000000d9, 0x00000029, 0x00050085, 0x0000001c, 0x000000db, 0x000000d4, 0x000000da, 0x00050081,
    0x0000001c, 0x000000dc, 0x000000db, 0x00000014, 0x0005008e, 0x00000022, 0x000000dd, 0x0000009e,
    0x000000dc, 0x0005008e, 0x00000022, 0x00000015, 0x000000dd, 0x00000099, 0x00050081, 0x00000022,
    0x000000de, 0x00000011, 0x00000012, 0x00050081, 0x00000022, 0x000000df, 0x000000de, 0x00000015,
    0x0005008e, 0x00000022, 0x00000016, 0x000000df, 0x000000b5, 0x0004007f, 0x0000001c, 0x000000e0,
    0x00000009, 0x0007000c, 0x0000001c, 0x000000e1, 0x00000001, 0x00000050, 0x000000e0, 0x00000029,
    0x0008000c, 0x0000001c, 0x000000e2, 0x00000001, 0x00000031, 0x00000029, 0x00000058, 0x000000e1,
    0x0008004f, 0x00000022, 0x000000e3, 0x000000d8, 0x000000d8, 0x00000000, 0x00000001, 0x00000002,
    0x00050085, 0x0000001c, 0x000000e4, 0x0000005f, 0x00000095, 0x00050081, 0x0000001c, 0x000000e5,
    0x0000003d, 0x000000e4, 0x0005008e, 0x00000022, 0x000000e6, 0x000000e3, 0x000000e5, 0x0005008e,
    0x00000022, 0x000000e7, 0x0000009e, 0x00000038, 0x00050081, 0x00000022, 0x000000e8, 0x0000006c,
    0x000000e7, 0x00050085, 0x00000022, 0x000000e9, 0x000000e6, 0x000000e8, 0x0005008e, 0x00000022,
    0x00000017, 0x000000e9, 0x000000b5, 0x0005008e, 0x00000022, 0x000000ea, 0x00000010, 0x000000b1,
    0x0005008e, 0x00000022, 0x000000eb, 0x000000ea, 0x00000061, 0x0005008e, 0x00000022, 0x00000018,
    0x000000eb, 0x000000b5, 0x00060050, 0x00000022, 0x000000ec, 0x000000e2, 0x000000e2, 0x000000e2,
    0x0008000c, 0x00000022, 0x000000ed, 0x00000001, 0x0000002e, 0x00000018, 0x00000017, 0x000000ec,
    0x0008000c, 0x0000001c, 0x000000ee, 0x00000001, 0x00000031, 0x00000062, 0x00000063, 0x00000009,
    0x00060050, 0x00000022, 0x000000ef, 0x000000ee, 0x000000ee, 0x000000ee, 0x0008000c, 0x00000022,
    0x000000f0, 0x00000001, 0x0000002e, 0x000000ed, 0x00000016, 0x000000ef, 0x00050051, 0x0000001c,
    0x000000f1, 0x000000ad, 0x00000000, 0x0007000c, 0x0000001c, 0x000000f2, 0x00000001, 0x00000050,
    0x000000f1, 0x00000029, 0x00050051, 0x0000001c, 0x000000f3, 0x000000ad, 0x00000002, 0x0007000c,
    0x0000001c, 0x000000f4, 0x00000001, 0x00000050, 0x000000f3, 0x00000029, 0x00050085, 0x0000001c,
    0x00000019, 0x000000f2, 0x000000f4, 0x0005008e, 0x00000022, 0x000000f5, 0x000000f0, 0x00000019,
    0x0007000c, 0x00000022, 0x000000f6, 0x00000001, 0x00000050, 0x000000f5, 0x00000064, 0x00050050,
    0x0000001d, 0x000000f7, 0x000000f6, 0x0000002d, 0x0003003e, 0x00000004, 0x000000f7, 0x000100fd,
    0x00010038,
];

#[cfg(test)]
mod tests {
    use unbound_3d_core::CameraState;
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        StrategyFramePlan,
    };

    use super::{
        SkyAtmosphereConfig, SkyAtmospherePart, evaluate_sky_coupling, evaluate_sky_radiance,
        evaluate_sky_transmittance,
    };

    #[test]
    fn sky_atmosphere_validates_config_and_attaches_with_and_without_depth() {
        assert!(
            SkyAtmospherePart::new(SkyAtmosphereConfig::from_sun_direction([0.0, 0.0, 0.0]))
                .is_err()
        );
        assert!(
            SkyAtmospherePart::new(SkyAtmosphereConfig::from_sun_direction([
                f32::NAN,
                1.0,
                0.0
            ]))
            .is_err()
        );

        let mut bad_exp = SkyAtmosphereConfig::noon();
        bad_exp.exposure = 0.0;
        assert!(SkyAtmospherePart::new(bad_exp).is_err());

        let mut bad_g = SkyAtmosphereConfig::noon();
        bad_g.mie_anisotropy = 1.0;
        assert!(SkyAtmospherePart::new(bad_g).is_err());

        let mut part =
            SkyAtmospherePart::new(SkyAtmosphereConfig::noon()).expect("valid sky config");
        assert!(part.set_sun_direction([0.0, 0.0, 0.0]).is_err());
        part.set_sun_direction([0.1, 0.1, -0.98])
            .expect("valid sun update");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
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

        let camera = CameraState::default();
        let out_canvas = plan.output_canvas;
        let outputs = part
            .attach(&mut plan, out_canvas, Some(depth), &camera, 128, 128)
            .expect("attach sky with depth");
        assert_eq!(outputs.pass_name, "sky_atmosphere");
        assert_eq!(outputs.depth_canvas, Some(depth));
        assert!(plan.validate().is_ok());

        let mut standalone_plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let standalone_out = standalone_plan.output_canvas;
        let out_no_depth = part
            .attach(
                &mut standalone_plan,
                standalone_out,
                None,
                &camera,
                128,
                128,
            )
            .expect("attach standalone sky");
        assert!(out_no_depth.depth_canvas.is_none());
        assert!(standalone_plan.validate().is_ok());
    }

    #[test]
    fn cpu_sky_radiance_and_ibl_bridge_reflect_noon_vs_sunset_without_nan() {
        let noon = SkyAtmosphereConfig::noon();
        let sunset = SkyAtmosphereConfig::sunset();

        let noon_zenith = evaluate_sky_radiance(&noon, [0.0, 1.0, 0.0]);
        let noon_sun = evaluate_sky_radiance(&noon, noon.normalized_sun_direction());
        let sunset_horizon = evaluate_sky_radiance(&sunset, [0.0, 0.05, -1.0]);
        let sunset_ground = evaluate_sky_radiance(&sunset, [0.0, -1.0, 0.0]);

        for sample in [noon_zenith, noon_sun, sunset_horizon, sunset_ground] {
            assert!(sample.iter().all(|c| c.is_finite() && *c >= 0.0));
        }

        assert!(noon_zenith[2] > noon_zenith[0]);
        assert!(noon_sun[0] > noon_zenith[0] * 3.0);
        assert!(sunset_horizon[0] > sunset_horizon[2]);

        let ibl_noon = noon.to_ibl_params();
        let ibl_sunset = sunset.to_ibl_params();
        assert!(ibl_noon.validate().is_ok());
        assert!(ibl_sunset.validate().is_ok());
        assert!(ibl_noon.zenith_color[2] > ibl_noon.zenith_color[0]);
        assert!(ibl_sunset.horizon_color[0] > ibl_sunset.horizon_color[2]);
    }

    #[test]
    fn sky_coupling_params_match_atmosphere_physics_across_elevations() {
        let noon = SkyAtmosphereConfig::noon();
        let sunset = SkyAtmosphereConfig::sunset();
        let night = SkyAtmosphereConfig::from_sun_direction([0.0, -0.35, -0.94]);

        let noon_part = SkyAtmospherePart::new(noon.clone()).expect("valid noon");
        let noon_coupling = noon_part.coupling_params();
        let sunset_coupling = sunset.to_coupling_params();
        let night_coupling = evaluate_sky_coupling(&night);

        assert_eq!(noon_coupling, evaluate_sky_coupling(&noon));
        assert!(noon_coupling.validate().is_ok());
        assert!(sunset_coupling.validate().is_ok());
        assert!(night_coupling.validate().is_ok());

        let noon_t = evaluate_sky_transmittance(noon.sun_direction);
        for c in 0..3 {
            assert!((noon_coupling.sun_transmittance[c] - noon_t[c]).abs() < 1e-5);
        }
        assert!(noon_coupling.sun_transmittance[2] > sunset_coupling.sun_transmittance[2]);
        assert!(sunset_coupling.sun_transmittance[0] > sunset_coupling.sun_transmittance[2]);
        assert!(noon_coupling.sun_direct_radiance[2] > sunset_coupling.sun_direct_radiance[2]);
        assert_eq!(night_coupling.sun_above_horizon, 0.0);
        assert_eq!(night_coupling.sun_direct_radiance, [0.0, 0.0, 0.0]);
        assert!(
            noon_coupling.ambient_zenith_radiance[2] > noon_coupling.ambient_zenith_radiance[0]
        );
        assert!(
            sunset_coupling.ambient_horizon_radiance[0]
                > sunset_coupling.ambient_horizon_radiance[2]
        );

        let top = noon_coupling.sample_ambient_hemisphere(1.0);
        let mid = noon_coupling.sample_ambient_hemisphere(0.0);
        let bot = noon_coupling.sample_ambient_hemisphere(-1.0);
        for c in 0..3 {
            assert!((top[c] - noon_coupling.ambient_zenith_radiance[c]).abs() < 1e-5);
            assert!((mid[c] - noon_coupling.ambient_horizon_radiance[c]).abs() < 1e-5);
            assert!((bot[c] - noon_coupling.ambient_ground_radiance[c]).abs() < 1e-5);
        }
    }
}
