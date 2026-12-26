//! Screen-Space Reflections (SSR) pass part ([`SsrPart`]) with Hi-Z / LinearBinary
//! tracing and energy-conserving Split-Specular-IBL compositing.
//!
//! Design invariants:
//! - Samples the previous-frame linear HDR TAA history mip chain (`prev_taa_hdr`, never
//!   post-tonemap LDR or Bloom buffers) using `prev_uv = hit_uv - motion_vector` and
//!   `lod = clamp(roughness * prev_hdr_max_mip, 0.0, prev_hdr_max_mip)`.
//! - Enforces the `CAMERA_HISTORY_VALID == 0` guard: when history is invalid or absent,
//!   skips history sampling and outputs `w_ssr = 0.0` (zero black flash).
//! - Exempts Toon materials whose `SurfaceShadingFlags` omit `RECEIVE_IBL`.
//! - Composites strictly with `BlendState::OPAQUE` via
//!   `max(scene_hdr - spec_ibl_after_probe, 0) + lerp(spec_ibl_after_probe, ssr_radiance, w_ssr)`
//!   so specular IBL is never double-counted.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CameraState, CullMode, FrontFace};
use unbound_3d_render::{
    BlendState, CAMERA_HISTORY_VALID, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat,
    CanvasId, CanvasLifetime, CanvasUsage, ColorAttachmentDesc, ComputePipelineDesc, DepthState,
    DispatchComputeCommand, DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, PassCommand,
    PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology,
    RenderError, RenderResult, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc,
    ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilState,
    StoreOp, StrategyFramePlan, VertexInputLayout,
    math::{camera_view_and_proj, viewport_aspect},
};

use crate::passes::shaders_spv::FULLSCREEN_UV_VERT_SPV;
use crate::passes::ssr_spv::{SSR_COMPOSITE_FRAG_SPV, SSR_TRACE_SPV};

/// Compute workgroup size `[x, y, z]` for the SSR trace pass.
pub const SSR_WORKGROUP_SIZE: [u32; 3] = [8, 8, 1];

/// Default roughness start threshold where SSR begins smoothly fading to IBL.
pub const DEFAULT_SSR_ROUGHNESS_FADE_START: f32 = 0.40;

/// Default roughness cutoff where SSR reaches zero weight and fully falls back to IBL.
pub const DEFAULT_SSR_ROUGHNESS_FADE_END: f32 = 0.60;

/// Default screen-edge fade margin (within `[0.08, 0.12]`).
pub const DEFAULT_SSR_EDGE_FADE: f32 = 0.10;

/// Default depth-comparison thickness in view-space units.
pub const DEFAULT_SSR_THICKNESS: f32 = 0.25;

/// Default maximum ray-march distance in view-space units.
pub const DEFAULT_SSR_MAX_DISTANCE: f32 = 40.0;

/// Bit 0 in `view_row2_flags.w`: history color buffer is valid for sampling.
const SSR_FLAG_HISTORY_VALID: u32 = 1 << 0;

/// Bit 1 in `view_row2_flags.w`: use `LinearBinary` ray march instead of `HiZ`.
const SSR_FLAG_LINEAR_BINARY: u32 = 1 << 1;

/// Screen-space reflection ray-marching algorithm mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SsrTraceMode {
    /// Hierarchical Hi-Z depth pyramid ray marching (default production path).
    #[default]
    HiZ,
    /// Uniform linear stepping with 4-step binary refinement (Lavapipe fallback / reference).
    LinearBinary,
}

/// Explicit configuration for [`SsrPart`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SsrConfig {
    /// Master enable switch; when `false`, no canvases or passes are registered.
    pub enabled: bool,
    /// Ray-marching traversal mode (`HiZ` or `LinearBinary`).
    pub trace_mode: SsrTraceMode,
    /// Resolution scale for the SSR trace pass (`0.5` = half-res default, `1.0` = full-res).
    pub resolution_scale: f32,
    /// Maximum march steps (`48` default for `HiZ`, `32` recommended for `LinearBinary`).
    pub max_steps: u32,
    /// Perceptual roughness at which SSR fade-out begins (default `0.40`).
    pub roughness_fade_start: f32,
    /// Perceptual roughness at which SSR weight reaches zero (default `0.60`).
    pub roughness_fade_end: f32,
    /// Screen-edge fade margin in UV space (default `0.10`).
    pub edge_fade: f32,
    /// Surface thickness threshold in view-space units (default `0.25`).
    pub thickness: f32,
    /// Maximum ray travel distance in view-space units (default `40.0`).
    pub max_distance: f32,
    /// Optional name of the previous-frame linear HDR mip-chain canvas (e.g. `"prev_taa_hdr"`).
    pub prev_hdr_canvas: Option<String>,
    /// Maximum mip level index available in `prev_hdr_canvas` (e.g. `4.0` for 5 mip levels).
    pub prev_hdr_max_mip: f32,
    /// Trace compute pass name (default `"ssr_trace"`).
    pub trace_pass_name: String,
    /// Composite fragment pass name (default `"ssr_composite"`).
    pub composite_pass_name: String,
    /// Transient SSR trace output canvas name (default `"ssr_radiance"`).
    pub ssr_canvas_name: String,
    /// Output composited linear HDR canvas name (default `"scene_hdr_ssr"`).
    pub output_hdr_canvas_name: String,
    /// Keep passes alive even if no downstream pass consumes the output.
    pub side_effect: bool,
    /// Allow intermediate capture of SSR trace and composite canvases.
    pub capture_output: bool,
}

impl Default for SsrConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl SsrConfig {
    /// Construct the default half-resolution Hi-Z SSR configuration.
    #[must_use]
    pub fn standard() -> Self {
        Self {
            enabled: true,
            trace_mode: SsrTraceMode::HiZ,
            resolution_scale: 0.5,
            max_steps: 48,
            roughness_fade_start: DEFAULT_SSR_ROUGHNESS_FADE_START,
            roughness_fade_end: DEFAULT_SSR_ROUGHNESS_FADE_END,
            edge_fade: DEFAULT_SSR_EDGE_FADE,
            thickness: DEFAULT_SSR_THICKNESS,
            max_distance: DEFAULT_SSR_MAX_DISTANCE,
            prev_hdr_canvas: Some("taa_history_hdr".to_owned()),
            prev_hdr_max_mip: 4.0,
            trace_pass_name: "ssr_trace".to_owned(),
            composite_pass_name: "ssr_composite".to_owned(),
            ssr_canvas_name: "ssr_radiance".to_owned(),
            output_hdr_canvas_name: "scene_hdr_ssr".to_owned(),
            side_effect: false,
            capture_output: true,
        }
    }

    /// Validate configuration parameters.
    pub fn validate(&self) -> RenderResult<()> {
        if self.trace_pass_name.is_empty() || self.composite_pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "ssr pass names must not be empty".to_owned(),
            ));
        }
        if self.ssr_canvas_name.is_empty() || self.output_hdr_canvas_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "ssr canvas names must not be empty".to_owned(),
            ));
        }
        if !self.resolution_scale.is_finite()
            || self.resolution_scale <= 0.0
            || self.resolution_scale > 1.0
        {
            return Err(RenderError::InvalidInput(format!(
                "ssr resolution_scale must be in (0.0, 1.0], got {}",
                self.resolution_scale
            )));
        }
        if self.max_steps == 0 || self.max_steps > 128 {
            return Err(RenderError::InvalidInput(format!(
                "ssr max_steps must be in 1..=128, got {}",
                self.max_steps
            )));
        }
        if !self.roughness_fade_start.is_finite()
            || !self.roughness_fade_end.is_finite()
            || self.roughness_fade_start < 0.0
            || self.roughness_fade_end <= self.roughness_fade_start
            || self.roughness_fade_end > 1.0
        {
            return Err(RenderError::InvalidInput(format!(
                "ssr roughness fade range [{}, {}] must satisfy 0 <= start < end <= 1",
                self.roughness_fade_start, self.roughness_fade_end
            )));
        }
        if !self.thickness.is_finite() || self.thickness <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "ssr thickness must be positive and finite, got {}",
                self.thickness
            )));
        }
        if !self.max_distance.is_finite() || self.max_distance <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "ssr max_distance must be positive and finite, got {}",
                self.max_distance
            )));
        }
        Ok(())
    }
}

/// Per-frame camera and history state passed into [`SsrPart::attach`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsrFrameParams {
    /// Column-major world-to-view matrix.
    pub view: [[f32; 4]; 4],
    /// Column-major Reverse-Z projection matrix.
    pub proj: [[f32; 4]; 4],
    /// Near clip plane distance (`> 0`).
    pub near: f32,
    /// Far clip plane distance (`> near`).
    pub far: f32,
    /// Number of mip levels in the bound Hi-Z pyramid (`>= 1`).
    pub hiz_mip_levels: u32,
    /// Camera history flags (`CAMERA_HISTORY_VALID` bit 0).
    pub history_flags: u32,
}

impl SsrFrameParams {
    /// Derive [`SsrFrameParams`] directly from a [`CameraState`] and viewport dimensions.
    #[must_use]
    pub fn from_camera(
        camera: &CameraState,
        viewport_width: u32,
        viewport_height: u32,
        hiz_mip_levels: u32,
        history_valid: bool,
    ) -> Self {
        let aspect = viewport_aspect(viewport_width as f32, viewport_height as f32);
        let (view, proj) = camera_view_and_proj(camera, aspect);
        Self {
            view,
            proj,
            near: camera.near.max(1e-4),
            far: camera.far.max(camera.near + 1e-3),
            hiz_mip_levels: hiz_mip_levels.max(1),
            history_flags: if history_valid {
                CAMERA_HISTORY_VALID
            } else {
                0
            },
        }
    }
}

/// Canvas handles supplied to [`SsrPart::attach`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsrInputs {
    /// Multi-mip `R32Float` Hi-Z depth pyramid canvas.
    pub hiz_depth: CanvasId,
    /// `Rgba16Float` octahedral world normal + roughness + `SurfaceShadingFlags` canvas.
    pub prepass_normal: CanvasId,
    /// `Rg16Float` screen-space motion vectors (`prev_uv = curr_uv - mv`).
    pub motion_vectors: CanvasId,
    /// Optional previous-frame linear HDR history canvas (`None` forces `w_ssr = 0`).
    pub prev_hdr: Option<CanvasId>,
    /// Whether `prev_hdr` is a `CanvasLifetime::History` canvas read via `HistoryPreviousRead`.
    pub prev_hdr_is_history: bool,
    /// Current-frame linear HDR scene color before SSR compositing.
    pub scene_hdr: CanvasId,
    /// Current-frame specular IBL after Reflection Probe / Sky / AO weighting.
    pub spec_ibl_after_probe: CanvasId,
}

/// Handles returned by [`SsrPart::attach`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsrOutputs {
    /// Name of the SSR trace compute pass.
    pub trace_pass_name: String,
    /// Name of the SSR composite fragment pass.
    pub composite_pass_name: String,
    /// Transient `Rgba16Float` canvas storing `(ssr_radiance.rgb, w_ssr)`.
    pub ssr_canvas: CanvasId,
    /// Output `Rgba16Float` linear HDR canvas after energy-conserving SSR compositing.
    pub output_hdr_canvas: CanvasId,
    /// Trace compute pipeline handle.
    pub trace_pipeline: ShaderPipelineHandle,
    /// Composite graphics pipeline handle.
    pub composite_pipeline: ShaderPipelineHandle,
}

/// 128-byte push constants for `ssr_trace.comp` (fits Vulkan's 128B minimum guarantee).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct SsrTracePushConstants {
    view_row0_near: [f32; 4],
    view_row1_far: [f32; 4],
    view_row2_flags: [f32; 4],
    proj_params: [f32; 4],
    ssr_params0: [f32; 4],
    ssr_params1: [f32; 4],
    viewport_params: [f32; 4],
    inv_viewport_params: [f32; 4],
}

/// Pure CPU reference of the energy-conserving Split-Specular-IBL composite equation.
#[inline]
#[must_use]
pub fn composite_ssr_energy_conserving_cpu(
    scene_hdr: [f32; 3],
    spec_ibl_after_probe: [f32; 3],
    ssr_radiance: [f32; 3],
    w_ssr: f32,
) -> [f32; 3] {
    let w = if w_ssr.is_finite() {
        w_ssr.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let s = if scene_hdr[c].is_finite() {
            scene_hdr[c].max(0.0)
        } else {
            0.0
        };
        let ibl = if spec_ibl_after_probe[c].is_finite() {
            spec_ibl_after_probe[c].max(0.0)
        } else {
            0.0
        };
        let ssr = if ssr_radiance[c].is_finite() {
            ssr_radiance[c].max(0.0)
        } else {
            0.0
        };
        let base_without_spec = (s - ibl).max(0.0);
        let final_spec = ibl + (ssr - ibl) * w;
        out[c] = base_without_spec + final_spec;
    }
    out
}

/// Pluggable Screen-Space Reflections pass part.
#[derive(Debug, Clone)]
pub struct SsrPart {
    config: SsrConfig,
}

impl SsrPart {
    /// Validate configuration and construct an [`SsrPart`].
    pub fn new(config: SsrConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return a read-only reference to the active configuration.
    #[must_use]
    pub const fn config(&self) -> &SsrConfig {
        &self.config
    }

    /// Attach the SSR trace compute pass and energy-conserving composite fragment pass to `plan`.
    ///
    /// When `config.enabled == false`, returns `Ok(None)` without allocating any canvases.
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        inputs: SsrInputs,
        frame: SsrFrameParams,
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<Option<SsrOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        if viewport_width == 0 || viewport_height == 0 {
            return Err(RenderError::InvalidInput(format!(
                "ssr viewport must be non-zero, got {viewport_width}x{viewport_height}"
            )));
        }
        if !inputs.hiz_depth.is_valid()
            || !inputs.prepass_normal.is_valid()
            || !inputs.motion_vectors.is_valid()
            || !inputs.scene_hdr.is_valid()
            || !inputs.spec_ibl_after_probe.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "ssr inputs must contain valid CanvasId handles".to_owned(),
            ));
        }

        let ssr_extent = if (self.config.resolution_scale - 0.5).abs() < 1e-3 {
            CanvasExtent::HALF_VIEWPORT
        } else if (self.config.resolution_scale - 1.0).abs() < 1e-3 {
            CanvasExtent::FULL_VIEWPORT
        } else {
            CanvasExtent::Absolute {
                width: ((viewport_width as f32) * self.config.resolution_scale)
                    .round()
                    .max(1.0) as u32,
                height: ((viewport_height as f32) * self.config.resolution_scale)
                    .round()
                    .max(1.0) as u32,
            }
        };
        let (ssr_w, ssr_h) = ssr_extent.resolve(viewport_width, viewport_height);

        let ssr_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.ssr_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: ssr_extent,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let output_hdr_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.output_hdr_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let trace_push_size = core::mem::size_of::<SsrTracePushConstants>() as u32;
        let trace_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: SSR_TRACE_SPV.to_vec(),
                source_label: "pluggable_ssr_trace.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: trace_push_size,
                    workgroup_size: SSR_WORKGROUP_SIZE,
                    bindings: vec![
                        ShaderBindingDesc {
                            set: 0,
                            binding: 0,
                            kind: ShaderBindingKind::SampledImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 1,
                            kind: ShaderBindingKind::SampledImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 2,
                            kind: ShaderBindingKind::SampledImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 3,
                            kind: ShaderBindingKind::SampledImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 4,
                            kind: ShaderBindingKind::Sampler,
                            count: 1,
                            stage_mask: 0b100,
                        },
                        ShaderBindingDesc {
                            set: 0,
                            binding: 5,
                            kind: ShaderBindingKind::StorageImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                    ],
                },
            },
            push_constant_size: trace_push_size,
            workgroup_size: SSR_WORKGROUP_SIZE,
        }));

        let has_prev_hdr = inputs.prev_hdr.is_some_and(CanvasId::is_valid)
            && self.config.prev_hdr_canvas.is_some();
        let history_valid = has_prev_hdr && (frame.history_flags & CAMERA_HISTORY_VALID) != 0;
        let mut mode_flags = 0_u32;
        if history_valid {
            mode_flags |= SSR_FLAG_HISTORY_VALID;
        }
        if self.config.trace_mode == SsrTraceMode::LinearBinary {
            mode_flags |= SSR_FLAG_LINEAR_BINARY;
        }

        let proj_00 = frame.proj[0][0];
        let proj_11 = frame.proj[1][1];
        let inv_proj_00 = if proj_00.abs() > 1e-6 {
            1.0 / proj_00
        } else {
            1.0
        };
        let inv_proj_11 = if proj_11.abs() > 1e-6 {
            1.0 / proj_11
        } else {
            1.0
        };

        let trace_pc = SsrTracePushConstants {
            view_row0_near: [
                frame.view[0][0],
                frame.view[1][0],
                frame.view[2][0],
                frame.near.max(1e-4),
            ],
            view_row1_far: [
                frame.view[0][1],
                frame.view[1][1],
                frame.view[2][1],
                frame.far.max(frame.near + 1e-3),
            ],
            view_row2_flags: [
                frame.view[0][2],
                frame.view[1][2],
                frame.view[2][2],
                mode_flags as f32,
            ],
            proj_params: [proj_00, proj_11, inv_proj_00, inv_proj_11],
            ssr_params0: [
                self.config.roughness_fade_start,
                self.config.roughness_fade_end,
                self.config.edge_fade.clamp(1e-4, 0.45),
                self.config.thickness,
            ],
            ssr_params1: [
                self.config.max_distance,
                self.config.max_steps as f32,
                frame.hiz_mip_levels.max(1) as f32,
                self.config.prev_hdr_max_mip.max(0.0),
            ],
            viewport_params: [
                ssr_w as f32,
                ssr_h as f32,
                viewport_width as f32,
                viewport_height as f32,
            ],
            inv_viewport_params: [
                1.0 / (ssr_w as f32),
                1.0 / (ssr_h as f32),
                1.0 / (viewport_width as f32),
                1.0 / (viewport_height as f32),
            ],
        };

        // When no history canvas is supplied, bind scene_hdr as a valid dummy descriptor while
        // `SSR_FLAG_HISTORY_VALID == 0` guarantees the shader returns before sampling it.
        let (prev_hdr_canvas, prev_hdr_access) = match inputs.prev_hdr {
            Some(id) if id.is_valid() => (
                id,
                if inputs.prev_hdr_is_history {
                    PassResourceAccess::HistoryPreviousRead
                } else {
                    PassResourceAccess::SampledRead
                },
            ),
            _ => (inputs.scene_hdr, PassResourceAccess::SampledRead),
        };

        plan.add_pass(PassDesc {
            name: self.config.trace_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: inputs.hiz_depth,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.prepass_normal,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.motion_vectors,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: prev_hdr_canvas,
                    access: prev_hdr_access,
                },
                PassResourceBinding {
                    canvas: ssr_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: trace_pipeline,
                push_constants: bytemuck::bytes_of(&trace_pc).to_vec(),
                group_count: [
                    ssr_w.div_ceil(SSR_WORKGROUP_SIZE[0]),
                    ssr_h.div_ceil(SSR_WORKGROUP_SIZE[1]),
                    1,
                ],
            })],
        });

        let composite_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                vertex_shader: ShaderModuleDesc {
                    stage: ShaderStage::Vertex,
                    entry_point: "main".to_owned(),
                    spirv_words: FULLSCREEN_UV_VERT_SPV.to_vec(),
                    source_label: "pluggable_ssr_composite.vert".to_owned(),
                    reflection: ShaderReflectionDesc::default(),
                },
                fragment_shader: Some(ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: SSR_COMPOSITE_FRAG_SPV.to_vec(),
                    source_label: "pluggable_ssr_composite.frag".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: 0,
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
                                kind: ShaderBindingKind::SampledImage,
                                count: 1,
                                stage_mask: 0b010,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 3,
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
                blend_states: vec![BlendState::OPAQUE],
                color_formats: vec![CanvasFormat::Rgba16Float],
                depth_stencil_format: None,
                msaa_samples: 1,
                push_constant_size: 0,
            }));

        plan.add_pass(PassDesc {
            name: self.config.composite_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: inputs.scene_hdr,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.spec_ibl_after_probe,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: ssr_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_hdr_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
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
                push_constants: Vec::new(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        Ok(Some(SsrOutputs {
            trace_pass_name: self.config.trace_pass_name.clone(),
            composite_pass_name: self.config.composite_pass_name.clone(),
            ssr_canvas,
            output_hdr_canvas,
            trace_pipeline,
            composite_pipeline,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{SsrConfig, SsrPart, composite_ssr_energy_conserving_cpu};

    #[test]
    fn ssr_energy_conserving_composite_never_double_counts_specular_ibl() {
        // direct+diffuse = 0.5, spec_ibl = 0.4 -> scene_hdr = 0.9.
        // With ssr_radiance = 0.4 (equal to IBL), any w_ssr in [0, 1] must preserve 0.9 exactly.
        for w in [0.0_f32, 0.25, 0.5, 1.0] {
            let out = composite_ssr_energy_conserving_cpu(
                [0.9, 0.9, 0.9],
                [0.4, 0.4, 0.4],
                [0.4, 0.4, 0.4],
                w,
            );
            assert!((out[0] - 0.9).abs() < 1e-6);
        }
        // With w_ssr = 1.0 and bright SSR = 2.0, result is 0.5 + 2.0 = 2.5 (not 0.9 + 2.0 = 2.9).
        let out = composite_ssr_energy_conserving_cpu(
            [0.9, 0.9, 0.9],
            [0.4, 0.4, 0.4],
            [2.0, 2.0, 2.0],
            1.0,
        );
        assert!((out[0] - 2.5).abs() < 1e-6);
    }

    #[test]
    fn ssr_config_validation_rejects_invalid_ranges() {
        assert!(SsrPart::new(SsrConfig::standard()).is_ok());

        let mut bad = SsrConfig::standard();
        bad.roughness_fade_start = 0.7;
        bad.roughness_fade_end = 0.5;
        assert!(SsrPart::new(bad).is_err());

        let mut bad_scale = SsrConfig::standard();
        bad_scale.resolution_scale = 0.0;
        assert!(SsrPart::new(bad_scale).is_err());
    }
}
