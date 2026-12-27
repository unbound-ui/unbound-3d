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
    math::{camera_view_and_projection, viewport_aspect},
};

use crate::passes::shaders_spv::FULLSCREEN_UV_VERT_SPV;
use crate::passes::ssr_spv::{SSR_COMPOSITE_FRAG_SPV, SSR_TRACE_SPV};

pub const SSR_WORKGROUP_SIZE: [u32; 3] = [8, 8, 1];

pub const DEFAULT_SSR_ROUGHNESS_FADE_START: f32 = 0.40;

pub const DEFAULT_SSR_ROUGHNESS_FADE_END: f32 = 0.60;

pub const DEFAULT_SSR_EDGE_FADE: f32 = 0.10;

pub const DEFAULT_SSR_THICKNESS: f32 = 0.25;

pub const DEFAULT_SSR_MAX_DISTANCE: f32 = 40.0;

const SSR_FLAG_HISTORY_VALID: u32 = 1 << 0;

const SSR_FLAG_LINEAR_BINARY: u32 = 1 << 1;

const SSR_FLAG_IS_ORTHO: u32 = 1 << 2;

#[inline]
#[must_use]
fn is_orthographic_projection(proj: &[[f32; 4]; 4]) -> bool {
    proj[3][3].abs() > 0.5 && proj[2][3].abs() < 0.5
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SsrTraceMode {
    #[default]
    HiZ,
    LinearBinary,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SsrConfig {
    pub enabled: bool,
    pub trace_mode: SsrTraceMode,
    pub resolution_scale: f32,
    pub max_steps: u32,
    pub roughness_fade_start: f32,
    pub roughness_fade_end: f32,
    pub edge_fade: f32,
    pub thickness: f32,
    pub max_distance: f32,
    pub prev_hdr_canvas: Option<String>,
    pub prev_hdr_max_mip: f32,
    pub trace_pass_name: String,
    pub composite_pass_name: String,
    pub ssr_canvas_name: String,
    pub output_hdr_canvas_name: String,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for SsrConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl SsrConfig {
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsrFrameParams {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub hiz_mip_levels: u32,
    pub history_flags: u32,
}

impl SsrFrameParams {
    #[must_use]
    pub fn from_camera(
        camera: &CameraState,
        viewport_width: u32,
        viewport_height: u32,
        hiz_mip_levels: u32,
        history_valid: bool,
    ) -> Self {
        let aspect = viewport_aspect(viewport_width as f32, viewport_height as f32);
        let (view, proj) = camera_view_and_projection(camera, aspect);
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsrInputs {
    pub hiz_depth: CanvasId,
    pub prepass_normal: CanvasId,
    pub motion_vectors: CanvasId,
    pub prev_hdr: Option<CanvasId>,
    pub prev_hdr_is_history: bool,
    pub scene_hdr: CanvasId,
    pub spec_ibl_after_probe: CanvasId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsrOutputs {
    pub trace_pass_name: String,
    pub composite_pass_name: String,
    pub ssr_canvas: CanvasId,
    pub output_hdr_canvas: CanvasId,
    pub trace_pipeline: ShaderPipelineHandle,
    pub composite_pipeline: ShaderPipelineHandle,
}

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

#[derive(Debug, Clone)]
pub struct SsrPart {
    config: SsrConfig,
}

impl SsrPart {
    pub fn new(config: SsrConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &SsrConfig {
        &self.config
    }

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
        if is_orthographic_projection(&frame.proj) {
            mode_flags |= SSR_FLAG_IS_ORTHO;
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
            buffer_accesses: Vec::new(),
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
    use unbound_3d_core::{CameraProjection, CameraState};
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        PassCommand, StrategyFramePlan,
        math::{camera_projection, viewport_aspect},
    };

    use super::{
        SSR_FLAG_HISTORY_VALID, SSR_FLAG_IS_ORTHO, SsrConfig, SsrFrameParams, SsrInputs, SsrPart,
        SsrTracePushConstants, composite_ssr_energy_conserving_cpu,
    };

    #[test]
    fn ssr_energy_conserving_composite_never_double_counts_specular_ibl() {
        for w in [0.0_f32, 0.25, 0.5, 1.0] {
            let out = composite_ssr_energy_conserving_cpu(
                [0.9, 0.9, 0.9],
                [0.4, 0.4, 0.4],
                [0.4, 0.4, 0.4],
                w,
            );
            assert!((out[0] - 0.9).abs() < 1e-6);
        }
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

    #[test]
    fn ssr_proj_params_focal_lengths_are_invariant_to_camera_rotation() {
        let part = SsrPart::new(SsrConfig::standard()).expect("valid standard ssr cfg");
        let width = 1920_u32;
        let height = 1080_u32;
        let aspect = viewport_aspect(width as f32, height as f32);
        let fov_y_rad = core::f32::consts::FRAC_PI_3;
        let expected_f = (fov_y_rad * 0.5).tan().recip();
        let expected_proj00 = expected_f / aspect;
        let expected_proj11 = -expected_f;
        let expected_inv_proj00 = 1.0 / expected_proj00;
        let expected_inv_proj11 = 1.0 / expected_proj11;

        let pitch_30 = 30.0_f32.to_radians();
        let cameras = [
            CameraState {
                position: [0.0, 0.0, 5.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                projection: CameraProjection::Perspective { fov_y_rad },
                near: 0.1,
                far: 200.0,
            },
            CameraState {
                position: [2.0, 1.0, -3.0],
                target: [3.0, 1.0, -3.0],
                up: [0.0, 1.0, 0.0],
                projection: CameraProjection::Perspective { fov_y_rad },
                near: 0.1,
                far: 200.0,
            },
            CameraState {
                position: [-4.0, 2.5, 1.0],
                target: [-4.0 + pitch_30.cos(), 2.5 + pitch_30.sin(), 1.0],
                up: [0.0, 1.0, 0.0],
                projection: CameraProjection::Perspective { fov_y_rad },
                near: 0.1,
                far: 200.0,
            },
        ];

        let mut baseline_proj_params: Option<[f32; 4]> = None;
        for (idx, cam) in cameras.iter().enumerate() {
            let params = SsrFrameParams::from_camera(cam, width, height, 6, true);
            assert_eq!(
                params.proj,
                camera_projection(cam, aspect),
                "camera {idx} SsrFrameParams::proj must be pure projection"
            );
            if idx == 1 {
                assert!(
                    params.view[0][0].abs() < 1e-5,
                    "yaw 90 deg camera should have near-zero view[0][0], got {}",
                    params.view[0][0]
                );
            }

            let mut plan = StrategyFramePlan::new(CanvasDesc {
                name: "output".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT,
            });
            let dummy_canvas = |plan: &mut StrategyFramePlan, name: &str| {
                plan.add_canvas(CanvasDesc {
                    name: name.to_owned(),
                    format: CanvasFormat::Rgba16Float,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::FULL_VIEWPORT,
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::SAMPLED,
                })
            };
            let inputs = SsrInputs {
                hiz_depth: dummy_canvas(&mut plan, "hiz_depth"),
                prepass_normal: dummy_canvas(&mut plan, "prepass_normal"),
                motion_vectors: dummy_canvas(&mut plan, "motion_vectors"),
                prev_hdr: Some(dummy_canvas(&mut plan, "prev_hdr")),
                prev_hdr_is_history: false,
                scene_hdr: dummy_canvas(&mut plan, "scene_hdr"),
                spec_ibl_after_probe: dummy_canvas(&mut plan, "spec_ibl_after_probe"),
            };
            part.attach(&mut plan, inputs, params, width, height)
                .expect("attach ssr pass")
                .expect("ssr enabled");

            let trace_pass = plan
                .passes
                .iter()
                .find(|p| p.name == "ssr_trace")
                .expect("ssr_trace pass");
            let PassCommand::DispatchCompute(dispatch) = &trace_pass.commands[0] else {
                panic!("expected DispatchCompute in ssr_trace pass");
            };
            let pc: &SsrTracePushConstants = bytemuck::from_bytes(&dispatch.push_constants);
            assert!(
                (pc.proj_params[0] - expected_proj00).abs() < 1e-6,
                "camera {idx} proj00 mismatch: got {}, expected {expected_proj00}",
                pc.proj_params[0]
            );
            assert!(
                (pc.proj_params[1] - expected_proj11).abs() < 1e-6,
                "camera {idx} proj11 mismatch: got {}, expected {expected_proj11}",
                pc.proj_params[1]
            );
            assert!(
                (pc.proj_params[2] - expected_inv_proj00).abs() < 1e-6,
                "camera {idx} inv_proj00 mismatch: got {}, expected {expected_inv_proj00}",
                pc.proj_params[2]
            );
            assert!(
                (pc.proj_params[3] - expected_inv_proj11).abs() < 1e-6,
                "camera {idx} inv_proj11 mismatch: got {}, expected {expected_inv_proj11}",
                pc.proj_params[3]
            );
            if let Some(base) = baseline_proj_params {
                assert_eq!(
                    pc.proj_params, base,
                    "camera {idx} proj_params drifted with rotation"
                );
            } else {
                baseline_proj_params = Some(pc.proj_params);
            }
            assert_eq!(
                (pc.view_row2_flags[3] as u32) & SSR_FLAG_IS_ORTHO,
                0,
                "perspective camera {idx} must not set SSR_FLAG_IS_ORTHO"
            );
        }
    }

    #[test]
    fn ssr_orthographic_camera_sets_is_ortho_flag_and_roundtrips_projection() {
        assert_eq!(core::mem::size_of::<SsrTracePushConstants>(), 128);
        assert_eq!(core::mem::size_of::<SsrTracePushConstants>() % 16, 0);

        let part = SsrPart::new(SsrConfig::standard()).expect("valid standard ssr cfg");
        let width = 1920_u32;
        let height = 1080_u32;
        let aspect = viewport_aspect(width as f32, height as f32);
        let half_height = 5.0_f32;
        let half_width = half_height * aspect;
        let near = 0.5_f32;
        let far = 150.0_f32;

        let ortho_cam = CameraState {
            position: [3.0, 4.0, 10.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            projection: CameraProjection::Orthographic { half_height },
            near,
            far,
        };
        let params = SsrFrameParams::from_camera(&ortho_cam, width, height, 6, true);
        assert_eq!(params.proj, camera_projection(&ortho_cam, aspect));

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT,
        });
        let dummy_canvas = |plan: &mut StrategyFramePlan, name: &str| {
            plan.add_canvas(CanvasDesc {
                name: name.to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::SAMPLED,
            })
        };
        let inputs = SsrInputs {
            hiz_depth: dummy_canvas(&mut plan, "hiz_depth"),
            prepass_normal: dummy_canvas(&mut plan, "prepass_normal"),
            motion_vectors: dummy_canvas(&mut plan, "motion_vectors"),
            prev_hdr: Some(dummy_canvas(&mut plan, "prev_hdr")),
            prev_hdr_is_history: false,
            scene_hdr: dummy_canvas(&mut plan, "scene_hdr"),
            spec_ibl_after_probe: dummy_canvas(&mut plan, "spec_ibl_after_probe"),
        };
        part.attach(&mut plan, inputs, params, width, height)
            .expect("attach ssr pass")
            .expect("ssr enabled");

        let trace_pass = plan
            .passes
            .iter()
            .find(|p| p.name == "ssr_trace")
            .expect("ssr_trace pass");
        let PassCommand::DispatchCompute(dispatch) = &trace_pass.commands[0] else {
            panic!("expected DispatchCompute in ssr_trace pass");
        };
        let pc: &SsrTracePushConstants = bytemuck::from_bytes(&dispatch.push_constants);
        let flags = pc.view_row2_flags[3] as u32;
        assert_ne!(flags & SSR_FLAG_HISTORY_VALID, 0);
        assert_ne!(flags & SSR_FLAG_IS_ORTHO, 0);
        assert!((pc.proj_params[0] - (1.0 / half_width)).abs() < 1e-6);
        assert!((pc.proj_params[1] - (-1.0 / half_height)).abs() < 1e-6);
        assert!((pc.proj_params[2] - half_width).abs() < 1e-5);
        assert!((pc.proj_params[3] - (-half_height)).abs() < 1e-5);

        let sample_vp = [2.25_f32, -1.75_f32, -37.5_f32];
        let rz = (far - (-sample_vp[2])) / (far - near);
        let uv_x = sample_vp[0] * pc.proj_params[0] * 0.5 + 0.5;
        let uv_y = sample_vp[1] * pc.proj_params[1] * 0.5 + 0.5;
        let rec_lin_z = far - rz.clamp(0.0, 1.0) * (far - near);
        let rec_x = (uv_x * 2.0 - 1.0) * pc.proj_params[2];
        let rec_y = (uv_y * 2.0 - 1.0) * pc.proj_params[3];
        assert!((rec_x - sample_vp[0]).abs() < 1e-5);
        assert!((rec_y - sample_vp[1]).abs() < 1e-5);
        assert!((-rec_lin_z - sample_vp[2]).abs() < 1e-4);
    }
}
