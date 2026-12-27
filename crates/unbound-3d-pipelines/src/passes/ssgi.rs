use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::CameraState;
use unbound_3d_render::{
    CAMERA_HISTORY_VALID, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId,
    CanvasLifetime, CanvasUsage, ComputePipelineDesc, DispatchComputeCommand, PassCommand,
    PassDesc, PassKind, PassResourceAccess, PassResourceBinding, RenderError, RenderResult,
    ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StrategyFramePlan,
    math::{camera_view_and_projection, viewport_aspect},
};

use crate::passes::ssgi_spv::{
    SSGI_BILATERAL_BLUR_COMP_SPV, SSGI_COMPOSITE_COMP_SPV, SSGI_TRACE_COMP_SPV,
};

pub const SSGI_WORKGROUP_SIZE: [u32; 3] = [8, 8, 1];

pub const DEFAULT_SSGI_NEAR_RADIUS_M: f32 = 1.5;

pub const DEFAULT_SSGI_THICKNESS_M: f32 = 0.25;

pub const DEFAULT_SSGI_RAY_COUNT: u32 = 4;

pub const DEFAULT_SSGI_MAX_STEPS: u32 = 16;

pub const DEFAULT_SSGI_EDGE_FADE: f32 = 0.10;

pub const DEFAULT_SSGI_MAX_LUMA_CLAMP: f32 = 12.0;

pub const DEFAULT_SSGI_BILATERAL_DEPTH_SIGMA: f32 = 0.08;

pub const DEFAULT_SSGI_BILATERAL_NORMAL_POWER: f32 = 32.0;

pub const SSGI_VRAM_BUDGET_MAX_BYTES_1080P: u64 = 12 * 1024 * 1024;

pub const SSGI_FLAG_HISTORY_VALID: u32 = 1 << 0;

pub const SSGI_FLAG_LINEAR_FALLBACK: u32 = 1 << 1;

pub const SSGI_FLAG_IS_ORTHO: u32 = 1 << 2;

#[inline]
#[must_use]
fn is_orthographic_projection(proj: &[[f32; 4]; 4]) -> bool {
    proj[3][3].abs() > 0.5 && proj[2][3].abs() < 0.5
}

const PREPASS_SURFACE_FLAG_RECEIVE_IBL_BIT: u32 = 1 << 3;

const PREPASS_SURFACE_FLAG_CAST_OUTLINE_BIT: u32 = 1 << 5;

#[must_use]
pub const fn ssgi_trace_comp_spv() -> &'static [u32] {
    SSGI_TRACE_COMP_SPV
}

#[must_use]
pub const fn ssgi_bilateral_blur_comp_spv() -> &'static [u32] {
    SSGI_BILATERAL_BLUR_COMP_SPV
}

#[must_use]
pub const fn ssgi_composite_comp_spv() -> &'static [u32] {
    SSGI_COMPOSITE_COMP_SPV
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SsgiTraceMode {
    #[default]
    HiZ,
    LinearFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum GiBaseSource {
    #[default]
    Ddgi,
    Sh9Probe,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SsgiConfig {
    pub enabled: bool,
    pub trace_mode: SsgiTraceMode,
    pub base_source: GiBaseSource,
    pub resolution_scale: f32,
    pub near_radius_m: f32,
    pub thickness_m: f32,
    pub ray_count: u32,
    pub max_steps: u32,
    pub edge_fade: f32,
    pub max_luma_clamp: f32,
    pub bilateral_depth_sigma: f32,
    pub bilateral_normal_power: f32,
    pub blend_scale: f32,
    pub trace_pass_name: String,
    pub blur_pass_name: String,
    pub composite_pass_name: String,
    pub raw_canvas_name: String,
    pub filtered_canvas_name: String,
    pub output_gi_canvas_name: String,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for SsgiConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl SsgiConfig {
    #[must_use]
    pub fn standard() -> Self {
        Self {
            enabled: true,
            trace_mode: SsgiTraceMode::HiZ,
            base_source: GiBaseSource::Ddgi,
            resolution_scale: 0.5,
            near_radius_m: DEFAULT_SSGI_NEAR_RADIUS_M,
            thickness_m: DEFAULT_SSGI_THICKNESS_M,
            ray_count: DEFAULT_SSGI_RAY_COUNT,
            max_steps: DEFAULT_SSGI_MAX_STEPS,
            edge_fade: DEFAULT_SSGI_EDGE_FADE,
            max_luma_clamp: DEFAULT_SSGI_MAX_LUMA_CLAMP,
            bilateral_depth_sigma: DEFAULT_SSGI_BILATERAL_DEPTH_SIGMA,
            bilateral_normal_power: DEFAULT_SSGI_BILATERAL_NORMAL_POWER,
            blend_scale: 1.0,
            trace_pass_name: "ssgi_trace".to_owned(),
            blur_pass_name: "ssgi_bilateral_blur".to_owned(),
            composite_pass_name: "ssgi_composite".to_owned(),
            raw_canvas_name: "ssgi_raw".to_owned(),
            filtered_canvas_name: "ssgi_filtered".to_owned(),
            output_gi_canvas_name: "diffuse_gi_fused".to_owned(),
            side_effect: false,
            capture_output: true,
        }
    }

    #[must_use]
    pub fn standalone_sh9() -> Self {
        let mut cfg = Self::standard();
        cfg.base_source = GiBaseSource::Sh9Probe;
        cfg
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.trace_pass_name.is_empty()
            || self.blur_pass_name.is_empty()
            || self.composite_pass_name.is_empty()
        {
            return Err(RenderError::InvalidInput(
                "ssgi pass names must not be empty".to_owned(),
            ));
        }
        if self.raw_canvas_name.is_empty()
            || self.filtered_canvas_name.is_empty()
            || self.output_gi_canvas_name.is_empty()
        {
            return Err(RenderError::InvalidInput(
                "ssgi canvas names must not be empty".to_owned(),
            ));
        }
        if !self.resolution_scale.is_finite()
            || self.resolution_scale <= 0.0
            || self.resolution_scale > 1.0
        {
            return Err(RenderError::InvalidInput(format!(
                "ssgi resolution_scale must be in (0.0, 1.0], got {}",
                self.resolution_scale
            )));
        }
        if !self.near_radius_m.is_finite() || self.near_radius_m <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "ssgi near_radius_m must be positive and finite, got {}",
                self.near_radius_m
            )));
        }
        if !self.thickness_m.is_finite() || self.thickness_m <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "ssgi thickness_m must be positive and finite, got {}",
                self.thickness_m
            )));
        }
        if self.ray_count == 0 || self.ray_count > 8 {
            return Err(RenderError::InvalidInput(format!(
                "ssgi ray_count must be in 1..=8, got {}",
                self.ray_count
            )));
        }
        if self.max_steps < 4 || self.max_steps > 32 {
            return Err(RenderError::InvalidInput(format!(
                "ssgi max_steps must be in 4..=32, got {}",
                self.max_steps
            )));
        }
        if !self.blend_scale.is_finite() || !(0.0..=1.0).contains(&self.blend_scale) {
            return Err(RenderError::InvalidInput(format!(
                "ssgi blend_scale must be in [0.0, 1.0], got {}",
                self.blend_scale
            )));
        }
        Ok(())
    }

    #[must_use]
    pub fn half_res_dimensions(&self, full_width: u32, full_height: u32) -> (u32, u32) {
        let w = ((full_width.max(1) as f32) * self.resolution_scale).round() as u32;
        let h = ((full_height.max(1) as f32) * self.resolution_scale).round() as u32;
        (w.max(1), h.max(1))
    }

    #[must_use]
    pub fn vram_budget_bytes(&self, full_width: u32, full_height: u32) -> u64 {
        let (w, h) = self.half_res_dimensions(full_width, full_height);
        let single_rgba16f = (w as u64) * (h as u64) * 8;
        single_rgba16f * 2
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsgiFrameParams {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub near: f32,
    pub far: f32,
    pub hiz_mip_levels: u32,
    pub history_flags: u32,
    pub frame_index: u32,
}

impl SsgiFrameParams {
    #[must_use]
    pub fn from_camera(
        camera: &CameraState,
        viewport_width: u32,
        viewport_height: u32,
        hiz_mip_levels: u32,
        history_valid: bool,
        frame_index: u32,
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
            frame_index,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsgiInputs {
    pub hiz_depth: CanvasId,
    pub prepass_normal: CanvasId,
    pub motion_vectors: CanvasId,
    pub prev_hdr: CanvasId,
    pub prev_hdr_is_history: bool,
    pub base_diffuse_gi: CanvasId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsgiOutputs {
    pub trace_pass_name: String,
    pub blur_pass_name: String,
    pub composite_pass_name: String,
    pub raw_canvas: CanvasId,
    pub filtered_canvas: CanvasId,
    pub output_gi_canvas: CanvasId,
    pub trace_pipeline: ShaderPipelineHandle,
    pub blur_pipeline: ShaderPipelineHandle,
    pub composite_pipeline: ShaderPipelineHandle,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SsgiTracePushConstants {
    pub view_row0_near: [f32; 4],
    pub view_row1_far: [f32; 4],
    pub view_row2_flags: [f32; 4],
    pub proj_params: [f32; 4],
    pub ssgi_params0: [f32; 4],
    pub ssgi_params1: [f32; 4],
    pub viewport_params: [f32; 4],
    pub inv_viewport_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SsgiBilateralPushConstants {
    pub viewport_params: [f32; 4],
    pub filter_params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SsgiCompositePushConstants {
    pub viewport_params: [f32; 4],
    pub blend_params: [f32; 4],
}

#[inline]
#[must_use]
pub fn is_ssgi_toon_suppressed(surface_flags: u32) -> bool {
    (surface_flags & PREPASS_SURFACE_FLAG_CAST_OUTLINE_BIT) != 0
        || (surface_flags & PREPASS_SURFACE_FLAG_RECEIVE_IBL_BIT) == 0
}

#[inline]
#[must_use]
pub fn blend_ssgi_energy_conserving_cpu(
    base_irradiance: [f32; 3],
    ssgi_irradiance: [f32; 3],
    w_ssgi_near: f32,
) -> [f32; 3] {
    let w = if w_ssgi_near.is_finite() {
        w_ssgi_near.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut out = [0.0_f32; 3];
    for i in 0..3 {
        let base = if base_irradiance[i].is_finite() {
            base_irradiance[i].max(0.0)
        } else {
            0.0
        };
        let ssgi = if ssgi_irradiance[i].is_finite() {
            ssgi_irradiance[i].max(0.0)
        } else {
            0.0
        };
        out[i] = base + (ssgi - base) * w;
    }
    out
}

#[derive(Debug, Clone)]
pub struct SsgiPart {
    config: SsgiConfig,
}

impl SsgiPart {
    pub fn new(config: SsgiConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &SsgiConfig {
        &self.config
    }

    pub fn build_trace_push_constants(
        &self,
        params: &SsgiFrameParams,
        full_width: u32,
        full_height: u32,
    ) -> SsgiTracePushConstants {
        let (ssgi_w, ssgi_h) = self.config.half_res_dimensions(full_width, full_height);
        let mut mode_flags = 0_u32;
        if (params.history_flags & CAMERA_HISTORY_VALID) != 0 {
            mode_flags |= SSGI_FLAG_HISTORY_VALID;
        }
        if matches!(self.config.trace_mode, SsgiTraceMode::LinearFallback) {
            mode_flags |= SSGI_FLAG_LINEAR_FALLBACK;
        }
        if is_orthographic_projection(&params.proj) {
            mode_flags |= SSGI_FLAG_IS_ORTHO;
        }
        let proj00 = params.proj[0][0];
        let proj11 = params.proj[1][1];
        let inv_proj00 = if proj00.abs() > 1e-6 {
            1.0 / proj00
        } else {
            1.0
        };
        let inv_proj11 = if proj11.abs() > 1e-6 {
            1.0 / proj11
        } else {
            1.0
        };

        SsgiTracePushConstants {
            view_row0_near: [
                params.view[0][0],
                params.view[1][0],
                params.view[2][0],
                params.near.max(1e-5),
            ],
            view_row1_far: [
                params.view[0][1],
                params.view[1][1],
                params.view[2][1],
                params.far.max(params.near + 1e-4),
            ],
            view_row2_flags: [
                params.view[0][2],
                params.view[1][2],
                params.view[2][2],
                mode_flags as f32,
            ],
            proj_params: [proj00, proj11, inv_proj00, inv_proj11],
            ssgi_params0: [
                self.config.near_radius_m,
                self.config.thickness_m,
                self.config.ray_count as f32,
                self.config.max_steps as f32,
            ],
            ssgi_params1: [
                self.config.edge_fade,
                self.config.max_luma_clamp,
                params.hiz_mip_levels.max(1) as f32,
                params.frame_index as f32,
            ],
            viewport_params: [
                ssgi_w as f32,
                ssgi_h as f32,
                full_width.max(1) as f32,
                full_height.max(1) as f32,
            ],
            inv_viewport_params: [
                1.0 / (ssgi_w as f32),
                1.0 / (ssgi_h as f32),
                1.0 / (full_width.max(1) as f32),
                1.0 / (full_height.max(1) as f32),
            ],
        }
    }

    pub fn build_bilateral_push_constants(
        &self,
        params: &SsgiFrameParams,
        full_width: u32,
        full_height: u32,
    ) -> SsgiBilateralPushConstants {
        let (ssgi_w, ssgi_h) = self.config.half_res_dimensions(full_width, full_height);
        SsgiBilateralPushConstants {
            viewport_params: [
                ssgi_w as f32,
                ssgi_h as f32,
                full_width.max(1) as f32,
                full_height.max(1) as f32,
            ],
            filter_params: [
                params.near.max(1e-5),
                params.far.max(params.near + 1e-4),
                self.config.bilateral_depth_sigma,
                self.config.bilateral_normal_power,
            ],
        }
    }

    pub fn build_composite_push_constants(
        &self,
        full_width: u32,
        full_height: u32,
    ) -> SsgiCompositePushConstants {
        let w = full_width.max(1) as f32;
        let h = full_height.max(1) as f32;
        SsgiCompositePushConstants {
            viewport_params: [w, h, 1.0 / w, 1.0 / h],
            blend_params: [self.config.blend_scale, 0.0, 0.0, 0.0],
        }
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        inputs: SsgiInputs,
        params: SsgiFrameParams,
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<SsgiOutputs> {
        let full_w = viewport_width.max(1);
        let full_h = viewport_height.max(1);
        let (ssgi_w, ssgi_h) = self.config.half_res_dimensions(full_w, full_h);

        let half_extent = if (self.config.resolution_scale - 0.5).abs() < 1e-3 {
            CanvasExtent::HALF_VIEWPORT
        } else if (self.config.resolution_scale - 1.0).abs() < 1e-3 {
            CanvasExtent::FULL_VIEWPORT
        } else {
            CanvasExtent::Absolute {
                width: ssgi_w,
                height: ssgi_h,
            }
        };

        let raw_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.raw_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: half_extent,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
        });

        let filtered_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.filtered_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: half_extent,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
        });

        let output_gi_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.output_gi_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let trace_push_size = core::mem::size_of::<SsgiTracePushConstants>() as u32;
        let trace_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: SSGI_TRACE_COMP_SPV.to_vec(),
                source_label: format!("{}_pipeline", self.config.trace_pass_name),
                reflection: ShaderReflectionDesc {
                    push_constant_size: trace_push_size,
                    workgroup_size: SSGI_WORKGROUP_SIZE,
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
            workgroup_size: SSGI_WORKGROUP_SIZE,
        }));

        let blur_push_size = core::mem::size_of::<SsgiBilateralPushConstants>() as u32;
        let blur_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: SSGI_BILATERAL_BLUR_COMP_SPV.to_vec(),
                source_label: format!("{}_pipeline", self.config.blur_pass_name),
                reflection: ShaderReflectionDesc {
                    push_constant_size: blur_push_size,
                    workgroup_size: SSGI_WORKGROUP_SIZE,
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
                            kind: ShaderBindingKind::StorageImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                    ],
                },
            },
            push_constant_size: blur_push_size,
            workgroup_size: SSGI_WORKGROUP_SIZE,
        }));

        let comp_push_size = core::mem::size_of::<SsgiCompositePushConstants>() as u32;
        let composite_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "main".to_owned(),
                    spirv_words: SSGI_COMPOSITE_COMP_SPV.to_vec(),
                    source_label: format!("{}_pipeline", self.config.composite_pass_name),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: comp_push_size,
                        workgroup_size: SSGI_WORKGROUP_SIZE,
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
                                kind: ShaderBindingKind::Sampler,
                                count: 1,
                                stage_mask: 0b100,
                            },
                            ShaderBindingDesc {
                                set: 0,
                                binding: 4,
                                kind: ShaderBindingKind::StorageImage,
                                count: 1,
                                stage_mask: 0b100,
                            },
                        ],
                    },
                },
                push_constant_size: comp_push_size,
                workgroup_size: SSGI_WORKGROUP_SIZE,
            }));

        let trace_pc = self.build_trace_push_constants(&params, full_w, full_h);
        let blur_pc = self.build_bilateral_push_constants(&params, full_w, full_h);
        let comp_pc = self.build_composite_push_constants(full_w, full_h);

        let gx_half = ssgi_w.div_ceil(SSGI_WORKGROUP_SIZE[0]);
        let gy_half = ssgi_h.div_ceil(SSGI_WORKGROUP_SIZE[1]);
        let gx_full = full_w.div_ceil(SSGI_WORKGROUP_SIZE[0]);
        let gy_full = full_h.div_ceil(SSGI_WORKGROUP_SIZE[1]);

        let prev_hdr_access = if inputs.prev_hdr_is_history {
            PassResourceAccess::HistoryPreviousRead
        } else {
            PassResourceAccess::SampledRead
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
                    canvas: inputs.prev_hdr,
                    access: prev_hdr_access,
                },
                PassResourceBinding {
                    canvas: raw_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: trace_pipeline,
                group_count: [gx_half, gy_half, 1],
                push_constants: bytemuck::bytes_of(&trace_pc).to_vec(),
            })],
            side_effect: false,
            capture_output: false,
        });

        plan.add_pass(PassDesc {
            name: self.config.blur_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: raw_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.hiz_depth,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.prepass_normal,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: filtered_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: blur_pipeline,
                group_count: [gx_half, gy_half, 1],
                push_constants: bytemuck::bytes_of(&blur_pc).to_vec(),
            })],
            side_effect: false,
            capture_output: false,
        });

        plan.add_pass(PassDesc {
            name: self.config.composite_pass_name.clone(),
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: inputs.base_diffuse_gi,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: filtered_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: inputs.prepass_normal,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_gi_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: composite_pipeline,
                group_count: [gx_full, gy_full, 1],
                push_constants: bytemuck::bytes_of(&comp_pc).to_vec(),
            })],
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
        });

        Ok(SsgiOutputs {
            trace_pass_name: self.config.trace_pass_name.clone(),
            blur_pass_name: self.config.blur_pass_name.clone(),
            composite_pass_name: self.config.composite_pass_name.clone(),
            raw_canvas,
            filtered_canvas,
            output_gi_canvas,
            trace_pipeline,
            blur_pipeline,
            composite_pipeline,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unbound_3d_core::SurfaceShadingFlags;

    #[test]
    fn half_res_vram_budget_at_1080p_stays_under_12_mib() {
        let cfg = SsgiConfig::standard();
        assert_eq!(cfg.half_res_dimensions(1920, 1080), (960, 540));
        let bytes = cfg.vram_budget_bytes(1920, 1080);
        assert_eq!(bytes, 960 * 540 * 8 * 2);
        assert!(bytes <= SSGI_VRAM_BUDGET_MAX_BYTES_1080P);
    }

    #[test]
    fn energy_conserving_blend_stays_within_min_max_envelope() {
        let base = [0.25, 0.30, 0.40];
        let ssgi = [0.85, 0.10, 0.20];
        for step in 0..=10 {
            let w = (step as f32) * 0.1;
            let fused = blend_ssgi_energy_conserving_cpu(base, ssgi, w);
            for c in 0..3 {
                let lo = base[c].min(ssgi[c]) - 1e-6;
                let hi = base[c].max(ssgi[c]) + 1e-6;
                assert!(fused[c] >= lo && fused[c] <= hi);
            }
        }
        let zero_w = blend_ssgi_energy_conserving_cpu(base, ssgi, 0.0);
        assert_eq!(zero_w, base);
        let full_w = blend_ssgi_energy_conserving_cpu(base, ssgi, 1.0);
        for c in 0..3 {
            assert!((full_w[c] - ssgi[c]).abs() < 1e-6);
        }
        let nan_w = blend_ssgi_energy_conserving_cpu(base, ssgi, f32::NAN);
        assert_eq!(nan_w, base);
    }

    #[test]
    fn toon_suppression_respects_surface_shading_flags() {
        assert!(!is_ssgi_toon_suppressed(
            SurfaceShadingFlags::DEFAULT_PBR.bits()
        ));
        assert!(is_ssgi_toon_suppressed(
            SurfaceShadingFlags::DEFAULT_TOON.bits()
        ));
        let no_ibl =
            SurfaceShadingFlags::DEFAULT_PBR.bits() & !PREPASS_SURFACE_FLAG_RECEIVE_IBL_BIT;
        assert!(is_ssgi_toon_suppressed(no_ibl));
    }

    #[test]
    fn ssgi_part_attaches_with_standalone_sh9_without_ddgi() {
        let part = SsgiPart::new(SsgiConfig::standalone_sh9()).expect("valid standalone sh9 cfg");
        let make_desc = |name: &str, format: CanvasFormat| CanvasDesc {
            name: name.to_owned(),
            format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::SAMPLED | CanvasUsage::STORAGE,
        };
        let mut plan = StrategyFramePlan::new(make_desc("final_out", CanvasFormat::Rgba16Float));
        let hiz = plan.add_canvas(make_desc("hiz_depth", CanvasFormat::R32Float));
        let norm = plan.add_canvas(make_desc("prepass_normal", CanvasFormat::Rgba16Float));
        let mv = plan.add_canvas(make_desc("motion_vectors", CanvasFormat::Rg16Float));
        let prev = plan.add_canvas(make_desc("prev_hdr", CanvasFormat::Rgba16Float));
        let sh9 = plan.add_canvas(make_desc("sh9_diffuse_gi", CanvasFormat::Rgba16Float));

        let cam = CameraState::default();
        let params = SsgiFrameParams::from_camera(&cam, 1920, 1080, 5, false, 0);
        let pc = part.build_trace_push_constants(&params, 1920, 1080);
        assert_eq!(pc.view_row2_flags[3] as u32 & SSGI_FLAG_HISTORY_VALID, 0);

        let outputs = part
            .attach(
                &mut plan,
                SsgiInputs {
                    hiz_depth: hiz,
                    prepass_normal: norm,
                    motion_vectors: mv,
                    prev_hdr: prev,
                    prev_hdr_is_history: false,
                    base_diffuse_gi: sh9,
                },
                params,
                1920,
                1080,
            )
            .expect("attach ssgi");

        assert_eq!(outputs.trace_pass_name, "ssgi_trace");
        assert_eq!(outputs.blur_pass_name, "ssgi_bilateral_blur");
        assert_eq!(outputs.composite_pass_name, "ssgi_composite");
        assert_eq!(plan.passes.len(), 3);
    }

    #[test]
    fn ssgi_proj_params_focal_lengths_are_invariant_to_camera_rotation() {
        let part = SsgiPart::new(SsgiConfig::standard()).expect("valid standard ssgi cfg");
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
                projection: unbound_3d_core::CameraProjection::Perspective { fov_y_rad },
                near: 0.1,
                far: 200.0,
            },
            CameraState {
                position: [2.0, 1.0, -3.0],
                target: [3.0, 1.0, -3.0],
                up: [0.0, 1.0, 0.0],
                projection: unbound_3d_core::CameraProjection::Perspective { fov_y_rad },
                near: 0.1,
                far: 200.0,
            },
            CameraState {
                position: [-4.0, 2.5, 1.0],
                target: [-4.0 + pitch_30.cos(), 2.5 + pitch_30.sin(), 1.0],
                up: [0.0, 1.0, 0.0],
                projection: unbound_3d_core::CameraProjection::Perspective { fov_y_rad },
                near: 0.1,
                far: 200.0,
            },
        ];

        let mut baseline_proj_params: Option<[f32; 4]> = None;
        for (idx, cam) in cameras.iter().enumerate() {
            let params = SsgiFrameParams::from_camera(cam, width, height, 6, true, idx as u32);
            let pc = part.build_trace_push_constants(&params, width, height);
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
                (pc.view_row2_flags[3] as u32) & SSGI_FLAG_IS_ORTHO,
                0,
                "perspective camera {idx} must not set SSGI_FLAG_IS_ORTHO"
            );
        }
    }

    #[test]
    fn ssgi_orthographic_camera_sets_is_ortho_flag_and_roundtrips_projection() {
        assert_eq!(core::mem::size_of::<SsgiTracePushConstants>(), 128);
        assert_eq!(core::mem::size_of::<SsgiTracePushConstants>() % 16, 0);

        let part = SsgiPart::new(SsgiConfig::standard()).expect("valid standard ssgi cfg");
        let width = 1920_u32;
        let height = 1080_u32;
        let aspect = viewport_aspect(width as f32, height as f32);
        let half_height = 4.0_f32;
        let half_width = half_height * aspect;
        let near = 0.25_f32;
        let far = 120.0_f32;

        let ortho_cam = CameraState {
            position: [-2.0, 5.0, 8.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            projection: unbound_3d_core::CameraProjection::Orthographic { half_height },
            near,
            far,
        };
        let params = SsgiFrameParams::from_camera(&ortho_cam, width, height, 6, true, 7);
        let pc = part.build_trace_push_constants(&params, width, height);
        let flags = pc.view_row2_flags[3] as u32;
        assert_ne!(flags & SSGI_FLAG_HISTORY_VALID, 0);
        assert_ne!(flags & SSGI_FLAG_IS_ORTHO, 0);
        assert!((pc.proj_params[0] - (1.0 / half_width)).abs() < 1e-6);
        assert!((pc.proj_params[1] - (-1.0 / half_height)).abs() < 1e-6);
        assert!((pc.proj_params[2] - half_width).abs() < 1e-5);
        assert!((pc.proj_params[3] - (-half_height)).abs() < 1e-5);

        let sample_vp = [-1.5_f32, 2.0_f32, -28.0_f32];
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
