//! Style-neutral, configurable Hi-Z conservative min-depth pyramid pass part ([`HiZPyramidPart`]).
//!
//! Designed for zero-modification reuse across:
//! - R4 `#221` Screen-Space Reflections (`is_history = false`, transient per-frame pyramid),
//! - R5 `#252` Near-field SSGI (`is_history = false`, transient per-frame pyramid), and
//! - R5 `#248` Two-Pass Hi-Z Occlusion Culling (`is_history = false` for pass-1 mid-pyramid,
//!   `is_history = true` for pass-2 final pyramid consumed as `prev_hiz` on the next frame).
//!
//! Uses Reverse-Z (`near = 1.0, far = 0.0`) conservative `min` reduction with odd-dimension
//! 3-tap border sampling (up to 9 taps at an odd-by-odd corner) so every coarse texel strictly
//! lower-bounds all covered mip-0 depth texels with zero missed pixels.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    ComputePipelineDesc, DispatchComputeCommand, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, RenderError, RenderResult, ShaderBindingDesc,
    ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle,
    ShaderReflectionDesc, ShaderStage, StrategyFramePlan,
};

use crate::passes::hiz_pyramid_spv::{HIZ_COPY_MIP0_SPV, HIZ_DOWNSAMPLE_SPV};

/// Workgroup size `[x, y, z]` used by both mip-0 copy and mip downsample compute dispatches.
pub const HIZ_WORKGROUP_SIZE: [u32; 3] = [8, 8, 1];

/// 24-byte push constants shared by mip-0 copy and per-mip downsample dispatches.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
struct HiZPushConstants {
    prev_width: u32,
    prev_height: u32,
    dst_width: u32,
    dst_height: u32,
    src_mip: u32,
    dst_mip: u32,
}

/// Explicit configuration for [`HiZPyramidPart`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HiZPyramidConfig {
    /// Whether the Hi-Z pyramid pass is enabled; when `false`, no canvas or pass is added.
    pub enabled: bool,
    /// Input Reverse-Z depth canvas name (default `"prepass_depth"`).
    pub source_depth_canvas: String,
    /// Output `R32Float` Hi-Z pyramid canvas name (default `"hiz_depth"`).
    pub target_hiz_canvas: String,
    /// `false` allocates `CanvasLifetime::Transient`; `true` allocates `CanvasLifetime::History`
    /// so the next frame can read `prev_hiz` (used by R5 `#248` two-pass occlusion culling).
    pub is_history: bool,
    /// Pass name prefix (default `"hiz_pyramid"`), allowing multiple instances in one frame.
    pub pass_name_prefix: String,
    /// Requested mip count; `0` expands automatically to the full pyramid
    /// `floor(log2(max(width, height))) + 1`.
    pub mip_levels: u32,
    /// Keep the pass alive even if no downstream pass consumes `target_hiz_canvas`.
    pub side_effect: bool,
    /// Allow intermediate capture of `target_hiz_canvas`.
    pub capture_output: bool,
}

impl Default for HiZPyramidConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl HiZPyramidConfig {
    /// Construct the default transient full-pyramid configuration (`prepass_depth` -> `hiz_depth`).
    #[must_use]
    pub fn standard() -> Self {
        Self {
            enabled: true,
            source_depth_canvas: "prepass_depth".to_owned(),
            target_hiz_canvas: "hiz_depth".to_owned(),
            is_history: false,
            pass_name_prefix: "hiz_pyramid".to_owned(),
            mip_levels: 0,
            side_effect: false,
            capture_output: true,
        }
    }

    /// Validate configuration invariants before constructing [`HiZPyramidPart`].
    pub fn validate(&self) -> RenderResult<()> {
        if self.source_depth_canvas.is_empty() || self.target_hiz_canvas.is_empty() {
            return Err(RenderError::InvalidInput(
                "hiz pyramid canvas names must not be empty".to_owned(),
            ));
        }
        if self.source_depth_canvas == self.target_hiz_canvas {
            return Err(RenderError::InvalidInput(
                "hiz source_depth_canvas and target_hiz_canvas must be distinct".to_owned(),
            ));
        }
        if self.pass_name_prefix.is_empty() {
            return Err(RenderError::InvalidInput(
                "hiz pass_name_prefix must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Handles and resolved mip chain metadata returned by [`HiZPyramidPart::attach`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HiZPyramidOutputs {
    /// Name of the injected Hi-Z compute pass.
    pub pass_name: String,
    /// Handle of the `R32Float` Hi-Z pyramid canvas.
    pub hiz_canvas: CanvasId,
    /// Resolved physical mip level count (`>= 1`).
    pub mip_levels: u32,
    /// Pixel extents `(width, height)` for each mip level `0..mip_levels`.
    pub mip_extents: Vec<(u32, u32)>,
    /// Compute PSO handle for mip-0 depth copy.
    pub copy_pipeline: ShaderPipelineHandle,
    /// Compute PSO handle for mip `k - 1 -> k` min-depth downsample (`None` when `mip_levels == 1`).
    pub downsample_pipeline: Option<ShaderPipelineHandle>,
}

/// Compute the full mip pyramid count `floor(log2(max(width, height))) + 1` (minimum 1).
#[inline]
#[must_use]
pub const fn compute_hiz_full_mip_levels(width: u32, height: u32) -> u32 {
    let max_dim = if width >= height { width } else { height };
    let safe_dim = if max_dim == 0 { 1 } else { max_dim };
    u32::BITS - safe_dim.leading_zeros()
}

/// Resolve the effective mip level count and per-mip `(width, height)` extents.
#[must_use]
pub fn compute_hiz_mip_extents(
    base_width: u32,
    base_height: u32,
    requested_mip_levels: u32,
) -> Vec<(u32, u32)> {
    let safe_w = base_width.max(1);
    let safe_h = base_height.max(1);
    let full = compute_hiz_full_mip_levels(safe_w, safe_h);
    let count = if requested_mip_levels == 0 || requested_mip_levels > full {
        full
    } else {
        requested_mip_levels
    };
    let mut extents = Vec::with_capacity(count as usize);
    let mut w = safe_w;
    let mut h = safe_h;
    for _ in 0..count {
        extents.push((w, h));
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    extents
}

/// Pure CPU reference implementation of one Reverse-Z conservative min-depth downsample step.
///
/// Mirrors `hiz_downsample.comp.slang` bit-for-bit, including odd-dimension 3-tap borders.
#[must_use]
pub fn downsample_hiz_min_cpu(
    src: &[f32],
    prev_width: u32,
    prev_height: u32,
) -> (u32, u32, Vec<f32>) {
    let dst_w = (prev_width / 2).max(1);
    let dst_h = (prev_height / 2).max(1);
    let max_x = prev_width.saturating_sub(1);
    let max_y = prev_height.saturating_sub(1);
    let fetch = |x: u32, y: u32| -> f32 {
        let cx = x.min(max_x) as usize;
        let cy = y.min(max_y) as usize;
        let v = src[cy * (prev_width as usize) + cx];
        if v.is_finite() { v } else { 0.0 }
    };

    let mut dst = vec![0.0_f32; (dst_w * dst_h) as usize];
    for y in 0..dst_h {
        let py = y * 2;
        let extra_y = (prev_height & 1) == 1 && y == dst_h - 1 && py + 2 <= max_y;
        for x in 0..dst_w {
            let px = x * 2;
            let extra_x = (prev_width & 1) == 1 && x == dst_w - 1 && px + 2 <= max_x;
            let mut d = fetch(px, py)
                .min(fetch(px + 1, py))
                .min(fetch(px, py + 1).min(fetch(px + 1, py + 1)));
            if extra_x {
                d = d.min(fetch(px + 2, py).min(fetch(px + 2, py + 1)));
            }
            if extra_y {
                d = d.min(fetch(px, py + 2).min(fetch(px + 1, py + 2)));
            }
            if extra_x && extra_y {
                d = d.min(fetch(px + 2, py + 2));
            }
            dst[(y * dst_w + x) as usize] = d;
        }
    }
    (dst_w, dst_h, dst)
}

/// Pluggable Hi-Z conservative min-depth pyramid pass part.
#[derive(Debug, Clone)]
pub struct HiZPyramidPart {
    config: HiZPyramidConfig,
}

impl HiZPyramidPart {
    /// Validate configuration and construct a [`HiZPyramidPart`].
    pub fn new(config: HiZPyramidConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Return a read-only reference to the active configuration.
    #[must_use]
    pub const fn config(&self) -> &HiZPyramidConfig {
        &self.config
    }

    /// Attach the Hi-Z pyramid canvas and compute pass to `plan`.
    ///
    /// When `config.enabled == false`, returns `Ok(None)` without registering any canvas
    /// (preventing unconditional `History` canvas allocation).
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        source_depth: CanvasId,
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<Option<HiZPyramidOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        if !source_depth.is_valid() {
            return Err(RenderError::InvalidInput(
                "hiz pyramid requires a valid source_depth CanvasId".to_owned(),
            ));
        }
        if viewport_width == 0 || viewport_height == 0 {
            return Err(RenderError::InvalidInput(format!(
                "hiz pyramid viewport must be non-zero, got {viewport_width}x{viewport_height}"
            )));
        }

        let mip_extents =
            compute_hiz_mip_extents(viewport_width, viewport_height, self.config.mip_levels);
        let resolved_mips = mip_extents.len() as u32;

        let lifetime = if self.config.is_history {
            CanvasLifetime::History
        } else {
            CanvasLifetime::Transient
        };

        let hiz_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.target_hiz_canvas.clone(),
            format: CanvasFormat::R32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: self.config.mip_levels,
            lifetime,
            usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let push_size = core::mem::size_of::<HiZPushConstants>() as u32;
        let copy_pipeline = plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "main".to_owned(),
                spirv_words: HIZ_COPY_MIP0_SPV.to_vec(),
                source_label: "pluggable_hiz_copy_mip0.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: HIZ_WORKGROUP_SIZE,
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
                            kind: ShaderBindingKind::StorageImage,
                            count: 1,
                            stage_mask: 0b100,
                        },
                    ],
                },
            },
            push_constant_size: push_size,
            workgroup_size: HIZ_WORKGROUP_SIZE,
        }));

        let downsample_pipeline = if resolved_mips > 1 {
            Some(
                plan.add_pipeline(ShaderPipelineDesc::compute(ComputePipelineDesc {
                    compute_shader: ShaderModuleDesc {
                        stage: ShaderStage::Compute,
                        entry_point: "main".to_owned(),
                        spirv_words: HIZ_DOWNSAMPLE_SPV.to_vec(),
                        source_label: "pluggable_hiz_downsample.comp".to_owned(),
                        reflection: ShaderReflectionDesc {
                            push_constant_size: push_size,
                            workgroup_size: HIZ_WORKGROUP_SIZE,
                            bindings: vec![
                                ShaderBindingDesc {
                                    set: 0,
                                    binding: 0,
                                    kind: ShaderBindingKind::StorageImage,
                                    count: 1,
                                    stage_mask: 0b100,
                                },
                                ShaderBindingDesc {
                                    set: 0,
                                    binding: 1,
                                    kind: ShaderBindingKind::StorageImage,
                                    count: 1,
                                    stage_mask: 0b100,
                                },
                            ],
                        },
                    },
                    push_constant_size: push_size,
                    workgroup_size: HIZ_WORKGROUP_SIZE,
                })),
            )
        } else {
            None
        };

        let (mip0_w, mip0_h) = mip_extents[0];
        let copy_pc = HiZPushConstants {
            prev_width: viewport_width,
            prev_height: viewport_height,
            dst_width: mip0_w,
            dst_height: mip0_h,
            src_mip: 0,
            dst_mip: 0,
        };
        let copy_pass_name = if resolved_mips > 1 {
            format!("{}_mip0", self.config.pass_name_prefix)
        } else {
            self.config.pass_name_prefix.clone()
        };
        plan.add_pass(PassDesc {
            name: copy_pass_name,
            kind: PassKind::Compute,
            accesses: vec![
                PassResourceBinding {
                    canvas: source_depth,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: hiz_canvas,
                    access: PassResourceAccess::StorageWrite,
                },
            ],
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                pipeline: copy_pipeline,
                push_constants: bytemuck::bytes_of(&copy_pc).to_vec(),
                group_count: [
                    mip0_w.div_ceil(HIZ_WORKGROUP_SIZE[0]),
                    mip0_h.div_ceil(HIZ_WORKGROUP_SIZE[1]),
                    1,
                ],
            })],
        });

        let pass_name = self.config.pass_name_prefix.clone();
        if let Some(ds_pso) = downsample_pipeline {
            let mut ds_commands = Vec::with_capacity(mip_extents.len().saturating_sub(1));
            for mip_idx in 1..mip_extents.len() {
                let (prev_w, prev_h) = mip_extents[mip_idx - 1];
                let (dst_w, dst_h) = mip_extents[mip_idx];
                let pc = HiZPushConstants {
                    prev_width: prev_w,
                    prev_height: prev_h,
                    dst_width: dst_w,
                    dst_height: dst_h,
                    src_mip: (mip_idx - 1) as u32,
                    dst_mip: mip_idx as u32,
                };
                ds_commands.push(PassCommand::DispatchCompute(DispatchComputeCommand {
                    pipeline: ds_pso,
                    push_constants: bytemuck::bytes_of(&pc).to_vec(),
                    group_count: [
                        dst_w.div_ceil(HIZ_WORKGROUP_SIZE[0]),
                        dst_h.div_ceil(HIZ_WORKGROUP_SIZE[1]),
                        1,
                    ],
                }));
            }
            plan.add_pass(PassDesc {
                name: pass_name.clone(),
                kind: PassKind::Compute,
                accesses: vec![PassResourceBinding {
                    canvas: hiz_canvas,
                    access: PassResourceAccess::StorageReadWrite,
                }],
                color_attachments: Vec::new(),
                depth_stencil_attachment: None,
                side_effect: self.config.side_effect,
                capture_output: self.config.capture_output,
                commands: ds_commands,
            });
        }

        Ok(Some(HiZPyramidOutputs {
            pass_name,
            hiz_canvas,
            mip_levels: resolved_mips,
            mip_extents,
            copy_pipeline,
            downsample_pipeline,
        }))
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        StrategyFramePlan,
    };

    use super::{
        HiZPyramidConfig, HiZPyramidPart, compute_hiz_full_mip_levels, compute_hiz_mip_extents,
        downsample_hiz_min_cpu,
    };

    #[test]
    fn hiz_320x180_full_mip_chain_has_nine_exact_levels() {
        assert_eq!(compute_hiz_full_mip_levels(320, 180), 9);
        let extents = compute_hiz_mip_extents(320, 180, 0);
        assert_eq!(
            extents,
            vec![
                (320, 180),
                (160, 90),
                (80, 45),
                (40, 22),
                (20, 11),
                (10, 5),
                (5, 2),
                (2, 1),
                (1, 1),
            ]
        );
    }

    #[test]
    fn hiz_odd_dimension_cpu_downsample_captures_border_minimum() {
        // 5x5 grid with a single minimum value in the bottom-right odd border corner (4, 4).
        let mut src = vec![0.8_f32; 25];
        src[4 * 5 + 4] = 0.05;
        let (dw, dh, dst) = downsample_hiz_min_cpu(&src, 5, 5);
        assert_eq!((dw, dh), (2, 2));
        assert!((dst[0] - 0.8).abs() < 1e-6);
        assert!((dst[3] - 0.05).abs() < 1e-6);
    }

    #[test]
    fn hiz_disabled_skips_canvas_and_pass_allocation() {
        let mut cfg = HiZPyramidConfig::standard();
        cfg.enabled = false;
        cfg.is_history = true;
        let part = HiZPyramidPart::new(cfg).expect("valid disabled config");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let depth = plan.add_canvas(CanvasDesc {
            name: "prepass_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let canvas_count_before = plan.canvases.len();
        let out = part
            .attach(&mut plan, depth, 320, 180)
            .expect("attach disabled hiz");
        assert!(out.is_none());
        assert_eq!(plan.canvases.len(), canvas_count_before);
        assert!(plan.passes.is_empty());
    }
}
