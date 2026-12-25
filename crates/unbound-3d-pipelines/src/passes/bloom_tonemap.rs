//! 通用可插拔 Bloom + ACES Filmic Tonemap 后处理零件（[`BloomTonemapPart`]）。
//!
//! 支持两种按需组合模式：
//! - `bloom_enabled = true`：自动挂载半分辨率亮部提取（`post_bloom_extract`）-> 9-tap 高斯模糊（`post_bloom_blur`）
//!   -> Bloom 叠加 + ACES Filmic 色调映射与可选 `linear_to_srgb` 编码（`post_tonemap`）；
//! - `bloom_enabled = false`：仅挂载单 Pass ACES Filmic 色调映射与可选 `linear_to_srgb` 编码（零冗余瞬态画布）。
//!
//! 最终输出满足 ADR-0001 / ADR-0003 的 `SrgbEncodedUnorm8` 宿主合成契约。

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, DepthState, DrawCommand, DrawPrimitive, GraphicsPipelineDesc,
    LoadOp, PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode,
    PrimitiveTopology, RenderError, RenderResult, ShaderBindingDesc, ShaderBindingKind,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage,
    StencilState, StoreOp, StrategyFramePlan, VertexInputLayout,
};

use crate::passes::shaders_spv::{
    BLOOM_BLUR_FRAG_SPV, BLOOM_EXTRACT_FRAG_SPV, FULLSCREEN_UV_VERT_SPV,
    TONEMAP_COMPOSITE_FRAG_SPV, TONEMAP_ONLY_FRAG_SPV,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct BloomExtractPushConstants {
    threshold: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct BloomBlurPushConstants {
    texel_size: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct TonemapPushConstants {
    exposure: f32,
    bloom_intensity: f32,
    apply_srgb: f32,
    has_bloom: f32,
}

/// [`BloomTonemapPart`] 的显式配置参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BloomTonemapConfig {
    /// 是否启用半分辨率 Bloom（亮部提取 + 模糊）；为 `false` 时仅执行 Tonemap。
    pub bloom_enabled: bool,
    /// 亮部提取亮度阈值（必须 `>= 0.0`）。
    pub bloom_threshold: f32,
    /// Bloom 叠加权重（必须 `>= 0.0`）。
    pub bloom_intensity: f32,
    /// 曝光缩放系数（必须 `> 0.0`）。
    pub exposure: f32,
    /// 是否执行 `linear_to_srgb` 编码（输出至 `Rgba8Unorm` 满足 `SrgbEncodedUnorm8` 契约时为 `true`）。
    pub apply_srgb_encoding: bool,
    /// 亮部提取 Pass 名称。
    pub bloom_extract_pass_name: String,
    /// 模糊 Pass 名称。
    pub bloom_blur_pass_name: String,
    /// 最终色调映射 Pass 名称。
    pub tonemap_pass_name: String,
    /// 亮部中间画布名称。
    pub bloom_bright_canvas_name: String,
    /// 模糊中间画布名称。
    pub bloom_blurred_canvas_name: String,
    /// 是否标记最终 Tonemap Pass 具有外部输出副作用（避免被死 Pass 剔除）。
    pub side_effect: bool,
    /// 是否允许中间与最终 Pass 离屏抓帧导出。
    pub capture_output: bool,
}

impl BloomTonemapConfig {
    /// 构造标准开启 Bloom 的后处理配置（满足 `SrgbEncodedUnorm8` 出口契约）。
    #[must_use]
    pub fn with_bloom(threshold: f32, intensity: f32, exposure: f32) -> Self {
        Self {
            bloom_enabled: true,
            bloom_threshold: threshold,
            bloom_intensity: intensity,
            exposure,
            apply_srgb_encoding: true,
            bloom_extract_pass_name: "post_bloom_extract".to_owned(),
            bloom_blur_pass_name: "post_bloom_blur".to_owned(),
            tonemap_pass_name: "post_tonemap".to_owned(),
            bloom_bright_canvas_name: "post_bloom_bright".to_owned(),
            bloom_blurred_canvas_name: "post_bloom_blurred".to_owned(),
            side_effect: true,
            capture_output: true,
        }
    }

    /// 构造仅执行 ACES Filmic Tonemap（关闭 Bloom）的轻量配置。
    #[must_use]
    pub fn tonemap_only(exposure: f32) -> Self {
        let mut cfg = Self::with_bloom(1.0, 0.0, exposure);
        cfg.bloom_enabled = false;
        cfg
    }

    /// 校验配置合法性（Fail-Fast 拦截负数阈值/强度、非正曝光与空名称）。
    pub fn validate(&self) -> RenderResult<()> {
        if self.tonemap_pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "tonemap_pass_name must not be empty".to_owned(),
            ));
        }
        if self.bloom_enabled
            && (self.bloom_extract_pass_name.is_empty()
                || self.bloom_blur_pass_name.is_empty()
                || self.bloom_bright_canvas_name.is_empty()
                || self.bloom_blurred_canvas_name.is_empty())
        {
            return Err(RenderError::InvalidInput(
                "bloom pass and canvas names must not be empty when bloom_enabled is true"
                    .to_owned(),
            ));
        }
        if !self.bloom_threshold.is_finite() || self.bloom_threshold < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "bloom_threshold ({}) must be finite and >= 0.0",
                self.bloom_threshold
            )));
        }
        if !self.bloom_intensity.is_finite() || self.bloom_intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "bloom_intensity ({}) must be finite and >= 0.0",
                self.bloom_intensity
            )));
        }
        if !self.exposure.is_finite() || self.exposure <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "exposure ({}) must be finite and > 0.0",
                self.exposure
            )));
        }
        Ok(())
    }
}

/// [`BloomTonemapPart::attach`] 挂载后向调用方策略返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BloomTonemapOutputs {
    /// 若开启 Bloom，则为半分辨率亮部提取画布句柄。
    pub bloom_bright_canvas: Option<CanvasId>,
    /// 若开启 Bloom，则为半分辨率高斯模糊画布句柄。
    pub bloom_blurred_canvas: Option<CanvasId>,
    /// 按执行顺序注入的 Pass 名称列表。
    pub pass_names: Vec<String>,
    /// 最终 Tonemap PSO 句柄。
    pub tonemap_pipeline: ShaderPipelineHandle,
}

/// 可插拔 Bloom + ACES Filmic Tonemap 后处理零件。
#[derive(Debug, Clone)]
pub struct BloomTonemapPart {
    config: BloomTonemapConfig,
}

impl BloomTonemapPart {
    /// 校验配置并创建 Bloom/Tonemap 后处理零件实例。
    pub fn new(config: BloomTonemapConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前配置只读引用。
    #[must_use]
    pub const fn config(&self) -> &BloomTonemapConfig {
        &self.config
    }

    /// 向调用方的 [`StrategyFramePlan`] 注入 Bloom（可选）与 Tonemap 后处理 Pass。
    ///
    /// - `hdr_input_canvas`：上游 HDR 颜色画布句柄（需包含 `CanvasUsage::SAMPLED`）；
    /// - `output_canvas`：最终输出颜色画布句柄（通常为 `plan.output_canvas`，需包含 `CanvasUsage::COLOR_ATTACHMENT`）；
    /// - `viewport_width` / `viewport_height`：当前视口像素尺寸（用于计算半分辨率模糊纹素步长）。
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        hdr_input_canvas: CanvasId,
        output_canvas: CanvasId,
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<BloomTonemapOutputs> {
        let output_format = plan
            .canvases
            .get(output_canvas.raw() as usize)
            .map(|c| c.format)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "bloom/tonemap output_canvas {} out of bounds",
                    output_canvas.raw()
                ))
            })?;
        if plan.canvases.get(hdr_input_canvas.raw() as usize).is_none() {
            return Err(RenderError::InvalidInput(format!(
                "bloom/tonemap hdr_input_canvas {} out of bounds",
                hdr_input_canvas.raw()
            )));
        }

        let mut pass_names = Vec::new();
        let mut bloom_bright_canvas = None;
        let mut bloom_blurred_canvas = None;

        if self.config.bloom_enabled {
            let bright_id = plan.add_canvas(CanvasDesc {
                name: self.config.bloom_bright_canvas_name.clone(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::HALF_VIEWPORT,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT
                    | CanvasUsage::SAMPLED
                    | CanvasUsage::TRANSFER_SRC,
            });
            let blurred_id = plan.add_canvas(CanvasDesc {
                name: self.config.bloom_blurred_canvas_name.clone(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::HALF_VIEWPORT,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT
                    | CanvasUsage::SAMPLED
                    | CanvasUsage::TRANSFER_SRC,
            });

            // Pass 1: 半分辨率亮部提取。
            let extract_push_size = core::mem::size_of::<BloomExtractPushConstants>() as u32;
            let extract_pso = plan.add_pipeline(build_fullscreen_post_pipeline(
                BLOOM_EXTRACT_FRAG_SPV,
                "pluggable_bloom_extract.frag",
                CanvasFormat::Rgba16Float,
                extract_push_size,
                single_sampled_bindings(),
            ));
            let extract_pc = BloomExtractPushConstants {
                threshold: self.config.bloom_threshold,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            };
            plan.add_pass(PassDesc {
                name: self.config.bloom_extract_pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: hdr_input_canvas,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: bright_id,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: bright_id,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: extract_pso,
                    push_constants: bytemuck::bytes_of(&extract_pc).to_vec(),
                    primitive: DrawPrimitive::FullscreenTriangle,
                })],
            });
            pass_names.push(self.config.bloom_extract_pass_name.clone());

            // Pass 2: 半分辨率 9-tap 高斯模糊。
            let (half_w, half_h) =
                CanvasExtent::HALF_VIEWPORT.resolve(viewport_width.max(1), viewport_height.max(1));
            let blur_push_size = core::mem::size_of::<BloomBlurPushConstants>() as u32;
            let blur_pso = plan.add_pipeline(build_fullscreen_post_pipeline(
                BLOOM_BLUR_FRAG_SPV,
                "pluggable_bloom_blur.frag",
                CanvasFormat::Rgba16Float,
                blur_push_size,
                single_sampled_bindings(),
            ));
            let blur_pc = BloomBlurPushConstants {
                texel_size: [1.0 / (half_w as f32), 1.0 / (half_h as f32)],
                _pad: [0.0, 0.0],
            };
            plan.add_pass(PassDesc {
                name: self.config.bloom_blur_pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: bright_id,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: blurred_id,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: blurred_id,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: blur_pso,
                    push_constants: bytemuck::bytes_of(&blur_pc).to_vec(),
                    primitive: DrawPrimitive::FullscreenTriangle,
                })],
            });
            pass_names.push(self.config.bloom_blur_pass_name.clone());

            bloom_bright_canvas = Some(bright_id);
            bloom_blurred_canvas = Some(blurred_id);
        }

        // Pass 3 (或独立单 Pass): ACES Filmic Tonemap (+ 可选 Bloom 合成 + 可选 sRGB 编码)。
        let tonemap_push_size = core::mem::size_of::<TonemapPushConstants>() as u32;
        let (tonemap_pso, tonemap_accesses) = if let Some(blurred_id) = bloom_blurred_canvas {
            let pso = plan.add_pipeline(build_fullscreen_post_pipeline(
                TONEMAP_COMPOSITE_FRAG_SPV,
                "pluggable_tonemap_composite.frag",
                output_format,
                tonemap_push_size,
                dual_sampled_bindings(),
            ));
            let accesses = vec![
                PassResourceBinding {
                    canvas: hdr_input_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: blurred_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ];
            (pso, accesses)
        } else {
            let pso = plan.add_pipeline(build_fullscreen_post_pipeline(
                TONEMAP_ONLY_FRAG_SPV,
                "pluggable_tonemap_only.frag",
                output_format,
                tonemap_push_size,
                single_sampled_bindings(),
            ));
            let accesses = vec![
                PassResourceBinding {
                    canvas: hdr_input_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ];
            (pso, accesses)
        };

        let tonemap_pc = TonemapPushConstants {
            exposure: self.config.exposure,
            bloom_intensity: self.config.bloom_intensity,
            apply_srgb: if self.config.apply_srgb_encoding {
                1.0
            } else {
                0.0
            },
            has_bloom: if self.config.bloom_enabled { 1.0 } else { 0.0 },
        };

        plan.add_pass(PassDesc {
            name: self.config.tonemap_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: tonemap_accesses,
            color_attachments: vec![ColorAttachmentDesc {
                canvas: output_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: tonemap_pso,
                push_constants: bytemuck::bytes_of(&tonemap_pc).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });
        pass_names.push(self.config.tonemap_pass_name.clone());

        Ok(BloomTonemapOutputs {
            bloom_bright_canvas,
            bloom_blurred_canvas,
            pass_names,
            tonemap_pipeline: tonemap_pso,
        })
    }
}

fn single_sampled_bindings() -> Vec<ShaderBindingDesc> {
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
            kind: ShaderBindingKind::Sampler,
            count: 1,
            stage_mask: 0b010,
        },
    ]
}

fn dual_sampled_bindings() -> Vec<ShaderBindingDesc> {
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
}

fn build_fullscreen_post_pipeline(
    frag_spv: &[u32],
    frag_label: &str,
    color_format: CanvasFormat,
    push_constant_size: u32,
    bindings: Vec<ShaderBindingDesc>,
) -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: FULLSCREEN_UV_VERT_SPV.to_vec(),
            source_label: "pluggable_fullscreen_uv.vert".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: frag_spv.to_vec(),
            source_label: frag_label.to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size,
                workgroup_size: [0, 0, 0],
                bindings,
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
        color_formats: vec![color_format],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size,
    })
}

#[cfg(test)]
mod tests {
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        StrategyFramePlan,
    };

    use super::{BloomTonemapConfig, BloomTonemapPart};

    #[test]
    fn bloom_tonemap_attaches_three_passes_with_bloom_and_one_pass_without_bloom() {
        assert!(BloomTonemapPart::new(BloomTonemapConfig::with_bloom(-0.1, 0.5, 1.0)).is_err());
        assert!(BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(0.0)).is_err());

        let base_plan = || {
            let mut plan = StrategyFramePlan::new(CanvasDesc {
                name: "output_color".to_owned(),
                format: CanvasFormat::Rgba8Unorm,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
            });
            let hdr = plan.add_canvas(CanvasDesc {
                name: "scene_hdr".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            });
            (plan, hdr)
        };

        let (mut plan_with_bloom, hdr_a) = base_plan();
        let out_canvas_a = plan_with_bloom.output_canvas;
        let part_bloom =
            BloomTonemapPart::new(BloomTonemapConfig::with_bloom(1.0, 0.4, 1.0)).expect("bloom");
        let out_a = part_bloom
            .attach(&mut plan_with_bloom, hdr_a, out_canvas_a, 128, 128)
            .expect("attach bloom+tonemap");
        assert_eq!(out_a.pass_names.len(), 3);
        assert!(out_a.bloom_bright_canvas.is_some());
        assert!(out_a.bloom_blurred_canvas.is_some());
        assert!(plan_with_bloom.validate().is_ok());

        let (mut plan_only, hdr_b) = base_plan();
        let out_canvas_b = plan_only.output_canvas;
        let part_only =
            BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0)).expect("tonemap only");
        let out_b = part_only
            .attach(&mut plan_only, hdr_b, out_canvas_b, 128, 128)
            .expect("attach tonemap only");
        assert_eq!(out_b.pass_names.len(), 1);
        assert!(out_b.bloom_bright_canvas.is_none());
        assert!(out_b.bloom_blurred_canvas.is_none());
        assert!(plan_only.validate().is_ok());
    }
}
