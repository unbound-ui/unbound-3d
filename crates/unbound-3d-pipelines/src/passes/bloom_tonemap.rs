//! 通用可插拔 HDR Bloom 降升采样链 + ACES Filmic Tonemap 后处理零件（[`BloomTonemapPart`]）。
//!
//! 支持两种按需组合模式：
//! - `bloom_enabled = true`：
//!   1. 半分辨率软膝亮部提取（`post_bloom_extract` -> `post_bloom_bright`）；
//!   2. 当有效降采样级数 `>= 2` 时，依次构建 13-tap 降采样金字塔（`post_bloom_extract_downsample_1..`）
//!      与 9-tap 3x3 Tent 升采样能量融合链（末级升采样固定命名为 `bloom_blur_pass_name`，写入
//!      `bloom_blurred_canvas_name`）；当有效级数 `== 1` 时，直接执行半分辨率 9-tap 模糊；
//!   3. Bloom 能量叠加 + 曝光缩放 + ACES Filmic 色调映射与可选 `linear_to_srgb` 编码（`post_tonemap`）；
//! - `bloom_enabled = false`：跳过所有 Bloom 瞬态画布与模糊 Pass，仅挂载单 Pass ACES Filmic 色调映射，
//!   输出与直通 Tonemap 逐像素一致（零画质偏移）。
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
    BLOOM_BLUR_FRAG_SPV, BLOOM_DOWNSAMPLE_FRAG_SPV, BLOOM_EXTRACT_FRAG_SPV,
    BLOOM_UPSAMPLE_FRAG_SPV, FULLSCREEN_UV_VERT_SPV, TONEMAP_COMPOSITE_FRAG_SPV,
    TONEMAP_ONLY_FRAG_SPV,
};

/// Bloom 降升采样金字塔允许的最大级数上限。
pub const MAX_BLOOM_MIP_LEVELS: u32 = 8;

/// 默认软膝（Soft Knee）过渡带宽。
pub const DEFAULT_BLOOM_KNEE: f32 = 0.5;

/// 默认 Bloom 金字塔降采样级数（半分辨率起算，共 4 级：1/2、1/4、1/8、1/16）。
pub const DEFAULT_BLOOM_MIP_LEVELS: u32 = 4;

/// 升采样阶段 3x3 Tent 滤波器默认采样半径（单位：源 Mip 纹素）。
const DEFAULT_UPSAMPLE_FILTER_RADIUS: f32 = 1.0;

/// 升采样阶段能量守恒混合权重（`0.5` 保证均匀亮面在任意 Mip 级数下不发生能量膨胀）。
const DEFAULT_UPSAMPLE_BLEND_WEIGHT: f32 = 0.5;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct BloomExtractPushConstants {
    threshold: f32,
    knee: f32,
    texel_size: [f32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct BloomDownsamplePushConstants {
    texel_size: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct BloomUpsamplePushConstants {
    texel_size: [f32; 2],
    filter_radius: f32,
    blend_weight: f32,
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
    /// 是否启用 HDR Bloom 降升采样链；为 `false` 时仅执行单 Pass Tonemap。
    pub bloom_enabled: bool,
    /// 亮部提取亮度阈值（必须为有限数且 `>= 0.0`）。
    pub bloom_threshold: f32,
    /// 亮部提取软膝（Soft Knee）过渡带宽（必须为有限数且 `>= 0.0`；`0.0` 表示硬阈值）。
    pub bloom_knee: f32,
    /// Bloom 叠加权重（必须为有限数且 `>= 0.0`）。
    pub bloom_intensity: f32,
    /// Bloom 金字塔级数（必须位于 `1..=MAX_BLOOM_MIP_LEVELS`；半分辨率为第 0 级）。
    pub mip_levels: u32,
    /// 曝光缩放系数（必须为有限数且 `> 0.0`）。
    pub exposure: f32,
    /// 是否执行 `linear_to_srgb` 编码（输出至 `Rgba8Unorm` 满足 `SrgbEncodedUnorm8` 契约时为 `true`）。
    pub apply_srgb_encoding: bool,
    /// 亮部提取 Pass 名称（降采样链前缀亦基于此名称派生）。
    pub bloom_extract_pass_name: String,
    /// 末级 Bloom 融合/模糊 Pass 名称（中间升采样 Pass 前缀亦基于此名称派生）。
    pub bloom_blur_pass_name: String,
    /// 最终色调映射 Pass 名称。
    pub tonemap_pass_name: String,
    /// 亮部提取画布名称（金字塔第 0 级，半分辨率）。
    pub bloom_bright_canvas_name: String,
    /// 末级 Bloom 输出画布名称（供 Tonemap 采样合成，半分辨率）。
    pub bloom_blurred_canvas_name: String,
    /// 是否标记最终 Tonemap Pass 具有外部输出副作用（避免被死 Pass 剔除）。
    pub side_effect: bool,
    /// 是否允许中间与最终 Pass 离屏抓帧导出。
    pub capture_output: bool,
}

impl BloomTonemapConfig {
    /// 构造标准开启多级 Bloom 的后处理配置（满足 `SrgbEncodedUnorm8` 出口契约）。
    #[must_use]
    pub fn with_bloom(threshold: f32, intensity: f32, exposure: f32) -> Self {
        Self::with_bloom_pyramid(
            threshold,
            DEFAULT_BLOOM_KNEE,
            intensity,
            DEFAULT_BLOOM_MIP_LEVELS,
            exposure,
        )
    }

    /// 构造可显式指定软膝宽度与降升采样级数的 Bloom + ACES Filmic Tonemap 配置。
    #[must_use]
    pub fn with_bloom_pyramid(
        threshold: f32,
        knee: f32,
        intensity: f32,
        mip_levels: u32,
        exposure: f32,
    ) -> Self {
        Self {
            bloom_enabled: true,
            bloom_threshold: threshold,
            bloom_knee: knee,
            bloom_intensity: intensity,
            mip_levels,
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

    /// 校验配置合法性（Fail-Fast 拦截负数阈值/软膝/强度、非法级数、非正曝光与空名称）。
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
        if !self.bloom_knee.is_finite() || self.bloom_knee < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "bloom_knee ({}) must be finite and >= 0.0",
                self.bloom_knee
            )));
        }
        if !self.bloom_intensity.is_finite() || self.bloom_intensity < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "bloom_intensity ({}) must be finite and >= 0.0",
                self.bloom_intensity
            )));
        }
        if self.mip_levels == 0 || self.mip_levels > MAX_BLOOM_MIP_LEVELS {
            return Err(RenderError::InvalidInput(format!(
                "mip_levels ({}) must be within 1..={MAX_BLOOM_MIP_LEVELS}",
                self.mip_levels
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
    /// 若开启 Bloom，则为半分辨率亮部提取画布句柄（金字塔第 0 级）。
    pub bloom_bright_canvas: Option<CanvasId>,
    /// 若开启 Bloom，则为末级 Bloom 模糊/升采样输出画布句柄（半分辨率）。
    pub bloom_blurred_canvas: Option<CanvasId>,
    /// 降采样金字塔各级画布句柄（含第 0 级 `bloom_bright_canvas`；关闭 Bloom 时为空）。
    pub downsample_mip_canvases: Vec<CanvasId>,
    /// 升采样融合链各级画布句柄（末项等于 `bloom_blurred_canvas`；关闭 Bloom 时为空）。
    pub upsample_mip_canvases: Vec<CanvasId>,
    /// 按执行顺序注入的 Pass 名称列表。
    pub pass_names: Vec<String>,
    /// 最终 Tonemap PSO 句柄。
    pub tonemap_pipeline: ShaderPipelineHandle,
    /// 当前视口尺寸下实际生效的 Bloom 金字塔级数（关闭 Bloom 时为 `0`）。
    pub effective_mip_levels: u32,
}

/// 可插拔通用 HDR Bloom 降升采样链 + ACES Filmic Tonemap 后处理零件。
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

    /// 运行时动态更新后处理配置（支持零重建切换 `bloom_enabled`、阈值、软膝、强度、级数与曝光）。
    pub fn set_config(&mut self, config: BloomTonemapConfig) -> RenderResult<()> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// 计算在指定视口尺寸下实际构建的 Bloom 金字塔分辨率列表（半分辨率起算，逐级减半，避免重复的 1x1 级）。
    #[must_use]
    pub fn compute_mip_extents(
        viewport_width: u32,
        viewport_height: u32,
        requested_levels: u32,
    ) -> Vec<(u32, u32)> {
        let max_levels = requested_levels.clamp(1, MAX_BLOOM_MIP_LEVELS) as usize;
        let mut width = (viewport_width / 2).max(1);
        let mut height = (viewport_height / 2).max(1);
        let mut extents = Vec::with_capacity(max_levels);
        extents.push((width, height));
        while extents.len() < max_levels {
            let next_w = (width / 2).max(1);
            let next_h = (height / 2).max(1);
            if next_w == width && next_h == height {
                break;
            }
            width = next_w;
            height = next_h;
            extents.push((width, height));
        }
        extents
    }

    /// 向调用方的 [`StrategyFramePlan`] 注入 Bloom（可选多级降升采样金字塔）与 Tonemap 后处理 Pass。
    ///
    /// - `hdr_input_canvas`：上游 HDR 颜色画布句柄（需包含 `CanvasUsage::SAMPLED`）；
    /// - `output_canvas`：最终输出颜色画布句柄（通常为 `plan.output_canvas`，需包含 `CanvasUsage::COLOR_ATTACHMENT`）；
    /// - `viewport_width` / `viewport_height`：当前视口像素尺寸（用于计算各级联精确纹素步长）。
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        hdr_input_canvas: CanvasId,
        output_canvas: CanvasId,
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<BloomTonemapOutputs> {
        if viewport_width == 0 || viewport_height == 0 {
            return Err(RenderError::InvalidInput(format!(
                "bloom/tonemap viewport dimensions must be non-zero, got {viewport_width}x{viewport_height}"
            )));
        }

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
        let mut downsample_mip_canvases = Vec::new();
        let mut upsample_mip_canvases = Vec::new();
        let mut effective_mip_levels = 0_u32;

        if self.config.bloom_enabled {
            let mip_extents =
                Self::compute_mip_extents(viewport_width, viewport_height, self.config.mip_levels);
            let level_count = mip_extents.len();
            effective_mip_levels = level_count as u32;

            // 阶段 1：半分辨率软膝亮部提取（Mip 0 -> `bloom_bright_canvas_name`）。
            let bright_id = plan.add_canvas(CanvasDesc {
                name: self.config.bloom_bright_canvas_name.clone(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::HALF_VIEWPORT,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT
                    | CanvasUsage::SAMPLED
                    | CanvasUsage::TRANSFER_SRC,
            });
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
                knee: self.config.bloom_knee,
                texel_size: [
                    1.0 / (viewport_width as f32),
                    1.0 / (viewport_height as f32),
                ],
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
            downsample_mip_canvases.push(bright_id);
            bloom_bright_canvas = Some(bright_id);

            if level_count == 1 {
                // 单级模式：直接在半分辨率亮部画布上执行 9-tap 3x3 Tent 模糊。
                let blurred_id = plan.add_canvas(CanvasDesc {
                    name: self.config.bloom_blurred_canvas_name.clone(),
                    format: CanvasFormat::Rgba16Float,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::HALF_VIEWPORT,
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::COLOR_ATTACHMENT
                        | CanvasUsage::SAMPLED
                        | CanvasUsage::TRANSFER_SRC,
                });
                let (half_w, half_h) = mip_extents[0];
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
                upsample_mip_canvases.push(blurred_id);
                bloom_blurred_canvas = Some(blurred_id);
            } else {
                // 多级降升采样金字塔（Jimenez 2014 13-tap 降采样 + 9-tap Tent 升采样能量守恒融合）。
                let ds_push_size = core::mem::size_of::<BloomDownsamplePushConstants>() as u32;
                let ds_pso = plan.add_pipeline(build_fullscreen_post_pipeline(
                    BLOOM_DOWNSAMPLE_FRAG_SPV,
                    "pluggable_bloom_downsample.frag",
                    CanvasFormat::Rgba16Float,
                    ds_push_size,
                    single_sampled_bindings(),
                ));
                let up_push_size = core::mem::size_of::<BloomUpsamplePushConstants>() as u32;
                let up_pso = plan.add_pipeline(build_fullscreen_post_pipeline(
                    BLOOM_UPSAMPLE_FRAG_SPV,
                    "pluggable_bloom_upsample.frag",
                    CanvasFormat::Rgba16Float,
                    up_push_size,
                    dual_sampled_bindings(),
                ));

                // 阶段 2：逐级 13-tap 降采样（level 1..level_count）。
                for level in 1..level_count {
                    let (dst_w, dst_h) = mip_extents[level];
                    let (src_w, src_h) = mip_extents[level - 1];
                    let src_canvas = downsample_mip_canvases[level - 1];
                    let dst_canvas = plan.add_canvas(CanvasDesc {
                        name: format!("{}_mip_{level}", self.config.bloom_bright_canvas_name),
                        format: CanvasFormat::Rgba16Float,
                        dimension: CanvasDimension::D2,
                        extent: CanvasExtent::Absolute {
                            width: dst_w,
                            height: dst_h,
                        },
                        msaa_samples: 1,
                        mip_levels: 1,
                        lifetime: CanvasLifetime::Transient,
                        usage: CanvasUsage::COLOR_ATTACHMENT
                            | CanvasUsage::SAMPLED
                            | CanvasUsage::TRANSFER_SRC,
                    });
                    let ds_pc = BloomDownsamplePushConstants {
                        texel_size: [1.0 / (src_w as f32), 1.0 / (src_h as f32)],
                        _pad: [0.0, 0.0],
                    };
                    let ds_pass_name =
                        format!("{}_downsample_{level}", self.config.bloom_extract_pass_name);
                    plan.add_pass(PassDesc {
                        name: ds_pass_name.clone(),
                        kind: PassKind::Graphics,
                        accesses: vec![
                            PassResourceBinding {
                                canvas: src_canvas,
                                access: PassResourceAccess::SampledRead,
                            },
                            PassResourceBinding {
                                canvas: dst_canvas,
                                access: PassResourceAccess::ColorAttachmentWrite,
                            },
                        ],
                        color_attachments: vec![ColorAttachmentDesc {
                            canvas: dst_canvas,
                            load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                            store_op: StoreOp::Store,
                            resolve_target: None,
                        }],
                        depth_stencil_attachment: None,
                        side_effect: false,
                        capture_output: self.config.capture_output,
                        commands: vec![PassCommand::Draw(DrawCommand {
                            pipeline: ds_pso,
                            push_constants: bytemuck::bytes_of(&ds_pc).to_vec(),
                            primitive: DrawPrimitive::FullscreenTriangle,
                        })],
                    });
                    pass_names.push(ds_pass_name);
                    downsample_mip_canvases.push(dst_canvas);
                }

                // 阶段 3：逐级 9-tap Tent 升采样并融合同级降采样画布（level = level_count - 2 ..= 0）。
                // 纯 SSA 画布命名（每个瞬态画布只写一次），末级（level == 0）固定复用
                // `bloom_blur_pass_name` 与 `bloom_blurred_canvas_name` 以保持既有抓图契约兼容。
                let mut lower_canvas = *downsample_mip_canvases
                    .last()
                    .expect("downsample pyramid has at least two levels");

                for target_level in (0..(level_count - 1)).rev() {
                    let is_final = target_level == 0;
                    let current_canvas = downsample_mip_canvases[target_level];
                    let (lower_w, lower_h) = mip_extents[target_level + 1];
                    let (dst_w, dst_h) = mip_extents[target_level];

                    let (dst_name, dst_extent, up_pass_name) = if is_final {
                        (
                            self.config.bloom_blurred_canvas_name.clone(),
                            CanvasExtent::HALF_VIEWPORT,
                            self.config.bloom_blur_pass_name.clone(),
                        )
                    } else {
                        (
                            format!(
                                "{}_up_{target_level}",
                                self.config.bloom_blurred_canvas_name
                            ),
                            CanvasExtent::Absolute {
                                width: dst_w,
                                height: dst_h,
                            },
                            format!(
                                "{}_upsample_{target_level}",
                                self.config.bloom_blur_pass_name
                            ),
                        )
                    };

                    let dst_canvas = plan.add_canvas(CanvasDesc {
                        name: dst_name,
                        format: CanvasFormat::Rgba16Float,
                        dimension: CanvasDimension::D2,
                        extent: dst_extent,
                        msaa_samples: 1,
                        mip_levels: 1,
                        lifetime: CanvasLifetime::Transient,
                        usage: CanvasUsage::COLOR_ATTACHMENT
                            | CanvasUsage::SAMPLED
                            | CanvasUsage::TRANSFER_SRC,
                    });

                    let up_pc = BloomUpsamplePushConstants {
                        texel_size: [1.0 / (lower_w as f32), 1.0 / (lower_h as f32)],
                        filter_radius: DEFAULT_UPSAMPLE_FILTER_RADIUS,
                        blend_weight: DEFAULT_UPSAMPLE_BLEND_WEIGHT,
                    };
                    plan.add_pass(PassDesc {
                        name: up_pass_name.clone(),
                        kind: PassKind::Graphics,
                        accesses: vec![
                            PassResourceBinding {
                                canvas: current_canvas,
                                access: PassResourceAccess::SampledRead,
                            },
                            PassResourceBinding {
                                canvas: lower_canvas,
                                access: PassResourceAccess::SampledRead,
                            },
                            PassResourceBinding {
                                canvas: dst_canvas,
                                access: PassResourceAccess::ColorAttachmentWrite,
                            },
                        ],
                        color_attachments: vec![ColorAttachmentDesc {
                            canvas: dst_canvas,
                            load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                            store_op: StoreOp::Store,
                            resolve_target: None,
                        }],
                        depth_stencil_attachment: None,
                        side_effect: false,
                        capture_output: self.config.capture_output,
                        commands: vec![PassCommand::Draw(DrawCommand {
                            pipeline: up_pso,
                            push_constants: bytemuck::bytes_of(&up_pc).to_vec(),
                            primitive: DrawPrimitive::FullscreenTriangle,
                        })],
                    });
                    pass_names.push(up_pass_name);
                    upsample_mip_canvases.push(dst_canvas);
                    lower_canvas = dst_canvas;
                }

                bloom_blurred_canvas = Some(lower_canvas);
            }
        }

        // 最终阶段：ACES Filmic Tonemap (+ 可选 Bloom 合成 + 可选 sRGB 编码)。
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
            downsample_mip_canvases,
            upsample_mip_canvases,
            pass_names,
            tonemap_pipeline: tonemap_pso,
            effective_mip_levels,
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

    use super::{BloomTonemapConfig, BloomTonemapPart, MAX_BLOOM_MIP_LEVELS};

    fn make_hdr_plan() -> (StrategyFramePlan, unbound_3d_render::CanvasId) {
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
        let hdr = plan.add_canvas(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        (plan, hdr)
    }

    #[test]
    fn bloom_enabled_attaches_pyramid_extract_downsample_upsample_and_tonemap_passes() {
        let (mut plan, hdr) = make_hdr_plan();
        let output = plan.output_canvas;
        let part = BloomTonemapPart::new(BloomTonemapConfig::with_bloom(1.0, 0.4, 1.0))
            .expect("valid bloom config");
        let out = part
            .attach(&mut plan, hdr, output, 256, 256)
            .expect("attach bloom pyramid");
        assert!(plan.validate().is_ok());
        assert_eq!(out.effective_mip_levels, 4);
        assert_eq!(out.downsample_mip_canvases.len(), 4);
        assert_eq!(out.upsample_mip_canvases.len(), 3);
        assert_eq!(
            out.upsample_mip_canvases.last().copied(),
            out.bloom_blurred_canvas
        );
        // extract(1) + downsample(3) + upsample(3) + tonemap(1) = 8
        assert_eq!(out.pass_names.len(), 8);
        assert!(out.bloom_bright_canvas.is_some());
        assert!(out.bloom_blurred_canvas.is_some());
    }

    #[test]
    fn bloom_single_mip_uses_extract_blur_and_tonemap_passes() {
        let (mut plan, hdr) = make_hdr_plan();
        let output = plan.output_canvas;
        let part = BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
            1.0, 0.5, 0.4, 1, 1.0,
        ))
        .expect("valid single-mip config");
        let out = part
            .attach(&mut plan, hdr, output, 128, 128)
            .expect("attach single-mip bloom");
        assert!(plan.validate().is_ok());
        assert_eq!(out.effective_mip_levels, 1);
        assert_eq!(out.pass_names.len(), 3);
    }

    #[test]
    fn tonemap_only_skips_bloom_passes_and_canvases() {
        let (mut plan, hdr) = make_hdr_plan();
        let output = plan.output_canvas;
        let part = BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0))
            .expect("valid tonemap-only config");
        let out = part
            .attach(&mut plan, hdr, output, 128, 128)
            .expect("attach tonemap only");
        assert!(plan.validate().is_ok());
        assert_eq!(out.pass_names.len(), 1);
        assert_eq!(out.effective_mip_levels, 0);
        assert!(out.bloom_bright_canvas.is_none());
        assert!(out.bloom_blurred_canvas.is_none());
        assert!(out.downsample_mip_canvases.is_empty());
        assert!(out.upsample_mip_canvases.is_empty());
    }

    #[test]
    fn compute_mip_extents_clamps_small_viewports_without_duplicate_1x1_levels() {
        assert_eq!(
            BloomTonemapPart::compute_mip_extents(256, 128, 4),
            vec![(128, 64), (64, 32), (32, 16), (16, 8)]
        );
        assert_eq!(
            BloomTonemapPart::compute_mip_extents(8, 8, 6),
            vec![(4, 4), (2, 2), (1, 1)]
        );
        assert_eq!(BloomTonemapPart::compute_mip_extents(1, 1, 4), vec![(1, 1)]);
    }

    #[test]
    fn invalid_config_and_zero_viewport_are_rejected_fail_fast() {
        assert!(BloomTonemapPart::new(BloomTonemapConfig::with_bloom(-0.1, 0.5, 1.0)).is_err());
        assert!(
            BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
                1.0, -0.2, 0.3, 4, 1.0
            ))
            .is_err()
        );
        assert!(BloomTonemapPart::new(BloomTonemapConfig::with_bloom(1.0, f32::NAN, 1.0)).is_err());
        assert!(
            BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
                1.0, 0.5, 0.3, 0, 1.0
            ))
            .is_err()
        );
        assert!(
            BloomTonemapPart::new(BloomTonemapConfig::with_bloom_pyramid(
                1.0,
                0.5,
                0.3,
                MAX_BLOOM_MIP_LEVELS + 1,
                1.0
            ))
            .is_err()
        );
        assert!(BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(0.0)).is_err());

        let (mut plan, hdr) = make_hdr_plan();
        let output = plan.output_canvas;
        let part = BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0)).expect("valid");
        assert!(part.attach(&mut plan, hdr, output, 0, 64).is_err());
    }

    #[test]
    fn set_config_updates_runtime_parameters_and_rejects_invalid_state() {
        let mut part = BloomTonemapPart::new(BloomTonemapConfig::tonemap_only(1.0))
            .expect("valid initial config");
        assert!(!part.config().bloom_enabled);

        let next = BloomTonemapConfig::with_bloom_pyramid(1.2, 0.4, 0.6, 5, 1.1);
        part.set_config(next.clone()).expect("valid runtime update");
        assert_eq!(part.config(), &next);

        let invalid = BloomTonemapConfig::with_bloom_pyramid(1.0, -1.0, 0.5, 4, 1.0);
        assert!(part.set_config(invalid).is_err());
        assert_eq!(part.config(), &next);
    }
}
