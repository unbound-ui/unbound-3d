//! 官方前向 PBR 渲染策略（[`DefaultPbrStrategy`]）。
//!
//! 严格实现 `unbound-3d-render` 公开的 [`RenderStrategy`] 契约，作为平权官方管线迁出至
//! `unbound-3d-pipelines`：
//! - 支持 `Preview` / `Studio` / `Ultra` 三档 [`RenderQualityTier`] 与 12 种 [`DebugShadingMode`]；
//! - 按画质档位自动编排 `shadow_depth -> main_hdr_pbr -> tonemap` 声明式构图计划；
//! - 最终出口严格遵守 [`OutputColorContract::SrgbEncodedUnorm8`] 宿主合成契约。

use unbound_3d_core::{DebugShadingMode, RenderQualityTier};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
    ColorAttachmentDesc, DepthStencilAttachmentDesc, LoadOp, OutputColorContract, PassDesc,
    PassKind, PassResourceAccess, PassResourceBinding, RenderResult, RenderStrategy, StoreOp,
    StrategyFrameInput, StrategyFramePlan,
};

/// 官方默认前向 PBR 渲染策略的标准名称。
pub const DEFAULT_PBR_STRATEGY_NAME: &str = "default_pbr";

/// [`DefaultPbrStrategy`] 的可调画质与调试配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DefaultPbrConfig {
    /// 渲染画质档位（`Preview` / `Studio` / `Ultra`）。
    pub quality_tier: RenderQualityTier,
    /// 是否启用主光阴影 Pass（`Preview` 档位下默认关闭）。
    pub shadows_enabled: bool,
    /// 当前启用的调试着色模式（全套 12 种模式）。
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
    /// 返回当前配置下有效的阴影贴图边长（`0` 表示跳过阴影 Pass）。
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

    /// 返回当前配置下建议的 MSAA 采样数（`1` 或 `4`）。
    #[must_use]
    pub const fn requested_msaa_samples(&self) -> u8 {
        match self.quality_tier {
            RenderQualityTier::Preview => 1,
            RenderQualityTier::Studio | RenderQualityTier::Ultra => 4,
        }
    }
}

/// 官方默认前向 PBR 渲染策略（实现画风中立 [`RenderStrategy`] 契约）。
///
/// 仅依赖 `unbound-3d-render` 公开 API 构建声明式帧计划，与外部自定义风格化策略 100% 平权。
#[derive(Debug, Default)]
pub struct DefaultPbrStrategy {
    config: DefaultPbrConfig,
    last_extent: Option<(u32, u32)>,
    detach_count: u64,
}

impl DefaultPbrStrategy {
    /// 创建默认 PBR 渲染策略实例（默认 `Studio` 画质与 `SolidLit` 模式）。
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// 使用显式 [`DefaultPbrConfig`] 创建 PBR 渲染策略实例。
    #[must_use]
    pub const fn with_config(config: DefaultPbrConfig) -> Self {
        Self {
            config,
            last_extent: None,
            detach_count: 0,
        }
    }

    /// 返回当前画质与调试配置。
    #[must_use]
    pub const fn config(&self) -> DefaultPbrConfig {
        self.config
    }

    /// 更新策略画质档位（`Preview` / `Studio` / `Ultra`）。
    pub fn set_quality_tier(&mut self, tier: RenderQualityTier) {
        self.config.quality_tier = tier;
    }

    /// 切换主光阴影开关。
    pub fn set_shadows_enabled(&mut self, enabled: bool) {
        self.config.shadows_enabled = enabled;
    }

    /// 切换调试着色模式（全套 12 种 [`DebugShadingMode`]）。
    pub fn set_debug_mode(&mut self, mode: DebugShadingMode) {
        self.config.debug_mode = mode;
    }

    /// 返回最近一次通过 `on_resize` 接收到的视口物理尺寸。
    #[must_use]
    pub const fn last_extent(&self) -> Option<(u32, u32)> {
        self.last_extent
    }

    /// 返回累计触发 `on_detach` 的次数。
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
        let shadow_id = if shadow_res > 0 {
            Some(plan.add_canvas(CanvasDesc {
                name: "shadow_depth".to_owned(),
                format: CanvasFormat::D32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: shadow_res,
                    height: shadow_res,
                },
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
            }))
        } else {
            None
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
        let hdr_depth_id = plan.add_canvas(CanvasDesc {
            name: "hdr_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT,
        });

        if let Some(shadow_canvas) = shadow_id {
            plan.add_pass(PassDesc {
                name: "shadow_depth".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: shadow_canvas,
                    access: PassResourceAccess::DepthStencilWrite,
                }],
                color_attachments: Vec::new(),
                depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                    canvas: shadow_canvas,
                    depth_load_op: LoadOp::Clear(1.0),
                    depth_store_op: StoreOp::Store,
                    stencil_load_op: LoadOp::DontCare,
                    stencil_store_op: StoreOp::DontCare,
                    read_only: false,
                }),
                side_effect: false,
                capture_output: false,
                commands: Vec::new(),
            });
        }

        let mut main_accesses = Vec::with_capacity(3);
        if let Some(shadow_canvas) = shadow_id {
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
                depth_store_op: StoreOp::DontCare,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        plan.add_pass(PassDesc {
            name: "tonemap".to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: hdr_color_id,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: output_id,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: output_id,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: true,
            commands: Vec::new(),
        });

        plan.validate()?;
        Ok(plan)
    }
}
