//! 通用可插拔场景不透明背景快照零件（[`SceneSnapshotPart`]）。
//!
//! 在不透明几何体与 AlphaTest 绘制完毕、半透明折射 Pass 之前，将主 HDR 颜色画布拷贝至
//! `scene_color_opaque_copy`（支持 `FULL_VIEWPORT` 与 `HALF_VIEWPORT`），并按需提供
//! `R32Float` 只读深度快照（当下游不具备独立 Prepass 深度视图时供屏幕空间折射做前景深度防渗色对比）。
//! 场景中不存在半透明实例时，可通过 [`SceneSnapshotPart::attach_if_needed`] 零开销跳过。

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

use crate::passes::transparent_shaders_spv::{
    SCENE_SNAPSHOT_COLOR_FRAG_SPV, SCENE_SNAPSHOT_DEPTH_FRAG_SPV, SCENE_SNAPSHOT_VERT_SPV,
};

/// [`SceneSnapshotPart`] 的显式配置参数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneSnapshotConfig {
    /// 颜色快照 Pass 唯一名称（默认 `"scene_color_snapshot"`）。
    pub color_pass_name: String,
    /// 输出不透明 HDR 颜色快照画布名称（默认 `"scene_color_opaque_copy"`）。
    pub color_canvas_name: String,
    /// 颜色快照画布像素格式（默认 [`CanvasFormat::Rgba16Float`]，禁止深度格式）。
    pub color_format: CanvasFormat,
    /// 颜色快照分辨率尺寸（默认 [`CanvasExtent::FULL_VIEWPORT`]，可选 [`CanvasExtent::HALF_VIEWPORT`]）。
    pub color_extent: CanvasExtent,
    /// 是否同时生成 `R32Float` 不透明深度快照（无独立 Prepass 深度视图时启用）。
    pub depth_snapshot_enabled: bool,
    /// 深度快照 Pass 唯一名称（默认 `"scene_depth_snapshot"`）。
    pub depth_pass_name: String,
    /// 输出不透明深度快照画布名称（默认 `"scene_depth_opaque_copy"`）。
    pub depth_canvas_name: String,
    /// 深度快照分辨率尺寸（默认 [`CanvasExtent::FULL_VIEWPORT`]）。
    pub depth_extent: CanvasExtent,
    /// 是否允许快照 Pass 在未被下游消费时仍保持存活（例如独立抓图调试时设为 `true`）。
    pub side_effect: bool,
    /// 是否标记允许离屏抓帧导出。
    pub capture_output: bool,
}

impl Default for SceneSnapshotConfig {
    fn default() -> Self {
        Self::full_resolution()
    }
}

impl SceneSnapshotConfig {
    /// 构造全分辨率 HDR 颜色快照默认配置（`Rgba16Float` + `FULL_VIEWPORT`，默认复用外部只读深度视图）。
    #[must_use]
    pub fn full_resolution() -> Self {
        Self {
            color_pass_name: "scene_color_snapshot".to_owned(),
            color_canvas_name: "scene_color_opaque_copy".to_owned(),
            color_format: CanvasFormat::Rgba16Float,
            color_extent: CanvasExtent::FULL_VIEWPORT,
            depth_snapshot_enabled: false,
            depth_pass_name: "scene_depth_snapshot".to_owned(),
            depth_canvas_name: "scene_depth_opaque_copy".to_owned(),
            depth_extent: CanvasExtent::FULL_VIEWPORT,
            side_effect: false,
            capture_output: true,
        }
    }

    /// 构造半分辨率 HDR 颜色快照配置（`Rgba16Float` + `HALF_VIEWPORT`，降低移动/集成显卡带宽）。
    #[must_use]
    pub fn half_resolution() -> Self {
        Self {
            color_extent: CanvasExtent::HALF_VIEWPORT,
            ..Self::full_resolution()
        }
    }

    /// 链式开关可选 `R32Float` 深度快照。
    #[must_use]
    pub const fn with_depth_snapshot(mut self, enabled: bool) -> Self {
        self.depth_snapshot_enabled = enabled;
        self
    }

    /// 校验配置合法性（Fail-Fast 拦截空名称、重名画布或非法颜色格式）。
    pub fn validate(&self) -> RenderResult<()> {
        if self.color_pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "scene snapshot color_pass_name must not be empty".to_owned(),
            ));
        }
        if self.color_canvas_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "scene snapshot color_canvas_name must not be empty".to_owned(),
            ));
        }
        if self.color_format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "scene snapshot color_format {:?} must be a color format",
                self.color_format
            )));
        }
        if self.depth_snapshot_enabled {
            if self.depth_pass_name.is_empty() {
                return Err(RenderError::InvalidInput(
                    "scene snapshot depth_pass_name must not be empty when depth snapshot is enabled"
                        .to_owned(),
                ));
            }
            if self.depth_canvas_name.is_empty() {
                return Err(RenderError::InvalidInput(
                    "scene snapshot depth_canvas_name must not be empty when depth snapshot is enabled"
                        .to_owned(),
                ));
            }
            if self.depth_pass_name == self.color_pass_name {
                return Err(RenderError::InvalidInput(
                    "scene snapshot color_pass_name and depth_pass_name must be distinct"
                        .to_owned(),
                ));
            }
            if self.depth_canvas_name == self.color_canvas_name {
                return Err(RenderError::InvalidInput(
                    "scene snapshot color_canvas_name and depth_canvas_name must be distinct"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }
}

/// [`SceneSnapshotPart::attach`] 挂载后返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneSnapshotOutputs {
    /// 注入的颜色快照 Pass 名称。
    pub color_pass_name: String,
    /// 输出的不透明 HDR 颜色快照画布句柄（`scene_color_opaque_copy`）。
    pub color_canvas: CanvasId,
    /// 注册的颜色快照全屏拷贝 PSO 句柄。
    pub color_pipeline: ShaderPipelineHandle,
    /// 可选深度快照 Pass 名称（仅当启用深度快照时为 `Some`）。
    pub depth_pass_name: Option<String>,
    /// 可选 `R32Float` 不透明深度快照画布句柄（仅当启用深度快照时为 `Some`）。
    pub depth_canvas: Option<CanvasId>,
    /// 可选深度快照全屏拷贝 PSO 句柄。
    pub depth_pipeline: Option<ShaderPipelineHandle>,
}

/// 可插拔场景不透明背景快照零件。
#[derive(Debug, Clone)]
pub struct SceneSnapshotPart {
    config: SceneSnapshotConfig,
}

impl SceneSnapshotPart {
    /// 校验配置并创建场景快照零件实例。
    pub fn new(config: SceneSnapshotConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前零件配置只读引用。
    #[must_use]
    pub const fn config(&self) -> &SceneSnapshotConfig {
        &self.config
    }

    /// 当场景存在半透明实例时才挂载快照 Pass；无半透明实例时直接跳过（返回 `Ok(None)`，零带宽开销）。
    pub fn attach_if_needed(
        &self,
        plan: &mut StrategyFramePlan,
        source_color: CanvasId,
        source_depth: Option<CanvasId>,
        has_transparent_instances: bool,
    ) -> RenderResult<Option<SceneSnapshotOutputs>> {
        if !has_transparent_instances {
            return Ok(None);
        }
        self.attach(plan, source_color, source_depth).map(Some)
    }

    /// 向 [`StrategyFramePlan`] 注入不透明 HDR 颜色快照画布与 Pass（及可选 `R32Float` 深度快照）。
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        source_color: CanvasId,
        source_depth: Option<CanvasId>,
    ) -> RenderResult<SceneSnapshotOutputs> {
        if !source_color.is_valid() {
            return Err(RenderError::InvalidInput(
                "scene snapshot source_color canvas must be valid".to_owned(),
            ));
        }

        let color_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.color_canvas_name.clone(),
            format: self.config.color_format,
            dimension: CanvasDimension::D2,
            extent: self.config.color_extent,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let color_pipeline = plan.add_pipeline(build_fullscreen_snapshot_pipeline(
            SCENE_SNAPSHOT_COLOR_FRAG_SPV,
            "transparent_scene_snapshot_color.frag",
            self.config.color_format,
        ));

        plan.add_pass(PassDesc {
            name: self.config.color_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: source_color,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: color_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: color_canvas,
                load_op: LoadOp::DontCare,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: color_pipeline,
                push_constants: Vec::new(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        let (depth_pass_name, depth_canvas, depth_pipeline) = if self.config.depth_snapshot_enabled
        {
            let src_depth = source_depth.ok_or_else(|| {
                RenderError::InvalidInput(
                    "scene snapshot depth_snapshot_enabled requires a valid source_depth canvas"
                        .to_owned(),
                )
            })?;
            if !src_depth.is_valid() {
                return Err(RenderError::InvalidInput(
                    "scene snapshot source_depth canvas must be valid".to_owned(),
                ));
            }

            let d_canvas = plan.add_canvas(CanvasDesc {
                name: self.config.depth_canvas_name.clone(),
                format: CanvasFormat::R32Float,
                dimension: CanvasDimension::D2,
                extent: self.config.depth_extent,
                msaa_samples: 1,
                mip_levels: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT
                    | CanvasUsage::SAMPLED
                    | CanvasUsage::TRANSFER_SRC,
            });

            let d_pipeline = plan.add_pipeline(build_fullscreen_snapshot_pipeline(
                SCENE_SNAPSHOT_DEPTH_FRAG_SPV,
                "transparent_scene_snapshot_depth.frag",
                CanvasFormat::R32Float,
            ));

            plan.add_pass(PassDesc {
                name: self.config.depth_pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: src_depth,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: d_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: d_canvas,
                    load_op: LoadOp::DontCare,
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: self.config.side_effect,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline: d_pipeline,
                    push_constants: Vec::new(),
                    primitive: DrawPrimitive::FullscreenTriangle,
                })],
            });

            (
                Some(self.config.depth_pass_name.clone()),
                Some(d_canvas),
                Some(d_pipeline),
            )
        } else {
            (None, None, None)
        };

        Ok(SceneSnapshotOutputs {
            color_pass_name: self.config.color_pass_name.clone(),
            color_canvas,
            color_pipeline,
            depth_pass_name,
            depth_canvas,
            depth_pipeline,
        })
    }
}

/// 构造全屏单纹理双线性采样拷贝 Graphics PSO 描述符。
fn build_fullscreen_snapshot_pipeline(
    frag_spv: &[u32],
    frag_label: &str,
    output_format: CanvasFormat,
) -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
        vertex_shader: ShaderModuleDesc {
            stage: ShaderStage::Vertex,
            entry_point: "main".to_owned(),
            spirv_words: SCENE_SNAPSHOT_VERT_SPV.to_vec(),
            source_label: "transparent_scene_snapshot.vert".to_owned(),
            reflection: ShaderReflectionDesc::default(),
        },
        fragment_shader: Some(ShaderModuleDesc {
            stage: ShaderStage::Fragment,
            entry_point: "main".to_owned(),
            spirv_words: frag_spv.to_vec(),
            source_label: frag_label.to_owned(),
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
        color_formats: vec![output_format],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size: 0,
    })
}

#[cfg(test)]
mod tests {
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
        CanvasUsage, StrategyFramePlan,
    };

    use super::{SceneSnapshotConfig, SceneSnapshotPart};

    fn sample_plan() -> (StrategyFramePlan, CanvasId, CanvasId) {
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
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let depth = plan.add_canvas(CanvasDesc {
            name: "scene_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_SRC,
        });
        (plan, hdr, depth)
    }

    #[test]
    fn scene_snapshot_validates_config_and_skips_when_no_transparent_instances() {
        let mut bad = SceneSnapshotConfig::full_resolution();
        bad.color_format = CanvasFormat::D32Float;
        assert!(SceneSnapshotPart::new(bad).is_err());

        let part = SceneSnapshotPart::new(SceneSnapshotConfig::half_resolution())
            .expect("valid half-res config");
        let (mut plan, hdr, depth) = sample_plan();

        let skipped = part
            .attach_if_needed(&mut plan, hdr, Some(depth), false)
            .expect("skip when empty");
        assert!(skipped.is_none());
        assert!(plan.passes.is_empty());
        assert!(plan.pipelines.is_empty());
    }

    #[test]
    fn scene_snapshot_attaches_color_and_optional_depth_passes() {
        let part = SceneSnapshotPart::new(
            SceneSnapshotConfig::full_resolution().with_depth_snapshot(true),
        )
        .expect("valid snapshot config");
        let (mut plan, hdr, _depth) = sample_plan();

        // 缺少 source_depth 时 Fail-Fast。
        assert!(part.attach(&mut plan, hdr, None).is_err());

        let (mut plan2, hdr2, depth2) = sample_plan();
        let out = part
            .attach(&mut plan2, hdr2, Some(depth2))
            .expect("attach color + depth snapshot");
        assert_eq!(out.color_pass_name, "scene_color_snapshot");
        assert!(out.color_canvas.is_valid());
        assert_eq!(out.depth_pass_name.as_deref(), Some("scene_depth_snapshot"));
        assert!(out.depth_canvas.is_some_and(CanvasId::is_valid));
        assert_eq!(plan2.passes.len(), 2);
        assert!(plan2.validate().is_ok());
    }
}
