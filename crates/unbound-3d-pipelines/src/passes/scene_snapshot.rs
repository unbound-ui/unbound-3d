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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneSnapshotConfig {
    pub color_pass_name: String,
    pub color_canvas_name: String,
    pub color_format: CanvasFormat,
    pub color_extent: CanvasExtent,
    pub depth_snapshot_enabled: bool,
    pub depth_pass_name: String,
    pub depth_canvas_name: String,
    pub depth_extent: CanvasExtent,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for SceneSnapshotConfig {
    fn default() -> Self {
        Self::full_resolution()
    }
}

impl SceneSnapshotConfig {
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

    #[must_use]
    pub fn half_resolution() -> Self {
        Self {
            color_extent: CanvasExtent::HALF_VIEWPORT,
            ..Self::full_resolution()
        }
    }

    #[must_use]
    pub const fn with_depth_snapshot(mut self, enabled: bool) -> Self {
        self.depth_snapshot_enabled = enabled;
        self
    }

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SceneSnapshotOutputs {
    pub color_pass_name: String,
    pub color_canvas: CanvasId,
    pub color_pipeline: ShaderPipelineHandle,
    pub depth_pass_name: Option<String>,
    pub depth_canvas: Option<CanvasId>,
    pub depth_pipeline: Option<ShaderPipelineHandle>,
}

#[derive(Debug, Clone)]
pub struct SceneSnapshotPart {
    config: SceneSnapshotConfig,
}

impl SceneSnapshotPart {
    pub fn new(config: SceneSnapshotConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &SceneSnapshotConfig {
        &self.config
    }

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
            buffer_accesses: Vec::new(),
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
                buffer_accesses: Vec::new(),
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
