use std::collections::{BTreeMap, BTreeSet};

use glam::Mat4 as GlamMat4;
use serde::{Deserialize, Serialize};
use unbound_3d_core::CameraState;

use crate::contract::bindless::FrameGeneration;
use crate::contract::pass_desc::{
    CanvasDesc, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage, PassCommand, PassDesc,
    PassKind, PassQueueHint, PassResourceAccess,
};
use crate::contract::shader_pipeline::{ShaderPipelineDesc, ShaderPipelineHandle};
use crate::error::{RenderError, RenderResult};
use crate::math::{CAMERA_HISTORY_VALID, CameraUniform, camera_view_and_proj, viewport_aspect};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum OutputColorContract {
    #[default]
    SrgbEncodedUnorm8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ViewportRole {
    #[default]
    Primary,
    Secondary,
    Preview,
}

impl ViewportRole {
    #[inline]
    #[must_use]
    pub const fn is_primary(self) -> bool {
        matches!(self, Self::Primary)
    }

    #[inline]
    #[must_use]
    pub const fn is_secondary(self) -> bool {
        matches!(self, Self::Secondary)
    }

    #[inline]
    #[must_use]
    pub const fn is_preview(self) -> bool {
        matches!(self, Self::Preview)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyFrameInput {
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub render_scale: f32,
    pub frame_index: u64,
    pub frame_generation: FrameGeneration,
    pub delta_seconds: f32,
    pub camera: CameraState,
    pub output_canvas_name: String,
    pub output_format: CanvasFormat,
    #[serde(default)]
    pub prev_view_proj: Option<[[f32; 4]; 4]>,
    #[serde(default)]
    pub jitter_ndc: [f32; 2],
    #[serde(default)]
    pub prev_jitter_ndc: [f32; 2],
    #[serde(default)]
    pub history_valid: bool,
    #[serde(default)]
    pub viewport_role: ViewportRole,
    #[serde(default)]
    pub scene_domain_id: u64,
}

impl StrategyFrameInput {
    #[must_use]
    pub fn new(viewport_width: u32, viewport_height: u32) -> Self {
        Self {
            viewport_width,
            viewport_height,
            render_scale: 1.0,
            frame_index: 0,
            frame_generation: FrameGeneration::ZERO,
            delta_seconds: 0.0,
            camera: CameraState::default(),
            output_canvas_name: "output_color".to_owned(),
            output_format: CanvasFormat::Rgba8Unorm,
            prev_view_proj: None,
            jitter_ndc: [0.0, 0.0],
            prev_jitter_ndc: [0.0, 0.0],
            history_valid: false,
            viewport_role: ViewportRole::Primary,
            scene_domain_id: 0,
        }
    }

    #[must_use]
    pub const fn with_prev_view_proj(mut self, prev_view_proj: Option<[[f32; 4]; 4]>) -> Self {
        self.prev_view_proj = prev_view_proj;
        self
    }

    #[must_use]
    pub const fn with_jitter_ndc(
        mut self,
        jitter_ndc: [f32; 2],
        prev_jitter_ndc: [f32; 2],
    ) -> Self {
        self.jitter_ndc = jitter_ndc;
        self.prev_jitter_ndc = prev_jitter_ndc;
        self
    }

    #[must_use]
    pub const fn with_history_valid(mut self, history_valid: bool) -> Self {
        self.history_valid = history_valid;
        self
    }

    #[must_use]
    pub const fn with_viewport_role(mut self, viewport_role: ViewportRole) -> Self {
        self.viewport_role = viewport_role;
        self
    }

    #[must_use]
    pub const fn with_scene_domain_id(mut self, scene_domain_id: u64) -> Self {
        self.scene_domain_id = scene_domain_id;
        self
    }

    #[inline]
    #[must_use]
    pub fn has_valid_camera_history(&self) -> bool {
        self.prev_view_proj
            .is_some_and(|m| m.iter().flatten().all(|v| v.is_finite()))
    }

    #[inline]
    #[must_use]
    pub const fn effective_history_flags(&self) -> u32 {
        if self.history_valid {
            CAMERA_HISTORY_VALID
        } else {
            0
        }
    }

    #[must_use]
    pub fn build_camera_uniform(&self) -> CameraUniform {
        let w = self.viewport_width.max(1) as f32;
        let h = self.viewport_height.max(1) as f32;
        let aspect = viewport_aspect(w, h);
        let (view, view_proj) = camera_view_and_proj(&self.camera, aspect);
        let inv_mat = GlamMat4::from_cols_array_2d(&view_proj).inverse();
        let inv_view_proj = if inv_mat.is_finite() {
            inv_mat.to_cols_array_2d()
        } else {
            CameraUniform::default().inv_view_proj
        };
        let prev_view_proj = self.prev_view_proj.unwrap_or(view_proj);
        let mut uniform = CameraUniform {
            view_proj,
            view,
            inv_view_proj,
            camera_pos_exposure: [
                self.camera.position[0],
                self.camera.position[1],
                self.camera.position[2],
                1.0,
            ],
            clip_and_viewport: [
                self.camera.near.max(1e-4),
                self.camera.far.max(self.camera.near + 1e-3),
                w,
                h,
            ],
            unjittered_view_proj: view_proj,
            prev_view_proj,
            jitter_offset: self.jitter_ndc,
            prev_jitter_offset: self.prev_jitter_ndc,
            frame_index: self.frame_index as u32,
            history_flags: 0,
            _pad_history: [0; 2],
        };
        uniform.set_history_valid(self.history_valid);
        uniform
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrategyFramePlan {
    pub canvases: Vec<CanvasDesc>,
    pub pipelines: Vec<ShaderPipelineDesc>,
    pub passes: Vec<PassDesc>,
    pub output_canvas: CanvasId,
    #[serde(default)]
    pub pass_queue_hints: BTreeMap<String, PassQueueHint>,
}

impl StrategyFramePlan {
    #[must_use]
    pub fn new(output_canvas_desc: CanvasDesc) -> Self {
        Self {
            canvases: vec![output_canvas_desc],
            pipelines: Vec::new(),
            passes: Vec::new(),
            output_canvas: CanvasId::new(0),
            pass_queue_hints: BTreeMap::new(),
        }
    }

    pub fn set_pass_queue_hint(&mut self, pass_name: impl Into<String>, hint: PassQueueHint) {
        self.pass_queue_hints.insert(pass_name.into(), hint);
    }

    #[must_use]
    pub fn infer_shadow_resolution(&self, viewport_width: u32, viewport_height: u32) -> u32 {
        let mut max_res = 0_u32;
        for (idx, canvas) in self.canvases.iter().enumerate() {
            let name_lower = canvas.name.to_ascii_lowercase();
            let is_shadow_canvas = name_lower.contains("shadow") || name_lower.contains("csm");
            if !is_shadow_canvas {
                continue;
            }
            let canvas_id = CanvasId::new(idx as u32);
            let used_by_pass = self.passes.iter().any(|pass| {
                pass.depth_stencil_attachment
                    .as_ref()
                    .is_some_and(|att| att.canvas == canvas_id)
                    || pass.accesses.iter().any(|acc| acc.canvas == canvas_id)
            });
            if !used_by_pass {
                continue;
            }
            let (w, h) = match canvas.extent {
                super::pass_desc::CanvasExtent::Absolute { width, height } => (width, height),
                super::pass_desc::CanvasExtent::ViewportRelative {
                    scale_x_milli,
                    scale_y_milli,
                } => (
                    ((u64::from(viewport_width.max(1)) * u64::from(scale_x_milli)) / 1000).max(1)
                        as u32,
                    ((u64::from(viewport_height.max(1)) * u64::from(scale_y_milli)) / 1000).max(1)
                        as u32,
                ),
            };
            max_res = max_res.max(w.max(h));
        }
        max_res
    }

    #[must_use]
    pub fn pass_queue_hint(&self, pass_name: &str) -> PassQueueHint {
        self.pass_queue_hints
            .get(pass_name)
            .copied()
            .unwrap_or(PassQueueHint::Auto)
    }

    pub fn add_canvas(&mut self, desc: CanvasDesc) -> CanvasId {
        let id = u32::try_from(self.canvases.len())
            .ok()
            .filter(|&raw| raw < CanvasId::INVALID.raw())
            .map_or(CanvasId::INVALID, CanvasId::new);
        self.canvases.push(desc);
        id
    }

    pub fn add_pipeline(&mut self, desc: ShaderPipelineDesc) -> ShaderPipelineHandle {
        let handle = u32::try_from(self.pipelines.len())
            .ok()
            .filter(|&raw| raw < ShaderPipelineHandle::INVALID.raw())
            .map_or(ShaderPipelineHandle::INVALID, ShaderPipelineHandle::new);
        self.pipelines.push(desc);
        handle
    }

    pub fn add_pass(&mut self, pass: PassDesc) {
        self.passes.push(pass);
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.canvases.is_empty() {
            return Err(RenderError::InvalidInput(
                "strategy frame plan must declare at least one canvas".to_owned(),
            ));
        }
        if (self.output_canvas.raw() as usize) >= self.canvases.len() {
            return Err(RenderError::InvalidInput(format!(
                "strategy output_canvas {} is out of bounds",
                self.output_canvas.raw()
            )));
        }

        let mut seen_canvases = BTreeSet::new();
        for canvas in &self.canvases {
            canvas.validate()?;
            if !seen_canvases.insert(canvas.name.as_str()) {
                return Err(RenderError::InvalidInput(format!(
                    "duplicate canvas name '{}'",
                    canvas.name
                )));
            }
        }

        for pipeline in &self.pipelines {
            pipeline.validate()?;
        }

        let mut seen_passes = BTreeSet::new();
        for pass in &self.passes {
            if pass.name.is_empty() {
                return Err(RenderError::InvalidInput(
                    "pass name must not be empty".to_owned(),
                ));
            }
            if !seen_passes.insert(pass.name.as_str()) {
                return Err(RenderError::InvalidInput(format!(
                    "duplicate pass name '{}'",
                    pass.name
                )));
            }

            for binding in &pass.accesses {
                let Some(canvas) = self.canvases.get(binding.canvas.raw() as usize) else {
                    return Err(RenderError::InvalidInput(format!(
                        "pass '{}' references out-of-bounds canvas {}",
                        pass.name,
                        binding.canvas.raw()
                    )));
                };
                if binding.access == PassResourceAccess::HistoryPreviousRead
                    && canvas.lifetime != CanvasLifetime::History
                {
                    return Err(RenderError::InvalidInput(format!(
                        "pass '{}' requests HistoryPreviousRead on non-history canvas '{}'",
                        pass.name, canvas.name
                    )));
                }
            }

            match pass.kind {
                PassKind::Compute => {
                    if !pass.color_attachments.is_empty() || pass.depth_stencil_attachment.is_some()
                    {
                        return Err(RenderError::InvalidInput(format!(
                            "compute pass '{}' must not declare graphics attachments",
                            pass.name
                        )));
                    }
                }
                PassKind::Graphics => {
                    for att in &pass.color_attachments {
                        let Some(canvas) = self.canvases.get(att.canvas.raw() as usize) else {
                            return Err(RenderError::InvalidInput(format!(
                                "graphics pass '{}' color attachment {} is out of bounds",
                                pass.name,
                                att.canvas.raw()
                            )));
                        };
                        if canvas.format.is_depth_stencil()
                            || !canvas.usage.contains(CanvasUsage::COLOR_ATTACHMENT)
                        {
                            return Err(RenderError::InvalidInput(format!(
                                "graphics pass '{}' color attachment '{}' must be a color canvas with COLOR_ATTACHMENT usage",
                                pass.name, canvas.name
                            )));
                        }
                        if let Some(resolve) = att.resolve_target
                            && (resolve.raw() as usize) >= self.canvases.len()
                        {
                            return Err(RenderError::InvalidInput(format!(
                                "graphics pass '{}' resolve target {} is out of bounds",
                                pass.name,
                                resolve.raw()
                            )));
                        }
                    }
                    if let Some(ds) = &pass.depth_stencil_attachment {
                        let Some(canvas) = self.canvases.get(ds.canvas.raw() as usize) else {
                            return Err(RenderError::InvalidInput(format!(
                                "graphics pass '{}' depth/stencil attachment {} is out of bounds",
                                pass.name,
                                ds.canvas.raw()
                            )));
                        };
                        if !canvas.format.is_depth_stencil()
                            || !canvas.usage.contains(CanvasUsage::DEPTH_STENCIL_ATTACHMENT)
                        {
                            return Err(RenderError::InvalidInput(format!(
                                "graphics pass '{}' depth/stencil attachment '{}' must be a depth/stencil canvas with DEPTH_STENCIL_ATTACHMENT usage",
                                pass.name, canvas.name
                            )));
                        }
                    }
                }
            }

            for buf_binding in &pass.buffer_accesses {
                if !buf_binding.buffer.is_valid() {
                    return Err(RenderError::InvalidInput(format!(
                        "pass '{}' declares invalid BindlessBufferHandle in buffer_accesses",
                        pass.name
                    )));
                }
            }

            for cmd in &pass.commands {
                match (pass.kind, cmd) {
                    (PassKind::Graphics, PassCommand::Draw(draw)) => {
                        let Some(pipeline) = self.pipelines.get(draw.pipeline.raw() as usize)
                        else {
                            return Err(RenderError::InvalidInput(format!(
                                "graphics pass '{}' references out-of-bounds pipeline {}",
                                pass.name,
                                draw.pipeline.raw()
                            )));
                        };
                        if !matches!(pipeline, ShaderPipelineDesc::Graphics(_)) {
                            return Err(RenderError::InvalidInput(format!(
                                "graphics pass '{}' cannot bind compute pipeline {}",
                                pass.name,
                                draw.pipeline.raw()
                            )));
                        }
                        validate_push_constants(
                            &pass.name,
                            &draw.push_constants,
                            pipeline.push_constant_size(),
                        )?;
                    }
                    (PassKind::Compute, PassCommand::DispatchCompute(dispatch)) => {
                        let Some(pipeline) = self.pipelines.get(dispatch.pipeline.raw() as usize)
                        else {
                            return Err(RenderError::InvalidInput(format!(
                                "compute pass '{}' references out-of-bounds pipeline {}",
                                pass.name,
                                dispatch.pipeline.raw()
                            )));
                        };
                        if !matches!(pipeline, ShaderPipelineDesc::Compute(_)) {
                            return Err(RenderError::InvalidInput(format!(
                                "compute pass '{}' cannot bind graphics pipeline {}",
                                pass.name,
                                dispatch.pipeline.raw()
                            )));
                        }
                        validate_push_constants(
                            &pass.name,
                            &dispatch.push_constants,
                            pipeline.push_constant_size(),
                        )?;
                    }
                    (PassKind::Compute, PassCommand::DispatchComputeIndirect(dispatch)) => {
                        let Some(pipeline) = self.pipelines.get(dispatch.pipeline.raw() as usize)
                        else {
                            return Err(RenderError::InvalidInput(format!(
                                "compute pass '{}' references out-of-bounds pipeline {}",
                                pass.name,
                                dispatch.pipeline.raw()
                            )));
                        };
                        if !matches!(pipeline, ShaderPipelineDesc::Compute(_)) {
                            return Err(RenderError::InvalidInput(format!(
                                "compute pass '{}' cannot bind graphics pipeline {}",
                                pass.name,
                                dispatch.pipeline.raw()
                            )));
                        }
                        if !dispatch.indirect_buffer.is_valid() {
                            return Err(RenderError::InvalidInput(format!(
                                "compute pass '{}' DispatchComputeIndirect requires a valid indirect_buffer",
                                pass.name
                            )));
                        }
                        if !dispatch.offset_bytes.is_multiple_of(4) {
                            return Err(RenderError::InvalidInput(format!(
                                "compute pass '{}' DispatchComputeIndirect offset_bytes ({}) must be 4-byte aligned",
                                pass.name, dispatch.offset_bytes
                            )));
                        }
                        validate_push_constants(
                            &pass.name,
                            &dispatch.push_constants,
                            pipeline.push_constant_size(),
                        )?;
                    }
                    (
                        PassKind::Graphics,
                        PassCommand::DispatchCompute(_) | PassCommand::DispatchComputeIndirect(_),
                    ) => {
                        return Err(RenderError::InvalidInput(format!(
                            "graphics pass '{}' cannot execute DispatchCompute command",
                            pass.name
                        )));
                    }
                    (PassKind::Compute, PassCommand::Draw(_)) => {
                        return Err(RenderError::InvalidInput(format!(
                            "compute pass '{}' cannot execute Draw command",
                            pass.name
                        )));
                    }
                }
            }
        }

        Ok(())
    }
}

fn validate_push_constants(
    pass_name: &str,
    push_constants: &[u8],
    max_bytes: u32,
) -> RenderResult<()> {
    if push_constants.len() > max_bytes as usize {
        return Err(RenderError::InvalidInput(format!(
            "pass '{}' push_constants size ({}) exceeds pipeline push_constant_size ({})",
            pass_name,
            push_constants.len(),
            max_bytes
        )));
    }
    if !push_constants.len().is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "pass '{}' push_constants size ({}) must be 4-byte aligned",
            pass_name,
            push_constants.len()
        )));
    }
    Ok(())
}

pub trait RenderStrategy: Send + 'static {
    fn name(&self) -> &str;

    fn output_color_contract(&self) -> OutputColorContract {
        OutputColorContract::SrgbEncodedUnorm8
    }

    fn on_resize(&mut self, _width: u32, _height: u32) {}

    fn on_detach(&mut self) {}

    fn build_frame_plan(&mut self, input: &StrategyFrameInput) -> RenderResult<StrategyFramePlan>;
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{CullMode, FrontFace, RenderLayerMask};

    use super::{OutputColorContract, RenderStrategy, StrategyFrameInput, StrategyFramePlan};
    use crate::contract::pass_desc::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        ColorAttachmentDesc, DispatchComputeCommand, DrawCommand, DrawPrimitive, LoadOp,
        PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding, StoreOp,
    };
    use crate::contract::shader_pipeline::{
        BlendState, ComputePipelineDesc, DepthState, GraphicsPipelineDesc, PolygonMode,
        PrimitiveTopology, ShaderModuleDesc, ShaderPipelineDesc, ShaderReflectionDesc, ShaderStage,
        StencilState, VertexInputLayout,
    };
    use crate::error::RenderResult;

    struct MinimalCustomStrategy {
        resized_to: Option<(u32, u32)>,
    }

    impl RenderStrategy for MinimalCustomStrategy {
        fn name(&self) -> &str {
            "minimal_custom_stylized"
        }

        fn on_resize(&mut self, width: u32, height: u32) {
            self.resized_to = Some((width, height));
        }

        fn build_frame_plan(
            &mut self,
            input: &StrategyFrameInput,
        ) -> RenderResult<StrategyFramePlan> {
            let output_desc = CanvasDesc {
                name: input.output_canvas_name.clone(),
                format: input.output_format,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
            };
            let mut plan = StrategyFramePlan::new(output_desc);
            let output_id = plan.output_canvas;

            let history_id = plan.add_canvas(CanvasDesc {
                name: "temporal_history".to_owned(),
                format: CanvasFormat::Rgba16Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::FULL_VIEWPORT,
                mip_levels: 1,
                msaa_samples: 1,
                lifetime: CanvasLifetime::History,
                usage: CanvasUsage::STORAGE | CanvasUsage::SAMPLED,
            });

            let compute_pso = plan.add_pipeline(ShaderPipelineDesc::Compute(ComputePipelineDesc {
                compute_shader: ShaderModuleDesc {
                    stage: ShaderStage::Compute,
                    entry_point: "cs_main".to_owned(),
                    spirv_words: vec![0x0723_0203, 0x0001_0500],
                    source_label: "stylized_sim.comp".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: 0,
                        workgroup_size: [8, 8, 1],
                        bindings: Vec::new(),
                    },
                },
                workgroup_size: [8, 8, 1],
                push_constant_size: 0,
            }));

            let graphics_pso =
                plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                    vertex_shader: ShaderModuleDesc {
                        stage: ShaderStage::Vertex,
                        entry_point: "vs_main".to_owned(),
                        spirv_words: vec![0x0723_0203, 0x0001_0500],
                        source_label: "stylized_pass.vert".to_owned(),
                        reflection: ShaderReflectionDesc::default(),
                    },
                    fragment_shader: Some(ShaderModuleDesc {
                        stage: ShaderStage::Fragment,
                        entry_point: "fs_main".to_owned(),
                        spirv_words: vec![0x0723_0203, 0x0001_0500],
                        source_label: "stylized_pass.frag".to_owned(),
                        reflection: ShaderReflectionDesc::default(),
                    }),
                    vertex_layout: VertexInputLayout::default(),
                    topology: PrimitiveTopology::TriangleList,
                    polygon_mode: PolygonMode::Fill,
                    cull_mode: CullMode::Back,
                    front_face: FrontFace::CounterClockwise,
                    depth_state: DepthState::DISABLED,
                    stencil_state: StencilState::default(),
                    blend_states: vec![BlendState::OPAQUE],
                    color_formats: vec![input.output_format],
                    depth_stencil_format: None,
                    msaa_samples: 1,
                    push_constant_size: 0,
                }));

            plan.add_pass(PassDesc {
                name: "history_compute".to_owned(),
                kind: PassKind::Compute,
                accesses: vec![PassResourceBinding {
                    canvas: history_id,
                    access: PassResourceAccess::StorageWrite,
                }],
                buffer_accesses: Vec::new(),
                color_attachments: Vec::new(),
                depth_stencil_attachment: None,
                side_effect: false,
                capture_output: false,
                commands: vec![PassCommand::DispatchCompute(DispatchComputeCommand {
                    pipeline: compute_pso,
                    push_constants: Vec::new(),
                    group_count: [
                        input.viewport_width.div_ceil(8),
                        input.viewport_height.div_ceil(8),
                        1,
                    ],
                })],
            });

            plan.add_pass(PassDesc {
                name: "composite_output".to_owned(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: history_id,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: output_id,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                buffer_accesses: Vec::new(),
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: output_id,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: true,
                capture_output: true,
                commands: vec![
                    PassCommand::Draw(DrawCommand {
                        pipeline: graphics_pso,
                        push_constants: Vec::new(),
                        primitive: DrawPrimitive::FilteredInstances {
                            layer_mask: RenderLayerMask::DEFAULT | RenderLayerMask::layer(2),
                            material_override: None,
                        },
                    }),
                    PassCommand::Draw(DrawCommand {
                        pipeline: graphics_pso,
                        push_constants: Vec::new(),
                        primitive: DrawPrimitive::FullscreenTriangle,
                    }),
                ],
            });

            plan.validate()?;
            Ok(plan)
        }
    }

    #[test]
    fn custom_render_strategy_builds_valid_hybrid_compute_and_graphics_plan() {
        let mut strategy: Box<dyn RenderStrategy> =
            Box::new(MinimalCustomStrategy { resized_to: None });
        assert_eq!(strategy.name(), "minimal_custom_stylized");
        assert_eq!(
            strategy.output_color_contract(),
            OutputColorContract::SrgbEncodedUnorm8
        );
        strategy.on_resize(640, 360);

        let input = StrategyFrameInput::new(640, 360);
        let plan = strategy
            .build_frame_plan(&input)
            .expect("custom strategy plan must validate");
        assert_eq!(plan.canvases.len(), 2);
        assert_eq!(plan.pipelines.len(), 2);
        assert_eq!(plan.passes.len(), 2);

        let json = serde_json::to_string(&plan).expect("serialize plan");
        let decoded: StrategyFramePlan = serde_json::from_str(&json).expect("deserialize plan");
        assert_eq!(decoded, plan);
    }

    #[test]
    fn frame_plan_validation_rejects_mismatched_pass_commands_and_attachments() {
        let mut strategy = MinimalCustomStrategy { resized_to: None };
        let input = StrategyFrameInput::new(320, 180);
        let base_plan = strategy.build_frame_plan(&input).expect("valid base plan");

        let mut bad_cmd = base_plan.clone();
        let draw_cmd = bad_cmd.passes[1].commands[0].clone();
        bad_cmd.passes[0].commands.push(draw_cmd);
        assert!(bad_cmd.validate().is_err());

        let mut bad_history = base_plan.clone();
        bad_history.passes[0].accesses.push(PassResourceBinding {
            canvas: bad_history.output_canvas,
            access: PassResourceAccess::HistoryPreviousRead,
        });
        assert!(bad_history.validate().is_err());

        let mut bad_push = base_plan;
        if let PassCommand::Draw(ref mut draw) = bad_push.passes[1].commands[0] {
            draw.push_constants = vec![1, 2, 3, 4];
        }
        assert!(bad_push.validate().is_err());
    }

    #[test]
    fn strategy_frame_input_history_and_jitter_deserialize_backward_compatibly() {
        let base = StrategyFrameInput::new(1280, 720);
        assert_eq!(base.prev_view_proj, None);
        assert_eq!(base.jitter_ndc, [0.0, 0.0]);
        assert_eq!(base.prev_jitter_ndc, [0.0, 0.0]);
        assert!(!base.has_valid_camera_history());

        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let with_hist = base
            .clone()
            .with_prev_view_proj(Some(identity))
            .with_jitter_ndc([0.001, -0.002], [-0.001, 0.002]);
        assert!(with_hist.has_valid_camera_history());
        assert_eq!(with_hist.jitter_ndc, [0.001, -0.002]);
        assert_eq!(with_hist.prev_jitter_ndc, [-0.001, 0.002]);

        let mut legacy_val = serde_json::to_value(&base).expect("serialize input");
        let obj = legacy_val.as_object_mut().expect("object");
        obj.remove("prev_view_proj");
        obj.remove("jitter_ndc");
        obj.remove("prev_jitter_ndc");
        obj.remove("viewport_role");
        obj.remove("scene_domain_id");
        let decoded: StrategyFrameInput =
            serde_json::from_value(legacy_val).expect("deserialize legacy input");
        assert_eq!(decoded.prev_view_proj, None);
        assert_eq!(decoded.jitter_ndc, [0.0, 0.0]);
        assert_eq!(decoded.prev_jitter_ndc, [0.0, 0.0]);
        assert_eq!(decoded.viewport_role, super::ViewportRole::Primary);
        assert_eq!(decoded.scene_domain_id, 0);

        let routed = base
            .with_viewport_role(super::ViewportRole::Secondary)
            .with_scene_domain_id(42);
        assert!(routed.viewport_role.is_secondary());
        assert_eq!(routed.scene_domain_id, 42);
    }
}
