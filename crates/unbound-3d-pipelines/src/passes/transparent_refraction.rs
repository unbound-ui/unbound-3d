use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{
    CullMode, FrontFace, HeightFogConfig, PbrMaterial, PbrVertex, RenderLayerMask,
};
use unbound_3d_render::{
    BlendState, CanvasFormat, CanvasId, ColorAttachmentDesc, CompareOp, DepthState,
    DepthStencilAttachmentDesc, DrawCommand, DrawPrimitive, DrawSortMode, GraphicsPipelineDesc,
    LoadOp, PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode,
    PrimitiveTopology, RenderError, RenderPassBucket, RenderResult, ShaderBindingDesc,
    ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle,
    ShaderReflectionDesc, ShaderStage, SortedInstanceMetadata, StencilState, StoreOp,
    StrategyFramePlan, VertexAttributeDesc, VertexAttributeFormat, VertexBindingDesc,
    VertexInputLayout,
};

use crate::passes::transparent_shaders_spv::{
    TRANSPARENT_REFRACTION_FRAG_SPV, TRANSPARENT_REFRACTION_VERT_SPV,
};

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct TransparentRefractionPushConstants {
    pub mvp: [[f32; 4]; 4],
    pub base_color: [f32; 4],
    pub refraction_params: [f32; 4],
    pub fog_color_density: [f32; 4],
    pub fog_height_params: [f32; 4],
}

const _: () = assert!(size_of::<TransparentRefractionPushConstants>() == 128);

#[must_use]
pub fn transparent_pbr_vertex_layout() -> VertexInputLayout {
    VertexInputLayout {
        bindings: vec![VertexBindingDesc {
            binding: 0,
            stride: size_of::<PbrVertex>() as u32,
            per_instance: false,
        }],
        attributes: vec![
            VertexAttributeDesc {
                location: 0,
                binding: 0,
                offset: offset_of!(PbrVertex, position) as u32,
                format: VertexAttributeFormat::Float3,
            },
            VertexAttributeDesc {
                location: 1,
                binding: 0,
                offset: offset_of!(PbrVertex, normal) as u32,
                format: VertexAttributeFormat::Float3,
            },
            VertexAttributeDesc {
                location: 2,
                binding: 0,
                offset: offset_of!(PbrVertex, color) as u32,
                format: VertexAttributeFormat::Float3,
            },
        ],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransparentRefractionMaterialParams {
    pub base_color: [f32; 4],
    pub transmission: f32,
    pub ior: f32,
    pub thickness: f32,
}

impl Default for TransparentRefractionMaterialParams {
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 0.5],
            transmission: 0.0,
            ior: 1.5,
            thickness: 0.0,
        }
    }
}

impl TransparentRefractionMaterialParams {
    #[must_use]
    pub fn from_pbr_material(material: &PbrMaterial) -> Self {
        Self {
            base_color: material.base_color,
            transmission: material.clamped_transmission(),
            ior: material.clamped_ior(),
            thickness: material.clamped_thickness(),
        }
        .sanitized()
    }

    #[must_use]
    pub fn sanitized(self) -> Self {
        let base_color = [
            sanitize_non_negative(self.base_color[0], 1.0),
            sanitize_non_negative(self.base_color[1], 1.0),
            sanitize_non_negative(self.base_color[2], 1.0),
            sanitize_clamped(self.base_color[3], 0.0, 1.0, 0.5),
        ];
        Self {
            base_color,
            transmission: sanitize_clamped(self.transmission, 0.0, 1.0, 0.0),
            ior: sanitize_clamped(self.ior, 1.0, 3.0, 1.5),
            thickness: sanitize_non_negative(self.thickness, 0.0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransparentHeightFogHook {
    pub enabled: bool,
    pub fog_color: [f32; 3],
    pub density: f32,
    pub height_falloff: f32,
    pub base_height: f32,
    pub start_distance: f32,
    pub max_opacity: f32,
}

impl Default for TransparentHeightFogHook {
    fn default() -> Self {
        Self::disabled()
    }
}

impl TransparentHeightFogHook {
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            fog_color: [0.65, 0.75, 0.88],
            density: 0.0,
            height_falloff: 0.15,
            base_height: 0.0,
            start_distance: 5.0,
            max_opacity: 1.0,
        }
    }

    #[must_use]
    pub fn from_height_fog_config(config: &HeightFogConfig) -> Self {
        let clean = config.sanitized();
        Self {
            enabled: clean.enabled,
            fog_color: clean.fog_color,
            density: if clean.enabled { clean.density } else { 0.0 },
            height_falloff: clean.height_falloff,
            base_height: clean.base_height,
            start_distance: clean.start_distance,
            max_opacity: clean.max_opacity,
        }
    }

    #[must_use]
    pub fn to_shader_vectors(self) -> ([f32; 4], [f32; 4]) {
        if !self.enabled {
            return ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]);
        }
        let density = sanitize_clamped(self.density, 0.0, 10.0, 0.0);
        let fog_color_density = [
            sanitize_non_negative(self.fog_color[0], 0.65),
            sanitize_non_negative(self.fog_color[1], 0.75),
            sanitize_non_negative(self.fog_color[2], 0.88),
            density,
        ];
        let fog_height_params = [
            sanitize_clamped(self.height_falloff, 0.0, 10.0, 0.15),
            if self.base_height.is_finite() {
                self.base_height
            } else {
                0.0
            },
            sanitize_non_negative(self.start_distance, 0.0),
            sanitize_clamped(self.max_opacity, 0.0, 1.0, 1.0),
        ];
        (fog_color_density, fog_height_params)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransparentRefractionConfig {
    pub pass_name: String,
    pub color_format: CanvasFormat,
    pub depth_format: CanvasFormat,
    pub layer_mask: RenderLayerMask,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub reverse_z: bool,
    pub side_effect: bool,
    pub capture_output: bool,
}

impl Default for TransparentRefractionConfig {
    fn default() -> Self {
        Self::standard(RenderLayerMask::ALL)
    }
}

impl TransparentRefractionConfig {
    #[must_use]
    pub fn standard(layer_mask: RenderLayerMask) -> Self {
        Self {
            pass_name: "transparent_refraction".to_owned(),
            color_format: CanvasFormat::Rgba16Float,
            depth_format: CanvasFormat::D32Float,
            layer_mask,
            cull_mode: CullMode::None,
            front_face: FrontFace::CounterClockwise,
            reverse_z: true,
            side_effect: false,
            capture_output: true,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "transparent refraction pass_name must not be empty".to_owned(),
            ));
        }
        if self.color_format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "transparent refraction color_format {:?} must be a color format",
                self.color_format
            )));
        }
        if !self.depth_format.has_depth() {
            return Err(RenderError::InvalidInput(format!(
                "transparent refraction depth_format {:?} must be a depth format",
                self.depth_format
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransparentDrawInput {
    pub layer_mask: RenderLayerMask,
    pub world_position: [f32; 3],
    pub mvp: [[f32; 4]; 4],
    pub material: TransparentRefractionMaterialParams,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransparentRefractionOutputs {
    pub pass_name: String,
    pub color_canvas: CanvasId,
    pub pipeline: ShaderPipelineHandle,
}

#[derive(Debug, Clone)]
pub struct TransparentRefractionPart {
    config: TransparentRefractionConfig,
}

impl TransparentRefractionPart {
    pub fn new(config: TransparentRefractionConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &TransparentRefractionConfig {
        &self.config
    }

    #[must_use]
    pub fn has_transparent_instances(&self, instances: &[SortedInstanceMetadata]) -> bool {
        instances
            .iter()
            .any(|item| item.pass_bucket == RenderPassBucket::Transparent)
    }

    #[must_use]
    pub fn build_push_constants(
        &self,
        mvp: [[f32; 4]; 4],
        material: TransparentRefractionMaterialParams,
        height_fog: TransparentHeightFogHook,
    ) -> TransparentRefractionPushConstants {
        let clean_mat = material.sanitized();
        let depth_sign = if self.config.reverse_z { 1.0 } else { -1.0 };
        let (fog_color_density, fog_height_params) = height_fog.to_shader_vectors();
        TransparentRefractionPushConstants {
            mvp,
            base_color: clean_mat.base_color,
            refraction_params: [
                clean_mat.transmission,
                clean_mat.ior,
                clean_mat.thickness,
                depth_sign,
            ],
            fog_color_density,
            fog_height_params,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "transparent refraction pass requires explicit color/depth/snapshot canvases, transform, material, fog hook and skip flag"
    )]
    pub fn attach_if_needed(
        &self,
        plan: &mut StrategyFramePlan,
        color_target: CanvasId,
        depth_target: CanvasId,
        scene_color_copy: CanvasId,
        sampled_depth_canvas: CanvasId,
        mvp: [[f32; 4]; 4],
        material: TransparentRefractionMaterialParams,
        height_fog: TransparentHeightFogHook,
        has_transparent_instances: bool,
    ) -> RenderResult<Option<TransparentRefractionOutputs>> {
        if !has_transparent_instances {
            return Ok(None);
        }
        self.attach(
            plan,
            color_target,
            depth_target,
            scene_color_copy,
            sampled_depth_canvas,
            mvp,
            material,
            height_fog,
        )
        .map(Some)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "explicit canvas bindings keep pass wiring transparent and free of hidden global state"
    )]
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        color_target: CanvasId,
        depth_target: CanvasId,
        scene_color_copy: CanvasId,
        sampled_depth_canvas: CanvasId,
        mvp: [[f32; 4]; 4],
        material: TransparentRefractionMaterialParams,
        height_fog: TransparentHeightFogHook,
    ) -> RenderResult<TransparentRefractionOutputs> {
        if !color_target.is_valid()
            || !depth_target.is_valid()
            || !scene_color_copy.is_valid()
            || !sampled_depth_canvas.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "transparent refraction requires valid color_target, depth_target, scene_color_copy and sampled_depth_canvas"
                    .to_owned(),
            ));
        }
        if color_target == scene_color_copy {
            return Err(RenderError::InvalidInput(
                "transparent refraction color_target and scene_color_copy must be distinct canvases"
                    .to_owned(),
            ));
        }
        if depth_target == sampled_depth_canvas {
            return Err(RenderError::InvalidInput(
                "transparent refraction depth_target (DepthStencilRead) and sampled_depth_canvas (SampledRead) must be distinct canvases"
                    .to_owned(),
            ));
        }

        let depth_state = if self.config.reverse_z {
            DepthState::REVERSE_Z_READ_ONLY
        } else {
            DepthState {
                test_enabled: true,
                write_enabled: false,
                compare_op: CompareOp::LessOrEqual,
            }
        };

        let push_size = size_of::<TransparentRefractionPushConstants>() as u32;
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: TRANSPARENT_REFRACTION_VERT_SPV.to_vec(),
                source_label: "transparent_refraction.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "main".to_owned(),
                spirv_words: TRANSPARENT_REFRACTION_FRAG_SPV.to_vec(),
                source_label: "transparent_refraction.frag".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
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
                            kind: ShaderBindingKind::Sampler,
                            count: 1,
                            stage_mask: 0b010,
                        },
                    ],
                },
            }),
            vertex_layout: transparent_pbr_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: self.config.cull_mode,
            front_face: self.config.front_face,
            depth_state,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::ALPHA_BLEND],
            color_formats: vec![self.config.color_format],
            depth_stencil_format: Some(self.config.depth_format),
            msaa_samples: 1,
            push_constant_size: push_size,
        }));

        let push_payload = self.build_push_constants(mvp, material, height_fog);

        plan.add_pass(PassDesc {
            name: self.config.pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_color_copy,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: sampled_depth_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: color_target,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth_target,
                    access: PassResourceAccess::DepthStencilRead,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: color_target,
                load_op: LoadOp::Load,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_target,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: true,
            }),
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline,
                push_constants: bytemuck::bytes_of(&push_payload).to_vec(),
                primitive: DrawPrimitive::filtered_sorted_instances(
                    self.config.layer_mask,
                    None,
                    Some(RenderPassBucket::Transparent),
                    DrawSortMode::BackToFront,
                ),
            })],
        });

        Ok(TransparentRefractionOutputs {
            pass_name: self.config.pass_name.clone(),
            color_canvas: color_target,
            pipeline,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "explicit canvas bindings, camera position and per-draw list keep multi-object sorting self-contained"
    )]
    pub fn attach_with_draws(
        &self,
        plan: &mut StrategyFramePlan,
        color_target: CanvasId,
        depth_target: CanvasId,
        scene_color_copy: CanvasId,
        sampled_depth_canvas: CanvasId,
        camera_position: [f32; 3],
        draws: &[TransparentDrawInput],
        height_fog: TransparentHeightFogHook,
    ) -> RenderResult<Option<TransparentRefractionOutputs>> {
        if draws.is_empty() {
            return Ok(None);
        }
        if !color_target.is_valid()
            || !depth_target.is_valid()
            || !scene_color_copy.is_valid()
            || !sampled_depth_canvas.is_valid()
        {
            return Err(RenderError::InvalidInput(
                "transparent refraction requires valid color_target, depth_target, scene_color_copy and sampled_depth_canvas"
                    .to_owned(),
            ));
        }
        if color_target == scene_color_copy {
            return Err(RenderError::InvalidInput(
                "transparent refraction color_target and scene_color_copy must be distinct canvases"
                    .to_owned(),
            ));
        }
        if depth_target == sampled_depth_canvas {
            return Err(RenderError::InvalidInput(
                "transparent refraction depth_target (DepthStencilRead) and sampled_depth_canvas (SampledRead) must be distinct canvases"
                    .to_owned(),
            ));
        }

        let mut indexed: Vec<(usize, f32, &TransparentDrawInput)> = draws
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                let dx = item.world_position[0] - camera_position[0];
                let dy = item.world_position[1] - camera_position[1];
                let dz = item.world_position[2] - camera_position[2];
                let dist_sq = dx * dx + dy * dy + dz * dz;
                let safe_dist = if dist_sq.is_finite() { dist_sq } else { 0.0 };
                (idx, safe_dist, item)
            })
            .collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let depth_state = if self.config.reverse_z {
            DepthState::REVERSE_Z_READ_ONLY
        } else {
            DepthState {
                test_enabled: true,
                write_enabled: false,
                compare_op: CompareOp::LessOrEqual,
            }
        };

        let push_size = size_of::<TransparentRefractionPushConstants>() as u32;
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: TRANSPARENT_REFRACTION_VERT_SPV.to_vec(),
                source_label: "transparent_refraction.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "main".to_owned(),
                spirv_words: TRANSPARENT_REFRACTION_FRAG_SPV.to_vec(),
                source_label: "transparent_refraction.frag".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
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
                            kind: ShaderBindingKind::Sampler,
                            count: 1,
                            stage_mask: 0b010,
                        },
                    ],
                },
            }),
            vertex_layout: transparent_pbr_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: self.config.cull_mode,
            front_face: self.config.front_face,
            depth_state,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::ALPHA_BLEND],
            color_formats: vec![self.config.color_format],
            depth_stencil_format: Some(self.config.depth_format),
            msaa_samples: 1,
            push_constant_size: push_size,
        }));

        let commands = indexed
            .into_iter()
            .map(|(_, _, item)| {
                let push = self.build_push_constants(item.mvp, item.material, height_fog);
                PassCommand::Draw(DrawCommand {
                    pipeline,
                    push_constants: bytemuck::bytes_of(&push).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: item.layer_mask,
                        material_override: None,
                    },
                })
            })
            .collect();

        plan.add_pass(PassDesc {
            name: self.config.pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: scene_color_copy,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: sampled_depth_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: color_target,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth_target,
                    access: PassResourceAccess::DepthStencilRead,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: color_target,
                load_op: LoadOp::Load,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_target,
                depth_load_op: LoadOp::Load,
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: true,
            }),
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands,
        });

        Ok(Some(TransparentRefractionOutputs {
            pass_name: self.config.pass_name.clone(),
            color_canvas: color_target,
            pipeline,
        }))
    }
}

#[inline]
fn sanitize_clamped(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback
    }
}

#[inline]
fn sanitize_non_negative(value: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use unbound_3d_core::{AlphaMode, HeightFogConfig, PbrMaterial, RenderLayerMask};
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        DrawPrimitive, DrawSortMode, PassCommand, RenderPassBucket, SortedInstanceMetadata,
        StrategyFramePlan,
    };

    use super::{
        TransparentHeightFogHook, TransparentRefractionConfig, TransparentRefractionMaterialParams,
        TransparentRefractionPart,
    };
    use crate::passes::scene_snapshot::{SceneSnapshotConfig, SceneSnapshotPart};

    #[test]
    fn transparent_refraction_detects_bucket_and_skips_when_empty() {
        let part = TransparentRefractionPart::new(TransparentRefractionConfig::standard(
            RenderLayerMask::DEFAULT,
        ))
        .expect("valid transparent config");

        let opaque_only = [
            SortedInstanceMetadata::new(RenderPassBucket::Opaque, 100),
            SortedInstanceMetadata::new(RenderPassBucket::AlphaTest, 200),
        ];
        assert!(!part.has_transparent_instances(&opaque_only));

        let with_transparent = [
            opaque_only[0],
            SortedInstanceMetadata::new(RenderPassBucket::Transparent, 300),
        ];
        assert!(part.has_transparent_instances(&with_transparent));
    }

    #[test]
    fn transparent_refraction_attaches_sorted_back_to_front_pass_and_material_bridge() {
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

        let snapshot = SceneSnapshotPart::new(
            SceneSnapshotConfig::full_resolution().with_depth_snapshot(true),
        )
        .expect("snapshot part");
        let snap_out = snapshot
            .attach(&mut plan, hdr, Some(depth))
            .expect("attach snapshot");

        let mat = PbrMaterial {
            alpha_mode: AlphaMode::Blend,
            transmission: 0.85,
            ior: 1.52,
            thickness: 0.4,
            ..PbrMaterial::default()
        };
        let params = TransparentRefractionMaterialParams::from_pbr_material(&mat);
        assert!((params.transmission - 0.85).abs() < 1e-6);
        assert!((params.ior - 1.52).abs() < 1e-6);
        assert!((params.thickness - 0.4).abs() < 1e-6);

        let fog = TransparentHeightFogHook::from_height_fog_config(&HeightFogConfig {
            enabled: true,
            density: 0.05,
            ..HeightFogConfig::default()
        });
        let (fog_cd, _) = fog.to_shader_vectors();
        assert!((fog_cd[3] - 0.05).abs() < 1e-6);

        let part = TransparentRefractionPart::new(TransparentRefractionConfig::standard(
            RenderLayerMask::ALL,
        ))
        .expect("transparent part");

        assert!(
            part.attach(
                &mut plan,
                hdr,
                depth,
                snap_out.color_canvas,
                depth,
                Mat4::IDENTITY.to_cols_array_2d(),
                params,
                fog,
            )
            .is_err()
        );

        let out = part
            .attach(
                &mut plan,
                hdr,
                depth,
                snap_out.color_canvas,
                snap_out.depth_canvas.expect("depth snapshot canvas"),
                Mat4::IDENTITY.to_cols_array_2d(),
                params,
                fog,
            )
            .expect("attach transparent pass");
        assert_eq!(out.pass_name, "transparent_refraction");
        assert!(plan.validate().is_ok());

        let pass = plan.passes.last().expect("transparent pass present");
        match &pass.commands[0] {
            PassCommand::Draw(cmd) => match &cmd.primitive {
                DrawPrimitive::FilteredSortedInstances {
                    pass_bucket,
                    sort_mode,
                    ..
                } => {
                    assert_eq!(*pass_bucket, Some(RenderPassBucket::Transparent));
                    assert_eq!(*sort_mode, DrawSortMode::BackToFront);
                }
                other => panic!("expected FilteredSortedInstances, got {other:?}"),
            },
            other => panic!("expected Draw command, got {other:?}"),
        }
    }
}
