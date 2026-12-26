use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace, PbrVertex, RenderLayerMask, SurfaceShadingFlags};
use unbound_3d_render::{
    BindlessBufferHandle, BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat,
    CanvasId, CanvasLifetime, CanvasUsage, ColorAttachmentDesc, CompareOp, DepthState,
    DepthStencilAttachmentDesc, DrawCommand, DrawPrimitive, GpuInstanceData, GraphicsPipelineDesc,
    LoadOp, MeshId, PassBufferAccess, PassBufferBinding, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError,
    RenderResult, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc,
    ShaderStage, StencilFaceState, StencilOp, StencilState, StoreOp, StrategyFramePlan,
    VertexAttributeDesc, VertexAttributeFormat, VertexBindingDesc, VertexInputLayout,
};

pub use crate::passes::decal_cluster::STENCIL_RECEIVE_DECALS;
use crate::passes::decal_cluster::decal_stencil_write_state;
use crate::passes::hiz_occlusion_cull_spv::{
    PREPASS_INSTANCED_FRAG_SPV, PREPASS_INSTANCED_VERT_SPV,
};
use crate::passes::shaders_spv::{PREPASS_DEPTH_NORMAL_FRAG_SPV, PREPASS_DEPTH_NORMAL_VERT_SPV};
use crate::passes::standard_pbr_vertex_layout;

pub const STENCIL_STYLIZED_OUTLINE_EXCLUDE: u8 = 0x02;
pub const STENCIL_SHADING_MODEL_TAG: u8 = 0x0C;
pub const STENCIL_SHADING_MODEL_PBR: u8 = 0x00;
pub const STENCIL_SHADING_MODEL_TOON: u8 = 0x04;
pub const STENCIL_BIT_TABLE_ALL_USED: u8 =
    STENCIL_RECEIVE_DECALS | STENCIL_STYLIZED_OUTLINE_EXCLUDE | STENCIL_SHADING_MODEL_TAG;

#[must_use]
pub const fn stencil_write_bits(write_mask: u8, reference: u8) -> StencilState {
    let face = StencilFaceState {
        fail_op: StencilOp::Keep,
        pass_op: StencilOp::Replace,
        depth_fail_op: StencilOp::Keep,
        compare_op: CompareOp::Always,
        compare_mask: 0x00,
        write_mask,
        reference: reference & write_mask,
    };
    StencilState {
        enabled: true,
        front: face,
        back: face,
    }
}

#[must_use]
pub const fn stencil_test_bits_equal(compare_mask: u8, reference: u8) -> StencilState {
    let face = StencilFaceState {
        fail_op: StencilOp::Keep,
        pass_op: StencilOp::Keep,
        depth_fail_op: StencilOp::Keep,
        compare_op: CompareOp::Equal,
        compare_mask,
        write_mask: 0x00,
        reference: reference & compare_mask,
    };
    StencilState {
        enabled: true,
        front: face,
        back: face,
    }
}

#[must_use]
pub const fn stencil_outline_exclude_test_state() -> StencilState {
    stencil_test_bits_equal(STENCIL_STYLIZED_OUTLINE_EXCLUDE, 0x00)
}

#[must_use]
pub const fn stencil_shading_model_write_state(
    shading_model_bits: u8,
    receive_decals: bool,
    exclude_outline: bool,
) -> StencilState {
    let mut reference = shading_model_bits & STENCIL_SHADING_MODEL_TAG;
    if receive_decals {
        reference |= STENCIL_RECEIVE_DECALS;
    }
    if exclude_outline {
        reference |= STENCIL_STYLIZED_OUTLINE_EXCLUDE;
    }
    stencil_write_bits(STENCIL_BIT_TABLE_ALL_USED, reference)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrepassStencilWriteGroup {
    pub layer_mask: RenderLayerMask,
    pub write_mask: u8,
    pub reference: u8,
}

impl PrepassStencilWriteGroup {
    #[must_use]
    pub const fn new(layer_mask: RenderLayerMask, write_mask: u8, reference: u8) -> Self {
        Self {
            layer_mask,
            write_mask,
            reference: reference & write_mask,
        }
    }

    #[must_use]
    pub const fn for_surface(
        layer_mask: RenderLayerMask,
        shading_model_bits: u8,
        receive_decals: bool,
        exclude_outline: bool,
    ) -> Self {
        let mut reference = shading_model_bits & STENCIL_SHADING_MODEL_TAG;
        if receive_decals {
            reference |= STENCIL_RECEIVE_DECALS;
        }
        if exclude_outline {
            reference |= STENCIL_STYLIZED_OUTLINE_EXCLUDE;
        }
        Self {
            layer_mask,
            write_mask: STENCIL_BIT_TABLE_ALL_USED,
            reference,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct PrepassPushConstants {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct OctPrepassPushConstants {
    mvp: [[f32; 4]; 4],
    normal_col0_roughness: [f32; 4],
    normal_col1_flags: [f32; 4],
    normal_col2_pad: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct InstancedPrepassPushConstants {
    pub view_proj: [[f32; 4]; 4],
    pub default_roughness: f32,
    pub packed_surface_flags: f32,
    pub encoding_mode: u32,
    pub _pad0: u32,
}

const _: () = {
    assert!(size_of::<InstancedPrepassPushConstants>() == 80);
    assert!(size_of::<InstancedPrepassPushConstants>() <= 128);
    assert!(offset_of!(InstancedPrepassPushConstants, view_proj) == 0);
    assert!(offset_of!(InstancedPrepassPushConstants, default_roughness) == 64);
    assert!(offset_of!(InstancedPrepassPushConstants, packed_surface_flags) == 68);
    assert!(offset_of!(InstancedPrepassPushConstants, encoding_mode) == 72);
};

#[must_use]
pub fn instanced_prepass_vertex_layout() -> VertexInputLayout {
    VertexInputLayout {
        bindings: vec![
            VertexBindingDesc {
                binding: 0,
                stride: size_of::<PbrVertex>() as u32,
                per_instance: false,
            },
            VertexBindingDesc {
                binding: 1,
                stride: size_of::<GpuInstanceData>() as u32,
                per_instance: true,
            },
        ],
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
                location: 5,
                binding: 1,
                offset: offset_of!(GpuInstanceData, model_col0) as u32,
                format: VertexAttributeFormat::Float4,
            },
            VertexAttributeDesc {
                location: 6,
                binding: 1,
                offset: offset_of!(GpuInstanceData, model_col1) as u32,
                format: VertexAttributeFormat::Float4,
            },
            VertexAttributeDesc {
                location: 7,
                binding: 1,
                offset: offset_of!(GpuInstanceData, model_col2) as u32,
                format: VertexAttributeFormat::Float4,
            },
            VertexAttributeDesc {
                location: 8,
                binding: 1,
                offset: offset_of!(GpuInstanceData, model_col3) as u32,
                format: VertexAttributeFormat::Float4,
            },
            VertexAttributeDesc {
                location: 9,
                binding: 1,
                offset: offset_of!(GpuInstanceData, color_tint) as u32,
                format: VertexAttributeFormat::Float4,
            },
            VertexAttributeDesc {
                location: 10,
                binding: 1,
                offset: offset_of!(GpuInstanceData, material_params) as u32,
                format: VertexAttributeFormat::Float4,
            },
        ],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthNormalIndirectBucket {
    pub mesh_id: MeshId,
    pub indirect_buffer: BindlessBufferHandle,
    pub indirect_offset_bytes: u64,
    pub count_buffer: BindlessBufferHandle,
    pub count_offset_bytes: u64,
    pub max_draw_count: u32,
    pub stride_bytes: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DepthNormalPrepassTarget {
    ClearNewCanvases,
    LoadExisting {
        depth_canvas: CanvasId,
        normal_canvas: CanvasId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DepthNormalEncoding {
    #[default]
    LegacyRgb,
    OctahedralRoughnessFlags,
}

#[inline]
fn oct_wrap(v: [f32; 2]) -> [f32; 2] {
    let sx = if v[0] >= 0.0 { 1.0 } else { -1.0 };
    let sy = if v[1] >= 0.0 { 1.0 } else { -1.0 };
    [(1.0 - v[1].abs()) * sx, (1.0 - v[0].abs()) * sy]
}

#[must_use]
pub fn encode_octahedral_normal(world_normal: [f32; 3]) -> [f32; 2] {
    let len_sq = world_normal[0] * world_normal[0]
        + world_normal[1] * world_normal[1]
        + world_normal[2] * world_normal[2];
    let unit = if len_sq.is_finite() && len_sq > 1e-8 {
        let inv = len_sq.sqrt().recip();
        [
            world_normal[0] * inv,
            world_normal[1] * inv,
            world_normal[2] * inv,
        ]
    } else {
        [0.0, 1.0, 0.0]
    };
    let l1 = unit[0].abs() + unit[1].abs() + unit[2].abs();
    let p = if l1 > 1e-8 {
        [unit[0] / l1, unit[1] / l1, unit[2] / l1]
    } else {
        [0.0, 1.0, 0.0]
    };
    let oct = if p[2] >= 0.0 {
        [p[0], p[1]]
    } else {
        oct_wrap([p[0], p[1]])
    };
    [
        (oct[0] * 0.5 + 0.5).clamp(0.0, 1.0),
        (oct[1] * 0.5 + 0.5).clamp(0.0, 1.0),
    ]
}

#[must_use]
pub fn decode_octahedral_normal(encoded_oct: [f32; 2]) -> [f32; 3] {
    let fx = encoded_oct[0] * 2.0 - 1.0;
    let fy = encoded_oct[1] * 2.0 - 1.0;
    let mut nx = fx;
    let mut ny = fy;
    let nz = 1.0 - fx.abs() - fy.abs();
    let t = (-nz).max(0.0);
    nx += if nx >= 0.0 { -t } else { t };
    ny += if ny >= 0.0 { -t } else { t };
    let len_sq = nx * nx + ny * ny + nz * nz;
    if !len_sq.is_finite() || len_sq <= 1e-8 {
        return [0.0, 1.0, 0.0];
    }
    let inv = len_sq.sqrt().recip();
    [nx * inv, ny * inv, nz * inv]
}

#[inline]
#[must_use]
pub const fn pack_surface_shading_flags(flags: SurfaceShadingFlags) -> f32 {
    (flags.bits() & 0x3FF) as f32
}

#[inline]
#[must_use]
pub fn unpack_surface_shading_flags(packed: f32) -> SurfaceShadingFlags {
    if !packed.is_finite() || packed <= 0.0 {
        return SurfaceShadingFlags::EMPTY;
    }
    SurfaceShadingFlags::from_bits_truncate(((packed + 0.5) as u32) & 0x3FF)
}

const fn default_prepass_roughness() -> f32 {
    0.5
}

const fn default_prepass_surface_flags() -> SurfaceShadingFlags {
    SurfaceShadingFlags::DEFAULT_PBR
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DepthNormalPrepassConfig {
    pub pass_name: String,
    pub depth_canvas_name: String,
    pub normal_canvas_name: String,
    pub depth_format: CanvasFormat,
    pub normal_format: CanvasFormat,
    pub layer_mask: RenderLayerMask,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub reverse_z: bool,
    pub side_effect: bool,
    pub capture_output: bool,
    #[serde(default)]
    pub encoding: DepthNormalEncoding,
    #[serde(default = "default_prepass_roughness")]
    pub default_roughness: f32,
    #[serde(default = "default_prepass_surface_flags")]
    pub default_surface_flags: SurfaceShadingFlags,
    #[serde(default)]
    pub decal_receiver_mask: Option<RenderLayerMask>,
    #[serde(default)]
    pub stencil_write_groups: Vec<PrepassStencilWriteGroup>,
}

impl DepthNormalPrepassConfig {
    #[must_use]
    pub fn standard(layer_mask: RenderLayerMask) -> Self {
        Self {
            pass_name: "depth_normal_prepass".to_owned(),
            depth_canvas_name: "prepass_depth".to_owned(),
            normal_canvas_name: "prepass_normal".to_owned(),
            depth_format: CanvasFormat::D32Float,
            normal_format: CanvasFormat::Rgba16Float,
            layer_mask,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            reverse_z: true,
            side_effect: false,
            capture_output: true,
            encoding: DepthNormalEncoding::LegacyRgb,
            default_roughness: default_prepass_roughness(),
            default_surface_flags: default_prepass_surface_flags(),
            decal_receiver_mask: None,
            stencil_write_groups: Vec::new(),
        }
    }

    #[must_use]
    pub fn standard_with_stencil(layer_mask: RenderLayerMask) -> Self {
        let mut cfg = Self::standard(layer_mask);
        cfg.depth_format = CanvasFormat::D32FloatS8Uint;
        cfg
    }

    #[must_use]
    pub const fn with_decal_receiver_mask(mut self, mask: Option<RenderLayerMask>) -> Self {
        self.decal_receiver_mask = mask;
        self
    }

    #[must_use]
    pub fn with_stencil_write_groups(mut self, groups: Vec<PrepassStencilWriteGroup>) -> Self {
        self.stencil_write_groups = groups;
        self
    }

    #[must_use]
    pub fn octahedral(
        layer_mask: RenderLayerMask,
        default_roughness: f32,
        default_surface_flags: SurfaceShadingFlags,
    ) -> Self {
        let mut cfg = Self::standard(layer_mask);
        cfg.encoding = DepthNormalEncoding::OctahedralRoughnessFlags;
        cfg.default_roughness = default_roughness.clamp(0.0, 1.0);
        cfg.default_surface_flags = default_surface_flags;
        cfg
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "depth/normal prepass pass_name must not be empty".to_owned(),
            ));
        }
        if self.depth_canvas_name.is_empty() || self.normal_canvas_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "depth/normal prepass canvas names must not be empty".to_owned(),
            ));
        }
        if self.depth_canvas_name == self.normal_canvas_name {
            return Err(RenderError::InvalidInput(
                "depth_canvas_name and normal_canvas_name must be distinct".to_owned(),
            ));
        }
        if !self.depth_format.has_depth() {
            return Err(RenderError::InvalidInput(format!(
                "depth_format {:?} must be a depth canvas format",
                self.depth_format
            )));
        }
        if self.normal_format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "normal_format {:?} must be a color canvas format",
                self.normal_format
            )));
        }
        if self.decal_receiver_mask.is_some() && !self.depth_format.has_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "decal_receiver_mask requires a depth+stencil format (e.g. D32FloatS8Uint), got {:?}",
                self.depth_format
            )));
        }
        if !self.stencil_write_groups.is_empty() && !self.depth_format.has_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "stencil_write_groups requires a depth+stencil format (e.g. D32FloatS8Uint), got {:?}",
                self.depth_format
            )));
        }
        for (idx, group) in self.stencil_write_groups.iter().enumerate() {
            if group.write_mask == 0 || group.write_mask == 0xFF {
                return Err(RenderError::InvalidInput(format!(
                    "stencil_write_groups[{idx}] write_mask must be a targeted non-zero bitmask (< 0xFF), got 0x{:02X}",
                    group.write_mask
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthNormalPrepassOutputs {
    pub pass_name: String,
    pub depth_canvas: CanvasId,
    pub normal_canvas: CanvasId,
    pub pipeline: ShaderPipelineHandle,
}

#[derive(Debug, Clone)]
pub struct DepthNormalPrepassPart {
    config: DepthNormalPrepassConfig,
}

impl DepthNormalPrepassPart {
    pub fn new(config: DepthNormalPrepassConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &DepthNormalPrepassConfig {
        &self.config
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        view_proj: [[f32; 4]; 4],
        model: [[f32; 4]; 4],
    ) -> RenderResult<DepthNormalPrepassOutputs> {
        self.attach_with_surface(
            plan,
            view_proj,
            model,
            self.config.default_roughness,
            self.config.default_surface_flags,
        )
    }

    pub fn attach_with_surface(
        &self,
        plan: &mut StrategyFramePlan,
        view_proj: [[f32; 4]; 4],
        model: [[f32; 4]; 4],
        roughness: f32,
        surface_flags: SurfaceShadingFlags,
    ) -> RenderResult<DepthNormalPrepassOutputs> {
        let depth_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.depth_canvas_name.clone(),
            format: self.config.depth_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT
                | CanvasUsage::SAMPLED
                | CanvasUsage::TRANSFER_SRC,
        });

        let normal_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.normal_canvas_name.clone(),
            format: self.config.normal_format,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let depth_state = if self.config.reverse_z {
            DepthState::REVERSE_Z_READ_WRITE
        } else {
            DepthState {
                test_enabled: true,
                write_enabled: true,
                compare_op: CompareOp::LessOrEqual,
            }
        };

        let (vert_spv, frag_spv, vert_label, frag_label, push_size, push_bytes) =
            match self.config.encoding {
                DepthNormalEncoding::LegacyRgb => {
                    let payload = PrepassPushConstants { view_proj, model };
                    (
                        PREPASS_DEPTH_NORMAL_VERT_SPV,
                        PREPASS_DEPTH_NORMAL_FRAG_SPV,
                        "pluggable_prepass_depth_normal.vert",
                        "pluggable_prepass_depth_normal.frag",
                        core::mem::size_of::<PrepassPushConstants>() as u32,
                        bytemuck::bytes_of(&payload).to_vec(),
                    )
                }
                DepthNormalEncoding::OctahedralRoughnessFlags => {
                    let vp = Mat4::from_cols_array_2d(&view_proj);
                    let m = Mat4::from_cols_array_2d(&model);
                    let mvp = (vp * m).to_cols_array_2d();
                    let upper3 = Mat3::from_mat4(m);
                    let normal_mat = if upper3.determinant().abs() > 1e-8 {
                        upper3.inverse().transpose()
                    } else {
                        Mat3::IDENTITY
                    };
                    let c0 = normal_mat.x_axis;
                    let c1 = normal_mat.y_axis;
                    let c2 = normal_mat.z_axis;
                    let safe_rough = if roughness.is_finite() {
                        roughness.clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let payload = OctPrepassPushConstants {
                        mvp,
                        normal_col0_roughness: [c0.x, c0.y, c0.z, safe_rough],
                        normal_col1_flags: [
                            c1.x,
                            c1.y,
                            c1.z,
                            pack_surface_shading_flags(surface_flags),
                        ],
                        normal_col2_pad: [c2.x, c2.y, c2.z, 0.0],
                    };
                    (
                        PREPASS_OCT_VERT_SPV,
                        PREPASS_OCT_FRAG_SPV,
                        "pluggable_prepass_oct.vert",
                        "pluggable_prepass_oct.frag",
                        core::mem::size_of::<OctPrepassPushConstants>() as u32,
                        bytemuck::bytes_of(&payload).to_vec(),
                    )
                }
            };

        let make_pipeline_desc = |stencil_state: StencilState| {
            ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                vertex_shader: ShaderModuleDesc {
                    stage: ShaderStage::Vertex,
                    entry_point: "main".to_owned(),
                    spirv_words: vert_spv.to_vec(),
                    source_label: vert_label.to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: push_size,
                        workgroup_size: [0, 0, 0],
                        bindings: Vec::new(),
                    },
                },
                fragment_shader: Some(ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: frag_spv.to_vec(),
                    source_label: frag_label.to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: match self.config.encoding {
                            DepthNormalEncoding::LegacyRgb => 0,
                            DepthNormalEncoding::OctahedralRoughnessFlags => push_size,
                        },
                        workgroup_size: [0, 0, 0],
                        bindings: Vec::new(),
                    },
                }),
                vertex_layout: standard_pbr_vertex_layout(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: self.config.cull_mode,
                front_face: self.config.front_face,
                depth_state,
                stencil_state,
                blend_states: vec![BlendState::OPAQUE],
                color_formats: vec![self.config.normal_format],
                depth_stencil_format: Some(self.config.depth_format),
                msaa_samples: 1,
                push_constant_size: push_size,
            })
        };

        let (pipeline, commands) = if !self.config.stencil_write_groups.is_empty() {
            let mut draw_commands = Vec::with_capacity(self.config.stencil_write_groups.len());
            let mut primary_pipeline = None;
            for group in &self.config.stencil_write_groups {
                let effective_layers = self.config.layer_mask.intersection(group.layer_mask);
                if effective_layers.is_empty() {
                    continue;
                }
                let group_pipe = plan.add_pipeline(make_pipeline_desc(stencil_write_bits(
                    group.write_mask,
                    group.reference,
                )));
                primary_pipeline.get_or_insert(group_pipe);
                draw_commands.push(PassCommand::Draw(DrawCommand {
                    pipeline: group_pipe,
                    push_constants: push_bytes.clone(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: effective_layers,
                        material_override: None,
                    },
                }));
            }
            let primary = primary_pipeline
                .unwrap_or_else(|| plan.add_pipeline(make_pipeline_desc(StencilState::default())));
            (primary, draw_commands)
        } else if let Some(receiver_mask) = self.config.decal_receiver_mask {
            let receive_layers = self.config.layer_mask.intersection(receiver_mask);
            let exclude_layers = self.config.layer_mask.difference(receiver_mask);
            let mut draw_commands = Vec::with_capacity(2);
            let mut primary_pipeline = None;

            if !receive_layers.is_empty() {
                let recv_pipe =
                    plan.add_pipeline(make_pipeline_desc(decal_stencil_write_state(true)));
                primary_pipeline.get_or_insert(recv_pipe);
                draw_commands.push(PassCommand::Draw(DrawCommand {
                    pipeline: recv_pipe,
                    push_constants: push_bytes.clone(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: receive_layers,
                        material_override: None,
                    },
                }));
            }
            if !exclude_layers.is_empty() {
                let excl_pipe =
                    plan.add_pipeline(make_pipeline_desc(decal_stencil_write_state(false)));
                primary_pipeline.get_or_insert(excl_pipe);
                draw_commands.push(PassCommand::Draw(DrawCommand {
                    pipeline: excl_pipe,
                    push_constants: push_bytes.clone(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: exclude_layers,
                        material_override: None,
                    },
                }));
            }
            let primary = primary_pipeline
                .unwrap_or_else(|| plan.add_pipeline(make_pipeline_desc(StencilState::default())));
            (primary, draw_commands)
        } else {
            let single_pipe = plan.add_pipeline(make_pipeline_desc(StencilState::default()));
            (
                single_pipe,
                vec![PassCommand::Draw(DrawCommand {
                    pipeline: single_pipe,
                    push_constants: push_bytes,
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: self.config.layer_mask,
                        material_override: None,
                    },
                })],
            )
        };

        let clear_depth = if self.config.reverse_z { 0.0 } else { 1.0 };

        plan.add_pass(PassDesc {
            name: self.config.pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: normal_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth_canvas,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            buffer_accesses: Vec::new(),
            color_attachments: vec![ColorAttachmentDesc {
                canvas: normal_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_canvas,
                depth_load_op: LoadOp::Clear(clear_depth),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::Clear(0),
                stencil_store_op: StoreOp::Store,
                read_only: false,
            }),
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands,
        });

        Ok(DepthNormalPrepassOutputs {
            pass_name: self.config.pass_name.clone(),
            depth_canvas,
            normal_canvas,
            pipeline,
        })
    }

    #[must_use]
    pub const fn instanced_vert_spirv() -> &'static [u32] {
        PREPASS_INSTANCED_VERT_SPV
    }

    #[must_use]
    pub const fn instanced_frag_spirv() -> &'static [u32] {
        PREPASS_INSTANCED_FRAG_SPV
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attach_instanced_indirect_count(
        &self,
        plan: &mut StrategyFramePlan,
        pass_name: impl Into<String>,
        target: DepthNormalPrepassTarget,
        view_proj: [[f32; 4]; 4],
        instance_buffer: BindlessBufferHandle,
        buckets: &[DepthNormalIndirectBucket],
        roughness: f32,
        surface_flags: SurfaceShadingFlags,
    ) -> RenderResult<DepthNormalPrepassOutputs> {
        let pass_name = pass_name.into();
        if pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "instanced depth/normal prepass pass_name must not be empty".to_owned(),
            ));
        }
        if !instance_buffer.is_valid() {
            return Err(RenderError::InvalidInput(
                "instanced depth/normal prepass requires a valid instance_buffer handle".to_owned(),
            ));
        }

        let (depth_canvas, normal_canvas, load_existing) = match target {
            DepthNormalPrepassTarget::ClearNewCanvases => {
                let depth_canvas = plan.add_canvas(CanvasDesc {
                    name: self.config.depth_canvas_name.clone(),
                    format: self.config.depth_format,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::FULL_VIEWPORT,
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT
                        | CanvasUsage::SAMPLED
                        | CanvasUsage::TRANSFER_SRC,
                });
                let normal_canvas = plan.add_canvas(CanvasDesc {
                    name: self.config.normal_canvas_name.clone(),
                    format: self.config.normal_format,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::FULL_VIEWPORT,
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::COLOR_ATTACHMENT
                        | CanvasUsage::SAMPLED
                        | CanvasUsage::TRANSFER_SRC,
                });
                (depth_canvas, normal_canvas, false)
            }
            DepthNormalPrepassTarget::LoadExisting {
                depth_canvas,
                normal_canvas,
            } => {
                if !depth_canvas.is_valid() || !normal_canvas.is_valid() {
                    return Err(RenderError::InvalidInput(
                        "LoadExisting target requires valid depth_canvas and normal_canvas"
                            .to_owned(),
                    ));
                }
                (depth_canvas, normal_canvas, true)
            }
        };

        let depth_state = if self.config.reverse_z {
            DepthState::REVERSE_Z_READ_WRITE
        } else {
            DepthState {
                test_enabled: true,
                write_enabled: true,
                compare_op: CompareOp::LessOrEqual,
            }
        };

        let safe_rough = if roughness.is_finite() {
            roughness.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let encoding_mode = match self.config.encoding {
            DepthNormalEncoding::LegacyRgb => 0,
            DepthNormalEncoding::OctahedralRoughnessFlags => 1,
        };
        let payload = InstancedPrepassPushConstants {
            view_proj,
            default_roughness: safe_rough,
            packed_surface_flags: pack_surface_shading_flags(surface_flags),
            encoding_mode,
            _pad0: 0,
        };
        let push_size = size_of::<InstancedPrepassPushConstants>() as u32;
        let push_bytes = bytemuck::bytes_of(&payload).to_vec();

        let pipeline = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: PREPASS_INSTANCED_VERT_SPV.to_vec(),
                source_label: "pluggable_prepass_instanced.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "main".to_owned(),
                spirv_words: PREPASS_INSTANCED_FRAG_SPV.to_vec(),
                source_label: "pluggable_prepass_instanced.frag".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            }),
            vertex_layout: instanced_prepass_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: self.config.cull_mode,
            front_face: self.config.front_face,
            depth_state,
            stencil_state: match self.config.decal_receiver_mask {
                Some(mask) if self.config.depth_format.has_stencil() => {
                    decal_stencil_write_state(self.config.layer_mask.intersects(mask))
                }
                _ => StencilState::default(),
            },
            blend_states: vec![BlendState::OPAQUE],
            color_formats: vec![self.config.normal_format],
            depth_stencil_format: Some(self.config.depth_format),
            msaa_samples: 1,
            push_constant_size: push_size,
        }));

        let mut buffer_accesses = vec![PassBufferBinding::whole(
            instance_buffer,
            PassBufferAccess::VertexOrIndexRead,
        )];
        let mut commands = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            if !bucket.indirect_buffer.is_valid() || !bucket.count_buffer.is_valid() {
                return Err(RenderError::InvalidInput(
                    "DepthNormalIndirectBucket requires valid indirect_buffer and count_buffer"
                        .to_owned(),
                ));
            }
            if !buffer_accesses.iter().any(|b| {
                b.buffer == bucket.indirect_buffer
                    && b.access == PassBufferAccess::IndirectCommandRead
            }) {
                buffer_accesses.push(PassBufferBinding::whole(
                    bucket.indirect_buffer,
                    PassBufferAccess::IndirectCommandRead,
                ));
            }
            if !buffer_accesses.iter().any(|b| {
                b.buffer == bucket.count_buffer && b.access == PassBufferAccess::IndirectCommandRead
            }) {
                buffer_accesses.push(PassBufferBinding::whole(
                    bucket.count_buffer,
                    PassBufferAccess::IndirectCommandRead,
                ));
            }
            commands.push(PassCommand::Draw(DrawCommand {
                pipeline,
                push_constants: push_bytes.clone(),
                primitive: DrawPrimitive::IndirectCount {
                    mesh_id: bucket.mesh_id,
                    indirect_buffer: bucket.indirect_buffer,
                    indirect_offset_bytes: bucket.indirect_offset_bytes,
                    count_buffer: bucket.count_buffer,
                    count_offset_bytes: bucket.count_offset_bytes,
                    max_draw_count: bucket.max_draw_count,
                    stride_bytes: bucket.stride_bytes,
                },
            }));
        }

        let clear_depth = if self.config.reverse_z { 0.0 } else { 1.0 };
        let color_load_op = if load_existing {
            LoadOp::Load
        } else {
            LoadOp::Clear([0.0, 0.0, 0.0, 0.0])
        };
        let depth_load_op = if load_existing {
            LoadOp::Load
        } else {
            LoadOp::Clear(clear_depth)
        };
        let stencil_load_op = if load_existing {
            LoadOp::Load
        } else {
            LoadOp::Clear(0)
        };

        plan.add_pass(PassDesc {
            name: pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: normal_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth_canvas,
                    access: PassResourceAccess::DepthStencilWrite,
                },
            ],
            buffer_accesses,
            color_attachments: vec![ColorAttachmentDesc {
                canvas: normal_canvas,
                load_op: color_load_op,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_canvas,
                depth_load_op,
                depth_store_op: StoreOp::Store,
                stencil_load_op,
                stencil_store_op: StoreOp::Store,
                read_only: false,
            }),
            side_effect: self.config.side_effect,
            capture_output: self.config.capture_output,
            commands,
        });

        Ok(DepthNormalPrepassOutputs {
            pass_name,
            depth_canvas,
            normal_canvas,
            pipeline,
        })
    }
}

#[rustfmt::skip]
const PREPASS_OCT_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000047, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000a000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000013, 0x00000019,
    0x00000042, 0x00000044, 0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00060005, 0x0000000b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006,
    0x0000000b, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000000b, 0x00000001,
    0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000000b, 0x00000002, 0x435f6c67,
    0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000000b, 0x00000003, 0x435f6c67, 0x446c6c75,
    0x61747369, 0x0065636e, 0x00030005, 0x0000000d, 0x00000000, 0x00080005, 0x00000011, 0x5074634f,
    0x61706572, 0x75507373, 0x6f436873, 0x6174736e, 0x0073746e, 0x00040006, 0x00000011, 0x00000000,
    0x0070766d, 0x00090006, 0x00000011, 0x00000001, 0x6d726f6e, 0x635f6c61, 0x5f306c6f, 0x67756f72,
    0x73656e68, 0x00000073, 0x00080006, 0x00000011, 0x00000002, 0x6d726f6e, 0x635f6c61, 0x5f316c6f,
    0x67616c66, 0x00000073, 0x00070006, 0x00000011, 0x00000003, 0x6d726f6e, 0x635f6c61, 0x5f326c6f,
    0x00646170, 0x00030005, 0x00000013, 0x00006370, 0x00050005, 0x00000019, 0x705f6e69, 0x7469736f,
    0x006e6f69, 0x00050005, 0x00000025, 0x6d726f6e, 0x6d5f6c61, 0x00007461, 0x00070005, 0x00000042,
    0x5f74756f, 0x6c726f77, 0x6f6e5f64, 0x6c616d72, 0x00000000, 0x00050005, 0x00000044, 0x6e5f6e69,
    0x616d726f, 0x0000006c, 0x00030047, 0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000,
    0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048,
    0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b,
    0x00000004, 0x00030047, 0x00000011, 0x00000002, 0x00040048, 0x00000011, 0x00000000, 0x00000005,
    0x00050048, 0x00000011, 0x00000000, 0x00000007, 0x00000010, 0x00050048, 0x00000011, 0x00000000,
    0x00000023, 0x00000000, 0x00050048, 0x00000011, 0x00000001, 0x00000023, 0x00000040, 0x00050048,
    0x00000011, 0x00000002, 0x00000023, 0x00000050, 0x00050048, 0x00000011, 0x00000003, 0x00000023,
    0x00000060, 0x00040047, 0x00000019, 0x0000001e, 0x00000000, 0x00040047, 0x00000042, 0x0000001e,
    0x00000000, 0x00040047, 0x00000044, 0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009,
    0x00000001, 0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007,
    0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b,
    0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000000, 0x00040018, 0x00000010, 0x00000007, 0x00000004, 0x0006001e,
    0x00000011, 0x00000010, 0x00000007, 0x00000007, 0x00000007, 0x00040020, 0x00000012, 0x00000009,
    0x00000011, 0x0004003b, 0x00000012, 0x00000013, 0x00000009, 0x00040020, 0x00000014, 0x00000009,
    0x00000010, 0x00040017, 0x00000017, 0x00000006, 0x00000003, 0x00040020, 0x00000018, 0x00000001,
    0x00000017, 0x0004003b, 0x00000018, 0x00000019, 0x00000001, 0x0004002b, 0x00000006, 0x0000001b,
    0x3f800000, 0x00040020, 0x00000021, 0x00000003, 0x00000007, 0x00040018, 0x00000023, 0x00000017,
    0x00000003, 0x00040020, 0x00000024, 0x00000007, 0x00000023, 0x0004002b, 0x0000000e, 0x00000026,
    0x00000001, 0x00040020, 0x00000027, 0x00000009, 0x00000007, 0x0004002b, 0x0000000e, 0x0000002b,
    0x00000002, 0x0004002b, 0x0000000e, 0x0000002f, 0x00000003, 0x0004002b, 0x00000006, 0x00000033,
    0x00000000, 0x00040020, 0x00000041, 0x00000003, 0x00000017, 0x0004003b, 0x00000041, 0x00000042,
    0x00000003, 0x0004003b, 0x00000018, 0x00000044, 0x00000001, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000024, 0x00000025, 0x00000007,
    0x00050041, 0x00000014, 0x00000015, 0x00000013, 0x0000000f, 0x0004003d, 0x00000010, 0x00000016,
    0x00000015, 0x0004003d, 0x00000017, 0x0000001a, 0x00000019, 0x00050051, 0x00000006, 0x0000001c,
    0x0000001a, 0x00000000, 0x00050051, 0x00000006, 0x0000001d, 0x0000001a, 0x00000001, 0x00050051,
    0x00000006, 0x0000001e, 0x0000001a, 0x00000002, 0x00070050, 0x00000007, 0x0000001f, 0x0000001c,
    0x0000001d, 0x0000001e, 0x0000001b, 0x00050091, 0x00000007, 0x00000020, 0x00000016, 0x0000001f,
    0x00050041, 0x00000021, 0x00000022, 0x0000000d, 0x0000000f, 0x0003003e, 0x00000022, 0x00000020,
    0x00050041, 0x00000027, 0x00000028, 0x00000013, 0x00000026, 0x0004003d, 0x00000007, 0x00000029,
    0x00000028, 0x0008004f, 0x00000017, 0x0000002a, 0x00000029, 0x00000029, 0x00000000, 0x00000001,
    0x00000002, 0x00050041, 0x00000027, 0x0000002c, 0x00000013, 0x0000002b, 0x0004003d, 0x00000007,
    0x0000002d, 0x0000002c, 0x0008004f, 0x00000017, 0x0000002e, 0x0000002d, 0x0000002d, 0x00000000,
    0x00000001, 0x00000002, 0x00050041, 0x00000027, 0x00000030, 0x00000013, 0x0000002f, 0x0004003d,
    0x00000007, 0x00000031, 0x00000030, 0x0008004f, 0x00000017, 0x00000032, 0x00000031, 0x00000031,
    0x00000000, 0x00000001, 0x00000002, 0x00050051, 0x00000006, 0x00000034, 0x0000002a, 0x00000000,
    0x00050051, 0x00000006, 0x00000035, 0x0000002a, 0x00000001, 0x00050051, 0x00000006, 0x00000036,
    0x0000002a, 0x00000002, 0x00050051, 0x00000006, 0x00000037, 0x0000002e, 0x00000000, 0x00050051,
    0x00000006, 0x00000038, 0x0000002e, 0x00000001, 0x00050051, 0x00000006, 0x00000039, 0x0000002e,
    0x00000002, 0x00050051, 0x00000006, 0x0000003a, 0x00000032, 0x00000000, 0x00050051, 0x00000006,
    0x0000003b, 0x00000032, 0x00000001, 0x00050051, 0x00000006, 0x0000003c, 0x00000032, 0x00000002,
    0x00060050, 0x00000017, 0x0000003d, 0x00000034, 0x00000035, 0x00000036, 0x00060050, 0x00000017,
    0x0000003e, 0x00000037, 0x00000038, 0x00000039, 0x00060050, 0x00000017, 0x0000003f, 0x0000003a,
    0x0000003b, 0x0000003c, 0x00060050, 0x00000023, 0x00000040, 0x0000003d, 0x0000003e, 0x0000003f,
    0x0003003e, 0x00000025, 0x00000040, 0x0004003d, 0x00000023, 0x00000043, 0x00000025, 0x0004003d,
    0x00000017, 0x00000045, 0x00000044, 0x00050091, 0x00000017, 0x00000046, 0x00000043, 0x00000045,
    0x0003003e, 0x00000042, 0x00000046, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const PREPASS_OCT_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000009d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000007e, 0x00000087, 0x00000095,
    0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001cc, 0x00040005, 0x00000004,
    0x6e69616d, 0x00000000, 0x00060005, 0x0000000b, 0x5f74636f, 0x70617277, 0x32667628, 0x0000003b,
    0x00030005, 0x0000000a, 0x00000076, 0x00080005, 0x00000011, 0x6f636e65, 0x6f5f6564, 0x6e5f7463,
    0x616d726f, 0x6676286c, 0x00003b33, 0x00030005, 0x00000010, 0x0000006e, 0x00040005, 0x0000002c,
    0x5f6e656c, 0x00007173, 0x00040005, 0x00000030, 0x74696e75, 0x00006e5f, 0x00030005, 0x0000004a,
    0x0000316c, 0x00030005, 0x00000057, 0x00000070, 0x00030005, 0x00000063, 0x0074636f, 0x00040005,
    0x0000006d, 0x61726170, 0x0000006d, 0x00040005, 0x0000007c, 0x5f74636f, 0x00003130, 0x00060005,
    0x0000007e, 0x775f6e69, 0x646c726f, 0x726f6e5f, 0x006c616d, 0x00040005, 0x0000007f, 0x61726170,
    0x0000006d, 0x00050005, 0x00000082, 0x67756f72, 0x73656e68, 0x00000073, 0x00080005, 0x00000085,
    0x5074634f, 0x61706572, 0x75507373, 0x6f436873, 0x6174736e, 0x0073746e, 0x00040006, 0x00000085,
    0x00000000, 0x0070766d, 0x00090006, 0x00000085, 0x00000001, 0x6d726f6e, 0x635f6c61, 0x5f306c6f,
    0x67756f72, 0x73656e68, 0x00000073, 0x00080006, 0x00000085, 0x00000002, 0x6d726f6e, 0x635f6c61,
    0x5f316c6f, 0x67616c66, 0x00000073, 0x00070006, 0x00000085, 0x00000003, 0x6d726f6e, 0x635f6c61,
    0x5f326c6f, 0x00646170, 0x00030005, 0x00000087, 0x00006370, 0x00060005, 0x0000008f, 0x6b636170,
    0x665f6465, 0x7367616c, 0x00000000, 0x00050005, 0x00000095, 0x5f74756f, 0x66756267, 0x00726566,
    0x00040047, 0x0000007e, 0x0000001e, 0x00000000, 0x00030047, 0x00000085, 0x00000002, 0x00040048,
    0x00000085, 0x00000000, 0x00000005, 0x00050048, 0x00000085, 0x00000000, 0x00000007, 0x00000010,
    0x00050048, 0x00000085, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000085, 0x00000001,
    0x00000023, 0x00000040, 0x00050048, 0x00000085, 0x00000002, 0x00000023, 0x00000050, 0x00050048,
    0x00000085, 0x00000003, 0x00000023, 0x00000060, 0x00040047, 0x00000095, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007,
    0x00040021, 0x00000009, 0x00000007, 0x00000008, 0x00040017, 0x0000000d, 0x00000006, 0x00000003,
    0x00040020, 0x0000000e, 0x00000007, 0x0000000d, 0x00040021, 0x0000000f, 0x00000007, 0x0000000e,
    0x0004002b, 0x00000006, 0x00000013, 0x3f800000, 0x00040015, 0x00000019, 0x00000020, 0x00000000,
    0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000007, 0x00000006,
    0x0004002b, 0x00000006, 0x0000001e, 0x00000000, 0x00020014, 0x0000001f, 0x0004002b, 0x00000006,
    0x00000021, 0xbf800000, 0x0004002b, 0x00000019, 0x00000023, 0x00000001, 0x0004002b, 0x00000006,
    0x00000032, 0x322bcc77, 0x0006002c, 0x0000000d, 0x00000048, 0x0000001e, 0x00000013, 0x0000001e,
    0x0004002b, 0x00000019, 0x00000052, 0x00000002, 0x0004002b, 0x00000006, 0x00000073, 0x3f000000,
    0x00040020, 0x0000007d, 0x00000001, 0x0000000d, 0x0004003b, 0x0000007d, 0x0000007e, 0x00000001,
    0x00040017, 0x00000083, 0x00000006, 0x00000004, 0x00040018, 0x00000084, 0x00000083, 0x00000004,
    0x0006001e, 0x00000085, 0x00000084, 0x00000083, 0x00000083, 0x00000083, 0x00040020, 0x00000086,
    0x00000009, 0x00000085, 0x0004003b, 0x00000086, 0x00000087, 0x00000009, 0x00040015, 0x00000088,
    0x00000020, 0x00000001, 0x0004002b, 0x00000088, 0x00000089, 0x00000001, 0x0004002b, 0x00000019,
    0x0000008a, 0x00000003, 0x00040020, 0x0000008b, 0x00000009, 0x00000006, 0x0004002b, 0x00000088,
    0x00000090, 0x00000002, 0x00040020, 0x00000094, 0x00000003, 0x00000083, 0x0004003b, 0x00000094,
    0x00000095, 0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003b, 0x00000008, 0x0000007c, 0x00000007, 0x0004003b, 0x0000000e, 0x0000007f,
    0x00000007, 0x0004003b, 0x0000001b, 0x00000082, 0x00000007, 0x0004003b, 0x0000001b, 0x0000008f,
    0x00000007, 0x0004003d, 0x0000000d, 0x00000080, 0x0000007e, 0x0003003e, 0x0000007f, 0x00000080,
    0x00050039, 0x00000007, 0x00000081, 0x00000011, 0x0000007f, 0x0003003e, 0x0000007c, 0x00000081,
    0x00060041, 0x0000008b, 0x0000008c, 0x00000087, 0x00000089, 0x0000008a, 0x0004003d, 0x00000006,
    0x0000008d, 0x0000008c, 0x0008000c, 0x00000006, 0x0000008e, 0x00000001, 0x0000002b, 0x0000008d,
    0x0000001e, 0x00000013, 0x0003003e, 0x00000082, 0x0000008e, 0x00060041, 0x0000008b, 0x00000091,
    0x00000087, 0x00000090, 0x0000008a, 0x0004003d, 0x00000006, 0x00000092, 0x00000091, 0x0007000c,
    0x00000006, 0x00000093, 0x00000001, 0x00000028, 0x00000092, 0x0000001e, 0x0003003e, 0x0000008f,
    0x00000093, 0x00050041, 0x0000001b, 0x00000096, 0x0000007c, 0x0000001a, 0x0004003d, 0x00000006,
    0x00000097, 0x00000096, 0x00050041, 0x0000001b, 0x00000098, 0x0000007c, 0x00000023, 0x0004003d,
    0x00000006, 0x00000099, 0x00000098, 0x0004003d, 0x00000006, 0x0000009a, 0x00000082, 0x0004003d,
    0x00000006, 0x0000009b, 0x0000008f, 0x00070050, 0x00000083, 0x0000009c, 0x00000097, 0x00000099,
    0x0000009a, 0x0000009b, 0x0003003e, 0x00000095, 0x0000009c, 0x000100fd, 0x00010038, 0x00050036,
    0x00000007, 0x0000000b, 0x00000000, 0x00000009, 0x00030037, 0x00000008, 0x0000000a, 0x000200f8,
    0x0000000c, 0x0004003d, 0x00000007, 0x00000014, 0x0000000a, 0x0007004f, 0x00000007, 0x00000015,
    0x00000014, 0x00000014, 0x00000001, 0x00000000, 0x0006000c, 0x00000007, 0x00000016, 0x00000001,
    0x00000004, 0x00000015, 0x00050050, 0x00000007, 0x00000017, 0x00000013, 0x00000013, 0x00050083,
    0x00000007, 0x00000018, 0x00000017, 0x00000016, 0x00050041, 0x0000001b, 0x0000001c, 0x0000000a,
    0x0000001a, 0x0004003d, 0x00000006, 0x0000001d, 0x0000001c, 0x000500be, 0x0000001f, 0x00000020,
    0x0000001d, 0x0000001e, 0x000600a9, 0x00000006, 0x00000022, 0x00000020, 0x00000013, 0x00000021,
    0x00050041, 0x0000001b, 0x00000024, 0x0000000a, 0x00000023, 0x0004003d, 0x00000006, 0x00000025,
    0x00000024, 0x000500be, 0x0000001f, 0x00000026, 0x00000025, 0x0000001e, 0x000600a9, 0x00000006,
    0x00000027, 0x00000026, 0x00000013, 0x00000021, 0x00050050, 0x00000007, 0x00000028, 0x00000022,
    0x00000027, 0x00050085, 0x00000007, 0x00000029, 0x00000018, 0x00000028, 0x000200fe, 0x00000029,
    0x00010038, 0x00050036, 0x00000007, 0x00000011, 0x00000000, 0x0000000f, 0x00030037, 0x0000000e,
    0x00000010, 0x000200f8, 0x00000012, 0x0004003b, 0x0000001b, 0x0000002c, 0x00000007, 0x0004003b,
    0x0000000e, 0x00000030, 0x00000007, 0x0004003b, 0x0000000e, 0x00000040, 0x00000007, 0x0004003b,
    0x0000001b, 0x0000004a, 0x00000007, 0x0004003b, 0x0000000e, 0x00000057, 0x00000007, 0x0004003b,
    0x0000000e, 0x0000005a, 0x00000007, 0x0004003b, 0x00000008, 0x00000063, 0x00000007, 0x0004003b,
    0x00000008, 0x00000067, 0x00000007, 0x0004003b, 0x00000008, 0x0000006d, 0x00000007, 0x0004003d,
    0x0000000d, 0x0000002d, 0x00000010, 0x0004003d, 0x0000000d, 0x0000002e, 0x00000010, 0x00050094,
    0x00000006, 0x0000002f, 0x0000002d, 0x0000002e, 0x0003003e, 0x0000002c, 0x0000002f, 0x0004003d,
    0x00000006, 0x00000031, 0x0000002c, 0x000500ba, 0x0000001f, 0x00000033, 0x00000031, 0x00000032,
    0x000300f7, 0x00000035, 0x00000000, 0x000400fa, 0x00000033, 0x00000034, 0x00000035, 0x000200f8,
    0x00000034, 0x0004003d, 0x00000006, 0x00000036, 0x0000002c, 0x0004009c, 0x0000001f, 0x00000037,
    0x00000036, 0x000400a8, 0x0000001f, 0x00000038, 0x00000037, 0x000200f9, 0x00000035, 0x000200f8,
    0x00000035, 0x000700f5, 0x0000001f, 0x00000039, 0x00000033, 0x00000012, 0x00000038, 0x00000034,
    0x000300f7, 0x0000003b, 0x00000000, 0x000400fa, 0x00000039, 0x0000003a, 0x0000003b, 0x000200f8,
    0x0000003a, 0x0004003d, 0x00000006, 0x0000003c, 0x0000002c, 0x0004009d, 0x0000001f, 0x0000003d,
    0x0000003c, 0x000400a8, 0x0000001f, 0x0000003e, 0x0000003d, 0x000200f9, 0x0000003b, 0x000200f8,
    0x0000003b, 0x000700f5, 0x0000001f, 0x0000003f, 0x00000039, 0x00000035, 0x0000003e, 0x0000003a,
    0x000300f7, 0x00000042, 0x00000000, 0x000400fa, 0x0000003f, 0x00000041, 0x00000047, 0x000200f8,
    0x00000041, 0x0004003d, 0x0000000d, 0x00000043, 0x00000010, 0x0004003d, 0x00000006, 0x00000044,
    0x0000002c, 0x0006000c, 0x00000006, 0x00000045, 0x00000001, 0x00000020, 0x00000044, 0x0005008e,
    0x0000000d, 0x00000046, 0x00000043, 0x00000045, 0x0003003e, 0x00000040, 0x00000046, 0x000200f9,
    0x00000042, 0x000200f8, 0x00000047, 0x0003003e, 0x00000040, 0x00000048, 0x000200f9, 0x00000042,
    0x000200f8, 0x00000042, 0x0004003d, 0x0000000d, 0x00000049, 0x00000040, 0x0003003e, 0x00000030,
    0x00000049, 0x00050041, 0x0000001b, 0x0000004b, 0x00000030, 0x0000001a, 0x0004003d, 0x00000006,
    0x0000004c, 0x0000004b, 0x0006000c, 0x00000006, 0x0000004d, 0x00000001, 0x00000004, 0x0000004c,
    0x00050041, 0x0000001b, 0x0000004e, 0x00000030, 0x00000023, 0x0004003d, 0x00000006, 0x0000004f,
    0x0000004e, 0x0006000c, 0x00000006, 0x00000050, 0x00000001, 0x00000004, 0x0000004f, 0x00050081,
    0x00000006, 0x00000051, 0x0000004d, 0x00000050, 0x00050041, 0x0000001b, 0x00000053, 0x00000030,
    0x00000052, 0x0004003d, 0x00000006, 0x00000054, 0x00000053, 0x0006000c, 0x00000006, 0x00000055,
    0x00000001, 0x00000004, 0x00000054, 0x00050081, 0x00000006, 0x00000056, 0x00000051, 0x00000055,
    0x0003003e, 0x0000004a, 0x00000056, 0x0004003d, 0x00000006, 0x00000058, 0x0000004a, 0x000500ba,
    0x0000001f, 0x00000059, 0x00000058, 0x00000032, 0x000300f7, 0x0000005c, 0x00000000, 0x000400fa,
    0x00000059, 0x0000005b, 0x00000061, 0x000200f8, 0x0000005b, 0x0004003d, 0x0000000d, 0x0000005d,
    0x00000030, 0x0004003d, 0x00000006, 0x0000005e, 0x0000004a, 0x00060050, 0x0000000d, 0x0000005f,
    0x0000005e, 0x0000005e, 0x0000005e, 0x00050088, 0x0000000d, 0x00000060, 0x0000005d, 0x0000005f,
    0x0003003e, 0x0000005a, 0x00000060, 0x000200f9, 0x0000005c, 0x000200f8, 0x00000061, 0x0003003e,
    0x0000005a, 0x00000048, 0x000200f9, 0x0000005c, 0x000200f8, 0x0000005c, 0x0004003d, 0x0000000d,
    0x00000062, 0x0000005a, 0x0003003e, 0x00000057, 0x00000062, 0x00050041, 0x0000001b, 0x00000064,
    0x00000057, 0x00000052, 0x0004003d, 0x00000006, 0x00000065, 0x00000064, 0x000500be, 0x0000001f,
    0x00000066, 0x00000065, 0x0000001e, 0x000300f7, 0x00000069, 0x00000000, 0x000400fa, 0x00000066,
    0x00000068, 0x0000006c, 0x000200f8, 0x00000068, 0x0004003d, 0x0000000d, 0x0000006a, 0x00000057,
    0x0007004f, 0x00000007, 0x0000006b, 0x0000006a, 0x0000006a, 0x00000000, 0x00000001, 0x0003003e,
    0x00000067, 0x0000006b, 0x000200f9, 0x00000069, 0x000200f8, 0x0000006c, 0x0004003d, 0x0000000d,
    0x0000006e, 0x00000057, 0x0007004f, 0x00000007, 0x0000006f, 0x0000006e, 0x0000006e, 0x00000000,
    0x00000001, 0x0003003e, 0x0000006d, 0x0000006f, 0x00050039, 0x00000007, 0x00000070, 0x0000000b,
    0x0000006d, 0x0003003e, 0x00000067, 0x00000070, 0x000200f9, 0x00000069, 0x000200f8, 0x00000069,
    0x0004003d, 0x00000007, 0x00000071, 0x00000067, 0x0003003e, 0x00000063, 0x00000071, 0x0004003d,
    0x00000007, 0x00000072, 0x00000063, 0x0005008e, 0x00000007, 0x00000074, 0x00000072, 0x00000073,
    0x00050050, 0x00000007, 0x00000075, 0x00000073, 0x00000073, 0x00050081, 0x00000007, 0x00000076,
    0x00000074, 0x00000075, 0x00050050, 0x00000007, 0x00000077, 0x0000001e, 0x0000001e, 0x00050050,
    0x00000007, 0x00000078, 0x00000013, 0x00000013, 0x0008000c, 0x00000007, 0x00000079, 0x00000001,
    0x0000002b, 0x00000076, 0x00000077, 0x00000078, 0x000200fe, 0x00000079, 0x00010038,
];

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use unbound_3d_core::RenderLayerMask;
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        StrategyFramePlan,
    };

    use super::{DepthNormalPrepassConfig, DepthNormalPrepassPart};

    #[test]
    fn depth_normal_prepass_validates_config_and_attaches_valid_plan() {
        let mut bad = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
        bad.depth_format = CanvasFormat::Rgba8Unorm;
        assert!(DepthNormalPrepassPart::new(bad).is_err());

        let mut bad_normal = DepthNormalPrepassConfig::standard(RenderLayerMask::DEFAULT);
        bad_normal.normal_format = CanvasFormat::D32Float;
        assert!(DepthNormalPrepassPart::new(bad_normal).is_err());

        let part = DepthNormalPrepassPart::new(DepthNormalPrepassConfig::standard(
            RenderLayerMask::DEFAULT,
        ))
        .expect("valid prepass config");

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
        let out = part
            .attach(
                &mut plan,
                Mat4::IDENTITY.to_cols_array_2d(),
                Mat4::IDENTITY.to_cols_array_2d(),
            )
            .expect("attach prepass");

        assert_eq!(out.pass_name, "depth_normal_prepass");
        assert!(out.depth_canvas.is_valid());
        assert!(out.normal_canvas.is_valid());
        assert!(plan.validate().is_ok());
    }

    #[test]
    fn octahedral_normal_and_flags_roundtrip_matches_contract() {
        use super::{
            decode_octahedral_normal, encode_octahedral_normal, pack_surface_shading_flags,
            unpack_surface_shading_flags,
        };
        use unbound_3d_core::SurfaceShadingFlags;

        let samples = [
            [0.0_f32, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.577_350_26, 0.577_350_26, 0.577_350_26],
            [-0.4, 0.7, -0.591_608],
        ];
        for n in samples {
            let enc = encode_octahedral_normal(n);
            assert!(enc[0] >= 0.0 && enc[0] <= 1.0 && enc[1] >= 0.0 && enc[1] <= 1.0);
            let dec = decode_octahedral_normal(enc);
            let dot = n[0] * dec[0] + n[1] * dec[1] + n[2] * dec[2];
            assert!(
                dot > 0.999,
                "octahedral roundtrip error for {n:?}: got {dec:?}"
            );
        }

        for flags in [
            SurfaceShadingFlags::EMPTY,
            SurfaceShadingFlags::DEFAULT_PBR,
            SurfaceShadingFlags::DEFAULT_TOON,
            SurfaceShadingFlags::ALL,
        ] {
            let packed = pack_surface_shading_flags(flags);
            assert_eq!(unpack_surface_shading_flags(packed), flags);
        }
    }

    #[test]
    fn decal_receiver_mask_splits_prepass_into_bit0_stencil_psos_without_default_drift() {
        use unbound_3d_render::{
            CompareOp, DrawPrimitive, PassCommand, ShaderPipelineDesc, StencilOp,
        };

        let invalid_cfg = DepthNormalPrepassConfig::standard(RenderLayerMask::layer(0))
            .with_decal_receiver_mask(Some(RenderLayerMask::layer(0)));
        assert!(DepthNormalPrepassPart::new(invalid_cfg).is_err());

        let mut cfg = DepthNormalPrepassConfig::standard(
            RenderLayerMask::layer(0).union(RenderLayerMask::layer(1)),
        )
        .with_decal_receiver_mask(Some(RenderLayerMask::layer(0)));
        cfg.depth_format = CanvasFormat::D32FloatS8Uint;
        let part = DepthNormalPrepassPart::new(cfg).expect("valid decal hook config");

        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output".to_owned(),
            format: CanvasFormat::Rgba8Srgb,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let out = part
            .attach(
                &mut plan,
                Mat4::IDENTITY.to_cols_array_2d(),
                Mat4::IDENTITY.to_cols_array_2d(),
            )
            .expect("attach succeeds");

        assert_eq!(plan.pipelines.len(), 2);
        assert_eq!(plan.passes[0].commands.len(), 2);
        assert_eq!(out.pipeline.raw(), 0);

        let expected = [
            (RenderLayerMask::layer(0), 0x01_u8),
            (RenderLayerMask::layer(1), 0x00_u8),
        ];
        for (idx, (expected_mask, expected_ref)) in expected.into_iter().enumerate() {
            match &plan.passes[0].commands[idx] {
                PassCommand::Draw(draw) => {
                    assert_eq!(draw.pipeline.raw() as usize, idx);
                    match draw.primitive {
                        DrawPrimitive::FilteredInstances { layer_mask, .. } => {
                            assert_eq!(layer_mask, expected_mask);
                        }
                        _ => panic!("expected FilteredInstances draw"),
                    }
                }
                _ => panic!("expected graphics Draw command"),
            }
            match &plan.pipelines[idx] {
                ShaderPipelineDesc::Graphics(g) => {
                    assert!(g.stencil_state.enabled);
                    assert_eq!(g.stencil_state.front.write_mask, 0x01);
                    assert_eq!(g.stencil_state.front.reference, expected_ref);
                    assert_eq!(g.stencil_state.front.compare_op, CompareOp::Always);
                    assert_eq!(g.stencil_state.front.pass_op, StencilOp::Replace);
                    assert_eq!(g.stencil_state.front.fail_op, StencilOp::Keep);
                    assert_eq!(g.stencil_state.front.depth_fail_op, StencilOp::Keep);
                    assert_eq!(g.stencil_state.back, g.stencil_state.front);
                }
                _ => panic!("expected graphics pipeline"),
            }
        }
    }
}
