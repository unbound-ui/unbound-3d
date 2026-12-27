use core::mem::{offset_of, size_of};

use bytemuck::{Pod, Zeroable};
use unbound_3d_core::{CullMode, FrontFace, PbrVertex};
use unbound_3d_render::{
    BindlessBufferHandle, BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat,
    CanvasId, CanvasLifetime, CanvasUsage, ColorAttachmentDesc, CompareOp, DepthState,
    DepthStencilAttachmentDesc, DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp,
    PassBufferAccess, PassBufferBinding, PassCommand, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError, RenderResult,
    ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc, ShaderPipelineDesc,
    ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilState, StoreOp,
    StrategyFramePlan, VertexAttributeDesc, VertexAttributeFormat, VertexBindingDesc,
    VertexInputLayout,
};

use super::hiz_occlusion_cull::{
    DrawIndexedIndirectCommand, GpuMdiBatchCounters, MdiBatchMeta, MdiCompactionBufferSet,
};
use super::main_pbr_mdi_spv::{PBR_BINDLESS_MDI_FRAG_SPV, PBR_BINDLESS_MDI_VERT_SPV};
use crate::strategy::MainPbrPassInjection;

pub const INVALID_MAIN_PBR_MDI_HANDLE: u32 = u32::MAX;
pub const BINDLESS_PBR_MAT_FLAG_ALPHA_MASK: u32 = 1 << 0;
pub const BINDLESS_PBR_MAT_FLAG_UNLIT: u32 = 1 << 1;
pub const BINDLESS_PBR_MAT_FLAG_DOUBLE_SIDED: u32 = 1 << 2;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BindlessPbrMaterialGpu {
    pub base_color_factor: [f32; 4],
    pub emissive_and_alpha_cutoff: [f32; 4],
    pub pbr_factors: [f32; 4],
    pub texture_handles: [u32; 4],
    pub sampler_and_flags: [u32; 4],
}

const _: () = {
    assert!(size_of::<BindlessPbrMaterialGpu>() == 80);
    assert!(size_of::<BindlessPbrMaterialGpu>().is_multiple_of(16));
    assert!(offset_of!(BindlessPbrMaterialGpu, base_color_factor) == 0);
    assert!(offset_of!(BindlessPbrMaterialGpu, emissive_and_alpha_cutoff) == 16);
    assert!(offset_of!(BindlessPbrMaterialGpu, pbr_factors) == 32);
    assert!(offset_of!(BindlessPbrMaterialGpu, texture_handles) == 48);
    assert!(offset_of!(BindlessPbrMaterialGpu, sampler_and_flags) == 64);
};

impl Default for BindlessPbrMaterialGpu {
    fn default() -> Self {
        Self::solid([1.0, 1.0, 1.0, 1.0], 0.0, 0.5)
    }
}

impl BindlessPbrMaterialGpu {
    #[must_use]
    pub const fn solid(base_color_factor: [f32; 4], metallic: f32, roughness: f32) -> Self {
        Self {
            base_color_factor,
            emissive_and_alpha_cutoff: [0.0, 0.0, 0.0, 0.5],
            pbr_factors: [metallic, roughness, 1.0, 1.0],
            texture_handles: [INVALID_MAIN_PBR_MDI_HANDLE; 4],
            sampler_and_flags: [
                INVALID_MAIN_PBR_MDI_HANDLE,
                INVALID_MAIN_PBR_MDI_HANDLE,
                INVALID_MAIN_PBR_MDI_HANDLE,
                0,
            ],
        }
    }

    #[must_use]
    pub const fn with_albedo_texture(mut self, tex_handle: u32, sampler_handle: u32) -> Self {
        self.texture_handles[0] = tex_handle;
        self.sampler_and_flags[0] = sampler_handle;
        self
    }

    #[must_use]
    pub const fn with_normal_texture(
        mut self,
        tex_handle: u32,
        sampler_handle: u32,
        normal_scale: f32,
    ) -> Self {
        self.texture_handles[1] = tex_handle;
        self.sampler_and_flags[1] = sampler_handle;
        self.pbr_factors[3] = normal_scale;
        self
    }

    #[must_use]
    pub const fn with_orm_texture(
        mut self,
        tex_handle: u32,
        sampler_handle: u32,
        ao_strength: f32,
    ) -> Self {
        self.texture_handles[2] = tex_handle;
        self.sampler_and_flags[2] = sampler_handle;
        self.pbr_factors[2] = ao_strength;
        self
    }

    #[must_use]
    pub const fn with_emissive(mut self, emissive_rgb: [f32; 3], emissive_tex_handle: u32) -> Self {
        self.emissive_and_alpha_cutoff[0] = emissive_rgb[0];
        self.emissive_and_alpha_cutoff[1] = emissive_rgb[1];
        self.emissive_and_alpha_cutoff[2] = emissive_rgb[2];
        self.texture_handles[3] = emissive_tex_handle;
        self
    }

    #[must_use]
    pub const fn with_flags(mut self, flags: u32) -> Self {
        self.sampler_and_flags[3] = flags;
        self
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BindlessPbrFrameGlobalsGpu {
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos_exposure: [f32; 4],
    pub sun_dir_intensity: [f32; 4],
    pub sun_color_ambient_intensity: [f32; 4],
    pub ambient_sky_color: [f32; 4],
    pub ambient_ground_color: [f32; 4],
    pub buffer_handles: [u32; 4],
    pub counts_and_flags: [u32; 4],
}

const _: () = {
    assert!(size_of::<BindlessPbrFrameGlobalsGpu>() == 176);
    assert!(size_of::<BindlessPbrFrameGlobalsGpu>().is_multiple_of(16));
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, view_proj) == 0);
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, camera_pos_exposure) == 64);
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, sun_dir_intensity) == 80);
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, sun_color_ambient_intensity) == 96);
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, ambient_sky_color) == 112);
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, ambient_ground_color) == 128);
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, buffer_handles) == 144);
    assert!(offset_of!(BindlessPbrFrameGlobalsGpu, counts_and_flags) == 160);
};

impl Default for BindlessPbrFrameGlobalsGpu {
    fn default() -> Self {
        Self {
            view_proj: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            camera_pos_exposure: [0.0, 0.0, 5.0, 1.0],
            sun_dir_intensity: [0.3, 0.8, 0.5, 3.0],
            sun_color_ambient_intensity: [1.0, 1.0, 1.0, 0.25],
            ambient_sky_color: [0.35, 0.45, 0.65, 1.0],
            ambient_ground_color: [0.15, 0.12, 0.10, 0.0],
            buffer_handles: [INVALID_MAIN_PBR_MDI_HANDLE; 4],
            counts_and_flags: [0, 0, 0, 0],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct MainPbrMdiPushConstants {
    pub frame_globals_buf_handle: u32,
    pub material_buf_handle: u32,
    pub instance_data_buf_handle: u32,
    pub visible_meta_buf_handle: u32,
    pub cmd_offset: u32,
    pub material_count: u32,
    pub default_material_slot: u32,
    pub flags: u32,
}

const _: () = {
    assert!(size_of::<MainPbrMdiPushConstants>() == 32);
    assert!(size_of::<MainPbrMdiPushConstants>().is_multiple_of(16));
    assert!(offset_of!(MainPbrMdiPushConstants, frame_globals_buf_handle) == 0);
    assert!(offset_of!(MainPbrMdiPushConstants, material_buf_handle) == 4);
    assert!(offset_of!(MainPbrMdiPushConstants, instance_data_buf_handle) == 8);
    assert!(offset_of!(MainPbrMdiPushConstants, visible_meta_buf_handle) == 12);
    assert!(offset_of!(MainPbrMdiPushConstants, cmd_offset) == 16);
    assert!(offset_of!(MainPbrMdiPushConstants, material_count) == 20);
    assert!(offset_of!(MainPbrMdiPushConstants, default_material_slot) == 24);
    assert!(offset_of!(MainPbrMdiPushConstants, flags) == 28);
};

#[derive(Debug, Clone, PartialEq)]
pub struct MainPbrMdiConfig {
    pub enabled: bool,
    pub color_format: CanvasFormat,
    pub depth_format: CanvasFormat,
    pub reverse_z: bool,
    pub depth_write: bool,
    pub cull_mode: CullMode,
    pub front_face: FrontFace,
    pub clear_color: [f32; 4],
    pub side_effect: bool,
}

impl Default for MainPbrMdiConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl MainPbrMdiConfig {
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            enabled: true,
            color_format: CanvasFormat::Rgba16Float,
            depth_format: CanvasFormat::D32Float,
            reverse_z: true,
            depth_write: true,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            side_effect: false,
        }
    }

    pub fn validate(&self) -> RenderResult<()> {
        if self.color_format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(
                "MainPbrMdiConfig.color_format must be a color format".to_owned(),
            ));
        }
        if !self.depth_format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(
                "MainPbrMdiConfig.depth_format must be a depth format".to_owned(),
            ));
        }
        if !self.clear_color.iter().all(|c| c.is_finite()) {
            return Err(RenderError::InvalidInput(
                "MainPbrMdiConfig.clear_color components must be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainPbrMdiTarget {
    ClearNewCanvases,
    LoadExisting {
        color_canvas: CanvasId,
        depth_canvas: CanvasId,
    },
    ClearExisting {
        color_canvas: CanvasId,
        depth_canvas: CanvasId,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MainPbrMdiBindings {
    pub mdi: MdiCompactionBufferSet,
    pub instance_data_buf: BindlessBufferHandle,
    pub frame_globals_buf: BindlessBufferHandle,
    pub material_buf: BindlessBufferHandle,
    pub material_count: u32,
    pub default_material_slot: u32,
}

impl MainPbrMdiBindings {
    pub fn validate(&self) -> RenderResult<()> {
        self.mdi.validate()?;
        let required = [
            ("instance_data_buf", self.instance_data_buf),
            ("frame_globals_buf", self.frame_globals_buf),
            ("material_buf", self.material_buf),
        ];
        for (label, handle) in required {
            if !handle.is_valid() {
                return Err(RenderError::InvalidInput(format!(
                    "MainPbrMdiBindings.{label} must be a valid BindlessBufferHandle"
                )));
            }
        }
        if self.material_count == 0 {
            return Err(RenderError::InvalidInput(
                "MainPbrMdiBindings.material_count must be greater than 0".to_owned(),
            ));
        }
        if self.default_material_slot >= self.material_count {
            return Err(RenderError::InvalidInput(format!(
                "MainPbrMdiBindings.default_material_slot ({}) must be less than material_count ({})",
                self.default_material_slot, self.material_count
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MainPbrMdiOutputs {
    pub pass_name: String,
    pub pipeline: ShaderPipelineHandle,
    pub color_canvas: CanvasId,
    pub depth_canvas: CanvasId,
    pub batch_count: u32,
}

#[derive(Debug, Clone)]
pub struct MainPbrMdiPart {
    config: MainPbrMdiConfig,
}

impl MainPbrMdiPart {
    pub fn new(config: MainPbrMdiConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    #[must_use]
    pub const fn config(&self) -> &MainPbrMdiConfig {
        &self.config
    }

    fn bindless_vert_bindings() -> Vec<ShaderBindingDesc> {
        vec![ShaderBindingDesc {
            set: 0,
            binding: 2,
            kind: ShaderBindingKind::StorageBuffer,
            count: 1024,
            stage_mask: 0b001,
        }]
    }

    fn bindless_frag_bindings() -> Vec<ShaderBindingDesc> {
        vec![
            ShaderBindingDesc {
                set: 0,
                binding: 0,
                kind: ShaderBindingKind::SampledImage,
                count: 1024,
                stage_mask: 0b010,
            },
            ShaderBindingDesc {
                set: 0,
                binding: 1,
                kind: ShaderBindingKind::Sampler,
                count: 64,
                stage_mask: 0b010,
            },
            ShaderBindingDesc {
                set: 0,
                binding: 2,
                kind: ShaderBindingKind::StorageBuffer,
                count: 1024,
                stage_mask: 0b010,
            },
        ]
    }

    fn build_graphics_pipeline_desc(&self) -> ShaderPipelineDesc {
        let depth_state = if self.config.reverse_z {
            DepthState {
                test_enabled: true,
                write_enabled: self.config.depth_write,
                compare_op: CompareOp::GreaterOrEqual,
            }
        } else {
            DepthState {
                test_enabled: true,
                write_enabled: self.config.depth_write,
                compare_op: CompareOp::LessOrEqual,
            }
        };

        let push_size = size_of::<MainPbrMdiPushConstants>() as u32;
        ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: PBR_BINDLESS_MDI_VERT_SPV.to_vec(),
                source_label: "pbr_bindless_mdi.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Self::bindless_vert_bindings(),
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "main".to_owned(),
                spirv_words: PBR_BINDLESS_MDI_FRAG_SPV.to_vec(),
                source_label: "pbr_bindless_mdi.frag".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Self::bindless_frag_bindings(),
                },
            }),
            vertex_layout: main_pbr_mdi_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: self.config.cull_mode,
            front_face: self.config.front_face,
            depth_state,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::OPAQUE],
            color_formats: vec![self.config.color_format],
            depth_stencil_format: Some(self.config.depth_format),
            msaa_samples: 1,
            push_constant_size: push_size,
        })
    }

    fn build_buffer_accesses(bindings: &MainPbrMdiBindings) -> Vec<PassBufferBinding> {
        let mut buffer_accesses = Vec::with_capacity(6);
        push_unique_buffer_access(
            &mut buffer_accesses,
            bindings.mdi.indirect_cmds_buf,
            PassBufferAccess::IndirectCommandRead,
        );
        push_unique_buffer_access(
            &mut buffer_accesses,
            bindings.mdi.batch_counters_buf,
            PassBufferAccess::IndirectCommandRead,
        );
        if let Some(visible_meta_buf) = bindings.mdi.visible_meta_buf {
            push_unique_buffer_access(
                &mut buffer_accesses,
                visible_meta_buf,
                PassBufferAccess::ShaderRead,
            );
        }
        push_unique_buffer_access(
            &mut buffer_accesses,
            bindings.instance_data_buf,
            PassBufferAccess::ShaderRead,
        );
        push_unique_buffer_access(
            &mut buffer_accesses,
            bindings.frame_globals_buf,
            PassBufferAccess::ShaderRead,
        );
        push_unique_buffer_access(
            &mut buffer_accesses,
            bindings.material_buf,
            PassBufferAccess::ShaderRead,
        );
        buffer_accesses
    }

    fn build_draw_commands(
        pipeline: ShaderPipelineHandle,
        bindings: &MainPbrMdiBindings,
        batches: &[MdiBatchMeta],
    ) -> RenderResult<Vec<DrawCommand>> {
        let visible_meta_raw = bindings
            .mdi
            .visible_meta_buf
            .map_or(INVALID_MAIN_PBR_MDI_HANDLE, BindlessBufferHandle::raw);
        let cmd_stride = size_of::<DrawIndexedIndirectCommand>() as u32;
        let cmd_stride_u64 = u64::from(cmd_stride);
        let counter_stride_u64 = size_of::<GpuMdiBatchCounters>() as u64;

        let mut commands = Vec::with_capacity(batches.len());
        for batch in batches {
            let payload = MainPbrMdiPushConstants {
                frame_globals_buf_handle: bindings.frame_globals_buf.raw(),
                material_buf_handle: bindings.material_buf.raw(),
                instance_data_buf_handle: bindings.instance_data_buf.raw(),
                visible_meta_buf_handle: visible_meta_raw,
                cmd_offset: batch.cmd_offset,
                material_count: bindings.material_count,
                default_material_slot: bindings.default_material_slot,
                flags: 0,
            };
            let indirect_offset_bytes = u64::from(batch.cmd_offset)
                .checked_mul(cmd_stride_u64)
                .ok_or_else(|| {
                    RenderError::InvalidInput("MdiBatchMeta.cmd_offset byte overflow".to_owned())
                })?;
            let count_offset_bytes = u64::from(batch.counter_index)
                .checked_mul(counter_stride_u64)
                .ok_or_else(|| {
                    RenderError::InvalidInput("MdiBatchMeta.counter_index byte overflow".to_owned())
                })?;
            commands.push(DrawCommand {
                pipeline,
                push_constants: bytemuck::bytes_of(&payload).to_vec(),
                primitive: DrawPrimitive::IndirectCount {
                    mesh_id: batch.mesh_id,
                    indirect_buffer: bindings.mdi.indirect_cmds_buf,
                    indirect_offset_bytes,
                    count_buffer: bindings.mdi.batch_counters_buf,
                    count_offset_bytes,
                    max_draw_count: batch.max_draws,
                    stride_bytes: cmd_stride,
                },
            });
        }
        Ok(commands)
    }

    pub fn build_injection(
        &self,
        bindings: &MainPbrMdiBindings,
        batches: &[MdiBatchMeta],
    ) -> RenderResult<Option<MainPbrPassInjection>> {
        if !self.config.enabled {
            return Ok(None);
        }
        self.config.validate()?;
        bindings.validate()?;
        if batches.is_empty() {
            return Err(RenderError::InvalidInput(
                "MainPbrMdiPart::build_injection requires at least one MdiBatchMeta".to_owned(),
            ));
        }

        let mut injection = MainPbrPassInjection::new().with_clear_color(self.config.clear_color);
        let pipeline = injection.add_pipeline(self.build_graphics_pipeline_desc());
        for binding in Self::build_buffer_accesses(bindings) {
            injection.add_buffer_access(binding);
        }
        for draw in Self::build_draw_commands(pipeline, bindings, batches)? {
            injection.add_draw_command(draw);
        }
        injection.validate()?;
        Ok(Some(injection))
    }

    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        pass_name: impl Into<String>,
        target: MainPbrMdiTarget,
        bindings: &MainPbrMdiBindings,
        batches: &[MdiBatchMeta],
    ) -> RenderResult<Option<MainPbrMdiOutputs>> {
        if !self.config.enabled {
            return Ok(None);
        }
        let pass_name = pass_name.into();
        if pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "MainPbrMdiPart::attach requires a non-empty pass_name".to_owned(),
            ));
        }
        self.config.validate()?;
        bindings.validate()?;
        if batches.is_empty() {
            return Err(RenderError::InvalidInput(
                "MainPbrMdiPart::attach requires at least one MdiBatchMeta".to_owned(),
            ));
        }

        let (color_canvas, depth_canvas, load_existing) = match target {
            MainPbrMdiTarget::ClearNewCanvases => {
                let color_id = plan.add_canvas(CanvasDesc {
                    name: format!("{pass_name}_color"),
                    format: self.config.color_format,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::FULL_VIEWPORT,
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::COLOR_ATTACHMENT
                        | CanvasUsage::SAMPLED
                        | CanvasUsage::TRANSFER_SRC,
                });
                let depth_id = plan.add_canvas(CanvasDesc {
                    name: format!("{pass_name}_depth"),
                    format: self.config.depth_format,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::FULL_VIEWPORT,
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::Transient,
                    usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
                });
                (color_id, depth_id, false)
            }
            MainPbrMdiTarget::LoadExisting {
                color_canvas,
                depth_canvas,
            } => {
                if !color_canvas.is_valid() || !depth_canvas.is_valid() {
                    return Err(RenderError::InvalidInput(
                        "MainPbrMdiTarget::LoadExisting requires valid color_canvas and depth_canvas"
                            .to_owned(),
                    ));
                }
                (color_canvas, depth_canvas, true)
            }
            MainPbrMdiTarget::ClearExisting {
                color_canvas,
                depth_canvas,
            } => {
                if !color_canvas.is_valid() || !depth_canvas.is_valid() {
                    return Err(RenderError::InvalidInput(
                        "MainPbrMdiTarget::ClearExisting requires valid color_canvas and depth_canvas"
                            .to_owned(),
                    ));
                }
                (color_canvas, depth_canvas, false)
            }
        };

        let pipeline = plan.add_pipeline(self.build_graphics_pipeline_desc());
        let buffer_accesses = Self::build_buffer_accesses(bindings);
        let commands = Self::build_draw_commands(pipeline, bindings, batches)?
            .into_iter()
            .map(PassCommand::Draw)
            .collect();

        let clear_depth = if self.config.reverse_z { 0.0 } else { 1.0 };
        let color_load_op = if load_existing {
            LoadOp::Load
        } else {
            LoadOp::Clear(self.config.clear_color)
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

        let depth_access = if self.config.depth_write {
            PassResourceAccess::DepthStencilWrite
        } else {
            PassResourceAccess::DepthStencilRead
        };

        plan.add_pass(PassDesc {
            name: pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: color_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
                PassResourceBinding {
                    canvas: depth_canvas,
                    access: depth_access,
                },
            ],
            buffer_accesses,
            color_attachments: vec![ColorAttachmentDesc {
                canvas: color_canvas,
                load_op: color_load_op,
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: depth_canvas,
                depth_load_op,
                depth_store_op: if self.config.depth_write {
                    StoreOp::Store
                } else {
                    StoreOp::DontCare
                },
                stencil_load_op,
                stencil_store_op: StoreOp::DontCare,
                read_only: !self.config.depth_write,
            }),
            side_effect: self.config.side_effect,
            capture_output: false,
            commands,
        });

        Ok(Some(MainPbrMdiOutputs {
            pass_name,
            pipeline,
            color_canvas,
            depth_canvas,
            batch_count: batches.len() as u32,
        }))
    }
}

fn push_unique_buffer_access(
    list: &mut Vec<PassBufferBinding>,
    buffer: BindlessBufferHandle,
    access: PassBufferAccess,
) {
    if !list
        .iter()
        .any(|item| item.buffer == buffer && item.access == access)
    {
        list.push(PassBufferBinding::whole(buffer, access));
    }
}

#[must_use]
pub fn main_pbr_mdi_vertex_layout() -> VertexInputLayout {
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
                offset: offset_of!(PbrVertex, tangent) as u32,
                format: VertexAttributeFormat::Float4,
            },
            VertexAttributeDesc {
                location: 3,
                binding: 0,
                offset: offset_of!(PbrVertex, uv0) as u32,
                format: VertexAttributeFormat::Float2,
            },
            VertexAttributeDesc {
                location: 4,
                binding: 0,
                offset: offset_of!(PbrVertex, color) as u32,
                format: VertexAttributeFormat::Float3,
            },
        ],
    }
}

#[must_use]
pub fn pbr_bindless_mdi_vert_spv() -> &'static [u32] {
    PBR_BINDLESS_MDI_VERT_SPV
}

#[must_use]
pub fn pbr_bindless_mdi_frag_spv() -> &'static [u32] {
    PBR_BINDLESS_MDI_FRAG_SPV
}

#[cfg(test)]
mod tests {
    use unbound_3d_render::{
        BindlessBufferHandle, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat,
        CanvasLifetime, CanvasUsage, DrawPrimitive, MeshId, PassBufferAccess, PassCommand,
        ShaderPipelineDesc, ShaderPipelineHandle, StrategyFramePlan,
    };

    use super::{
        BindlessPbrFrameGlobalsGpu, BindlessPbrMaterialGpu, MainPbrMdiBindings, MainPbrMdiConfig,
        MainPbrMdiPart, MainPbrMdiTarget, MdiBatchMeta, MdiCompactionBufferSet,
        pbr_bindless_mdi_frag_spv, pbr_bindless_mdi_vert_spv,
    };

    fn sample_plan() -> StrategyFramePlan {
        StrategyFramePlan::new(CanvasDesc {
            name: "output".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        })
    }

    fn sample_bindings() -> MainPbrMdiBindings {
        MainPbrMdiBindings {
            mdi: MdiCompactionBufferSet {
                params_buf: BindlessBufferHandle::new(1),
                instances_buf: BindlessBufferHandle::new(2),
                templates_buf: BindlessBufferHandle::new(3),
                buckets_buf: BindlessBufferHandle::new(4),
                indirect_cmds_buf: BindlessBufferHandle::new(5),
                batch_counters_buf: BindlessBufferHandle::new(6),
                visible_meta_buf: Some(BindlessBufferHandle::new(7)),
                visibility_bitset_buf: None,
                frustum_bitset_buf: None,
            },
            instance_data_buf: BindlessBufferHandle::new(8),
            frame_globals_buf: BindlessBufferHandle::new(9),
            material_buf: BindlessBufferHandle::new(10),
            material_count: 4,
            default_material_slot: 0,
        }
    }

    fn sample_batches() -> Vec<MdiBatchMeta> {
        vec![MdiBatchMeta {
            mesh_id: MeshId::new(1),
            pipeline: ShaderPipelineHandle::new(0),
            cmd_offset: 0,
            max_draws: 16,
            counter_index: 0,
        }]
    }

    #[test]
    fn pod_layouts_and_spv_magic_valid() {
        assert_eq!(core::mem::size_of::<BindlessPbrMaterialGpu>(), 80);
        assert_eq!(core::mem::size_of::<BindlessPbrFrameGlobalsGpu>(), 176);
        assert_eq!(pbr_bindless_mdi_vert_spv()[0], 0x0723_0203);
        assert_eq!(pbr_bindless_mdi_frag_spv()[0], 0x0723_0203);
    }

    #[test]
    fn disabled_part_skips_pass_insertion() {
        let mut cfg = MainPbrMdiConfig::standard();
        cfg.enabled = false;
        let part = MainPbrMdiPart::new(cfg).expect("disabled part");
        let mut plan = sample_plan();
        let out = part
            .attach(
                &mut plan,
                "main_pbr_mdi",
                MainPbrMdiTarget::ClearNewCanvases,
                &sample_bindings(),
                &sample_batches(),
            )
            .expect("attach disabled");
        assert!(out.is_none());
        assert!(plan.passes.is_empty());
    }

    #[test]
    fn attach_emits_indirect_count_and_explicit_sync_barriers() {
        let mut cfg = MainPbrMdiConfig::standard();
        cfg.side_effect = true;
        let part = MainPbrMdiPart::new(cfg).expect("part");
        let bindings = sample_bindings();
        let mut plan = sample_plan();
        let out = part
            .attach(
                &mut plan,
                "main_pbr_mdi",
                MainPbrMdiTarget::ClearNewCanvases,
                &bindings,
                &sample_batches(),
            )
            .expect("attach")
            .expect("enabled output");
        plan.validate().expect("valid plan");

        assert_eq!(out.batch_count, 1);
        let pass = plan
            .passes
            .iter()
            .find(|p| p.name == out.pass_name)
            .expect("attached pass");
        assert!(pass.buffer_accesses.iter().any(|b| {
            b.buffer == bindings.mdi.indirect_cmds_buf
                && b.access == PassBufferAccess::IndirectCommandRead
        }));
        assert!(pass.buffer_accesses.iter().any(|b| {
            b.buffer == bindings.mdi.batch_counters_buf
                && b.access == PassBufferAccess::IndirectCommandRead
        }));
        assert!(pass.buffer_accesses.iter().any(|b| {
            b.buffer == bindings.mdi.visible_meta_buf.expect("meta")
                && b.access == PassBufferAccess::ShaderRead
        }));
        assert!(pass.buffer_accesses.iter().any(|b| {
            b.buffer == bindings.frame_globals_buf && b.access == PassBufferAccess::ShaderRead
        }));
        assert!(pass.buffer_accesses.iter().any(|b| {
            b.buffer == bindings.material_buf && b.access == PassBufferAccess::ShaderRead
        }));
        assert!(pass.buffer_accesses.iter().any(|b| {
            b.buffer == bindings.instance_data_buf && b.access == PassBufferAccess::ShaderRead
        }));

        assert_eq!(pass.commands.len(), 1);
        match &pass.commands[0] {
            PassCommand::Draw(dc) => match &dc.primitive {
                DrawPrimitive::IndirectCount {
                    mesh_id,
                    indirect_buffer,
                    indirect_offset_bytes,
                    count_buffer,
                    count_offset_bytes,
                    max_draw_count,
                    stride_bytes,
                } => {
                    assert_eq!(*mesh_id, MeshId::new(1));
                    assert_eq!(*indirect_buffer, bindings.mdi.indirect_cmds_buf);
                    assert_eq!(*indirect_offset_bytes, 0);
                    assert_eq!(*count_buffer, bindings.mdi.batch_counters_buf);
                    assert_eq!(*count_offset_bytes, 0);
                    assert_eq!(*max_draw_count, 16);
                    assert_eq!(*stride_bytes, 20);
                }
                other => panic!("expected IndirectCount, got {other:?}"),
            },
            other => panic!("expected Draw, got {other:?}"),
        }

        let ShaderPipelineDesc::Graphics(g) = &plan.pipelines[out.pipeline.raw() as usize] else {
            panic!("expected graphics pipeline");
        };
        assert!(
            g.vertex_shader
                .reflection
                .bindings
                .iter()
                .all(|b| b.set == 0)
        );
        assert!(
            g.fragment_shader
                .as_ref()
                .expect("frag")
                .reflection
                .bindings
                .iter()
                .all(|b| b.set == 0)
        );
    }

    #[test]
    fn bindings_reject_invalid_handles_and_zero_materials() {
        let mut b = sample_bindings();
        b.material_count = 0;
        assert!(b.validate().is_err());

        let mut b2 = sample_bindings();
        b2.frame_globals_buf = BindlessBufferHandle::INVALID;
        assert!(b2.validate().is_err());

        let mut b3 = sample_bindings();
        b3.material_buf = BindlessBufferHandle::INVALID;
        assert!(b3.validate().is_err());
    }
}
