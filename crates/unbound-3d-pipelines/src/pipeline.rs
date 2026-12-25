//! Vulkan 1.3 图形管线构建与多 MSAA 采样档位管线集合管理。
//!
//! 统一封装 PBR 主管线、阴影深度管线、辅助线框管线与全屏 Tonemap 管线的创建逻辑，
//! 并通过共享 `vk::PipelineCache` 加速管线构建与跨档位复用。

use ash::vk;
use unbound_3d_core::{AlphaMode, CullMode, DebugShadingMode, FrontFace};

use unbound_3d_render::error::{RenderError, RenderResult};
use unbound_3d_render::helpers::LineVertex;
use unbound_3d_render::instancing::GpuInstanceData;
use unbound_3d_render::mesh_gpu::GpuMesh;
use unbound_3d_render::skinning::skin_vertex_input_descriptions;
use unbound_3d_render::vk_helpers::{DeviceContext, create_shader_module};

const SHADOW_VERT_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shadow.vert.spv"));
const SHADOW_SKINNED_VERT_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/shadow_skinned.vert.spv"));

pub(crate) type TonemapPipelineKey = (vk::Format, vk::Format, vk::SampleCountFlags);

/// PBR 主通道图形管线变体枚举（全序确定，供管线选择与状态排序使用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PbrPipelineVariant {
    /// 不透明实体填充（含 Alpha Mask）。
    OpaqueFill,
    /// 半透明 Alpha 混合填充。
    BlendFill,
    /// 线框叠加/纯线框。
    Wireframe,
    /// 点云模式。
    PointCloud,
    /// 过度绘制加法混合热力图。
    Overdraw,
}

impl PbrPipelineVariant {
    /// 根据调试着色模式与材质透明模式确定性解析目标管线变体。
    #[must_use]
    pub const fn from_mode_and_alpha(mode: DebugShadingMode, alpha_mode: AlphaMode) -> Self {
        match mode {
            DebugShadingMode::Wireframe => Self::Wireframe,
            DebugShadingMode::PointCloud => Self::PointCloud,
            DebugShadingMode::Overdraw => Self::Overdraw,
            _ if matches!(alpha_mode, AlphaMode::Blend) => Self::BlendFill,
            _ => Self::OpaqueFill,
        }
    }
}

/// 确定性全序 PBR 管线与动态光栅态键（支持作为排序键与缓存键）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PbrPipelineKey {
    /// 是否使用 GPU 蒙皮顶点着色器与 Binding 1/2 顶点流。
    pub skinned: bool,
    /// 图形管线变体（不透明/透明/线框/点云/过度绘制）。
    pub variant: PbrPipelineVariant,
    /// 实际生效的 MSAA 采样数（归一化为 `1` 或 `4`）。
    pub msaa_samples: u32,
    /// 实际生效的动态面剔除编码（`0 = None`, `1 = Front`, `2 = Back`）。
    pub effective_cull_mode: u8,
    /// 动态正面绕序是否为逆时针（`true = CCW`, `false = CW`）。
    pub front_face_ccw: bool,
}

/// 纯 CPU 确定性解析 PBR 管线与动态光栅化状态键。
#[must_use]
pub const fn resolve_pbr_pipeline_key(
    skinned: bool,
    mode: DebugShadingMode,
    alpha_mode: AlphaMode,
    double_sided: bool,
    cull_mode: CullMode,
    front_face: FrontFace,
    msaa_samples: u32,
) -> PbrPipelineKey {
    let variant = PbrPipelineVariant::from_mode_and_alpha(mode, alpha_mode);
    let effective_cull_mode = if double_sided
        || matches!(
            mode,
            DebugShadingMode::Overdraw | DebugShadingMode::Wireframe
        ) {
        0
    } else {
        match cull_mode {
            CullMode::None => 0,
            CullMode::Front => 1,
            CullMode::Back => 2,
        }
    };
    let normalized_msaa = if msaa_samples >= 4 { 4 } else { 1 };
    let front_face_ccw = matches!(front_face, FrontFace::CounterClockwise);
    PbrPipelineKey {
        skinned,
        variant,
        msaa_samples: normalized_msaa,
        effective_cull_mode,
        front_face_ccw,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum BlendMode {
    Opaque,
    Alpha,
    Additive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PbrPipelineSpec {
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) topology: vk::PrimitiveTopology,
    pub(crate) polygon_mode: vk::PolygonMode,
    pub(crate) depth_test: bool,
    pub(crate) depth_write: bool,
    pub(crate) depth_bias: bool,
    pub(crate) blend_mode: BlendMode,
}

pub(crate) struct PbrPipelineSet {
    pub(crate) samples: vk::SampleCountFlags,
    pub(crate) opaque_fill: vk::Pipeline,
    pub(crate) blend_fill: vk::Pipeline,
    pub(crate) wireframe: vk::Pipeline,
    pub(crate) point_cloud: vk::Pipeline,
    pub(crate) overdraw: vk::Pipeline,
    pub(crate) skinned_opaque_fill: vk::Pipeline,
    pub(crate) skinned_blend_fill: vk::Pipeline,
    pub(crate) skinned_wireframe: vk::Pipeline,
    pub(crate) skinned_point_cloud: vk::Pipeline,
    pub(crate) skinned_overdraw: vk::Pipeline,
    pub(crate) line_overlay: vk::Pipeline,
}

impl PbrPipelineSet {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        ctx: &DeviceContext,
        pipeline_cache: vk::PipelineCache,
        pbr_layout: vk::PipelineLayout,
        line_layout: vk::PipelineLayout,
        pbr_vert: vk::ShaderModule,
        pbr_skinned_vert: vk::ShaderModule,
        pbr_frag: vk::ShaderModule,
        line_vert: vk::ShaderModule,
        line_frag: vk::ShaderModule,
        samples: vk::SampleCountFlags,
    ) -> RenderResult<Self> {
        let device = &ctx.device;
        let wire_mode = if ctx.device_features.fill_mode_non_solid == vk::TRUE {
            vk::PolygonMode::LINE
        } else {
            vk::PolygonMode::FILL
        };

        let opaque_spec = PbrPipelineSpec {
            samples,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            polygon_mode: vk::PolygonMode::FILL,
            depth_test: true,
            depth_write: true,
            depth_bias: false,
            blend_mode: BlendMode::Opaque,
        };
        let blend_spec = PbrPipelineSpec {
            samples,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            polygon_mode: vk::PolygonMode::FILL,
            depth_test: true,
            depth_write: false,
            depth_bias: false,
            blend_mode: BlendMode::Alpha,
        };
        let wireframe_spec = PbrPipelineSpec {
            samples,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            polygon_mode: wire_mode,
            depth_test: true,
            depth_write: false,
            depth_bias: true,
            blend_mode: BlendMode::Alpha,
        };
        let point_cloud_spec = PbrPipelineSpec {
            samples,
            topology: vk::PrimitiveTopology::POINT_LIST,
            polygon_mode: vk::PolygonMode::FILL,
            depth_test: true,
            depth_write: true,
            depth_bias: false,
            blend_mode: BlendMode::Opaque,
        };
        let overdraw_spec = PbrPipelineSpec {
            samples,
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            polygon_mode: vk::PolygonMode::FILL,
            depth_test: false,
            depth_write: false,
            depth_bias: false,
            blend_mode: BlendMode::Additive,
        };

        let opaque_fill = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            opaque_spec,
            false,
        )?;
        let blend_fill = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            blend_spec,
            false,
        )?;
        let wireframe = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            wireframe_spec,
            false,
        )?;
        let point_cloud = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            point_cloud_spec,
            false,
        )?;
        let overdraw = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_vert,
            pbr_frag,
            overdraw_spec,
            false,
        )?;

        let skinned_opaque_fill = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_skinned_vert,
            pbr_frag,
            opaque_spec,
            true,
        )?;
        let skinned_blend_fill = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_skinned_vert,
            pbr_frag,
            blend_spec,
            true,
        )?;
        let skinned_wireframe = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_skinned_vert,
            pbr_frag,
            wireframe_spec,
            true,
        )?;
        let skinned_point_cloud = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_skinned_vert,
            pbr_frag,
            point_cloud_spec,
            true,
        )?;
        let skinned_overdraw = build_pbr_pipeline(
            device,
            pipeline_cache,
            pbr_layout,
            pbr_skinned_vert,
            pbr_frag,
            overdraw_spec,
            true,
        )?;

        let line_overlay = build_line_pipeline(
            device,
            pipeline_cache,
            line_layout,
            line_vert,
            line_frag,
            samples,
        )?;

        Ok(Self {
            samples,
            opaque_fill,
            blend_fill,
            wireframe,
            point_cloud,
            overdraw,
            skinned_opaque_fill,
            skinned_blend_fill,
            skinned_wireframe,
            skinned_point_cloud,
            skinned_overdraw,
            line_overlay,
        })
    }

    pub(crate) fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for p in [
                &mut self.opaque_fill,
                &mut self.blend_fill,
                &mut self.wireframe,
                &mut self.point_cloud,
                &mut self.overdraw,
                &mut self.skinned_opaque_fill,
                &mut self.skinned_blend_fill,
                &mut self.skinned_wireframe,
                &mut self.skinned_point_cloud,
                &mut self.skinned_overdraw,
                &mut self.line_overlay,
            ] {
                if *p != vk::Pipeline::null() {
                    device.destroy_pipeline(*p, None);
                    *p = vk::Pipeline::null();
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pbr_pipeline(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    spec: PbrPipelineSpec,
    skinned: bool,
) -> RenderResult<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let (vert_binding, vert_attrs) = GpuMesh::vertex_input_descriptions();
    let mut bindings = Vec::with_capacity(if skinned { 3 } else { 2 });
    let mut attrs = Vec::with_capacity(if skinned { 14 } else { 11 });
    bindings.push(vert_binding);
    attrs.extend_from_slice(&vert_attrs);
    if skinned {
        let (skin_binding, skin_attrs) = skin_vertex_input_descriptions();
        let (inst_binding, inst_attrs) = GpuInstanceData::pbr_skinned_vertex_input_descriptions();
        bindings.push(skin_binding);
        bindings.push(inst_binding);
        attrs.extend_from_slice(&skin_attrs);
        attrs.extend_from_slice(&inst_attrs);
    } else {
        let (inst_binding, inst_attrs) = GpuInstanceData::pbr_vertex_input_descriptions();
        bindings.push(inst_binding);
        attrs.extend_from_slice(&inst_attrs);
    }
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);

    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(spec.topology);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(spec.polygon_mode)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(spec.depth_bias)
        .depth_bias_constant_factor(if spec.depth_bias { 1.5 } else { 0.0 })
        .depth_bias_slope_factor(if spec.depth_bias { 1.5 } else { 0.0 })
        .line_width(1.0);

    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(spec.samples);

    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(spec.depth_test)
        .depth_write_enable(spec.depth_write)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

    let color_blend_attachment = match spec.blend_mode {
        BlendMode::Opaque => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(false),
        BlendMode::Alpha => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD),
        BlendMode::Additive => vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD),
    };
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));

    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
    ];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(pipeline_cache, &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))?
    };
    Ok(pipelines[0])
}

pub(crate) fn build_shadow_pipeline(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
) -> RenderResult<vk::Pipeline> {
    build_shadow_pipeline_variant(device, pipeline_cache, layout, false)
}

pub(crate) fn build_skinned_shadow_pipeline(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
) -> RenderResult<vk::Pipeline> {
    build_shadow_pipeline_variant(device, pipeline_cache, layout, true)
}

fn build_shadow_pipeline_variant(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    skinned: bool,
) -> RenderResult<vk::Pipeline> {
    let spv = if skinned {
        SHADOW_SKINNED_VERT_SPV
    } else {
        SHADOW_VERT_SPV
    };
    let vert = create_shader_module(device, spv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::VERTEX)
        .module(vert)
        .name(c"main");

    let (vert_binding, vert_attrs) = GpuMesh::vertex_input_descriptions();
    let mut bindings = Vec::with_capacity(if skinned { 3 } else { 2 });
    let mut attrs = Vec::with_capacity(if skinned { 8 } else { 5 });
    bindings.push(vert_binding);
    attrs.push(vert_attrs[0]);
    if skinned {
        let (skin_binding, skin_attrs) = skin_vertex_input_descriptions();
        let (inst_binding, inst_attrs) =
            GpuInstanceData::shadow_skinned_vertex_input_descriptions();
        bindings.push(skin_binding);
        bindings.push(inst_binding);
        attrs.extend_from_slice(&skin_attrs);
        attrs.extend_from_slice(&inst_attrs);
    } else {
        let (inst_binding, inst_attrs) = GpuInstanceData::shadow_vertex_input_descriptions();
        bindings.push(inst_binding);
        attrs.extend_from_slice(&inst_attrs);
    }
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attrs);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(1.25)
        .depth_bias_slope_factor(1.75)
        .line_width(1.0);
    let multisampling = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D32_SFLOAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(std::slice::from_ref(&stage))
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let res = unsafe {
        device
            .create_graphics_pipelines(pipeline_cache, &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))
    };
    unsafe { device.destroy_shader_module(vert, None) };
    Ok(res?[0])
}

pub(crate) fn build_line_pipeline(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    samples: vk::SampleCountFlags,
) -> RenderResult<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let binding = vk::VertexInputBindingDescription::default()
        .binding(0)
        .stride(core::mem::size_of::<LineVertex>() as u32)
        .input_rate(vk::VertexInputRate::VERTEX);
    let attrs = [
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(0)
            .format(vk::Format::R32G32B32_SFLOAT)
            .offset(core::mem::offset_of!(LineVertex, position) as u32),
        vk::VertexInputAttributeDescription::default()
            .binding(0)
            .location(1)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .offset(core::mem::offset_of!(LineVertex, color) as u32),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(std::slice::from_ref(&binding))
        .vertex_attribute_descriptions(&attrs);

    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::LINE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(true)
        .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
        .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .color_blend_op(vk::BlendOp::ADD)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
        .alpha_blend_op(vk::BlendOp::ADD);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(pipeline_cache, &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))?
    };
    Ok(pipelines[0])
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_tonemap_pipeline(
    device: &ash::Device,
    pipeline_cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    vert: vk::ShaderModule,
    frag: vk::ShaderModule,
    output_format: vk::Format,
    depth_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> RenderResult<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag)
            .name(c"main"),
    ];

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisampling =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false)
        .depth_compare_op(vk::CompareOp::ALWAYS);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)
        .blend_enable(false);
    let color_blending = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [output_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);
    if depth_format != vk::Format::UNDEFINED {
        rendering_info = rendering_info.depth_attachment_format(depth_format);
    }

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .push_next(&mut rendering_info)
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisampling)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blending)
        .dynamic_state(&dynamic_state)
        .layout(layout);

    let pipelines = unsafe {
        device
            .create_graphics_pipelines(pipeline_cache, &[pipeline_info], None)
            .map_err(|(_, err)| RenderError::Vulkan(err))?
    };
    Ok(pipelines[0])
}
