//! 通用可插拔 Depth/Normal Prepass 零件（[`DepthNormalPrepassPart`]）。
//!
//! 画风中立的深度与世界空间法线预通道，可独立插入任意自定义 `RenderStrategy`
//! （如二次元描边、延迟光照、SSAO 或混合前向管线），无需接入完整 PBR 管线。
//! 法线附件以 `n * 0.5 + 0.5` 编码输出，既便于下游着色器直接采样解码，也支持离屏抓图直观观测。

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace, RenderLayerMask};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, CompareOp, DepthState, DepthStencilAttachmentDesc,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError,
    RenderResult, ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc,
    ShaderStage, StencilState, StoreOp, StrategyFramePlan,
};

use crate::passes::shaders_spv::{PREPASS_DEPTH_NORMAL_FRAG_SPV, PREPASS_DEPTH_NORMAL_VERT_SPV};
use crate::passes::standard_pbr_vertex_layout;

/// Depth/Normal Prepass 顶点着色器 Push Constants（128 字节，位于 Vulkan 1.3 最小保证上限内）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct PrepassPushConstants {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

/// [`DepthNormalPrepassPart`] 的显式配置参数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DepthNormalPrepassConfig {
    /// Pass 唯一名称（如 `"depth_normal_prepass"`）。
    pub pass_name: String,
    /// 输出深度画布名称（如 `"prepass_depth"`）。
    pub depth_canvas_name: String,
    /// 输出编码法线画布名称（如 `"prepass_normal"`）。
    pub normal_canvas_name: String,
    /// 深度画布像素格式（必须为深度或深度模板格式，推荐 `D32Float` 或 `D32FloatS8Uint`）。
    pub depth_format: CanvasFormat,
    /// 法线画布像素格式（必须为颜色格式，推荐 `Rgba16Float` 或 `Rgba8Unorm`）。
    pub normal_format: CanvasFormat,
    /// 按 64 位 [`RenderLayerMask`] 筛选参与预通道绘制的场景实例。
    pub layer_mask: RenderLayerMask,
    /// 面剔除模式。
    pub cull_mode: CullMode,
    /// 正面绕序约定。
    pub front_face: FrontFace,
    /// 是否使用 Reverse-Z 深度约定（`true` 时清屏 `0.0` 并使用 `GreaterOrEqual`，`false` 时清屏 `1.0` 并使用 `LessOrEqual`）。
    pub reverse_z: bool,
    /// 是否允许该 Pass 在未被下游消费时仍保持存活（例如仅用于独立抓图调试时设为 `true`）。
    pub side_effect: bool,
    /// 是否标记允许离屏抓帧导出。
    pub capture_output: bool,
}

impl DepthNormalPrepassConfig {
    /// 构造标准配置（Reverse-Z `D32Float` 深度 + `Rgba16Float` 编码法线 + `RenderLayerMask::DEFAULT`）。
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
        }
    }

    /// 校验配置合法性（Fail-Fast 拦截空名称或错误画布格式类别）。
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
        Ok(())
    }
}

/// [`DepthNormalPrepassPart::attach`] 挂载后向调用方策略返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthNormalPrepassOutputs {
    /// 注入的 Pass 名称。
    pub pass_name: String,
    /// 输出深度画布句柄（可供下游主 Pass 复用或只读采样）。
    pub depth_canvas: CanvasId,
    /// 输出编码法线画布句柄（可供下游描边/SSAO/延迟着色采样）。
    pub normal_canvas: CanvasId,
    /// 注册的预通道 Graphics PSO 句柄。
    pub pipeline: ShaderPipelineHandle,
}

/// 可插拔 Depth/Normal Prepass 零件。
#[derive(Debug, Clone)]
pub struct DepthNormalPrepassPart {
    config: DepthNormalPrepassConfig,
}

impl DepthNormalPrepassPart {
    /// 校验配置并创建 Depth/Normal Prepass 零件实例。
    pub fn new(config: DepthNormalPrepassConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前零件配置只读引用。
    #[must_use]
    pub const fn config(&self) -> &DepthNormalPrepassConfig {
        &self.config
    }

    /// 向调用方的 [`StrategyFramePlan`] 注入 Depth + Normal 瞬态画布、PSO 与预通道 Pass。
    ///
    /// - `view_proj`：相机视图投影矩阵（列主序）；
    /// - `model`：实例基础模型矩阵（列主序）。
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        view_proj: [[f32; 4]; 4],
        model: [[f32; 4]; 4],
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

        let push_size = core::mem::size_of::<PrepassPushConstants>() as u32;
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: PREPASS_DEPTH_NORMAL_VERT_SPV.to_vec(),
                source_label: "pluggable_prepass_depth_normal.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "main".to_owned(),
                spirv_words: PREPASS_DEPTH_NORMAL_FRAG_SPV.to_vec(),
                source_label: "pluggable_prepass_depth_normal.frag".to_owned(),
                reflection: ShaderReflectionDesc::default(),
            }),
            vertex_layout: standard_pbr_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: self.config.cull_mode,
            front_face: self.config.front_face,
            depth_state,
            stencil_state: StencilState::default(),
            blend_states: vec![BlendState::OPAQUE],
            color_formats: vec![self.config.normal_format],
            depth_stencil_format: Some(self.config.depth_format),
            msaa_samples: 1,
            push_constant_size: push_size,
        }));

        let push_payload = PrepassPushConstants { view_proj, model };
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
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline,
                push_constants: bytemuck::bytes_of(&push_payload).to_vec(),
                primitive: DrawPrimitive::FilteredInstances {
                    layer_mask: self.config.layer_mask,
                    material_override: None,
                },
            })],
        });

        Ok(DepthNormalPrepassOutputs {
            pass_name: self.config.pass_name.clone(),
            depth_canvas,
            normal_canvas,
            pipeline,
        })
    }
}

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
}
