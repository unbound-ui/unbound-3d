//! 通用可插拔 R4 前置速度缓冲零件（[`MotionVectorsPart`]）。
//!
//! 严格对齐 `unbound.camera` 在 `#209` 冻结的跨阶段符号契约：
//! **`mv = curr_uv - prev_uv`**（即 `prev_uv = curr_uv - mv`，未抖动 `CanvasFormat::Rg16Float`），
//! 确保 R4 TAA 零返工直接复用：
//! 1. **阶段 1（全屏深度重投影 Pass `motion_vectors_camera`）**：仅凭 80B PushConstant
//!    （`curr_clip_to_prev_clip = prev_vp * inv(curr_vp)` + 未抖动标志）覆盖全部静态几何与相机平移/旋转；
//!    首帧/无历史（`prev_view_proj == None`）或静止帧恒为 `(0.0, 0.0)`；
//! 2. **阶段 2（动态实例覆盖 Pass `motion_vectors_dynamic`）**：独立 Pass 与 128B PushConstant
//!    （`curr_mvp` + `prev_mvp`，不挤占 Prepass PushConstant 预算），在只读深度测试保护下仅覆盖可见的运动物体表面；
//!    同步提供 std430 128B [`MotionVectorDynamicInstanceGpu`] 打包原语，便于后续直接接入 UBO/SSBO 批渲染。

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace, MaterialHandle, RenderLayerMask};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, CompareOp, DepthState, DepthStencilAttachmentDesc,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, LoadOp, PassCommand, PassDesc, PassKind,
    PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError,
    RenderResult, SceneInstance, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc,
    ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilState,
    StoreOp, StrategyFrameInput, StrategyFramePlan, VertexInputLayout,
};

use crate::passes::position_only_pbr_vertex_layout;
use crate::passes::shaders_spv::FULLSCREEN_UV_VERT_SPV;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct CameraMotionPushConstants {
    curr_clip_to_prev_clip: [[f32; 4]; 4],
    /// `[curr_jitter_ndc.x, curr_jitter_ndc.y, has_history (0/1), reverse_z (1/0)]`
    jitter_and_flags: [f32; 4],
}

/// 动态实例速度图 GPU 实例数据与 PushConstant 布局（128 字节，std430 对齐，符合 Vulkan 1.3 最小下限）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MotionVectorDynamicInstanceGpu {
    /// 未抖动当前帧模型-视图-投影矩阵（列主序）。
    pub curr_mvp: [[f32; 4]; 4],
    /// 未抖动上一帧模型-视图-投影矩阵（列主序）。
    pub prev_mvp: [[f32; 4]; 4],
}

/// 单条动态运动物体绘制描述（供 `motion_vectors_dynamic` Pass 覆盖写入速度图）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DynamicMotionDraw {
    /// 匹配动态实例的 64 位 [`RenderLayerMask`]。
    pub layer_mask: RenderLayerMask,
    /// 可选材质覆盖句柄。
    pub material_override: Option<MaterialHandle>,
    /// 当前帧世界模型变换矩阵（列主序）。
    pub curr_model: [[f32; 4]; 4],
    /// 上一帧世界模型变换矩阵（列主序）。
    pub prev_model: [[f32; 4]; 4],
}

impl DynamicMotionDraw {
    /// 构造基于图层掩码与前后帧模型矩阵的动态物体绘制项。
    #[must_use]
    pub const fn new(
        layer_mask: RenderLayerMask,
        curr_model: [[f32; 4]; 4],
        prev_model: [[f32; 4]; 4],
    ) -> Self {
        Self {
            layer_mask,
            material_override: None,
            curr_model,
            prev_model,
        }
    }

    /// 判断前后帧模型矩阵是否存在有效位移或旋转（阈值 `1e-7`）。
    #[must_use]
    pub fn is_moving(&self) -> bool {
        !matrices_approx_equal(&self.curr_model, &self.prev_model, 1e-7)
    }

    /// 校验矩阵元素全部为有限数。
    pub fn validate(&self) -> RenderResult<()> {
        if !matrix_is_finite(&self.curr_model) || !matrix_is_finite(&self.prev_model) {
            return Err(RenderError::InvalidInput(
                "DynamicMotionDraw model matrices must be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// [`MotionVectorsPart::attach`] 所需的每帧未抖动相机历史参数。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MotionVectorsFrameParams {
    /// 当前帧未抖动（unjittered）视图投影矩阵（列主序）。
    pub curr_view_proj: [[f32; 4]; 4],
    /// 上一帧未抖动（unjittered）视图投影矩阵（`None` 表示首帧或切镜，输出恒为零速度）。
    pub prev_view_proj: Option<[[f32; 4]; 4]>,
    /// 当前帧亚像素相机抖动偏移（NDC 空间 `[x, y]`，未启用 TAA 时为 `[0.0, 0.0]`）。
    pub curr_jitter_ndc: [f32; 2],
}

impl MotionVectorsFrameParams {
    /// 显式构造单帧速度图相机参数。
    #[must_use]
    pub const fn new(curr_view_proj: [[f32; 4]; 4], prev_view_proj: Option<[[f32; 4]; 4]>) -> Self {
        Self {
            curr_view_proj,
            prev_view_proj,
            curr_jitter_ndc: [0.0, 0.0],
        }
    }

    /// 直接从 [`StrategyFrameInput`] 继承上一帧历史矩阵与当前抖动偏移。
    #[must_use]
    pub const fn from_frame_input(
        curr_view_proj: [[f32; 4]; 4],
        input: &StrategyFrameInput,
    ) -> Self {
        Self {
            curr_view_proj,
            prev_view_proj: input.prev_view_proj,
            curr_jitter_ndc: input.jitter_ndc,
        }
    }

    /// 设置当前帧 NDC 亚像素抖动偏移。
    #[must_use]
    pub const fn with_jitter_ndc(mut self, curr_jitter_ndc: [f32; 2]) -> Self {
        self.curr_jitter_ndc = curr_jitter_ndc;
        self
    }

    /// 返回当前帧是否携带有效有限的上一帧相机历史矩阵。
    #[must_use]
    pub fn has_valid_history(&self) -> bool {
        self.prev_view_proj
            .is_some_and(|prev| matrix_is_finite(&prev))
    }

    /// Fail-Fast 校验相机矩阵与抖动偏移是否均为有限数。
    pub fn validate(&self) -> RenderResult<()> {
        if !matrix_is_finite(&self.curr_view_proj) {
            return Err(RenderError::InvalidInput(
                "curr_view_proj must contain only finite elements".to_owned(),
            ));
        }
        if let Some(prev) = self.prev_view_proj
            && !matrix_is_finite(&prev)
        {
            return Err(RenderError::InvalidInput(
                "prev_view_proj must contain only finite elements".to_owned(),
            ));
        }
        if !self.curr_jitter_ndc[0].is_finite() || !self.curr_jitter_ndc[1].is_finite() {
            return Err(RenderError::InvalidInput(
                "curr_jitter_ndc must be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// [`MotionVectorsPart`] 的显式配置参数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MotionVectorsConfig {
    /// 全屏相机深度重投影 Pass 名称。
    pub camera_pass_name: String,
    /// 动态运动实例覆盖 Pass 名称。
    pub dynamic_pass_name: String,
    /// 输出 `Rg16Float` 速度图画布名称。
    pub motion_canvas_name: String,
    /// 深度缓冲是否采用 Reverse-Z 约定（与 `DepthNormalPrepassPart` 一致，默认 `true`）。
    pub reverse_z: bool,
    /// 动态实例覆盖 Pass 面剔除模式。
    pub cull_mode: CullMode,
    /// 动态实例覆盖 Pass 正面绕序约定。
    pub front_face: FrontFace,
    /// 是否标记速度图 Pass 具有外部输出副作用（独立抓图或调试时设为 `true`）。
    pub side_effect: bool,
    /// 是否允许离屏抓帧导出 `motion_vectors` 画布。
    pub capture_output: bool,
}

impl MotionVectorsConfig {
    /// 构造标准配置（Reverse-Z、`Rg16Float` 画布 `motion_vectors`、开启离屏抓帧）。
    #[must_use]
    pub fn standard() -> Self {
        Self {
            camera_pass_name: "motion_vectors_camera".to_owned(),
            dynamic_pass_name: "motion_vectors_dynamic".to_owned(),
            motion_canvas_name: "motion_vectors".to_owned(),
            reverse_z: true,
            cull_mode: CullMode::Back,
            front_face: FrontFace::CounterClockwise,
            side_effect: false,
            capture_output: true,
        }
    }

    /// Fail-Fast 校验 Pass 与画布命名。
    pub fn validate(&self) -> RenderResult<()> {
        if self.camera_pass_name.is_empty()
            || self.dynamic_pass_name.is_empty()
            || self.motion_canvas_name.is_empty()
        {
            return Err(RenderError::InvalidInput(
                "motion vectors pass and canvas names must not be empty".to_owned(),
            ));
        }
        if self.camera_pass_name == self.dynamic_pass_name {
            return Err(RenderError::InvalidInput(
                "camera_pass_name and dynamic_pass_name must be distinct".to_owned(),
            ));
        }
        Ok(())
    }
}

/// [`MotionVectorsPart::attach`] 挂载后返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MotionVectorsOutputs {
    /// 标准 `CanvasFormat::Rg16Float` 速度图画布句柄（`mv = curr_uv - prev_uv`）。
    pub motion_canvas: CanvasId,
    /// 按执行顺序注入的 Pass 名称列表。
    pub pass_names: Vec<String>,
    /// 全屏相机深度重投影 PSO 句柄。
    pub camera_pipeline: ShaderPipelineHandle,
    /// 动态实例覆盖 PSO 句柄（仅在有有效历史且存在动态绘制项时注册）。
    pub dynamic_pipeline: Option<ShaderPipelineHandle>,
    /// 本帧是否具备有效相机历史矩阵。
    pub has_history: bool,
    /// 本帧实际注入的动态实例绘制条数。
    pub dynamic_draw_count: usize,
}

/// 可插拔画风中立 R4 前置速度缓冲零件。
#[derive(Debug, Clone)]
pub struct MotionVectorsPart {
    config: MotionVectorsConfig,
}

impl MotionVectorsPart {
    /// 校验配置并创建速度缓冲零件实例。
    pub fn new(config: MotionVectorsConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前配置的只读引用。
    #[must_use]
    pub const fn config(&self) -> &MotionVectorsConfig {
        &self.config
    }

    /// 运行时更新配置（校验失败时保持原状态不变）。
    pub fn set_config(&mut self, config: MotionVectorsConfig) -> RenderResult<()> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// 向 [`StrategyFramePlan`] 注入 `Rg16Float` 速度图画布与重投影/动态覆盖 Pass。
    ///
    /// - `depth_canvas`：上游场景深度画布句柄（必须为深度格式且包含 `SAMPLED` 与 `DEPTH_STENCIL_ATTACHMENT`）；
    /// - `params`：当前帧与历史帧未抖动相机矩阵及抖动偏移；
    /// - `dynamic_draws`：需要独立覆盖速度图的动态运动实例列表（可为空）。
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        depth_canvas: CanvasId,
        params: &MotionVectorsFrameParams,
        dynamic_draws: &[DynamicMotionDraw],
    ) -> RenderResult<MotionVectorsOutputs> {
        params.validate()?;
        for draw in dynamic_draws {
            draw.validate()?;
        }

        let depth_format = plan
            .canvases
            .get(depth_canvas.raw() as usize)
            .map(|c| c.format)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "motion vectors depth_canvas {} out of bounds",
                    depth_canvas.raw()
                ))
            })?;
        if !depth_format.has_depth() {
            return Err(RenderError::InvalidInput(format!(
                "motion vectors depth_canvas format {depth_format:?} must be a depth format"
            )));
        }

        let has_history = params.has_valid_history();
        let curr_vp = Mat4::from_cols_array_2d(&params.curr_view_proj);
        let curr_clip_to_prev_clip = if let Some(prev_raw) = params.prev_view_proj {
            if matrices_approx_equal(&params.curr_view_proj, &prev_raw, 0.0) {
                // 静止帧短路为单位矩阵，确保零浮点逆矩阵漂移。
                Mat4::IDENTITY
            } else {
                let det = curr_vp.determinant();
                if !det.is_finite() || det.abs() <= 1e-12 {
                    return Err(RenderError::InvalidInput(
                        "curr_view_proj is singular and cannot be inverted for depth reprojection"
                            .to_owned(),
                    ));
                }
                let prev_vp = Mat4::from_cols_array_2d(&prev_raw);
                prev_vp * curr_vp.inverse()
            }
        } else {
            Mat4::IDENTITY
        };

        let motion_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.motion_canvas_name.clone(),
            format: CanvasFormat::Rg16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let has_dynamic_pass = has_history && !dynamic_draws.is_empty();
        let mut pass_names = Vec::new();

        // 阶段 1：全屏相机深度重投影 Pass。
        let cam_push_size = core::mem::size_of::<CameraMotionPushConstants>() as u32;
        let camera_pipeline =
            plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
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
                    spirv_words: MOTION_VECTORS_CAMERA_FRAG_SPV.to_vec(),
                    source_label: "pluggable_motion_vectors_camera.frag".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: cam_push_size,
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
                color_formats: vec![CanvasFormat::Rg16Float],
                depth_stencil_format: None,
                msaa_samples: 1,
                push_constant_size: cam_push_size,
            }));

        let cam_pc = CameraMotionPushConstants {
            curr_clip_to_prev_clip: curr_clip_to_prev_clip.to_cols_array_2d(),
            jitter_and_flags: [
                params.curr_jitter_ndc[0],
                params.curr_jitter_ndc[1],
                if has_history { 1.0 } else { 0.0 },
                if self.config.reverse_z { 1.0 } else { 0.0 },
            ],
        };

        plan.add_pass(PassDesc {
            name: self.config.camera_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: vec![
                PassResourceBinding {
                    canvas: depth_canvas,
                    access: PassResourceAccess::SampledRead,
                },
                PassResourceBinding {
                    canvas: motion_canvas,
                    access: PassResourceAccess::ColorAttachmentWrite,
                },
            ],
            color_attachments: vec![ColorAttachmentDesc {
                canvas: motion_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 0.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect && !has_dynamic_pass,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: camera_pipeline,
                push_constants: bytemuck::bytes_of(&cam_pc).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });
        pass_names.push(self.config.camera_pass_name.clone());

        // 阶段 2：动态运动实例覆盖 Pass（在只读深度测试保护下覆盖运动物体速度）。
        let mut dynamic_pipeline = None;
        let mut dynamic_draw_count = 0_usize;

        if has_dynamic_pass {
            let prev_vp = Mat4::from_cols_array_2d(
                &params
                    .prev_view_proj
                    .expect("has_history guarantees prev_view_proj is Some"),
            );
            let dyn_push_size = core::mem::size_of::<MotionVectorDynamicInstanceGpu>() as u32;
            let depth_state = if self.config.reverse_z {
                DepthState::REVERSE_Z_READ_ONLY
            } else {
                DepthState {
                    test_enabled: true,
                    write_enabled: false,
                    compare_op: CompareOp::LessOrEqual,
                }
            };

            let dyn_pso = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
                vertex_shader: ShaderModuleDesc {
                    stage: ShaderStage::Vertex,
                    entry_point: "main".to_owned(),
                    spirv_words: MOTION_VECTORS_DYNAMIC_VERT_SPV.to_vec(),
                    source_label: "pluggable_motion_vectors_dynamic.vert".to_owned(),
                    reflection: ShaderReflectionDesc {
                        push_constant_size: dyn_push_size,
                        workgroup_size: [0, 0, 0],
                        bindings: Vec::new(),
                    },
                },
                fragment_shader: Some(ShaderModuleDesc {
                    stage: ShaderStage::Fragment,
                    entry_point: "main".to_owned(),
                    spirv_words: MOTION_VECTORS_DYNAMIC_FRAG_SPV.to_vec(),
                    source_label: "pluggable_motion_vectors_dynamic.frag".to_owned(),
                    reflection: ShaderReflectionDesc::default(),
                }),
                vertex_layout: position_only_pbr_vertex_layout(),
                topology: PrimitiveTopology::TriangleList,
                polygon_mode: PolygonMode::Fill,
                cull_mode: self.config.cull_mode,
                front_face: self.config.front_face,
                depth_state,
                stencil_state: StencilState::default(),
                blend_states: vec![BlendState::OPAQUE],
                color_formats: vec![CanvasFormat::Rg16Float],
                depth_stencil_format: Some(depth_format),
                msaa_samples: 1,
                push_constant_size: dyn_push_size,
            }));

            let mut commands = Vec::with_capacity(dynamic_draws.len());
            for draw in dynamic_draws {
                let curr_mvp = curr_vp * Mat4::from_cols_array_2d(&draw.curr_model);
                let prev_mvp = prev_vp * Mat4::from_cols_array_2d(&draw.prev_model);
                let payload = MotionVectorDynamicInstanceGpu {
                    curr_mvp: curr_mvp.to_cols_array_2d(),
                    prev_mvp: prev_mvp.to_cols_array_2d(),
                };
                commands.push(PassCommand::Draw(DrawCommand {
                    pipeline: dyn_pso,
                    push_constants: bytemuck::bytes_of(&payload).to_vec(),
                    primitive: DrawPrimitive::FilteredInstances {
                        layer_mask: draw.layer_mask,
                        material_override: draw.material_override,
                    },
                }));
            }
            dynamic_draw_count = commands.len();

            plan.add_pass(PassDesc {
                name: self.config.dynamic_pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: motion_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                    PassResourceBinding {
                        canvas: depth_canvas,
                        access: PassResourceAccess::DepthStencilRead,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: motion_canvas,
                    load_op: LoadOp::Load,
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                    canvas: depth_canvas,
                    depth_load_op: LoadOp::Load,
                    depth_store_op: StoreOp::Store,
                    stencil_load_op: LoadOp::Load,
                    stencil_store_op: StoreOp::Store,
                    read_only: true,
                }),
                side_effect: self.config.side_effect,
                capture_output: self.config.capture_output,
                commands,
            });
            pass_names.push(self.config.dynamic_pass_name.clone());
            dynamic_pipeline = Some(dyn_pso);
        }

        Ok(MotionVectorsOutputs {
            motion_canvas,
            pass_names,
            camera_pipeline,
            dynamic_pipeline,
            has_history,
            dynamic_draw_count,
        })
    }
}

/// 纯 CPU 参考实现：按 `unbound.camera` 冻结符号契约计算屏幕 UV 运动矢量 `mv = curr_uv - prev_uv`。
///
/// 任一帧裁剪坐标 `w` 退化或出现非有限值时安全返回 `[0.0, 0.0]`。
#[must_use]
pub fn compute_motion_vector_cpu(
    unjittered_curr_vp: [[f32; 4]; 4],
    unjittered_prev_vp: [[f32; 4]; 4],
    curr_world_pos: [f32; 3],
    prev_world_pos: [f32; 3],
) -> [f32; 2] {
    let curr_clip = Mat4::from_cols_array_2d(&unjittered_curr_vp)
        * Vec4::from((Vec3::from(curr_world_pos), 1.0));
    let prev_clip = Mat4::from_cols_array_2d(&unjittered_prev_vp)
        * Vec4::from((Vec3::from(prev_world_pos), 1.0));
    if curr_clip.w.abs() <= 1e-6 || prev_clip.w.abs() <= 1e-6 {
        return [0.0, 0.0];
    }
    let curr_uv_x = (curr_clip.x / curr_clip.w) * 0.5 + 0.5;
    let curr_uv_y = (curr_clip.y / curr_clip.w) * 0.5 + 0.5;
    let prev_uv_x = (prev_clip.x / prev_clip.w) * 0.5 + 0.5;
    let prev_uv_y = (prev_clip.y / prev_clip.w) * 0.5 + 0.5;
    let mv_x = curr_uv_x - prev_uv_x;
    let mv_y = curr_uv_y - prev_uv_y;
    if mv_x.is_finite() && mv_y.is_finite() {
        [mv_x, mv_y]
    } else {
        [0.0, 0.0]
    }
}

/// 从 [`SceneInstance`] 切片筛选可见且发生位移/旋转的动态实例，打包为 UBO/SSBO 友好的
/// [`MotionVectorDynamicInstanceGpu`] 数组。
#[must_use]
pub fn pack_dynamic_motion_instances(
    instances: &[SceneInstance],
    unjittered_curr_vp: [[f32; 4]; 4],
    unjittered_prev_vp: [[f32; 4]; 4],
) -> Vec<MotionVectorDynamicInstanceGpu> {
    let curr_vp = Mat4::from_cols_array_2d(&unjittered_curr_vp);
    let prev_vp = Mat4::from_cols_array_2d(&unjittered_prev_vp);
    let mut out = Vec::new();
    for inst in instances {
        if !inst.visible {
            continue;
        }
        let Some(prev_model) = inst.prev_model_matrix else {
            continue;
        };
        if matrices_approx_equal(&inst.model_matrix, &prev_model, 1e-7) {
            continue;
        }
        let curr_mvp = curr_vp * Mat4::from_cols_array_2d(&inst.model_matrix);
        let prev_mvp = prev_vp * Mat4::from_cols_array_2d(&prev_model);
        out.push(MotionVectorDynamicInstanceGpu {
            curr_mvp: curr_mvp.to_cols_array_2d(),
            prev_mvp: prev_mvp.to_cols_array_2d(),
        });
    }
    out
}

fn matrix_is_finite(m: &[[f32; 4]; 4]) -> bool {
    m.iter().flatten().all(|v| v.is_finite())
}

fn matrices_approx_equal(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4], eps: f32) -> bool {
    for col in 0..4 {
        for row in 0..4 {
            if (a[col][row] - b[col][row]).abs() > eps {
                return false;
            }
        }
    }
    true
}

#[rustfmt::skip]
const MOTION_VECTORS_CAMERA_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000007a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000b000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x0000001a, 0x00000022,
    0x00000026, 0x0000002b, 0x00000038, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002,
    0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00090005, 0x00000009, 0x656d6143,
    0x6f4d6172, 0x6e6f6974, 0x68737550, 0x736e6f43, 0x746e6174, 0x00000073, 0x00090006, 0x00000009,
    0x00000000, 0x72727563, 0x696c635f, 0x6f745f70, 0x6572705f, 0x6c635f76, 0x00007069, 0x00080006,
    0x00000009, 0x00000001, 0x7474696a, 0x615f7265, 0x665f646e, 0x7367616c, 0x00000000, 0x00030005,
    0x0000000b, 0x00006370, 0x00040005, 0x0000001a, 0x5f74756f, 0x0000766d, 0x00040005, 0x0000001f,
    0x74706564, 0x00000068, 0x00040005, 0x00000022, 0x65645f75, 0x00687470, 0x00050005, 0x00000026,
    0x61735f75, 0x656c706d, 0x00000072, 0x00060005, 0x0000002b, 0x465f6c67, 0x43676172, 0x64726f6f,
    0x00000000, 0x00050005, 0x00000036, 0x72727563, 0x63646e5f, 0x0079785f, 0x00040005, 0x00000038,
    0x76755f76, 0x00000000, 0x00040005, 0x00000044, 0x72727563, 0x0076755f, 0x00050005, 0x0000004a,
    0x76657270, 0x696c635f, 0x00000070, 0x00040005, 0x0000005d, 0x76657270, 0x0076755f, 0x00030005,
    0x00000067, 0x0000766d, 0x00030047, 0x00000009, 0x00000002, 0x00040048, 0x00000009, 0x00000000,
    0x00000005, 0x00050048, 0x00000009, 0x00000000, 0x00000007, 0x00000010, 0x00050048, 0x00000009,
    0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000009, 0x00000001, 0x00000023, 0x00000040,
    0x00040047, 0x0000001a, 0x0000001e, 0x00000000, 0x00040047, 0x00000022, 0x00000021, 0x00000000,
    0x00040047, 0x00000022, 0x00000022, 0x00000000, 0x00040047, 0x00000026, 0x00000021, 0x00000001,
    0x00040047, 0x00000026, 0x00000022, 0x00000000, 0x00040047, 0x0000002b, 0x0000000b, 0x0000000f,
    0x00040047, 0x00000038, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040018, 0x00000008, 0x00000007, 0x00000004, 0x0004001e, 0x00000009, 0x00000008, 0x00000007,
    0x00040020, 0x0000000a, 0x00000009, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000009,
    0x00040015, 0x0000000c, 0x00000020, 0x00000001, 0x0004002b, 0x0000000c, 0x0000000d, 0x00000001,
    0x00040015, 0x0000000e, 0x00000020, 0x00000000, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000002,
    0x00040020, 0x00000010, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000013, 0x3f000000,
    0x00020014, 0x00000014, 0x00040017, 0x00000018, 0x00000006, 0x00000002, 0x00040020, 0x00000019,
    0x00000003, 0x00000018, 0x0004003b, 0x00000019, 0x0000001a, 0x00000003, 0x0004002b, 0x00000006,
    0x0000001b, 0x00000000, 0x0005002c, 0x00000018, 0x0000001c, 0x0000001b, 0x0000001b, 0x00040020,
    0x0000001e, 0x00000007, 0x00000006, 0x00090019, 0x00000020, 0x00000006, 0x00000001, 0x00000000,
    0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x00040020, 0x00000021, 0x00000000, 0x00000020,
    0x0004003b, 0x00000021, 0x00000022, 0x00000000, 0x0002001a, 0x00000024, 0x00040020, 0x00000025,
    0x00000000, 0x00000024, 0x0004003b, 0x00000025, 0x00000026, 0x00000000, 0x0003001b, 0x00000028,
    0x00000020, 0x00040020, 0x0000002a, 0x00000001, 0x00000007, 0x0004003b, 0x0000002a, 0x0000002b,
    0x00000001, 0x00040017, 0x0000002e, 0x0000000c, 0x00000002, 0x0004002b, 0x0000000c, 0x00000030,
    0x00000000, 0x0004002b, 0x0000000e, 0x00000033, 0x00000000, 0x00040020, 0x00000035, 0x00000007,
    0x00000018, 0x00040020, 0x00000037, 0x00000001, 0x00000018, 0x0004003b, 0x00000037, 0x00000038,
    0x00000001, 0x0004002b, 0x00000006, 0x0000003a, 0x40000000, 0x0004002b, 0x00000006, 0x0000003c,
    0x3f800000, 0x00040020, 0x0000003f, 0x00000009, 0x00000007, 0x00040020, 0x00000049, 0x00000007,
    0x00000007, 0x00040020, 0x0000004b, 0x00000009, 0x00000008, 0x0004002b, 0x0000000e, 0x00000054,
    0x00000003, 0x0004002b, 0x00000006, 0x00000058, 0x358637bd, 0x00040017, 0x0000006c, 0x00000014,
    0x00000002, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000001e, 0x0000001f, 0x00000007, 0x0004003b, 0x00000035, 0x00000036, 0x00000007,
    0x0004003b, 0x00000035, 0x00000044, 0x00000007, 0x0004003b, 0x00000049, 0x0000004a, 0x00000007,
    0x0004003b, 0x00000035, 0x0000005d, 0x00000007, 0x0004003b, 0x00000035, 0x00000067, 0x00000007,
    0x00060041, 0x00000010, 0x00000011, 0x0000000b, 0x0000000d, 0x0000000f, 0x0004003d, 0x00000006,
    0x00000012, 0x00000011, 0x000500b8, 0x00000014, 0x00000015, 0x00000012, 0x00000013, 0x000300f7,
    0x00000017, 0x00000000, 0x000400fa, 0x00000015, 0x00000016, 0x00000017, 0x000200f8, 0x00000016,
    0x0003003e, 0x0000001a, 0x0000001c, 0x000100fd, 0x000200f8, 0x00000017, 0x0004003d, 0x00000020,
    0x00000023, 0x00000022, 0x0004003d, 0x00000024, 0x00000027, 0x00000026, 0x00050056, 0x00000028,
    0x00000029, 0x00000023, 0x00000027, 0x0004003d, 0x00000007, 0x0000002c, 0x0000002b, 0x0007004f,
    0x00000018, 0x0000002d, 0x0000002c, 0x0000002c, 0x00000000, 0x00000001, 0x0004006e, 0x0000002e,
    0x0000002f, 0x0000002d, 0x00040064, 0x00000020, 0x00000031, 0x00000029, 0x0007005f, 0x00000007,
    0x00000032, 0x00000031, 0x0000002f, 0x00000002, 0x00000030, 0x00050051, 0x00000006, 0x00000034,
    0x00000032, 0x00000000, 0x0003003e, 0x0000001f, 0x00000034, 0x0004003d, 0x00000018, 0x00000039,
    0x00000038, 0x0005008e, 0x00000018, 0x0000003b, 0x00000039, 0x0000003a, 0x00050050, 0x00000018,
    0x0000003d, 0x0000003c, 0x0000003c, 0x00050083, 0x00000018, 0x0000003e, 0x0000003b, 0x0000003d,
    0x00050041, 0x0000003f, 0x00000040, 0x0000000b, 0x0000000d, 0x0004003d, 0x00000007, 0x00000041,
    0x00000040, 0x0007004f, 0x00000018, 0x00000042, 0x00000041, 0x00000041, 0x00000000, 0x00000001,
    0x00050083, 0x00000018, 0x00000043, 0x0000003e, 0x00000042, 0x0003003e, 0x00000036, 0x00000043,
    0x0004003d, 0x00000018, 0x00000045, 0x00000036, 0x0005008e, 0x00000018, 0x00000046, 0x00000045,
    0x00000013, 0x00050050, 0x00000018, 0x00000047, 0x00000013, 0x00000013, 0x00050081, 0x00000018,
    0x00000048, 0x00000046, 0x00000047, 0x0003003e, 0x00000044, 0x00000048, 0x00050041, 0x0000004b,
    0x0000004c, 0x0000000b, 0x00000030, 0x0004003d, 0x00000008, 0x0000004d, 0x0000004c, 0x0004003d,
    0x00000018, 0x0000004e, 0x00000036, 0x0004003d, 0x00000006, 0x0000004f, 0x0000001f, 0x00050051,
    0x00000006, 0x00000050, 0x0000004e, 0x00000000, 0x00050051, 0x00000006, 0x00000051, 0x0000004e,
    0x00000001, 0x00070050, 0x00000007, 0x00000052, 0x00000050, 0x00000051, 0x0000004f, 0x0000003c,
    0x00050091, 0x00000007, 0x00000053, 0x0000004d, 0x00000052, 0x0003003e, 0x0000004a, 0x00000053,
    0x00050041, 0x0000001e, 0x00000055, 0x0000004a, 0x00000054, 0x0004003d, 0x00000006, 0x00000056,
    0x00000055, 0x0006000c, 0x00000006, 0x00000057, 0x00000001, 0x00000004, 0x00000056, 0x000500bc,
    0x00000014, 0x00000059, 0x00000057, 0x00000058, 0x000300f7, 0x0000005b, 0x00000000, 0x000400fa,
    0x00000059, 0x0000005a, 0x0000005b, 0x000200f8, 0x0000005a, 0x0003003e, 0x0000001a, 0x0000001c,
    0x000100fd, 0x000200f8, 0x0000005b, 0x0004003d, 0x00000007, 0x0000005e, 0x0000004a, 0x0007004f,
    0x00000018, 0x0000005f, 0x0000005e, 0x0000005e, 0x00000000, 0x00000001, 0x00050041, 0x0000001e,
    0x00000060, 0x0000004a, 0x00000054, 0x0004003d, 0x00000006, 0x00000061, 0x00000060, 0x00050050,
    0x00000018, 0x00000062, 0x00000061, 0x00000061, 0x00050088, 0x00000018, 0x00000063, 0x0000005f,
    0x00000062, 0x0005008e, 0x00000018, 0x00000064, 0x00000063, 0x00000013, 0x00050050, 0x00000018,
    0x00000065, 0x00000013, 0x00000013, 0x00050081, 0x00000018, 0x00000066, 0x00000064, 0x00000065,
    0x0003003e, 0x0000005d, 0x00000066, 0x0004003d, 0x00000018, 0x00000068, 0x00000044, 0x0004003d,
    0x00000018, 0x00000069, 0x0000005d, 0x00050083, 0x00000018, 0x0000006a, 0x00000068, 0x00000069,
    0x0003003e, 0x00000067, 0x0000006a, 0x0004003d, 0x00000018, 0x0000006b, 0x00000067, 0x0004009c,
    0x0000006c, 0x0000006d, 0x0000006b, 0x0004009a, 0x00000014, 0x0000006e, 0x0000006d, 0x000400a8,
    0x00000014, 0x0000006f, 0x0000006e, 0x000300f7, 0x00000071, 0x00000000, 0x000400fa, 0x0000006f,
    0x00000070, 0x00000071, 0x000200f8, 0x00000070, 0x0004003d, 0x00000018, 0x00000072, 0x00000067,
    0x0004009d, 0x0000006c, 0x00000073, 0x00000072, 0x0004009a, 0x00000014, 0x00000074, 0x00000073,
    0x000200f9, 0x00000071, 0x000200f8, 0x00000071, 0x000700f5, 0x00000014, 0x00000075, 0x0000006e,
    0x0000005b, 0x00000074, 0x00000070, 0x000300f7, 0x00000077, 0x00000000, 0x000400fa, 0x00000075,
    0x00000076, 0x00000078, 0x000200f8, 0x00000076, 0x0003003e, 0x0000001a, 0x0000001c, 0x000200f9,
    0x00000077, 0x000200f8, 0x00000078, 0x0004003d, 0x00000018, 0x00000079, 0x00000067, 0x0003003e,
    0x0000001a, 0x00000079, 0x000200f9, 0x00000077, 0x000200f8, 0x00000077, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const MOTION_VECTORS_DYNAMIC_VERT_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000032, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x000a000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x00000017, 0x0000002a,
    0x0000002e, 0x00000030, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d,
    0x00000000, 0x00030005, 0x00000009, 0x00736f70, 0x00050005, 0x0000000c, 0x705f6e69, 0x7469736f,
    0x006e6f69, 0x00050005, 0x00000013, 0x72727563, 0x696c635f, 0x00000070, 0x00090005, 0x00000015,
    0x616e7944, 0x4d63696d, 0x6f69746f, 0x7375506e, 0x6e6f4368, 0x6e617473, 0x00007374, 0x00060006,
    0x00000015, 0x00000000, 0x72727563, 0x70766d5f, 0x00000000, 0x00060006, 0x00000015, 0x00000001,
    0x76657270, 0x70766d5f, 0x00000000, 0x00030005, 0x00000017, 0x00006370, 0x00050005, 0x0000001f,
    0x76657270, 0x696c635f, 0x00000070, 0x00060005, 0x00000028, 0x505f6c67, 0x65567265, 0x78657472,
    0x00000000, 0x00060006, 0x00000028, 0x00000000, 0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006,
    0x00000028, 0x00000001, 0x505f6c67, 0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x00000028,
    0x00000002, 0x435f6c67, 0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x00000028, 0x00000003,
    0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x0000002a, 0x00000000, 0x00050005,
    0x0000002e, 0x75635f76, 0x635f7272, 0x0070696c, 0x00050005, 0x00000030, 0x72705f76, 0x635f7665,
    0x0070696c, 0x00040047, 0x0000000c, 0x0000001e, 0x00000000, 0x00030047, 0x00000015, 0x00000002,
    0x00040048, 0x00000015, 0x00000000, 0x00000005, 0x00050048, 0x00000015, 0x00000000, 0x00000007,
    0x00000010, 0x00050048, 0x00000015, 0x00000000, 0x00000023, 0x00000000, 0x00040048, 0x00000015,
    0x00000001, 0x00000005, 0x00050048, 0x00000015, 0x00000001, 0x00000007, 0x00000010, 0x00050048,
    0x00000015, 0x00000001, 0x00000023, 0x00000040, 0x00030047, 0x00000028, 0x00000002, 0x00050048,
    0x00000028, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x00000028, 0x00000001, 0x0000000b,
    0x00000001, 0x00050048, 0x00000028, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000028,
    0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000002e, 0x0000001e, 0x00000000, 0x00040047,
    0x00000030, 0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020,
    0x00000008, 0x00000007, 0x00000007, 0x00040017, 0x0000000a, 0x00000006, 0x00000003, 0x00040020,
    0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b,
    0x00000006, 0x0000000e, 0x3f800000, 0x00040018, 0x00000014, 0x00000007, 0x00000004, 0x0004001e,
    0x00000015, 0x00000014, 0x00000014, 0x00040020, 0x00000016, 0x00000009, 0x00000015, 0x0004003b,
    0x00000016, 0x00000017, 0x00000009, 0x00040015, 0x00000018, 0x00000020, 0x00000001, 0x0004002b,
    0x00000018, 0x00000019, 0x00000000, 0x00040020, 0x0000001a, 0x00000009, 0x00000014, 0x0004002b,
    0x00000018, 0x00000020, 0x00000001, 0x00040015, 0x00000025, 0x00000020, 0x00000000, 0x0004002b,
    0x00000025, 0x00000026, 0x00000001, 0x0004001c, 0x00000027, 0x00000006, 0x00000026, 0x0006001e,
    0x00000028, 0x00000007, 0x00000006, 0x00000027, 0x00000027, 0x00040020, 0x00000029, 0x00000003,
    0x00000028, 0x0004003b, 0x00000029, 0x0000002a, 0x00000003, 0x00040020, 0x0000002c, 0x00000003,
    0x00000007, 0x0004003b, 0x0000002c, 0x0000002e, 0x00000003, 0x0004003b, 0x0000002c, 0x00000030,
    0x00000003, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003b, 0x00000008, 0x00000013, 0x00000007,
    0x0004003b, 0x00000008, 0x0000001f, 0x00000007, 0x0004003d, 0x0000000a, 0x0000000d, 0x0000000c,
    0x00050051, 0x00000006, 0x0000000f, 0x0000000d, 0x00000000, 0x00050051, 0x00000006, 0x00000010,
    0x0000000d, 0x00000001, 0x00050051, 0x00000006, 0x00000011, 0x0000000d, 0x00000002, 0x00070050,
    0x00000007, 0x00000012, 0x0000000f, 0x00000010, 0x00000011, 0x0000000e, 0x0003003e, 0x00000009,
    0x00000012, 0x00050041, 0x0000001a, 0x0000001b, 0x00000017, 0x00000019, 0x0004003d, 0x00000014,
    0x0000001c, 0x0000001b, 0x0004003d, 0x00000007, 0x0000001d, 0x00000009, 0x00050091, 0x00000007,
    0x0000001e, 0x0000001c, 0x0000001d, 0x0003003e, 0x00000013, 0x0000001e, 0x00050041, 0x0000001a,
    0x00000021, 0x00000017, 0x00000020, 0x0004003d, 0x00000014, 0x00000022, 0x00000021, 0x0004003d,
    0x00000007, 0x00000023, 0x00000009, 0x00050091, 0x00000007, 0x00000024, 0x00000022, 0x00000023,
    0x0003003e, 0x0000001f, 0x00000024, 0x0004003d, 0x00000007, 0x0000002b, 0x00000013, 0x00050041,
    0x0000002c, 0x0000002d, 0x0000002a, 0x00000019, 0x0003003e, 0x0000002d, 0x0000002b, 0x0004003d,
    0x00000007, 0x0000002f, 0x00000013, 0x0003003e, 0x0000002e, 0x0000002f, 0x0004003d, 0x00000007,
    0x00000031, 0x0000001f, 0x0003003e, 0x00000030, 0x00000031, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const MOTION_VECTORS_DYNAMIC_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x0000004d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000a, 0x00000016, 0x00000020,
    0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004,
    0x6e69616d, 0x00000000, 0x00050005, 0x0000000a, 0x75635f76, 0x635f7272, 0x0070696c, 0x00050005,
    0x00000016, 0x72705f76, 0x635f7665, 0x0070696c, 0x00040005, 0x00000020, 0x5f74756f, 0x0000766d,
    0x00040005, 0x00000025, 0x72727563, 0x0076755f, 0x00040005, 0x00000030, 0x76657270, 0x0076755f,
    0x00030005, 0x0000003a, 0x0000766d, 0x00040047, 0x0000000a, 0x0000001e, 0x00000000, 0x00040047,
    0x00000016, 0x0000001e, 0x00000001, 0x00040047, 0x00000020, 0x0000001e, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00020014, 0x00000006, 0x00030016, 0x00000007,
    0x00000020, 0x00040017, 0x00000008, 0x00000007, 0x00000004, 0x00040020, 0x00000009, 0x00000001,
    0x00000008, 0x0004003b, 0x00000009, 0x0000000a, 0x00000001, 0x00040015, 0x0000000b, 0x00000020,
    0x00000000, 0x0004002b, 0x0000000b, 0x0000000c, 0x00000003, 0x00040020, 0x0000000d, 0x00000001,
    0x00000007, 0x0004002b, 0x00000007, 0x00000011, 0x358637bd, 0x0004003b, 0x00000009, 0x00000016,
    0x00000001, 0x00040017, 0x0000001e, 0x00000007, 0x00000002, 0x00040020, 0x0000001f, 0x00000003,
    0x0000001e, 0x0004003b, 0x0000001f, 0x00000020, 0x00000003, 0x0004002b, 0x00000007, 0x00000021,
    0x00000000, 0x0005002c, 0x0000001e, 0x00000022, 0x00000021, 0x00000021, 0x00040020, 0x00000024,
    0x00000007, 0x0000001e, 0x0004002b, 0x00000007, 0x0000002c, 0x3f000000, 0x00040017, 0x0000003f,
    0x00000006, 0x00000002, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003b, 0x00000024, 0x00000025, 0x00000007, 0x0004003b, 0x00000024, 0x00000030,
    0x00000007, 0x0004003b, 0x00000024, 0x0000003a, 0x00000007, 0x00050041, 0x0000000d, 0x0000000e,
    0x0000000a, 0x0000000c, 0x0004003d, 0x00000007, 0x0000000f, 0x0000000e, 0x0006000c, 0x00000007,
    0x00000010, 0x00000001, 0x00000004, 0x0000000f, 0x000500bc, 0x00000006, 0x00000012, 0x00000010,
    0x00000011, 0x000400a8, 0x00000006, 0x00000013, 0x00000012, 0x000300f7, 0x00000015, 0x00000000,
    0x000400fa, 0x00000013, 0x00000014, 0x00000015, 0x000200f8, 0x00000014, 0x00050041, 0x0000000d,
    0x00000017, 0x00000016, 0x0000000c, 0x0004003d, 0x00000007, 0x00000018, 0x00000017, 0x0006000c,
    0x00000007, 0x00000019, 0x00000001, 0x00000004, 0x00000018, 0x000500bc, 0x00000006, 0x0000001a,
    0x00000019, 0x00000011, 0x000200f9, 0x00000015, 0x000200f8, 0x00000015, 0x000700f5, 0x00000006,
    0x0000001b, 0x00000012, 0x00000005, 0x0000001a, 0x00000014, 0x000300f7, 0x0000001d, 0x00000000,
    0x000400fa, 0x0000001b, 0x0000001c, 0x0000001d, 0x000200f8, 0x0000001c, 0x0003003e, 0x00000020,
    0x00000022, 0x000100fd, 0x000200f8, 0x0000001d, 0x0004003d, 0x00000008, 0x00000026, 0x0000000a,
    0x0007004f, 0x0000001e, 0x00000027, 0x00000026, 0x00000026, 0x00000000, 0x00000001, 0x00050041,
    0x0000000d, 0x00000028, 0x0000000a, 0x0000000c, 0x0004003d, 0x00000007, 0x00000029, 0x00000028,
    0x00050050, 0x0000001e, 0x0000002a, 0x00000029, 0x00000029, 0x00050088, 0x0000001e, 0x0000002b,
    0x00000027, 0x0000002a, 0x0005008e, 0x0000001e, 0x0000002d, 0x0000002b, 0x0000002c, 0x00050050,
    0x0000001e, 0x0000002e, 0x0000002c, 0x0000002c, 0x00050081, 0x0000001e, 0x0000002f, 0x0000002d,
    0x0000002e, 0x0003003e, 0x00000025, 0x0000002f, 0x0004003d, 0x00000008, 0x00000031, 0x00000016,
    0x0007004f, 0x0000001e, 0x00000032, 0x00000031, 0x00000031, 0x00000000, 0x00000001, 0x00050041,
    0x0000000d, 0x00000033, 0x00000016, 0x0000000c, 0x0004003d, 0x00000007, 0x00000034, 0x00000033,
    0x00050050, 0x0000001e, 0x00000035, 0x00000034, 0x00000034, 0x00050088, 0x0000001e, 0x00000036,
    0x00000032, 0x00000035, 0x0005008e, 0x0000001e, 0x00000037, 0x00000036, 0x0000002c, 0x00050050,
    0x0000001e, 0x00000038, 0x0000002c, 0x0000002c, 0x00050081, 0x0000001e, 0x00000039, 0x00000037,
    0x00000038, 0x0003003e, 0x00000030, 0x00000039, 0x0004003d, 0x0000001e, 0x0000003b, 0x00000025,
    0x0004003d, 0x0000001e, 0x0000003c, 0x00000030, 0x00050083, 0x0000001e, 0x0000003d, 0x0000003b,
    0x0000003c, 0x0003003e, 0x0000003a, 0x0000003d, 0x0004003d, 0x0000001e, 0x0000003e, 0x0000003a,
    0x0004009c, 0x0000003f, 0x00000040, 0x0000003e, 0x0004009a, 0x00000006, 0x00000041, 0x00000040,
    0x000400a8, 0x00000006, 0x00000042, 0x00000041, 0x000300f7, 0x00000044, 0x00000000, 0x000400fa,
    0x00000042, 0x00000043, 0x00000044, 0x000200f8, 0x00000043, 0x0004003d, 0x0000001e, 0x00000045,
    0x0000003a, 0x0004009d, 0x0000003f, 0x00000046, 0x00000045, 0x0004009a, 0x00000006, 0x00000047,
    0x00000046, 0x000200f9, 0x00000044, 0x000200f8, 0x00000044, 0x000700f5, 0x00000006, 0x00000048,
    0x00000041, 0x0000001d, 0x00000047, 0x00000043, 0x000300f7, 0x0000004a, 0x00000000, 0x000400fa,
    0x00000048, 0x00000049, 0x0000004b, 0x000200f8, 0x00000049, 0x0003003e, 0x00000020, 0x00000022,
    0x000200f9, 0x0000004a, 0x000200f8, 0x0000004b, 0x0004003d, 0x0000001e, 0x0000004c, 0x0000003a,
    0x0003003e, 0x00000020, 0x0000004c, 0x000200f9, 0x0000004a, 0x000200f8, 0x0000004a, 0x000100fd,
    0x00010038,
];

#[cfg(test)]
mod tests {
    use glam::{Mat4, Vec3};
    use unbound_3d_core::RenderLayerMask;
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
        CanvasUsage, MeshId, SceneInstance, StrategyFramePlan,
    };

    use super::{
        DynamicMotionDraw, MotionVectorDynamicInstanceGpu, MotionVectorsConfig,
        MotionVectorsFrameParams, MotionVectorsPart, compute_motion_vector_cpu,
        pack_dynamic_motion_instances,
    };

    fn make_depth_plan() -> (StrategyFramePlan, CanvasId) {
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
        let depth = plan.add_canvas(CanvasDesc {
            name: "prepass_depth".to_owned(),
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
        (plan, depth)
    }

    #[test]
    fn gpu_struct_is_128_bytes_within_vulkan_push_constant_floor() {
        assert_eq!(core::mem::size_of::<MotionVectorDynamicInstanceGpu>(), 128);
    }

    #[test]
    fn first_frame_without_history_skips_dynamic_pass_and_allocates_rg16float() {
        let (mut plan, depth) = make_depth_plan();
        let part = MotionVectorsPart::new(MotionVectorsConfig::standard()).expect("valid");
        let vp = Mat4::IDENTITY.to_cols_array_2d();
        let params = MotionVectorsFrameParams::new(vp, None);
        let dyn_draw = DynamicMotionDraw::new(
            RenderLayerMask::DEFAULT,
            Mat4::from_translation(Vec3::new(0.2, 0.0, 0.0)).to_cols_array_2d(),
            vp,
        );

        let out = part
            .attach(&mut plan, depth, &params, &[dyn_draw])
            .expect("attach first frame");
        assert!(!out.has_history);
        assert_eq!(out.pass_names, vec!["motion_vectors_camera"]);
        assert!(out.dynamic_pipeline.is_none());
        assert_eq!(out.dynamic_draw_count, 0);
        assert_eq!(
            plan.canvases[out.motion_canvas.raw() as usize].format,
            CanvasFormat::Rg16Float
        );
        assert!(plan.validate().is_ok());
    }

    #[test]
    fn history_with_dynamic_draw_injects_camera_and_dynamic_passes() {
        let (mut plan, depth) = make_depth_plan();
        let part = MotionVectorsPart::new(MotionVectorsConfig::standard()).expect("valid");
        let vp = Mat4::IDENTITY.to_cols_array_2d();
        let params = MotionVectorsFrameParams::new(vp, Some(vp));
        let dyn_draw = DynamicMotionDraw::new(
            RenderLayerMask::DEFAULT,
            Mat4::from_translation(Vec3::new(0.25, 0.0, 0.0)).to_cols_array_2d(),
            vp,
        );

        let out = part
            .attach(&mut plan, depth, &params, &[dyn_draw])
            .expect("attach with history");
        assert!(out.has_history);
        assert_eq!(
            out.pass_names,
            vec!["motion_vectors_camera", "motion_vectors_dynamic"]
        );
        assert!(out.dynamic_pipeline.is_some());
        assert_eq!(out.dynamic_draw_count, 1);
        assert!(plan.validate().is_ok());
    }

    #[test]
    fn cpu_motion_vector_follows_curr_minus_prev_contract() {
        let vp = Mat4::IDENTITY.to_cols_array_2d();
        // 物体在 NDC X 从 0.0 移动到 +0.4 -> UV 从 0.5 移动到 0.7 -> mv = (+0.2, 0.0)
        let mv = compute_motion_vector_cpu(vp, vp, [0.4, 0.0, 0.5], [0.0, 0.0, 0.5]);
        assert!((mv[0] - 0.2).abs() < 1e-6, "expected +0.2, got {}", mv[0]);
        assert!(mv[1].abs() < 1e-6, "expected 0.0, got {}", mv[1]);

        let still = compute_motion_vector_cpu(vp, vp, [0.1, -0.2, 0.5], [0.1, -0.2, 0.5]);
        assert_eq!(still, [0.0, 0.0]);
    }

    #[test]
    fn pack_dynamic_motion_instances_filters_static_and_hidden_entries() {
        let id = Mat4::IDENTITY;
        let moved = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0));

        let mut inst_static = SceneInstance::new(1, MeshId::new(1), id);
        inst_static.prev_model_matrix = Some(id.to_cols_array_2d());

        let mut inst_moving = SceneInstance::new(2, MeshId::new(1), moved);
        inst_moving.prev_model_matrix = Some(id.to_cols_array_2d());

        let mut inst_hidden = SceneInstance::new(3, MeshId::new(1), moved);
        inst_hidden.prev_model_matrix = Some(id.to_cols_array_2d());
        inst_hidden.visible = false;

        let packed = pack_dynamic_motion_instances(
            &[inst_static, inst_moving, inst_hidden],
            id.to_cols_array_2d(),
            id.to_cols_array_2d(),
        );
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0].curr_mvp, moved.to_cols_array_2d());
        assert_eq!(packed[0].prev_mvp, id.to_cols_array_2d());
    }

    #[test]
    fn non_depth_canvas_and_singular_matrix_fail_fast() {
        let (mut plan, depth) = make_depth_plan();
        let part = MotionVectorsPart::new(MotionVectorsConfig::standard()).expect("valid");
        let id = Mat4::IDENTITY.to_cols_array_2d();
        let zero = [[0.0; 4]; 4];

        // 颜色画布不可充当深度输入
        let out_canvas = plan.output_canvas;
        assert!(
            part.attach(
                &mut plan,
                out_canvas,
                &MotionVectorsFrameParams::new(id, Some(id)),
                &[]
            )
            .is_err()
        );
        // 奇异当前 VP 矩阵必须被拒绝
        assert!(
            part.attach(
                &mut plan,
                depth,
                &MotionVectorsFrameParams::new(zero, Some(id)),
                &[]
            )
            .is_err()
        );
    }
}
