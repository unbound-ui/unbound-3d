//! 通用可插拔半透明排序与基础屏幕空间折射零件（[`TransparentRefractionPart`]）。
//!
//! 严格依赖 `unbound-3d-render` 公开契约：
//! - 使用 [`DrawPrimitive::FilteredSortedInstances`]，固定筛选 [`RenderPassBucket::Transparent`]
//!   并按 [`DrawSortMode::BackToFront`] 由远及近绘制，保持不透明与 AlphaTest 的深度写入语义不受影响；
//! - 管线强制配置只读深度测试（`depth_test = true, depth_write = false`）与
//!   [`BlendState::ALPHA_BLEND`]，颜色与深度附件均为 `LoadOp::Load` 以保留不透明场景结果；
//! - 当材质 `transmission > 0` 时，基于表面法线、`ior` 与 `thickness` 对 `scene_color_opaque_copy`
//!   做基础屏幕空间折射采样，并在采样深度位于当前片元前方时（Reverse-Z：`sampled_depth > frag_depth`）
//!   自动回退原始屏幕 UV，杜绝前景渗色；
//! - 片元输出末段预留指数高度雾积分挂点（[`TransparentHeightFogHook`]），可直接桥接
//!   [`unbound_3d_core::HeightFogConfig`]；
//! - 场景无半透明实例时可通过 [`TransparentRefractionPart::attach_if_needed`] 零开销跳过。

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

/// 半透明折射 Pass Push Constants（严格 128 字节，位于 Vulkan 1.3 最小保证上限内）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct TransparentRefractionPushConstants {
    /// 组合视图投影与模型矩阵（列主序 `view_proj * model`）。
    pub mvp: [[f32; 4]; 4],
    /// 基础线性 RGB 颜色乘子与 Alpha 不透明度。
    pub base_color: [f32; 4],
    /// 折射参数：`[transmission, ior, thickness, depth_sign]`（`depth_sign >= 0` 表示 Reverse-Z）。
    pub refraction_params: [f32; 4],
    /// 片元级高度雾颜色与基础密度：`[fog_r, fog_g, fog_b, density]`（`density == 0` 表示关闭）。
    pub fog_color_density: [f32; 4],
    /// 片元级高度雾高度与距离参数：`[height_falloff, base_height, start_distance, max_opacity]`。
    pub fog_height_params: [f32; 4],
}

const _: () = assert!(size_of::<TransparentRefractionPushConstants>() == 128);

/// 构造半透明折射 Pass 所需的 [`PbrVertex`] 顶点输入布局（`location 0 = position`，
/// `location 1 = normal`，`location 2 = color`）。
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

/// 半透明折射着色材质参数（可直接从 [`PbrMaterial`] 转换）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransparentRefractionMaterialParams {
    /// 基础线性 RGBA 颜色乘子（`rgb` 为表面染色，`a` 为基础不透明度）。
    pub base_color: [f32; 4],
    /// 透射/折射强度（合法范围 `[0.0, 1.0]`，`0.0` 为纯 Alpha 混合，大于 `0` 启用折射）。
    pub transmission: f32,
    /// 光学折射率 IOR（合法范围 `[1.0, 3.0]`，默认 `1.5`）。
    pub ior: f32,
    /// 近似厚度（`>= 0.0`，控制屏幕空间折射 UV 偏移幅度）。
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
    /// 从标准 [`PbrMaterial`] 提取并消毒透射、折射率与厚度参数。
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

    /// 消毒所有浮点字段，过滤非有限值并钳制到物理合法区间。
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

/// 预留给半透明片元的指数高度雾积分挂点参数。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransparentHeightFogHook {
    /// 是否启用片元级高度雾。
    pub enabled: bool,
    /// 雾效线性 RGB 颜色。
    pub fog_color: [f32; 3],
    /// 基础雾密度系数（`[0.0, 10.0]`）。
    pub density: f32,
    /// 高度指数衰减系数（`[0.0, 10.0]`）。
    pub height_falloff: f32,
    /// 基准世界高度。
    pub base_height: f32,
    /// 雾效起始距离（`>= 0.0`）。
    pub start_distance: f32,
    /// 最大雾不透明度上限（`[0.0, 1.0]`）。
    pub max_opacity: f32,
}

impl Default for TransparentHeightFogHook {
    fn default() -> Self {
        Self::disabled()
    }
}

impl TransparentHeightFogHook {
    /// 返回关闭状态的高度雾挂点（零雾效叠加）。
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

    /// 从通用 [`HeightFogConfig`] 桥接构造半透明片元高度雾参数。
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

    /// 消毒并打包为着色器消费的两个 `vec4` 载荷。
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

/// [`TransparentRefractionPart`] 的显式配置参数。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransparentRefractionConfig {
    /// Pass 唯一名称（默认 `"transparent_refraction"`）。
    pub pass_name: String,
    /// 目标场景颜色画布格式（默认 [`CanvasFormat::Rgba16Float`]）。
    pub color_format: CanvasFormat,
    /// 目标只读深度画布格式（默认 [`CanvasFormat::D32Float`]）。
    pub depth_format: CanvasFormat,
    /// 按 64 位 [`RenderLayerMask`] 筛选参与半透明绘制的场景实例。
    pub layer_mask: RenderLayerMask,
    /// 面剔除模式（默认 [`CullMode::None`] 以支持双面玻璃/薄片）。
    pub cull_mode: CullMode,
    /// 正面绕序约定。
    pub front_face: FrontFace,
    /// 是否使用 Reverse-Z 深度约定（`true` 时硬件比较 `GreaterOrEqual` 且前景判定 `sampled_depth > frag_depth`）。
    pub reverse_z: bool,
    /// 是否允许该 Pass 在未被下游消费时仍保持存活。
    pub side_effect: bool,
    /// 是否标记允许离屏抓帧导出。
    pub capture_output: bool,
}

impl Default for TransparentRefractionConfig {
    fn default() -> Self {
        Self::standard(RenderLayerMask::ALL)
    }
}

impl TransparentRefractionConfig {
    /// 构造标准配置（Reverse-Z 只读深度 + `Rgba16Float` 目标 + `ALPHA_BLEND`）。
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

    /// 校验配置合法性（Fail-Fast 拦截空名称或错误画布格式类别）。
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

/// 单个显式半透明绘制条目（用于按相机距离 Back-to-Front 排序并为各对象注入独立材质与折射参数）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransparentDrawInput {
    /// 选中该半透明对象的 64 位 [`RenderLayerMask`]。
    pub layer_mask: RenderLayerMask,
    /// 实例世界空间参考中心（用于计算到相机的距离并执行由远及近排序）。
    pub world_position: [f32; 3],
    /// 组合视图投影与模型矩阵（列主序 `view_proj * model`）。
    pub mvp: [[f32; 4]; 4],
    /// 该半透明对象的颜色与折射材质参数。
    pub material: TransparentRefractionMaterialParams,
}

/// [`TransparentRefractionPart::attach`] 挂载后返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransparentRefractionOutputs {
    /// 注入的半透明 Pass 名称。
    pub pass_name: String,
    /// 写入的场景颜色画布句柄。
    pub color_canvas: CanvasId,
    /// 注册的半透明折射 Graphics PSO 句柄。
    pub pipeline: ShaderPipelineHandle,
}

/// 可插拔三队列半透明排序与基础屏幕空间折射零件。
#[derive(Debug, Clone)]
pub struct TransparentRefractionPart {
    config: TransparentRefractionConfig,
}

impl TransparentRefractionPart {
    /// 校验配置并创建半透明折射零件实例。
    pub fn new(config: TransparentRefractionConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前零件配置只读引用。
    #[must_use]
    pub const fn config(&self) -> &TransparentRefractionConfig {
        &self.config
    }

    /// 检查给定场景实例元数据中是否存在半透明桶（[`RenderPassBucket::Transparent`]）实例。
    #[must_use]
    pub fn has_transparent_instances(&self, instances: &[SortedInstanceMetadata]) -> bool {
        instances
            .iter()
            .any(|item| item.pass_bucket == RenderPassBucket::Transparent)
    }

    /// 构造标准 128 字节 Push Constants 载荷，便于策略或单测复用。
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

    /// 仅当存在半透明实例时挂载半透明折射 Pass；无半透明实例时自动跳过（返回 `Ok(None)`）。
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

    /// 向 [`StrategyFramePlan`] 注入 Back-to-Front 半透明排序与基础折射 Pass。
    ///
    /// - `color_target`：不透明主颜色画布（`LoadOp::Load` + `ALPHA_BLEND`）；
    /// - `depth_target`：不透明主深度画布（`DepthStencilRead`，硬件只读深度测试 `depth_write = false`）；
    /// - `scene_color_copy`：[`SceneSnapshotPart`](crate::passes::SceneSnapshotPart) 产出的不透明背景 HDR 快照；
    /// - `sampled_depth_canvas`：供片元着色器防前景渗色采样的只读深度快照或独立 Prepass 深度画布（须与 `depth_target` 不同）。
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

    /// 按相机距离确定性由远及近（Back-to-Front）排序并挂载多对象半透明折射 Pass。
    ///
    /// 当 `draws` 为空时自动跳过（返回 `Ok(None)`，零额外 Pass 开销）；非空时为每个对象生成独立
    /// Push Constants（支持逐对象 `mvp`、`base_color`、`transmission`、`ior`、`thickness`）。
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
        // Back-to-Front：距离平方降序，平局按原始索引升序保证 100% 确定性。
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

        // 同深度画布同时做 DepthStencilRead 与 SampledRead 应 Fail-Fast。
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
