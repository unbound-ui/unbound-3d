//! 通用可插拔 CSM（Cascaded Shadow Maps）级联方向光阴影零件（[`CsmShadowPart`]）。
//!
//! 提供：
//! - 纯 CPU 确定性 PSSM（Practical Split Scheme）级联视锥分割与正交光空间投影矩阵计算（[`compute_csm_cascades`]）；
//! - 面向任意自定义 `RenderStrategy` 的独立多级联纯深度 Pass 注入（[`CsmShadowPart::attach`]），
//!   外部策略无需接入 PBR 即可按需复用 1..=4 级联阴影贴图，并支持抓取任意指定级联的中间深度图。

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CameraState, CullMode, FrontFace, RenderLayerMask};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    CompareOp, DepthState, DepthStencilAttachmentDesc, DrawCommand, DrawPrimitive,
    GraphicsPipelineDesc, LoadOp, PassCommand, PassDesc, PassKind, PassResourceAccess,
    PassResourceBinding, PolygonMode, PrimitiveTopology, RenderError, RenderResult,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage,
    StencilState, StoreOp, StrategyFramePlan, look_at_rh_glam, orthographic_rh_zo_glam,
};

use crate::passes::position_only_pbr_vertex_layout;
use crate::passes::shaders_spv::CSM_SHADOW_VERT_SPV;

/// 允许的最大 CSM 级联数量。
pub const MAX_CSM_CASCADES: u32 = 4;

/// CSM 阴影深度通道 Push Constants（128 字节）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct CsmShadowPushConstants {
    light_view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
}

/// [`CsmShadowPart`] 的显式配置参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CsmShadowConfig {
    /// 级联 Pass 名称前缀（实际生成 `"{prefix}_cascade_{i}"`）。
    pub pass_name_prefix: String,
    /// 级联阴影画布名称前缀（实际生成 `"{prefix}_cascade_{i}"`）。
    pub shadow_canvas_name_prefix: String,
    /// 级联数量（合法范围：`1..=4`）。
    pub cascade_count: u32,
    /// 单张阴影贴图分辨率（正方形边长，像素，必须 `>= 1`）。
    pub resolution: u32,
    /// PSSM 对数/均匀分割混合权重（`0.0` 为纯均匀分割，`1.0` 为纯对数分割，推荐 `0.5..=0.75`）。
    pub split_lambda: f32,
    /// 阴影覆盖近裁剪距离（必须 `> 0.0`）。
    pub near_plane: f32,
    /// 阴影覆盖远裁剪距离（必须 `> near_plane`）。
    pub far_plane: f32,
    /// 平行光照射方向（从光源指向场景，必须为非零有限向量）。
    pub light_direction: [f32; 3],
    /// 阴影正交视锥体的基础覆盖半径（世界单位，必须 `> 0.0`）。
    pub scene_radius: f32,
    /// 按 64 位 [`RenderLayerMask`] 筛选投射阴影的场景实例。
    pub layer_mask: RenderLayerMask,
    /// 阴影绘制面剔除模式（通常使用 `CullMode::Front` 或 `CullMode::Back`）。
    pub cull_mode: CullMode,
    /// 是否强制阻止死 Pass 剔除（仅在独立抓图调试、无下游采样消费者时设为 `true`）。
    pub side_effect: bool,
    /// 是否允许离屏抓帧导出。
    pub capture_output: bool,
}

impl CsmShadowConfig {
    /// 构造标准 3 级联方向光阴影配置。
    #[must_use]
    pub fn standard(light_direction: [f32; 3], layer_mask: RenderLayerMask) -> Self {
        Self {
            pass_name_prefix: "csm_shadow".to_owned(),
            shadow_canvas_name_prefix: "csm_shadow_depth".to_owned(),
            cascade_count: 3,
            resolution: 512,
            split_lambda: 0.65,
            near_plane: 0.1,
            far_plane: 60.0,
            light_direction,
            scene_radius: 12.0,
            layer_mask,
            cull_mode: CullMode::Back,
            side_effect: false,
            capture_output: true,
        }
    }

    /// 严格校验配置合法性（Fail-Fast 拦截非法级联数、零分辨率、退化光向与非法裁剪面）。
    pub fn validate(&self) -> RenderResult<()> {
        if self.pass_name_prefix.is_empty() || self.shadow_canvas_name_prefix.is_empty() {
            return Err(RenderError::InvalidInput(
                "csm shadow pass_name_prefix and shadow_canvas_name_prefix must not be empty"
                    .to_owned(),
            ));
        }
        if self.cascade_count == 0 || self.cascade_count > MAX_CSM_CASCADES {
            return Err(RenderError::InvalidInput(format!(
                "csm cascade_count ({}) must be within 1..={MAX_CSM_CASCADES}",
                self.cascade_count
            )));
        }
        if self.resolution == 0 {
            return Err(RenderError::InvalidInput(
                "csm shadow resolution must be >= 1".to_owned(),
            ));
        }
        if !self.split_lambda.is_finite() || !(0.0..=1.0).contains(&self.split_lambda) {
            return Err(RenderError::InvalidInput(format!(
                "csm split_lambda ({}) must be finite and within 0.0..=1.0",
                self.split_lambda
            )));
        }
        if !self.near_plane.is_finite()
            || !self.far_plane.is_finite()
            || self.near_plane <= 0.0
            || self.far_plane <= self.near_plane
        {
            return Err(RenderError::InvalidInput(format!(
                "csm near/far planes ({}, {}) must satisfy 0 < near < far",
                self.near_plane, self.far_plane
            )));
        }
        if !self.scene_radius.is_finite() || self.scene_radius <= 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "csm scene_radius ({}) must be finite and > 0",
                self.scene_radius
            )));
        }
        let dir = Vec3::from_array(self.light_direction);
        if !dir.is_finite() || dir.length_squared() < 1e-8 {
            return Err(RenderError::InvalidInput(
                "csm light_direction must be a finite non-zero vector".to_owned(),
            ));
        }
        Ok(())
    }
}

/// 单个 CSM 级联的分割深度区间与光空间正交视图投影矩阵。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CsmCascadeInfo {
    /// 级联序号（`0..cascade_count`）。
    pub index: u32,
    /// 本级联视锥近边界距离。
    pub split_near: f32,
    /// 本级联视锥远边界距离。
    pub split_far: f32,
    /// 本级联对应的正交光空间视图投影矩阵（列主序，标准深度 `[0, 1]`）。
    pub light_view_proj: [[f32; 4]; 4],
}

/// 完整的 CSM 多级联纯 CPU 分割计划。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CsmCascadePlan {
    /// 按级联序号递增排列的级联信息列表。
    pub cascades: Vec<CsmCascadeInfo>,
}

/// 纯 CPU 确定性计算 PSSM 级联分割平面与各向稳定（含 texel snapping）的正交光空间矩阵。
pub fn compute_csm_cascades(
    config: &CsmShadowConfig,
    camera: &CameraState,
) -> RenderResult<CsmCascadePlan> {
    config.validate()?;

    let count = config.cascade_count as usize;
    let near = config.near_plane;
    let far = config.far_plane;
    let ratio = far / near;
    let lambda = config.split_lambda;

    let light_dir = Vec3::from_array(config.light_direction).normalize();
    let up = if light_dir.y.abs() > 0.95 {
        Vec3::Z
    } else {
        Vec3::Y
    };
    let cam_pos = Vec3::from_array(camera.position);
    let cam_forward = Vec3::from_array(camera.forward()).normalize_or(Vec3::NEG_Z);

    let mut cascades = Vec::with_capacity(count);
    let mut prev_split = near;

    for i in 0..count {
        let p = (i + 1) as f32 / count as f32;
        let log_split = near * ratio.powf(p);
        let uniform_split = near + (far - near) * p;
        let split_far = if i + 1 == count {
            far
        } else {
            lambda * log_split + (1.0 - lambda) * uniform_split
        };

        // 计算本级联沿相机视线的中心点与覆盖半径，执行光空间 texel snapping 减少相机平移抖动。
        let mid_dist = 0.5 * (prev_split + split_far);
        let cascade_center = cam_pos + cam_forward * mid_dist.min(config.scene_radius);
        let radius = (config.scene_radius * (split_far / far).clamp(0.25, 1.0)).max(1.0);
        let depth_extent = (radius * 4.0).max(4.0);

        let light_eye = cascade_center - light_dir * (depth_extent * 0.5);
        let view = look_at_rh_glam(light_eye, cascade_center, up);

        // 将级联中心在光视图空间按纹素网格对齐（texel snapping）。
        let texel_size = (radius * 2.0) / (config.resolution as f32);
        let center_ls = view.transform_point3(cascade_center);
        let snapped_x = (center_ls.x / texel_size).floor() * texel_size;
        let snapped_y = (center_ls.y / texel_size).floor() * texel_size;
        let snap_offset = Vec3::new(snapped_x - center_ls.x, snapped_y - center_ls.y, 0.0);
        let snapped_view = Mat4::from_translation(snap_offset) * view;

        let proj = orthographic_rh_zo_glam(radius, 1.0, 0.05, depth_extent);
        let light_view_proj = (proj * snapped_view).to_cols_array_2d();

        cascades.push(CsmCascadeInfo {
            index: i as u32,
            split_near: prev_split,
            split_far,
            light_view_proj,
        });
        prev_split = split_far;
    }

    Ok(CsmCascadePlan { cascades })
}

/// [`CsmShadowPart::attach`] 挂载后向调用方策略返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq)]
pub struct CsmShadowOutputs {
    /// 纯 CPU 计算出的全部级联分割区间与光空间矩阵。
    pub cascade_plan: CsmCascadePlan,
    /// 各级联对应的 Pass 名称列表（与 `shadow_canvases` 一一对应）。
    pub pass_names: Vec<String>,
    /// 各级联对应的 `D32Float` 阴影深度画布句柄列表。
    pub shadow_canvases: Vec<CanvasId>,
    /// 共用的纯深度阴影 Graphics PSO 句柄。
    pub pipeline: ShaderPipelineHandle,
}

/// 可插拔 CSM 级联阴影零件。
#[derive(Debug, Clone)]
pub struct CsmShadowPart {
    config: CsmShadowConfig,
}

impl CsmShadowPart {
    /// 校验配置并创建 CSM 级联阴影零件实例。
    pub fn new(config: CsmShadowConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前配置只读引用。
    #[must_use]
    pub const fn config(&self) -> &CsmShadowConfig {
        &self.config
    }

    /// 向调用方的 [`StrategyFramePlan`] 注入多级联阴影深度画布、纯深度 PSO 与级联绘制 Pass。
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        camera: &CameraState,
        model: [[f32; 4]; 4],
    ) -> RenderResult<CsmShadowOutputs> {
        let cascade_plan = compute_csm_cascades(&self.config, camera)?;
        let push_size = core::mem::size_of::<CsmShadowPushConstants>() as u32;

        // 所有级联复用同一个纯深度 Graphics PSO（fragment_shader = None，零冗余编译）。
        let pipeline = plan.add_pipeline(ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "main".to_owned(),
                spirv_words: CSM_SHADOW_VERT_SPV.to_vec(),
                source_label: "pluggable_csm_shadow.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: push_size,
                    workgroup_size: [0, 0, 0],
                    bindings: Vec::new(),
                },
            },
            fragment_shader: None,
            vertex_layout: position_only_pbr_vertex_layout(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: self.config.cull_mode,
            front_face: FrontFace::CounterClockwise,
            depth_state: DepthState {
                test_enabled: true,
                write_enabled: true,
                compare_op: CompareOp::LessOrEqual,
            },
            stencil_state: StencilState::default(),
            blend_states: Vec::new(),
            color_formats: Vec::new(),
            depth_stencil_format: Some(CanvasFormat::D32Float),
            msaa_samples: 1,
            push_constant_size: push_size,
        }));

        let mut pass_names = Vec::with_capacity(cascade_plan.cascades.len());
        let mut shadow_canvases = Vec::with_capacity(cascade_plan.cascades.len());

        for cascade in &cascade_plan.cascades {
            let canvas_name = format!(
                "{}_cascade_{}",
                self.config.shadow_canvas_name_prefix, cascade.index
            );
            let pass_name = format!("{}_cascade_{}", self.config.pass_name_prefix, cascade.index);

            let shadow_canvas = plan.add_canvas(CanvasDesc {
                name: canvas_name,
                format: CanvasFormat::D32Float,
                dimension: CanvasDimension::D2,
                extent: CanvasExtent::Absolute {
                    width: self.config.resolution,
                    height: self.config.resolution,
                },
                msaa_samples: 1,
                lifetime: CanvasLifetime::Transient,
                usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT
                    | CanvasUsage::SAMPLED
                    | CanvasUsage::TRANSFER_SRC,
            });

            let push_payload = CsmShadowPushConstants {
                light_view_proj: cascade.light_view_proj,
                model,
            };

            plan.add_pass(PassDesc {
                name: pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![PassResourceBinding {
                    canvas: shadow_canvas,
                    access: PassResourceAccess::DepthStencilWrite,
                }],
                color_attachments: Vec::new(),
                depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                    canvas: shadow_canvas,
                    depth_load_op: LoadOp::Clear(1.0),
                    depth_store_op: StoreOp::Store,
                    stencil_load_op: LoadOp::DontCare,
                    stencil_store_op: StoreOp::DontCare,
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

            pass_names.push(pass_name);
            shadow_canvases.push(shadow_canvas);
        }

        Ok(CsmShadowOutputs {
            cascade_plan,
            pass_names,
            shadow_canvases,
            pipeline,
        })
    }
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use unbound_3d_core::{CameraState, RenderLayerMask};
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        StrategyFramePlan,
    };

    use super::{CsmShadowConfig, CsmShadowPart, compute_csm_cascades};

    #[test]
    fn csm_cascades_split_monotonically_and_reject_invalid_configs() {
        let mut cfg = CsmShadowConfig::standard([0.0, -1.0, -0.5], RenderLayerMask::DEFAULT);
        cfg.cascade_count = 3;
        let cam = CameraState::default();
        let plan = compute_csm_cascades(&cfg, &cam).expect("valid csm cascade plan");
        assert_eq!(plan.cascades.len(), 3);
        assert!((plan.cascades[0].split_near - cfg.near_plane).abs() < 1e-5);
        assert!((plan.cascades[2].split_far - cfg.far_plane).abs() < 1e-5);
        for w in plan.cascades.windows(2) {
            assert!(w[0].split_far > w[0].split_near);
            assert!((w[0].split_far - w[1].split_near).abs() < 1e-5);
            assert!(w[1].split_far > w[0].split_far);
        }
        for c in &plan.cascades {
            for col in c.light_view_proj {
                for v in col {
                    assert!(v.is_finite(), "cascade matrix must not contain NaN/Inf");
                }
            }
        }

        // 零光向与越界级联数必须 Fail-Fast 报错。
        let mut bad_dir = cfg.clone();
        bad_dir.light_direction = [0.0, 0.0, 0.0];
        assert!(CsmShadowPart::new(bad_dir).is_err());

        let mut bad_count = cfg.clone();
        bad_count.cascade_count = 5;
        assert!(CsmShadowPart::new(bad_count).is_err());

        let part = CsmShadowPart::new(cfg).expect("valid csm part");
        let mut frame_plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let outputs = part
            .attach(&mut frame_plan, &cam, Mat4::IDENTITY.to_cols_array_2d())
            .expect("attach csm part");
        assert_eq!(outputs.pass_names.len(), 3);
        assert_eq!(outputs.shadow_canvases.len(), 3);
        assert!(frame_plan.validate().is_ok());
    }
}
