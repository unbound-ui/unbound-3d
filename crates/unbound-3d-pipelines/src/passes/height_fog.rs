//! 画风中立的距离与指数高度雾可插拔 Pass 零件（[`HeightFogPart`]）。
//!
//! 仅依赖 `unbound-3d-core` 与 `unbound-3d-render` 公开契约，在 HDR 空间消费上游不透明/天空颜色画布与
//! Reverse-Z 深度画布（`D32Float`），输出叠雾后的 HDR 颜色画布：
//! - 几何片元（`depth > HEIGHT_FOG_SKY_DEPTH_THRESHOLD`）：重建世界坐标并执行解析指数高度雾积分 + 太阳方向前向散射；
//! - 天空背景片元（`depth <= HEIGHT_FOG_SKY_DEPTH_THRESHOLD`）：按视线仰角 `abs(ray_dir.y)` 与 `sky_horizon_blend`
//!   做地平线柔化，完整保留高空大气散射与太阳盘；
//! - 运行时开关（`fog.enabled == false`）：自动切换零偏移直通管线，逐纹素无损拷贝输入 HDR 与 Alpha。
//!
//! 共享 Slang 模块位于 `crates/unbound-3d-render/shaders/modules/unbound/height_fog.slang`，
//! 与本模块的 GPU 着色器及 CPU 参考实现 [`eval_height_fog_cpu`] / [`eval_sky_horizon_fog_cpu`] 数学完全同构，
//! 可供半透明前向 Pass 与自定义风格化着色器直接 `import unbound.height_fog;` 复用。

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CameraProjection, CameraState, CullMode, FrontFace, HeightFogConfig, Vec3};
use unbound_3d_render::{
    BlendState, CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
    CanvasUsage, ColorAttachmentDesc, DepthState, DrawCommand, DrawPrimitive, GraphicsPipelineDesc,
    LoadOp, PassCommand, PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode,
    PrimitiveTopology, RenderError, RenderResult, ShaderBindingDesc, ShaderBindingKind,
    ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage,
    StencilState, StoreOp, StrategyFramePlan, VertexInputLayout,
};

use crate::passes::shaders_spv::FULLSCREEN_UV_VERT_SPV;

/// Reverse-Z 深度下判定天空背景像素的阈值（`depth <= 1e-6` 视为远平面天空）。
pub const HEIGHT_FOG_SKY_DEPTH_THRESHOLD: f32 = 1e-6;

/// 与 `unbound/height_fog.slang` 中 `HeightFogParams` 逐字节对齐的 64 字节共享 Uniform 数据块。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct HeightFogUniform {
    /// `xyz` = 雾效基础线性 RGB 颜色，`w` = 基础雾密度系数 `density`。
    pub fog_color_and_density: [f32; 4],
    /// `xyz` = 太阳前向散射线性 RGB 颜色，`w` = 方向散射锐度指数 `inscattering_exponent`。
    pub inscattering_color_and_exponent: [f32; 4],
    /// `x` = `height_falloff`，`y` = `base_height`，`z` = `start_distance`，`w` = `max_opacity`。
    pub height_and_distance: [f32; 4],
    /// `xyz` = 归一化指向主光源（太阳）的世界空间方向，`w` = `sky_horizon_blend`。
    pub sun_dir_and_horizon: [f32; 4],
}

impl HeightFogUniform {
    /// 从 [`HeightFogConfig`] 与主光源方向构造消毒后的 64 字节 GPU 参数块。
    #[must_use]
    pub fn from_config(config: &HeightFogConfig, sun_dir: [f32; 3]) -> Self {
        let cfg = config.sanitized();
        let safe_sun = safe_normalize_vec3(sun_dir, [0.0, 1.0, 0.0]);
        Self {
            fog_color_and_density: [
                cfg.fog_color[0],
                cfg.fog_color[1],
                cfg.fog_color[2],
                cfg.density,
            ],
            inscattering_color_and_exponent: [
                cfg.inscattering_color[0],
                cfg.inscattering_color[1],
                cfg.inscattering_color[2],
                cfg.inscattering_exponent,
            ],
            height_and_distance: [
                cfg.height_falloff,
                cfg.base_height,
                cfg.start_distance,
                cfg.max_opacity,
            ],
            sun_dir_and_horizon: [safe_sun[0], safe_sun[1], safe_sun[2], cfg.sky_horizon_blend],
        }
    }
}

/// 高度雾全屏 Pass 的 128 字节 Push Constants（满足 Vulkan 1.3 最小保证上限）。
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct HeightFogPushConstants {
    /// `xyz` = 相机世界位置，`w` = 近裁剪面距离 `near`。
    cam_pos_near: [f32; 4],
    /// `xyz` = 缩放后相机右轴，`w` = 远裁剪面距离 `far`。
    cam_right_far: [f32; 4],
    /// `xyz` = 缩放后相机上轴，`w` = 投影模式标志（`1.0` 正交，`0.0` 透视）。
    cam_up_ortho: [f32; 4],
    /// `xyz` = 相机单位前向向量，`w` = 保留对齐槽。
    cam_forward_pad: [f32; 4],
    /// 64 字节共享高度雾参数块。
    fog: HeightFogUniform,
}

impl HeightFogPushConstants {
    /// 根据相机状态、视口尺寸、高度雾配置与太阳方向打包 128 字节 Push Constants。
    fn build(
        camera: &CameraState,
        viewport_width: u32,
        viewport_height: u32,
        fog_config: &HeightFogConfig,
        sun_dir: [f32; 3],
    ) -> Self {
        let aspect = (viewport_width as f32 / viewport_height.max(1) as f32).clamp(1e-3, 1e3);
        let (cam_pos, right_scaled, up_scaled, forward, near, far, is_ortho) =
            extract_camera_basis(camera, aspect);
        Self {
            cam_pos_near: [cam_pos.x, cam_pos.y, cam_pos.z, near],
            cam_right_far: [right_scaled.x, right_scaled.y, right_scaled.z, far],
            cam_up_ortho: [
                up_scaled.x,
                up_scaled.y,
                up_scaled.z,
                if is_ortho { 1.0 } else { 0.0 },
            ],
            cam_forward_pad: [forward.x, forward.y, forward.z, 0.0],
            fog: HeightFogUniform::from_config(fog_config, sun_dir),
        }
    }
}

/// CPU 侧高度雾求值结果（与 `unbound/height_fog.slang::HeightFogEval` 严格同构）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightFogEvalCpu {
    /// 雾效不透明度因子（`[0.0, max_opacity]`）。
    pub fog_factor: f32,
    /// 融合基础雾色与太阳前向散射后的线性 RGB 雾色。
    pub fog_color: [f32; 3],
}

/// CPU 侧太阳方向前向散射雾色参考实现（与 `unbound/height_fog.slang::eval_fog_inscattering_color` 同构）。
#[must_use]
pub fn eval_fog_inscattering_color_cpu(
    ray_dir: [f32; 3],
    sun_dir: [f32; 3],
    base_fog_color: [f32; 3],
    inscattering_color: [f32; 3],
    inscattering_exponent: f32,
) -> [f32; 3] {
    let safe_ray = safe_normalize_vec3(ray_dir, [0.0, 0.0, -1.0]);
    let safe_sun = safe_normalize_vec3(sun_dir, [0.0, 1.0, 0.0]);
    let cos_theta =
        (safe_ray[0] * safe_sun[0] + safe_ray[1] * safe_sun[1] + safe_ray[2] * safe_sun[2])
            .clamp(0.0, 1.0);
    let exponent = if inscattering_exponent.is_finite() {
        inscattering_exponent.clamp(1.0, 64.0)
    } else {
        8.0
    };
    let scatter_weight = cos_theta.powf(exponent);
    let mut out = [0.0_f32; 3];
    for i in 0..3 {
        let base = sanitize_hdr_scalar(base_fog_color[i]);
        let scatter = sanitize_hdr_scalar(inscattering_color[i]);
        out[i] = base + (scatter - base) * scatter_weight;
    }
    out
}

/// CPU 侧解析指数高度雾积分参考实现（与 `unbound/height_fog.slang::eval_height_fog` 同构）。
#[must_use]
pub fn eval_height_fog_cpu(
    world_pos: [f32; 3],
    cam_pos: [f32; 3],
    sun_dir: [f32; 3],
    config: &HeightFogConfig,
) -> HeightFogEvalCpu {
    let cfg = config.sanitized();
    let delta = [
        world_pos[0] - cam_pos[0],
        world_pos[1] - cam_pos[1],
        world_pos[2] - cam_pos[2],
    ];
    let total_dist = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let ray_dir = safe_normalize_vec3(delta, [0.0, 0.0, -1.0]);
    let fog_color = eval_fog_inscattering_color_cpu(
        ray_dir,
        sun_dir,
        cfg.fog_color,
        cfg.inscattering_color,
        cfg.inscattering_exponent,
    );

    if cfg.density <= 1e-6
        || cfg.max_opacity <= 1e-6
        || !total_dist.is_finite()
        || total_dist <= cfg.start_distance + 1e-5
    {
        return HeightFogEvalCpu {
            fog_factor: 0.0,
            fog_color,
        };
    }

    let eff_dist = (total_dist - cfg.start_distance).max(0.0);
    let seg_start_y = cam_pos[1] + ray_dir[1] * cfg.start_distance;
    let delta_y = world_pos[1] - seg_start_y;
    let start_exp = (-cfg.height_falloff * (seg_start_y - cfg.base_height)).clamp(-40.0, 20.0);
    let u = cfg.height_falloff * delta_y;
    let height_integral = if u.abs() < 1e-4 {
        start_exp.exp() * (1.0 - 0.5 * u + (u * u) / 6.0)
    } else {
        let end_exp = (start_exp - u).clamp(-40.0, 20.0);
        (start_exp.exp() - end_exp.exp()) / u
    };
    let optical_depth = (cfg.density * eff_dist * height_integral.max(0.0)).clamp(0.0, 60.0);
    let fog_factor = (1.0 - (-optical_depth).exp()).clamp(0.0, cfg.max_opacity);

    HeightFogEvalCpu {
        fog_factor,
        fog_color,
    }
}

/// CPU 侧天空地平线仰角柔化参考实现（与 `unbound/height_fog.slang::eval_sky_horizon_fog` 同构）。
#[must_use]
pub fn eval_sky_horizon_fog_cpu(
    ray_dir: [f32; 3],
    cam_pos: [f32; 3],
    sun_dir: [f32; 3],
    config: &HeightFogConfig,
) -> HeightFogEvalCpu {
    let cfg = config.sanitized();
    let safe_ray = safe_normalize_vec3(ray_dir, [0.0, 0.0, -1.0]);
    let fog_color = eval_fog_inscattering_color_cpu(
        safe_ray,
        sun_dir,
        cfg.fog_color,
        cfg.inscattering_color,
        cfg.inscattering_exponent,
    );

    if cfg.density <= 1e-6 || cfg.max_opacity <= 1e-6 || cfg.sky_horizon_blend <= 1e-6 {
        return HeightFogEvalCpu {
            fog_factor: 0.0,
            fog_color,
        };
    }

    let elevation = safe_ray[1].abs();
    let cam_above_base = (cam_pos[1] - cfg.base_height).max(0.0);
    let altitude_atten = (-(cfg.height_falloff * cam_above_base).clamp(0.0, 20.0)).exp();
    let horizon_band = (-elevation * (8.0 + cfg.height_falloff * 12.0)).exp();
    let density_weight = 1.0 - (-(cfg.density * 50.0 * altitude_atten).clamp(0.0, 60.0)).exp();
    let fog_factor =
        (cfg.sky_horizon_blend * horizon_band * density_weight).clamp(0.0, cfg.max_opacity);

    HeightFogEvalCpu {
        fog_factor,
        fog_color,
    }
}

/// CPU 侧线性 HDR 叠雾参考实现（与 `unbound/height_fog.slang::apply_height_fog` 同构）。
#[must_use]
pub fn apply_height_fog_cpu(scene_hdr: [f32; 3], fog: HeightFogEvalCpu) -> [f32; 3] {
    let f = if fog.fog_factor.is_finite() {
        fog.fog_factor.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut out = [0.0_f32; 3];
    for i in 0..3 {
        let s = sanitize_hdr_scalar(scene_hdr[i]);
        let c = sanitize_hdr_scalar(fog.fog_color[i]);
        out[i] = s + (c - s) * f;
    }
    out
}

/// [`HeightFogPart`] 的显式 Pass 级配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeightFogPassConfig {
    /// 归属 `unbound-3d-core` 的距离与指数高度雾物理/视觉参数。
    pub fog: HeightFogConfig,
    /// 注入 RenderGraph 的 Pass 唯一名称（默认 `"post_height_fog"`）。
    pub pass_name: String,
    /// 使用 [`HeightFogPart::attach_transient`] 时创建的瞬态 HDR 输出画布名称（默认 `"hdr_height_fog"`）。
    pub output_canvas_name: String,
    /// 是否标记该 Pass 具备外部副作用（防止未被消费时被死 Pass 剔除）。
    pub side_effect: bool,
    /// 是否允许离屏抓帧导出该 Pass 输出。
    pub capture_output: bool,
}

impl HeightFogPassConfig {
    /// 基于显式 [`HeightFogConfig`] 构造标准 Pass 配置。
    #[must_use]
    pub fn new(fog: HeightFogConfig) -> Self {
        Self {
            fog,
            pass_name: "post_height_fog".to_owned(),
            output_canvas_name: "hdr_height_fog".to_owned(),
            side_effect: false,
            capture_output: true,
        }
    }

    /// 校验 Pass 配置与底层 [`HeightFogConfig`] 合法性（Fail-Fast）。
    pub fn validate(&self) -> RenderResult<()> {
        if self.pass_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "height_fog pass_name must not be empty".to_owned(),
            ));
        }
        if self.output_canvas_name.is_empty() {
            return Err(RenderError::InvalidInput(
                "height_fog output_canvas_name must not be empty".to_owned(),
            ));
        }
        if !self.fog.is_valid() {
            return Err(RenderError::InvalidInput(
                "height_fog fog config contains invalid or out-of-range parameters".to_owned(),
            ));
        }
        Ok(())
    }
}

/// [`HeightFogPart::attach`] 挂载后向调用方策略返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeightFogOutputs {
    /// 注入的 Pass 名称。
    pub pass_name: String,
    /// 输出 HDR 颜色画布句柄。
    pub output_canvas: CanvasId,
    /// 本帧实际挂载的 Graphics PSO 句柄（启用态为高度雾着色器，关闭态为零偏移直通着色器）。
    pub pipeline: ShaderPipelineHandle,
    /// 本帧是否启用了高度雾计算（`false` 表示零偏移直通）。
    pub fog_enabled: bool,
}

/// 画风中立的可插拔距离与指数高度雾 Pass 零件。
#[derive(Debug, Clone)]
pub struct HeightFogPart {
    config: HeightFogPassConfig,
}

impl HeightFogPart {
    /// 校验配置并创建高度雾 Pass 零件实例。
    pub fn new(config: HeightFogPassConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 直接从 [`HeightFogConfig`] 构造标准高度雾 Pass 零件。
    pub fn from_fog(fog: HeightFogConfig) -> RenderResult<Self> {
        Self::new(HeightFogPassConfig::new(fog))
    }

    /// 返回当前完整 Pass 配置只读引用。
    #[must_use]
    pub const fn config(&self) -> &HeightFogPassConfig {
        &self.config
    }

    /// 返回当前 [`HeightFogConfig`] 只读引用。
    #[must_use]
    pub const fn fog_config(&self) -> &HeightFogConfig {
        &self.config.fog
    }

    /// 运行时动态更新完整 Pass 配置（支持零重建切换 `enabled` 与全部雾效参数）。
    pub fn set_config(&mut self, config: HeightFogPassConfig) -> RenderResult<()> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// 运行时动态更新高度雾参数配置。
    pub fn set_fog_config(&mut self, fog: HeightFogConfig) -> RenderResult<()> {
        if !fog.is_valid() {
            return Err(RenderError::InvalidInput(
                "height_fog fog config contains invalid or out-of-range parameters".to_owned(),
            ));
        }
        self.config.fog = fog;
        Ok(())
    }

    /// 创建一份 `Rgba16Float` 全屏瞬态输出画布并将高度雾 Pass 挂载至 [`StrategyFramePlan`]。
    #[allow(clippy::too_many_arguments)]
    pub fn attach_transient(
        &self,
        plan: &mut StrategyFramePlan,
        hdr_input_canvas: CanvasId,
        depth_canvas: CanvasId,
        camera: &CameraState,
        sun_dir: [f32; 3],
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<HeightFogOutputs> {
        let output_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.output_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        self.attach(
            plan,
            hdr_input_canvas,
            depth_canvas,
            output_canvas,
            camera,
            sun_dir,
            viewport_width,
            viewport_height,
        )
    }

    /// 将距离与指数高度雾 Pass 挂载至调用方指定的 `output_canvas`。
    ///
    /// - `hdr_input_canvas`：上游 HDR 颜色画布句柄（需包含 `CanvasUsage::SAMPLED`）；
    /// - `depth_canvas`：上游 Reverse-Z 深度画布句柄（需为深度格式并包含 `CanvasUsage::SAMPLED`）；
    /// - `output_canvas`：目标 HDR 颜色输出画布句柄（需为非深度颜色格式且与 `hdr_input_canvas` 不同）；
    /// - `camera`：当前帧相机快照（用于重建世界空间坐标与视线仰角）；
    /// - `sun_dir`：指向主光源（太阳）的世界空间方向（用于前向散射着色）。
    #[allow(clippy::too_many_arguments)]
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        hdr_input_canvas: CanvasId,
        depth_canvas: CanvasId,
        output_canvas: CanvasId,
        camera: &CameraState,
        sun_dir: [f32; 3],
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<HeightFogOutputs> {
        if viewport_width == 0 || viewport_height == 0 {
            return Err(RenderError::InvalidInput(format!(
                "height_fog viewport dimensions must be non-zero, got {viewport_width}x{viewport_height}"
            )));
        }
        if hdr_input_canvas == output_canvas {
            return Err(RenderError::InvalidInput(
                "height_fog hdr_input_canvas and output_canvas must be distinct canvases"
                    .to_owned(),
            ));
        }

        let Some(input_desc) = plan.canvases.get(hdr_input_canvas.raw() as usize) else {
            return Err(RenderError::InvalidInput(format!(
                "height_fog hdr_input_canvas {} out of bounds",
                hdr_input_canvas.raw()
            )));
        };
        if input_desc.format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "height_fog hdr_input_canvas format {:?} must be a color format",
                input_desc.format
            )));
        }

        let Some(depth_desc) = plan.canvases.get(depth_canvas.raw() as usize) else {
            return Err(RenderError::InvalidInput(format!(
                "height_fog depth_canvas {} out of bounds",
                depth_canvas.raw()
            )));
        };
        if !depth_desc.format.has_depth() {
            return Err(RenderError::InvalidInput(format!(
                "height_fog depth_canvas format {:?} must be a depth format",
                depth_desc.format
            )));
        }

        let Some(output_desc) = plan.canvases.get(output_canvas.raw() as usize) else {
            return Err(RenderError::InvalidInput(format!(
                "height_fog output_canvas {} out of bounds",
                output_canvas.raw()
            )));
        };
        if output_desc.format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "height_fog output_canvas format {:?} must be a color format",
                output_desc.format
            )));
        }
        let output_format = output_desc.format;

        if self.config.fog.enabled {
            let push_size = core::mem::size_of::<HeightFogPushConstants>() as u32;
            let pipeline = plan.add_pipeline(build_fullscreen_fog_pipeline(
                HEIGHT_FOG_FRAG_SPV,
                "pluggable_height_fog.frag",
                output_format,
                push_size,
                dual_sampled_bindings(),
            ));
            let pc = HeightFogPushConstants::build(
                camera,
                viewport_width,
                viewport_height,
                &self.config.fog,
                sun_dir,
            );
            plan.add_pass(PassDesc {
                name: self.config.pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: hdr_input_canvas,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: depth_canvas,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: output_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: output_canvas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: self.config.side_effect,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline,
                    push_constants: bytemuck::bytes_of(&pc).to_vec(),
                    primitive: DrawPrimitive::FullscreenTriangle,
                })],
            });
            Ok(HeightFogOutputs {
                pass_name: self.config.pass_name.clone(),
                output_canvas,
                pipeline,
                fog_enabled: true,
            })
        } else {
            let pipeline = plan.add_pipeline(build_fullscreen_fog_pipeline(
                HEIGHT_FOG_PASSTHROUGH_FRAG_SPV,
                "pluggable_height_fog_passthrough.frag",
                output_format,
                0,
                single_sampled_bindings(),
            ));
            plan.add_pass(PassDesc {
                name: self.config.pass_name.clone(),
                kind: PassKind::Graphics,
                accesses: vec![
                    PassResourceBinding {
                        canvas: hdr_input_canvas,
                        access: PassResourceAccess::SampledRead,
                    },
                    PassResourceBinding {
                        canvas: output_canvas,
                        access: PassResourceAccess::ColorAttachmentWrite,
                    },
                ],
                color_attachments: vec![ColorAttachmentDesc {
                    canvas: output_canvas,
                    load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store_op: StoreOp::Store,
                    resolve_target: None,
                }],
                depth_stencil_attachment: None,
                side_effect: self.config.side_effect,
                capture_output: self.config.capture_output,
                commands: vec![PassCommand::Draw(DrawCommand {
                    pipeline,
                    push_constants: Vec::new(),
                    primitive: DrawPrimitive::FullscreenTriangle,
                })],
            });
            Ok(HeightFogOutputs {
                pass_name: self.config.pass_name.clone(),
                output_canvas,
                pipeline,
                fog_enabled: false,
            })
        }
    }
}

/// 从 [`CameraState`] 与视口宽高比提取与 `camera_view_proj` 严格等价的正交基与裁剪面参数。
///
/// 返回 `(cam_pos, right_scaled, up_scaled, forward, near, far, is_ortho)`。
fn extract_camera_basis(
    camera: &CameraState,
    aspect: f32,
) -> (Vec3, Vec3, Vec3, Vec3, f32, f32, bool) {
    let eye = Vec3::from_array(camera.position);
    let target = Vec3::from_array(camera.target);
    let up_hint = Vec3::from_array(camera.up);

    let raw_forward = target - eye;
    let forward = if raw_forward.is_finite() && raw_forward.length_squared() > 1e-12 {
        raw_forward.normalize()
    } else {
        Vec3::NEG_Z
    };
    let safe_up = if up_hint.is_finite() && up_hint.length_squared() > 1e-12 {
        up_hint.normalize()
    } else {
        Vec3::Y
    };
    let raw_right = forward.cross(safe_up);
    let right = if raw_right.is_finite() && raw_right.length_squared() > 1e-12 {
        raw_right.normalize()
    } else {
        let fallback_up = if forward.y.abs() < 0.99 {
            Vec3::Y
        } else {
            Vec3::Z
        };
        forward.cross(fallback_up).normalize()
    };
    let cam_up = right.cross(forward).normalize();

    let near = if camera.near.is_finite() && camera.near > 1e-5 {
        camera.near
    } else {
        0.1
    };
    let far = if camera.far.is_finite() && camera.far > near + 1e-4 {
        camera.far
    } else {
        (near + 100.0).max(near * 10.0)
    };

    let (half_x, half_y, is_ortho) = match camera.projection {
        CameraProjection::Perspective { fov_y_rad } => {
            let safe_fov = if fov_y_rad.is_finite() {
                fov_y_rad.clamp(0.01, core::f32::consts::PI - 0.01)
            } else {
                core::f32::consts::FRAC_PI_4
            };
            let tan_half_y = (safe_fov * 0.5).tan();
            (tan_half_y * aspect, tan_half_y, false)
        }
        CameraProjection::Orthographic { half_height } => {
            let safe_h = if half_height.is_finite() && half_height > 1e-5 {
                half_height
            } else {
                5.0
            };
            (safe_h * aspect, safe_h, true)
        }
    };

    (
        eye,
        right * half_x,
        cam_up * half_y,
        forward,
        near,
        far,
        is_ortho,
    )
}

#[inline]
fn sanitize_hdr_scalar(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 65000.0)
    } else {
        0.0
    }
}

#[inline]
fn safe_normalize_vec3(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return fallback;
    }
    let inv = len_sq.sqrt().recip();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

fn single_sampled_bindings() -> Vec<ShaderBindingDesc> {
    vec![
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
    ]
}

fn dual_sampled_bindings() -> Vec<ShaderBindingDesc> {
    vec![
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
    ]
}

fn build_fullscreen_fog_pipeline(
    frag_spv: &[u32],
    frag_label: &str,
    color_format: CanvasFormat,
    push_constant_size: u32,
    bindings: Vec<ShaderBindingDesc>,
) -> ShaderPipelineDesc {
    ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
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
            spirv_words: frag_spv.to_vec(),
            source_label: frag_label.to_owned(),
            reflection: ShaderReflectionDesc {
                push_constant_size,
                workgroup_size: [0, 0, 0],
                bindings,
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
        color_formats: vec![color_format],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size,
    })
}

#[rustfmt::skip]
const HEIGHT_FOG_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000574, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x00000032, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x000b000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000070,
    0x00000097, 0x0000009b, 0x000000a8, 0x000000bb, 0x0000022a, 0x00030010, 0x00000004, 0x00000007,
    0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00080005,
    0x0000006e, 0x67696548, 0x6f467468, 0x73755067, 0x6e6f4368, 0x6e617473, 0x00007374, 0x00070006,
    0x0000006e, 0x00000000, 0x5f6d6163, 0x5f736f70, 0x7261656e, 0x00000000, 0x00070006, 0x0000006e,
    0x00000001, 0x5f6d6163, 0x68676972, 0x61665f74, 0x00000072, 0x00070006, 0x0000006e, 0x00000002,
    0x5f6d6163, 0x6f5f7075, 0x6f687472, 0x00000000, 0x00070006, 0x0000006e, 0x00000003, 0x5f6d6163,
    0x77726f66, 0x5f647261, 0x00646170, 0x00090006, 0x0000006e, 0x00000004, 0x5f676f66, 0x6f6c6f63,
    0x6e615f72, 0x65645f64, 0x7469736e, 0x00000079, 0x000b0006, 0x0000006e, 0x00000005, 0x63736e69,
    0x65747461, 0x676e6972, 0x6c6f635f, 0x615f726f, 0x655f646e, 0x6e6f7078, 0x00746e65, 0x00080006,
    0x0000006e, 0x00000006, 0x67696568, 0x615f7468, 0x645f646e, 0x61747369, 0x0065636e, 0x00080006,
    0x0000006e, 0x00000007, 0x5f6e7573, 0x5f726964, 0x5f646e61, 0x69726f68, 0x006e6f7a, 0x00030005,
    0x00000070, 0x00006370, 0x00050005, 0x00000097, 0x64685f75, 0x6f635f72, 0x00726f6c, 0x00050005,
    0x0000009b, 0x61735f75, 0x656c706d, 0x00000072, 0x00040005, 0x000000a8, 0x76755f76, 0x00000000,
    0x00040005, 0x000000bb, 0x65645f75, 0x00687470, 0x00040005, 0x0000022a, 0x6f635f6f, 0x00726f6c,
    0x00030047, 0x0000006e, 0x00000002, 0x00050048, 0x0000006e, 0x00000000, 0x00000023, 0x00000000,
    0x00050048, 0x0000006e, 0x00000001, 0x00000023, 0x00000010, 0x00050048, 0x0000006e, 0x00000002,
    0x00000023, 0x00000020, 0x00050048, 0x0000006e, 0x00000003, 0x00000023, 0x00000030, 0x00050048,
    0x0000006e, 0x00000004, 0x00000023, 0x00000040, 0x00050048, 0x0000006e, 0x00000005, 0x00000023,
    0x00000050, 0x00050048, 0x0000006e, 0x00000006, 0x00000023, 0x00000060, 0x00050048, 0x0000006e,
    0x00000007, 0x00000023, 0x00000070, 0x00040047, 0x00000097, 0x00000021, 0x00000000, 0x00040047,
    0x00000097, 0x00000022, 0x00000000, 0x00040047, 0x0000009b, 0x00000021, 0x00000002, 0x00040047,
    0x0000009b, 0x00000022, 0x00000000, 0x00040047, 0x000000a8, 0x0000001e, 0x00000000, 0x00040047,
    0x000000bb, 0x00000021, 0x00000001, 0x00040047, 0x000000bb, 0x00000022, 0x00000000, 0x00040047,
    0x0000022a, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x0000000c, 0x00000006, 0x00000003, 0x00020014,
    0x0000001b, 0x0004002b, 0x00000006, 0x00000026, 0x00000000, 0x0004002b, 0x00000006, 0x00000029,
    0x477de800, 0x00040015, 0x0000002e, 0x00000020, 0x00000000, 0x0004002b, 0x0000002e, 0x0000002f,
    0x00000000, 0x0004002b, 0x0000002e, 0x00000034, 0x00000001, 0x0004002b, 0x0000002e, 0x00000039,
    0x00000002, 0x0004002b, 0x00000006, 0x0000004c, 0x358637bd, 0x0004002b, 0x00000006, 0x0000005a,
    0xbf800000, 0x0006002c, 0x0000000c, 0x0000005b, 0x00000026, 0x00000026, 0x0000005a, 0x0004002b,
    0x00000006, 0x00000061, 0x3f800000, 0x0006002c, 0x0000000c, 0x00000062, 0x00000026, 0x00000061,
    0x00000026, 0x00040017, 0x0000006d, 0x00000006, 0x00000004, 0x000a001e, 0x0000006e, 0x0000006d,
    0x0000006d, 0x0000006d, 0x0000006d, 0x0000006d, 0x0000006d, 0x0000006d, 0x0000006d, 0x00040020,
    0x0000006f, 0x00000009, 0x0000006e, 0x0004003b, 0x0000006f, 0x00000070, 0x00000009, 0x00040015,
    0x00000071, 0x00000020, 0x00000001, 0x0004002b, 0x00000071, 0x00000072, 0x00000005, 0x0004002b,
    0x0000002e, 0x00000073, 0x00000003, 0x00040020, 0x00000074, 0x00000009, 0x00000006, 0x0004002b,
    0x00000006, 0x00000077, 0x42800000, 0x0004002b, 0x00000071, 0x0000007e, 0x00000004, 0x00040020,
    0x00000080, 0x00000009, 0x0000006d, 0x00040017, 0x00000092, 0x00000071, 0x00000002, 0x00090019,
    0x00000095, 0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000,
    0x00040020, 0x00000096, 0x00000000, 0x00000095, 0x0004003b, 0x00000096, 0x00000097, 0x00000000,
    0x0002001a, 0x00000099, 0x00040020, 0x0000009a, 0x00000000, 0x00000099, 0x0004003b, 0x0000009a,
    0x0000009b, 0x00000000, 0x0003001b, 0x0000009d, 0x00000095, 0x0004002b, 0x00000071, 0x0000009f,
    0x00000000, 0x0004002b, 0x00000071, 0x000000a2, 0x00000001, 0x0005002c, 0x00000092, 0x000000a3,
    0x000000a2, 0x000000a2, 0x00040017, 0x000000a6, 0x00000006, 0x00000002, 0x00040020, 0x000000a7,
    0x00000001, 0x000000a6, 0x0004003b, 0x000000a7, 0x000000a8, 0x00000001, 0x0005002c, 0x00000092,
    0x000000ae, 0x0000009f, 0x0000009f, 0x0004003b, 0x00000096, 0x000000bb, 0x00000000, 0x0004002b,
    0x00000006, 0x000000d6, 0x40000000, 0x0004002b, 0x00000006, 0x000000e1, 0x3727c5ac, 0x0004002b,
    0x00000006, 0x000000e7, 0x38d1b717, 0x0004002b, 0x00000071, 0x000000ec, 0x00000002, 0x0004002b,
    0x00000006, 0x000000ef, 0x3f000000, 0x0004002b, 0x00000071, 0x00000104, 0x00000003, 0x0004002b,
    0x00000006, 0x00000117, 0x41200000, 0x0004002b, 0x00000071, 0x0000011a, 0x00000006, 0x0004002b,
    0x00000071, 0x0000012a, 0x00000007, 0x0004002b, 0x00000006, 0x0000015c, 0x41a00000, 0x0004002b,
    0x00000006, 0x00000163, 0x41000000, 0x0004002b, 0x00000006, 0x00000165, 0x41400000, 0x0004002b,
    0x00000006, 0x0000016c, 0x42480000, 0x0004002b, 0x00000006, 0x00000170, 0x42700000, 0x0004002b,
    0x00000006, 0x000001e8, 0xc2200000, 0x00040020, 0x00000229, 0x00000003, 0x0000006d, 0x0004003b,
    0x00000229, 0x0000022a, 0x00000003, 0x0005002c, 0x000000a6, 0x00000572, 0x00000061, 0x00000061,
    0x0004002b, 0x00000006, 0x00000573, 0x3e2aaaab, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000095, 0x00000098, 0x00000097, 0x0004003d,
    0x00000099, 0x0000009c, 0x0000009b, 0x00050056, 0x0000009d, 0x0000009e, 0x00000098, 0x0000009c,
    0x00040064, 0x00000095, 0x000000a0, 0x0000009e, 0x00050067, 0x00000092, 0x000000a1, 0x000000a0,
    0x0000009f, 0x0007000c, 0x00000092, 0x000000a4, 0x00000001, 0x0000002a, 0x000000a1, 0x000000a3,
    0x0004003d, 0x000000a6, 0x000000a9, 0x000000a8, 0x0004006f, 0x000000a6, 0x000000ab, 0x000000a4,
    0x00050085, 0x000000a6, 0x000000ac, 0x000000a9, 0x000000ab, 0x0004006e, 0x00000092, 0x000000ad,
    0x000000ac, 0x00050082, 0x00000092, 0x000000b0, 0x000000a4, 0x000000a3, 0x0008000c, 0x00000092,
    0x000000b1, 0x00000001, 0x0000002d, 0x000000ad, 0x000000ae, 0x000000b0, 0x00050056, 0x0000009d,
    0x000000b6, 0x00000098, 0x0000009c, 0x00040064, 0x00000095, 0x000000b8, 0x000000b6, 0x0007005f,
    0x0000006d, 0x000000b9, 0x000000b8, 0x000000b1, 0x00000002, 0x0000009f, 0x0004003d, 0x00000095,
    0x000000bc, 0x000000bb, 0x00050056, 0x0000009d, 0x000000be, 0x000000bc, 0x0000009c, 0x00040064,
    0x00000095, 0x000000bf, 0x000000be, 0x00050067, 0x00000092, 0x000000c0, 0x000000bf, 0x0000009f,
    0x0007000c, 0x00000092, 0x000000c1, 0x00000001, 0x0000002a, 0x000000c0, 0x000000a3, 0x0004006f,
    0x000000a6, 0x000000c5, 0x000000c1, 0x00050085, 0x000000a6, 0x000000c6, 0x000000a9, 0x000000c5,
    0x0004006e, 0x00000092, 0x000000c7, 0x000000c6, 0x00050082, 0x00000092, 0x000000c9, 0x000000c1,
    0x000000a3, 0x0008000c, 0x00000092, 0x000000ca, 0x00000001, 0x0000002d, 0x000000c7, 0x000000ae,
    0x000000c9, 0x00050056, 0x0000009d, 0x000000ce, 0x000000bc, 0x0000009c, 0x00040064, 0x00000095,
    0x000000d0, 0x000000ce, 0x0007005f, 0x0000006d, 0x000000d1, 0x000000d0, 0x000000ca, 0x00000002,
    0x0000009f, 0x00050051, 0x00000006, 0x000000d2, 0x000000d1, 0x00000000, 0x0005008e, 0x000000a6,
    0x000000d7, 0x000000a9, 0x000000d6, 0x00050083, 0x000000a6, 0x000000d9, 0x000000d7, 0x00000572,
    0x00050041, 0x00000080, 0x000000db, 0x00000070, 0x0000009f, 0x0004003d, 0x0000006d, 0x000000dc,
    0x000000db, 0x0008004f, 0x0000000c, 0x000000dd, 0x000000dc, 0x000000dc, 0x00000000, 0x00000001,
    0x00000002, 0x00060041, 0x00000074, 0x000000df, 0x00000070, 0x0000009f, 0x00000073, 0x0004003d,
    0x00000006, 0x000000e0, 0x000000df, 0x0007000c, 0x00000006, 0x000000e2, 0x00000001, 0x00000028,
    0x000000e0, 0x000000e1, 0x00060041, 0x00000074, 0x000000e4, 0x00000070, 0x000000a2, 0x00000073,
    0x0004003d, 0x00000006, 0x000000e5, 0x000000e4, 0x00050081, 0x00000006, 0x000000e8, 0x000000e2,
    0x000000e7, 0x0007000c, 0x00000006, 0x000000e9, 0x00000001, 0x00000028, 0x000000e5, 0x000000e8,
    0x00060041, 0x00000074, 0x000000ed, 0x00000070, 0x000000ec, 0x00000073, 0x0004003d, 0x00000006,
    0x000000ee, 0x000000ed, 0x000500ba, 0x0000001b, 0x000000f0, 0x000000ee, 0x000000ef, 0x00050041,
    0x00000080, 0x000000f2, 0x00000070, 0x000000a2, 0x0004003d, 0x0000006d, 0x000000f3, 0x000000f2,
    0x0008004f, 0x0000000c, 0x000000f4, 0x000000f3, 0x000000f3, 0x00000000, 0x00000001, 0x00000002,
    0x00050051, 0x00000006, 0x000000f6, 0x000000d9, 0x00000000, 0x0005008e, 0x0000000c, 0x000000f7,
    0x000000f4, 0x000000f6, 0x00050041, 0x00000080, 0x000000f8, 0x00000070, 0x000000ec, 0x0004003d,
    0x0000006d, 0x000000f9, 0x000000f8, 0x0008004f, 0x0000000c, 0x000000fa, 0x000000f9, 0x000000f9,
    0x00000000, 0x00000001, 0x00000002, 0x00050051, 0x00000006, 0x000000fc, 0x000000d9, 0x00000001,
    0x0005008e, 0x0000000c, 0x000000fd, 0x000000fa, 0x000000fc, 0x00050081, 0x0000000c, 0x000000fe,
    0x000000f7, 0x000000fd, 0x000300f7, 0x00000103, 0x00000000, 0x000400fa, 0x000000f0, 0x00000102,
    0x00000108, 0x000200f8, 0x00000102, 0x00050041, 0x00000080, 0x00000105, 0x00000070, 0x00000104,
    0x0004003d, 0x0000006d, 0x00000106, 0x00000105, 0x0008004f, 0x0000000c, 0x00000107, 0x00000106,
    0x00000106, 0x00000000, 0x00000001, 0x00000002, 0x000200f9, 0x00000103, 0x000200f8, 0x00000108,
    0x00050041, 0x00000080, 0x00000109, 0x00000070, 0x00000104, 0x0004003d, 0x0000006d, 0x0000010a,
    0x00000109, 0x0008004f, 0x0000000c, 0x0000010b, 0x0000010a, 0x0000010a, 0x00000000, 0x00000001,
    0x00000002, 0x00050081, 0x0000000c, 0x0000010d, 0x0000010b, 0x000000fe, 0x000200f9, 0x00000103,
    0x000200f8, 0x00000103, 0x000700f5, 0x0000000c, 0x00000504, 0x00000107, 0x00000102, 0x0000010d,
    0x00000108, 0x000300f7, 0x00000258, 0x00000000, 0x000300fb, 0x0000002f, 0x00000243, 0x000200f8,
    0x00000243, 0x0006000c, 0x00000006, 0x00000245, 0x00000001, 0x00000042, 0x00000504, 0x0004009c,
    0x0000001b, 0x00000247, 0x00000245, 0x000400a8, 0x0000001b, 0x00000248, 0x00000247, 0x000300f7,
    0x0000024c, 0x00000000, 0x000400fa, 0x00000248, 0x00000249, 0x0000024c, 0x000200f8, 0x00000249,
    0x0004009d, 0x0000001b, 0x0000024b, 0x00000245, 0x000200f9, 0x0000024c, 0x000200f8, 0x0000024c,
    0x000700f5, 0x0000001b, 0x0000024d, 0x00000247, 0x00000243, 0x0000024b, 0x00000249, 0x000500bc,
    0x0000001b, 0x0000024f, 0x00000245, 0x0000004c, 0x000500a6, 0x0000001b, 0x00000250, 0x0000024d,
    0x0000024f, 0x000300f7, 0x00000253, 0x00000000, 0x000400fa, 0x00000250, 0x00000251, 0x00000253,
    0x000200f8, 0x00000251, 0x000200f9, 0x00000258, 0x000200f8, 0x00000253, 0x00060050, 0x0000000c,
    0x00000256, 0x00000245, 0x00000245, 0x00000245, 0x00050088, 0x0000000c, 0x00000257, 0x00000504,
    0x00000256, 0x000200f9, 0x00000258, 0x000200f8, 0x00000258, 0x000700f5, 0x0000000c, 0x00000505,
    0x0000005b, 0x00000251, 0x00000257, 0x00000253, 0x00060041, 0x00000074, 0x00000115, 0x00000070,
    0x0000007e, 0x00000073, 0x0004003d, 0x00000006, 0x00000116, 0x00000115, 0x0008000c, 0x00000006,
    0x00000118, 0x00000001, 0x0000002b, 0x00000116, 0x00000026, 0x00000117, 0x00060041, 0x00000074,
    0x0000011b, 0x00000070, 0x0000011a, 0x0000002f, 0x0004003d, 0x00000006, 0x0000011c, 0x0000011b,
    0x0008000c, 0x00000006, 0x0000011d, 0x00000001, 0x0000002b, 0x0000011c, 0x00000026, 0x00000117,
    0x00060041, 0x00000074, 0x0000011f, 0x00000070, 0x0000011a, 0x00000034, 0x0004003d, 0x00000006,
    0x00000120, 0x0000011f, 0x00060041, 0x00000074, 0x00000122, 0x00000070, 0x0000011a, 0x00000039,
    0x0004003d, 0x00000006, 0x00000123, 0x00000122, 0x0007000c, 0x00000006, 0x00000124, 0x00000001,
    0x00000028, 0x00000123, 0x00000026, 0x00060041, 0x00000074, 0x00000126, 0x00000070, 0x0000011a,
    0x00000073, 0x0004003d, 0x00000006, 0x00000127, 0x00000126, 0x0008000c, 0x00000006, 0x00000128,
    0x00000001, 0x0000002b, 0x00000127, 0x00000026, 0x00000061, 0x00060041, 0x00000074, 0x0000012b,
    0x00000070, 0x0000012a, 0x00000073, 0x0004003d, 0x00000006, 0x0000012c, 0x0000012b, 0x0008000c,
    0x00000006, 0x0000012d, 0x00000001, 0x0000002b, 0x0000012c, 0x00000026, 0x00000061, 0x00050041,
    0x00000080, 0x00000133, 0x00000070, 0x0000012a, 0x0004003d, 0x0000006d, 0x00000134, 0x00000133,
    0x0008004f, 0x0000000c, 0x00000135, 0x00000134, 0x00000134, 0x00000000, 0x00000001, 0x00000002,
    0x000300f7, 0x0000029e, 0x00000000, 0x000300fb, 0x0000002f, 0x00000289, 0x000200f8, 0x00000289,
    0x0006000c, 0x00000006, 0x0000028b, 0x00000001, 0x00000042, 0x00000505, 0x0004009c, 0x0000001b,
    0x0000028d, 0x0000028b, 0x000400a8, 0x0000001b, 0x0000028e, 0x0000028d, 0x000300f7, 0x00000292,
    0x00000000, 0x000400fa, 0x0000028e, 0x0000028f, 0x00000292, 0x000200f8, 0x0000028f, 0x0004009d,
    0x0000001b, 0x00000291, 0x0000028b, 0x000200f9, 0x00000292, 0x000200f8, 0x00000292, 0x000700f5,
    0x0000001b, 0x00000293, 0x0000028d, 0x00000289, 0x00000291, 0x0000028f, 0x000500bc, 0x0000001b,
    0x00000295, 0x0000028b, 0x0000004c, 0x000500a6, 0x0000001b, 0x00000296, 0x00000293, 0x00000295,
    0x000300f7, 0x00000299, 0x00000000, 0x000400fa, 0x00000296, 0x00000297, 0x00000299, 0x000200f8,
    0x00000297, 0x000200f9, 0x0000029e, 0x000200f8, 0x00000299, 0x00060050, 0x0000000c, 0x0000029c,
    0x0000028b, 0x0000028b, 0x0000028b, 0x00050088, 0x0000000c, 0x0000029d, 0x00000505, 0x0000029c,
    0x000200f9, 0x0000029e, 0x000200f8, 0x0000029e, 0x000700f5, 0x0000000c, 0x00000506, 0x0000005b,
    0x00000297, 0x0000029d, 0x00000299, 0x000300f7, 0x000002ba, 0x00000000, 0x000300fb, 0x0000002f,
    0x000002a5, 0x000200f8, 0x000002a5, 0x0006000c, 0x00000006, 0x000002a7, 0x00000001, 0x00000042,
    0x00000135, 0x0004009c, 0x0000001b, 0x000002a9, 0x000002a7, 0x000400a8, 0x0000001b, 0x000002aa,
    0x000002a9, 0x000300f7, 0x000002ae, 0x00000000, 0x000400fa, 0x000002aa, 0x000002ab, 0x000002ae,
    0x000200f8, 0x000002ab, 0x0004009d, 0x0000001b, 0x000002ad, 0x000002a7, 0x000200f9, 0x000002ae,
    0x000200f8, 0x000002ae, 0x000700f5, 0x0000001b, 0x000002af, 0x000002a9, 0x000002a5, 0x000002ad,
    0x000002ab, 0x000500bc, 0x0000001b, 0x000002b1, 0x000002a7, 0x0000004c, 0x000500a6, 0x0000001b,
    0x000002b2, 0x000002af, 0x000002b1, 0x000300f7, 0x000002b5, 0x00000000, 0x000400fa, 0x000002b2,
    0x000002b3, 0x000002b5, 0x000200f8, 0x000002b3, 0x000200f9, 0x000002ba, 0x000200f8, 0x000002b5,
    0x00060050, 0x0000000c, 0x000002b8, 0x000002a7, 0x000002a7, 0x000002a7, 0x00050088, 0x0000000c,
    0x000002b9, 0x00000135, 0x000002b8, 0x000200f9, 0x000002ba, 0x000200f8, 0x000002ba, 0x000700f5,
    0x0000000c, 0x00000507, 0x00000062, 0x000002b3, 0x000002b9, 0x000002b5, 0x00050094, 0x00000006,
    0x0000026f, 0x00000506, 0x00000507, 0x0008000c, 0x00000006, 0x00000270, 0x00000001, 0x0000002b,
    0x0000026f, 0x00000026, 0x00000061, 0x00060041, 0x00000074, 0x00000271, 0x00000070, 0x00000072,
    0x00000073, 0x0004003d, 0x00000006, 0x00000272, 0x00000271, 0x0008000c, 0x00000006, 0x00000273,
    0x00000001, 0x0000002b, 0x00000272, 0x00000061, 0x00000077, 0x0007000c, 0x00000006, 0x00000276,
    0x00000001, 0x0000001a, 0x00000270, 0x00000273, 0x00050041, 0x00000080, 0x00000277, 0x00000070,
    0x0000007e, 0x0004003d, 0x0000006d, 0x00000278, 0x00000277, 0x00050051, 0x00000006, 0x000002c2,
    0x00000278, 0x00000000, 0x000300f7, 0x000002dc, 0x00000000, 0x000300fb, 0x0000002f, 0x000002cf,
    0x000200f8, 0x000002cf, 0x0004009c, 0x0000001b, 0x000002d1, 0x000002c2, 0x000400a8, 0x0000001b,
    0x000002d2, 0x000002d1, 0x000300f7, 0x000002d6, 0x00000000, 0x000400fa, 0x000002d2, 0x000002d3,
    0x000002d6, 0x000200f8, 0x000002d3, 0x0004009d, 0x0000001b, 0x000002d5, 0x000002c2, 0x000200f9,
    0x000002d6, 0x000200f8, 0x000002d6, 0x000700f5, 0x0000001b, 0x000002d7, 0x000002d1, 0x000002cf,
    0x000002d5, 0x000002d3, 0x000300f7, 0x000002d9, 0x00000000, 0x000400fa, 0x000002d7, 0x000002d8,
    0x000002d9, 0x000200f8, 0x000002d8, 0x000200f9, 0x000002dc, 0x000200f8, 0x000002d9, 0x0008000c,
    0x00000006, 0x000002db, 0x00000001, 0x0000002b, 0x000002c2, 0x00000026, 0x00000029, 0x000200f9,
    0x000002dc, 0x000200f8, 0x000002dc, 0x000700f5, 0x00000006, 0x00000508, 0x00000026, 0x000002d8,
    0x000002db, 0x000002d9, 0x00050051, 0x00000006, 0x000002c5, 0x00000278, 0x00000001, 0x000300f7,
    0x000002ef, 0x00000000, 0x000300fb, 0x0000002f, 0x000002e2, 0x000200f8, 0x000002e2, 0x0004009c,
    0x0000001b, 0x000002e4, 0x000002c5, 0x000400a8, 0x0000001b, 0x000002e5, 0x000002e4, 0x000300f7,
    0x000002e9, 0x00000000, 0x000400fa, 0x000002e5, 0x000002e6, 0x000002e9, 0x000200f8, 0x000002e6,
    0x0004009d, 0x0000001b, 0x000002e8, 0x000002c5, 0x000200f9, 0x000002e9, 0x000200f8, 0x000002e9,
    0x000700f5, 0x0000001b, 0x000002ea, 0x000002e4, 0x000002e2, 0x000002e8, 0x000002e6, 0x000300f7,
    0x000002ec, 0x00000000, 0x000400fa, 0x000002ea, 0x000002eb, 0x000002ec, 0x000200f8, 0x000002eb,
    0x000200f9, 0x000002ef, 0x000200f8, 0x000002ec, 0x0008000c, 0x00000006, 0x000002ee, 0x00000001,
    0x0000002b, 0x000002c5, 0x00000026, 0x00000029, 0x000200f9, 0x000002ef, 0x000200f8, 0x000002ef,
    0x000700f5, 0x00000006, 0x00000509, 0x00000026, 0x000002eb, 0x000002ee, 0x000002ec, 0x00050051,
    0x00000006, 0x000002c8, 0x00000278, 0x00000002, 0x000300f7, 0x00000302, 0x00000000, 0x000300fb,
    0x0000002f, 0x000002f5, 0x000200f8, 0x000002f5, 0x0004009c, 0x0000001b, 0x000002f7, 0x000002c8,
    0x000400a8, 0x0000001b, 0x000002f8, 0x000002f7, 0x000300f7, 0x000002fc, 0x00000000, 0x000400fa,
    0x000002f8, 0x000002f9, 0x000002fc, 0x000200f8, 0x000002f9, 0x0004009d, 0x0000001b, 0x000002fb,
    0x000002c8, 0x000200f9, 0x000002fc, 0x000200f8, 0x000002fc, 0x000700f5, 0x0000001b, 0x000002fd,
    0x000002f7, 0x000002f5, 0x000002fb, 0x000002f9, 0x000300f7, 0x000002ff, 0x00000000, 0x000400fa,
    0x000002fd, 0x000002fe, 0x000002ff, 0x000200f8, 0x000002fe, 0x000200f9, 0x00000302, 0x000200f8,
    0x000002ff, 0x0008000c, 0x00000006, 0x00000301, 0x00000001, 0x0000002b, 0x000002c8, 0x00000026,
    0x00000029, 0x000200f9, 0x00000302, 0x000200f8, 0x00000302, 0x000700f5, 0x00000006, 0x0000050a,
    0x00000026, 0x000002fe, 0x00000301, 0x000002ff, 0x00060050, 0x0000000c, 0x000002ca, 0x00000508,
    0x00000509, 0x0000050a, 0x00050041, 0x00000080, 0x0000027b, 0x00000070, 0x00000072, 0x0004003d,
    0x0000006d, 0x0000027c, 0x0000027b, 0x00050051, 0x00000006, 0x0000030a, 0x0000027c, 0x00000000,
    0x000300f7, 0x00000324, 0x00000000, 0x000300fb, 0x0000002f, 0x00000317, 0x000200f8, 0x00000317,
    0x0004009c, 0x0000001b, 0x00000319, 0x0000030a, 0x000400a8, 0x0000001b, 0x0000031a, 0x00000319,
    0x000300f7, 0x0000031e, 0x00000000, 0x000400fa, 0x0000031a, 0x0000031b, 0x0000031e, 0x000200f8,
    0x0000031b, 0x0004009d, 0x0000001b, 0x0000031d, 0x0000030a, 0x000200f9, 0x0000031e, 0x000200f8,
    0x0000031e, 0x000700f5, 0x0000001b, 0x0000031f, 0x00000319, 0x00000317, 0x0000031d, 0x0000031b,
    0x000300f7, 0x00000321, 0x00000000, 0x000400fa, 0x0000031f, 0x00000320, 0x00000321, 0x000200f8,
    0x00000320, 0x000200f9, 0x00000324, 0x000200f8, 0x00000321, 0x0008000c, 0x00000006, 0x00000323,
    0x00000001, 0x0000002b, 0x0000030a, 0x00000026, 0x00000029, 0x000200f9, 0x00000324, 0x000200f8,
    0x00000324, 0x000700f5, 0x00000006, 0x0000050b, 0x00000026, 0x00000320, 0x00000323, 0x00000321,
    0x00050051, 0x00000006, 0x0000030d, 0x0000027c, 0x00000001, 0x000300f7, 0x00000337, 0x00000000,
    0x000300fb, 0x0000002f, 0x0000032a, 0x000200f8, 0x0000032a, 0x0004009c, 0x0000001b, 0x0000032c,
    0x0000030d, 0x000400a8, 0x0000001b, 0x0000032d, 0x0000032c, 0x000300f7, 0x00000331, 0x00000000,
    0x000400fa, 0x0000032d, 0x0000032e, 0x00000331, 0x000200f8, 0x0000032e, 0x0004009d, 0x0000001b,
    0x00000330, 0x0000030d, 0x000200f9, 0x00000331, 0x000200f8, 0x00000331, 0x000700f5, 0x0000001b,
    0x00000332, 0x0000032c, 0x0000032a, 0x00000330, 0x0000032e, 0x000300f7, 0x00000334, 0x00000000,
    0x000400fa, 0x00000332, 0x00000333, 0x00000334, 0x000200f8, 0x00000333, 0x000200f9, 0x00000337,
    0x000200f8, 0x00000334, 0x0008000c, 0x00000006, 0x00000336, 0x00000001, 0x0000002b, 0x0000030d,
    0x00000026, 0x00000029, 0x000200f9, 0x00000337, 0x000200f8, 0x00000337, 0x000700f5, 0x00000006,
    0x0000050c, 0x00000026, 0x00000333, 0x00000336, 0x00000334, 0x00050051, 0x00000006, 0x00000310,
    0x0000027c, 0x00000002, 0x000300f7, 0x0000034a, 0x00000000, 0x000300fb, 0x0000002f, 0x0000033d,
    0x000200f8, 0x0000033d, 0x0004009c, 0x0000001b, 0x0000033f, 0x00000310, 0x000400a8, 0x0000001b,
    0x00000340, 0x0000033f, 0x000300f7, 0x00000344, 0x00000000, 0x000400fa, 0x00000340, 0x00000341,
    0x00000344, 0x000200f8, 0x00000341, 0x0004009d, 0x0000001b, 0x00000343, 0x00000310, 0x000200f9,
    0x00000344, 0x000200f8, 0x00000344, 0x000700f5, 0x0000001b, 0x00000345, 0x0000033f, 0x0000033d,
    0x00000343, 0x00000341, 0x000300f7, 0x00000347, 0x00000000, 0x000400fa, 0x00000345, 0x00000346,
    0x00000347, 0x000200f8, 0x00000346, 0x000200f9, 0x0000034a, 0x000200f8, 0x00000347, 0x0008000c,
    0x00000006, 0x00000349, 0x00000001, 0x0000002b, 0x00000310, 0x00000026, 0x00000029, 0x000200f9,
    0x0000034a, 0x000200f8, 0x0000034a, 0x000700f5, 0x00000006, 0x0000050d, 0x00000026, 0x00000346,
    0x00000349, 0x00000347, 0x00060050, 0x0000000c, 0x00000312, 0x0000050b, 0x0000050c, 0x0000050d,
    0x00060050, 0x0000000c, 0x00000282, 0x00000276, 0x00000276, 0x00000276, 0x0008000c, 0x0000000c,
    0x00000283, 0x00000001, 0x0000002e, 0x000002ca, 0x00000312, 0x00000282, 0x0004009c, 0x0000001b,
    0x00000138, 0x000000d2, 0x000400a8, 0x0000001b, 0x00000139, 0x00000138, 0x000300f7, 0x0000013b,
    0x00000000, 0x000400fa, 0x00000139, 0x0000013a, 0x0000013b, 0x000200f8, 0x0000013a, 0x0004009d,
    0x0000001b, 0x0000013d, 0x000000d2, 0x000200f9, 0x0000013b, 0x000200f8, 0x0000013b, 0x000700f5,
    0x0000001b, 0x0000013e, 0x00000138, 0x0000034a, 0x0000013d, 0x0000013a, 0x000500bc, 0x0000001b,
    0x00000140, 0x000000d2, 0x0000004c, 0x000500a6, 0x0000001b, 0x00000141, 0x0000013e, 0x00000140,
    0x000300f7, 0x00000143, 0x00000000, 0x000400fa, 0x00000141, 0x00000142, 0x0000017c, 0x000200f8,
    0x00000142, 0x000500ba, 0x0000001b, 0x00000145, 0x00000118, 0x0000004c, 0x000500ba, 0x0000001b,
    0x00000147, 0x00000128, 0x0000004c, 0x000500a7, 0x0000001b, 0x00000148, 0x00000145, 0x00000147,
    0x000500ba, 0x0000001b, 0x0000014a, 0x0000012d, 0x0000004c, 0x000500a7, 0x0000001b, 0x0000014b,
    0x00000148, 0x0000014a, 0x000300f7, 0x0000014d, 0x00000000, 0x000400fa, 0x0000014b, 0x0000014c,
    0x0000014d, 0x000200f8, 0x0000014c, 0x00050051, 0x00000006, 0x00000150, 0x00000505, 0x00000001,
    0x0006000c, 0x00000006, 0x00000151, 0x00000001, 0x00000004, 0x00000150, 0x00050051, 0x00000006,
    0x00000154, 0x000000dc, 0x00000001, 0x00050083, 0x00000006, 0x00000156, 0x00000154, 0x00000120,
    0x0007000c, 0x00000006, 0x00000157, 0x00000001, 0x00000028, 0x00000156, 0x00000026, 0x00050085,
    0x00000006, 0x0000015b, 0x0000011d, 0x00000157, 0x0008000c, 0x00000006, 0x0000015d, 0x00000001,
    0x0000002b, 0x0000015b, 0x00000026, 0x0000015c, 0x0004007f, 0x00000006, 0x0000015e, 0x0000015d,
    0x0006000c, 0x00000006, 0x0000015f, 0x00000001, 0x0000001b, 0x0000015e, 0x0004007f, 0x00000006,
    0x00000162, 0x00000151, 0x00050085, 0x00000006, 0x00000166, 0x0000011d, 0x00000165, 0x00050081,
    0x00000006, 0x00000167, 0x00000163, 0x00000166, 0x00050085, 0x00000006, 0x00000168, 0x00000162,
    0x00000167, 0x0006000c, 0x00000006, 0x00000169, 0x00000001, 0x0000001b, 0x00000168, 0x00050085,
    0x00000006, 0x0000016d, 0x00000118, 0x0000016c, 0x00050085, 0x00000006, 0x0000016f, 0x0000016d,
    0x0000015f, 0x0008000c, 0x00000006, 0x00000171, 0x00000001, 0x0000002b, 0x0000016f, 0x00000026,
    0x00000170, 0x0004007f, 0x00000006, 0x00000172, 0x00000171, 0x0006000c, 0x00000006, 0x00000173,
    0x00000001, 0x0000001b, 0x00000172, 0x00050083, 0x00000006, 0x00000174, 0x00000061, 0x00000173,
    0x00050085, 0x00000006, 0x00000177, 0x0000012d, 0x00000169, 0x00050085, 0x00000006, 0x00000179,
    0x00000177, 0x00000174, 0x0008000c, 0x00000006, 0x0000017b, 0x00000001, 0x0000002b, 0x00000179,
    0x00000026, 0x00000128, 0x000200f9, 0x0000014d, 0x000200f8, 0x0000014d, 0x000700f5, 0x00000006,
    0x0000054b, 0x00000026, 0x00000142, 0x0000017b, 0x0000014c, 0x000200f9, 0x00000143, 0x000200f8,
    0x0000017c, 0x0008000c, 0x00000006, 0x0000017f, 0x00000001, 0x0000002b, 0x000000d2, 0x00000026,
    0x00000061, 0x000300f7, 0x00000182, 0x00000000, 0x000400fa, 0x000000f0, 0x00000181, 0x00000195,
    0x000200f8, 0x00000181, 0x00050083, 0x00000006, 0x00000188, 0x000000e9, 0x000000e2, 0x00050085,
    0x00000006, 0x00000189, 0x0000017f, 0x00000188, 0x00050083, 0x00000006, 0x0000018a, 0x000000e9,
    0x00000189, 0x00050081, 0x0000000c, 0x0000018e, 0x000000dd, 0x000000fe, 0x00050041, 0x00000080,
    0x0000018f, 0x00000070, 0x00000104, 0x0004003d, 0x0000006d, 0x00000190, 0x0000018f, 0x0008004f,
    0x0000000c, 0x00000191, 0x00000190, 0x00000190, 0x00000000, 0x00000001, 0x00000002, 0x0005008e,
    0x0000000c, 0x00000193, 0x00000191, 0x0000018a, 0x00050081, 0x0000000c, 0x00000194, 0x0000018e,
    0x00000193, 0x000200f9, 0x00000182, 0x000200f8, 0x00000195, 0x00050083, 0x00000006, 0x0000019b,
    0x000000e9, 0x000000e2, 0x00050085, 0x00000006, 0x0000019c, 0x0000017f, 0x0000019b, 0x00050081,
    0x00000006, 0x0000019d, 0x000000e2, 0x0000019c, 0x0007000c, 0x00000006, 0x0000019e, 0x00000001,
    0x00000028, 0x0000019d, 0x0000004c, 0x00050085, 0x00000006, 0x000001a2, 0x000000e2, 0x000000e9,
    0x00050088, 0x00000006, 0x000001a4, 0x000001a2, 0x0000019e, 0x00050041, 0x00000080, 0x000001a6,
    0x00000070, 0x00000104, 0x0004003d, 0x0000006d, 0x000001a7, 0x000001a6, 0x0008004f, 0x0000000c,
    0x000001a8, 0x000001a7, 0x000001a7, 0x00000000, 0x00000001, 0x00000002, 0x00050081, 0x0000000c,
    0x000001aa, 0x000001a8, 0x000000fe, 0x0005008e, 0x0000000c, 0x000001ac, 0x000001aa, 0x000001a4,
    0x00050081, 0x0000000c, 0x000001ad, 0x000000dd, 0x000001ac, 0x000200f9, 0x00000182, 0x000200f8,
    0x00000182, 0x000700f5, 0x0000000c, 0x0000050e, 0x00000194, 0x00000181, 0x000001ad, 0x00000195,
    0x00050083, 0x0000000c, 0x000001b1, 0x0000050e, 0x000000dd, 0x0006000c, 0x00000006, 0x000001b4,
    0x00000001, 0x00000042, 0x000001b1, 0x000300f7, 0x00000366, 0x00000000, 0x000300fb, 0x0000002f,
    0x00000351, 0x000200f8, 0x00000351, 0x0004009c, 0x0000001b, 0x00000355, 0x000001b4, 0x000400a8,
    0x0000001b, 0x00000356, 0x00000355, 0x000300f7, 0x0000035a, 0x00000000, 0x000400fa, 0x00000356,
    0x00000357, 0x0000035a, 0x000200f8, 0x00000357, 0x0004009d, 0x0000001b, 0x00000359, 0x000001b4,
    0x000200f9, 0x0000035a, 0x000200f8, 0x0000035a, 0x000700f5, 0x0000001b, 0x0000035b, 0x00000355,
    0x00000351, 0x00000359, 0x00000357, 0x000500bc, 0x0000001b, 0x0000035d, 0x000001b4, 0x0000004c,
    0x000500a6, 0x0000001b, 0x0000035e, 0x0000035b, 0x0000035d, 0x000300f7, 0x00000361, 0x00000000,
    0x000400fa, 0x0000035e, 0x0000035f, 0x00000361, 0x000200f8, 0x0000035f, 0x000200f9, 0x00000366,
    0x000200f8, 0x00000361, 0x00060050, 0x0000000c, 0x00000364, 0x000001b4, 0x000001b4, 0x000001b4,
    0x00050088, 0x0000000c, 0x00000365, 0x000001b1, 0x00000364, 0x000200f9, 0x00000366, 0x000200f8,
    0x00000366, 0x000700f5, 0x0000000c, 0x0000050f, 0x0000005b, 0x0000035f, 0x00000365, 0x00000361,
    0x000300f7, 0x000003ac, 0x00000000, 0x000300fb, 0x0000002f, 0x00000397, 0x000200f8, 0x00000397,
    0x0006000c, 0x00000006, 0x00000399, 0x00000001, 0x00000042, 0x0000050f, 0x0004009c, 0x0000001b,
    0x0000039b, 0x00000399, 0x000400a8, 0x0000001b, 0x0000039c, 0x0000039b, 0x000300f7, 0x000003a0,
    0x00000000, 0x000400fa, 0x0000039c, 0x0000039d, 0x000003a0, 0x000200f8, 0x0000039d, 0x0004009d,
    0x0000001b, 0x0000039f, 0x00000399, 0x000200f9, 0x000003a0, 0x000200f8, 0x000003a0, 0x000700f5,
    0x0000001b, 0x000003a1, 0x0000039b, 0x00000397, 0x0000039f, 0x0000039d, 0x000500bc, 0x0000001b,
    0x000003a3, 0x00000399, 0x0000004c, 0x000500a6, 0x0000001b, 0x000003a4, 0x000003a1, 0x000003a3,
    0x000300f7, 0x000003a7, 0x00000000, 0x000400fa, 0x000003a4, 0x000003a5, 0x000003a7, 0x000200f8,
    0x000003a5, 0x000200f9, 0x000003ac, 0x000200f8, 0x000003a7, 0x00060050, 0x0000000c, 0x000003aa,
    0x00000399, 0x00000399, 0x00000399, 0x00050088, 0x0000000c, 0x000003ab, 0x0000050f, 0x000003aa,
    0x000200f9, 0x000003ac, 0x000200f8, 0x000003ac, 0x000700f5, 0x0000000c, 0x00000510, 0x0000005b,
    0x000003a5, 0x000003ab, 0x000003a7, 0x000300f7, 0x000003c8, 0x00000000, 0x000300fb, 0x0000002f,
    0x000003b3, 0x000200f8, 0x000003b3, 0x000300f7, 0x000003bc, 0x00000000, 0x000400fa, 0x000002aa,
    0x000003b9, 0x000003bc, 0x000200f8, 0x000003b9, 0x0004009d, 0x0000001b, 0x000003bb, 0x000002a7,
    0x000200f9, 0x000003bc, 0x000200f8, 0x000003bc, 0x000700f5, 0x0000001b, 0x000003bd, 0x000002a9,
    0x000003b3, 0x000003bb, 0x000003b9, 0x000500a6, 0x0000001b, 0x000003c0, 0x000003bd, 0x000002b1,
    0x000300f7, 0x000003c3, 0x00000000, 0x000400fa, 0x000003c0, 0x000003c1, 0x000003c3, 0x000200f8,
    0x000003c1, 0x000200f9, 0x000003c8, 0x000200f8, 0x000003c3, 0x00060050, 0x0000000c, 0x000003c6,
    0x000002a7, 0x000002a7, 0x000002a7, 0x00050088, 0x0000000c, 0x000003c7, 0x00000135, 0x000003c6,
    0x000200f9, 0x000003c8, 0x000200f8, 0x000003c8, 0x000700f5, 0x0000000c, 0x00000511, 0x00000062,
    0x000003c1, 0x000003c7, 0x000003c3, 0x00050094, 0x00000006, 0x0000037d, 0x00000510, 0x00000511,
    0x0008000c, 0x00000006, 0x0000037e, 0x00000001, 0x0000002b, 0x0000037d, 0x00000026, 0x00000061,
    0x0007000c, 0x00000006, 0x00000384, 0x00000001, 0x0000001a, 0x0000037e, 0x00000273, 0x000300f7,
    0x000003ea, 0x00000000, 0x000300fb, 0x0000002f, 0x000003dd, 0x000200f8, 0x000003dd, 0x000300f7,
    0x000003e4, 0x00000000, 0x000400fa, 0x000002d2, 0x000003e1, 0x000003e4, 0x000200f8, 0x000003e1,
    0x0004009d, 0x0000001b, 0x000003e3, 0x000002c2, 0x000200f9, 0x000003e4, 0x000200f8, 0x000003e4,
    0x000700f5, 0x0000001b, 0x000003e5, 0x000002d1, 0x000003dd, 0x000003e3, 0x000003e1, 0x000300f7,
    0x000003e7, 0x00000000, 0x000400fa, 0x000003e5, 0x000003e6, 0x000003e7, 0x000200f8, 0x000003e6,
    0x000200f9, 0x000003ea, 0x000200f8, 0x000003e7, 0x0008000c, 0x00000006, 0x000003e9, 0x00000001,
    0x0000002b, 0x000002c2, 0x00000026, 0x00000029, 0x000200f9, 0x000003ea, 0x000200f8, 0x000003ea,
    0x000700f5, 0x00000006, 0x00000512, 0x00000026, 0x000003e6, 0x000003e9, 0x000003e7, 0x000300f7,
    0x000003fd, 0x00000000, 0x000300fb, 0x0000002f, 0x000003f0, 0x000200f8, 0x000003f0, 0x000300f7,
    0x000003f7, 0x00000000, 0x000400fa, 0x000002e5, 0x000003f4, 0x000003f7, 0x000200f8, 0x000003f4,
    0x0004009d, 0x0000001b, 0x000003f6, 0x000002c5, 0x000200f9, 0x000003f7, 0x000200f8, 0x000003f7,
    0x000700f5, 0x0000001b, 0x000003f8, 0x000002e4, 0x000003f0, 0x000003f6, 0x000003f4, 0x000300f7,
    0x000003fa, 0x00000000, 0x000400fa, 0x000003f8, 0x000003f9, 0x000003fa, 0x000200f8, 0x000003f9,
    0x000200f9, 0x000003fd, 0x000200f8, 0x000003fa, 0x0008000c, 0x00000006, 0x000003fc, 0x00000001,
    0x0000002b, 0x000002c5, 0x00000026, 0x00000029, 0x000200f9, 0x000003fd, 0x000200f8, 0x000003fd,
    0x000700f5, 0x00000006, 0x00000513, 0x00000026, 0x000003f9, 0x000003fc, 0x000003fa, 0x000300f7,
    0x00000410, 0x00000000, 0x000300fb, 0x0000002f, 0x00000403, 0x000200f8, 0x00000403, 0x000300f7,
    0x0000040a, 0x00000000, 0x000400fa, 0x000002f8, 0x00000407, 0x0000040a, 0x000200f8, 0x00000407,
    0x0004009d, 0x0000001b, 0x00000409, 0x000002c8, 0x000200f9, 0x0000040a, 0x000200f8, 0x0000040a,
    0x000700f5, 0x0000001b, 0x0000040b, 0x000002f7, 0x00000403, 0x00000409, 0x00000407, 0x000300f7,
    0x0000040d, 0x00000000, 0x000400fa, 0x0000040b, 0x0000040c, 0x0000040d, 0x000200f8, 0x0000040c,
    0x000200f9, 0x00000410, 0x000200f8, 0x0000040d, 0x0008000c, 0x00000006, 0x0000040f, 0x00000001,
    0x0000002b, 0x000002c8, 0x00000026, 0x00000029, 0x000200f9, 0x00000410, 0x000200f8, 0x00000410,
    0x000700f5, 0x00000006, 0x00000514, 0x00000026, 0x0000040c, 0x0000040f, 0x0000040d, 0x00060050,
    0x0000000c, 0x000003d8, 0x00000512, 0x00000513, 0x00000514, 0x000300f7, 0x00000432, 0x00000000,
    0x000300fb, 0x0000002f, 0x00000425, 0x000200f8, 0x00000425, 0x000300f7, 0x0000042c, 0x00000000,
    0x000400fa, 0x0000031a, 0x00000429, 0x0000042c, 0x000200f8, 0x00000429, 0x0004009d, 0x0000001b,
    0x0000042b, 0x0000030a, 0x000200f9, 0x0000042c, 0x000200f8, 0x0000042c, 0x000700f5, 0x0000001b,
    0x0000042d, 0x00000319, 0x00000425, 0x0000042b, 0x00000429, 0x000300f7, 0x0000042f, 0x00000000,
    0x000400fa, 0x0000042d, 0x0000042e, 0x0000042f, 0x000200f8, 0x0000042e, 0x000200f9, 0x00000432,
    0x000200f8, 0x0000042f, 0x0008000c, 0x00000006, 0x00000431, 0x00000001, 0x0000002b, 0x0000030a,
    0x00000026, 0x00000029, 0x000200f9, 0x00000432, 0x000200f8, 0x00000432, 0x000700f5, 0x00000006,
    0x00000515, 0x00000026, 0x0000042e, 0x00000431, 0x0000042f, 0x000300f7, 0x00000445, 0x00000000,
    0x000300fb, 0x0000002f, 0x00000438, 0x000200f8, 0x00000438, 0x000300f7, 0x0000043f, 0x00000000,
    0x000400fa, 0x0000032d, 0x0000043c, 0x0000043f, 0x000200f8, 0x0000043c, 0x0004009d, 0x0000001b,
    0x0000043e, 0x0000030d, 0x000200f9, 0x0000043f, 0x000200f8, 0x0000043f, 0x000700f5, 0x0000001b,
    0x00000440, 0x0000032c, 0x00000438, 0x0000043e, 0x0000043c, 0x000300f7, 0x00000442, 0x00000000,
    0x000400fa, 0x00000440, 0x00000441, 0x00000442, 0x000200f8, 0x00000441, 0x000200f9, 0x00000445,
    0x000200f8, 0x00000442, 0x0008000c, 0x00000006, 0x00000444, 0x00000001, 0x0000002b, 0x0000030d,
    0x00000026, 0x00000029, 0x000200f9, 0x00000445, 0x000200f8, 0x00000445, 0x000700f5, 0x00000006,
    0x00000516, 0x00000026, 0x00000441, 0x00000444, 0x00000442, 0x000300f7, 0x00000458, 0x00000000,
    0x000300fb, 0x0000002f, 0x0000044b, 0x000200f8, 0x0000044b, 0x000300f7, 0x00000452, 0x00000000,
    0x000400fa, 0x00000340, 0x0000044f, 0x00000452, 0x000200f8, 0x0000044f, 0x0004009d, 0x0000001b,
    0x00000451, 0x00000310, 0x000200f9, 0x00000452, 0x000200f8, 0x00000452, 0x000700f5, 0x0000001b,
    0x00000453, 0x0000033f, 0x0000044b, 0x00000451, 0x0000044f, 0x000300f7, 0x00000455, 0x00000000,
    0x000400fa, 0x00000453, 0x00000454, 0x00000455, 0x000200f8, 0x00000454, 0x000200f9, 0x00000458,
    0x000200f8, 0x00000455, 0x0008000c, 0x00000006, 0x00000457, 0x00000001, 0x0000002b, 0x00000310,
    0x00000026, 0x00000029, 0x000200f9, 0x00000458, 0x000200f8, 0x00000458, 0x000700f5, 0x00000006,
    0x00000517, 0x00000026, 0x00000454, 0x00000457, 0x00000455, 0x00060050, 0x0000000c, 0x00000420,
    0x00000515, 0x00000516, 0x00000517, 0x00060050, 0x0000000c, 0x00000390, 0x00000384, 0x00000384,
    0x00000384, 0x0008000c, 0x0000000c, 0x00000391, 0x00000001, 0x0000002e, 0x000003d8, 0x00000420,
    0x00000390, 0x000500ba, 0x0000001b, 0x000001c2, 0x00000118, 0x0000004c, 0x000500ba, 0x0000001b,
    0x000001c4, 0x00000128, 0x0000004c, 0x000500a7, 0x0000001b, 0x000001c5, 0x000001c2, 0x000001c4,
    0x000300f7, 0x000001c7, 0x00000000, 0x000400fa, 0x000001c5, 0x000001c6, 0x000001c7, 0x000200f8,
    0x000001c6, 0x00050081, 0x00000006, 0x000001ca, 0x00000124, 0x000000e1, 0x000500ba, 0x0000001b,
    0x000001cb, 0x000001b4, 0x000001ca, 0x000200f9, 0x000001c7, 0x000200f8, 0x000001c7, 0x000700f5,
    0x0000001b, 0x000001cc, 0x000001c5, 0x00000458, 0x000001cb, 0x000001c6, 0x000300f7, 0x000001ce,
    0x00000000, 0x000400fa, 0x000001cc, 0x000001cd, 0x000001ce, 0x000200f8, 0x000001cd, 0x00050083,
    0x00000006, 0x000001d2, 0x000001b4, 0x00000124, 0x0007000c, 0x00000006, 0x000001d3, 0x00000001,
    0x00000028, 0x000001d2, 0x00000026, 0x00050051, 0x00000006, 0x000001d6, 0x000000dc, 0x00000001,
    0x00050051, 0x00000006, 0x000001d8, 0x0000050f, 0x00000001, 0x00050085, 0x00000006, 0x000001da,
    0x000001d8, 0x00000124, 0x00050081, 0x00000006, 0x000001db, 0x000001d6, 0x000001da, 0x00050051,
    0x00000006, 0x000001de, 0x0000050e, 0x00000001, 0x00050083, 0x00000006, 0x000001e0, 0x000001de,
    0x000001db, 0x0004007f, 0x00000006, 0x000001e3, 0x0000011d, 0x00050083, 0x00000006, 0x000001e6,
    0x000001db, 0x00000120, 0x00050085, 0x00000006, 0x000001e7, 0x000001e3, 0x000001e6, 0x0008000c,
    0x00000006, 0x000001e9, 0x00000001, 0x0000002b, 0x000001e7, 0x000001e8, 0x0000015c, 0x00050085,
    0x00000006, 0x000001ed, 0x0000011d, 0x000001e0, 0x0006000c, 0x00000006, 0x000001ef, 0x00000001,
    0x00000004, 0x000001ed, 0x000500b8, 0x0000001b, 0x000001f0, 0x000001ef, 0x000000e7, 0x000300f7,
    0x000001f2, 0x00000000, 0x000400fa, 0x000001f0, 0x000001f1, 0x00000200, 0x000200f8, 0x000001f1,
    0x0006000c, 0x00000006, 0x000001f5, 0x00000001, 0x0000001b, 0x000001e9, 0x00050085, 0x00000006,
    0x000001f7, 0x000000ef, 0x000001ed, 0x00050083, 0x00000006, 0x000001f8, 0x00000061, 0x000001f7,
    0x00050085, 0x00000006, 0x000001fb, 0x000001ed, 0x000001ed, 0x00050085, 0x00000006, 0x000001fd,
    0x000001fb, 0x00000573, 0x00050081, 0x00000006, 0x000001fe, 0x000001f8, 0x000001fd, 0x00050085,
    0x00000006, 0x000001ff, 0x000001f5, 0x000001fe, 0x000200f9, 0x000001f2, 0x000200f8, 0x00000200,
    0x00050083, 0x00000006, 0x00000204, 0x000001e9, 0x000001ed, 0x0008000c, 0x00000006, 0x00000205,
    0x00000001, 0x0000002b, 0x00000204, 0x000001e8, 0x0000015c, 0x0006000c, 0x00000006, 0x00000207,
    0x00000001, 0x0000001b, 0x000001e9, 0x0006000c, 0x00000006, 0x00000209, 0x00000001, 0x0000001b,
    0x00000205, 0x00050083, 0x00000006, 0x0000020a, 0x00000207, 0x00000209, 0x00050088, 0x00000006,
    0x0000020c, 0x0000020a, 0x000001ed, 0x000200f9, 0x000001f2, 0x000200f8, 0x000001f2, 0x000700f5,
    0x00000006, 0x0000052b, 0x000001ff, 0x000001f1, 0x0000020c, 0x00000200, 0x00050085, 0x00000006,
    0x00000210, 0x00000118, 0x000001d3, 0x0007000c, 0x00000006, 0x00000212, 0x00000001, 0x00000028,
    0x0000052b, 0x00000026, 0x00050085, 0x00000006, 0x00000213, 0x00000210, 0x00000212, 0x0008000c,
    0x00000006, 0x00000214, 0x00000001, 0x0000002b, 0x00000213, 0x00000026, 0x00000170, 0x0004007f,
    0x00000006, 0x00000216, 0x00000214, 0x0006000c, 0x00000006, 0x00000217, 0x00000001, 0x0000001b,
    0x00000216, 0x00050083, 0x00000006, 0x00000218, 0x00000061, 0x00000217, 0x0008000c, 0x00000006,
    0x0000021a, 0x00000001, 0x0000002b, 0x00000218, 0x00000026, 0x00000128, 0x000200f9, 0x000001ce,
    0x000200f8, 0x000001ce, 0x000700f5, 0x00000006, 0x0000055d, 0x00000026, 0x000001c7, 0x0000021a,
    0x000001f2, 0x000200f9, 0x00000143, 0x000200f8, 0x00000143, 0x000700f5, 0x00000006, 0x0000054a,
    0x0000054b, 0x0000014d, 0x0000055d, 0x000001ce, 0x000700f5, 0x0000000c, 0x00000535, 0x00000283,
    0x0000014d, 0x00000391, 0x000001ce, 0x00050051, 0x00000006, 0x00000460, 0x000000b9, 0x00000000,
    0x000300f7, 0x0000047a, 0x00000000, 0x000300fb, 0x0000002f, 0x0000046d, 0x000200f8, 0x0000046d,
    0x0004009c, 0x0000001b, 0x0000046f, 0x00000460, 0x000400a8, 0x0000001b, 0x00000470, 0x0000046f,
    0x000300f7, 0x00000474, 0x00000000, 0x000400fa, 0x00000470, 0x00000471, 0x00000474, 0x000200f8,
    0x00000471, 0x0004009d, 0x0000001b, 0x00000473, 0x00000460, 0x000200f9, 0x00000474, 0x000200f8,
    0x00000474, 0x000700f5, 0x0000001b, 0x00000475, 0x0000046f, 0x0000046d, 0x00000473, 0x00000471,
    0x000300f7, 0x00000477, 0x00000000, 0x000400fa, 0x00000475, 0x00000476, 0x00000477, 0x000200f8,
    0x00000476, 0x000200f9, 0x0000047a, 0x000200f8, 0x00000477, 0x0008000c, 0x00000006, 0x00000479,
    0x00000001, 0x0000002b, 0x00000460, 0x00000026, 0x00000029, 0x000200f9, 0x0000047a, 0x000200f8,
    0x0000047a, 0x000700f5, 0x00000006, 0x0000052c, 0x00000026, 0x00000476, 0x00000479, 0x00000477,
    0x00050051, 0x00000006, 0x00000463, 0x000000b9, 0x00000001, 0x000300f7, 0x0000048d, 0x00000000,
    0x000300fb, 0x0000002f, 0x00000480, 0x000200f8, 0x00000480, 0x0004009c, 0x0000001b, 0x00000482,
    0x00000463, 0x000400a8, 0x0000001b, 0x00000483, 0x00000482, 0x000300f7, 0x00000487, 0x00000000,
    0x000400fa, 0x00000483, 0x00000484, 0x00000487, 0x000200f8, 0x00000484, 0x0004009d, 0x0000001b,
    0x00000486, 0x00000463, 0x000200f9, 0x00000487, 0x000200f8, 0x00000487, 0x000700f5, 0x0000001b,
    0x00000488, 0x00000482, 0x00000480, 0x00000486, 0x00000484, 0x000300f7, 0x0000048a, 0x00000000,
    0x000400fa, 0x00000488, 0x00000489, 0x0000048a, 0x000200f8, 0x00000489, 0x000200f9, 0x0000048d,
    0x000200f8, 0x0000048a, 0x0008000c, 0x00000006, 0x0000048c, 0x00000001, 0x0000002b, 0x00000463,
    0x00000026, 0x00000029, 0x000200f9, 0x0000048d, 0x000200f8, 0x0000048d, 0x000700f5, 0x00000006,
    0x0000052d, 0x00000026, 0x00000489, 0x0000048c, 0x0000048a, 0x00050051, 0x00000006, 0x00000466,
    0x000000b9, 0x00000002, 0x000300f7, 0x000004a0, 0x00000000, 0x000300fb, 0x0000002f, 0x00000493,
    0x000200f8, 0x00000493, 0x0004009c, 0x0000001b, 0x00000495, 0x00000466, 0x000400a8, 0x0000001b,
    0x00000496, 0x00000495, 0x000300f7, 0x0000049a, 0x00000000, 0x000400fa, 0x00000496, 0x00000497,
    0x0000049a, 0x000200f8, 0x00000497, 0x0004009d, 0x0000001b, 0x00000499, 0x00000466, 0x000200f9,
    0x0000049a, 0x000200f8, 0x0000049a, 0x000700f5, 0x0000001b, 0x0000049b, 0x00000495, 0x00000493,
    0x00000499, 0x00000497, 0x000300f7, 0x0000049d, 0x00000000, 0x000400fa, 0x0000049b, 0x0000049c,
    0x0000049d, 0x000200f8, 0x0000049c, 0x000200f9, 0x000004a0, 0x000200f8, 0x0000049d, 0x0008000c,
    0x00000006, 0x0000049f, 0x00000001, 0x0000002b, 0x00000466, 0x00000026, 0x00000029, 0x000200f9,
    0x000004a0, 0x000200f8, 0x000004a0, 0x000700f5, 0x00000006, 0x0000052e, 0x00000026, 0x0000049c,
    0x0000049f, 0x0000049d, 0x00060050, 0x0000000c, 0x00000468, 0x0000052c, 0x0000052d, 0x0000052e,
    0x00050051, 0x00000006, 0x000004a8, 0x00000535, 0x00000000, 0x000300f7, 0x000004c2, 0x00000000,
    0x000300fb, 0x0000002f, 0x000004b5, 0x000200f8, 0x000004b5, 0x0004009c, 0x0000001b, 0x000004b7,
    0x000004a8, 0x000400a8, 0x0000001b, 0x000004b8, 0x000004b7, 0x000300f7, 0x000004bc, 0x00000000,
    0x000400fa, 0x000004b8, 0x000004b9, 0x000004bc, 0x000200f8, 0x000004b9, 0x0004009d, 0x0000001b,
    0x000004bb, 0x000004a8, 0x000200f9, 0x000004bc, 0x000200f8, 0x000004bc, 0x000700f5, 0x0000001b,
    0x000004bd, 0x000004b7, 0x000004b5, 0x000004bb, 0x000004b9, 0x000300f7, 0x000004bf, 0x00000000,
    0x000400fa, 0x000004bd, 0x000004be, 0x000004bf, 0x000200f8, 0x000004be, 0x000200f9, 0x000004c2,
    0x000200f8, 0x000004bf, 0x0008000c, 0x00000006, 0x000004c1, 0x00000001, 0x0000002b, 0x000004a8,
    0x00000026, 0x00000029, 0x000200f9, 0x000004c2, 0x000200f8, 0x000004c2, 0x000700f5, 0x00000006,
    0x0000053b, 0x00000026, 0x000004be, 0x000004c1, 0x000004bf, 0x00050051, 0x00000006, 0x000004ab,
    0x00000535, 0x00000001, 0x000300f7, 0x000004d5, 0x00000000, 0x000300fb, 0x0000002f, 0x000004c8,
    0x000200f8, 0x000004c8, 0x0004009c, 0x0000001b, 0x000004ca, 0x000004ab, 0x000400a8, 0x0000001b,
    0x000004cb, 0x000004ca, 0x000300f7, 0x000004cf, 0x00000000, 0x000400fa, 0x000004cb, 0x000004cc,
    0x000004cf, 0x000200f8, 0x000004cc, 0x0004009d, 0x0000001b, 0x000004ce, 0x000004ab, 0x000200f9,
    0x000004cf, 0x000200f8, 0x000004cf, 0x000700f5, 0x0000001b, 0x000004d0, 0x000004ca, 0x000004c8,
    0x000004ce, 0x000004cc, 0x000300f7, 0x000004d2, 0x00000000, 0x000400fa, 0x000004d0, 0x000004d1,
    0x000004d2, 0x000200f8, 0x000004d1, 0x000200f9, 0x000004d5, 0x000200f8, 0x000004d2, 0x0008000c,
    0x00000006, 0x000004d4, 0x00000001, 0x0000002b, 0x000004ab, 0x00000026, 0x00000029, 0x000200f9,
    0x000004d5, 0x000200f8, 0x000004d5, 0x000700f5, 0x00000006, 0x0000053c, 0x00000026, 0x000004d1,
    0x000004d4, 0x000004d2, 0x00050051, 0x00000006, 0x000004ae, 0x00000535, 0x00000002, 0x000300f7,
    0x000004e8, 0x00000000, 0x000300fb, 0x0000002f, 0x000004db, 0x000200f8, 0x000004db, 0x0004009c,
    0x0000001b, 0x000004dd, 0x000004ae, 0x000400a8, 0x0000001b, 0x000004de, 0x000004dd, 0x000300f7,
    0x000004e2, 0x00000000, 0x000400fa, 0x000004de, 0x000004df, 0x000004e2, 0x000200f8, 0x000004df,
    0x0004009d, 0x0000001b, 0x000004e1, 0x000004ae, 0x000200f9, 0x000004e2, 0x000200f8, 0x000004e2,
    0x000700f5, 0x0000001b, 0x000004e3, 0x000004dd, 0x000004db, 0x000004e1, 0x000004df, 0x000300f7,
    0x000004e5, 0x00000000, 0x000400fa, 0x000004e3, 0x000004e4, 0x000004e5, 0x000200f8, 0x000004e4,
    0x000200f9, 0x000004e8, 0x000200f8, 0x000004e5, 0x0008000c, 0x00000006, 0x000004e7, 0x00000001,
    0x0000002b, 0x000004ae, 0x00000026, 0x00000029, 0x000200f9, 0x000004e8, 0x000200f8, 0x000004e8,
    0x000700f5, 0x00000006, 0x0000053d, 0x00000026, 0x000004e4, 0x000004e7, 0x000004e5, 0x00060050,
    0x0000000c, 0x000004b0, 0x0000053b, 0x0000053c, 0x0000053d, 0x0008000c, 0x00000006, 0x00000226,
    0x00000001, 0x0000002b, 0x0000054a, 0x00000026, 0x00000061, 0x00060050, 0x0000000c, 0x00000227,
    0x00000226, 0x00000226, 0x00000226, 0x0008000c, 0x0000000c, 0x00000228, 0x00000001, 0x0000002e,
    0x00000468, 0x000004b0, 0x00000227, 0x00050051, 0x00000006, 0x0000022d, 0x000000b9, 0x00000003,
    0x00050051, 0x00000006, 0x0000022e, 0x00000228, 0x00000000, 0x00050051, 0x00000006, 0x0000022f,
    0x00000228, 0x00000001, 0x00050051, 0x00000006, 0x00000230, 0x00000228, 0x00000002, 0x00070050,
    0x0000006d, 0x00000231, 0x0000022e, 0x0000022f, 0x00000230, 0x0000022d, 0x0003003e, 0x0000022a,
    0x00000231, 0x000100fd, 0x00010038,
];

#[rustfmt::skip]
const HEIGHT_FOG_PASSTHROUGH_FRAG_SPV: &[u32] = &[
    0x07230203, 0x00010600, 0x0008000b, 0x00000031, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
    0x00000032, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x0009000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d,
    0x00000011, 0x0000001e, 0x0000002a, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002,
    0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00050005, 0x0000000d, 0x64685f75,
    0x6f635f72, 0x00726f6c, 0x00050005, 0x00000011, 0x61735f75, 0x656c706d, 0x00000072, 0x00040005,
    0x0000001e, 0x76755f76, 0x00000000, 0x00040005, 0x0000002a, 0x6f635f6f, 0x00726f6c, 0x00040047,
    0x0000000d, 0x00000021, 0x00000000, 0x00040047, 0x0000000d, 0x00000022, 0x00000000, 0x00040047,
    0x00000011, 0x00000021, 0x00000001, 0x00040047, 0x00000011, 0x00000022, 0x00000000, 0x00040047,
    0x0000001e, 0x0000001e, 0x00000000, 0x00040047, 0x0000002a, 0x0000001e, 0x00000000, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000001,
    0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00030016, 0x0000000a, 0x00000020, 0x00090019,
    0x0000000b, 0x0000000a, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000,
    0x00040020, 0x0000000c, 0x00000000, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000000,
    0x0002001a, 0x0000000f, 0x00040020, 0x00000010, 0x00000000, 0x0000000f, 0x0004003b, 0x00000010,
    0x00000011, 0x00000000, 0x0003001b, 0x00000013, 0x0000000b, 0x0004002b, 0x00000006, 0x00000015,
    0x00000000, 0x0004002b, 0x00000006, 0x00000018, 0x00000001, 0x0005002c, 0x00000007, 0x00000019,
    0x00000018, 0x00000018, 0x00040017, 0x0000001c, 0x0000000a, 0x00000002, 0x00040020, 0x0000001d,
    0x00000001, 0x0000001c, 0x0004003b, 0x0000001d, 0x0000001e, 0x00000001, 0x0005002c, 0x00000007,
    0x00000024, 0x00000015, 0x00000015, 0x00040017, 0x00000028, 0x0000000a, 0x00000004, 0x00040020,
    0x00000029, 0x00000003, 0x00000028, 0x0004003b, 0x00000029, 0x0000002a, 0x00000003, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000b,
    0x0000000e, 0x0000000d, 0x0004003d, 0x0000000f, 0x00000012, 0x00000011, 0x00050056, 0x00000013,
    0x00000014, 0x0000000e, 0x00000012, 0x00040064, 0x0000000b, 0x00000016, 0x00000014, 0x00050067,
    0x00000007, 0x00000017, 0x00000016, 0x00000015, 0x0007000c, 0x00000007, 0x0000001a, 0x00000001,
    0x0000002a, 0x00000017, 0x00000019, 0x0004003d, 0x0000001c, 0x0000001f, 0x0000001e, 0x0004006f,
    0x0000001c, 0x00000021, 0x0000001a, 0x00050085, 0x0000001c, 0x00000022, 0x0000001f, 0x00000021,
    0x0004006e, 0x00000007, 0x00000023, 0x00000022, 0x00050082, 0x00000007, 0x00000026, 0x0000001a,
    0x00000019, 0x0008000c, 0x00000007, 0x00000027, 0x00000001, 0x0000002d, 0x00000023, 0x00000024,
    0x00000026, 0x00050056, 0x00000013, 0x0000002d, 0x0000000e, 0x00000012, 0x00040064, 0x0000000b,
    0x0000002f, 0x0000002d, 0x0007005f, 0x00000028, 0x00000030, 0x0000002f, 0x00000027, 0x00000002,
    0x00000015, 0x0003003e, 0x0000002a, 0x00000030, 0x000100fd, 0x00010038,
];

#[cfg(test)]
mod tests {
    use unbound_3d_core::{CameraProjection, CameraState, HeightFogConfig, Mat4, Vec4};
    use unbound_3d_render::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasLifetime, CanvasUsage,
        StrategyFramePlan, camera_view_and_proj,
    };

    use super::{
        HeightFogPart, HeightFogPassConfig, HeightFogPushConstants, HeightFogUniform,
        apply_height_fog_cpu, eval_height_fog_cpu, eval_sky_horizon_fog_cpu, extract_camera_basis,
    };

    #[test]
    fn uniform_and_push_constant_sizes_match_vulkan_limits() {
        assert_eq!(core::mem::size_of::<HeightFogUniform>(), 64);
        assert_eq!(core::mem::size_of::<HeightFogPushConstants>(), 128);
    }

    #[test]
    fn camera_basis_reconstructs_world_pos_matching_inv_view_proj() {
        let cameras = [
            CameraState {
                position: [3.0, 4.5, 12.0],
                target: [-1.0, 1.5, -8.0],
                up: [0.0, 1.0, 0.0],
                near: 0.2,
                far: 200.0,
                projection: CameraProjection::Perspective {
                    fov_y_rad: core::f32::consts::FRAC_PI_3,
                },
            },
            CameraState {
                position: [-5.0, 8.0, 6.0],
                target: [0.0, 0.0, 0.0],
                up: [0.0, 1.0, 0.0],
                near: 0.5,
                far: 120.0,
                projection: CameraProjection::Orthographic { half_height: 10.0 },
            },
        ];

        let aspect = 16.0 / 9.0;
        for cam in &cameras {
            let vp = Mat4::from_cols_array_2d(&camera_view_and_proj(cam, aspect).1);
            let inv_vp = vp.inverse();
            let (eye, right_s, up_s, forward, near, far, is_ortho) =
                extract_camera_basis(cam, aspect);

            for &(u, v) in &[(0.15_f32, 0.2_f32), (0.5, 0.5), (0.85, 0.75)] {
                let ndc_x = u * 2.0 - 1.0;
                let ndc_y = v * 2.0 - 1.0;
                for &ndc_d in &[0.02_f32, 0.25, 0.65, 0.95] {
                    let clip = Vec4::new(ndc_x, ndc_y, ndc_d, 1.0);
                    let w_ref_h = inv_vp * clip;
                    let w_ref = w_ref_h.truncate() / w_ref_h.w;

                    let offset_xy = right_s * ndc_x + up_s * ndc_y;
                    let w_basis = if is_ortho {
                        let linear_z = far - ndc_d * (far - near);
                        eye + offset_xy + forward * linear_z
                    } else {
                        let linear_z = (near * far) / (near + ndc_d * (far - near));
                        eye + (forward + offset_xy) * linear_z
                    };

                    let err = (w_ref - w_basis).length();
                    assert!(
                        err < 1e-3,
                        "world pos reconstruction mismatch ({is_ortho}): ref={w_ref:?}, basis={w_basis:?}, err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn cpu_height_fog_verifies_distance_altitude_inscattering_and_horizon_monotonicity() {
        let cfg = HeightFogConfig {
            enabled: true,
            fog_color: [0.5, 0.65, 0.85],
            density: 0.05,
            height_falloff: 0.25,
            base_height: 0.0,
            start_distance: 2.0,
            max_opacity: 0.95,
            inscattering_color: [1.0, 0.85, 0.55],
            inscattering_exponent: 8.0,
            sky_horizon_blend: 0.7,
            ..HeightFogConfig::default()
        };
        let cam_pos = [0.0, 2.0, 0.0];
        let sun_dir = [0.0, 0.3, -1.0];

        // 1. 起始距离内无雾，随距离单调递增。
        let f_within = eval_height_fog_cpu([0.0, 2.0, -1.5], cam_pos, sun_dir, &cfg);
        let f_near = eval_height_fog_cpu([0.0, 2.0, -8.0], cam_pos, sun_dir, &cfg);
        let f_mid = eval_height_fog_cpu([0.0, 2.0, -25.0], cam_pos, sun_dir, &cfg);
        let f_far = eval_height_fog_cpu([0.0, 2.0, -80.0], cam_pos, sun_dir, &cfg);
        assert_eq!(f_within.fog_factor, 0.0);
        assert!(f_near.fog_factor > 0.0);
        assert!(f_mid.fog_factor > f_near.fog_factor);
        assert!(f_far.fog_factor > f_mid.fog_factor);
        assert!(f_far.fog_factor <= cfg.max_opacity + 1e-6);

        // 2. 低海拔雾浓显著高于高海拔。
        let f_low = eval_height_fog_cpu([0.0, -2.0, -30.0], [0.0, -2.0, 0.0], sun_dir, &cfg);
        let f_high = eval_height_fog_cpu([0.0, 14.0, -30.0], [0.0, 14.0, 0.0], sun_dir, &cfg);
        assert!(f_low.fog_factor > f_high.fog_factor * 2.0);

        // 3. 朝向太阳的前向散射偏暖红，背向太阳保持基础冷雾色。
        let toward_sun = eval_height_fog_cpu([0.0, 11.0, -30.0], cam_pos, sun_dir, &cfg);
        let away_sun = eval_height_fog_cpu([0.0, 2.0, 30.0], cam_pos, sun_dir, &cfg);
        assert!(toward_sun.fog_color[0] > away_sun.fog_color[0] + 0.1);

        // 4. 天空地平线柔化随仰角单调衰减，高空接近零。
        let sky_horizon = eval_sky_horizon_fog_cpu([0.0, 0.01, -1.0], cam_pos, sun_dir, &cfg);
        let sky_mid = eval_sky_horizon_fog_cpu([0.0, 0.20, -1.0], cam_pos, sun_dir, &cfg);
        let sky_zenith = eval_sky_horizon_fog_cpu([0.0, 0.95, -0.3], cam_pos, sun_dir, &cfg);
        assert!(sky_horizon.fog_factor > sky_mid.fog_factor * 2.0);
        assert!(sky_zenith.fog_factor < 0.01);

        // 5. NaN/Inf 输入清洗保证有限输出。
        let clean = apply_height_fog_cpu([f32::NAN, f32::INFINITY, -5.0], f_mid);
        assert!(clean.iter().all(|c| c.is_finite() && *c >= 0.0));
    }

    #[test]
    fn attach_builds_valid_plan_for_enabled_and_disabled_modes() {
        let mut plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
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
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let depth = plan.add_canvas(CanvasDesc {
            name: "prepass_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        let part = HeightFogPart::from_fog(HeightFogConfig {
            enabled: true,
            ..HeightFogConfig::default()
        })
        .expect("valid fog config");
        let output_canvas = plan.output_canvas;
        let out = part
            .attach(
                &mut plan,
                hdr,
                depth,
                output_canvas,
                &CameraState::default(),
                [0.0, 0.5, -0.8],
                128,
                128,
            )
            .expect("attach enabled fog");
        assert!(out.fog_enabled);
        assert_eq!(out.pass_name, "post_height_fog");
        plan.validate().expect("enabled fog plan must validate");

        // 关闭态零偏移直通。
        let mut disabled_plan = StrategyFramePlan::new(CanvasDesc {
            name: "output_color".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::TRANSFER_SRC,
        });
        let hdr2 = disabled_plan.add_canvas(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let depth2 = disabled_plan.add_canvas(CanvasDesc {
            name: "prepass_depth".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });
        let disabled_part = HeightFogPart::new(HeightFogPassConfig::new(HeightFogConfig {
            enabled: false,
            ..HeightFogConfig::default()
        }))
        .expect("valid disabled fog config");
        let disabled_output = disabled_plan.output_canvas;
        let out2 = disabled_part
            .attach(
                &mut disabled_plan,
                hdr2,
                depth2,
                disabled_output,
                &CameraState::default(),
                [0.0, 1.0, 0.0],
                128,
                128,
            )
            .expect("attach disabled fog");
        assert!(!out2.fog_enabled);
        disabled_plan
            .validate()
            .expect("disabled fog plan must validate");
    }
}
