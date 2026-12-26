//! 通用可插拔线性 HDR 空间 TAA 时序抗锯齿与历史颜色 Mip 金字塔零件（[`TaaPart`]）。
//!
//! 严格运行于线性 HDR 颜色空间（Bloom / Tonemap 之前，位于 Opaque / SSR / HeightFog / Translucent 之后），
//! 零 `ash::` 私有后门、零 `unbound-engine` 依赖，完整实现 R4 `#223` 契约：
//! 1. **Halton(2,3) 确定性相机抖动**：支持 `8` / `16` 帧周期，与 Vulkan NDC Y 轴符号严格对齐；
//!    [`TaaTemporalState`] 同步维护 `unjittered_view_proj`、`jittered_view_proj`、`prev_view_proj`
//!    与 `CAMERA_HISTORY_VALID` 位标志，保证静止相机下静止物体 Motion Vector 精确为 `(0.0, 0.0)`；
//! 2. **HDR 空间 TAA Resolve**：Karis / Reinhard 感知加权（`1 / (1 + luma)`）+ YCoCg 3×3
//!    Variance Clipping（`[μ - γσ, μ + γσ]`, `γ ∈ [1.0, 1.25]`）+ 消费全分辨率 `ReactiveMask`
//!    （`R8Unorm`，`history_weight *= (1.0 - reactive)`）+ 消费 `CAMERA_HISTORY_VALID`（为 `0` 时
//!    直接直通输出 `curr_hdr`，杜绝首帧黑闪与 `CAMERA_CUT` 残影）；
//! 3. **`HistoryColorMipGen`（5–6 级 Mip 金字塔）**：对解析后的 `curr_taa_hdr` 生成多级
//!    `CanvasLifetime::History` Karis 加权降采样 Mip 链，供下一帧 SSR 通过 `HistoryPreviousRead` 消费。

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace};
use unbound_3d_render::{
    BlendState, CAMERA_HISTORY_VALID, CameraUniform, CanvasDesc, CanvasDimension, CanvasExtent,
    CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage, ColorAttachmentDesc, DepthState,
    DrawCommand, DrawPrimitive, GraphicsPipelineDesc, HistoryResetReason, LoadOp, PassCommand,
    PassDesc, PassKind, PassResourceAccess, PassResourceBinding, PolygonMode, PrimitiveTopology,
    RenderError, RenderResult, ShaderBindingDesc, ShaderBindingKind, ShaderModuleDesc,
    ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc, ShaderStage, StencilState,
    StoreOp, StrategyFrameInput, StrategyFramePlan, VertexInputLayout,
};

use crate::passes::motion_vectors::MotionVectorsFrameParams;
use crate::passes::shaders_spv::FULLSCREEN_UV_VERT_SPV;
use crate::passes::taa_shaders_spv::{
    HISTORY_COLOR_MIP_GEN_FRAG_SPV, TAA_RESOLVE_FRAG_SPV, TAA_RESOLVE_REACTIVE_FRAG_SPV,
};

/// TAA 默认最大历史混合权重（`0.90` 表示约 10 帧指数收敛，兼顾抗锯齿收敛与动态响应）。
pub const DEFAULT_TAA_HISTORY_BLEND_MAX: f32 = 0.90;

/// TAA 默认 YCoCg 3×3 Variance Clipping 系数 `γ`（推荐区间 `[1.0, 1.25]`）。
pub const DEFAULT_TAA_VARIANCE_CLIP_GAMMA: f32 = 1.15;

/// YCoCg Variance Clipping 系数下限。
pub const MIN_TAA_VARIANCE_CLIP_GAMMA: f32 = 1.0;

/// YCoCg Variance Clipping 系数上限。
pub const MAX_TAA_VARIANCE_CLIP_GAMMA: f32 = 1.25;

/// `HistoryColorMipGen` 默认生成的历史颜色 Mip 金字塔层数（含 Mip 0，供下一帧 SSR 消费）。
pub const DEFAULT_TAA_HISTORY_MIP_LEVELS: u32 = 5;

/// `HistoryColorMipGen` 允许的最大 Mip 金字塔层数（含 Mip 0）。
pub const MAX_TAA_HISTORY_MIP_LEVELS: u32 = 6;

/// `Rgba16Float` 安全亮度上限，防止极端 HDR 峰值或 NaN/Inf 污染历史缓冲。
pub const DEFAULT_TAA_CLAMP_MAX_LUMA: f32 = 65_000.0;

/// Halton(2,3) 确定性相机抖动周期（8 帧或 16 帧）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TaaJitterPeriod {
    /// 8 帧周期（更低延迟，适合快速响应场景）。
    Period8,
    /// 16 帧周期（默认，更高亚像素覆盖均匀度）。
    #[default]
    Period16,
}

impl TaaJitterPeriod {
    /// 返回抖动序列周期长度（`8` 或 `16`）。
    #[inline]
    #[must_use]
    pub const fn len(self) -> u32 {
        match self {
            Self::Period8 => 8,
            Self::Period16 => 16,
        }
    }

    /// 抖动周期恒为非空（`8` 或 `16` 帧）。
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        false
    }
}

/// 计算标准 Halton 基底 `base` 的第 `index`（1-based）项基数逆（结果严格位于 `[0.0, 1.0)`）。
#[must_use]
pub fn halton_radical_inverse(mut index: u32, base: u32) -> f32 {
    if base < 2 || index == 0 {
        return 0.0;
    }
    let mut result = 0.0_f64;
    let inv_base = 1.0_f64 / f64::from(base);
    let mut f = inv_base;
    while index > 0 {
        result += f * f64::from(index % base);
        index /= base;
        f *= inv_base;
    }
    result as f32
}

/// 计算指定帧序号与周期对应的 Halton(2,3) 亚像素像素空间抖动偏移（范围 `[-0.5, +0.5)` 像素）。
///
/// 采用 1-based 相位索引 `(frame_index % period) + 1`，避开 `(0, 0)` 零点，提升 8/16 帧低差异覆盖均匀度。
#[must_use]
pub fn halton_jitter_pixels(frame_index: u64, period: TaaJitterPeriod) -> [f32; 2] {
    let phase = (frame_index % u64::from(period.len())) as u32 + 1;
    let hx = halton_radical_inverse(phase, 2) - 0.5;
    let hy = halton_radical_inverse(phase, 3) - 0.5;
    [hx, hy]
}

/// 计算指定帧序号与视口像素尺寸对应的 Vulkan NDC 空间亚像素抖动偏移 `[ndc_x, ndc_y]`。
///
/// 严格对齐 Vulkan Y 轴翻转符号（`ndc_x = +2 * px_x / width`, `ndc_y = -2 * px_y / height`），
/// 视口尺寸非法（`0`）时安全返回 `[0.0, 0.0]`。
#[must_use]
pub fn halton_jitter_ndc(
    frame_index: u64,
    viewport_width: u32,
    viewport_height: u32,
    period: TaaJitterPeriod,
) -> [f32; 2] {
    if viewport_width == 0 || viewport_height == 0 {
        return [0.0, 0.0];
    }
    let [px_x, px_y] = halton_jitter_pixels(frame_index, period);
    [
        (2.0 * px_x) / (viewport_width as f32),
        (-2.0 * px_y) / (viewport_height as f32),
    ]
}

/// 将 NDC 空间亚像素抖动偏移 `[jx, jy]` 注入未抖动视图投影矩阵，同时兼容透视（含 Reverse-Z）与正交投影。
///
/// 满足 `clip_jittered.xy = clip_unjittered.xy + jitter_ndc * clip.w`，从而
/// `ndc_jittered.xy = ndc_unjittered.xy + jitter_ndc`，与 `motion_vectors_camera.frag.slang` 中
/// `curr_ndc_xy = uv_to_ndc(uv) - curr_jitter_ndc` 的解抖动公式逐位一致。
#[must_use]
pub fn apply_ndc_jitter(
    unjittered_view_proj: [[f32; 4]; 4],
    jitter_ndc: [f32; 2],
) -> [[f32; 4]; 4] {
    if jitter_ndc == [0.0, 0.0] {
        return unjittered_view_proj;
    }
    let jitter_mat = Mat4::from_translation(Vec3::new(jitter_ndc[0], jitter_ndc[1], 0.0));
    let vp = Mat4::from_cols_array_2d(&unjittered_view_proj);
    (jitter_mat * vp).to_cols_array_2d()
}

/// 根据视口尺寸与请求的 Mip 层数（含 Mip 0）确定性计算各层物理像素尺寸（至少包含 Mip 0）。
#[must_use]
pub fn compute_history_mip_extents(
    viewport_width: u32,
    viewport_height: u32,
    requested_levels: u32,
) -> Vec<(u32, u32)> {
    let clamped_levels = requested_levels.clamp(1, MAX_TAA_HISTORY_MIP_LEVELS);
    let mut w = viewport_width.max(1);
    let mut h = viewport_height.max(1);
    let mut extents = Vec::with_capacity(clamped_levels as usize);
    extents.push((w, h));
    for _ in 1..clamped_levels {
        if w == 1 && h == 1 {
            break;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        extents.push((w, h));
    }
    extents
}

/// 单帧由 [`TaaTemporalState::begin_frame`] 产出的完整时域相机矩阵与历史契约快照。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TaaCameraMatrices {
    /// 当前帧未抖动（unjittered）视图投影矩阵（列主序）。
    pub unjittered_view_proj: [[f32; 4]; 4],
    /// 当前帧已注入 Halton(2,3) 亚像素抖动的视图投影矩阵（列主序，供主场景与 Prepass 绘制）。
    pub jittered_view_proj: [[f32; 4]; 4],
    /// 上一帧未抖动视图投影矩阵（首帧或触发 `invalidate_history` 后为 `None`）。
    pub prev_view_proj: Option<[[f32; 4]; 4]>,
    /// 当前帧 NDC 空间亚像素抖动偏移 `[jx, jy]`。
    pub jitter_ndc: [f32; 2],
    /// 上一帧 NDC 空间亚像素抖动偏移 `[prev_jx, prev_jy]`。
    pub prev_jitter_ndc: [f32; 2],
    /// 当前单调递增帧序号（截断至 `u32` 对齐 `CameraUniform.frame_index`）。
    pub frame_index: u32,
    /// 时域历史状态位标志（bit0 = [`CAMERA_HISTORY_VALID`]）。
    pub history_flags: u32,
    /// 本帧触发历史失效的原因位标志（有效时为 [`HistoryResetReason::NONE`]）。
    pub reset_reason: HistoryResetReason,
}

impl TaaCameraMatrices {
    /// 判断本帧时序历史是否有效（`history_flags & CAMERA_HISTORY_VALID != 0`）。
    #[inline]
    #[must_use]
    pub const fn is_history_valid(&self) -> bool {
        (self.history_flags & CAMERA_HISTORY_VALID) != 0
    }

    /// 将当前帧抖动/未抖动矩阵、抖动偏移、帧序号与历史有效位写回标准 [`CameraUniform`]。
    pub fn apply_to_camera_uniform(&self, uniform: &mut CameraUniform) {
        uniform.view_proj = self.jittered_view_proj;
        let jittered = Mat4::from_cols_array_2d(&self.jittered_view_proj);
        if jittered.determinant().abs() > 1e-12 {
            uniform.inv_view_proj = jittered.inverse().to_cols_array_2d();
        }
        uniform.unjittered_view_proj = self.unjittered_view_proj;
        uniform.prev_view_proj = self.prev_view_proj.unwrap_or(self.unjittered_view_proj);
        uniform.jitter_offset = self.jitter_ndc;
        uniform.prev_jitter_offset = self.prev_jitter_ndc;
        uniform.frame_index = self.frame_index;
        uniform.history_flags = self.history_flags;
    }

    /// 构造与本帧严格对齐的 [`MotionVectorsFrameParams`]（未抖动当前/历史矩阵 + 当前抖动偏移）。
    #[inline]
    #[must_use]
    pub const fn to_motion_vectors_params(&self) -> MotionVectorsFrameParams {
        MotionVectorsFrameParams {
            curr_view_proj: self.unjittered_view_proj,
            prev_view_proj: self.prev_view_proj,
            curr_jitter_ndc: self.jitter_ndc,
        }
    }

    /// 构造与本帧严格对齐的 [`TaaFrameParams`]（透传 `history_flags` 与 `reset_reason`）。
    #[inline]
    #[must_use]
    pub const fn to_taa_frame_params(&self) -> TaaFrameParams {
        TaaFrameParams {
            history_flags: self.history_flags,
            reset_reason: self.reset_reason,
        }
    }
}

/// 策略侧或宿主侧持有的每视口 TAA 时域相机状态机（纯 CPU、零 GPU 句柄）。
///
/// 统一管理 Halton(2,3) 抖动相位、上一帧未抖动视图投影矩阵以及 [`HistoryResetReason`] 失效契约：
/// - 首帧默认携带 [`HistoryResetReason::FIRST_FRAME`]，`history_flags` 置 `0`；
/// - 视口分辨率变更时自动置位 [`HistoryResetReason::RESIZE`]；
/// - 外部在切镜/瞬移/切 IBL/热重载时调用 [`Self::invalidate_history`] 即可确保下一帧无黑闪、无残影。
#[derive(Debug, Clone)]
pub struct TaaTemporalState {
    jitter_period: TaaJitterPeriod,
    frame_index: u64,
    last_viewport: Option<(u32, u32)>,
    prev_unjittered_view_proj: Option<[[f32; 4]; 4]>,
    prev_jitter_ndc: [f32; 2],
    pending_reset: HistoryResetReason,
}

impl Default for TaaTemporalState {
    fn default() -> Self {
        Self::new(TaaJitterPeriod::Period16)
    }
}

impl TaaTemporalState {
    /// 创建新的每视口 TAA 时域状态机（首帧自动标记 [`HistoryResetReason::FIRST_FRAME`]）。
    #[must_use]
    pub const fn new(jitter_period: TaaJitterPeriod) -> Self {
        Self {
            jitter_period,
            frame_index: 0,
            last_viewport: None,
            prev_unjittered_view_proj: None,
            prev_jitter_ndc: [0.0, 0.0],
            pending_reset: HistoryResetReason::FIRST_FRAME,
        }
    }

    /// 返回当前配置的 Halton 抖动周期。
    #[inline]
    #[must_use]
    pub const fn jitter_period(&self) -> TaaJitterPeriod {
        self.jitter_period
    }

    /// 更新 Halton 抖动周期（不强制失效历史）。
    pub fn set_jitter_period(&mut self, period: TaaJitterPeriod) {
        self.jitter_period = period;
    }

    /// 返回累计推进的逻辑帧计数。
    #[inline]
    #[must_use]
    pub const fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// 返回当前待消费的历史失效原因位标志。
    #[inline]
    #[must_use]
    pub const fn pending_reset_reason(&self) -> HistoryResetReason {
        self.pending_reset
    }

    /// 主动标记下一帧时序历史失效（如 `CAMERA_CUT`、`ENV_CHANGE`、`MANUAL_RESET`），
    /// 并同步清空 `prev_unjittered_view_proj` 以阻止错误重投影。
    pub fn invalidate_history(&mut self, reason: HistoryResetReason) {
        if reason.is_empty() {
            return;
        }
        self.pending_reset |= reason;
        self.prev_unjittered_view_proj = None;
    }

    /// 推进一帧并返回当前帧完整 [`TaaCameraMatrices`]。
    ///
    /// - `unjittered_view_proj`：当前帧未抖动视图投影矩阵；
    /// - `viewport_width` / `viewport_height`：当前视口像素尺寸；
    /// - `taa_enabled`：当前是否启用 TAA（关闭时抖动恒为 `[0.0, 0.0]`，仍维持历史矩阵追踪）。
    pub fn begin_frame(
        &mut self,
        unjittered_view_proj: [[f32; 4]; 4],
        viewport_width: u32,
        viewport_height: u32,
        taa_enabled: bool,
    ) -> TaaCameraMatrices {
        let viewport = (viewport_width.max(1), viewport_height.max(1));
        if let Some(prev_vp_size) = self.last_viewport
            && prev_vp_size != viewport
        {
            self.pending_reset |= HistoryResetReason::RESIZE;
            self.prev_unjittered_view_proj = None;
        }

        let jitter_ndc = if taa_enabled {
            halton_jitter_ndc(self.frame_index, viewport.0, viewport.1, self.jitter_period)
        } else {
            [0.0, 0.0]
        };

        let reset_reason = self.pending_reset;
        let prev_view_proj = if reset_reason.is_empty() {
            self.prev_unjittered_view_proj
        } else {
            None
        };
        let history_valid = reset_reason.is_empty() && prev_view_proj.is_some();
        let history_flags = if history_valid {
            CAMERA_HISTORY_VALID
        } else {
            0
        };
        let jittered_view_proj = apply_ndc_jitter(unjittered_view_proj, jitter_ndc);
        let prev_jitter_ndc = self.prev_jitter_ndc;
        let frame_index = self.frame_index as u32;

        self.last_viewport = Some(viewport);
        self.prev_unjittered_view_proj = Some(unjittered_view_proj);
        self.prev_jitter_ndc = jitter_ndc;
        self.pending_reset = HistoryResetReason::NONE;
        self.frame_index = self.frame_index.wrapping_add(1);

        TaaCameraMatrices {
            unjittered_view_proj,
            jittered_view_proj,
            prev_view_proj,
            jitter_ndc,
            prev_jitter_ndc,
            frame_index,
            history_flags,
            reset_reason,
        }
    }
}

/// [`TaaPart::attach`] 所需的每帧历史有效性参数。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaaFrameParams {
    /// 与 `CameraUniform.history_flags` 一致的位标志（bit0 = [`CAMERA_HISTORY_VALID`]）。
    pub history_flags: u32,
    /// 本帧历史失效原因（有效时为 [`HistoryResetReason::NONE`]）。
    pub reset_reason: HistoryResetReason,
}

impl TaaFrameParams {
    /// 构造历史有效帧参数（`history_flags = CAMERA_HISTORY_VALID`）。
    #[inline]
    #[must_use]
    pub const fn valid() -> Self {
        Self {
            history_flags: CAMERA_HISTORY_VALID,
            reset_reason: HistoryResetReason::NONE,
        }
    }

    /// 构造历史失效帧参数（`history_flags = 0`，着色器直通输出 `curr_hdr`）。
    #[inline]
    #[must_use]
    pub const fn invalid(reason: HistoryResetReason) -> Self {
        Self {
            history_flags: 0,
            reset_reason: reason,
        }
    }

    /// 直接从 [`StrategyFrameInput`] 与可选历史失效原因推导帧参数。
    #[must_use]
    pub fn from_frame_input(input: &StrategyFrameInput, pending_reset: HistoryResetReason) -> Self {
        if !pending_reset.is_empty() {
            Self::invalid(pending_reset)
        } else if input.has_valid_camera_history() {
            Self::valid()
        } else {
            Self::invalid(HistoryResetReason::FIRST_FRAME)
        }
    }

    /// 判断本帧 TAA 是否允许消费历史缓冲。
    #[inline]
    #[must_use]
    pub const fn is_history_valid(&self) -> bool {
        (self.history_flags & CAMERA_HISTORY_VALID) != 0 && self.reset_reason.is_empty()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct TaaResolvePushConstants {
    inv_screen_size: [f32; 2],
    history_blend_max: f32,
    variance_clip_gamma: f32,
    history_flags: u32,
    reactive_strength: f32,
    clamp_max_luma: f32,
    _pad: f32,
}

const _: () = assert!(core::mem::size_of::<TaaResolvePushConstants>() == 32);

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
struct HistoryMipGenPushConstants {
    src_texel_size: [f32; 2],
    clamp_max_luma: f32,
    _pad: f32,
}

const _: () = assert!(core::mem::size_of::<HistoryMipGenPushConstants>() == 16);

/// [`TaaPart`] 的显式 Pass 与画布配置。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaaPassConfig {
    /// 最大历史混合权重（合法范围 `[0.0, 0.98]`，默认 `0.90`）。
    pub history_blend_max: f32,
    /// YCoCg 3×3 Variance Clipping 系数 `γ`（合法范围 `[1.0, 1.25]`，默认 `1.15`）。
    pub variance_clip_gamma: f32,
    /// `ReactiveMask` 调制强度（合法范围 `[0.0, 1.0]`，默认 `1.0`）。
    pub reactive_strength: f32,
    /// 推荐的 Halton(2,3) 相机抖动周期（默认 16 帧）。
    pub jitter_period: TaaJitterPeriod,
    /// 生成的历史颜色 Mip 金字塔层数（含 Mip 0，合法范围 `1..=6`，默认 `5`）。
    pub history_mip_levels: u32,
    /// 线性 HDR 安全钳制上限（必须为有限正数，默认 `65000.0`）。
    pub clamp_max_luma: f32,
    /// TAA Resolve Pass 名称。
    pub resolve_pass_name: String,
    /// `HistoryColorMipGen` 降采样 Pass 名称前缀（追加 `_mip{level}`）。
    pub mip_gen_pass_prefix: String,
    /// TAA 历史 HDR 颜色画布名称（Mip 0，`CanvasLifetime::History`）。
    pub history_canvas_name: String,
    /// 是否标记最终 Pass 具备外部副作用（防止孤立测试被死 Pass 剔除）。
    pub side_effect: bool,
    /// 是否允许中间 Pass 离屏抓帧导出。
    pub capture_output: bool,
}

impl Default for TaaPassConfig {
    fn default() -> Self {
        Self::standard()
    }
}

impl TaaPassConfig {
    /// 构造标准 R4 线性 HDR TAA 配置（5 级历史 Mip 金字塔、`γ = 1.15`、最大历史权重 `0.90`）。
    #[must_use]
    pub fn standard() -> Self {
        Self {
            history_blend_max: DEFAULT_TAA_HISTORY_BLEND_MAX,
            variance_clip_gamma: DEFAULT_TAA_VARIANCE_CLIP_GAMMA,
            reactive_strength: 1.0,
            jitter_period: TaaJitterPeriod::Period16,
            history_mip_levels: DEFAULT_TAA_HISTORY_MIP_LEVELS,
            clamp_max_luma: DEFAULT_TAA_CLAMP_MAX_LUMA,
            resolve_pass_name: "taa_resolve".to_owned(),
            mip_gen_pass_prefix: "history_color_mip_gen".to_owned(),
            history_canvas_name: "curr_taa_hdr".to_owned(),
            side_effect: false,
            capture_output: true,
        }
    }

    /// Fail-Fast 校验全部标量参数与命名约束。
    pub fn validate(&self) -> RenderResult<()> {
        if !self.history_blend_max.is_finite() || !(0.0..=0.98).contains(&self.history_blend_max) {
            return Err(RenderError::InvalidInput(format!(
                "taa history_blend_max ({}) must be finite and within [0.0, 0.98]",
                self.history_blend_max
            )));
        }
        if !self.variance_clip_gamma.is_finite()
            || !(MIN_TAA_VARIANCE_CLIP_GAMMA..=MAX_TAA_VARIANCE_CLIP_GAMMA)
                .contains(&self.variance_clip_gamma)
        {
            return Err(RenderError::InvalidInput(format!(
                "taa variance_clip_gamma ({}) must be finite and within [{MIN_TAA_VARIANCE_CLIP_GAMMA}, {MAX_TAA_VARIANCE_CLIP_GAMMA}]",
                self.variance_clip_gamma
            )));
        }
        if !self.reactive_strength.is_finite() || !(0.0..=1.0).contains(&self.reactive_strength) {
            return Err(RenderError::InvalidInput(format!(
                "taa reactive_strength ({}) must be finite and within [0.0, 1.0]",
                self.reactive_strength
            )));
        }
        if self.history_mip_levels == 0 || self.history_mip_levels > MAX_TAA_HISTORY_MIP_LEVELS {
            return Err(RenderError::InvalidInput(format!(
                "taa history_mip_levels ({}) must be within 1..={MAX_TAA_HISTORY_MIP_LEVELS}",
                self.history_mip_levels
            )));
        }
        if !self.clamp_max_luma.is_finite() || self.clamp_max_luma < 1.0 {
            return Err(RenderError::InvalidInput(format!(
                "taa clamp_max_luma ({}) must be finite and >= 1.0",
                self.clamp_max_luma
            )));
        }
        if self.resolve_pass_name.is_empty()
            || self.mip_gen_pass_prefix.is_empty()
            || self.history_canvas_name.is_empty()
        {
            return Err(RenderError::InvalidInput(
                "taa pass and canvas names must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// [`TaaPart::attach`] 挂载后向调用方策略返回的输出句柄集合。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaaOutputs {
    /// 解析后的全分辨率线性 HDR 输出画布（即 `curr_taa_hdr` Mip 0，可直接送入 `BloomTonemapPart`）。
    pub resolved_hdr_canvas: CanvasId,
    /// 供下一帧 SSR 消费的历史颜色 Mip 金字塔画布链（索引 `0` 为全分辨率 `resolved_hdr_canvas`，
    /// 后续 `1..effective_mip_levels` 为逐级半分辨率 `CanvasLifetime::History` 画布）。
    pub history_mip_canvases: Vec<CanvasId>,
    /// 本帧实际生成的历史颜色 Mip 总层数（含 Mip 0）。
    pub effective_mip_levels: u32,
    /// 按执行顺序注入的 Pass 名称列表（`taa_resolve` + `history_color_mip_gen_mip1..`）。
    pub pass_names: Vec<String>,
    /// 本次挂载注册的全部 PSO 句柄。
    pub pipelines: Vec<ShaderPipelineHandle>,
    /// 本帧是否有效消费了历史缓冲（`false` 表示首帧或已触发失效直通）。
    pub history_valid: bool,
    /// 本帧是否挂载并消费了 `ReactiveMask`（`R8Unorm`）。
    pub uses_reactive_mask: bool,
}

/// 可插拔画风中立线性 HDR 空间 TAA 时序抗锯齿与历史颜色 Mip 金字塔零件。
#[derive(Debug, Clone)]
pub struct TaaPart {
    config: TaaPassConfig,
}

impl TaaPart {
    /// 校验配置并创建 TAA 零件实例。
    pub fn new(config: TaaPassConfig) -> RenderResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// 返回当前配置的只读引用。
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &TaaPassConfig {
        &self.config
    }

    /// 运行时更新配置（Fail-Fast 校验，失败时保持原状态不变）。
    pub fn set_config(&mut self, config: TaaPassConfig) -> RenderResult<()> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// 向调用方 [`StrategyFramePlan`] 注入线性 HDR `TAAResolve` 与 `HistoryColorMipGen`（5–6 级 Mip 链）。
    ///
    /// - `curr_hdr_canvas`：当前帧抖动渲染的线性 HDR 场景颜色画布（Opaque/SSR/HeightFog/Translucent 之后，需含 `SAMPLED`）；
    /// - `motion_vectors_canvas`：[`MotionVectorsPart`](crate::passes::MotionVectorsPart) 输出的 `Rg16Float` 速度图；
    /// - `reactive_mask_canvas`：可选全分辨率 `R8Unorm` `ReactiveMask`（半透明/Toon 描边写入防拖影）；
    /// - `frame_params`：本帧历史有效标志（[`TaaFrameParams`]）；
    /// - `viewport_width` / `viewport_height`：当前视口像素尺寸（必须非零）。
    #[expect(
        clippy::too_many_arguments,
        reason = "Pass explicit input canvases and viewport dimensions to avoid implicit defaults"
    )]
    pub fn attach(
        &self,
        plan: &mut StrategyFramePlan,
        curr_hdr_canvas: CanvasId,
        motion_vectors_canvas: CanvasId,
        reactive_mask_canvas: Option<CanvasId>,
        frame_params: TaaFrameParams,
        viewport_width: u32,
        viewport_height: u32,
    ) -> RenderResult<TaaOutputs> {
        if viewport_width == 0 || viewport_height == 0 {
            return Err(RenderError::InvalidInput(format!(
                "taa viewport dimensions must be non-zero, got {viewport_width}x{viewport_height}"
            )));
        }
        let curr_hdr_desc = plan
            .canvases
            .get(curr_hdr_canvas.raw() as usize)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "taa curr_hdr_canvas {} out of bounds",
                    curr_hdr_canvas.raw()
                ))
            })?;
        if curr_hdr_desc.format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "taa curr_hdr_canvas format {:?} must be a color format",
                curr_hdr_desc.format
            )));
        }
        let mv_desc = plan
            .canvases
            .get(motion_vectors_canvas.raw() as usize)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!(
                    "taa motion_vectors_canvas {} out of bounds",
                    motion_vectors_canvas.raw()
                ))
            })?;
        if mv_desc.format.is_depth_stencil() {
            return Err(RenderError::InvalidInput(format!(
                "taa motion_vectors_canvas format {:?} must be a color format",
                mv_desc.format
            )));
        }
        if let Some(reactive_id) = reactive_mask_canvas {
            let reactive_desc = plan
                .canvases
                .get(reactive_id.raw() as usize)
                .ok_or_else(|| {
                    RenderError::InvalidInput(format!(
                        "taa reactive_mask_canvas {} out of bounds",
                        reactive_id.raw()
                    ))
                })?;
            if reactive_desc.format.is_depth_stencil() {
                return Err(RenderError::InvalidInput(format!(
                    "taa reactive_mask_canvas format {:?} must be a color format",
                    reactive_desc.format
                )));
            }
        }

        // 1. 注册跨帧 Ping-Pong 历史 HDR 画布（Mip 0 = `curr_taa_hdr`）。
        let history_hdr_canvas = plan.add_canvas(CanvasDesc {
            name: self.config.history_canvas_name.clone(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });

        let uses_reactive_mask = reactive_mask_canvas.is_some();
        let resolve_push_size = core::mem::size_of::<TaaResolvePushConstants>() as u32;
        let resolve_pso = plan.add_pipeline(build_fullscreen_hdr_pipeline(
            if uses_reactive_mask {
                TAA_RESOLVE_REACTIVE_FRAG_SPV
            } else {
                TAA_RESOLVE_FRAG_SPV
            },
            if uses_reactive_mask {
                "pluggable_taa_resolve_reactive.frag"
            } else {
                "pluggable_taa_resolve.frag"
            },
            resolve_push_size,
            if uses_reactive_mask {
                quad_sampled_bindings()
            } else {
                triple_sampled_bindings()
            },
        ));

        let history_valid = frame_params.is_history_valid();
        let effective_history_flags = if history_valid {
            CAMERA_HISTORY_VALID
        } else {
            0
        };
        let resolve_pc = TaaResolvePushConstants {
            inv_screen_size: [
                1.0 / (viewport_width as f32),
                1.0 / (viewport_height as f32),
            ],
            history_blend_max: self.config.history_blend_max,
            variance_clip_gamma: self.config.variance_clip_gamma,
            history_flags: effective_history_flags,
            reactive_strength: self.config.reactive_strength,
            clamp_max_luma: self.config.clamp_max_luma,
            _pad: 0.0,
        };

        let mut resolve_accesses = Vec::with_capacity(if uses_reactive_mask { 5 } else { 4 });
        resolve_accesses.push(PassResourceBinding {
            canvas: curr_hdr_canvas,
            access: PassResourceAccess::SampledRead,
        });
        resolve_accesses.push(PassResourceBinding {
            canvas: history_hdr_canvas,
            access: PassResourceAccess::HistoryPreviousRead,
        });
        resolve_accesses.push(PassResourceBinding {
            canvas: motion_vectors_canvas,
            access: PassResourceAccess::SampledRead,
        });
        if let Some(reactive_id) = reactive_mask_canvas {
            resolve_accesses.push(PassResourceBinding {
                canvas: reactive_id,
                access: PassResourceAccess::SampledRead,
            });
        }
        resolve_accesses.push(PassResourceBinding {
            canvas: history_hdr_canvas,
            access: PassResourceAccess::ColorAttachmentWrite,
        });

        let mip_extents = compute_history_mip_extents(
            viewport_width,
            viewport_height,
            self.config.history_mip_levels,
        );
        let effective_mip_levels = mip_extents.len() as u32;
        let has_mip_passes = mip_extents.len() > 1;

        plan.add_pass(PassDesc {
            name: self.config.resolve_pass_name.clone(),
            kind: PassKind::Graphics,
            accesses: resolve_accesses,
            color_attachments: vec![ColorAttachmentDesc {
                canvas: history_hdr_canvas,
                load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store_op: StoreOp::Store,
                resolve_target: None,
            }],
            depth_stencil_attachment: None,
            side_effect: self.config.side_effect && !has_mip_passes,
            capture_output: self.config.capture_output,
            commands: vec![PassCommand::Draw(DrawCommand {
                pipeline: resolve_pso,
                push_constants: bytemuck::bytes_of(&resolve_pc).to_vec(),
                primitive: DrawPrimitive::FullscreenTriangle,
            })],
        });

        let mut pass_names = Vec::with_capacity(mip_extents.len());
        pass_names.push(self.config.resolve_pass_name.clone());
        let mut history_mip_canvases = Vec::with_capacity(mip_extents.len());
        history_mip_canvases.push(history_hdr_canvas);
        let mut pipelines = vec![resolve_pso];

        // 2. 注入 `HistoryColorMipGen`（4-tap Karis 加权 HDR 降采样金字塔，供下一帧 SSR 消费）。
        if has_mip_passes {
            let mip_push_size = core::mem::size_of::<HistoryMipGenPushConstants>() as u32;
            let mip_pso = plan.add_pipeline(build_fullscreen_hdr_pipeline(
                HISTORY_COLOR_MIP_GEN_FRAG_SPV,
                "pluggable_history_color_mip_gen.frag",
                mip_push_size,
                single_sampled_bindings(),
            ));
            pipelines.push(mip_pso);

            let last_mip_index = mip_extents.len() - 1;
            for mip_idx in 1..mip_extents.len() {
                let (src_w, src_h) = mip_extents[mip_idx - 1];
                let (dst_w, dst_h) = mip_extents[mip_idx];
                let src_canvas = history_mip_canvases[mip_idx - 1];

                let dst_canvas = plan.add_canvas(CanvasDesc {
                    name: format!("{}_mip{mip_idx}", self.config.history_canvas_name),
                    format: CanvasFormat::Rgba16Float,
                    dimension: CanvasDimension::D2,
                    extent: CanvasExtent::Absolute {
                        width: dst_w,
                        height: dst_h,
                    },
                    msaa_samples: 1,
                    mip_levels: 1,
                    lifetime: CanvasLifetime::History,
                    usage: CanvasUsage::COLOR_ATTACHMENT
                        | CanvasUsage::SAMPLED
                        | CanvasUsage::TRANSFER_SRC,
                });
                let pass_name = format!("{}_mip{mip_idx}", self.config.mip_gen_pass_prefix);
                let mip_pc = HistoryMipGenPushConstants {
                    src_texel_size: [1.0 / (src_w as f32), 1.0 / (src_h as f32)],
                    clamp_max_luma: self.config.clamp_max_luma,
                    _pad: 0.0,
                };
                plan.add_pass(PassDesc {
                    name: pass_name.clone(),
                    kind: PassKind::Graphics,
                    accesses: vec![
                        PassResourceBinding {
                            canvas: src_canvas,
                            access: PassResourceAccess::SampledRead,
                        },
                        PassResourceBinding {
                            canvas: dst_canvas,
                            access: PassResourceAccess::ColorAttachmentWrite,
                        },
                    ],
                    color_attachments: vec![ColorAttachmentDesc {
                        canvas: dst_canvas,
                        load_op: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                        store_op: StoreOp::Store,
                        resolve_target: None,
                    }],
                    depth_stencil_attachment: None,
                    side_effect: self.config.side_effect && mip_idx == last_mip_index,
                    capture_output: self.config.capture_output,
                    commands: vec![PassCommand::Draw(DrawCommand {
                        pipeline: mip_pso,
                        push_constants: bytemuck::bytes_of(&mip_pc).to_vec(),
                        primitive: DrawPrimitive::FullscreenTriangle,
                    })],
                });
                pass_names.push(pass_name);
                history_mip_canvases.push(dst_canvas);
            }
        }

        Ok(TaaOutputs {
            resolved_hdr_canvas: history_hdr_canvas,
            history_mip_canvases,
            effective_mip_levels,
            pass_names,
            pipelines,
            history_valid,
            uses_reactive_mask,
        })
    }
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

fn triple_sampled_bindings() -> Vec<ShaderBindingDesc> {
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
            kind: ShaderBindingKind::SampledImage,
            count: 1,
            stage_mask: 0b010,
        },
        ShaderBindingDesc {
            set: 0,
            binding: 3,
            kind: ShaderBindingKind::Sampler,
            count: 1,
            stage_mask: 0b010,
        },
    ]
}

fn quad_sampled_bindings() -> Vec<ShaderBindingDesc> {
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
            kind: ShaderBindingKind::SampledImage,
            count: 1,
            stage_mask: 0b010,
        },
        ShaderBindingDesc {
            set: 0,
            binding: 3,
            kind: ShaderBindingKind::SampledImage,
            count: 1,
            stage_mask: 0b010,
        },
        ShaderBindingDesc {
            set: 0,
            binding: 4,
            kind: ShaderBindingKind::Sampler,
            count: 1,
            stage_mask: 0b010,
        },
    ]
}

fn build_fullscreen_hdr_pipeline(
    frag_spv: &[u32],
    frag_label: &str,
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
        color_formats: vec![CanvasFormat::Rgba16Float],
        depth_stencil_format: None,
        msaa_samples: 1,
        push_constant_size,
    })
}

#[cfg(test)]
mod tests {
    use glam::Vec3;
    use glam::Vec4;
    use unbound_3d_render::{
        CAMERA_HISTORY_VALID, CameraUniform, CanvasDesc, CanvasDimension, CanvasExtent,
        CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage, HistoryResetReason,
        PassResourceAccess, StrategyFramePlan, look_at_rh_glam, perspective_rh_zo_reverse_z_glam,
    };

    use super::{
        DEFAULT_TAA_HISTORY_MIP_LEVELS, MAX_TAA_HISTORY_MIP_LEVELS, TaaFrameParams,
        TaaJitterPeriod, TaaPart, TaaPassConfig, TaaTemporalState, apply_ndc_jitter,
        compute_history_mip_extents, halton_jitter_ndc, halton_jitter_pixels,
        halton_radical_inverse,
    };

    fn make_base_plan() -> (StrategyFramePlan, CanvasId, CanvasId, CanvasId) {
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
        let curr_hdr = plan.add_canvas(CanvasDesc {
            name: "scene_hdr".to_owned(),
            format: CanvasFormat::Rgba16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let mv = plan.add_canvas(CanvasDesc {
            name: "motion_vectors".to_owned(),
            format: CanvasFormat::Rg16Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        let reactive = plan.add_canvas(CanvasDesc {
            name: "reactive_mask".to_owned(),
            format: CanvasFormat::R8Unorm,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::COLOR_ATTACHMENT | CanvasUsage::SAMPLED | CanvasUsage::TRANSFER_SRC,
        });
        (plan, curr_hdr, mv, reactive)
    }

    #[test]
    fn halton_sequence_is_deterministic_periodic_and_within_half_pixel() {
        assert!((halton_radical_inverse(1, 2) - 0.5).abs() < 1e-6);
        assert!((halton_radical_inverse(2, 2) - 0.25).abs() < 1e-6);
        assert!((halton_radical_inverse(3, 2) - 0.75).abs() < 1e-6);
        assert!((halton_radical_inverse(1, 3) - (1.0 / 3.0)).abs() < 1e-6);
        assert!((halton_radical_inverse(2, 3) - (2.0 / 3.0)).abs() < 1e-6);

        for period in [TaaJitterPeriod::Period8, TaaJitterPeriod::Period16] {
            let n = u64::from(period.len());
            for f in 0..n {
                let px = halton_jitter_pixels(f, period);
                assert!(px[0] >= -0.5 && px[0] < 0.5);
                assert!(px[1] >= -0.5 && px[1] < 0.5);
                assert_eq!(px, halton_jitter_pixels(f + n, period));

                let ndc = halton_jitter_ndc(f, 128, 64, period);
                assert!((ndc[0] - (2.0 * px[0] / 128.0)).abs() < 1e-6);
                assert!((ndc[1] - (-2.0 * px[1] / 64.0)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn apply_ndc_jitter_offsets_clip_xy_by_exact_ndc_amount() {
        let view = look_at_rh_glam(Vec3::new(0.0, 1.5, 4.0), Vec3::ZERO, Vec3::Y);
        let proj = perspective_rh_zo_reverse_z_glam(1.0, 16.0 / 9.0, 0.1, 100.0);
        let unjittered = (proj * view).to_cols_array_2d();
        let jitter = halton_jitter_ndc(3, 640, 360, TaaJitterPeriod::Period16);
        let jittered = apply_ndc_jitter(unjittered, jitter);

        let world = Vec4::new(0.5, -0.25, -1.0, 1.0);
        let clip_u = glam::Mat4::from_cols_array_2d(&unjittered) * world;
        let clip_j = glam::Mat4::from_cols_array_2d(&jittered) * world;
        let ndc_u = [
            clip_u.x / clip_u.w,
            clip_u.y / clip_u.w,
            clip_u.z / clip_u.w,
        ];
        let ndc_j = [
            clip_j.x / clip_j.w,
            clip_j.y / clip_j.w,
            clip_j.z / clip_j.w,
        ];

        assert!((ndc_j[0] - (ndc_u[0] + jitter[0])).abs() < 1e-6);
        assert!((ndc_j[1] - (ndc_u[1] + jitter[1])).abs() < 1e-6);
        assert!((ndc_j[2] - ndc_u[2]).abs() < 1e-6);
    }

    #[test]
    fn temporal_state_tracks_first_frame_resize_and_camera_cut() {
        let view = look_at_rh_glam(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
        let proj = perspective_rh_zo_reverse_z_glam(1.0, 1.0, 0.1, 100.0);
        let vp = (proj * view).to_cols_array_2d();

        let mut state = TaaTemporalState::new(TaaJitterPeriod::Period8);
        let f0 = state.begin_frame(vp, 64, 64, true);
        assert!(!f0.is_history_valid());
        assert_eq!(f0.reset_reason, HistoryResetReason::FIRST_FRAME);
        assert!(f0.prev_view_proj.is_none());

        let f1 = state.begin_frame(vp, 64, 64, true);
        assert!(f1.is_history_valid());
        assert_eq!(f1.history_flags, CAMERA_HISTORY_VALID);
        assert_eq!(f1.prev_view_proj, Some(vp));

        let mut uniform = CameraUniform::default();
        f1.apply_to_camera_uniform(&mut uniform);
        assert!(uniform.is_history_valid());
        assert_eq!(uniform.unjittered_view_proj, vp);
        assert_eq!(uniform.prev_view_proj, vp);
        assert_eq!(
            uniform.motion_vector_for_world_pos([0.2, 0.3, 0.0], None),
            [0.0, 0.0]
        );

        state.invalidate_history(HistoryResetReason::CAMERA_CUT);
        let f2 = state.begin_frame(vp, 64, 64, true);
        assert!(!f2.is_history_valid());
        assert_eq!(f2.reset_reason, HistoryResetReason::CAMERA_CUT);
        assert!(f2.prev_view_proj.is_none());

        let f3 = state.begin_frame(vp, 64, 64, true);
        assert!(f3.is_history_valid());

        let f4 = state.begin_frame(vp, 128, 64, true);
        assert!(!f4.is_history_valid());
        assert!(f4.reset_reason.contains(HistoryResetReason::RESIZE));
    }

    #[test]
    fn taa_part_attaches_resolve_and_history_mip_chain_cleanly() {
        let (mut plan, curr_hdr, mv, reactive) = make_base_plan();
        let part = TaaPart::new(TaaPassConfig::standard()).expect("valid config");
        let out = part
            .attach(
                &mut plan,
                curr_hdr,
                mv,
                Some(reactive),
                TaaFrameParams::valid(),
                128,
                128,
            )
            .expect("attach taa");
        plan.validate().expect("plan validates cleanly");

        assert_eq!(out.effective_mip_levels, DEFAULT_TAA_HISTORY_MIP_LEVELS);
        assert_eq!(out.history_mip_canvases.len(), 5);
        assert_eq!(out.pass_names.len(), 5);
        assert!(out.history_valid);
        assert!(out.uses_reactive_mask);
        assert_eq!(out.pipelines.len(), 2);

        let resolve_pass = &plan.passes[0];
        assert_eq!(resolve_pass.name, "taa_resolve");
        assert!(resolve_pass.accesses.iter().any(|b| {
            b.canvas == out.resolved_hdr_canvas
                && b.access == PassResourceAccess::HistoryPreviousRead
        }));
        assert!(resolve_pass.accesses.iter().any(|b| {
            b.canvas == out.resolved_hdr_canvas
                && b.access == PassResourceAccess::ColorAttachmentWrite
        }));
        for &mip_id in &out.history_mip_canvases {
            assert_eq!(
                plan.canvases[mip_id.raw() as usize].lifetime,
                CanvasLifetime::History
            );
        }
    }

    #[test]
    fn config_validation_rejects_invalid_gamma_and_mip_levels() {
        let mut bad_gamma = TaaPassConfig::standard();
        bad_gamma.variance_clip_gamma = 1.5;
        assert!(TaaPart::new(bad_gamma).is_err());

        let mut bad_mips = TaaPassConfig::standard();
        bad_mips.history_mip_levels = MAX_TAA_HISTORY_MIP_LEVELS + 1;
        assert!(TaaPart::new(bad_mips).is_err());

        let tiny = compute_history_mip_extents(4, 4, 6);
        assert_eq!(tiny, vec![(4, 4), (2, 2), (1, 1)]);
    }
}
