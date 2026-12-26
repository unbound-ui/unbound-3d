//! 画布（Render Target / History Buffer）、Pass 描述符与灵活绘制/计算原语契约。
//!
//! 全部类型均为画风中立的纯数据描述，严禁泄漏裸 `ash::vk::*` 句柄或 PBR 专属字段，
//! 用于对接 `RenderGraph` 执行器（瞬态画布与跨帧 History、Graphics/Compute 混排）与灵活绘制原语。

use core::fmt;
use core::ops::{BitAnd, BitOr, BitOrAssign};

use serde::{Deserialize, Serialize};
use unbound_3d_core::{AlphaMode, MaterialHandle, RenderLayerMask};

use crate::batching::RenderPassBucket;
use crate::contract::bindless::BindlessBufferHandle;
use crate::contract::shader_pipeline::ShaderPipelineHandle;
use crate::error::{RenderError, RenderResult};
use crate::instancing::MeshId;

/// 帧内画布引用句柄（由 `StrategyFramePlan` 分配，供 `RenderGraph` 编译映射）。
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CanvasId(pub u32);

impl Default for CanvasId {
    /// 默认返回 [`Self::INVALID`]，避免未赋值句柄静默引用槽位 0。
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl CanvasId {
    /// 无效/哨兵画布句柄（`u32::MAX`）。
    pub const INVALID: Self = Self(u32::MAX);

    /// 从原始 `u32` 编号构造画布句柄。
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    /// 返回底层 `u32` 编号。
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// 判断当前句柄是否为有效画布句柄（不等于 [`Self::INVALID`]）。
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != Self::INVALID.0
    }
}

impl fmt::Display for CanvasId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_valid() {
            write!(f, "CanvasId({})", self.0)
        } else {
            f.write_str("CanvasId(INVALID)")
        }
    }
}

/// 画风中立的画布像素格式枚举（不暴露 `vk::Format`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanvasFormat {
    /// 8-bit 线性 UNORM RGBA（宿主 `SrgbEncodedUnorm8` 合成输出目标常用）。
    Rgba8Unorm,
    /// 8-bit sRGB 编码 RGBA。
    Rgba8Srgb,
    /// 8-bit 线性 UNORM BGRA。
    Bgra8Unorm,
    /// 8-bit sRGB 编码 BGRA。
    Bgra8Srgb,
    /// 16-bit 浮点 HDR RGBA。
    Rgba16Float,
    /// 32-bit 浮点高精度 RGBA。
    Rgba32Float,
    /// 16-bit 单通道浮点。
    R16Float,
    /// 32-bit 单通道浮点。
    R32Float,
    /// 16-bit 双通道浮点（常用于法线编码或运动矢量）。
    Rg16Float,
    /// 32-bit 双通道浮点。
    Rg32Float,
    /// 8-bit 单通道 UNORM（常用于遮罩图或 AO）。
    R8Unorm,
    /// 32-bit 单通道无符号整数（常用于可见性缓冲或对象 ID 图）。
    R32Uint,
    /// 32-bit 浮点纯深度。
    D32Float,
    /// 24-bit 深度 + 8-bit 硬件模板缓冲。
    D24UnormS8Uint,
    /// 32-bit 浮点深度 + 8-bit 硬件模板缓冲。
    D32FloatS8Uint,
}

impl CanvasFormat {
    /// 判断该格式是否包含深度分量。
    #[inline]
    #[must_use]
    pub const fn has_depth(self) -> bool {
        matches!(
            self,
            Self::D32Float | Self::D24UnormS8Uint | Self::D32FloatS8Uint
        )
    }

    /// 判断该格式是否包含 8 位硬件 Stencil 分量。
    #[inline]
    #[must_use]
    pub const fn has_stencil(self) -> bool {
        matches!(self, Self::D24UnormS8Uint | Self::D32FloatS8Uint)
    }

    /// 判断该格式是否属于深度或深度模板格式。
    #[inline]
    #[must_use]
    pub const fn is_depth_stencil(self) -> bool {
        self.has_depth() || self.has_stencil()
    }

    /// 判断该格式是否为 sRGB 硬件编码格式。
    #[inline]
    #[must_use]
    pub const fn is_srgb(self) -> bool {
        matches!(self, Self::Rgba8Srgb | Self::Bgra8Srgb)
    }
}

/// 画布维度类型（支持 2D、2D 数组、3D 体纹理、Cubemap 与 Cubemap 数组）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CanvasDimension {
    /// 标准 2D 画布（默认）。
    #[default]
    D2,
    /// 2D 纹理数组（如级联阴影 CSM）。
    D2Array {
        /// 数组层数（必须 `>= 1`）。
        layers: u32,
    },
    /// 3D 体纹理（如体积雾或 SDF 场）。
    D3 {
        /// 深度切片数（必须 `>= 1`）。
        depth: u32,
    },
    /// 6 面立方体贴图（Cubemap）。
    Cube,
    /// 立方体贴图数组（预留用于多探针 IBL / 点光源阴影，总数组层数 = `layers * 6`）。
    CubeArray {
        /// 立方体数量（必须 `>= 1`）。
        layers: u32,
    },
}

/// 画布尺寸策略（以整数千分比避免浮点哈希不确定性）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CanvasExtent {
    /// 固定像素尺寸（如 1024x1024 阴影贴图）。
    Absolute {
        /// 宽度（像素）。
        width: u32,
        /// 高度（像素）。
        height: u32,
    },
    /// 相对视口尺寸的千分比缩放（`1000` 表示 `1.0x`，`500` 表示 `0.5x`）。
    ViewportRelative {
        /// 水平缩放千分比（必须 `>= 1`）。
        scale_x_milli: u32,
        /// 垂直缩放千分比（必须 `>= 1`）。
        scale_y_milli: u32,
    },
}

impl Default for CanvasExtent {
    fn default() -> Self {
        Self::FULL_VIEWPORT
    }
}

impl CanvasExtent {
    /// 与视口 1:1 匹配的相对尺寸常量。
    pub const FULL_VIEWPORT: Self = Self::ViewportRelative {
        scale_x_milli: 1000,
        scale_y_milli: 1000,
    };

    /// 与视口半分辨率匹配的相对尺寸常量。
    pub const HALF_VIEWPORT: Self = Self::ViewportRelative {
        scale_x_milli: 500,
        scale_y_milli: 500,
    };

    /// 根据当前视口像素尺寸确定性解析实际 `(width, height)`（至少为 `(1, 1)`）。
    #[must_use]
    pub const fn resolve(self, viewport_width: u32, viewport_height: u32) -> (u32, u32) {
        match self {
            Self::Absolute { width, height } => {
                let w = if width == 0 { 1 } else { width };
                let h = if height == 0 { 1 } else { height };
                (w, h)
            }
            Self::ViewportRelative {
                scale_x_milli,
                scale_y_milli,
            } => {
                let vw = if viewport_width == 0 {
                    1
                } else {
                    viewport_width as u64
                };
                let vh = if viewport_height == 0 {
                    1
                } else {
                    viewport_height as u64
                };
                let sx = if scale_x_milli == 0 {
                    1
                } else {
                    scale_x_milli as u64
                };
                let sy = if scale_y_milli == 0 {
                    1
                } else {
                    scale_y_milli as u64
                };
                let w = (vw.saturating_mul(sx) + 500) / 1000;
                let h = (vh.saturating_mul(sy) + 500) / 1000;
                let clamped_w = if w == 0 {
                    1
                } else if w > u32::MAX as u64 {
                    u32::MAX
                } else {
                    w as u32
                };
                let clamped_h = if h == 0 {
                    1
                } else if h > u32::MAX as u64 {
                    u32::MAX
                } else {
                    h as u32
                };
                (clamped_w, clamped_h)
            }
        }
    }
}

/// 画布生命周期策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CanvasLifetime {
    /// 单帧瞬态资源，允许 `RenderGraph` 执行器进行瞬态显存别名复用。
    #[default]
    Transient,
    /// 跨帧持久化 History Buffer（如 TAA、SSR、运动历史或流体模拟）。
    History,
}

/// 画布用途位掩码。
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanvasUsage(pub u32);

impl CanvasUsage {
    /// 空用途掩码。
    pub const EMPTY: Self = Self(0);
    /// 用作颜色渲染附件。
    pub const COLOR_ATTACHMENT: Self = Self(1 << 0);
    /// 用作深度/模板渲染附件。
    pub const DEPTH_STENCIL_ATTACHMENT: Self = Self(1 << 1);
    /// 用作着色器只读采样纹理。
    pub const SAMPLED: Self = Self(1 << 2);
    /// 用作 Compute Storage Image 读写目标。
    pub const STORAGE: Self = Self(1 << 3);
    /// 用作传输拷贝源（如中间 Pass 离屏抓帧导出）。
    pub const TRANSFER_SRC: Self = Self(1 << 4);
    /// 用作传输拷贝目标。
    pub const TRANSFER_DST: Self = Self(1 << 5);

    /// 返回底层用途位掩码。
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// 判断是否为空用途。
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// 判断是否完整包含 `other` 的全部用途位。
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// 判断是否与 `other` 存在交集。
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for CanvasUsage {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for CanvasUsage {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// 跨帧时序历史（`History`）失效原因位标志，用于避免首帧或切镜时采样清黑缓冲引发黑闪。
#[repr(transparent)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HistoryResetReason(pub u32);

impl HistoryResetReason {
    /// 无失效原因（历史有效）。
    pub const NONE: Self = Self(0);
    /// 首帧尚未积累任何有效历史。
    pub const FIRST_FRAME: Self = Self(1 << 0);
    /// 视口或画布分辨率变化导致历史重建。
    pub const RESIZE: Self = Self(1 << 1);
    /// 相机瞬间切镜/跳变，上一帧重投影不再连续。
    pub const CAMERA_CUT: Self = Self(1 << 2);
    /// 环境贴图/IBL 或全局光照条件发生突变。
    pub const ENV_CHANGE: Self = Self(1 << 3);
    /// 外部调用方或策略主动触发手动重置。
    pub const MANUAL_RESET: Self = Self(1 << 4);

    /// 返回底层位掩码。
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// 判断是否未置位任何失效原因。
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// 判断是否完整包含 `other` 的全部标志位。
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// 判断是否与 `other` 存在任意重合标志位。
    #[inline]
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for HistoryResetReason {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for HistoryResetReason {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for HistoryResetReason {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Serde 反序列化向后兼容默认值：未显式提供 `mip_levels` 时默认为 `1`。
const fn default_canvas_mip_levels() -> u32 {
    1
}

/// 计算指定二维像素尺寸对应的完整 Mip 金字塔层数（`floor(log2(max(W, H))) + 1`，至少为 `1`）。
#[inline]
#[must_use]
pub const fn full_mip_chain_levels(width: u32, height: u32) -> u32 {
    let max_dim = if width > height { width } else { height };
    let clamped = if max_dim == 0 { 1 } else { max_dim };
    32 - clamped.leading_zeros()
}

/// 单张画布（Render Target / History Buffer）描述符。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanvasDesc {
    /// 逻辑名称（在同帧计划内唯一且不可为空）。
    pub name: String,
    /// 画布像素格式。
    pub format: CanvasFormat,
    /// 画布维度类型。
    pub dimension: CanvasDimension,
    /// 画布尺寸策略。
    pub extent: CanvasExtent,
    /// Mipmap 层数（默认 `1`；`0` 表示自动解析完整金字塔 `floor(log2(max(W, H))) + 1`）。
    #[serde(default = "default_canvas_mip_levels")]
    pub mip_levels: u32,
    /// MSAA 采样数（合法值：`1` / `2` / `4` / `8`）。
    pub msaa_samples: u8,
    /// 生命周期（单帧瞬态或跨帧 History）。
    pub lifetime: CanvasLifetime,
    /// 用途位掩码。
    pub usage: CanvasUsage,
}

impl CanvasDesc {
    /// 按已解析的画布像素宽高计算实际物理 Mip 层数（`mip_levels == 0` 时展开为完整金字塔）。
    #[inline]
    #[must_use]
    pub const fn resolve_mip_levels(&self, width: u32, height: u32) -> u32 {
        let full = full_mip_chain_levels(width, height);
        if self.mip_levels == 0 || self.mip_levels > full {
            full
        } else {
            self.mip_levels
        }
    }

    /// 校验画布描述符的纯 CPU 合法性。
    pub fn validate(&self) -> RenderResult<()> {
        if self.name.is_empty() {
            return Err(RenderError::InvalidInput(
                "canvas name must not be empty".to_owned(),
            ));
        }
        if !matches!(self.msaa_samples, 1 | 2 | 4 | 8) {
            return Err(RenderError::InvalidInput(format!(
                "canvas '{}' has invalid msaa_samples {}",
                self.name, self.msaa_samples
            )));
        }
        if self.msaa_samples > 1 && self.mip_levels != 1 {
            return Err(RenderError::InvalidInput(format!(
                "multisampled canvas '{}' (msaa_samples={}) must use mip_levels=1, got {}",
                self.name, self.msaa_samples, self.mip_levels
            )));
        }
        if self.usage.is_empty() {
            return Err(RenderError::InvalidInput(format!(
                "canvas '{}' must declare at least one usage flag",
                self.name
            )));
        }
        match self.dimension {
            CanvasDimension::D2Array { layers: 0 } => {
                return Err(RenderError::InvalidInput(format!(
                    "canvas '{}' D2Array layers must be >= 1",
                    self.name
                )));
            }
            CanvasDimension::D3 { depth: 0 } => {
                return Err(RenderError::InvalidInput(format!(
                    "canvas '{}' D3 depth must be >= 1",
                    self.name
                )));
            }
            CanvasDimension::CubeArray { layers: 0 } => {
                return Err(RenderError::InvalidInput(format!(
                    "canvas '{}' CubeArray layers must be >= 1",
                    self.name
                )));
            }
            CanvasDimension::D2
            | CanvasDimension::D2Array { .. }
            | CanvasDimension::D3 { .. }
            | CanvasDimension::Cube
            | CanvasDimension::CubeArray { .. } => {}
        }
        if self.format.is_depth_stencil() && self.usage.contains(CanvasUsage::COLOR_ATTACHMENT) {
            return Err(RenderError::InvalidInput(format!(
                "depth/stencil canvas '{}' cannot declare COLOR_ATTACHMENT usage",
                self.name
            )));
        }
        if !self.format.is_depth_stencil()
            && self.usage.contains(CanvasUsage::DEPTH_STENCIL_ATTACHMENT)
        {
            return Err(RenderError::InvalidInput(format!(
                "color canvas '{}' cannot declare DEPTH_STENCIL_ATTACHMENT usage",
                self.name
            )));
        }
        Ok(())
    }
}

/// Pass 执行类型（一等公民 Graphics 与 Compute）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassKind {
    /// 图形光栅化 Pass。
    Graphics,
    /// 通用计算 Pass。
    Compute,
}

/// 渲染附件加载操作。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LoadOp<T> {
    /// 保留附件既有内容。
    Load,
    /// 以指定值清空附件。
    Clear(T),
    /// 忽略原内容（允许驱动优化丢弃）。
    DontCare,
}

/// 渲染附件存储操作。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StoreOp {
    /// 写回显存供后续 Pass 或宿主读取（默认）。
    #[default]
    Store,
    /// 不写回显存（常用于无需保留的瞬态深度缓冲）。
    DontCare,
}

/// Pass 对画布资源的声明式访问意图（供 `RenderGraph` 自动推导 `Synchronization2` 屏障）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassResourceAccess {
    /// 只读贴图采样（Graphics 或 Compute 阶段）。
    SampledRead,
    /// 颜色附件写入（MRT）。
    ColorAttachmentWrite,
    /// 深度/模板附件只读。
    DepthStencilRead,
    /// 深度/模板附件写入。
    DepthStencilWrite,
    /// Compute Storage Image 只读。
    StorageRead,
    /// Compute Storage Image 只写。
    StorageWrite,
    /// Compute Storage Image 读写。
    StorageReadWrite,
    /// 读取跨帧 `History` 画布上一帧内容。
    HistoryPreviousRead,
    /// 传输拷贝源只读。
    TransferSrc,
    /// 传输拷贝目标写入。
    TransferDst,
}

impl PassResourceAccess {
    /// 判断该访问意图是否包含写入语义。
    #[inline]
    #[must_use]
    pub const fn is_write(self) -> bool {
        matches!(
            self,
            Self::ColorAttachmentWrite
                | Self::DepthStencilWrite
                | Self::StorageWrite
                | Self::StorageReadWrite
                | Self::TransferDst
        )
    }
}

/// Pass 内单条画布资源访问绑定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PassResourceBinding {
    /// 目标画布句柄。
    pub canvas: CanvasId,
    /// 访问语义。
    pub access: PassResourceAccess,
}

impl PassResourceBinding {
    /// Construct a resource binding targeting a canvas with the specified access intent.
    #[inline]
    #[must_use]
    pub const fn new(canvas: CanvasId, access: PassResourceAccess) -> Self {
        Self { canvas, access }
    }
}

/// Compute the pixel extent `(width, height)` of a specific mip level in a 2D mip pyramid.
#[inline]
#[must_use]
pub const fn mip_level_extent(base_width: u32, base_height: u32, mip_level: u32) -> (u32, u32) {
    let shift = if mip_level >= 31 { 31 } else { mip_level };
    let sw = base_width >> shift;
    let sh = base_height >> shift;
    let w = if sw > 1 { sw } else { 1 };
    let h = if sh > 1 { sh } else { 1 };
    (w, h)
}

/// Graphics Pass 单个颜色附件描述符。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ColorAttachmentDesc {
    /// 颜色目标画布句柄。
    pub canvas: CanvasId,
    /// 附件加载操作（清屏颜色为线性 RGBA）。
    pub load_op: LoadOp<[f32; 4]>,
    /// 附件存储操作。
    pub store_op: StoreOp,
    /// 可选 MSAA Resolve 目标画布句柄。
    pub resolve_target: Option<CanvasId>,
}

/// Graphics Pass 深度/模板附件描述符。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DepthStencilAttachmentDesc {
    /// 深度/模板画布句柄。
    pub canvas: CanvasId,
    /// 深度分量加载操作（Reverse-Z 通常为 `LoadOp::Clear(0.0)`）。
    pub depth_load_op: LoadOp<f32>,
    /// 深度分量存储操作。
    pub depth_store_op: StoreOp,
    /// 8 位硬件 Stencil 分量加载操作。
    pub stencil_load_op: LoadOp<u8>,
    /// 8 位硬件 Stencil 分量存储操作。
    pub stencil_store_op: StoreOp,
    /// 是否以只读模式绑定深度/模板附件。
    pub read_only: bool,
}

/// Pass 内单条执行指令（覆盖 Graphics 绘制与 Compute 调度）。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PassCommand {
    /// Graphics 绘制指令。
    Draw(DrawCommand),
    /// Compute 调度指令。
    DispatchCompute(DispatchComputeCommand),
}

/// Graphics 绘制指令。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DrawCommand {
    /// 绑定的 Graphics `ShaderPipeline` 句柄。
    pub pipeline: ShaderPipelineHandle,
    /// 透传给着色器的原始 Push Constant 字节。
    pub push_constants: Vec<u8>,
    /// 灵活绘制原语。
    pub primitive: DrawPrimitive,
}

/// 可筛选实例绘制原语的确定性排序模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DrawSortMode {
    /// 状态/合批优先（按 `mesh_id`、`effective_material`、队列键与 `instance_id` 聚类，最小化绑定切换）。
    #[default]
    BatchCoherent,
    /// 从近到远深度优先（配合 [`crate::batching::DrawSortKey`] 提升不透明 / AlphaTest Early-Z 裁剪率）。
    FrontToBack,
    /// 从远到近深度优先（配合 [`crate::batching::DrawSortKey`] 严格保证半透明混合画家算法顺序）。
    BackToFront,
}

/// 声明式实例绘制原语的透明模式过滤条件（与 [`AlphaMode`] 及 [`RenderPassBucket`] 一一对应）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AlphaModeFilter {
    /// 仅保留不透明实例（[`AlphaMode::Opaque`] / [`RenderPassBucket::Opaque`]）。
    Opaque,
    /// 仅保留 Alpha 裁剪实例（[`AlphaMode::Mask`] / [`RenderPassBucket::AlphaTest`]）。
    Mask,
    /// 仅保留半透明混合实例（[`AlphaMode::Blend`] / [`RenderPassBucket::Transparent`]）。
    Blend,
    /// 保留不透明与 Alpha 裁剪实例（常用于 Depth-Normal Prepass 与 CSM 阴影投射 Pass）。
    OpaqueOrMask,
}

impl AlphaModeFilter {
    /// 由核心材质 [`AlphaMode`] 映射至对应的单类别过滤枚举。
    #[inline]
    #[must_use]
    pub const fn from_alpha_mode(mode: AlphaMode) -> Self {
        match mode {
            AlphaMode::Opaque => Self::Opaque,
            AlphaMode::Mask { .. } => Self::Mask,
            AlphaMode::Blend => Self::Blend,
        }
    }

    /// 由三队列渲染排序桶 [`RenderPassBucket`] 映射至对应的单类别过滤枚举。
    #[inline]
    #[must_use]
    pub const fn from_pass_bucket(bucket: RenderPassBucket) -> Self {
        match bucket {
            RenderPassBucket::Opaque => Self::Opaque,
            RenderPassBucket::AlphaTest => Self::Mask,
            RenderPassBucket::Transparent => Self::Blend,
        }
    }

    /// 判断给定 [`AlphaMode`] 是否满足当前过滤条件。
    #[inline]
    #[must_use]
    pub const fn matches_alpha_mode(self, mode: AlphaMode) -> bool {
        self.matches_category(Self::from_alpha_mode(mode))
    }

    /// 判断给定 [`RenderPassBucket`] 是否满足当前过滤条件。
    #[inline]
    #[must_use]
    pub const fn matches_pass_bucket(self, bucket: RenderPassBucket) -> bool {
        self.matches_category(Self::from_pass_bucket(bucket))
    }

    /// 判断实例的透明模式类别是否满足当前过滤条件。
    #[inline]
    #[must_use]
    pub const fn matches_category(self, instance_category: Self) -> bool {
        match self {
            Self::Opaque => matches!(instance_category, Self::Opaque),
            Self::Mask => matches!(instance_category, Self::Mask),
            Self::Blend => matches!(instance_category, Self::Blend),
            Self::OpaqueOrMask => {
                matches!(
                    instance_category,
                    Self::Opaque | Self::Mask | Self::OpaqueOrMask
                )
            }
        }
    }
}

/// 画风中立的灵活绘制原语枚举。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrawPrimitive {
    /// 按 64 位 [`RenderLayerMask`] 筛选可渲染实例并批量绘制（向后兼容默认状态优先合批）。
    FilteredInstances {
        /// Pass 过滤掩码（仅保留 `instance.mask & layer_mask != 0` 的实例）。
        layer_mask: RenderLayerMask,
        /// 可选通用材质覆盖句柄（`None` 表示沿用实例自身材质句柄）。
        material_override: Option<MaterialHandle>,
    },
    /// 按 64 位 [`RenderLayerMask`]、阴影投射开关、[`AlphaModeFilter`]、可选三队列 [`RenderPassBucket`]
    /// 与 [`DrawSortMode`] 确定性筛选、排序并批量绘制。
    FilteredSortedInstances {
        /// Pass 过滤掩码（仅保留 `instance.mask & layer_mask != 0` 的实例）。
        layer_mask: RenderLayerMask,
        /// 可选通用材质覆盖句柄（`None` 表示沿用实例自身材质句柄）。
        material_override: Option<MaterialHandle>,
        /// 可选三队列渲染桶过滤（`None` 表示保留全部桶，`Some(bucket)` 仅保留匹配桶）。
        #[serde(default)]
        pass_bucket: Option<RenderPassBucket>,
        /// 确定性绘制排序模式（默认 [`DrawSortMode::BatchCoherent`]）。
        #[serde(default)]
        sort_mode: DrawSortMode,
        /// 是否仅保留投射阴影（`cast_shadow == true`）的实例（默认 `false`）。
        #[serde(default)]
        cast_shadow_only: bool,
        /// 可选透明模式过滤条件（`None` 表示保留全部透明模式）。
        #[serde(default)]
        alpha_filter: Option<AlphaModeFilter>,
    },
    /// 无顶点缓冲全屏三角形（由顶点着色器按 `VertexIndex` 生成，常用于后处理与合成）。
    FullscreenTriangle,
    /// Vertex Pulling：不绑定传统顶点缓冲，由着色器直接从 Bindless SSBO 拉取顶点。
    VertexPulling {
        /// 顶点数。
        vertex_count: u32,
        /// 实例数。
        instance_count: u32,
        /// 顶点数据所在的 Bindless SSBO 句柄。
        buffer: BindlessBufferHandle,
    },
    /// 显式实例化绘制。
    Instanced {
        /// 目标网格标识。
        mesh_id: MeshId,
        /// 实例数据所在的 Bindless SSBO 句柄。
        instance_buffer: BindlessBufferHandle,
        /// 绘制实例数。
        instance_count: u32,
        /// 起始实例偏移。
        first_instance: u32,
    },
    /// GPU 驱动间接绘制（Indirect Draw）。
    Indirect {
        /// 目标网格标识。
        mesh_id: MeshId,
        /// 间接参数所在的 Bindless SSBO 句柄。
        indirect_buffer: BindlessBufferHandle,
        /// 缓冲起始字节偏移。
        offset_bytes: u64,
        /// 间接绘制次数。
        draw_count: u32,
        /// 每次绘制指令的字节步长。
        stride_bytes: u32,
    },
}

impl DrawPrimitive {
    /// 构造带三队列桶过滤与排序模式的 [`DrawPrimitive::FilteredSortedInstances`]。
    #[inline]
    #[must_use]
    pub const fn filtered_sorted_instances(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        pass_bucket: Option<RenderPassBucket>,
        sort_mode: DrawSortMode,
    ) -> Self {
        Self::FilteredSortedInstances {
            layer_mask,
            material_override,
            pass_bucket,
            sort_mode,
            cast_shadow_only: false,
            alpha_filter: None,
        }
    }

    /// 构造带 `cast_shadow_only` 与 `alpha_filter` 联合过滤条件的声明式实例绘制原语（状态合批优先）。
    #[inline]
    #[must_use]
    pub const fn filtered_instances_with_filters(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        cast_shadow_only: bool,
        alpha_filter: Option<AlphaModeFilter>,
    ) -> Self {
        Self::FilteredSortedInstances {
            layer_mask,
            material_override,
            pass_bucket: None,
            sort_mode: DrawSortMode::BatchCoherent,
            cast_shadow_only,
            alpha_filter,
        }
    }

    /// 构造完整可控的声明式过滤与排序绘制原语（联合 `RenderLayerMask` + `cast_shadow_only` + `alpha_filter` + `pass_bucket` + `sort_mode`）。
    #[inline]
    #[must_use]
    pub const fn filtered_sorted_instances_with_filters(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        pass_bucket: Option<RenderPassBucket>,
        sort_mode: DrawSortMode,
        cast_shadow_only: bool,
        alpha_filter: Option<AlphaModeFilter>,
    ) -> Self {
        Self::FilteredSortedInstances {
            layer_mask,
            material_override,
            pass_bucket,
            sort_mode,
            cast_shadow_only,
            alpha_filter,
        }
    }

    /// 构造阴影投射专用过滤绘制原语（`cast_shadow_only = true`）。
    #[inline]
    #[must_use]
    pub const fn shadow_caster_instances(
        layer_mask: RenderLayerMask,
        material_override: Option<MaterialHandle>,
        alpha_filter: Option<AlphaModeFilter>,
    ) -> Self {
        Self::filtered_instances_with_filters(layer_mask, material_override, true, alpha_filter)
    }
}

/// Compute 调度指令。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DispatchComputeCommand {
    /// 绑定的 Compute `ShaderPipeline` 句柄。
    pub pipeline: ShaderPipelineHandle,
    /// 透传给计算着色器的原始 Push Constant 字节。
    pub push_constants: Vec<u8>,
    /// 调度工作组数量 `[x, y, z]`。
    pub group_count: [u32; 3],
}

/// 单个渲染或计算 Pass 描述符。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassDesc {
    /// Pass 唯一名称（不可为空）。
    pub name: String,
    /// Pass 执行类型（Graphics / Compute）。
    pub kind: PassKind,
    /// 声明式资源访问列表。
    pub accesses: Vec<PassResourceBinding>,
    /// Graphics Pass MRT 颜色附件列表（Compute Pass 必须为空）。
    pub color_attachments: Vec<ColorAttachmentDesc>,
    /// Graphics Pass 深度/模板附件（Compute Pass 必须为 `None`）。
    pub depth_stencil_attachment: Option<DepthStencilAttachmentDesc>,
    /// 是否具有外部副作用（为 `true` 时不会被死 Pass 裁剪）。
    pub side_effect: bool,
    /// 是否允许作为中间 Pass 离屏抓帧捕获目标。
    pub capture_output: bool,
    /// 本 Pass 内录制的绘制或计算调度指令列表。
    pub commands: Vec<PassCommand>,
}

#[cfg(test)]
mod tests {
    use super::{
        CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime,
        CanvasUsage, PassResourceAccess,
    };

    #[test]
    fn canvas_extent_resolves_deterministically_and_clamps_to_at_least_one() {
        assert_eq!(CanvasExtent::FULL_VIEWPORT.resolve(1280, 720), (1280, 720));
        assert_eq!(CanvasExtent::HALF_VIEWPORT.resolve(1280, 720), (640, 360));
        assert_eq!(CanvasExtent::HALF_VIEWPORT.resolve(1, 1), (1, 1));
        assert_eq!(
            CanvasExtent::Absolute {
                width: 0,
                height: 512,
            }
            .resolve(1280, 720),
            (1, 512)
        );
    }

    #[test]
    fn canvas_desc_validation_catches_format_usage_and_dimension_mismatches() {
        let valid_depth = CanvasDesc {
            name: "gbuffer_depth_stencil".to_owned(),
            format: CanvasFormat::D32FloatS8Uint,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::FULL_VIEWPORT,
            mip_levels: 1,
            msaa_samples: 1,
            lifetime: CanvasLifetime::Transient,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        };
        assert!(valid_depth.validate().is_ok());
        assert!(valid_depth.format.has_depth());
        assert!(valid_depth.format.has_stencil());
        assert!(!valid_depth.format.is_srgb());

        let mut bad_usage = valid_depth.clone();
        bad_usage.usage = CanvasUsage::COLOR_ATTACHMENT;
        assert!(bad_usage.validate().is_err());

        let mut bad_msaa = valid_depth.clone();
        bad_msaa.msaa_samples = 3;
        assert!(bad_msaa.validate().is_err());

        let mut bad_msaa_mip = valid_depth.clone();
        bad_msaa_mip.msaa_samples = 4;
        bad_msaa_mip.mip_levels = 0;
        assert!(bad_msaa_mip.validate().is_err());

        let mut bad_layers = valid_depth.clone();
        bad_layers.dimension = CanvasDimension::D2Array { layers: 0 };
        assert!(bad_layers.validate().is_err());

        let mut bad_cube_array = valid_depth.clone();
        bad_cube_array.dimension = CanvasDimension::CubeArray { layers: 0 };
        assert!(bad_cube_array.validate().is_err());

        let mut ok_cube_array = valid_depth;
        ok_cube_array.dimension = CanvasDimension::CubeArray { layers: 2 };
        assert!(ok_cube_array.validate().is_ok());

        // Mipmap 完整金字塔计算与旧版 serde JSON 向后兼容（缺省 mip_levels 自动补 1）。
        assert_eq!(super::full_mip_chain_levels(256, 128), 9);
        assert_eq!(super::full_mip_chain_levels(1, 1), 1);
        assert_eq!(super::full_mip_chain_levels(64, 64), 7);
        let legacy_json = r#"{
            "name": "legacy_hdr",
            "format": "Rgba16Float",
            "dimension": "D2",
            "extent": {"Absolute": {"width": 64, "height": 64}},
            "msaa_samples": 1,
            "lifetime": "Transient",
            "usage": 5
        }"#;
        let decoded: CanvasDesc =
            serde_json::from_str(legacy_json).expect("legacy CanvasDesc JSON must deserialize");
        assert_eq!(decoded.mip_levels, 1);
        assert_eq!(decoded.resolve_mip_levels(64, 64), 1);
        let mut auto_mip = decoded;
        auto_mip.mip_levels = 0;
        assert_eq!(auto_mip.resolve_mip_levels(64, 32), 7);

        // HistoryResetReason 位标志组合与判定。
        let reason = super::HistoryResetReason::FIRST_FRAME | super::HistoryResetReason::CAMERA_CUT;
        assert!(!reason.is_empty());
        assert!(reason.contains(super::HistoryResetReason::FIRST_FRAME));
        assert!(reason.contains(super::HistoryResetReason::CAMERA_CUT));
        assert!(!reason.contains(super::HistoryResetReason::RESIZE));
        assert!(super::HistoryResetReason::NONE.is_empty());

        assert!(PassResourceAccess::ColorAttachmentWrite.is_write());
        assert!(PassResourceAccess::StorageReadWrite.is_write());
        assert!(!PassResourceAccess::SampledRead.is_write());
        assert!(!PassResourceAccess::HistoryPreviousRead.is_write());

        assert_eq!(CanvasId::default(), CanvasId::INVALID);
        assert!(!CanvasId::INVALID.is_valid());
        assert!(CanvasId::new(0).is_valid());
        assert_eq!(CanvasId::new(2).to_string(), "CanvasId(2)");
        assert_eq!(CanvasId::INVALID.to_string(), "CanvasId(INVALID)");
    }
}
