//! 画风中立、零裸 Vulkan 句柄泄漏的 `ShaderPipeline`（Graphics / Compute PSO）描述符契约。
//!
//! 运行时仅消费纯 SPIR-V 字节码字序列与反射元数据，支持完整的 Depth、8 位硬件 Stencil、
//! Blend、Cull、FrontFace、MRT 附件格式与可选顶点输入布局（空布局即表示全屏三角形或 Vertex Pulling）。

use core::fmt;
use core::hash::Hash;
use core::ops::{BitAnd, BitOr};

use serde::{Deserialize, Serialize};
use unbound_3d_core::{CullMode, FrontFace};

use crate::contract::pass_desc::CanvasFormat;
use crate::error::{RenderError, RenderResult};

/// 策略内引用的 `ShaderPipeline` 句柄。
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ShaderPipelineHandle(pub u32);

impl Default for ShaderPipelineHandle {
    /// 默认返回 [`Self::INVALID`]，避免未赋值句柄静默引用槽位 0。
    #[inline]
    fn default() -> Self {
        Self::INVALID
    }
}

impl ShaderPipelineHandle {
    /// 无效/哨兵管线句柄（`u32::MAX`）。
    pub const INVALID: Self = Self(u32::MAX);

    /// 从原始 `u32` 编号构造管线句柄。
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

    /// 判断当前句柄是否为有效管线句柄。
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.0 != Self::INVALID.0
    }
}

impl fmt::Display for ShaderPipelineHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_valid() {
            write!(f, "ShaderPipelineHandle({})", self.0)
        } else {
            f.write_str("ShaderPipelineHandle(INVALID)")
        }
    }
}

/// 着色器阶段枚举。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderStage {
    /// 顶点着色器阶段。
    Vertex,
    /// 片元着色器阶段。
    Fragment,
    /// 计算着色器阶段。
    Compute,
}

/// 着色器资源绑定类别（由构建期或热重载 `slangc` 反射导出）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderBindingKind {
    /// 只读采样纹理。
    SampledImage,
    /// 可读写存储纹理（Storage Image）。
    StorageImage,
    /// 独立采样器。
    Sampler,
    /// Uniform 缓冲（UBO）。
    UniformBuffer,
    /// 存储缓冲（SSBO）。
    StorageBuffer,
}

/// 单条着色器资源绑定反射描述符。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShaderBindingDesc {
    /// Descriptor Set 编号。
    pub set: u32,
    /// Set 内 Binding 槽位编号。
    pub binding: u32,
    /// 绑定资源类别。
    pub kind: ShaderBindingKind,
    /// 数组元素数量（`0` 表示未定长 Bindless 数组）。
    pub count: u32,
    /// 可见着色器阶段位掩码（bit 0 = Vertex, bit 1 = Fragment, bit 2 = Compute）。
    pub stage_mask: u32,
}

/// 纯数据 SPIR-V 着色器反射元数据（由 `slangc` 工具链导出，零运行时 C++ 依赖）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShaderReflectionDesc {
    /// Push Constant 字节大小（`0` 表示无 Push Constant）。
    pub push_constant_size: u32,
    /// Compute 阶段局部工作组尺寸（Graphics 阶段为 `[0, 0, 0]`）。
    pub workgroup_size: [u32; 3],
    /// 资源绑定声明列表。
    pub bindings: Vec<ShaderBindingDesc>,
}

/// 纯 SPIR-V 着色器模块描述符。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ShaderModuleDesc {
    /// 着色器阶段。
    pub stage: ShaderStage,
    /// 入口函数名称（如 `"main"` 或 `"vs_main"`）。
    pub entry_point: String,
    /// 32 位小端序 SPIR-V 指令字序列。
    pub spirv_words: Vec<u32>,
    /// 调试与缓存诊断标签（如 `"custom_toon.frag"`）。
    pub source_label: String,
    /// 伴随反射元数据摘要。
    pub reflection: ShaderReflectionDesc,
}

/// 深度/模板比较算子。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CompareOp {
    /// 永不通过。
    Never,
    /// 小于通过。
    Less,
    /// 相等通过。
    Equal,
    /// 小于等于通过。
    LessOrEqual,
    /// 大于通过。
    Greater,
    /// 不等通过。
    NotEqual,
    /// 大于等于通过（Reverse-Z 默认）。
    #[default]
    GreaterOrEqual,
    /// 总是通过。
    Always,
}

/// 硬件模板缓冲（Stencil Buffer）更新操作。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum StencilOp {
    /// 保持原值。
    #[default]
    Keep,
    /// 置零。
    Zero,
    /// 替换为参考值。
    Replace,
    /// 饱和加一。
    IncrementClamp,
    /// 饱和减一。
    DecrementClamp,
    /// 按位取反。
    Invert,
    /// 回绕加一。
    IncrementWrap,
    /// 回绕减一。
    DecrementWrap,
}

/// 单面 8 位硬件模板测试与写入状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilFaceState {
    /// 模板测试失败时的操作。
    pub fail_op: StencilOp,
    /// 模板与深度测试均通过时的操作。
    pub pass_op: StencilOp,
    /// 模板测试通过但深度测试失败时的操作。
    pub depth_fail_op: StencilOp,
    /// 模板比较算子。
    pub compare_op: CompareOp,
    /// 8 位比较掩码。
    pub compare_mask: u8,
    /// 8 位写入掩码。
    pub write_mask: u8,
    /// 8 位模板参考值。
    pub reference: u8,
}

impl Default for StencilFaceState {
    fn default() -> Self {
        Self {
            fail_op: StencilOp::Keep,
            pass_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            compare_op: CompareOp::Always,
            compare_mask: 0xff,
            write_mask: 0xff,
            reference: 0,
        }
    }
}

/// 8 位硬件模板缓冲状态（支持正面与背面独立配置）。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StencilState {
    /// 是否启用模板测试。
    pub enabled: bool,
    /// 正面模板配置。
    pub front: StencilFaceState,
    /// 背面模板配置。
    pub back: StencilFaceState,
}

/// 深度测试与写入状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DepthState {
    /// 是否启用深度测试。
    pub test_enabled: bool,
    /// 是否允许写入深度缓冲。
    pub write_enabled: bool,
    /// 深度比较算子（默认 Reverse-Z `GreaterOrEqual`）。
    pub compare_op: CompareOp,
}

impl Default for DepthState {
    fn default() -> Self {
        Self::REVERSE_Z_READ_WRITE
    }
}

impl DepthState {
    /// 关闭深度测试与深度写入（常用于全屏后处理或叠加层）。
    pub const DISABLED: Self = Self {
        test_enabled: false,
        write_enabled: false,
        compare_op: CompareOp::Always,
    };

    /// Reverse-Z 标准读写深度状态（`GreaterOrEqual`）。
    pub const REVERSE_Z_READ_WRITE: Self = Self {
        test_enabled: true,
        write_enabled: true,
        compare_op: CompareOp::GreaterOrEqual,
    };

    /// Reverse-Z 只读深度状态（常用于半透明或 Prepass 后的着色 Pass）。
    pub const REVERSE_Z_READ_ONLY: Self = Self {
        test_enabled: true,
        write_enabled: false,
        compare_op: CompareOp::GreaterOrEqual,
    };
}

/// 颜色混合因子枚举。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlendFactor {
    /// `0`。
    Zero,
    /// `1`。
    One,
    /// `SrcColor`。
    SrcColor,
    /// `1 - SrcColor`。
    OneMinusSrcColor,
    /// `DstColor`。
    DstColor,
    /// `1 - DstColor`。
    OneMinusDstColor,
    /// `SrcAlpha`。
    SrcAlpha,
    /// `1 - SrcAlpha`。
    OneMinusSrcAlpha,
    /// `DstAlpha`。
    DstAlpha,
    /// `1 - DstAlpha`。
    OneMinusDstAlpha,
}

/// 颜色混合算子枚举。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BlendOp {
    /// 加法混合。
    #[default]
    Add,
    /// 减法混合（`src - dst`）。
    Subtract,
    /// 反向减法混合（`dst - src`）。
    ReverseSubtract,
    /// 逐通道取最小值。
    Min,
    /// 逐通道取最大值。
    Max,
}

/// RGBA 颜色通道写入掩码。
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ColorWriteMask(pub u8);

impl Default for ColorWriteMask {
    fn default() -> Self {
        Self::ALL
    }
}

impl ColorWriteMask {
    /// 不写入任何颜色通道。
    pub const NONE: Self = Self(0);
    /// 写入 R 通道。
    pub const R: Self = Self(1 << 0);
    /// 写入 G 通道。
    pub const G: Self = Self(1 << 1);
    /// 写入 B 通道。
    pub const B: Self = Self(1 << 2);
    /// 写入 A 通道。
    pub const A: Self = Self(1 << 3);
    /// 写入 RGB 三通道。
    pub const RGB: Self = Self(0b0111);
    /// 写入全部 RGBA 通道。
    pub const ALL: Self = Self(0b1111);

    /// 返回底层通道掩码位。
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// 判断是否包含 `other` 中的所有通道。
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl BitOr for ColorWriteMask {
    type Output = Self;

    #[inline]
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for ColorWriteMask {
    type Output = Self;

    #[inline]
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// 单个颜色附件的混合状态描述。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BlendState {
    /// 是否启用颜色混合。
    pub enabled: bool,
    /// 源 RGB 混合因子。
    pub src_color: BlendFactor,
    /// 目标 RGB 混合因子。
    pub dst_color: BlendFactor,
    /// RGB 混合算子。
    pub color_op: BlendOp,
    /// 源 Alpha 混合因子。
    pub src_alpha: BlendFactor,
    /// 目标 Alpha 混合因子。
    pub dst_alpha: BlendFactor,
    /// Alpha 混合算子。
    pub alpha_op: BlendOp,
    /// 颜色通道写入掩码。
    pub write_mask: ColorWriteMask,
}

impl Default for BlendState {
    fn default() -> Self {
        Self::OPAQUE
    }
}

impl BlendState {
    /// 不透明覆写（关闭混合，写入全部 RGBA 通道）。
    pub const OPAQUE: Self = Self {
        enabled: false,
        src_color: BlendFactor::One,
        dst_color: BlendFactor::Zero,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::Zero,
        alpha_op: BlendOp::Add,
        write_mask: ColorWriteMask::ALL,
    };

    /// 标准非预乘 Alpha 混合（`SrcAlpha / OneMinusSrcAlpha`）。
    pub const ALPHA_BLEND: Self = Self {
        enabled: true,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::OneMinusSrcAlpha,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::OneMinusSrcAlpha,
        alpha_op: BlendOp::Add,
        write_mask: ColorWriteMask::ALL,
    };

    /// 加法混合（常用于粒子、发光与 Overdraw 统计）。
    pub const ADDITIVE: Self = Self {
        enabled: true,
        src_color: BlendFactor::SrcAlpha,
        dst_color: BlendFactor::One,
        color_op: BlendOp::Add,
        src_alpha: BlendFactor::One,
        dst_alpha: BlendFactor::One,
        alpha_op: BlendOp::Add,
        write_mask: ColorWriteMask::ALL,
    };
}

/// 图元装配拓扑类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PrimitiveTopology {
    /// 独立三角形列表（默认）。
    #[default]
    TriangleList,
    /// 三角形带。
    TriangleStrip,
    /// 独立线段列表。
    LineList,
    /// 折线段带。
    LineStrip,
    /// 独立点列表。
    PointList,
}

/// 多边形光栅化填充模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PolygonMode {
    /// 实心填充（默认）。
    #[default]
    Fill,
    /// 线框轮廓。
    Line,
    /// 顶点点绘制。
    Point,
}

/// 顶点输入属性格式枚举。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VertexAttributeFormat {
    /// 2 分量 `f32`。
    Float2,
    /// 3 分量 `f32`。
    Float3,
    /// 4 分量 `f32`。
    Float4,
    /// 4 分量归一化无符号 8 位整数。
    Unorm8x4,
    /// 单分量 `u32`。
    Uint1,
    /// 4 分量 `u32`。
    Uint4,
}

/// 单个顶点属性输入描述。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexAttributeDesc {
    /// 着色器输入 location 编号。
    pub location: u32,
    /// 所属顶点缓冲 binding 编号。
    pub binding: u32,
    /// 属性在结构体内的字节偏移。
    pub offset: u32,
    /// 属性数据格式。
    pub format: VertexAttributeFormat,
}

/// 单个顶点缓冲绑定描述。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexBindingDesc {
    /// 顶点缓冲 binding 编号。
    pub binding: u32,
    /// 单个元素步长（字节）。
    pub stride: u32,
    /// 是否按实例步进（`false` 为逐顶点，`true` 为逐实例）。
    pub per_instance: bool,
}

/// 顶点输入布局描述（留空时用于无顶点全屏三角形或 Vertex Pulling）。
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VertexInputLayout {
    /// 顶点缓冲绑定列表。
    pub bindings: Vec<VertexBindingDesc>,
    /// 顶点属性描述列表。
    pub attributes: Vec<VertexAttributeDesc>,
}

/// Graphics `ShaderPipeline` 完整状态与附件契约描述。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GraphicsPipelineDesc {
    /// 顶点着色器模块。
    pub vertex_shader: ShaderModuleDesc,
    /// 可选片元着色器模块（纯深度/阴影 Pass 可为 `None`）。
    pub fragment_shader: Option<ShaderModuleDesc>,
    /// 顶点输入布局（为空表示无顶点缓冲绘制或 Vertex Pulling）。
    pub vertex_layout: VertexInputLayout,
    /// 图元拓扑。
    pub topology: PrimitiveTopology,
    /// 多边形光栅化模式。
    pub polygon_mode: PolygonMode,
    /// 面剔除模式。
    pub cull_mode: CullMode,
    /// 正面绕序约定。
    pub front_face: FrontFace,
    /// 深度测试与写入配置。
    pub depth_state: DepthState,
    /// 8 位硬件模板测试与写入配置。
    pub stencil_state: StencilState,
    /// 各 MRT 颜色附件的混合状态列表（与 `color_formats` 一一对应）。
    pub blend_states: Vec<BlendState>,
    /// MRT 颜色附件像素格式列表。
    pub color_formats: Vec<CanvasFormat>,
    /// 可选深度/模板附件像素格式。
    pub depth_stencil_format: Option<CanvasFormat>,
    /// MSAA 采样数（合法值：`1` / `2` / `4` / `8`）。
    pub msaa_samples: u8,
    /// Push Constant 总字节大小。
    pub push_constant_size: u32,
}

/// Compute `ShaderPipeline` 描述。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ComputePipelineDesc {
    /// 计算着色器模块。
    pub compute_shader: ShaderModuleDesc,
    /// 局部工作组尺寸 `[x, y, z]`。
    pub workgroup_size: [u32; 3],
    /// Push Constant 总字节大小。
    pub push_constant_size: u32,
}

/// 单个 Pass 内编译后的 `ShaderPipeline` 描述符（区分 Graphics 与 Compute PSO）。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderPipelineDesc {
    /// 图形渲染管线（Graphics PSO）。
    Graphics(Box<GraphicsPipelineDesc>),
    /// 计算管线（Compute PSO）。
    Compute(ComputePipelineDesc),
}

/// 跨进程与跨线程确定性的 PSO 缓存键（64 位 FNV-1a 哈希）。
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ShaderPipelineCacheKey(pub u64);

impl ShaderPipelineCacheKey {
    /// 返回底层 `u64` 哈希值。
    #[inline]
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// 固定种子 64 位 FNV-1a 确定性哈希器，避免 `RandomState` 导致跨进程键漂移。
struct DeterministicHasher(u64);

impl DeterministicHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    const fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    const fn finish(&self) -> u64 {
        self.0
    }
}

impl core::hash::Hasher for DeterministicHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn finish(&self) -> u64 {
        Self::finish(self)
    }
}

impl ShaderPipelineDesc {
    /// 构造 Graphics `ShaderPipeline` 描述符。
    #[must_use]
    pub fn graphics(desc: GraphicsPipelineDesc) -> Self {
        Self::Graphics(Box::new(desc))
    }

    /// 构造 Compute `ShaderPipeline` 描述符。
    #[must_use]
    pub fn compute(desc: ComputePipelineDesc) -> Self {
        Self::Compute(desc)
    }

    /// 校验 `ShaderPipeline` 描述符的纯 CPU 合法性（阶段匹配、MRT 混合列表长度、MSAA 采样数、附件格式类别）。
    pub fn validate(&self) -> RenderResult<()> {
        match self {
            Self::Graphics(desc) => {
                if desc.vertex_shader.stage != ShaderStage::Vertex {
                    return Err(RenderError::InvalidInput(
                        "graphics pipeline vertex_shader must have Vertex stage".to_owned(),
                    ));
                }
                if let Some(frag) = &desc.fragment_shader
                    && frag.stage != ShaderStage::Fragment
                {
                    return Err(RenderError::InvalidInput(
                        "graphics pipeline fragment_shader must have Fragment stage".to_owned(),
                    ));
                }
                if desc.blend_states.len() != desc.color_formats.len() {
                    return Err(RenderError::InvalidInput(format!(
                        "graphics pipeline blend_states length ({}) must match color_formats length ({})",
                        desc.blend_states.len(),
                        desc.color_formats.len()
                    )));
                }
                if !matches!(desc.msaa_samples, 1 | 2 | 4 | 8) {
                    return Err(RenderError::InvalidInput(format!(
                        "graphics pipeline has invalid msaa_samples {}",
                        desc.msaa_samples
                    )));
                }
                for format in &desc.color_formats {
                    if format.is_depth_stencil() {
                        return Err(RenderError::InvalidInput(
                            "graphics pipeline color_formats must not contain depth/stencil format"
                                .to_owned(),
                        ));
                    }
                }
                if let Some(ds_format) = desc.depth_stencil_format
                    && !ds_format.is_depth_stencil()
                {
                    return Err(RenderError::InvalidInput(
                        "graphics pipeline depth_stencil_format must be a depth/stencil format"
                            .to_owned(),
                    ));
                }
                Ok(())
            }
            Self::Compute(desc) => {
                if desc.compute_shader.stage != ShaderStage::Compute {
                    return Err(RenderError::InvalidInput(
                        "compute pipeline compute_shader must have Compute stage".to_owned(),
                    ));
                }
                if desc.workgroup_size.contains(&0) {
                    return Err(RenderError::InvalidInput(
                        "compute pipeline workgroup_size dimensions must all be >= 1".to_owned(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// 返回该管线声明的 Push Constant 总字节大小。
    #[inline]
    #[must_use]
    pub const fn push_constant_size(&self) -> u32 {
        match self {
            Self::Graphics(desc) => desc.push_constant_size,
            Self::Compute(desc) => desc.push_constant_size,
        }
    }

    /// 计算跨进程、跨线程完全一致的确定性 PSO 缓存键。
    #[must_use]
    pub fn cache_key(&self) -> ShaderPipelineCacheKey {
        let mut hasher = DeterministicHasher::new();
        self.hash(&mut hasher);
        ShaderPipelineCacheKey(hasher.finish())
    }
}

#[cfg(test)]
mod tests {
    use unbound_3d_core::{CullMode, FrontFace};

    use super::{
        BlendState, ColorWriteMask, CompareOp, ComputePipelineDesc, DepthState,
        GraphicsPipelineDesc, PolygonMode, PrimitiveTopology, ShaderBindingDesc, ShaderBindingKind,
        ShaderModuleDesc, ShaderPipelineDesc, ShaderPipelineHandle, ShaderReflectionDesc,
        ShaderStage, StencilFaceState, StencilOp, StencilState, VertexInputLayout,
    };
    use crate::contract::pass_desc::CanvasFormat;

    fn sample_graphics_pipeline(stencil_ref: u8) -> ShaderPipelineDesc {
        ShaderPipelineDesc::graphics(GraphicsPipelineDesc {
            vertex_shader: ShaderModuleDesc {
                stage: ShaderStage::Vertex,
                entry_point: "vs_main".to_owned(),
                spirv_words: vec![0x0723_0203, 0x0001_0500, 0x0000_0000],
                source_label: "stylized_outline.vert".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: 16,
                    workgroup_size: [0, 0, 0],
                    bindings: vec![ShaderBindingDesc {
                        set: 0,
                        binding: 0,
                        kind: ShaderBindingKind::StorageBuffer,
                        count: 0,
                        stage_mask: 0b011,
                    }],
                },
            },
            fragment_shader: Some(ShaderModuleDesc {
                stage: ShaderStage::Fragment,
                entry_point: "fs_main".to_owned(),
                spirv_words: vec![0x0723_0203, 0x0001_0500, 0x0000_0001],
                source_label: "stylized_outline.frag".to_owned(),
                reflection: ShaderReflectionDesc::default(),
            }),
            vertex_layout: VertexInputLayout::default(),
            topology: PrimitiveTopology::TriangleList,
            polygon_mode: PolygonMode::Fill,
            cull_mode: CullMode::Front,
            front_face: FrontFace::CounterClockwise,
            depth_state: DepthState::REVERSE_Z_READ_WRITE,
            stencil_state: StencilState {
                enabled: true,
                front: StencilFaceState {
                    fail_op: StencilOp::Keep,
                    pass_op: StencilOp::Replace,
                    depth_fail_op: StencilOp::Keep,
                    compare_op: CompareOp::NotEqual,
                    compare_mask: 0xff,
                    write_mask: 0xff,
                    reference: stencil_ref,
                },
                back: StencilFaceState::default(),
            },
            blend_states: vec![BlendState::ALPHA_BLEND],
            color_formats: vec![CanvasFormat::Rgba16Float],
            depth_stencil_format: Some(CanvasFormat::D32FloatS8Uint),
            msaa_samples: 1,
            push_constant_size: 16,
        })
    }

    #[test]
    fn pipeline_cache_key_is_deterministic_and_sensitive_to_state_changes() {
        let a = sample_graphics_pipeline(1);
        let b = sample_graphics_pipeline(1);
        let c = sample_graphics_pipeline(2);

        assert_eq!(a, b);
        assert_eq!(a.cache_key(), b.cache_key());
        assert_ne!(a.cache_key(), c.cache_key());

        let compute = ShaderPipelineDesc::Compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "cs_main".to_owned(),
                spirv_words: vec![0x0723_0203, 0x0001_0500, 0x0000_0002],
                source_label: "particles.comp".to_owned(),
                reflection: ShaderReflectionDesc {
                    push_constant_size: 32,
                    workgroup_size: [64, 1, 1],
                    bindings: Vec::new(),
                },
            },
            workgroup_size: [64, 1, 1],
            push_constant_size: 32,
        });
        assert_ne!(a.cache_key(), compute.cache_key());
        assert_eq!(compute.cache_key(), compute.cache_key());

        let json = serde_json::to_string(&a).expect("serialize pipeline desc");
        let decoded: ShaderPipelineDesc =
            serde_json::from_str(&json).expect("deserialize pipeline desc");
        assert_eq!(decoded, a);
        assert_eq!(decoded.cache_key(), a.cache_key());
    }

    #[test]
    fn handle_and_color_write_mask_helpers_behave_as_documented() {
        assert_eq!(
            ShaderPipelineHandle::default(),
            ShaderPipelineHandle::INVALID
        );
        assert!(!ShaderPipelineHandle::INVALID.is_valid());
        assert!(ShaderPipelineHandle::new(0).is_valid());
        assert_eq!(
            ShaderPipelineHandle::new(5).to_string(),
            "ShaderPipelineHandle(5)"
        );
        assert_eq!(
            ShaderPipelineHandle::INVALID.to_string(),
            "ShaderPipelineHandle(INVALID)"
        );

        let rgb = ColorWriteMask::R | ColorWriteMask::G | ColorWriteMask::B;
        assert_eq!(rgb, ColorWriteMask::RGB);
        assert!(ColorWriteMask::ALL.contains(rgb));
        assert_eq!(rgb & ColorWriteMask::A, ColorWriteMask::NONE);
        assert_eq!(ColorWriteMask::ALL.bits(), 0b1111);
    }

    #[test]
    fn pipeline_validation_rejects_mismatched_blend_states_formats_and_stages() {
        let valid = sample_graphics_pipeline(1);
        assert!(valid.validate().is_ok());
        assert_eq!(valid.push_constant_size(), 16);

        let mut bad_blend = sample_graphics_pipeline(1);
        if let ShaderPipelineDesc::Graphics(ref mut g) = bad_blend {
            g.blend_states.clear();
        }
        assert!(bad_blend.validate().is_err());

        let mut bad_color_fmt = sample_graphics_pipeline(1);
        if let ShaderPipelineDesc::Graphics(ref mut g) = bad_color_fmt {
            g.color_formats = vec![CanvasFormat::D32Float];
        }
        assert!(bad_color_fmt.validate().is_err());

        let mut bad_ds_fmt = sample_graphics_pipeline(1);
        if let ShaderPipelineDesc::Graphics(ref mut g) = bad_ds_fmt {
            g.depth_stencil_format = Some(CanvasFormat::Rgba8Unorm);
        }
        assert!(bad_ds_fmt.validate().is_err());

        let bad_compute = ShaderPipelineDesc::compute(ComputePipelineDesc {
            compute_shader: ShaderModuleDesc {
                stage: ShaderStage::Compute,
                entry_point: "cs_main".to_owned(),
                spirv_words: vec![0x0723_0203],
                source_label: "bad.comp".to_owned(),
                reflection: ShaderReflectionDesc::default(),
            },
            workgroup_size: [8, 0, 1],
            push_constant_size: 0,
        });
        assert!(bad_compute.validate().is_err());
    }
}
