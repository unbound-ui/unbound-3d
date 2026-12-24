//! 渲染内核统一错误类型定义。

use std::fmt;

use ash::vk;
use unbound_3d_core::GeometryError;

use crate::render_graph::RenderGraphError;

/// `unbound-3d-render` 渲染内核错误枚举。
#[derive(Debug)]
pub enum RenderError {
    /// Vulkan 加载器（`ash::Entry`）初始化失败。
    VulkanLoad(String),
    /// Vulkan API 调用返回非 `SUCCESS` 错误码。
    Vulkan(vk::Result),
    /// 未找到满足 Vulkan 1.3 要求的物理设备或图形队列族。
    NoSuitableDevice(String),
    /// 未找到满足内存属性标志的设备内存类型。
    NoSuitableMemoryType {
        /// Vulkan 内存类型位掩码。
        type_bits: u32,
        /// 期望的内存属性标志。
        properties: vk::MemoryPropertyFlags,
    },
    /// 无效的渲染器参数或输入状态。
    InvalidInput(String),
    /// 几何数据校验失败（来自 `unbound-3d-core`）。
    Geometry(GeometryError),
    /// 单线程 Render Graph 编译或状态转换校验失败。
    RenderGraph(RenderGraphError),
}

impl fmt::Display for RenderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VulkanLoad(msg) => write!(f, "failed to load Vulkan library: {msg}"),
            Self::Vulkan(res) => write!(f, "Vulkan error: {res:?}"),
            Self::NoSuitableDevice(msg) => write!(f, "no suitable Vulkan 1.3 device: {msg}"),
            Self::NoSuitableMemoryType {
                type_bits,
                properties,
            } => write!(
                f,
                "no suitable Vulkan memory type (bits=0x{type_bits:x}, props={properties:?})"
            ),
            Self::InvalidInput(msg) => write!(f, "invalid renderer input: {msg}"),
            Self::Geometry(err) => write!(f, "geometry error: {err}"),
            Self::RenderGraph(err) => write!(f, "render graph error: {err}"),
        }
    }
}

impl std::error::Error for RenderError {}

impl From<vk::Result> for RenderError {
    fn from(value: vk::Result) -> Self {
        Self::Vulkan(value)
    }
}

impl From<GeometryError> for RenderError {
    fn from(value: GeometryError) -> Self {
        Self::Geometry(value)
    }
}

impl From<RenderGraphError> for RenderError {
    fn from(value: RenderGraphError) -> Self {
        Self::RenderGraph(value)
    }
}

/// 渲染内核统一结果别名。
pub type RenderResult<T> = Result<T, RenderError>;
