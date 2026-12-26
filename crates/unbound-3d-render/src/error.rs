use std::fmt;

use ash::vk;
use unbound_3d_core::GeometryError;

use crate::render_graph::RenderGraphError;

#[derive(Debug)]
pub enum RenderError {
    VulkanLoad(String),
    Vulkan(vk::Result),
    NoSuitableDevice(String),
    NoSuitableMemoryType {
        type_bits: u32,
        properties: vk::MemoryPropertyFlags,
    },
    InvalidInput(String),
    Geometry(GeometryError),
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

pub type RenderResult<T> = Result<T, RenderError>;
