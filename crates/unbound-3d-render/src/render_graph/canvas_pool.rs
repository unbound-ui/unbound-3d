//! `RenderGraph` 画布显存池：管理任意格式/维度瞬态画布（含显存别名复用）与跨帧双缓冲 `History` 画布。
//!
//! 本模块负责：
//! - 将画风中立的 [`CanvasDesc`]（含 MRT、`Depth+Stencil`、`D2Array`、`D3`、`Cube`）映射为物理 Vulkan 1.3 图像；
//! - 按编译期别名槽位复用不相交生命周期的瞬态物理画布，降低峰值显存占用；
//! - 为 `CanvasLifetime::History` 画布维护双缓冲 Ping-Pong 物理槽位与跨帧语义状态追踪，
//!   并在首帧或视口尺寸变更重建后执行确定性清零，杜绝读取未初始化历史数据。

use std::collections::BTreeMap;

use ash::vk;

use crate::contract::pass_desc::{
    CanvasDesc, CanvasDimension, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    HistoryResetReason,
};
use crate::error::{RenderError, RenderResult};
use crate::render_graph::ResourceState;
use crate::vk_helpers::{DeviceContext, ImageBarrierDesc, cmd_transition_image};

/// 编译期解析后的单张逻辑画布规格（已解析具体像素尺寸、Mip 层数与子资源维度）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanvasResourceSpec {
    /// 所属 `StrategyFramePlan` 中的画布句柄。
    pub canvas_id: CanvasId,
    /// 原始画风中立画布描述符。
    pub desc: CanvasDesc,
    /// 已解析的三维像素尺寸 `(width, height, depth)`（均 `>= 1`）。
    pub resolved_extent: (u32, u32, u32),
    /// 已解析的物理 Mipmap 层数（`>= 1`；当 `desc.mip_levels == 0` 时展开为完整金字塔）。
    pub mip_levels: u32,
    /// 图像数组层数（`D2` / `D3` 为 `1`，`Cube` 为 `6`，`D2Array` 为 `layers`，`CubeArray` 为 `layers * 6`）。
    pub array_layers: u32,
    /// 对应的 Vulkan 子资源方面掩码。
    pub aspect: vk::ImageAspectFlags,
    /// 是否属于跨帧 `History` 生命周期画布。
    pub is_history: bool,
    /// 是否代表该 `History` 画布的上一帧只读视图（`<name>@prev`）。
    pub is_history_prev: bool,
}

impl CanvasResourceSpec {
    /// 根据画布描述符与当前视口像素尺寸确定性构建解析规格。
    #[must_use]
    pub fn from_desc(
        canvas_id: CanvasId,
        desc: CanvasDesc,
        viewport_width: u32,
        viewport_height: u32,
        is_history_prev: bool,
    ) -> Self {
        let (width, height) = desc.extent.resolve(viewport_width, viewport_height);
        let (depth, array_layers) = match desc.dimension {
            CanvasDimension::D2 => (1, 1),
            CanvasDimension::D2Array { layers } => (1, layers.max(1)),
            CanvasDimension::D3 { depth } => (depth.max(1), 1),
            CanvasDimension::Cube => (1, 6),
            CanvasDimension::CubeArray { layers } => (1, layers.max(1).saturating_mul(6)),
        };
        let mip_levels = desc.resolve_mip_levels(width, height);
        let aspect = canvas_format_aspect(desc.format);
        let is_history = desc.lifetime == CanvasLifetime::History;
        Self {
            canvas_id,
            desc,
            resolved_extent: (width, height, depth),
            mip_levels,
            array_layers,
            aspect,
            is_history,
            is_history_prev,
        }
    }

    /// 返回用于瞬态显存别名槽位兼容判定的物理键（忽略逻辑名称与用途差异）。
    #[must_use]
    pub fn alias_compatibility_key(&self) -> TransientSlotKey {
        TransientSlotKey {
            format: self.desc.format,
            dimension: self.desc.dimension,
            extent: self.resolved_extent,
            mip_levels: self.mip_levels,
            array_layers: self.array_layers,
            msaa_samples: self.desc.msaa_samples,
        }
    }
}

/// 瞬态画布物理槽位兼容键。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransientSlotKey {
    /// 画布像素格式。
    pub format: CanvasFormat,
    /// 画布维度类型。
    pub dimension: CanvasDimension,
    /// 已解析的三维像素尺寸 `(width, height, depth)`。
    pub extent: (u32, u32, u32),
    /// 已解析的物理 Mipmap 层数。
    pub mip_levels: u32,
    /// 图像数组层数。
    pub array_layers: u32,
    /// MSAA 采样数。
    pub msaa_samples: u8,
}

/// 已解析到物理 GPU 句柄的画布视图信息（供 Pass 录制回调使用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedCanvas {
    /// 物理 Vulkan 图像句柄。
    pub image: vk::Image,
    /// 完整子资源范围的附件/默认图像视图句柄（组合深度+模板格式包含 `DEPTH | STENCIL`）。
    pub view: vk::ImageView,
    /// 符合 Vulkan 采样描述符规范的图像视图句柄（组合深度+模板格式仅含 `DEPTH` 方面，其余格式与 `view` 相同）。
    pub sampled_view: vk::ImageView,
    /// Vulkan 像素格式。
    pub format: vk::Format,
    /// 物理三维像素尺寸 `(width, height, depth)`。
    pub extent: (u32, u32, u32),
    /// 物理 Mipmap 层数。
    pub mip_levels: u32,
    /// 物理图像数组层数。
    pub array_layers: u32,
    /// 子资源方面掩码。
    pub aspect: vk::ImageAspectFlags,
}

/// 将 [`CanvasFormat`] 映射为对应的 [`vk::Format`]。
#[must_use]
pub const fn canvas_format_to_vk(format: CanvasFormat) -> vk::Format {
    match format {
        CanvasFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        CanvasFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
        CanvasFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        CanvasFormat::Bgra8Srgb => vk::Format::B8G8R8A8_SRGB,
        CanvasFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        CanvasFormat::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
        CanvasFormat::R16Float => vk::Format::R16_SFLOAT,
        CanvasFormat::R32Float => vk::Format::R32_SFLOAT,
        CanvasFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
        CanvasFormat::Rg32Float => vk::Format::R32G32_SFLOAT,
        CanvasFormat::R8Unorm => vk::Format::R8_UNORM,
        CanvasFormat::R32Uint => vk::Format::R32_UINT,
        CanvasFormat::D32Float => vk::Format::D32_SFLOAT,
        CanvasFormat::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
        CanvasFormat::D32FloatS8Uint => vk::Format::D32_SFLOAT_S8_UINT,
    }
}

/// 返回 [`CanvasFormat`] 对应的 Vulkan 图像子资源方面掩码。
#[must_use]
pub const fn canvas_format_aspect(format: CanvasFormat) -> vk::ImageAspectFlags {
    match format {
        CanvasFormat::D32Float => vk::ImageAspectFlags::DEPTH,
        CanvasFormat::D24UnormS8Uint | CanvasFormat::D32FloatS8Uint => {
            vk::ImageAspectFlags::from_raw(
                vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw(),
            )
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// 将 [`CanvasUsage`] 映射为 [`vk::ImageUsageFlags`]。
#[must_use]
pub fn canvas_usage_to_vk(usage: CanvasUsage) -> vk::ImageUsageFlags {
    let mut flags = vk::ImageUsageFlags::empty();
    if usage.contains(CanvasUsage::COLOR_ATTACHMENT) {
        flags |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    if usage.contains(CanvasUsage::DEPTH_STENCIL_ATTACHMENT) {
        flags |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
    }
    if usage.contains(CanvasUsage::SAMPLED) {
        flags |= vk::ImageUsageFlags::SAMPLED;
    }
    if usage.contains(CanvasUsage::STORAGE) {
        flags |= vk::ImageUsageFlags::STORAGE;
    }
    if usage.contains(CanvasUsage::TRANSFER_SRC) {
        flags |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if usage.contains(CanvasUsage::TRANSFER_DST) {
        flags |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    flags
}

/// 将画布 MSAA 采样数映射为 [`vk::SampleCountFlags`]。
#[must_use]
pub const fn canvas_msaa_to_vk(samples: u8) -> vk::SampleCountFlags {
    match samples {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

/// 单个物理分配的 Vulkan 图像及其独立设备内存。
struct AllocatedCanvasImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    /// 仅对组合深度+模板格式额外创建的纯 `DEPTH` 采样视图（满足 Vulkan 采样描述符单方面规范）。
    depth_sampled_view: Option<vk::ImageView>,
    /// 当 `key.mip_levels > 1` 时为每个 Mip 级别创建的独立单级视图（`level_count = 1`）。
    per_mip_views: Vec<vk::ImageView>,
    key: TransientSlotKey,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    vram_bytes: u64,
}

impl AllocatedCanvasImage {
    /// 根据画布兼容键与合并用途分配物理 Vulkan 图像、设备本地内存与默认/逐 Mip 视图。
    fn create(
        ctx: &DeviceContext,
        key: TransientSlotKey,
        usage: vk::ImageUsageFlags,
    ) -> RenderResult<Self> {
        let vk_format = canvas_format_to_vk(key.format);
        let aspect = canvas_format_aspect(key.format);
        let samples = canvas_msaa_to_vk(key.msaa_samples);

        let (image_type, view_type, flags) = match key.dimension {
            CanvasDimension::D2 => (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D,
                vk::ImageCreateFlags::empty(),
            ),
            CanvasDimension::D2Array { .. } => (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::TYPE_2D_ARRAY,
                vk::ImageCreateFlags::empty(),
            ),
            CanvasDimension::D3 { .. } => (
                vk::ImageType::TYPE_3D,
                vk::ImageViewType::TYPE_3D,
                vk::ImageCreateFlags::empty(),
            ),
            CanvasDimension::Cube => (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::CUBE,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
            CanvasDimension::CubeArray { .. } => (
                vk::ImageType::TYPE_2D,
                vk::ImageViewType::CUBE_ARRAY,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
        };

        let extent = vk::Extent3D {
            width: key.extent.0.max(1),
            height: key.extent.1.max(1),
            depth: key.extent.2.max(1),
        };
        let mip_levels = key.mip_levels.max(1);
        let array_layers = key.array_layers.max(1);

        let image_info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(vk_format)
            .extent(extent)
            .mip_levels(mip_levels)
            .array_layers(array_layers)
            .samples(samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = unsafe { ctx.device.create_image(&image_info, None)? };
        let req = unsafe { ctx.device.get_image_memory_requirements(image) };
        let mem_type = match ctx
            .find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            Ok(idx) => idx,
            Err(err) => {
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(err);
            }
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                unsafe { ctx.device.destroy_image(image, None) };
                return Err(err.into());
            }
        };

        if let Err(err) = unsafe { ctx.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_image(image, None);
            }
            return Err(err.into());
        }

        // Depth+Stencil 图像在常规采样视图中通常需指定 DEPTH 方面或完整方面；
        // 对于附件与通用视图，保持与 Vulkan 1.3 Dynamic Rendering 兼容的 aspect。
        let view_aspect = if key.format.has_depth() && key.format.has_stencil() {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        } else {
            aspect
        };

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(view_type)
            .format(vk_format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: view_aspect,
                base_mip_level: 0,
                level_count: mip_levels,
                base_array_layer: 0,
                layer_count: array_layers,
            });

        let view = match unsafe { ctx.device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                unsafe {
                    ctx.device.free_memory(memory, None);
                    ctx.device.destroy_image(image, None);
                }
                return Err(err.into());
            }
        };

        let depth_sampled_view = if key.format.has_depth() && key.format.has_stencil() {
            let depth_view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(view_type)
                .format(vk_format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: mip_levels,
                    base_array_layer: 0,
                    layer_count: array_layers,
                });
            match unsafe { ctx.device.create_image_view(&depth_view_info, None) } {
                Ok(v) => Some(v),
                Err(err) => {
                    unsafe {
                        ctx.device.destroy_image_view(view, None);
                        ctx.device.free_memory(memory, None);
                        ctx.device.destroy_image(image, None);
                    }
                    return Err(err.into());
                }
            }
        } else {
            None
        };

        let mut per_mip_views = Vec::new();
        if mip_levels > 1 {
            per_mip_views.reserve(mip_levels as usize);
            let mip_aspect = if key.format.has_depth() && key.format.has_stencil() {
                vk::ImageAspectFlags::DEPTH
            } else {
                aspect
            };
            for mip in 0..mip_levels {
                let mip_view_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(view_type)
                    .format(vk_format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: mip_aspect,
                        base_mip_level: mip,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: array_layers,
                    });
                match unsafe { ctx.device.create_image_view(&mip_view_info, None) } {
                    Ok(v) => per_mip_views.push(v),
                    Err(err) => {
                        unsafe {
                            for created in per_mip_views {
                                ctx.device.destroy_image_view(created, None);
                            }
                            if let Some(sampled) = depth_sampled_view {
                                ctx.device.destroy_image_view(sampled, None);
                            }
                            ctx.device.destroy_image_view(view, None);
                            ctx.device.free_memory(memory, None);
                            ctx.device.destroy_image(image, None);
                        }
                        return Err(err.into());
                    }
                }
            }
        }

        Ok(Self {
            image,
            memory,
            view,
            depth_sampled_view,
            per_mip_views,
            key,
            usage,
            aspect,
            vram_bytes: req.size,
        })
    }

    /// 按 Mip 级别查询单级 `vk::ImageView`（单级画布直接复用 `view`）。
    #[must_use]
    fn mip_view(&self, mip_level: u32) -> Option<vk::ImageView> {
        if self.key.mip_levels <= 1 {
            (mip_level == 0).then_some(self.depth_sampled_view.unwrap_or(self.view))
        } else {
            self.per_mip_views.get(mip_level as usize).copied()
        }
    }

    /// 转换为只读 [`ResolvedCanvas`] 句柄。
    #[must_use]
    fn as_resolved(&self) -> ResolvedCanvas {
        ResolvedCanvas {
            image: self.image,
            view: self.view,
            sampled_view: self.depth_sampled_view.unwrap_or(self.view),
            format: canvas_format_to_vk(self.key.format),
            extent: self.key.extent,
            mip_levels: self.key.mip_levels,
            array_layers: self.key.array_layers,
            aspect: self.aspect,
        }
    }

    /// 释放该图像视图、逐 Mip 视图、图像句柄与设备内存。
    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for mip_view in self.per_mip_views.drain(..) {
                if mip_view != vk::ImageView::null() {
                    device.destroy_image_view(mip_view, None);
                }
            }
            if let Some(sampled) = self.depth_sampled_view.take()
                && sampled != vk::ImageView::null()
            {
                device.destroy_image_view(sampled, None);
            }
            if self.view != vk::ImageView::null() {
                device.destroy_image_view(self.view, None);
                self.view = vk::ImageView::null();
            }
            if self.image != vk::Image::null() {
                device.destroy_image(self.image, None);
                self.image = vk::Image::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
                self.memory = vk::DeviceMemory::null();
            }
        }
        self.vram_bytes = 0;
    }
}

/// 跨帧持久化 `History` 画布的单个 Ping-Pong 物理槽位。
struct HistorySlot {
    gpu: AllocatedCanvasImage,
    last_state: ResourceState,
    initialized: bool,
}

/// 跨帧持久化 `History` 画布的双缓冲状态机。
struct HistoryPair {
    /// 当前帧写入目标槽位索引（`0` 或 `1`）；上一帧只读槽位为 `1 - current_idx`。
    current_idx: usize,
    slots: [HistorySlot; 2],
}

impl HistoryPair {
    fn create(
        ctx: &DeviceContext,
        key: TransientSlotKey,
        usage: vk::ImageUsageFlags,
    ) -> RenderResult<Self> {
        // 强制附加 TRANSFER_DST，以便首帧或视口缩放重建后执行确定性清零。
        let history_usage = usage | vk::ImageUsageFlags::TRANSFER_DST;
        let mut slot0 = AllocatedCanvasImage::create(ctx, key, history_usage)?;
        let slot1 = match AllocatedCanvasImage::create(ctx, key, history_usage) {
            Ok(img) => img,
            Err(err) => {
                slot0.destroy(&ctx.device);
                return Err(err);
            }
        };
        Ok(Self {
            current_idx: 0,
            slots: [
                HistorySlot {
                    gpu: slot0,
                    last_state: ResourceState::Undefined,
                    initialized: false,
                },
                HistorySlot {
                    gpu: slot1,
                    last_state: ResourceState::Undefined,
                    initialized: false,
                },
            ],
        })
    }

    fn current(&self) -> &HistorySlot {
        &self.slots[self.current_idx]
    }

    fn previous(&self) -> &HistorySlot {
        &self.slots[1 - self.current_idx]
    }

    fn previous_mut(&mut self) -> &mut HistorySlot {
        &mut self.slots[1 - self.current_idx]
    }

    fn current_mut(&mut self) -> &mut HistorySlot {
        &mut self.slots[self.current_idx]
    }

    fn vram_bytes(&self) -> u64 {
        self.slots[0]
            .gpu
            .vram_bytes
            .saturating_add(self.slots[1].gpu.vram_bytes)
    }

    fn destroy(&mut self, device: &ash::Device) {
        self.slots[0].gpu.destroy(device);
        self.slots[1].gpu.destroy(device);
    }
}

/// `RenderGraph` GPU 画布分配与别名复用池。
pub struct CanvasPool {
    /// 按编译期别名槽位索引缓存的瞬态物理图像。
    transient_slots: BTreeMap<u32, AllocatedCanvasImage>,
    /// 按逻辑画布名称缓存的跨帧双缓冲 `History` 图像对。
    history_pairs: BTreeMap<String, HistoryPair>,
    /// 最近一次同步的视口像素尺寸。
    last_viewport: Option<(u32, u32)>,
    /// 当前跨帧历史数据是否有效（首帧或触发 [`Self::invalidate_history`] 后为 `false`）。
    history_valid: bool,
    /// 最近一次触发的历史失效原因累计掩码（下一帧历史写回提交后自动清零）。
    pending_history_reset: HistoryResetReason,
}

impl Default for CanvasPool {
    fn default() -> Self {
        Self::new()
    }
}

impl CanvasPool {
    /// 创建空的 GPU 画布分配池（首帧默认处于 `FIRST_FRAME` 历史无效态，防止采样清黑缓冲引发黑闪）。
    #[must_use]
    pub fn new() -> Self {
        Self {
            transient_slots: BTreeMap::new(),
            history_pairs: BTreeMap::new(),
            last_viewport: None,
            history_valid: false,
            pending_history_reset: HistoryResetReason::FIRST_FRAME,
        }
    }

    /// 显式使跨帧历史失效并记录原因（拉低 `is_history_valid()` 并重置上一帧槽位待清零标记）。
    pub fn invalidate_history(&mut self, reason: HistoryResetReason) {
        if reason.is_empty() {
            return;
        }
        self.history_valid = false;
        self.pending_history_reset |= reason;
        for pair in self.history_pairs.values_mut() {
            pair.previous_mut().initialized = false;
        }
    }

    /// 返回当前帧的跨帧 `History` 数据是否有效（对应 `CameraUniform.history_flags` 的 `CAMERA_HISTORY_VALID` 位）。
    #[must_use]
    pub const fn is_history_valid(&self) -> bool {
        self.history_valid
    }

    /// 返回当前尚未被新帧写回清除的历史失效原因位标志。
    #[must_use]
    pub const fn pending_history_reset_reason(&self) -> HistoryResetReason {
        self.pending_history_reset
    }

    /// 查询指定瞬态别名槽位某一 Mip 级别的单级 `vk::ImageView`。
    #[must_use]
    pub fn transient_mip_view(&self, slot_id: u32, mip_level: u32) -> Option<vk::ImageView> {
        self.transient_slots
            .get(&slot_id)
            .and_then(|img| img.mip_view(mip_level))
    }

    /// 查询指定 `History` 画布当前写入槽位某一 Mip 级别的单级 `vk::ImageView`。
    #[must_use]
    pub fn history_current_mip_view(&self, name: &str, mip_level: u32) -> Option<vk::ImageView> {
        self.history_pairs
            .get(name)
            .and_then(|pair| pair.current().gpu.mip_view(mip_level))
    }

    /// 查询指定 `History` 画布上一帧只读槽位某一 Mip 级别的单级 `vk::ImageView`。
    #[must_use]
    pub fn history_previous_mip_view(&self, name: &str, mip_level: u32) -> Option<vk::ImageView> {
        self.history_pairs
            .get(name)
            .and_then(|pair| pair.previous().gpu.mip_view(mip_level))
    }

    /// 返回当前池内所有瞬态槽位与跨帧历史槽位的真实 GPU 显存占用总字节数（别名复用槽位仅计一次）。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let transient: u64 = self
            .transient_slots
            .values()
            .map(|img| img.vram_bytes)
            .sum();
        let history: u64 = self
            .history_pairs
            .values()
            .map(HistoryPair::vram_bytes)
            .sum();
        transient.saturating_add(history)
    }

    /// 返回当前池中实际分配的瞬态物理槽位数量（供单测验证别名复用收敛）。
    #[must_use]
    pub fn transient_slot_count(&self) -> usize {
        self.transient_slots.len()
    }

    /// 返回当前池中维护的跨帧 `History` 画布对数量。
    #[must_use]
    pub fn history_pair_count(&self) -> usize {
        self.history_pairs.len()
    }

    /// 返回每个已有 `History` 画布上一帧槽位的当前语义状态（未初始化槽位在清零后进入 `TransferDst`）。
    #[must_use]
    pub fn history_prev_states(&self) -> BTreeMap<String, ResourceState> {
        self.history_pairs
            .iter()
            .map(|(name, pair)| {
                let prev = pair.previous();
                let state = if prev.initialized && prev.last_state != ResourceState::Undefined {
                    prev.last_state
                } else {
                    ResourceState::TransferDst
                };
                (name.clone(), state)
            })
            .collect()
    }

    /// 当视口尺寸变化时返回 `true` 并记录新尺寸（非首帧变更时自动以 `RESIZE` 使历史失效）。
    pub fn sync_viewport(&mut self, viewport_width: u32, viewport_height: u32) -> bool {
        let next = (viewport_width.max(1), viewport_height.max(1));
        if self.last_viewport == Some(next) {
            return false;
        }
        let had_viewport = self.last_viewport.is_some();
        self.last_viewport = Some(next);
        if had_viewport {
            self.invalidate_history(HistoryResetReason::RESIZE);
        }
        true
    }

    /// 确保指定瞬态别名槽位存在且兼容所需键与用途（不兼容时重建）。
    pub fn ensure_transient_slot(
        &mut self,
        ctx: &DeviceContext,
        slot_id: u32,
        key: TransientSlotKey,
        required_usage: vk::ImageUsageFlags,
    ) -> RenderResult<ResolvedCanvas> {
        let needs_rebuild = match self.transient_slots.get(&slot_id) {
            Some(existing) => existing.key != key || !existing.usage.contains(required_usage),
            None => true,
        };
        if needs_rebuild {
            let new_img = AllocatedCanvasImage::create(ctx, key, required_usage)?;
            if let Some(mut old) = self.transient_slots.insert(slot_id, new_img) {
                old.destroy(&ctx.device);
            }
        }
        let img = self.transient_slots.get(&slot_id).ok_or_else(|| {
            RenderError::InvalidInput(format!(
                "transient canvas slot {slot_id} missing after init"
            ))
        })?;
        Ok(img.as_resolved())
    }

    /// 回收本帧不再使用的多余瞬态别名槽位，避免策略切换或缩容后残留旧显存。
    pub fn retain_transient_slots(&mut self, device: &ash::Device, active_slots: &[u32]) {
        let stale_ids: Vec<u32> = self
            .transient_slots
            .keys()
            .copied()
            .filter(|id| !active_slots.contains(id))
            .collect();
        for id in stale_ids {
            if let Some(mut img) = self.transient_slots.remove(&id) {
                img.destroy(device);
            }
        }
    }

    /// 确保指定跨帧 `History` 画布对存在且兼容当前解析尺寸与用途；
    /// 若尺寸/格式变化则自动销毁并重建，新槽位重置为未初始化态。
    pub fn ensure_history_canvas(
        &mut self,
        ctx: &DeviceContext,
        name: &str,
        key: TransientSlotKey,
        required_usage: vk::ImageUsageFlags,
    ) -> RenderResult<(ResolvedCanvas, ResolvedCanvas)> {
        let history_usage = required_usage | vk::ImageUsageFlags::TRANSFER_DST;
        let needs_rebuild = match self.history_pairs.get(name) {
            Some(existing) => {
                let cur = existing.current();
                cur.gpu.key != key || !cur.gpu.usage.contains(history_usage)
            }
            None => true,
        };
        if needs_rebuild {
            let new_pair = HistoryPair::create(ctx, key, history_usage)?;
            if let Some(mut old) = self.history_pairs.insert(name.to_owned(), new_pair) {
                old.destroy(&ctx.device);
            }
        }
        let pair = self.history_pairs.get(name).ok_or_else(|| {
            RenderError::InvalidInput(format!("history canvas '{name}' missing after init"))
        })?;
        Ok((
            pair.current().gpu.as_resolved(),
            pair.previous().gpu.as_resolved(),
        ))
    }

    /// 若指定 `History` 画布的上一帧槽位尚未初始化（首帧或窗口缩放重建后），
    /// 在命令缓冲中自动发射 `Undefined -> TransferDst` 屏障并清零，使其进入确定性 `TransferDst` 状态。
    pub fn ensure_history_previous_initialized(
        &mut self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        name: &str,
    ) -> RenderResult<bool> {
        let Some(pair) = self.history_pairs.get_mut(name) else {
            return Err(RenderError::InvalidInput(format!(
                "history canvas '{name}' not allocated before initialization"
            )));
        };
        let prev = pair.previous_mut();
        if prev.initialized {
            return Ok(false);
        }

        let resolved = prev.gpu.as_resolved();
        cmd_transition_image(
            device,
            cmd,
            ImageBarrierDesc {
                image: resolved.image,
                aspect: resolved.aspect,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::CLEAR,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                mip_levels: resolved.mip_levels,
                array_layers: resolved.array_layers,
            },
        );

        let range = vk::ImageSubresourceRange {
            aspect_mask: resolved.aspect,
            base_mip_level: 0,
            level_count: resolved.mip_levels,
            base_array_layer: 0,
            layer_count: resolved.array_layers,
        };
        if resolved.aspect.contains(vk::ImageAspectFlags::COLOR) {
            let clear_value = if prev.gpu.key.format == CanvasFormat::R32Uint {
                vk::ClearColorValue {
                    uint32: [0, 0, 0, 0],
                }
            } else {
                vk::ClearColorValue {
                    float32: [0.0, 0.0, 0.0, 0.0],
                }
            };
            unsafe {
                device.cmd_clear_color_image(
                    cmd,
                    resolved.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear_value,
                    std::slice::from_ref(&range),
                );
            }
        } else {
            let clear_value = vk::ClearDepthStencilValue {
                depth: 0.0,
                stencil: 0,
            };
            unsafe {
                device.cmd_clear_depth_stencil_image(
                    cmd,
                    resolved.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &clear_value,
                    std::slice::from_ref(&range),
                );
            }
        }

        prev.last_state = ResourceState::TransferDst;
        prev.initialized = true;
        Ok(true)
    }

    /// 回收本帧策略中不再存在的历史画布对，避免策略切换后残留旧显存。
    pub fn retain_history_pairs(&mut self, device: &ash::Device, active_names: &[&str]) {
        let stale_names: Vec<String> = self
            .history_pairs
            .keys()
            .filter(|name| !active_names.contains(&name.as_str()))
            .cloned()
            .collect();
        for name in stale_names {
            if let Some(mut pair) = self.history_pairs.remove(&name) {
                pair.destroy(device);
            }
        }
    }

    /// 更新本帧被只读引用过的 `History` 上一帧槽位终态布局（防止只读帧未翻转时 `old_layout` 过期）。
    pub fn update_history_previous_state(&mut self, name: &str, final_state: ResourceState) {
        if let Some(pair) = self.history_pairs.get_mut(name) {
            let prev = pair.previous_mut();
            prev.last_state = final_state;
            prev.initialized = true;
        }
    }

    /// 帧结束后提交本帧写入过的 `History` 画布终态、翻转其 Ping-Pong 槽位并恢复历史有效标志。
    pub fn commit_history_frame(&mut self, name: &str, final_state: ResourceState) {
        if let Some(pair) = self.history_pairs.get_mut(name) {
            let cur = pair.current_mut();
            cur.last_state = final_state;
            cur.initialized = true;
            pair.current_idx = 1 - pair.current_idx;
            self.history_valid = true;
            self.pending_history_reset = HistoryResetReason::NONE;
        }
    }

    /// 显式销毁池内所有瞬态与历史画布的 Vulkan 图像与显存。
    pub fn destroy(&mut self, device: &ash::Device) {
        for mut img in std::mem::take(&mut self.transient_slots).into_values() {
            img.destroy(device);
        }
        for mut pair in std::mem::take(&mut self.history_pairs).into_values() {
            pair.destroy(device);
        }
        self.last_viewport = None;
        self.history_valid = false;
        self.pending_history_reset = HistoryResetReason::FIRST_FRAME;
    }
}
