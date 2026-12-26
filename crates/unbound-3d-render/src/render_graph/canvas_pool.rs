use std::collections::BTreeMap;

use ash::vk;

use crate::contract::pass_desc::{
    CanvasDesc, CanvasDimension, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    HistoryResetReason,
};
use crate::error::{RenderError, RenderResult};
use crate::render_graph::ResourceState;
use crate::vk_helpers::{DeviceContext, ImageBarrierDesc, cmd_transition_image};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanvasResourceSpec {
    pub canvas_id: CanvasId,
    pub desc: CanvasDesc,
    pub resolved_extent: (u32, u32, u32),
    pub mip_levels: u32,
    pub array_layers: u32,
    pub aspect: vk::ImageAspectFlags,
    pub is_history: bool,
    pub is_history_prev: bool,
}

impl CanvasResourceSpec {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransientSlotKey {
    pub format: CanvasFormat,
    pub dimension: CanvasDimension,
    pub extent: (u32, u32, u32),
    pub mip_levels: u32,
    pub array_layers: u32,
    pub msaa_samples: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedCanvas {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub sampled_view: vk::ImageView,
    pub format: vk::Format,
    pub extent: (u32, u32, u32),
    pub mip_levels: u32,
    pub array_layers: u32,
    pub aspect: vk::ImageAspectFlags,
}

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

#[must_use]
pub const fn canvas_msaa_to_vk(samples: u8) -> vk::SampleCountFlags {
    match samples {
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        _ => vk::SampleCountFlags::TYPE_1,
    }
}

struct AllocatedCanvasImage {
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    depth_sampled_view: Option<vk::ImageView>,
    per_mip_views: Vec<vk::ImageView>,
    key: TransientSlotKey,
    usage: vk::ImageUsageFlags,
    aspect: vk::ImageAspectFlags,
    vram_bytes: u64,
}

impl AllocatedCanvasImage {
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

    #[must_use]
    fn mip_view(&self, mip_level: u32) -> Option<vk::ImageView> {
        if self.key.mip_levels <= 1 {
            (mip_level == 0).then_some(self.depth_sampled_view.unwrap_or(self.view))
        } else {
            self.per_mip_views.get(mip_level as usize).copied()
        }
    }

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

struct HistorySlot {
    gpu: AllocatedCanvasImage,
    last_state: ResourceState,
    initialized: bool,
}

struct HistoryPair {
    current_idx: usize,
    slots: [HistorySlot; 2],
}

impl HistoryPair {
    fn create(
        ctx: &DeviceContext,
        key: TransientSlotKey,
        usage: vk::ImageUsageFlags,
    ) -> RenderResult<Self> {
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

pub struct CanvasPool {
    transient_slots: BTreeMap<u32, AllocatedCanvasImage>,
    history_pairs: BTreeMap<String, HistoryPair>,
    last_viewport: Option<(u32, u32)>,
    history_valid: bool,
    pending_history_reset: HistoryResetReason,
}

impl Default for CanvasPool {
    fn default() -> Self {
        Self::new()
    }
}

impl CanvasPool {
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

    #[must_use]
    pub const fn is_history_valid(&self) -> bool {
        self.history_valid
    }

    #[must_use]
    pub const fn pending_history_reset_reason(&self) -> HistoryResetReason {
        self.pending_history_reset
    }

    #[must_use]
    pub fn transient_mip_view(&self, slot_id: u32, mip_level: u32) -> Option<vk::ImageView> {
        self.transient_slots
            .get(&slot_id)
            .and_then(|img| img.mip_view(mip_level))
    }

    #[must_use]
    pub fn history_current_mip_view(&self, name: &str, mip_level: u32) -> Option<vk::ImageView> {
        self.history_pairs
            .get(name)
            .and_then(|pair| pair.current().gpu.mip_view(mip_level))
    }

    #[must_use]
    pub fn history_previous_mip_view(&self, name: &str, mip_level: u32) -> Option<vk::ImageView> {
        self.history_pairs
            .get(name)
            .and_then(|pair| pair.previous().gpu.mip_view(mip_level))
    }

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

    #[must_use]
    pub fn transient_slot_count(&self) -> usize {
        self.transient_slots.len()
    }

    #[must_use]
    pub fn history_pair_count(&self) -> usize {
        self.history_pairs.len()
    }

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

    pub fn update_history_previous_state(&mut self, name: &str, final_state: ResourceState) {
        if let Some(pair) = self.history_pairs.get_mut(name) {
            let prev = pair.previous_mut();
            prev.last_state = final_state;
            prev.initialized = true;
        }
    }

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
