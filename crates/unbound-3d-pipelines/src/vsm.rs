use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use unbound_3d_render::error::RenderError;
use unbound_3d_render::vk_helpers::{
    BufferBarrierDesc, DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc,
    cmd_pipeline_buffer_barriers, cmd_transition_image, cmd_transition_images, submit_one_time,
};
use unbound_3d_render::{
    CanvasDesc, CanvasDimension, CanvasExtent, CanvasFormat, CanvasId, CanvasLifetime, CanvasUsage,
    DepthStencilAttachmentDesc, LoadOp, PassDesc, PassKind, PassQueueHint, PassResourceAccess,
    PassResourceBinding, StoreOp, StrategyFramePlan,
};

#[path = "vsm_spv.rs"]
mod vsm_spv;

pub const PASS_NAME_VSM_MARK_PAGES: &str = "vsm_mark_pages";
pub const PASS_NAME_VSM_PAGE_ALLOC: &str = "vsm_page_alloc";
pub const PASS_NAME_VSM_RASTER: &str = "vsm_raster";
pub const VSM_MAX_PAGE_TABLE_DIM: u32 = 1024;
pub const VSM_MAX_LAYERS: u32 = 4095;
pub const VSM_MAX_POOL_AXIS_PAGES: u32 = 4095;
pub const VSM_MAX_ATLAS_EXTENT: u32 = 16384;
const VSM_INVALID_OWNER: u32 = 0xFFFF_FFFF;
const VSM_FRAMES_IN_FLIGHT: usize = 3;

#[derive(Debug)]
pub enum VsmError {
    InvalidConfig(String),
    Render(RenderError),
    Vulkan(vk::Result),
}

impl fmt::Display for VsmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid VSM config: {msg}"),
            Self::Render(err) => write!(f, "VSM render error: {err}"),
            Self::Vulkan(res) => write!(f, "VSM vulkan error: {res:?}"),
        }
    }
}

impl std::error::Error for VsmError {}

impl From<RenderError> for VsmError {
    fn from(value: RenderError) -> Self {
        Self::Render(value)
    }
}

impl From<vk::Result> for VsmError {
    fn from(value: vk::Result) -> Self {
        Self::Vulkan(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VsmPageTableConfig {
    pub page_size: u32,
    pub page_table_dim: u32,
    pub sun_clipmap_levels: u32,
    pub max_local_lights: u32,
    pub physical_pool_pages_x: u32,
    pub physical_pool_pages_y: u32,
    pub max_dirty_pages_per_frame: u32,
    pub clipmap_base_world_extent: f32,
    pub clipmap_depth_range: f32,
    pub reverse_z: bool,
}

impl Default for VsmPageTableConfig {
    fn default() -> Self {
        Self {
            page_size: 128,
            page_table_dim: 16,
            sun_clipmap_levels: 4,
            max_local_lights: 8,
            physical_pool_pages_x: 16,
            physical_pool_pages_y: 16,
            max_dirty_pages_per_frame: 256,
            clipmap_base_world_extent: 16.0,
            clipmap_depth_range: 200.0,
            reverse_z: false,
        }
    }
}

impl VsmPageTableConfig {
    #[must_use]
    pub const fn total_layers(&self) -> u32 {
        self.sun_clipmap_levels
            .saturating_add(self.max_local_lights)
    }

    #[must_use]
    pub const fn physical_page_capacity(&self) -> u32 {
        self.physical_pool_pages_x
            .saturating_mul(self.physical_pool_pages_y)
    }

    #[must_use]
    pub const fn atlas_width(&self) -> u32 {
        self.physical_pool_pages_x.saturating_mul(self.page_size)
    }

    #[must_use]
    pub const fn atlas_height(&self) -> u32 {
        self.physical_pool_pages_y.saturating_mul(self.page_size)
    }

    #[must_use]
    pub const fn virtual_resolution(&self) -> u32 {
        self.page_table_dim.saturating_mul(self.page_size)
    }

    pub fn validate(&self) -> Result<(), VsmError> {
        if self.page_size < 8 || self.page_size > 512 || !self.page_size.is_power_of_two() {
            return Err(VsmError::InvalidConfig(format!(
                "page_size must be a power of two in [8, 512], got {}",
                self.page_size
            )));
        }
        if self.page_table_dim == 0 || self.page_table_dim > VSM_MAX_PAGE_TABLE_DIM {
            return Err(VsmError::InvalidConfig(format!(
                "page_table_dim must be in [1, {VSM_MAX_PAGE_TABLE_DIM}], got {}",
                self.page_table_dim
            )));
        }
        let layers = self.total_layers();
        if layers == 0 || layers > VSM_MAX_LAYERS {
            return Err(VsmError::InvalidConfig(format!(
                "total layers (sun_clipmap_levels + max_local_lights) must be in [1, {VSM_MAX_LAYERS}], got {layers}"
            )));
        }
        if self.physical_pool_pages_x == 0
            || self.physical_pool_pages_x > VSM_MAX_POOL_AXIS_PAGES
            || self.physical_pool_pages_y == 0
            || self.physical_pool_pages_y > VSM_MAX_POOL_AXIS_PAGES
        {
            return Err(VsmError::InvalidConfig(format!(
                "physical pool pages must be in [1, {VSM_MAX_POOL_AXIS_PAGES}], got {}x{}",
                self.physical_pool_pages_x, self.physical_pool_pages_y
            )));
        }
        let atlas_w = self.atlas_width();
        let atlas_h = self.atlas_height();
        if atlas_w == 0
            || atlas_h == 0
            || atlas_w > VSM_MAX_ATLAS_EXTENT
            || atlas_h > VSM_MAX_ATLAS_EXTENT
        {
            return Err(VsmError::InvalidConfig(format!(
                "physical atlas extent {atlas_w}x{atlas_h} exceeds limit {VSM_MAX_ATLAS_EXTENT}"
            )));
        }
        if self.max_dirty_pages_per_frame == 0 {
            return Err(VsmError::InvalidConfig(
                "max_dirty_pages_per_frame must be >= 1".to_owned(),
            ));
        }
        if !self.clipmap_base_world_extent.is_finite() || self.clipmap_base_world_extent <= 0.0 {
            return Err(VsmError::InvalidConfig(format!(
                "clipmap_base_world_extent must be finite and > 0, got {}",
                self.clipmap_base_world_extent
            )));
        }
        if !self.clipmap_depth_range.is_finite() || self.clipmap_depth_range <= 0.0 {
            return Err(VsmError::InvalidConfig(format!(
                "clipmap_depth_range must be finite and > 0, got {}",
                self.clipmap_depth_range
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VsmPageEntry(pub u32);

impl VsmPageEntry {
    pub const FLAG_ALLOCATED: u32 = 1 << 0;
    pub const FLAG_REQUESTED: u32 = 1 << 1;
    pub const FLAG_DIRTY: u32 = 1 << 2;
    pub const FLAG_STATIC_CACHED: u32 = 1 << 3;
    const COORD_MASK: u32 = 0xFFF;

    #[must_use]
    pub const fn new(
        phys_x: u16,
        phys_y: u16,
        allocated: bool,
        requested: bool,
        dirty: bool,
        static_cached: bool,
    ) -> Self {
        let mut flags = 0_u32;
        if allocated {
            flags |= Self::FLAG_ALLOCATED;
        }
        if requested {
            flags |= Self::FLAG_REQUESTED;
        }
        if dirty {
            flags |= Self::FLAG_DIRTY;
        }
        if static_cached {
            flags |= Self::FLAG_STATIC_CACHED;
        }
        let px = (phys_x as u32) & Self::COORD_MASK;
        let py = (phys_y as u32) & Self::COORD_MASK;
        Self(flags | (px << 8) | (py << 20))
    }

    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn is_allocated(self) -> bool {
        (self.0 & Self::FLAG_ALLOCATED) != 0
    }

    #[must_use]
    pub const fn is_requested(self) -> bool {
        (self.0 & Self::FLAG_REQUESTED) != 0
    }

    #[must_use]
    pub const fn is_dirty(self) -> bool {
        (self.0 & Self::FLAG_DIRTY) != 0
    }

    #[must_use]
    pub const fn is_static_cached(self) -> bool {
        (self.0 & Self::FLAG_STATIC_CACHED) != 0
    }

    #[must_use]
    pub const fn physical_page_coords(self) -> (u16, u16) {
        let px = ((self.0 >> 8) & Self::COORD_MASK) as u16;
        let py = ((self.0 >> 20) & Self::COORD_MASK) as u16;
        (px, py)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VsmClipmapLevel {
    pub level: u32,
    pub layer_index: u32,
    pub world_extent: f32,
    pub snapped_center: Vec3,
    pub light_direction: Vec3,
    pub view_proj: Mat4,
}

impl VsmClipmapLevel {
    #[must_use]
    pub fn build_sun_clipmaps(
        config: &VsmPageTableConfig,
        light_direction: Vec3,
        focus_center: Vec3,
    ) -> Vec<Self> {
        let dir = if light_direction.length_squared() > 1e-8 {
            light_direction.normalize()
        } else {
            Vec3::new(0.3, -1.0, 0.2).normalize()
        };
        let up_hint = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let right = dir.cross(up_hint).normalize();
        let up = right.cross(dir).normalize();

        let mut levels = Vec::with_capacity(config.sun_clipmap_levels as usize);
        let page_dim_f = config.page_table_dim.max(1) as f32;
        for level in 0..config.sun_clipmap_levels {
            let scale = (1_u32 << level.min(16)) as f32;
            let world_extent = config.clipmap_base_world_extent * scale;
            let page_world_size = (2.0 * world_extent) / page_dim_f;

            let center_x = (focus_center.dot(right) / page_world_size).floor() * page_world_size;
            let center_y = (focus_center.dot(up) / page_world_size).floor() * page_world_size;
            let center_z = (focus_center.dot(dir) / page_world_size).floor() * page_world_size;
            let snapped_center = right * center_x + up * center_y + dir * center_z;

            let light_pos = snapped_center - dir * (0.5 * config.clipmap_depth_range);
            let view = glam::camera::rh::view::look_to_mat4(light_pos, dir, up);
            let proj = if config.reverse_z {
                glam::camera::rh::proj::directx::orthographic(
                    -world_extent,
                    world_extent,
                    -world_extent,
                    world_extent,
                    config.clipmap_depth_range,
                    0.0,
                )
            } else {
                glam::camera::rh::proj::directx::orthographic(
                    -world_extent,
                    world_extent,
                    -world_extent,
                    world_extent,
                    0.0,
                    config.clipmap_depth_range,
                )
            };

            levels.push(Self {
                level,
                layer_index: level,
                world_extent,
                snapped_center,
                light_direction: dir,
                view_proj: proj * view,
            });
        }
        levels
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VsmLocalLightView {
    pub light_id: u32,
    pub layer_index: u32,
    pub view_proj: Mat4,
    pub invalidate: bool,
}

impl VsmLocalLightView {
    #[must_use]
    pub fn spot_light(
        light_id: u32,
        layer_index: u32,
        position: Vec3,
        target: Vec3,
        fov_y_radians: f32,
        depth_range: (f32, f32),
        reverse_z: bool,
    ) -> Self {
        let (near_plane, far_plane) = depth_range;
        let dir = (target - position).normalize_or_zero();
        let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let view = glam::camera::rh::view::look_at_mat4(position, target, up);
        let proj = if reverse_z {
            glam::camera::rh::proj::directx::perspective(fov_y_radians, 1.0, far_plane, near_plane)
        } else {
            glam::camera::rh::proj::directx::perspective(fov_y_radians, 1.0, near_plane, far_plane)
        };
        Self {
            light_id,
            layer_index,
            view_proj: proj * view,
            invalidate: false,
        }
    }
}

pub struct VsmPhysicalPagePool {
    atlas: GpuImage,
    page_size: u32,
    pages_x: u32,
    pages_y: u32,
}

impl VsmPhysicalPagePool {
    pub fn new(ctx: &DeviceContext, config: &VsmPageTableConfig) -> Result<Self, VsmError> {
        config.validate()?;
        let atlas = GpuImage::new(
            ctx,
            ImageDesc {
                width: config.atlas_width(),
                height: config.atlas_height(),
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::D32_SFLOAT,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::DEPTH,
            },
        )?;
        Ok(Self {
            atlas,
            page_size: config.page_size,
            pages_x: config.physical_pool_pages_x,
            pages_y: config.physical_pool_pages_y,
        })
    }

    #[must_use]
    pub const fn atlas_image(&self) -> &GpuImage {
        &self.atlas
    }

    #[must_use]
    pub const fn page_size(&self) -> u32 {
        self.page_size
    }

    #[must_use]
    pub const fn pages_x(&self) -> u32 {
        self.pages_x
    }

    #[must_use]
    pub const fn pages_y(&self) -> u32 {
        self.pages_y
    }

    #[must_use]
    pub const fn atlas_width(&self) -> u32 {
        self.atlas.width
    }

    #[must_use]
    pub const fn atlas_height(&self) -> u32 {
        self.atlas.height
    }

    #[must_use]
    pub const fn capacity(&self) -> u32 {
        self.pages_x.saturating_mul(self.pages_y)
    }

    #[must_use]
    pub const fn tile_pixel_rect(&self, phys_x: u32, phys_y: u32) -> (u32, u32, u32, u32) {
        (
            phys_x.saturating_mul(self.page_size),
            phys_y.saturating_mul(self.page_size),
            self.page_size,
            self.page_size,
        )
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        self.atlas.destroy(device);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VsmDirtyPageTask {
    pub virtual_x: u32,
    pub virtual_y: u32,
    pub layer: u32,
    pub phys_x: u32,
    pub phys_y: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VsmFrameStats {
    pub alloc_cursor: u32,
    pub requested_pages: u32,
    pub cached_hit_pages: u32,
    pub dirty_pages: u32,
    pub evicted_pages: u32,
    pub dropped_pages: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct VsmGeometryInput {
    pub positions_buffer: vk::Buffer,
    pub positions_size: u64,
    pub models_buffer: vk::Buffer,
    pub models_size: u64,
    pub index_buffer: vk::Buffer,
    pub index_count: u32,
    pub index_type: vk::IndexType,
    pub mesh_instance_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct VsmFrameInput<'a> {
    pub camera_inv_view_proj: Mat4,
    pub depth_image_view: vk::ImageView,
    pub depth_width: u32,
    pub depth_height: u32,
    pub sun_direction: Vec3,
    pub sun_focus_center: Vec3,
    pub local_lights: &'a [VsmLocalLightView],
    pub geometry: VsmGeometryInput,
    pub force_invalidate_all: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VsmViewGpu {
    view_proj: [[f32; 4]; 4],
    view_kind: u32,
    layer_index: u32,
    invalidate: u32,
    active: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VsmPhysicalMetaGpu {
    owner_packed: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VsmDirtyPageTaskGpu {
    virtual_x: u32,
    virtual_y: u32,
    layer: u32,
    phys_x: u32,
    phys_y: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct VsmAllocatorStateGpu {
    alloc_cursor: u32,
    requested_pages: u32,
    cached_hit_pages: u32,
    dirty_pages: u32,
    evicted_pages: u32,
    dropped_pages: u32,
    free_head: u32,
    free_tail: u32,
    free_pop_limit: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawIndirectCmdGpu {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DrawIndexedIndirectCmdGpu {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MarkPagesPush {
    inv_view_proj: [[f32; 4]; 4],
    depth_width: u32,
    depth_height: u32,
    clipmap_count: u32,
    local_light_count: u32,
    page_table_dim: u32,
    reverse_z: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PageAllocPush {
    page_table_dim: u32,
    total_layers: u32,
    pool_pages_x: u32,
    pool_pages_y: u32,
    max_dirty_pages: u32,
    index_count: u32,
    mesh_instance_count: u32,
    phase: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RasterPush {
    page_table_dim: u32,
    pool_pages_x: u32,
    pool_pages_y: u32,
    page_size: u32,
    mesh_instance_count: u32,
    clear_mode: u32,
    clear_depth: f32,
    _pad0: u32,
}

struct VsmFrameSlot {
    views_buf: GpuBuffer,
    mark_set: vk::DescriptorSet,
    alloc_set: vk::DescriptorSet,
    raster_set: vk::DescriptorSet,
}

struct VsmInitGuard<'a> {
    device: &'a ash::Device,
    physical_pool: Option<VsmPhysicalPagePool>,
    page_table: Option<GpuImage>,
    views_bufs: Vec<GpuBuffer>,
    phys_meta_buf: Option<GpuBuffer>,
    free_slots_buf: Option<GpuBuffer>,
    dirty_tasks_buf: Option<GpuBuffer>,
    state_buf: Option<GpuBuffer>,
    clear_indirect_buf: Option<GpuBuffer>,
    raster_indirect_buf: Option<GpuBuffer>,
    mark_set_layout: vk::DescriptorSetLayout,
    alloc_set_layout: vk::DescriptorSetLayout,
    raster_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    mark_pipeline_layout: vk::PipelineLayout,
    alloc_pipeline_layout: vk::PipelineLayout,
    raster_pipeline_layout: vk::PipelineLayout,
    mark_pipeline: vk::Pipeline,
    alloc_pipeline: vk::Pipeline,
    clear_pipeline: vk::Pipeline,
    raster_pipeline: vk::Pipeline,
}

impl<'a> VsmInitGuard<'a> {
    fn new(device: &'a ash::Device) -> Self {
        Self {
            device,
            physical_pool: None,
            page_table: None,
            views_bufs: Vec::new(),
            phys_meta_buf: None,
            free_slots_buf: None,
            dirty_tasks_buf: None,
            state_buf: None,
            clear_indirect_buf: None,
            raster_indirect_buf: None,
            mark_set_layout: vk::DescriptorSetLayout::null(),
            alloc_set_layout: vk::DescriptorSetLayout::null(),
            raster_set_layout: vk::DescriptorSetLayout::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            mark_pipeline_layout: vk::PipelineLayout::null(),
            alloc_pipeline_layout: vk::PipelineLayout::null(),
            raster_pipeline_layout: vk::PipelineLayout::null(),
            mark_pipeline: vk::Pipeline::null(),
            alloc_pipeline: vk::Pipeline::null(),
            clear_pipeline: vk::Pipeline::null(),
            raster_pipeline: vk::Pipeline::null(),
        }
    }
}

impl Drop for VsmInitGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: All non-null Vulkan handles stored in the guard were created on self.device and not yet transferred to VsmPart.
        unsafe {
            if self.raster_pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.raster_pipeline, None);
            }
            if self.clear_pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.clear_pipeline, None);
            }
            if self.alloc_pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.alloc_pipeline, None);
            }
            if self.mark_pipeline != vk::Pipeline::null() {
                self.device.destroy_pipeline(self.mark_pipeline, None);
            }
            if self.raster_pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.raster_pipeline_layout, None);
            }
            if self.alloc_pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.alloc_pipeline_layout, None);
            }
            if self.mark_pipeline_layout != vk::PipelineLayout::null() {
                self.device
                    .destroy_pipeline_layout(self.mark_pipeline_layout, None);
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                self.device
                    .destroy_descriptor_pool(self.descriptor_pool, None);
            }
            if self.raster_set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.raster_set_layout, None);
            }
            if self.alloc_set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.alloc_set_layout, None);
            }
            if self.mark_set_layout != vk::DescriptorSetLayout::null() {
                self.device
                    .destroy_descriptor_set_layout(self.mark_set_layout, None);
            }
        }
        if let Some(mut buf) = self.raster_indirect_buf.take() {
            buf.destroy(self.device);
        }
        if let Some(mut buf) = self.clear_indirect_buf.take() {
            buf.destroy(self.device);
        }
        if let Some(mut buf) = self.state_buf.take() {
            buf.destroy(self.device);
        }
        if let Some(mut buf) = self.dirty_tasks_buf.take() {
            buf.destroy(self.device);
        }
        if let Some(mut buf) = self.free_slots_buf.take() {
            buf.destroy(self.device);
        }
        if let Some(mut buf) = self.phys_meta_buf.take() {
            buf.destroy(self.device);
        }
        for mut buf in self.views_bufs.drain(..) {
            buf.destroy(self.device);
        }
        if let Some(mut img) = self.page_table.take() {
            img.destroy(self.device);
        }
        if let Some(mut pool) = self.physical_pool.take() {
            pool.destroy(self.device);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsmPlanIds {
    pub physical_pool_canvas: CanvasId,
    pub mark_pages_pass: usize,
    pub page_alloc_pass: usize,
    pub raster_pass: usize,
}

pub struct VsmPart {
    config: VsmPageTableConfig,
    physical_pool: VsmPhysicalPagePool,
    page_table: GpuImage,
    phys_meta_buf: GpuBuffer,
    free_slots_buf: GpuBuffer,
    dirty_tasks_buf: GpuBuffer,
    state_buf: GpuBuffer,
    clear_indirect_buf: GpuBuffer,
    raster_indirect_buf: GpuBuffer,
    descriptor_pool: vk::DescriptorPool,
    mark_set_layout: vk::DescriptorSetLayout,
    alloc_set_layout: vk::DescriptorSetLayout,
    raster_set_layout: vk::DescriptorSetLayout,
    frame_slots: [VsmFrameSlot; VSM_FRAMES_IN_FLIGHT],
    prepared_slot: usize,
    next_prepare_slot: usize,
    record_cursor: AtomicUsize,
    mark_pipeline_layout: vk::PipelineLayout,
    alloc_pipeline_layout: vk::PipelineLayout,
    raster_pipeline_layout: vk::PipelineLayout,
    mark_pipeline: vk::Pipeline,
    alloc_pipeline: vk::Pipeline,
    clear_pipeline: vk::Pipeline,
    raster_pipeline: vk::Pipeline,
    prev_view_projs: Vec<Mat4>,
    prev_active: Vec<bool>,
    active_local_lights: u32,
    initialized: bool,
}

impl VsmPart {
    pub fn attach_to_plan(
        plan: &mut StrategyFramePlan,
        config: &VsmPageTableConfig,
    ) -> Result<VsmPlanIds, VsmError> {
        config.validate()?;
        let atlas_w = config.atlas_width().max(1);
        let atlas_h = config.atlas_height().max(1);
        let physical_pool_canvas = plan.add_canvas(CanvasDesc {
            name: "vsm_physical_pool".to_owned(),
            format: CanvasFormat::D32Float,
            dimension: CanvasDimension::D2,
            extent: CanvasExtent::Absolute {
                width: atlas_w,
                height: atlas_h,
            },
            msaa_samples: 1,
            mip_levels: 1,
            lifetime: CanvasLifetime::History,
            usage: CanvasUsage::DEPTH_STENCIL_ATTACHMENT | CanvasUsage::SAMPLED,
        });

        let mark_pages_pass = plan.passes.len();
        plan.add_pass(PassDesc {
            name: PASS_NAME_VSM_MARK_PAGES.to_owned(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });
        plan.set_pass_queue_hint(PASS_NAME_VSM_MARK_PAGES, PassQueueHint::AsyncCompute);

        let page_alloc_pass = plan.passes.len();
        plan.add_pass(PassDesc {
            name: PASS_NAME_VSM_PAGE_ALLOC.to_owned(),
            kind: PassKind::Compute,
            accesses: Vec::new(),
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: None,
            side_effect: true,
            capture_output: false,
            commands: Vec::new(),
        });

        let raster_pass = plan.passes.len();
        plan.add_pass(PassDesc {
            name: PASS_NAME_VSM_RASTER.to_owned(),
            kind: PassKind::Graphics,
            accesses: vec![PassResourceBinding {
                canvas: physical_pool_canvas,
                access: PassResourceAccess::DepthStencilWrite,
            }],
            buffer_accesses: Vec::new(),
            color_attachments: Vec::new(),
            depth_stencil_attachment: Some(DepthStencilAttachmentDesc {
                canvas: physical_pool_canvas,
                depth_load_op: LoadOp::Clear(if config.reverse_z { 0.0 } else { 1.0 }),
                depth_store_op: StoreOp::Store,
                stencil_load_op: LoadOp::DontCare,
                stencil_store_op: StoreOp::DontCare,
                read_only: false,
            }),
            side_effect: false,
            capture_output: false,
            commands: Vec::new(),
        });

        Ok(VsmPlanIds {
            physical_pool_canvas,
            mark_pages_pass,
            page_alloc_pass,
            raster_pass,
        })
    }

    pub fn new(ctx: &DeviceContext, config: VsmPageTableConfig) -> Result<Self, VsmError> {
        Self::with_pipeline_cache(ctx, config, vk::PipelineCache::null())
    }

    pub fn with_pipeline_cache(
        ctx: &DeviceContext,
        config: VsmPageTableConfig,
        pipeline_cache: vk::PipelineCache,
    ) -> Result<Self, VsmError> {
        config.validate()?;
        let device = &ctx.device;
        let total_layers = config.total_layers();
        let pool_cap = config.physical_page_capacity() as usize;

        let mut guard = VsmInitGuard::new(device);

        guard.physical_pool = Some(VsmPhysicalPagePool::new(ctx, &config)?);
        guard.page_table = Some(GpuImage::new(
            ctx,
            ImageDesc {
                width: config.page_table_dim,
                height: config.page_table_dim,
                mip_levels: 1,
                array_layers: total_layers,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R32_UINT,
                usage: vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                view_type: vk::ImageViewType::TYPE_2D_ARRAY,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?);

        let host_props =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

        let views_bytes = (total_layers as u64) * (std::mem::size_of::<VsmViewGpu>() as u64);
        for _ in 0..VSM_FRAMES_IN_FLIGHT {
            let views_buf = GpuBuffer::new(
                ctx,
                views_bytes.max(64),
                vk::BufferUsageFlags::STORAGE_BUFFER,
                host_props,
            )?;
            guard.views_bufs.push(views_buf);
        }

        let meta_bytes = (pool_cap as u64) * (std::mem::size_of::<VsmPhysicalMetaGpu>() as u64);
        let phys_meta_buf = GpuBuffer::new(
            ctx,
            meta_bytes.max(64),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            host_props,
        )?;
        let init_meta = vec![
            VsmPhysicalMetaGpu {
                owner_packed: VSM_INVALID_OWNER,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };
            pool_cap
        ];
        phys_meta_buf.write_bytes(device, bytemuck::cast_slice(&init_meta))?;
        guard.phys_meta_buf = Some(phys_meta_buf);

        let free_ring_cap = pool_cap.saturating_mul(2);
        let free_slots_bytes = (free_ring_cap as u64) * (std::mem::size_of::<u32>() as u64);
        let free_slots_buf = GpuBuffer::new(
            ctx,
            free_slots_bytes.max(64),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            host_props,
        )?;
        let mut init_free_slots = vec![0_u32; free_ring_cap];
        for (idx, slot) in init_free_slots.iter_mut().take(pool_cap).enumerate() {
            *slot = idx as u32;
        }
        free_slots_buf.write_bytes(device, bytemuck::cast_slice(&init_free_slots))?;
        guard.free_slots_buf = Some(free_slots_buf);

        let dirty_bytes = (config.max_dirty_pages_per_frame as u64)
            * (std::mem::size_of::<VsmDirtyPageTaskGpu>() as u64);
        guard.dirty_tasks_buf = Some(GpuBuffer::new(
            ctx,
            dirty_bytes.max(64),
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            host_props,
        )?);

        let state_buf = GpuBuffer::new(
            ctx,
            std::mem::size_of::<VsmAllocatorStateGpu>() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            host_props,
        )?;
        let init_state = VsmAllocatorStateGpu {
            alloc_cursor: 0,
            requested_pages: 0,
            cached_hit_pages: 0,
            dirty_pages: 0,
            evicted_pages: 0,
            dropped_pages: 0,
            free_head: 0,
            free_tail: pool_cap as u32,
            free_pop_limit: pool_cap as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        state_buf.write_bytes(device, bytemuck::bytes_of(&init_state))?;
        guard.state_buf = Some(state_buf);

        guard.clear_indirect_buf = Some(GpuBuffer::new(
            ctx,
            std::mem::size_of::<DrawIndirectCmdGpu>() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
            host_props,
        )?);

        guard.raster_indirect_buf = Some(GpuBuffer::new(
            ctx,
            std::mem::size_of::<DrawIndexedIndirectCmdGpu>() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST,
            host_props,
        )?);

        let mark_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        guard.mark_set_layout = create_set_layout(device, &mark_bindings)?;

        let alloc_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(6)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        guard.alloc_set_layout = create_set_layout(device, &alloc_bindings)?;

        let raster_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
        ];
        guard.raster_set_layout = create_set_layout(device, &raster_bindings)?;

        let frames_u32 = VSM_FRAMES_IN_FLIGHT as u32;
        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(frames_u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(2 * frames_u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(12 * frames_u32),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(3 * frames_u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: pool_info references valid stack-allocated pool_sizes.
        guard.descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };

        let mut layouts = Vec::with_capacity(3 * VSM_FRAMES_IN_FLIGHT);
        for _ in 0..VSM_FRAMES_IN_FLIGHT {
            layouts.push(guard.mark_set_layout);
            layouts.push(guard.alloc_set_layout);
            layouts.push(guard.raster_set_layout);
        }
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(guard.descriptor_pool)
            .set_layouts(&layouts);
        // SAFETY: descriptor_pool and layouts are valid handles created above.
        let sets = unsafe { device.allocate_descriptor_sets(&alloc_info)? };

        {
            let page_table_ref = guard
                .page_table
                .as_ref()
                .expect("page_table initialized above");
            let phys_meta_ref = guard
                .phys_meta_buf
                .as_ref()
                .expect("phys_meta_buf initialized above");
            let free_slots_ref = guard
                .free_slots_buf
                .as_ref()
                .expect("free_slots_buf initialized above");
            let dirty_tasks_ref = guard
                .dirty_tasks_buf
                .as_ref()
                .expect("dirty_tasks_buf initialized above");
            let state_ref = guard
                .state_buf
                .as_ref()
                .expect("state_buf initialized above");
            let clear_ind_ref = guard
                .clear_indirect_buf
                .as_ref()
                .expect("clear_indirect_buf initialized above");
            let raster_ind_ref = guard
                .raster_indirect_buf
                .as_ref()
                .expect("raster_indirect_buf initialized above");
            for (slot_idx, views_buf) in guard
                .views_bufs
                .iter()
                .enumerate()
                .take(VSM_FRAMES_IN_FLIGHT)
            {
                let base = slot_idx * 3;
                write_static_descriptors(
                    device,
                    sets[base],
                    sets[base + 1],
                    sets[base + 2],
                    page_table_ref,
                    views_buf,
                    phys_meta_ref,
                    free_slots_ref,
                    dirty_tasks_ref,
                    state_ref,
                    clear_ind_ref,
                    raster_ind_ref,
                );
            }
        }

        guard.mark_pipeline_layout = create_pipeline_layout(
            device,
            guard.mark_set_layout,
            vk::ShaderStageFlags::COMPUTE,
            std::mem::size_of::<MarkPagesPush>() as u32,
        )?;
        guard.alloc_pipeline_layout = create_pipeline_layout(
            device,
            guard.alloc_set_layout,
            vk::ShaderStageFlags::COMPUTE,
            std::mem::size_of::<PageAllocPush>() as u32,
        )?;
        guard.raster_pipeline_layout = create_pipeline_layout(
            device,
            guard.raster_set_layout,
            vk::ShaderStageFlags::VERTEX,
            std::mem::size_of::<RasterPush>() as u32,
        )?;

        guard.mark_pipeline = create_compute_pipeline(
            device,
            guard.mark_pipeline_layout,
            vsm_spv::VSM_MARK_PAGES_COMP_SPV,
            pipeline_cache,
        )?;
        guard.alloc_pipeline = create_compute_pipeline(
            device,
            guard.alloc_pipeline_layout,
            vsm_spv::VSM_PAGE_ALLOC_COMP_SPV,
            pipeline_cache,
        )?;
        guard.clear_pipeline = create_raster_pipeline(
            device,
            guard.raster_pipeline_layout,
            vk::CompareOp::ALWAYS,
            pipeline_cache,
        )?;
        let depth_compare = if config.reverse_z {
            vk::CompareOp::GREATER_OR_EQUAL
        } else {
            vk::CompareOp::LESS_OR_EQUAL
        };
        guard.raster_pipeline = create_raster_pipeline(
            device,
            guard.raster_pipeline_layout,
            depth_compare,
            pipeline_cache,
        )?;

        initialize_gpu_images(
            ctx,
            guard
                .page_table
                .as_ref()
                .expect("page_table initialized above"),
            guard
                .physical_pool
                .as_ref()
                .expect("physical_pool initialized above"),
            config.reverse_z,
        )?;

        let mut views_iter = guard.views_bufs.drain(..);
        let frame_slots = std::array::from_fn(|slot_idx| {
            let base = slot_idx * 3;
            VsmFrameSlot {
                views_buf: views_iter.next().expect("views_buf per frame slot"),
                mark_set: sets[base],
                alloc_set: sets[base + 1],
                raster_set: sets[base + 2],
            }
        });

        let physical_pool = guard
            .physical_pool
            .take()
            .expect("physical_pool initialized above");
        let page_table = guard
            .page_table
            .take()
            .expect("page_table initialized above");
        let phys_meta_buf = guard
            .phys_meta_buf
            .take()
            .expect("phys_meta_buf initialized above");
        let free_slots_buf = guard
            .free_slots_buf
            .take()
            .expect("free_slots_buf initialized above");
        let dirty_tasks_buf = guard
            .dirty_tasks_buf
            .take()
            .expect("dirty_tasks_buf initialized above");
        let state_buf = guard.state_buf.take().expect("state_buf initialized above");
        let clear_indirect_buf = guard
            .clear_indirect_buf
            .take()
            .expect("clear_indirect_buf initialized above");
        let raster_indirect_buf = guard
            .raster_indirect_buf
            .take()
            .expect("raster_indirect_buf initialized above");

        let descriptor_pool =
            std::mem::replace(&mut guard.descriptor_pool, vk::DescriptorPool::null());
        let mark_set_layout =
            std::mem::replace(&mut guard.mark_set_layout, vk::DescriptorSetLayout::null());
        let alloc_set_layout =
            std::mem::replace(&mut guard.alloc_set_layout, vk::DescriptorSetLayout::null());
        let raster_set_layout = std::mem::replace(
            &mut guard.raster_set_layout,
            vk::DescriptorSetLayout::null(),
        );
        let mark_pipeline_layout =
            std::mem::replace(&mut guard.mark_pipeline_layout, vk::PipelineLayout::null());
        let alloc_pipeline_layout =
            std::mem::replace(&mut guard.alloc_pipeline_layout, vk::PipelineLayout::null());
        let raster_pipeline_layout = std::mem::replace(
            &mut guard.raster_pipeline_layout,
            vk::PipelineLayout::null(),
        );
        let mark_pipeline = std::mem::replace(&mut guard.mark_pipeline, vk::Pipeline::null());
        let alloc_pipeline = std::mem::replace(&mut guard.alloc_pipeline, vk::Pipeline::null());
        let clear_pipeline = std::mem::replace(&mut guard.clear_pipeline, vk::Pipeline::null());
        let raster_pipeline = std::mem::replace(&mut guard.raster_pipeline, vk::Pipeline::null());

        let total_usize = total_layers as usize;
        Ok(Self {
            config,
            physical_pool,
            page_table,
            phys_meta_buf,
            free_slots_buf,
            dirty_tasks_buf,
            state_buf,
            clear_indirect_buf,
            raster_indirect_buf,
            descriptor_pool,
            mark_set_layout,
            alloc_set_layout,
            raster_set_layout,
            frame_slots,
            prepared_slot: 0,
            next_prepare_slot: 0,
            record_cursor: AtomicUsize::new(0),
            mark_pipeline_layout,
            alloc_pipeline_layout,
            raster_pipeline_layout,
            mark_pipeline,
            alloc_pipeline,
            clear_pipeline,
            raster_pipeline,
            prev_view_projs: vec![Mat4::ZERO; total_usize],
            prev_active: vec![false; total_usize],
            active_local_lights: 0,
            initialized: false,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &VsmPageTableConfig {
        &self.config
    }

    #[must_use]
    pub const fn page_table_image(&self) -> &GpuImage {
        &self.page_table
    }

    #[must_use]
    pub const fn physical_pool(&self) -> &VsmPhysicalPagePool {
        &self.physical_pool
    }

    pub fn prepare_frame(
        &mut self,
        device: &ash::Device,
        input: &VsmFrameInput<'_>,
    ) -> Result<Vec<VsmClipmapLevel>, VsmError> {
        if input.local_lights.len() > self.config.max_local_lights as usize {
            return Err(VsmError::InvalidConfig(format!(
                "local_lights count {} exceeds max_local_lights {}",
                input.local_lights.len(),
                self.config.max_local_lights
            )));
        }

        let clipmaps = VsmClipmapLevel::build_sun_clipmaps(
            &self.config,
            input.sun_direction,
            input.sun_focus_center,
        );
        let total_layers = self.config.total_layers() as usize;
        let mut views = vec![VsmViewGpu::zeroed(); total_layers];

        for clip in &clipmaps {
            let idx = clip.layer_index as usize;
            let changed = !self.initialized
                || input.force_invalidate_all
                || !self.prev_active[idx]
                || !mat4_approx_eq(self.prev_view_projs[idx], clip.view_proj);
            views[idx] = VsmViewGpu {
                view_proj: clip.view_proj.to_cols_array_2d(),
                view_kind: 0,
                layer_index: clip.layer_index,
                invalidate: u32::from(changed),
                active: 1,
            };
            self.prev_view_projs[idx] = clip.view_proj;
            self.prev_active[idx] = true;
        }

        let local_base = self.config.sun_clipmap_levels as usize;
        for local_idx in 0..(self.config.max_local_lights as usize) {
            let layer_idx = local_base + local_idx;
            if let Some(light) = input.local_lights.get(local_idx) {
                let changed = !self.initialized
                    || input.force_invalidate_all
                    || light.invalidate
                    || !self.prev_active[layer_idx]
                    || !mat4_approx_eq(self.prev_view_projs[layer_idx], light.view_proj);
                views[layer_idx] = VsmViewGpu {
                    view_proj: light.view_proj.to_cols_array_2d(),
                    view_kind: 1,
                    layer_index: layer_idx as u32,
                    invalidate: u32::from(changed),
                    active: 1,
                };
                self.prev_view_projs[layer_idx] = light.view_proj;
                self.prev_active[layer_idx] = true;
            } else {
                views[layer_idx] = VsmViewGpu {
                    view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                    view_kind: 1,
                    layer_index: layer_idx as u32,
                    invalidate: u32::from(self.prev_active[layer_idx]),
                    active: 0,
                };
                self.prev_view_projs[layer_idx] = Mat4::ZERO;
                self.prev_active[layer_idx] = false;
            }
        }

        let slot_idx = self.next_prepare_slot;
        self.frame_slots[slot_idx]
            .views_buf
            .write_bytes(device, bytemuck::cast_slice(&views))?;
        self.prepared_slot = slot_idx;
        self.next_prepare_slot = (slot_idx + 1) % VSM_FRAMES_IN_FLIGHT;
        self.active_local_lights = input.local_lights.len() as u32;
        self.initialized = true;
        Ok(clipmaps)
    }

    pub fn record_commands(
        &self,
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        input: &VsmFrameInput<'_>,
    ) {
        let ds_slot = self.record_cursor.fetch_add(1, Ordering::Relaxed) % VSM_FRAMES_IN_FLIGHT;
        let slot = &self.frame_slots[ds_slot];
        let views_buf = &self.frame_slots[self.prepared_slot].views_buf;

        let depth_img_info = vk::DescriptorImageInfo::default()
            .image_view(input.depth_image_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let views_buf_info = vk::DescriptorBufferInfo::default()
            .buffer(views_buf.buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let pos_buf_info = vk::DescriptorBufferInfo::default()
            .buffer(input.geometry.positions_buffer)
            .offset(0)
            .range(input.geometry.positions_size);
        let model_buf_info = vk::DescriptorBufferInfo::default()
            .buffer(input.geometry.models_buffer)
            .offset(0)
            .range(input.geometry.models_size);
        let dynamic_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(slot.mark_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&depth_img_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(slot.mark_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&views_buf_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(slot.alloc_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&views_buf_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(slot.raster_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&views_buf_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(slot.raster_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&pos_buf_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(slot.raster_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&model_buf_info)),
        ];
        // SAFETY: Per-frame ring descriptor sets are isolated across frames in flight and all handles are valid.
        unsafe {
            device.update_descriptor_sets(&dynamic_writes, &[]);
        }

        cmd_pipeline_buffer_barriers(
            device,
            cmd,
            &[
                BufferBarrierDesc {
                    buffer: self.state_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE
                        | vk::AccessFlags2::TRANSFER_READ
                        | vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.clear_indirect_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::DRAW_INDIRECT
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::INDIRECT_COMMAND_READ
                        | vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.raster_indirect_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::DRAW_INDIRECT
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::INDIRECT_COMMAND_READ
                        | vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.dirty_tasks_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::VERTEX_SHADER
                        | vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.phys_meta_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.free_slots_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
        );

        let reset_counters = [0_u32; 5];
        let reset_clear_cmd = DrawIndirectCmdGpu {
            vertex_count: 6,
            instance_count: 0,
            first_vertex: 0,
            first_instance: 0,
        };
        let reset_raster_cmd = DrawIndexedIndirectCmdGpu {
            index_count: input.geometry.index_count,
            instance_count: 0,
            first_index: 0,
            vertex_offset: 0,
            first_instance: 0,
        };

        // SAFETY: Command buffer is in recording state and target buffers have TRANSFER_DST usage.
        unsafe {
            device.cmd_update_buffer(
                cmd,
                self.state_buf.buffer,
                4,
                bytemuck::cast_slice(&reset_counters),
            );
            device.cmd_update_buffer(
                cmd,
                self.clear_indirect_buf.buffer,
                0,
                bytemuck::bytes_of(&reset_clear_cmd),
            );
            device.cmd_update_buffer(
                cmd,
                self.raster_indirect_buf.buffer,
                0,
                bytemuck::bytes_of(&reset_raster_cmd),
            );
        }

        cmd_pipeline_buffer_barriers(
            device,
            cmd,
            &[
                BufferBarrierDesc {
                    buffer: self.state_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.clear_indirect_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.raster_indirect_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
        );

        let mark_push = MarkPagesPush {
            inv_view_proj: input.camera_inv_view_proj.to_cols_array_2d(),
            depth_width: input.depth_width,
            depth_height: input.depth_height,
            clipmap_count: self.config.sun_clipmap_levels,
            local_light_count: self.active_local_lights,
            page_table_dim: self.config.page_table_dim,
            reverse_z: u32::from(self.config.reverse_z),
            _pad0: 0,
            _pad1: 0,
        };
        let mark_groups_x = input.depth_width.div_ceil(8).max(1);
        let mark_groups_y = input.depth_height.div_ceil(8).max(1);

        // SAFETY: Compute pipeline, layout, descriptor set, and push constants match shader interface.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.mark_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.mark_pipeline_layout,
                0,
                &[slot.mark_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.mark_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&mark_push),
            );
            device.cmd_dispatch(cmd, mark_groups_x, mark_groups_y, 1);
        }

        cmd_transition_image(
            device,
            cmd,
            ImageBarrierDesc {
                image: self.page_table.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: self.config.total_layers(),
            },
        );

        let alloc_push_pass_a = PageAllocPush {
            page_table_dim: self.config.page_table_dim,
            total_layers: self.config.total_layers(),
            pool_pages_x: self.config.physical_pool_pages_x,
            pool_pages_y: self.config.physical_pool_pages_y,
            max_dirty_pages: self.config.max_dirty_pages_per_frame,
            index_count: input.geometry.index_count,
            mesh_instance_count: input.geometry.mesh_instance_count.max(1),
            phase: 0,
        };
        let alloc_push_pass_b = PageAllocPush {
            phase: 1,
            ..alloc_push_pass_a
        };
        let alloc_groups = self.config.page_table_dim.div_ceil(8).max(1);

        // SAFETY: Compute pipeline, layout, descriptor set, and push constants match Pass A shader interface.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.alloc_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.alloc_pipeline_layout,
                0,
                &[slot.alloc_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.alloc_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&alloc_push_pass_a),
            );
            device.cmd_dispatch(cmd, alloc_groups, alloc_groups, self.config.total_layers());
        }

        cmd_transition_image(
            device,
            cmd,
            ImageBarrierDesc {
                image: self.page_table.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::GENERAL,
                mip_levels: 1,
                array_layers: self.config.total_layers(),
            },
        );

        cmd_pipeline_buffer_barriers(
            device,
            cmd,
            &[
                BufferBarrierDesc {
                    buffer: self.phys_meta_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.free_slots_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.state_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
        );

        let snapshot_copy = vk::BufferCopy {
            src_offset: 28,
            dst_offset: 32,
            size: 4,
        };
        // SAFETY: state_buf has TRANSFER_SRC | TRANSFER_DST usage and src/dst ranges [28..32) and [32..36) do not overlap.
        unsafe {
            device.cmd_copy_buffer(
                cmd,
                self.state_buf.buffer,
                self.state_buf.buffer,
                std::slice::from_ref(&snapshot_copy),
            );
        }

        cmd_pipeline_buffer_barriers(
            device,
            cmd,
            &[BufferBarrierDesc {
                buffer: self.state_buf.buffer,
                src_stage: vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                    | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
        );

        // SAFETY: Compute pipeline, layout, descriptor set, and push constants match Pass B shader interface.
        unsafe {
            device.cmd_push_constants(
                cmd,
                self.alloc_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&alloc_push_pass_b),
            );
            device.cmd_dispatch(cmd, alloc_groups, alloc_groups, self.config.total_layers());
        }

        cmd_pipeline_buffer_barriers(
            device,
            cmd,
            &[
                BufferBarrierDesc {
                    buffer: self.dirty_tasks_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::VERTEX_SHADER
                        | vk::PipelineStageFlags2::HOST,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.clear_indirect_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::DRAW_INDIRECT,
                    dst_access: vk::AccessFlags2::INDIRECT_COMMAND_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.raster_indirect_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::DRAW_INDIRECT,
                    dst_access: vk::AccessFlags2::INDIRECT_COMMAND_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrierDesc {
                    buffer: self.state_buf.buffer,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::HOST | vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::HOST_READ | vk::AccessFlags2::TRANSFER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
        );

        cmd_transition_image(
            device,
            cmd,
            ImageBarrierDesc {
                image: self.physical_pool.atlas.image,
                aspect: vk::ImageAspectFlags::DEPTH,
                src_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COMPUTE_SHADER
                    | vk::PipelineStageFlags2::TRANSFER,
                src_access: vk::AccessFlags2::SHADER_SAMPLED_READ | vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                dst_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                old_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                new_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                mip_levels: 1,
                array_layers: 1,
            },
        );

        let atlas_w = self.physical_pool.atlas_width();
        let atlas_h = self.physical_pool.atlas_height();
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(self.physical_pool.atlas.view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let rendering_info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: atlas_w,
                    height: atlas_h,
                },
            })
            .layer_count(1)
            .depth_attachment(&depth_attachment);

        let viewport = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: atlas_w as f32,
            height: atlas_h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: atlas_w,
                height: atlas_h,
            },
        };

        let clear_depth = if self.config.reverse_z { 0.0 } else { 1.0 };
        let clear_push = RasterPush {
            page_table_dim: self.config.page_table_dim,
            pool_pages_x: self.config.physical_pool_pages_x,
            pool_pages_y: self.config.physical_pool_pages_y,
            page_size: self.config.page_size,
            mesh_instance_count: input.geometry.mesh_instance_count.max(1),
            clear_mode: 1,
            clear_depth,
            _pad0: 0,
        };
        let raster_push = RasterPush {
            clear_mode: 0,
            ..clear_push
        };

        // SAFETY: Dynamic rendering attachment, pipelines, indirect buffers, and index buffer are valid.
        unsafe {
            device.cmd_begin_rendering(cmd, &rendering_info);
            device.cmd_set_viewport(cmd, 0, &[viewport]);
            device.cmd_set_scissor(cmd, 0, &[scissor]);

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.clear_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.raster_pipeline_layout,
                0,
                &[slot.raster_set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                self.raster_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&clear_push),
            );
            device.cmd_draw_indirect(
                cmd,
                self.clear_indirect_buf.buffer,
                0,
                1,
                std::mem::size_of::<DrawIndirectCmdGpu>() as u32,
            );

            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.raster_pipeline);
            device.cmd_push_constants(
                cmd,
                self.raster_pipeline_layout,
                vk::ShaderStageFlags::VERTEX,
                0,
                bytemuck::bytes_of(&raster_push),
            );
            device.cmd_bind_index_buffer(
                cmd,
                input.geometry.index_buffer,
                0,
                input.geometry.index_type,
            );
            device.cmd_draw_indexed_indirect(
                cmd,
                self.raster_indirect_buf.buffer,
                0,
                1,
                std::mem::size_of::<DrawIndexedIndirectCmdGpu>() as u32,
            );
            device.cmd_end_rendering(cmd);
        }

        cmd_transition_images(
            device,
            cmd,
            &[
                ImageBarrierDesc {
                    image: self.physical_pool.atlas.image,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    src_stage: vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                    src_access: vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                    dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ
                        | vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
                ImageBarrierDesc {
                    image: self.page_table.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE
                        | vk::AccessFlags2::SHADER_SAMPLED_READ
                        | vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::GENERAL,
                    new_layout: vk::ImageLayout::GENERAL,
                    mip_levels: 1,
                    array_layers: self.config.total_layers(),
                },
            ],
        );
    }

    pub fn read_stats(&self, device: &ash::Device) -> Result<VsmFrameStats, VsmError> {
        let bytes = self
            .state_buf
            .read_bytes(device, std::mem::size_of::<VsmAllocatorStateGpu>())?;
        let raw: VsmAllocatorStateGpu = *bytemuck::from_bytes(&bytes);
        Ok(VsmFrameStats {
            alloc_cursor: raw.alloc_cursor,
            requested_pages: raw.requested_pages,
            cached_hit_pages: raw.cached_hit_pages,
            dirty_pages: raw.dirty_pages,
            evicted_pages: raw.evicted_pages,
            dropped_pages: raw.dropped_pages,
        })
    }

    pub fn read_dirty_tasks(
        &self,
        device: &ash::Device,
        count: u32,
    ) -> Result<Vec<VsmDirtyPageTask>, VsmError> {
        let clamped = count.min(self.config.max_dirty_pages_per_frame) as usize;
        if clamped == 0 {
            return Ok(Vec::new());
        }
        let byte_len = clamped * std::mem::size_of::<VsmDirtyPageTaskGpu>();
        let bytes = self.dirty_tasks_buf.read_bytes(device, byte_len)?;
        let gpu_tasks: &[VsmDirtyPageTaskGpu] = bytemuck::cast_slice(&bytes);
        Ok(gpu_tasks
            .iter()
            .map(|t| VsmDirtyPageTask {
                virtual_x: t.virtual_x,
                virtual_y: t.virtual_y,
                layer: t.layer,
                phys_x: t.phys_x,
                phys_y: t.phys_y,
            })
            .collect())
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        // SAFETY: Caller guarantees GPU work referencing VsmPart resources has completed.
        unsafe {
            if self.raster_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.raster_pipeline, None);
                self.raster_pipeline = vk::Pipeline::null();
            }
            if self.clear_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.clear_pipeline, None);
                self.clear_pipeline = vk::Pipeline::null();
            }
            if self.alloc_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.alloc_pipeline, None);
                self.alloc_pipeline = vk::Pipeline::null();
            }
            if self.mark_pipeline != vk::Pipeline::null() {
                device.destroy_pipeline(self.mark_pipeline, None);
                self.mark_pipeline = vk::Pipeline::null();
            }
            if self.raster_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.raster_pipeline_layout, None);
                self.raster_pipeline_layout = vk::PipelineLayout::null();
            }
            if self.alloc_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.alloc_pipeline_layout, None);
                self.alloc_pipeline_layout = vk::PipelineLayout::null();
            }
            if self.mark_pipeline_layout != vk::PipelineLayout::null() {
                device.destroy_pipeline_layout(self.mark_pipeline_layout, None);
                self.mark_pipeline_layout = vk::PipelineLayout::null();
            }
            if self.descriptor_pool != vk::DescriptorPool::null() {
                device.destroy_descriptor_pool(self.descriptor_pool, None);
                self.descriptor_pool = vk::DescriptorPool::null();
            }
            if self.raster_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.raster_set_layout, None);
                self.raster_set_layout = vk::DescriptorSetLayout::null();
            }
            if self.alloc_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.alloc_set_layout, None);
                self.alloc_set_layout = vk::DescriptorSetLayout::null();
            }
            if self.mark_set_layout != vk::DescriptorSetLayout::null() {
                device.destroy_descriptor_set_layout(self.mark_set_layout, None);
                self.mark_set_layout = vk::DescriptorSetLayout::null();
            }
        }
        self.raster_indirect_buf.destroy(device);
        self.clear_indirect_buf.destroy(device);
        self.state_buf.destroy(device);
        self.dirty_tasks_buf.destroy(device);
        self.free_slots_buf.destroy(device);
        self.phys_meta_buf.destroy(device);
        for slot in &mut self.frame_slots {
            slot.views_buf.destroy(device);
        }
        self.page_table.destroy(device);
        self.physical_pool.destroy(device);
    }
}

fn mat4_approx_eq(a: Mat4, b: Mat4) -> bool {
    let aa = a.to_cols_array();
    let bb = b.to_cols_array();
    aa.iter()
        .zip(bb.iter())
        .all(|(x, y)| (*x - *y).abs() <= 1e-5)
}

fn create_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> Result<vk::DescriptorSetLayout, VsmError> {
    let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
    // SAFETY: bindings slice lives for the duration of the create call.
    let layout = unsafe { device.create_descriptor_set_layout(&info, None)? };
    Ok(layout)
}

fn create_pipeline_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_stage: vk::ShaderStageFlags,
    push_size: u32,
) -> Result<vk::PipelineLayout, VsmError> {
    let push_range = vk::PushConstantRange::default()
        .stage_flags(push_stage)
        .offset(0)
        .size(push_size);
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_range));
    // SAFETY: set_layout and push_range live for the duration of the create call.
    let layout = unsafe { device.create_pipeline_layout(&info, None)? };
    Ok(layout)
}

fn create_shader_module_words(
    device: &ash::Device,
    words: &[u32],
) -> Result<vk::ShaderModule, VsmError> {
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: words is valid SPIR-V compiled by slangc.
    let module = unsafe { device.create_shader_module(&info, None)? };
    Ok(module)
}

fn create_compute_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spv_words: &[u32],
    pipeline_cache: vk::PipelineCache,
) -> Result<vk::Pipeline, VsmError> {
    let module = create_shader_module_words(device, spv_words)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: module, layout, and pipeline_cache are valid Vulkan handles (or null cache).
    let res = unsafe { device.create_compute_pipelines(pipeline_cache, &[info], None) };
    // SAFETY: shader module is no longer needed after pipeline creation.
    unsafe { device.destroy_shader_module(module, None) };
    match res {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, err)) => Err(VsmError::Vulkan(err)),
    }
}

fn create_raster_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    depth_compare_op: vk::CompareOp,
    pipeline_cache: vk::PipelineCache,
) -> Result<vk::Pipeline, VsmError> {
    let vert_mod = create_shader_module_words(device, vsm_spv::VSM_RASTER_VERT_SPV)?;
    let frag_mod = match create_shader_module_words(device, vsm_spv::VSM_RASTER_FRAG_SPV) {
        Ok(m) => m,
        Err(err) => {
            // SAFETY: vert_mod was created above and is cleaned up on error.
            unsafe { device.destroy_shader_module(vert_mod, None) };
            return Err(err);
        }
    };

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vert_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(frag_mod)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(depth_compare_op);
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default();
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().depth_attachment_format(vk::Format::D32_SFLOAT);

    let pipeline_info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    // SAFETY: All pipeline state structs, pipeline_cache, and shader modules remain valid for this call.
    let res = unsafe { device.create_graphics_pipelines(pipeline_cache, &[pipeline_info], None) };
    // SAFETY: Shader modules are destroyed after pipeline creation.
    unsafe {
        device.destroy_shader_module(frag_mod, None);
        device.destroy_shader_module(vert_mod, None);
    }
    match res {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, err)) => Err(VsmError::Vulkan(err)),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "binds static VSM descriptor resources in one batch"
)]
fn write_static_descriptors(
    device: &ash::Device,
    mark_set: vk::DescriptorSet,
    alloc_set: vk::DescriptorSet,
    raster_set: vk::DescriptorSet,
    page_table: &GpuImage,
    views_buf: &GpuBuffer,
    phys_meta_buf: &GpuBuffer,
    free_slots_buf: &GpuBuffer,
    dirty_tasks_buf: &GpuBuffer,
    state_buf: &GpuBuffer,
    clear_indirect_buf: &GpuBuffer,
    raster_indirect_buf: &GpuBuffer,
) {
    let page_table_info = vk::DescriptorImageInfo::default()
        .image_view(page_table.view)
        .image_layout(vk::ImageLayout::GENERAL);
    let views_info = vk::DescriptorBufferInfo::default()
        .buffer(views_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let meta_info = vk::DescriptorBufferInfo::default()
        .buffer(phys_meta_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let free_slots_info = vk::DescriptorBufferInfo::default()
        .buffer(free_slots_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let dirty_info = vk::DescriptorBufferInfo::default()
        .buffer(dirty_tasks_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let state_info = vk::DescriptorBufferInfo::default()
        .buffer(state_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let clear_ind_info = vk::DescriptorBufferInfo::default()
        .buffer(clear_indirect_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    let raster_ind_info = vk::DescriptorBufferInfo::default()
        .buffer(raster_indirect_buf.buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);

    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(mark_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&views_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(mark_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&page_table_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&page_table_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&views_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&meta_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&dirty_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&state_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(5)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&clear_ind_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(6)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&raster_ind_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(alloc_set)
            .dst_binding(7)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&free_slots_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(raster_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&views_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(raster_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&dirty_info)),
    ];
    // SAFETY: All descriptor sets, image views, and buffer handles are valid.
    unsafe {
        device.update_descriptor_sets(&writes, &[]);
    }
}

fn initialize_gpu_images(
    ctx: &DeviceContext,
    page_table: &GpuImage,
    physical_pool: &VsmPhysicalPagePool,
    reverse_z: bool,
) -> Result<(), VsmError> {
    let pool_info = vk::CommandPoolCreateInfo::default()
        .flags(vk::CommandPoolCreateFlags::TRANSIENT)
        .queue_family_index(ctx.graphics_queue_family);
    // SAFETY: graphics_queue_family is a valid queue family index on ctx.device.
    let cmd_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };
    let clear_depth = if reverse_z { 0.0_f32 } else { 1.0_f32 };

    let res = submit_one_time(ctx, cmd_pool, |cmd| {
        cmd_transition_images(
            &ctx.device,
            cmd,
            &[
                ImageBarrierDesc {
                    image: page_table.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    mip_levels: 1,
                    array_layers: page_table.array_layers,
                },
                ImageBarrierDesc {
                    image: physical_pool.atlas.image,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            ],
        );

        let pt_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: page_table.array_layers,
        };
        let atlas_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let zero_color = vk::ClearColorValue { uint32: [0; 4] };
        let clear_ds = vk::ClearDepthStencilValue {
            depth: clear_depth,
            stencil: 0,
        };
        // SAFETY: Both images were transitioned to TRANSFER_DST_OPTIMAL above.
        unsafe {
            ctx.device.cmd_clear_color_image(
                cmd,
                page_table.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &zero_color,
                &[pt_range],
            );
            ctx.device.cmd_clear_depth_stencil_image(
                cmd,
                physical_pool.atlas.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &clear_ds,
                &[atlas_range],
            );
        }

        cmd_transition_images(
            &ctx.device,
            cmd,
            &[
                ImageBarrierDesc {
                    image: page_table.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                    dst_access: vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::GENERAL,
                    mip_levels: 1,
                    array_layers: page_table.array_layers,
                },
                ImageBarrierDesc {
                    image: physical_pool.atlas.image,
                    aspect: vk::ImageAspectFlags::DEPTH,
                    src_stage: vk::PipelineStageFlags2::TRANSFER,
                    src_access: vk::AccessFlags2::TRANSFER_WRITE,
                    dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER
                        | vk::PipelineStageFlags2::COMPUTE_SHADER
                        | vk::PipelineStageFlags2::TRANSFER,
                    dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ
                        | vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            ],
        );
        Ok(())
    });

    // SAFETY: submit_one_time waited for fence completion before returning.
    unsafe {
        ctx.device.destroy_command_pool(cmd_pool, None);
    }
    res?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_entry_roundtrips_flags_and_physical_coords() {
        let entry = VsmPageEntry::new(4095, 137, true, false, true, true);
        assert!(entry.is_allocated());
        assert!(!entry.is_requested());
        assert!(entry.is_dirty());
        assert!(entry.is_static_cached());
        assert_eq!(entry.physical_page_coords(), (4095, 137));
        assert_eq!(VsmPageEntry::from_raw(entry.raw()), entry);
    }

    #[test]
    fn config_validation_rejects_invalid_dimensions_and_capacity() {
        let mut cfg = VsmPageTableConfig::default();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.total_layers(), 12);
        assert_eq!(cfg.physical_page_capacity(), 256);
        assert_eq!(cfg.atlas_width(), 2048);

        cfg.page_size = 96;
        assert!(cfg.validate().is_err());

        let cfg_zero_layers = VsmPageTableConfig {
            sun_clipmap_levels: 0,
            max_local_lights: 0,
            ..VsmPageTableConfig::default()
        };
        assert!(cfg_zero_layers.validate().is_err());

        let cfg_oversized = VsmPageTableConfig {
            physical_pool_pages_x: 256,
            page_size: 128,
            ..VsmPageTableConfig::default()
        };
        assert!(cfg_oversized.validate().is_err());
    }

    #[test]
    fn sun_clipmaps_snap_within_page_and_shift_across_boundary() {
        let cfg = VsmPageTableConfig {
            page_size: 64,
            page_table_dim: 8,
            sun_clipmap_levels: 2,
            max_local_lights: 1,
            physical_pool_pages_x: 8,
            physical_pool_pages_y: 8,
            max_dirty_pages_per_frame: 64,
            clipmap_base_world_extent: 8.0,
            clipmap_depth_range: 64.0,
            reverse_z: false,
        };
        let dir = Vec3::new(0.2, -1.0, 0.1).normalize();
        let a = VsmClipmapLevel::build_sun_clipmaps(&cfg, dir, Vec3::new(0.1, 0.0, 0.1));
        let b = VsmClipmapLevel::build_sun_clipmaps(&cfg, dir, Vec3::new(0.4, 0.0, 0.2));
        assert_eq!(a.len(), 2);
        assert!(mat4_approx_eq(a[0].view_proj, b[0].view_proj));

        let c = VsmClipmapLevel::build_sun_clipmaps(&cfg, dir, Vec3::new(10.0, 0.0, 10.0));
        assert!(!mat4_approx_eq(a[0].view_proj, c[0].view_proj));
    }
}
