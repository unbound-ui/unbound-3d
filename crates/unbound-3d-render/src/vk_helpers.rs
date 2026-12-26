//! Vulkan 1.3 设备上下文抽象与底层缓冲、图像、同步屏障辅助工具。
//!
//! [`DeviceContext`] 支持两种工作模式：
//! 1. 由宿主框架（例如未来的 `unbound-3d-host`）注入既有 `ash::Device`、物理设备与图形队列；
//! 2. 由 [`crate::HeadlessRenderer`] 独立创建无头 Vulkan 1.3 设备进行离屏渲染与回归测试。

use ash::vk;

use crate::bindless::{BindlessDeviceCapabilities, probe_bindless_capabilities};
use crate::error::{RenderError, RenderResult};

/// 纯 CPU 解析实际可用的 MSAA 采样数（最高 4x，颜色或深度附件不支持时确定性回退 1x）。
#[must_use]
pub fn resolve_msaa_sample_count(
    requested: u32,
    color_counts: vk::SampleCountFlags,
    depth_counts: vk::SampleCountFlags,
) -> vk::SampleCountFlags {
    if requested < 4 {
        return vk::SampleCountFlags::TYPE_1;
    }
    let combined = color_counts & depth_counts;
    if combined.contains(vk::SampleCountFlags::TYPE_4) {
        vk::SampleCountFlags::TYPE_4
    } else {
        vk::SampleCountFlags::TYPE_1
    }
}

/// 渲染内核所需的最小外部 Vulkan 1.3 设备上下文句柄。
#[derive(Clone)]
pub struct DeviceContext {
    /// 已启用 Vulkan 1.3（`dynamic_rendering` + `synchronization2`）的逻辑设备句柄。
    pub device: ash::Device,
    /// 物理设备内存属性缓存。
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// 物理设备属性缓存（用于探测 MSAA 采样上限）。
    pub device_properties: vk::PhysicalDeviceProperties,
    /// 物理设备基础特性缓存（用于探测 `fill_mode_non_solid` / `large_points`）。
    pub device_features: vk::PhysicalDeviceFeatures,
    /// 逻辑设备是否实际启用了 `samplerAnisotropy` 特性（未显式声明时保守为 `false`，规避 VVL `01070`）。
    pub sampler_anisotropy_enabled: bool,
    /// 单轨 Vulkan 1.3 Bindless Descriptor Indexing 能力快照。
    pub bindless_caps: BindlessDeviceCapabilities,
    /// 图形与传输队列句柄。
    pub graphics_queue: vk::Queue,
    /// 图形队列族索引。
    pub graphics_queue_family: u32,
}

impl DeviceContext {
    /// 从已创建的 `ash::Instance`、`vk::PhysicalDevice`、`ash::Device` 与图形队列构建上下文。
    ///
    /// # Safety
    /// 调用方必须保证 `instance`、`physical_device`、`device` 与 `graphics_queue` 彼此匹配且在上下文存活期间有效。
    #[must_use]
    pub unsafe fn from_vulkan(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: ash::Device,
        graphics_queue: vk::Queue,
        graphics_queue_family: u32,
    ) -> Self {
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let device_properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let device_features = unsafe { instance.get_physical_device_features(physical_device) };
        let bindless_caps = unsafe { probe_bindless_capabilities(instance, physical_device) };
        Self {
            device,
            memory_properties,
            device_properties,
            device_features,
            sampler_anisotropy_enabled: false,
            bindless_caps,
            graphics_queue,
            graphics_queue_family,
        }
    }

    /// 显式声明逻辑设备是否已启用 `samplerAnisotropy` 特性（仅当物理设备同时支持时生效）。
    #[must_use]
    pub const fn with_sampler_anisotropy_enabled(mut self, enabled: bool) -> Self {
        self.sampler_anisotropy_enabled =
            enabled && self.device_features.sampler_anisotropy == vk::TRUE;
        self
    }

    /// 从宿主受控上下文构建外部设备句柄（不持有裸图形队列句柄，所有一次性提交由宿主加锁代理）。
    ///
    /// # Safety
    /// 调用方必须保证 `instance`、`physical_device` 与 `device` 彼此匹配且在上下文存活期间有效。
    #[must_use]
    pub unsafe fn from_external(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        device: ash::Device,
        graphics_queue_family: u32,
    ) -> Self {
        unsafe {
            Self::from_vulkan(
                instance,
                physical_device,
                device,
                vk::Queue::null(),
                graphics_queue_family,
            )
        }
    }

    /// 探测设备同时支持颜色与深度附件的最大受控 MSAA 采样数（最高 4x，不支持时平滑回退至 1x）。
    #[must_use]
    pub fn resolve_msaa_samples(&self, requested: u32) -> vk::SampleCountFlags {
        let limits = &self.device_properties.limits;
        resolve_msaa_sample_count(
            requested,
            limits.framebuffer_color_sample_counts,
            limits.framebuffer_depth_sample_counts,
        )
    }

    /// 查找满足 `type_bits` 与 `properties` 的设备内存类型索引。
    pub fn find_memory_type(
        &self,
        type_bits: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> RenderResult<u32> {
        let count = self.memory_properties.memory_type_count;
        for idx in 0..count {
            let matches_bit = (type_bits & (1_u32 << idx)) != 0;
            let flags = self.memory_properties.memory_types[idx as usize].property_flags;
            if matches_bit && flags.contains(properties) {
                return Ok(idx);
            }
        }
        Err(RenderError::NoSuitableMemoryType {
            type_bits,
            properties,
        })
    }
}

/// 跨线程安全的持久映射主机可见指针包装。
#[derive(Clone, Copy)]
struct MappedPtr(std::ptr::NonNull<u8>);

// SAFETY: Vulkan `HOST_VISIBLE | HOST_COHERENT` 持久映射地址在释放前保持有效，
// 并发访问由调用方的 `&mut` 或外部同步机制保证。
unsafe impl Send for MappedPtr {}
// SAFETY: 同上。
unsafe impl Sync for MappedPtr {}

/// 带显存占用统计与持久映射支持的 Vulkan 缓冲区封装。
pub struct GpuBuffer {
    /// Vulkan 缓冲句柄。
    pub buffer: vk::Buffer,
    /// 绑定的设备内存句柄。
    pub memory: vk::DeviceMemory,
    /// 实际分配字节数。
    pub size: vk::DeviceSize,
    /// `HOST_VISIBLE` 缓冲创建时建立的持久映射指针，消除逐帧 `map_memory`/`unmap_memory` 开销。
    mapped: Option<MappedPtr>,
}

impl GpuBuffer {
    /// 创建并分配 Vulkan 缓冲区；当包含 `HOST_VISIBLE` 标志时自动建立持久映射。
    pub fn new(
        ctx: &DeviceContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> RenderResult<Self> {
        let alloc_size = size.max(16);
        let create_info = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { ctx.device.create_buffer(&create_info, None)? };
        let req = unsafe { ctx.device.get_buffer_memory_requirements(buffer) };
        let mem_type = match ctx.find_memory_type(req.memory_type_bits, properties) {
            Ok(idx) => idx,
            Err(err) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        let memory = match unsafe { ctx.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                unsafe { ctx.device.destroy_buffer(buffer, None) };
                return Err(err.into());
            }
        };

        if let Err(err) = unsafe { ctx.device.bind_buffer_memory(buffer, memory, 0) } {
            unsafe {
                ctx.device.free_memory(memory, None);
                ctx.device.destroy_buffer(buffer, None);
            }
            return Err(err.into());
        }

        let mapped = if properties.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            match unsafe {
                ctx.device
                    .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            } {
                Ok(ptr) => std::ptr::NonNull::new(ptr.cast::<u8>()).map(MappedPtr),
                Err(err) => {
                    unsafe {
                        ctx.device.free_memory(memory, None);
                        ctx.device.destroy_buffer(buffer, None);
                    }
                    return Err(err.into());
                }
            }
        } else {
            None
        };

        Ok(Self {
            buffer,
            memory,
            size: req.size,
            mapped,
        })
    }

    /// 返回当前缓冲是否处于持久映射状态。
    #[must_use]
    pub const fn is_persistently_mapped(&self) -> bool {
        self.mapped.is_some()
    }

    /// 将字节切片写入 `HOST_VISIBLE | HOST_COHERENT` 缓冲区（优先复用持久映射指针）。
    pub fn write_bytes(&self, device: &ash::Device, data: &[u8]) -> RenderResult<()> {
        self.write_bytes_at(device, 0, data)
    }

    /// 按指定字节偏移将字节切片写入 `HOST_VISIBLE | HOST_COHERENT` 缓冲区（优先复用持久映射指针）。
    pub fn write_bytes_at(
        &self,
        device: &ash::Device,
        offset: vk::DeviceSize,
        data: &[u8],
    ) -> RenderResult<()> {
        if data.is_empty() {
            return Ok(());
        }
        let byte_len = data.len() as vk::DeviceSize;
        let end = offset.checked_add(byte_len).ok_or_else(|| {
            RenderError::InvalidInput("buffer write offset + length overflow".to_owned())
        })?;
        if end > self.size {
            return Err(RenderError::InvalidInput(format!(
                "buffer write overflow: offset {offset} + len {byte_len} > {}",
                self.size
            )));
        }
        if let Some(mapped) = self.mapped {
            let offset_usize = usize::try_from(offset).map_err(|_| {
                RenderError::InvalidInput("buffer write offset exceeds usize".to_owned())
            })?;
            unsafe {
                let dst = mapped.0.as_ptr().add(offset_usize);
                std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len());
            }
            return Ok(());
        }
        unsafe {
            let ptr =
                device.map_memory(self.memory, offset, byte_len, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            device.unmap_memory(self.memory);
        }
        Ok(())
    }

    /// 从 `HOST_VISIBLE | HOST_COHERENT` 缓冲区读回指定字节数（优先复用持久映射指针）。
    pub fn read_bytes(&self, device: &ash::Device, len: usize) -> RenderResult<Vec<u8>> {
        let byte_len = len as vk::DeviceSize;
        if byte_len > self.size {
            return Err(RenderError::InvalidInput(format!(
                "buffer read overflow: {byte_len} > {}",
                self.size
            )));
        }
        let mut out = vec![0_u8; len];
        if len == 0 {
            return Ok(out);
        }
        if let Some(mapped) = self.mapped {
            unsafe {
                std::ptr::copy_nonoverlapping(mapped.0.as_ptr(), out.as_mut_ptr(), len);
            }
            return Ok(out);
        }
        unsafe {
            let ptr = device.map_memory(self.memory, 0, byte_len, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), len);
            device.unmap_memory(self.memory);
        }
        Ok(out)
    }

    /// 显式释放缓冲与设备内存（若存在持久映射则先解除映射）。
    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if self.mapped.take().is_some() && self.memory != vk::DeviceMemory::null() {
                device.unmap_memory(self.memory);
            }
            if self.buffer != vk::Buffer::null() {
                device.destroy_buffer(self.buffer, None);
                self.buffer = vk::Buffer::null();
            }
            if self.memory != vk::DeviceMemory::null() {
                device.free_memory(self.memory, None);
                self.memory = vk::DeviceMemory::null();
            }
        }
        self.size = 0;
    }
}

/// 带显存占用统计的 Vulkan 图像与视图封装。
pub struct GpuImage {
    /// Vulkan 图像句柄。
    pub image: vk::Image,
    /// 绑定的设备内存句柄。
    pub memory: vk::DeviceMemory,
    /// 默认完整视图句柄。
    pub view: vk::ImageView,
    /// 图像像素宽度。
    pub width: u32,
    /// 图像像素高度。
    pub height: u32,
    /// Mip 级数。
    pub mip_levels: u32,
    /// 数组层数（Cubemap 为 6）。
    pub array_layers: u32,
    /// 像素格式。
    pub format: vk::Format,
    /// 实际分配字节数。
    pub size: vk::DeviceSize,
}

/// 创建 [`GpuImage`] 的配置参数。
#[derive(Clone, Copy)]
pub struct ImageDesc {
    /// 像素宽度。
    pub width: u32,
    /// 像素高度。
    pub height: u32,
    /// Mip 级数。
    pub mip_levels: u32,
    /// 数组层数（Cubemap 为 6）。
    pub array_layers: u32,
    /// MSAA 采样数。
    pub samples: vk::SampleCountFlags,
    /// 像素格式。
    pub format: vk::Format,
    /// 图像用途。
    pub usage: vk::ImageUsageFlags,
    /// 视图类型（`TYPE_2D` 或 `CUBE`）。
    pub view_type: vk::ImageViewType,
    /// 图像创建标志（Cubemap 需设 `CUBE_COMPATIBLE`）。
    pub flags: vk::ImageCreateFlags,
    /// 子资源方面（`COLOR` 或 `DEPTH`）。
    pub aspect: vk::ImageAspectFlags,
}

impl GpuImage {
    /// 创建图像、分配设备本地显存并建立视图。
    pub fn new(ctx: &DeviceContext, desc: ImageDesc) -> RenderResult<Self> {
        let image_info = vk::ImageCreateInfo::default()
            .flags(desc.flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(desc.format)
            .extent(vk::Extent3D {
                width: desc.width.max(1),
                height: desc.height.max(1),
                depth: 1,
            })
            .mip_levels(desc.mip_levels.max(1))
            .array_layers(desc.array_layers.max(1))
            .samples(desc.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(desc.usage)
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

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(desc.view_type)
            .format(desc.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: desc.aspect,
                base_mip_level: 0,
                level_count: desc.mip_levels.max(1),
                base_array_layer: 0,
                layer_count: desc.array_layers.max(1),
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

        Ok(Self {
            image,
            memory,
            view,
            width: desc.width.max(1),
            height: desc.height.max(1),
            mip_levels: desc.mip_levels.max(1),
            array_layers: desc.array_layers.max(1),
            format: desc.format,
            size: req.size,
        })
    }

    /// 显式释放图像视图、图像与显存。
    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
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
        self.size = 0;
    }
}

/// 图像布局转换参数（基于 Vulkan 1.3 `Synchronization2`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageBarrierDesc {
    /// 目标图像句柄。
    pub image: vk::Image,
    /// 子资源方面。
    pub aspect: vk::ImageAspectFlags,
    /// 源管线阶段。
    pub src_stage: vk::PipelineStageFlags2,
    /// 源访问掩码。
    pub src_access: vk::AccessFlags2,
    /// 目标管线阶段。
    pub dst_stage: vk::PipelineStageFlags2,
    /// 目标访问掩码。
    pub dst_access: vk::AccessFlags2,
    /// 旧布局。
    pub old_layout: vk::ImageLayout,
    /// 新布局。
    pub new_layout: vk::ImageLayout,
    /// Mip 级数。
    pub mip_levels: u32,
    /// 数组层数。
    pub array_layers: u32,
}

#[inline]
fn build_image_memory_barrier2(desc: ImageBarrierDesc) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(desc.src_stage)
        .src_access_mask(desc.src_access)
        .dst_stage_mask(desc.dst_stage)
        .dst_access_mask(desc.dst_access)
        .old_layout(desc.old_layout)
        .new_layout(desc.new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(desc.image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: desc.aspect,
            base_mip_level: 0,
            level_count: desc.mip_levels.max(1),
            base_array_layer: 0,
            layer_count: desc.array_layers.max(1),
        })
}

/// 录制单条 Vulkan 1.3 `cmd_pipeline_barrier2` 图像布局转换屏障。
pub fn cmd_transition_image(device: &ash::Device, cmd: vk::CommandBuffer, desc: ImageBarrierDesc) {
    let barrier = build_image_memory_barrier2(desc);
    let dep_info =
        vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep_info);
    }
}

/// 合批录制多条 Vulkan 1.3 `cmd_pipeline_barrier2` 图像布局转换屏障（`<= 4` 条时零堆分配）。
pub fn cmd_transition_images(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    descs: &[ImageBarrierDesc],
) {
    if descs.is_empty() {
        return;
    }
    if descs.len() <= 4 {
        let mut stack = [vk::ImageMemoryBarrier2::default(); 4];
        for (slot, &desc) in stack.iter_mut().zip(descs.iter()) {
            *slot = build_image_memory_barrier2(desc);
        }
        let dep_info = vk::DependencyInfo::default().image_memory_barriers(&stack[..descs.len()]);
        unsafe {
            device.cmd_pipeline_barrier2(cmd, &dep_info);
        }
        return;
    }
    let barriers: Vec<vk::ImageMemoryBarrier2<'static>> = descs
        .iter()
        .copied()
        .map(build_image_memory_barrier2)
        .collect();
    let dep_info = vk::DependencyInfo::default().image_memory_barriers(&barriers);
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep_info);
    }
}

/// 精细子资源范围（支持单 Mip / 任意 Mip 区间与数组层切片）的 Vulkan 1.3 `Synchronization2` 图像屏障描述符。
#[derive(Debug, Clone, Copy)]
pub struct ImageSubresourceBarrierDesc {
    /// 目标 Vulkan 图像句柄。
    pub image: vk::Image,
    /// 子资源方面掩码。
    pub aspect: vk::ImageAspectFlags,
    /// 源管线阶段掩码。
    pub src_stage: vk::PipelineStageFlags2,
    /// 源内存访问掩码。
    pub src_access: vk::AccessFlags2,
    /// 目标管线阶段掩码。
    pub dst_stage: vk::PipelineStageFlags2,
    /// 目标内存访问掩码。
    pub dst_access: vk::AccessFlags2,
    /// 转换前图像布局。
    pub old_layout: vk::ImageLayout,
    /// 转换后图像布局。
    pub new_layout: vk::ImageLayout,
    /// 起始 Mip 级别。
    pub base_mip_level: u32,
    /// 覆盖的 Mip 层数。
    pub level_count: u32,
    /// 起始数组层索引。
    pub base_array_layer: u32,
    /// 覆盖的数组层数。
    pub layer_count: u32,
}

impl ImageSubresourceBarrierDesc {
    /// 构造面向单个 Mip 级别（`base_mip_level = mip_level, level_count = 1`）的图像屏障描述符。
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors explicit Vulkan Synchronization2 subresource barrier fields"
    )]
    #[must_use]
    pub const fn single_mip(
        image: vk::Image,
        aspect: vk::ImageAspectFlags,
        mip_level: u32,
        array_layers: u32,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_stage: vk::PipelineStageFlags2,
        src_access: vk::AccessFlags2,
        dst_stage: vk::PipelineStageFlags2,
        dst_access: vk::AccessFlags2,
    ) -> Self {
        Self {
            image,
            aspect,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
            old_layout,
            new_layout,
            base_mip_level: mip_level,
            level_count: 1,
            base_array_layer: 0,
            layer_count: array_layers,
        }
    }
}

/// 录制单条精细子资源范围（支持 per-mip）Vulkan 1.3 `cmd_pipeline_barrier2` 图像布局转换屏障。
pub fn cmd_transition_image_subresource(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    desc: ImageSubresourceBarrierDesc,
) {
    let barrier = vk::ImageMemoryBarrier2::default()
        .src_stage_mask(desc.src_stage)
        .src_access_mask(desc.src_access)
        .dst_stage_mask(desc.dst_stage)
        .dst_access_mask(desc.dst_access)
        .old_layout(desc.old_layout)
        .new_layout(desc.new_layout)
        .image(desc.image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: desc.aspect,
            base_mip_level: desc.base_mip_level,
            level_count: desc.level_count,
            base_array_layer: desc.base_array_layer,
            layer_count: desc.layer_count,
        });
    let dep_info =
        vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep_info);
    }
}

/// 将 SPIR-V 字节流安全解码为 `Vec<u32>` 并创建着色器模块。
pub fn create_shader_module(
    device: &ash::Device,
    spv_bytes: &[u8],
) -> RenderResult<vk::ShaderModule> {
    if spv_bytes.is_empty() || !spv_bytes.len().is_multiple_of(4) {
        return Err(RenderError::InvalidInput(format!(
            "invalid SPIR-V byte length: {}",
            spv_bytes.len()
        )));
    }
    let words: Vec<u32> = spv_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    let module = unsafe { device.create_shader_module(&info, None)? };
    Ok(module)
}

/// 同步提交单次命令缓冲并等待队列完成（用于一次性贴图/IBL 上传与无头渲染）。
pub fn submit_one_time<F>(
    ctx: &DeviceContext,
    command_pool: vk::CommandPool,
    record: F,
) -> RenderResult<()>
where
    F: FnOnce(vk::CommandBuffer) -> RenderResult<()>,
{
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { ctx.device.allocate_command_buffers(&alloc_info)?[0] };

    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    unsafe { ctx.device.begin_command_buffer(cmd, &begin_info)? };

    let record_res = record(cmd);
    let end_res = unsafe { ctx.device.end_command_buffer(cmd) };
    if let Err(err) = record_res {
        unsafe { ctx.device.free_command_buffers(command_pool, &[cmd]) };
        return Err(err);
    }
    if let Err(err) = end_res {
        unsafe { ctx.device.free_command_buffers(command_pool, &[cmd]) };
        return Err(err.into());
    }

    let fence = unsafe {
        ctx.device
            .create_fence(&vk::FenceCreateInfo::default(), None)?
    };
    let cmd_info = vk::CommandBufferSubmitInfo::default().command_buffer(cmd);
    let submit_info =
        vk::SubmitInfo2::default().command_buffer_infos(std::slice::from_ref(&cmd_info));
    let submit_res = unsafe {
        ctx.device.queue_submit2(
            ctx.graphics_queue,
            std::slice::from_ref(&submit_info),
            fence,
        )
    };
    if let Err(err) = submit_res {
        unsafe {
            ctx.device.destroy_fence(fence, None);
            ctx.device.free_command_buffers(command_pool, &[cmd]);
        }
        return Err(err.into());
    }

    let wait_res = unsafe { ctx.device.wait_for_fences(&[fence], true, u64::MAX) };
    unsafe {
        ctx.device.destroy_fence(fence, None);
        ctx.device.free_command_buffers(command_pool, &[cmd]);
    }
    wait_res?;
    Ok(())
}
