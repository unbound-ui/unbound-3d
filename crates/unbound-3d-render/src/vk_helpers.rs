use std::ffi::CStr;

use ash::vk;

use crate::bindless::{BindlessDeviceCapabilities, probe_bindless_capabilities};
use crate::error::{RenderError, RenderResult};

#[path = "frame_ring.rs"]
pub mod frame_ring;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RayQueryCapabilities {
    pub is_cpu_device: bool,
    pub has_ray_query_ext: bool,
    pub has_acceleration_structure_ext: bool,
    pub has_deferred_host_operations_ext: bool,
    pub ray_query_feature: bool,
    pub acceleration_structure_feature: bool,
    pub buffer_device_address_feature: bool,
    pub min_as_scratch_offset_alignment: u32,
    pub max_geometry_count: u64,
    pub max_instance_count: u64,
}

impl RayQueryCapabilities {
    #[must_use]
    pub const fn is_usable(&self) -> bool {
        !self.is_cpu_device
            && self.has_ray_query_ext
            && self.has_acceleration_structure_ext
            && self.has_deferred_host_operations_ext
            && self.ray_query_feature
            && self.acceleration_structure_feature
            && self.buffer_device_address_feature
    }

    #[must_use]
    pub const fn has_required_extensions(&self) -> bool {
        self.has_ray_query_ext
            && self.has_acceleration_structure_ext
            && self.has_deferred_host_operations_ext
    }

    #[must_use]
    pub const fn has_required_features(&self) -> bool {
        self.ray_query_feature
            && self.acceleration_structure_feature
            && self.buffer_device_address_feature
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DdgiTraceBackend {
    #[default]
    Auto,
    ComputeBvh,
    HardwareRayQuery,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DdgiFallbackReason {
    CpuDeviceForcedFallback,
    MissingExtension,
    MissingFeature,
    DeviceRayQueryDisabled,
    AsBuildDisabled,
    RequestedComputeBvh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DdgiBackendDiagnostics {
    pub requested: DdgiTraceBackend,
    pub active: DdgiTraceBackend,
    pub fallback_reason: Option<DdgiFallbackReason>,
    pub capabilities: RayQueryCapabilities,
    pub as_allocated: bool,
}

#[must_use]
pub const fn resolve_ddgi_trace_backend_from_caps(
    caps: RayQueryCapabilities,
    ray_query_enabled: bool,
    requested: DdgiTraceBackend,
    as_build_enabled: bool,
) -> DdgiBackendDiagnostics {
    if matches!(requested, DdgiTraceBackend::ComputeBvh) {
        return DdgiBackendDiagnostics {
            requested,
            active: DdgiTraceBackend::ComputeBvh,
            fallback_reason: Some(DdgiFallbackReason::RequestedComputeBvh),
            capabilities: caps,
            as_allocated: false,
        };
    }
    if caps.is_cpu_device {
        return DdgiBackendDiagnostics {
            requested,
            active: DdgiTraceBackend::ComputeBvh,
            fallback_reason: Some(DdgiFallbackReason::CpuDeviceForcedFallback),
            capabilities: caps,
            as_allocated: false,
        };
    }
    if !caps.has_required_extensions() {
        return DdgiBackendDiagnostics {
            requested,
            active: DdgiTraceBackend::ComputeBvh,
            fallback_reason: Some(DdgiFallbackReason::MissingExtension),
            capabilities: caps,
            as_allocated: false,
        };
    }
    if !caps.has_required_features() {
        return DdgiBackendDiagnostics {
            requested,
            active: DdgiTraceBackend::ComputeBvh,
            fallback_reason: Some(DdgiFallbackReason::MissingFeature),
            capabilities: caps,
            as_allocated: false,
        };
    }
    if !ray_query_enabled {
        return DdgiBackendDiagnostics {
            requested,
            active: DdgiTraceBackend::ComputeBvh,
            fallback_reason: Some(DdgiFallbackReason::DeviceRayQueryDisabled),
            capabilities: caps,
            as_allocated: false,
        };
    }
    if !as_build_enabled {
        return DdgiBackendDiagnostics {
            requested,
            active: DdgiTraceBackend::ComputeBvh,
            fallback_reason: Some(DdgiFallbackReason::AsBuildDisabled),
            capabilities: caps,
            as_allocated: false,
        };
    }
    DdgiBackendDiagnostics {
        requested,
        active: DdgiTraceBackend::HardwareRayQuery,
        fallback_reason: None,
        capabilities: caps,
        as_allocated: true,
    }
}

#[must_use]
pub unsafe fn probe_ray_query_capabilities(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> RayQueryCapabilities {
    // SAFETY: Caller guarantees instance and physical_device are valid Vulkan handles.
    let props = unsafe { instance.get_physical_device_properties(physical_device) };
    let is_cpu_device = props.device_type == vk::PhysicalDeviceType::CPU;

    // SAFETY: Caller guarantees instance and physical_device are valid Vulkan handles.
    let ext_props = unsafe { instance.enumerate_device_extension_properties(physical_device) }
        .unwrap_or_default();
    let has_ext = |target: &CStr| {
        ext_props.iter().any(|ext| {
            // SAFETY: Vulkan guarantees extension_name is NUL-terminated.
            let name = unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) };
            name == target
        })
    };

    let has_ray_query_ext = has_ext(ash::khr::ray_query::NAME);
    let has_acceleration_structure_ext = has_ext(ash::khr::acceleration_structure::NAME);
    let has_deferred_host_operations_ext = has_ext(ash::khr::deferred_host_operations::NAME);

    let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default();
    let mut rq_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut as_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();

    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_features);
    if has_ray_query_ext {
        features2 = features2.push_next(&mut rq_features);
    }
    if has_acceleration_structure_ext {
        features2 = features2.push_next(&mut as_features);
    }
    // SAFETY: All pNext feature structs remain alive across the Vulkan query call.
    unsafe {
        instance.get_physical_device_features2(physical_device, &mut features2);
    }

    let mut min_as_scratch_offset_alignment = 128_u32;
    let mut max_geometry_count = 0_u64;
    let mut max_instance_count = 0_u64;
    if has_acceleration_structure_ext {
        let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut as_props);
        // SAFETY: as_props remains alive across the Vulkan property query call.
        unsafe {
            instance.get_physical_device_properties2(physical_device, &mut props2);
        }
        min_as_scratch_offset_alignment = as_props
            .min_acceleration_structure_scratch_offset_alignment
            .max(1);
        max_geometry_count = as_props.max_geometry_count;
        max_instance_count = as_props.max_instance_count;
    }

    RayQueryCapabilities {
        is_cpu_device,
        has_ray_query_ext,
        has_acceleration_structure_ext,
        has_deferred_host_operations_ext,
        ray_query_feature: has_ray_query_ext && rq_features.ray_query == vk::TRUE,
        acceleration_structure_feature: has_acceleration_structure_ext
            && as_features.acceleration_structure == vk::TRUE,
        buffer_device_address_feature: vk12_features.buffer_device_address == vk::TRUE,
        min_as_scratch_offset_alignment,
        max_geometry_count,
        max_instance_count,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AsyncComputeCapabilities {
    pub is_cpu_device: bool,
    pub graphics_queue_family: u32,
    pub compute_queue_family: Option<u32>,
    pub dedicated_compute_family: bool,
    pub compute_queue_count: u32,
    pub timeline_semaphore_feature: bool,
    pub synchronization2_feature: bool,
}

impl AsyncComputeCapabilities {
    #[must_use]
    pub const fn is_usable(&self) -> bool {
        !self.is_cpu_device
            && self.dedicated_compute_family
            && self.compute_queue_family.is_some()
            && self.compute_queue_count > 0
            && self.timeline_semaphore_feature
            && self.synchronization2_feature
    }

    #[must_use]
    pub const fn has_dedicated_compute_family(&self) -> bool {
        self.dedicated_compute_family
            && self.compute_queue_family.is_some()
            && self.compute_queue_count > 0
    }

    #[must_use]
    pub const fn has_timeline_semaphore(&self) -> bool {
        self.timeline_semaphore_feature
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AsyncComputeMode {
    #[default]
    SingleQueueFallback,
    DedicatedAsyncCompute,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AsyncComputeFallbackReason {
    DisabledByRequest,
    CpuDeviceForcedFallback,
    NoDedicatedComputeFamily,
    MissingTimelineSemaphoreFeature,
    MissingSynchronization2Feature,
    MissingComputeQueueHandle,
    SameQueueFamilyAsGraphics,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AsyncComputeDiagnostics {
    pub requested_enabled: bool,
    pub active_mode: AsyncComputeMode,
    pub async_compute_active: bool,
    pub fallback_reason: Option<AsyncComputeFallbackReason>,
    pub capabilities: AsyncComputeCapabilities,
    pub active_compute_queue_family: u32,
    pub requires_qfot: bool,
}

#[must_use]
pub const fn resolve_async_compute_mode(
    caps: AsyncComputeCapabilities,
    requested_enabled: bool,
    has_compute_queue_handle: bool,
    attached_compute_queue_family: Option<u32>,
) -> AsyncComputeDiagnostics {
    if !requested_enabled {
        return AsyncComputeDiagnostics {
            requested_enabled,
            active_mode: AsyncComputeMode::SingleQueueFallback,
            async_compute_active: false,
            fallback_reason: Some(AsyncComputeFallbackReason::DisabledByRequest),
            capabilities: caps,
            active_compute_queue_family: caps.graphics_queue_family,
            requires_qfot: false,
        };
    }
    if caps.is_cpu_device {
        return AsyncComputeDiagnostics {
            requested_enabled,
            active_mode: AsyncComputeMode::SingleQueueFallback,
            async_compute_active: false,
            fallback_reason: Some(AsyncComputeFallbackReason::CpuDeviceForcedFallback),
            capabilities: caps,
            active_compute_queue_family: caps.graphics_queue_family,
            requires_qfot: false,
        };
    }
    if !caps.synchronization2_feature {
        return AsyncComputeDiagnostics {
            requested_enabled,
            active_mode: AsyncComputeMode::SingleQueueFallback,
            async_compute_active: false,
            fallback_reason: Some(AsyncComputeFallbackReason::MissingSynchronization2Feature),
            capabilities: caps,
            active_compute_queue_family: caps.graphics_queue_family,
            requires_qfot: false,
        };
    }
    if !caps.timeline_semaphore_feature {
        return AsyncComputeDiagnostics {
            requested_enabled,
            active_mode: AsyncComputeMode::SingleQueueFallback,
            async_compute_active: false,
            fallback_reason: Some(AsyncComputeFallbackReason::MissingTimelineSemaphoreFeature),
            capabilities: caps,
            active_compute_queue_family: caps.graphics_queue_family,
            requires_qfot: false,
        };
    }
    if !caps.has_dedicated_compute_family() {
        return AsyncComputeDiagnostics {
            requested_enabled,
            active_mode: AsyncComputeMode::SingleQueueFallback,
            async_compute_active: false,
            fallback_reason: Some(AsyncComputeFallbackReason::NoDedicatedComputeFamily),
            capabilities: caps,
            active_compute_queue_family: caps.graphics_queue_family,
            requires_qfot: false,
        };
    }
    if !has_compute_queue_handle {
        return AsyncComputeDiagnostics {
            requested_enabled,
            active_mode: AsyncComputeMode::SingleQueueFallback,
            async_compute_active: false,
            fallback_reason: Some(AsyncComputeFallbackReason::MissingComputeQueueHandle),
            capabilities: caps,
            active_compute_queue_family: caps.graphics_queue_family,
            requires_qfot: false,
        };
    }
    let compute_family = match attached_compute_queue_family {
        Some(family) => family,
        None => caps.graphics_queue_family,
    };
    if compute_family == caps.graphics_queue_family {
        return AsyncComputeDiagnostics {
            requested_enabled,
            active_mode: AsyncComputeMode::SingleQueueFallback,
            async_compute_active: false,
            fallback_reason: Some(AsyncComputeFallbackReason::SameQueueFamilyAsGraphics),
            capabilities: caps,
            active_compute_queue_family: caps.graphics_queue_family,
            requires_qfot: false,
        };
    }
    AsyncComputeDiagnostics {
        requested_enabled,
        active_mode: AsyncComputeMode::DedicatedAsyncCompute,
        async_compute_active: true,
        fallback_reason: None,
        capabilities: caps,
        active_compute_queue_family: compute_family,
        requires_qfot: true,
    }
}

#[must_use]
pub unsafe fn probe_async_compute_capabilities(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    graphics_queue_family: u32,
) -> AsyncComputeCapabilities {
    // SAFETY: Caller guarantees instance and physical_device are valid Vulkan handles.
    let props = unsafe { instance.get_physical_device_properties(physical_device) };
    let is_cpu_device = props.device_type == vk::PhysicalDeviceType::CPU;

    let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default();
    let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut vk12_features)
        .push_next(&mut vk13_features);
    // SAFETY: All pNext feature structs remain alive across the Vulkan query call.
    unsafe {
        instance.get_physical_device_features2(physical_device, &mut features2);
    }

    // SAFETY: Caller guarantees instance and physical_device are valid Vulkan handles.
    let queue_families =
        unsafe { instance.get_physical_device_queue_family_properties(physical_device) };

    let dedicated = queue_families.iter().enumerate().find(|&(idx, q)| {
        idx as u32 != graphics_queue_family
            && q.queue_count > 0
            && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
            && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS)
    });

    let (compute_queue_family, dedicated_compute_family, compute_queue_count) =
        if let Some((idx, q)) = dedicated {
            (Some(idx as u32), true, q.queue_count)
        } else if let Some(gfx_q) = queue_families.get(graphics_queue_family as usize)
            && gfx_q.queue_count > 0
            && gfx_q.queue_flags.contains(vk::QueueFlags::COMPUTE)
        {
            (Some(graphics_queue_family), false, gfx_q.queue_count)
        } else {
            (None, false, 0)
        };

    AsyncComputeCapabilities {
        is_cpu_device,
        graphics_queue_family,
        compute_queue_family,
        dedicated_compute_family,
        compute_queue_count,
        timeline_semaphore_feature: vk12_features.timeline_semaphore == vk::TRUE,
        synchronization2_feature: vk13_features.synchronization2 == vk::TRUE,
    }
}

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

#[derive(Clone)]
pub struct DeviceContext {
    pub device: ash::Device,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub device_properties: vk::PhysicalDeviceProperties,
    pub device_features: vk::PhysicalDeviceFeatures,
    pub sampler_anisotropy_enabled: bool,
    pub bindless_caps: BindlessDeviceCapabilities,
    pub ray_query_caps: RayQueryCapabilities,
    pub ray_query_enabled: bool,
    pub async_compute_caps: AsyncComputeCapabilities,
    pub timeline_semaphore_enabled: bool,
    pub graphics_queue: vk::Queue,
    pub graphics_queue_family: u32,
    pub compute_queue: Option<vk::Queue>,
    pub compute_queue_family: Option<u32>,
}

impl DeviceContext {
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
        let ray_query_caps = unsafe { probe_ray_query_capabilities(instance, physical_device) };
        let async_compute_caps = unsafe {
            probe_async_compute_capabilities(instance, physical_device, graphics_queue_family)
        };
        Self {
            device,
            memory_properties,
            device_properties,
            device_features,
            sampler_anisotropy_enabled: false,
            bindless_caps,
            ray_query_caps,
            ray_query_enabled: false,
            async_compute_caps,
            timeline_semaphore_enabled: false,
            graphics_queue,
            graphics_queue_family,
            compute_queue: None,
            compute_queue_family: None,
        }
    }

    #[must_use]
    pub const fn with_sampler_anisotropy_enabled(mut self, enabled: bool) -> Self {
        self.sampler_anisotropy_enabled =
            enabled && self.device_features.sampler_anisotropy == vk::TRUE;
        self
    }

    #[must_use]
    pub const fn with_ray_query_enabled(mut self, enabled: bool) -> Self {
        self.ray_query_enabled = enabled && self.ray_query_caps.is_usable();
        self
    }

    #[must_use]
    pub fn with_compute_queue(mut self, queue: vk::Queue, queue_family: u32) -> Self {
        if queue != vk::Queue::null() {
            self.compute_queue = Some(queue);
            self.compute_queue_family = Some(queue_family);
        }
        self
    }

    #[must_use]
    pub const fn with_timeline_semaphore_enabled(mut self, enabled: bool) -> Self {
        self.timeline_semaphore_enabled =
            enabled && self.async_compute_caps.timeline_semaphore_feature;
        self
    }

    #[must_use]
    pub fn effective_compute_queue(&self) -> (vk::Queue, u32) {
        if let (Some(queue), Some(family)) = (self.compute_queue, self.compute_queue_family)
            && queue != vk::Queue::null()
        {
            (queue, family)
        } else {
            (self.graphics_queue, self.graphics_queue_family)
        }
    }

    #[must_use]
    pub const fn resolve_async_compute_mode(
        &self,
        requested_enabled: bool,
    ) -> AsyncComputeDiagnostics {
        let mut effective_caps = self.async_compute_caps;
        effective_caps.timeline_semaphore_feature =
            effective_caps.timeline_semaphore_feature && self.timeline_semaphore_enabled;
        resolve_async_compute_mode(
            effective_caps,
            requested_enabled,
            self.compute_queue.is_some(),
            self.compute_queue_family,
        )
    }

    #[must_use]
    pub const fn resolve_ddgi_trace_backend(
        &self,
        requested: DdgiTraceBackend,
        as_build_enabled: bool,
    ) -> DdgiBackendDiagnostics {
        resolve_ddgi_trace_backend_from_caps(
            self.ray_query_caps,
            self.ray_query_enabled,
            requested,
            as_build_enabled,
        )
    }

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

    #[must_use]
    pub fn resolve_msaa_samples(&self, requested: u32) -> vk::SampleCountFlags {
        let limits = &self.device_properties.limits;
        resolve_msaa_sample_count(
            requested,
            limits.framebuffer_color_sample_counts,
            limits.framebuffer_depth_sample_counts,
        )
    }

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

#[derive(Clone, Copy)]
struct MappedPtr(std::ptr::NonNull<u8>);

// SAFETY: Vulkan `HOST_VISIBLE | HOST_COHERENT` 持久映射地址在释放前保持有效，
unsafe impl Send for MappedPtr {}
// SAFETY: 同上。
unsafe impl Sync for MappedPtr {}

pub struct GpuBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    mapped: Option<MappedPtr>,
}

impl GpuBuffer {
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

    #[must_use]
    pub const fn is_persistently_mapped(&self) -> bool {
        self.mapped.is_some()
    }

    pub fn write_bytes(&self, device: &ash::Device, data: &[u8]) -> RenderResult<()> {
        self.write_bytes_at(device, 0, data)
    }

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

pub struct GpuImage {
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub view: vk::ImageView,
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub format: vk::Format,
    pub size: vk::DeviceSize,
}

#[derive(Clone, Copy)]
pub struct ImageDesc {
    pub width: u32,
    pub height: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub format: vk::Format,
    pub usage: vk::ImageUsageFlags,
    pub view_type: vk::ImageViewType,
    pub flags: vk::ImageCreateFlags,
    pub aspect: vk::ImageAspectFlags,
}

impl GpuImage {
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

    pub fn new_3d(
        ctx: &DeviceContext,
        width: u32,
        height: u32,
        depth: u32,
        mip_levels: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> RenderResult<Self> {
        let w = width.max(1);
        let h = height.max(1);
        let d = depth.max(1);
        let mips = mip_levels.max(1);
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_3D)
            .format(format)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: d,
            })
            .mip_levels(mips)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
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

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_3D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: mips,
                base_array_layer: 0,
                layer_count: 1,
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
            width: w,
            height: h,
            mip_levels: mips,
            array_layers: 1,
            format,
            size: req.size,
        })
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageBarrierDesc {
    pub image: vk::Image,
    pub aspect: vk::ImageAspectFlags,
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
    pub old_layout: vk::ImageLayout,
    pub new_layout: vk::ImageLayout,
    pub mip_levels: u32,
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

pub fn cmd_transition_image(device: &ash::Device, cmd: vk::CommandBuffer, desc: ImageBarrierDesc) {
    let barrier = build_image_memory_barrier2(desc);
    let dep_info =
        vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&barrier));
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep_info);
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferBarrierDesc {
    pub buffer: vk::Buffer,
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
    pub offset: vk::DeviceSize,
    pub size: vk::DeviceSize,
}

#[inline]
fn build_buffer_memory_barrier2(desc: BufferBarrierDesc) -> vk::BufferMemoryBarrier2<'static> {
    vk::BufferMemoryBarrier2::default()
        .src_stage_mask(desc.src_stage)
        .src_access_mask(desc.src_access)
        .dst_stage_mask(desc.dst_stage)
        .dst_access_mask(desc.dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(desc.buffer)
        .offset(desc.offset)
        .size(desc.size)
}

pub fn cmd_pipeline_buffer_barriers(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    descs: &[BufferBarrierDesc],
) {
    if descs.is_empty() {
        return;
    }
    if descs.len() <= 4 {
        let mut stack = [vk::BufferMemoryBarrier2::default(); 4];
        for (slot, &desc) in stack.iter_mut().zip(descs.iter()) {
            *slot = build_buffer_memory_barrier2(desc);
        }
        let dep_info = vk::DependencyInfo::default().buffer_memory_barriers(&stack[..descs.len()]);
        unsafe {
            device.cmd_pipeline_barrier2(cmd, &dep_info);
        }
        return;
    }
    let barriers: Vec<vk::BufferMemoryBarrier2<'static>> = descs
        .iter()
        .copied()
        .map(build_buffer_memory_barrier2)
        .collect();
    let dep_info = vk::DependencyInfo::default().buffer_memory_barriers(&barriers);
    unsafe {
        device.cmd_pipeline_barrier2(cmd, &dep_info);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ImageSubresourceBarrierDesc {
    pub image: vk::Image,
    pub aspect: vk::ImageAspectFlags,
    pub src_stage: vk::PipelineStageFlags2,
    pub src_access: vk::AccessFlags2,
    pub dst_stage: vk::PipelineStageFlags2,
    pub dst_access: vk::AccessFlags2,
    pub old_layout: vk::ImageLayout,
    pub new_layout: vk::ImageLayout,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

impl ImageSubresourceBarrierDesc {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn full_hw_caps() -> RayQueryCapabilities {
        RayQueryCapabilities {
            is_cpu_device: false,
            has_ray_query_ext: true,
            has_acceleration_structure_ext: true,
            has_deferred_host_operations_ext: true,
            ray_query_feature: true,
            acceleration_structure_feature: true,
            buffer_device_address_feature: true,
            min_as_scratch_offset_alignment: 256,
            max_geometry_count: 1 << 20,
            max_instance_count: 1 << 20,
        }
    }

    #[test]
    fn cpu_device_forces_compute_bvh_fallback_even_with_extensions() {
        let mut caps = full_hw_caps();
        caps.is_cpu_device = true;
        assert!(!caps.is_usable());

        let auto_diag =
            resolve_ddgi_trace_backend_from_caps(caps, true, DdgiTraceBackend::Auto, true);
        assert_eq!(auto_diag.active, DdgiTraceBackend::ComputeBvh);
        assert_eq!(
            auto_diag.fallback_reason,
            Some(DdgiFallbackReason::CpuDeviceForcedFallback)
        );
        assert!(!auto_diag.as_allocated);

        let hw_diag = resolve_ddgi_trace_backend_from_caps(
            caps,
            true,
            DdgiTraceBackend::HardwareRayQuery,
            true,
        );
        assert_eq!(hw_diag.active, DdgiTraceBackend::ComputeBvh);
        assert_eq!(
            hw_diag.fallback_reason,
            Some(DdgiFallbackReason::CpuDeviceForcedFallback)
        );
        assert!(!hw_diag.as_allocated);
    }

    #[test]
    fn hardware_ray_query_resolves_only_when_all_gates_pass() {
        let caps = full_hw_caps();
        assert!(caps.is_usable());

        let hw_ok = resolve_ddgi_trace_backend_from_caps(caps, true, DdgiTraceBackend::Auto, true);
        assert_eq!(hw_ok.active, DdgiTraceBackend::HardwareRayQuery);
        assert_eq!(hw_ok.fallback_reason, None);
        assert!(hw_ok.as_allocated);

        let disabled_dev =
            resolve_ddgi_trace_backend_from_caps(caps, false, DdgiTraceBackend::Auto, true);
        assert_eq!(disabled_dev.active, DdgiTraceBackend::ComputeBvh);
        assert_eq!(
            disabled_dev.fallback_reason,
            Some(DdgiFallbackReason::DeviceRayQueryDisabled)
        );
        assert!(!disabled_dev.as_allocated);

        let disabled_as =
            resolve_ddgi_trace_backend_from_caps(caps, true, DdgiTraceBackend::Auto, false);
        assert_eq!(disabled_as.active, DdgiTraceBackend::ComputeBvh);
        assert_eq!(
            disabled_as.fallback_reason,
            Some(DdgiFallbackReason::AsBuildDisabled)
        );
        assert!(!disabled_as.as_allocated);

        let mut missing_ext = caps;
        missing_ext.has_deferred_host_operations_ext = false;
        let ext_diag = resolve_ddgi_trace_backend_from_caps(
            missing_ext,
            true,
            DdgiTraceBackend::HardwareRayQuery,
            true,
        );
        assert_eq!(
            ext_diag.fallback_reason,
            Some(DdgiFallbackReason::MissingExtension)
        );

        let mut missing_feat = caps;
        missing_feat.buffer_device_address_feature = false;
        let feat_diag = resolve_ddgi_trace_backend_from_caps(
            missing_feat,
            true,
            DdgiTraceBackend::HardwareRayQuery,
            true,
        );
        assert_eq!(
            feat_diag.fallback_reason,
            Some(DdgiFallbackReason::MissingFeature)
        );

        let explicit_sw =
            resolve_ddgi_trace_backend_from_caps(caps, true, DdgiTraceBackend::ComputeBvh, true);
        assert_eq!(explicit_sw.active, DdgiTraceBackend::ComputeBvh);
        assert_eq!(
            explicit_sw.fallback_reason,
            Some(DdgiFallbackReason::RequestedComputeBvh)
        );
        assert!(!explicit_sw.as_allocated);
    }
}
