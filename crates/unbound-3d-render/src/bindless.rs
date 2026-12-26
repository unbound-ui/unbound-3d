//! 单轨 Vulkan 1.3 Descriptor Indexing（Bindless）资源池与按帧世代安全延迟销毁。
//!
//! 本模块实现 ADR-0003 规定的单轨 Bindless 基础设施，不维护任何 Non-Bindless 回退路径：
//! - 强制校验并启用 Vulkan 1.3 + Descriptor Indexing 必需特性集（兼容 Linux Mesa Lavapipe）；
//! - 统一管理全局贴图（`BindlessTextureHandle`）、采样器（`BindlessSamplerHandle`）、
//!   自定义存储缓冲（`BindlessBufferHandle`）与通用材质字节块（`MaterialHandle`）；
//! - 基于 `FrameGeneration` 执行确定性延迟销毁：退场句柄立即逻辑失效，底层 Vulkan 资源与
//!   描述符槽位仅在对应帧世代完成后才释放并归还复用，避免 GPU 在途访问触发验证层错误。

use std::collections::VecDeque;
use std::mem::size_of;

use ash::vk;
use bytemuck::Pod;

use crate::contract::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessResourcePool, BindlessSamplerHandle,
    BindlessTextureHandle, FrameGeneration, MaterialHandle,
};
use crate::error::{RenderError, RenderResult};
use crate::texture::TextureRgba8;
use crate::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};

/// 全局 Bindless 描述符集在管线布局中的固定集合编号（`set = 0`）。
pub const BINDLESS_SET_INDEX: u32 = 0;

/// 全局 2D 贴图数组在 Bindless 描述符集中的绑定编号（`Texture2D[]`，`SAMPLED_IMAGE`）。
pub const BINDLESS_TEXTURES_BINDING: u32 = 0;

/// 全局采样器数组在 Bindless 描述符集中的绑定编号（`SamplerState[]`，`SAMPLER`）。
pub const BINDLESS_SAMPLERS_BINDING: u32 = 1;

/// 全局自定义存储缓冲数组在 Bindless 描述符集中的绑定编号（`STORAGE_BUFFER[]`）。
pub const BINDLESS_STORAGE_BUFFERS_BINDING: u32 = 2;

/// 全局通用材质字节块 SSBO 在 Bindless 描述符集中的绑定编号（`STORAGE_BUFFER`）。
pub const BINDLESS_MATERIALS_BINDING: u32 = 3;

/// 全局立方体贴图数组在 Bindless 描述符集中的绑定编号（`TextureCube[]`，`SAMPLED_IMAGE`，物理隔离 2D 与 Cube 视图）。
pub const BINDLESS_CUBEMAPS_BINDING: u32 = 4;

/// 默认推荐的采样图像（2D + Cube 合计）最小预算（`4096 + 256 = 4352`）。
pub const RECOMMENDED_MIN_SAMPLED_IMAGES: u32 = 4352;

/// 材质槽位字节步长的最小对齐要求（16 字节对齐，满足 std430/scalar 与 vec4 访问要求）。
pub const MATERIAL_SLOT_ALIGNMENT: u32 = 16;

/// 单轨 Bindless 所需的 Vulkan 1.2 Descriptor Indexing 能力上限快照。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindlessDeviceCapabilities {
    /// 设备是否满足全部必需的 Vulkan 1.2 Descriptor Indexing 特性。
    pub supported: bool,
    /// 支持 `UPDATE_AFTER_BIND` 的采样图像描述符全局上限。
    pub max_update_after_bind_sampled_images: u32,
    /// 支持 `UPDATE_AFTER_BIND` 的存储缓冲描述符全局上限。
    pub max_update_after_bind_storage_buffers: u32,
    /// 支持 `UPDATE_AFTER_BIND` 的采样器描述符全局上限。
    pub max_update_after_bind_samplers: u32,
    /// 单着色阶段支持 `UPDATE_AFTER_BIND` 的采样图像上限。
    pub max_per_stage_update_after_bind_sampled_images: u32,
    /// 单着色阶段支持 `UPDATE_AFTER_BIND` 的存储缓冲上限。
    pub max_per_stage_update_after_bind_storage_buffers: u32,
    /// 单着色阶段支持 `UPDATE_AFTER_BIND` 的采样器上限。
    pub max_per_stage_update_after_bind_samplers: u32,
}

impl BindlessDeviceCapabilities {
    /// 从 Vulkan 1.2 特性校验结果与属性结构构建能力快照。
    #[must_use]
    pub fn from_vulkan12(
        supported: bool,
        props: &vk::PhysicalDeviceVulkan12Properties<'_>,
    ) -> Self {
        Self {
            supported,
            max_update_after_bind_sampled_images: props
                .max_descriptor_set_update_after_bind_sampled_images,
            max_update_after_bind_storage_buffers: props
                .max_descriptor_set_update_after_bind_storage_buffers,
            max_update_after_bind_samplers: props.max_descriptor_set_update_after_bind_samplers,
            max_per_stage_update_after_bind_sampled_images: props
                .max_per_stage_descriptor_update_after_bind_sampled_images,
            max_per_stage_update_after_bind_storage_buffers: props
                .max_per_stage_descriptor_update_after_bind_storage_buffers,
            max_per_stage_update_after_bind_samplers: props
                .max_per_stage_descriptor_update_after_bind_samplers,
        }
    }

    /// 返回允许安全配置的最大贴图槽位数（取全局上限与单阶段上限的较小值）。
    #[must_use]
    pub const fn effective_max_textures(&self) -> u32 {
        min_u32(
            self.max_update_after_bind_sampled_images,
            self.max_per_stage_update_after_bind_sampled_images,
        )
    }

    /// 返回 `binding = 0`（2D）与 `binding = 4`（Cube）合计允许的采样图像上限。
    #[must_use]
    pub const fn effective_max_sampled_images(&self) -> u32 {
        self.effective_max_textures()
    }

    /// 判断设备是否满足推荐的采样图像总量（`>= 4352`）。
    #[must_use]
    pub const fn meets_recommended_sampled_image_budget(&self) -> bool {
        self.effective_max_sampled_images() >= RECOMMENDED_MIN_SAMPLED_IMAGES
    }

    /// 返回允许安全配置的最大自定义 SSBO 槽位数（预留 1 个槽位给全局材质 SSBO）。
    #[must_use]
    pub const fn effective_max_storage_buffers(&self) -> u32 {
        min_u32(
            self.max_update_after_bind_storage_buffers,
            self.max_per_stage_update_after_bind_storage_buffers,
        )
        .saturating_sub(1)
    }

    /// 返回允许安全配置的最大采样器槽位数（取全局上限与单阶段上限的较小值）。
    #[must_use]
    pub const fn effective_max_samplers(&self) -> u32 {
        min_u32(
            self.max_update_after_bind_samplers,
            self.max_per_stage_update_after_bind_samplers,
        )
    }
}

const fn min_u32(a: u32, b: u32) -> u32 {
    if a < b { a } else { b }
}

/// 构造单轨 Vulkan 1.3 Bindless 强制启用的 `PhysicalDeviceVulkan12Features` 结构体。
pub fn required_bindless_vulkan12_features() -> vk::PhysicalDeviceVulkan12Features<'static> {
    vk::PhysicalDeviceVulkan12Features::default()
        .descriptor_indexing(true)
        .shader_sampled_image_array_non_uniform_indexing(true)
        .shader_storage_buffer_array_non_uniform_indexing(true)
        .descriptor_binding_sampled_image_update_after_bind(true)
        .descriptor_binding_storage_buffer_update_after_bind(true)
        .descriptor_binding_update_unused_while_pending(true)
        .descriptor_binding_partially_bound(true)
        .runtime_descriptor_array(true)
        .scalar_block_layout(true)
}

/// 校验物理设备报告的 Vulkan 1.2 特性是否满足单轨 Bindless 基线，缺失时返回全部缺口名称。
pub fn validate_bindless_vulkan12_features(
    supported: &vk::PhysicalDeviceVulkan12Features<'_>,
) -> Result<(), Vec<&'static str>> {
    let checks: [(&'static str, vk::Bool32); 9] = [
        ("descriptorIndexing", supported.descriptor_indexing),
        (
            "shaderSampledImageArrayNonUniformIndexing",
            supported.shader_sampled_image_array_non_uniform_indexing,
        ),
        (
            "shaderStorageBufferArrayNonUniformIndexing",
            supported.shader_storage_buffer_array_non_uniform_indexing,
        ),
        (
            "descriptorBindingSampledImageUpdateAfterBind",
            supported.descriptor_binding_sampled_image_update_after_bind,
        ),
        (
            "descriptorBindingStorageBufferUpdateAfterBind",
            supported.descriptor_binding_storage_buffer_update_after_bind,
        ),
        (
            "descriptorBindingUpdateUnusedWhilePending",
            supported.descriptor_binding_update_unused_while_pending,
        ),
        (
            "descriptorBindingPartiallyBound",
            supported.descriptor_binding_partially_bound,
        ),
        ("runtimeDescriptorArray", supported.runtime_descriptor_array),
        ("scalarBlockLayout", supported.scalar_block_layout),
    ];

    let missing: Vec<&'static str> = checks
        .iter()
        .filter_map(|&(name, flag)| (flag == vk::FALSE).then_some(name))
        .collect();

    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

/// 探测指定物理设备的单轨 Bindless 特性与上限（不满足时直接返回错误，绝不回退）。
///
/// # Safety
/// 调用方必须保证 `instance` 与 `physical_device` 有效且彼此匹配。
pub unsafe fn query_bindless_support(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> RenderResult<BindlessDeviceCapabilities> {
    let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_features);
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };

    if let Err(missing) = validate_bindless_vulkan12_features(&vk12_features) {
        return Err(RenderError::NoSuitableDevice(format!(
            "physical device lacks required Vulkan 1.3 Bindless features: {}",
            missing.join(", ")
        )));
    }

    let mut vk12_props = vk::PhysicalDeviceVulkan12Properties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut vk12_props);
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

    Ok(BindlessDeviceCapabilities::from_vulkan12(true, &vk12_props))
}

/// 探测物理设备的 Bindless 能力快照（即使缺少特性也不报错，仅将 `supported` 置为 `false`）。
///
/// # Safety
/// 调用方必须保证 `instance` 与 `physical_device` 有效且彼此匹配。
#[must_use]
pub unsafe fn probe_bindless_capabilities(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> BindlessDeviceCapabilities {
    let mut vk12_features = vk::PhysicalDeviceVulkan12Features::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut vk12_features);
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };

    let supported = validate_bindless_vulkan12_features(&vk12_features).is_ok();

    let mut vk12_props = vk::PhysicalDeviceVulkan12Properties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut vk12_props);
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

    BindlessDeviceCapabilities::from_vulkan12(supported, &vk12_props)
}

/// 创建 [`VulkanBindlessPool`] 的显式容量配置。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindlessPoolConfig {
    /// 全局 2D 贴图槽位容量上限（`binding = 0`）。
    pub max_textures: u32,
    /// 全局立方体贴图槽位容量上限（`binding = 4`）。
    pub max_cubemaps: u32,
    /// 全局采样器槽位容量上限（`binding = 1`）。
    pub max_samplers: u32,
    /// 全局自定义 SSBO 槽位容量上限（`binding = 2`）。
    pub max_storage_buffers: u32,
    /// 全局材质槽位容量上限（`binding = 3`）。
    pub max_materials: u32,
    /// 单个材质槽位占用的固定字节步长（必须为非零且 16 字节对齐）。
    pub material_slot_bytes: u32,
}

impl BindlessPoolConfig {
    /// 面向桌面 GPU 与 Mesa Lavapipe 的标准推荐配置（4096 2D + 256 Cube = 4352 采样图像）。
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            max_textures: 4096,
            max_cubemaps: 256,
            max_samplers: 256,
            max_storage_buffers: 1024,
            max_materials: 4096,
            material_slot_bytes: 256,
        }
    }

    /// 校验配置基础不变量（非零、未触及哨兵 `u32::MAX`、材质步长对齐、无字节溢出）。
    pub fn validate_invariants(&self, caps: &BindlessDeviceCapabilities) -> RenderResult<()> {
        if !caps.supported {
            return Err(RenderError::NoSuitableDevice(
                "Vulkan 1.3 Bindless Descriptor Indexing is not enabled on this device".to_owned(),
            ));
        }
        if self.max_textures == 0
            || self.max_cubemaps == 0
            || self.max_samplers == 0
            || self.max_storage_buffers == 0
            || self.max_materials == 0
        {
            return Err(RenderError::InvalidInput(
                "bindless pool capacities must all be non-zero".to_owned(),
            ));
        }
        if self.max_textures == u32::MAX
            || self.max_cubemaps == u32::MAX
            || self.max_samplers == u32::MAX
            || self.max_storage_buffers == u32::MAX
            || self.max_materials == u32::MAX
        {
            return Err(RenderError::InvalidInput(
                "bindless pool capacities must be strictly less than u32::MAX (reserved sentinel)"
                    .to_owned(),
            ));
        }
        if self.material_slot_bytes == 0
            || !self
                .material_slot_bytes
                .is_multiple_of(MATERIAL_SLOT_ALIGNMENT)
        {
            return Err(RenderError::InvalidInput(format!(
                "material_slot_bytes ({}) must be a non-zero multiple of {MATERIAL_SLOT_ALIGNMENT}",
                self.material_slot_bytes
            )));
        }
        let _ = self.material_buffer_byte_len()?;
        Ok(())
    }

    /// 校验配置合法性以及是否处于物理设备 Bindless 能力上限内。
    pub fn validate(&self, caps: &BindlessDeviceCapabilities) -> RenderResult<()> {
        self.validate_invariants(caps)?;

        let max_sampled = caps.effective_max_sampled_images();
        let total_sampled = self.max_textures.saturating_add(self.max_cubemaps);
        if total_sampled > max_sampled {
            return Err(RenderError::InvalidInput(format!(
                "max_textures ({}) + max_cubemaps ({}) = {total_sampled} exceeds device sampled image limit ({max_sampled})",
                self.max_textures, self.max_cubemaps
            )));
        }
        let max_samp = caps.effective_max_samplers();
        if self.max_samplers > max_samp {
            return Err(RenderError::InvalidInput(format!(
                "max_samplers ({}) exceeds device limit ({max_samp})",
                self.max_samplers
            )));
        }
        let max_ssbo = caps.effective_max_storage_buffers();
        if self.max_storage_buffers > max_ssbo {
            return Err(RenderError::InvalidInput(format!(
                "max_storage_buffers ({}) exceeds device limit ({max_ssbo})",
                self.max_storage_buffers
            )));
        }

        Ok(())
    }

    /// 当物理设备（如低上限 Lavapipe）报告的描述符上限低于请求值时，执行安全降级钳位并输出诊断记录。
    pub fn clamp_to_capabilities(
        &self,
        caps: &BindlessDeviceCapabilities,
    ) -> RenderResult<(Self, Vec<String>)> {
        self.validate_invariants(caps)?;

        let mut clamped = *self;
        let mut diagnostics = Vec::new();

        let max_sampled = caps.effective_max_sampled_images();
        if max_sampled < 2 {
            return Err(RenderError::NoSuitableDevice(format!(
                "device sampled image limit ({max_sampled}) is too small for 2D + Cubemap bindless pools"
            )));
        }
        if !caps.meets_recommended_sampled_image_budget() {
            diagnostics.push(format!(
                "device max_update_after_bind_sampled_images ({max_sampled}) is below recommended budget ({RECOMMENDED_MIN_SAMPLED_IMAGES}); clamping capacities safely"
            ));
        }
        let requested_sampled = clamped.max_textures.saturating_add(clamped.max_cubemaps);
        if requested_sampled > max_sampled {
            let clamped_cubemaps = clamped.max_cubemaps.min((max_sampled / 16).max(1));
            let clamped_textures = max_sampled.saturating_sub(clamped_cubemaps).max(1);
            diagnostics.push(format!(
                "clamped bindless sampled images from ({} 2D + {} Cube) to ({clamped_textures} 2D + {clamped_cubemaps} Cube) for device limit {max_sampled}",
                clamped.max_textures, clamped.max_cubemaps
            ));
            clamped.max_textures = clamped_textures;
            clamped.max_cubemaps = clamped_cubemaps;
        }

        let max_samp = caps.effective_max_samplers();
        if max_samp == 0 {
            return Err(RenderError::NoSuitableDevice(
                "device reports zero UPDATE_AFTER_BIND samplers".to_owned(),
            ));
        }
        if clamped.max_samplers > max_samp {
            diagnostics.push(format!(
                "clamped bindless max_samplers from {} to device limit {max_samp}",
                clamped.max_samplers
            ));
            clamped.max_samplers = max_samp;
        }

        let max_ssbo = caps.effective_max_storage_buffers();
        if max_ssbo == 0 {
            return Err(RenderError::NoSuitableDevice(
                "device reports insufficient UPDATE_AFTER_BIND storage buffers".to_owned(),
            ));
        }
        if clamped.max_storage_buffers > max_ssbo {
            diagnostics.push(format!(
                "clamped bindless max_storage_buffers from {} to device limit {max_ssbo}",
                clamped.max_storage_buffers
            ));
            clamped.max_storage_buffers = max_ssbo;
        }

        Ok((clamped, diagnostics))
    }

    /// 计算全局材质 SSBO 所需的总字节长度（带溢出检查）。
    pub fn material_buffer_byte_len(&self) -> RenderResult<u64> {
        u64::from(self.max_materials)
            .checked_mul(u64::from(self.material_slot_bytes))
            .ok_or_else(|| {
                RenderError::InvalidInput("material SSBO byte length overflow".to_owned())
            })
    }
}

/// Bindless 采样器创建描述符（支持 LOD 范围与各向异性过滤，设备不支持时自动安全降级）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BindlessSamplerDesc {
    /// 放大过滤模式。
    pub mag_filter: vk::Filter,
    /// 缩小过滤模式。
    pub min_filter: vk::Filter,
    /// Mipmap 过滤模式。
    pub mipmap_mode: vk::SamplerMipmapMode,
    /// U 轴寻址模式。
    pub address_mode_u: vk::SamplerAddressMode,
    /// V 轴寻址模式。
    pub address_mode_v: vk::SamplerAddressMode,
    /// W 轴寻址模式（Cubemap / 3D 采样必用）。
    pub address_mode_w: vk::SamplerAddressMode,
    /// 最小采样 LOD 级别（默认 `0.0`）。
    pub min_lod: f32,
    /// 最大采样 LOD 级别（默认 `vk::LOD_CLAMP_NONE`）。
    pub max_lod: f32,
    /// 可选各向异性过滤上限（`None` 或 `<= 1.0` 表示禁用；设备不支持时自动降级关闭）。
    pub max_anisotropy: Option<f32>,
}

impl BindlessSamplerDesc {
    /// 线性滤波 + Clamp-To-Edge 采样器预设（适用于 IBL Prefilter / BRDF LUT）。
    #[must_use]
    pub const fn linear_clamp() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            max_anisotropy: None,
        }
    }

    /// 临近滤波 + Clamp-To-Edge 采样器预设（适合精确像素索引回归测试）。
    #[must_use]
    pub const fn nearest_clamp() -> Self {
        Self {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            max_anisotropy: None,
        }
    }

    /// 线性滤波 + Repeat 采样器预设。
    #[must_use]
    pub const fn linear_repeat() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: vk::SamplerAddressMode::REPEAT,
            address_mode_v: vk::SamplerAddressMode::REPEAT,
            address_mode_w: vk::SamplerAddressMode::REPEAT,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            max_anisotropy: None,
        }
    }

    /// 三线性 + 各向异性过滤采样器预设（当设备/Lavapipe 不支持各向异性时自动降级关闭）。
    #[must_use]
    pub const fn trilinear_anisotropic(max_anisotropy: f32) -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: vk::SamplerAddressMode::REPEAT,
            address_mode_v: vk::SamplerAddressMode::REPEAT,
            address_mode_w: vk::SamplerAddressMode::REPEAT,
            min_lod: 0.0,
            max_lod: vk::LOD_CLAMP_NONE,
            max_anisotropy: Some(max_anisotropy),
        }
    }

    /// 显式设置采样器的 `[min_lod, max_lod]` 范围。
    #[must_use]
    pub const fn with_lod_range(mut self, min_lod: f32, max_lod: f32) -> Self {
        self.min_lod = min_lod;
        self.max_lod = max_lod;
        self
    }

    /// 显式设置各向异性过滤上限。
    #[must_use]
    pub const fn with_max_anisotropy(mut self, max_anisotropy: Option<f32>) -> Self {
        self.max_anisotropy = max_anisotropy;
        self
    }
}

/// Bindless 2D 贴图上传描述符（支持 `R8G8B8A8_UNORM` / `R8G8B8A8_SRGB` / `R16G16_SFLOAT` / `R16G16B16A16_SFLOAT` 与多级 Mip）。
#[derive(Debug, Clone, Copy)]
pub struct BindlessTextureUploadDesc<'a> {
    /// 顶层（Mip 0）像素宽度（必须大于 0）。
    pub width: u32,
    /// 顶层（Mip 0）像素高度（必须大于 0）。
    pub height: u32,
    /// 贴图像素格式（支持 RGBA8 及 HDR 半精度浮点格式）。
    pub format: vk::Format,
    /// 按 Mip 级别顺序排列的原始像素字节切片（至少 1 级，且不超过完整金字塔深度）。
    pub mip_data: &'a [&'a [u8]],
}

/// 单次延迟销毁回收操作（`reclaim`）的统计结果。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BindlessReclaimStats {
    /// 本次真正销毁并回收槽位的 2D 贴图数量。
    pub textures_reclaimed: usize,
    /// 本次回收槽位的立方体贴图数量。
    pub cubemaps_reclaimed: usize,
    /// 本次真正销毁并回收槽位的采样器数量。
    pub samplers_reclaimed: usize,
    /// 本次真正销毁并回收槽位的自定义 SSBO 数量。
    pub storage_buffers_reclaimed: usize,
    /// 本次回收复用的材质槽位数量。
    pub materials_reclaimed: usize,
    /// 本次延迟销毁的外部挂接 Vulkan 视图/图像资源数量。
    pub deferred_resources_reclaimed: usize,
}

impl BindlessReclaimStats {
    /// 返回本次回收的资源与槽位总数。
    #[must_use]
    pub const fn total(&self) -> usize {
        self.textures_reclaimed
            + self.cubemaps_reclaimed
            + self.samplers_reclaimed
            + self.storage_buffers_reclaimed
            + self.materials_reclaimed
            + self.deferred_resources_reclaimed
    }
}

/// Bindless 资源池当前运行状态与显存统计快照。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindlessPoolStats {
    /// 当前活跃帧世代。
    pub current_generation: FrameGeneration,
    /// 已确认 GPU 完成的最新帧世代。
    pub completed_generation: FrameGeneration,
    /// 逻辑存活的 2D 贴图数量。
    pub live_textures: usize,
    /// 逻辑存活的立方体贴图数量。
    pub live_cubemaps: usize,
    /// 逻辑存活的采样器数量。
    pub live_samplers: usize,
    /// 逻辑存活的自定义 SSBO 数量。
    pub live_storage_buffers: usize,
    /// 逻辑存活的材质槽位数量。
    pub live_materials: usize,
    /// 等待帧世代完成后回收的 2D 贴图数量。
    pub pending_retire_textures: usize,
    /// 等待帧世代完成后回收的立方体贴图数量。
    pub pending_retire_cubemaps: usize,
    /// 等待帧世代完成后销毁的采样器数量。
    pub pending_retire_samplers: usize,
    /// 等待帧世代完成后销毁的自定义 SSBO 数量。
    pub pending_retire_storage_buffers: usize,
    /// 等待帧世代完成后回收的材质槽位数量。
    pub pending_retire_materials: usize,
    /// 等待帧世代完成后销毁的外部挂接 Vulkan 视图/图像资源数量。
    pub pending_deferred_resources: usize,
    /// 资源池当前持有的总显存字节数（含活跃资源、待延迟销毁资源与全局材质 SSBO）。
    pub vram_bytes: u64,
}

impl BindlessPoolStats {
    /// 返回当前仍待延迟回收的全部资源与槽位总数。
    #[must_use]
    pub const fn total_pending_retire(&self) -> usize {
        self.pending_retire_textures
            + self.pending_retire_cubemaps
            + self.pending_retire_samplers
            + self.pending_retire_storage_buffers
            + self.pending_retire_materials
            + self.pending_deferred_resources
    }

    /// 返回当前逻辑存活的全部资源与槽位总数。
    #[must_use]
    pub const fn total_live(&self) -> usize {
        self.live_textures
            + self.live_cubemaps
            + self.live_samplers
            + self.live_storage_buffers
            + self.live_materials
    }
}

/// 纯 CPU 代际安全槽位分配器：退场槽位绝不立即复用，仅在 `retire_gen <= completed_gen` 后归还。
#[derive(Debug)]
struct GenerationalSlotAllocator {
    capacity: u32,
    next_unallocated: u32,
    live: Vec<bool>,
    live_count: usize,
    free_list: Vec<u32>,
    retired: VecDeque<(u32, FrameGeneration)>,
}

impl GenerationalSlotAllocator {
    fn new(capacity: u32) -> Self {
        Self {
            capacity,
            next_unallocated: 0,
            live: Vec::new(),
            live_count: 0,
            free_list: Vec::new(),
            retired: VecDeque::new(),
        }
    }

    fn allocate(&mut self) -> Option<u32> {
        if let Some(slot) = self.free_list.pop() {
            self.live[slot as usize] = true;
            self.live_count += 1;
            return Some(slot);
        }
        if self.next_unallocated >= self.capacity {
            return None;
        }
        let slot = self.next_unallocated;
        self.next_unallocated += 1;
        self.live.push(true);
        self.live_count += 1;
        Some(slot)
    }

    fn is_live(&self, slot: u32) -> bool {
        self.live.get(slot as usize).copied().unwrap_or(false)
    }

    fn retire(&mut self, slot: u32, retire_gen: FrameGeneration) -> bool {
        let Some(flag) = self.live.get_mut(slot as usize) else {
            return false;
        };
        if !*flag {
            return false;
        }
        *flag = false;
        self.live_count -= 1;
        self.retired.push_back((slot, retire_gen));
        true
    }

    fn reclaim(&mut self, completed_gen: FrameGeneration) -> Vec<u32> {
        let mut reclaimed = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.retired.len());
        while let Some((slot, retire_gen)) = self.retired.pop_front() {
            if retire_gen <= completed_gen {
                self.free_list.push(slot);
                reclaimed.push(slot);
            } else {
                remaining.push_back((slot, retire_gen));
            }
        }
        self.retired = remaining;
        reclaimed
    }

    fn clear(&mut self) {
        self.next_unallocated = 0;
        self.live.clear();
        self.live_count = 0;
        self.free_list.clear();
        self.retired.clear();
    }

    const fn live_count(&self) -> usize {
        self.live_count
    }

    fn pending_retire_count(&self) -> usize {
        self.retired.len()
    }
}

enum TextureSlotEntry {
    Owned(GpuImage),
    External,
}

enum CubemapSlotEntry {
    External,
}

enum DeferredResource {
    ImageView(vk::ImageView),
    GpuImage(GpuImage),
}

struct RetiredTexture {
    retire_gen: FrameGeneration,
    image: GpuImage,
}

struct RetiredSampler {
    retire_gen: FrameGeneration,
    sampler: vk::Sampler,
}

struct RetiredBuffer {
    retire_gen: FrameGeneration,
    buffer: GpuBuffer,
}

struct RetiredDeferredResource {
    retire_gen: FrameGeneration,
    resource: DeferredResource,
}

/// 单轨 Vulkan 1.3 Bindless 全局资源池。
///
/// 统一持有单个 `UPDATE_AFTER_BIND` 全局描述符集：
/// - `binding = 0`：`SAMPLED_IMAGE[]`（全局 2D 贴图数组，句柄 [`BindlessTextureHandle`]）
/// - `binding = 1`：`SAMPLER[]`（全局采样器数组，句柄 [`BindlessSamplerHandle`]）
/// - `binding = 2`：`STORAGE_BUFFER[]`（全局自定义 SSBO 数组，句柄 [`BindlessBufferHandle`]）
/// - `binding = 3`：`STORAGE_BUFFER`（全局通用材质字节块 SSBO，句柄 [`MaterialHandle`]）
/// - `binding = 4`：`SAMPLED_IMAGE[]`（全局立方体贴图数组 `TextureCube[]`，句柄 [`BindlessCubemapHandle`]）
pub struct VulkanBindlessPool {
    ctx: DeviceContext,
    config: BindlessPoolConfig,
    diagnostics: Vec<String>,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    current_generation: FrameGeneration,
    completed_generation: FrameGeneration,

    texture_slots: GenerationalSlotAllocator,
    textures: Vec<Option<TextureSlotEntry>>,
    retired_textures: VecDeque<RetiredTexture>,

    cubemap_slots: GenerationalSlotAllocator,
    cubemaps: Vec<Option<CubemapSlotEntry>>,

    sampler_slots: GenerationalSlotAllocator,
    samplers: Vec<Option<vk::Sampler>>,
    retired_samplers: VecDeque<RetiredSampler>,

    buffer_slots: GenerationalSlotAllocator,
    buffers: Vec<Option<GpuBuffer>>,
    retired_buffers: VecDeque<RetiredBuffer>,

    material_slots: GenerationalSlotAllocator,
    material_buffer: GpuBuffer,

    retired_deferred: VecDeque<RetiredDeferredResource>,
    destroyed: bool,
}

impl VulkanBindlessPool {
    /// 基于已启用 Vulkan 1.3 Descriptor Indexing 的 [`DeviceContext`] 创建单轨 Bindless 资源池。
    ///
    /// 若设备（例如 Lavapipe）报告的 `maxDescriptorSetUpdateAfterBindSampledImages` 低于请求预算，
    /// 将自动安全钳位容量并记录诊断条目（可通过 [`Self::diagnostics`] 查询），避免硬崩溃。
    pub fn new(ctx: DeviceContext, config: BindlessPoolConfig) -> RenderResult<Self> {
        let (config, diagnostics) = config.clamp_to_capabilities(&ctx.bindless_caps)?;

        let material_bytes = config.material_buffer_byte_len()?;
        let material_buffer = GpuBuffer::new(
            &ctx,
            material_bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;

        let all_stages = vk::ShaderStageFlags::ALL;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_TEXTURES_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(config.max_textures)
                .stage_flags(all_stages),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_SAMPLERS_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(config.max_samplers)
                .stage_flags(all_stages),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_STORAGE_BUFFERS_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(config.max_storage_buffers)
                .stage_flags(all_stages),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_MATERIALS_BINDING)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(all_stages),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDLESS_CUBEMAPS_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(config.max_cubemaps)
                .stage_flags(all_stages),
        ];

        let bindless_array_flags = vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND;
        let binding_flags = [
            bindless_array_flags,
            bindless_array_flags,
            bindless_array_flags,
            vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING,
            bindless_array_flags,
        ];
        let mut binding_flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut binding_flags_info);

        let descriptor_set_layout =
            match unsafe { ctx.device.create_descriptor_set_layout(&layout_info, None) } {
                Ok(layout) => layout,
                Err(err) => {
                    let mut buf = material_buffer;
                    buf.destroy(&ctx.device);
                    return Err(err.into());
                }
            };

        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: config.max_textures.saturating_add(config.max_cubemaps),
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: config.max_samplers,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: config.max_storage_buffers.saturating_add(1),
            },
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);

        let descriptor_pool = match unsafe { ctx.device.create_descriptor_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(err) => {
                unsafe {
                    ctx.device
                        .destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                let mut buf = material_buffer;
                buf.destroy(&ctx.device);
                return Err(err.into());
            }
        };

        let set_layouts = [descriptor_set_layout];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&set_layouts);
        let descriptor_set = match unsafe { ctx.device.allocate_descriptor_sets(&alloc_info) } {
            Ok(sets) => sets[0],
            Err(err) => {
                unsafe {
                    ctx.device.destroy_descriptor_pool(descriptor_pool, None);
                    ctx.device
                        .destroy_descriptor_set_layout(descriptor_set_layout, None);
                }
                let mut buf = material_buffer;
                buf.destroy(&ctx.device);
                return Err(err.into());
            }
        };

        // 立即绑定全局材质 SSBO 到 binding = 3。
        let material_buf_info = vk::DescriptorBufferInfo::default()
            .buffer(material_buffer.buffer)
            .offset(0)
            .range(material_bytes);
        let material_write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(BINDLESS_MATERIALS_BINDING)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&material_buf_info));
        unsafe {
            ctx.device
                .update_descriptor_sets(std::slice::from_ref(&material_write), &[]);
        }

        Ok(Self {
            ctx,
            config,
            diagnostics,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_set,
            current_generation: FrameGeneration::ZERO,
            completed_generation: FrameGeneration::ZERO,
            texture_slots: GenerationalSlotAllocator::new(config.max_textures),
            textures: Vec::new(),
            retired_textures: VecDeque::new(),
            cubemap_slots: GenerationalSlotAllocator::new(config.max_cubemaps),
            cubemaps: Vec::new(),
            sampler_slots: GenerationalSlotAllocator::new(config.max_samplers),
            samplers: Vec::new(),
            retired_samplers: VecDeque::new(),
            buffer_slots: GenerationalSlotAllocator::new(config.max_storage_buffers),
            buffers: Vec::new(),
            retired_buffers: VecDeque::new(),
            material_slots: GenerationalSlotAllocator::new(config.max_materials),
            material_buffer,
            retired_deferred: VecDeque::new(),
            destroyed: false,
        })
    }

    /// 返回当前资源池的配置参数（可能已按物理设备能力上限安全钳位）。
    #[must_use]
    pub const fn config(&self) -> BindlessPoolConfig {
        self.config
    }

    /// 返回初始化与运行时产生的能力钳位/降级诊断信息列表。
    #[must_use]
    pub fn diagnostics(&self) -> &[String] {
        &self.diagnostics
    }

    /// 返回全局 Bindless `vk::DescriptorSetLayout`（供管线创建时绑定在 `set = 0`）。
    #[must_use]
    pub const fn descriptor_set_layout(&self) -> vk::DescriptorSetLayout {
        self.descriptor_set_layout
    }

    /// 返回全局 Bindless `vk::DescriptorSet`（供 Graphics / Compute Pass 直接绑定）。
    #[must_use]
    pub const fn descriptor_set(&self) -> vk::DescriptorSet {
        self.descriptor_set
    }

    /// 返回单个材质槽位的固定字节步长。
    #[must_use]
    pub const fn material_slot_bytes(&self) -> u32 {
        self.config.material_slot_bytes
    }

    /// 返回已确认 GPU 完成的最新帧世代。
    #[must_use]
    pub const fn completed_generation(&self) -> FrameGeneration {
        self.completed_generation
    }

    /// 推进当前帧世代编号（通常在每帧提交 GPU 后调用），返回新世代编号。
    pub fn advance_generation(&mut self) -> FrameGeneration {
        self.current_generation = self.current_generation.next();
        self.current_generation
    }

    /// 按已完成的 GPU 帧世代执行安全延迟销毁，仅释放 `retire_gen <= completed_generation` 的资源与槽位。
    ///
    /// - 当 `completed_generation > current_generation` 时显式报错（Fail-Fast），防止误传未来世代导致 GPU 在途资源被提前释放；
    /// - 当 `completed_generation < self.completed_generation` 时保持单调不倒退并幂等返回零回收。
    pub fn reclaim(
        &mut self,
        completed_generation: FrameGeneration,
    ) -> RenderResult<BindlessReclaimStats> {
        if completed_generation > self.current_generation {
            return Err(RenderError::InvalidInput(format!(
                "completed_generation ({completed_generation}) cannot exceed current_generation ({})",
                self.current_generation
            )));
        }
        if completed_generation < self.completed_generation {
            return Ok(BindlessReclaimStats::default());
        }
        self.completed_generation = completed_generation;

        let mut stats = BindlessReclaimStats::default();

        let reclaimed_tex_slots = self.texture_slots.reclaim(completed_generation);
        let mut remaining_tex = VecDeque::with_capacity(self.retired_textures.len());
        while let Some(mut entry) = self.retired_textures.pop_front() {
            if entry.retire_gen <= completed_generation {
                entry.image.destroy(&self.ctx.device);
            } else {
                remaining_tex.push_back(entry);
            }
        }
        self.retired_textures = remaining_tex;
        stats.textures_reclaimed = reclaimed_tex_slots.len();

        let reclaimed_cube_slots = self.cubemap_slots.reclaim(completed_generation);
        stats.cubemaps_reclaimed = reclaimed_cube_slots.len();

        let reclaimed_sampler_slots = self.sampler_slots.reclaim(completed_generation);
        let mut remaining_samplers = VecDeque::with_capacity(self.retired_samplers.len());
        while let Some(entry) = self.retired_samplers.pop_front() {
            if entry.retire_gen <= completed_generation {
                if entry.sampler != vk::Sampler::null() {
                    unsafe {
                        self.ctx.device.destroy_sampler(entry.sampler, None);
                    }
                }
                stats.samplers_reclaimed += 1;
            } else {
                remaining_samplers.push_back(entry);
            }
        }
        self.retired_samplers = remaining_samplers;
        debug_assert_eq!(reclaimed_sampler_slots.len(), stats.samplers_reclaimed);

        let reclaimed_buf_slots = self.buffer_slots.reclaim(completed_generation);
        let mut remaining_bufs = VecDeque::with_capacity(self.retired_buffers.len());
        while let Some(mut entry) = self.retired_buffers.pop_front() {
            if entry.retire_gen <= completed_generation {
                entry.buffer.destroy(&self.ctx.device);
                stats.storage_buffers_reclaimed += 1;
            } else {
                remaining_bufs.push_back(entry);
            }
        }
        self.retired_buffers = remaining_bufs;
        debug_assert_eq!(reclaimed_buf_slots.len(), stats.storage_buffers_reclaimed);

        let reclaimed_mat_slots = self.material_slots.reclaim(completed_generation);
        stats.materials_reclaimed = reclaimed_mat_slots.len();

        let mut remaining_deferred = VecDeque::with_capacity(self.retired_deferred.len());
        while let Some(entry) = self.retired_deferred.pop_front() {
            if entry.retire_gen <= completed_generation {
                match entry.resource {
                    DeferredResource::ImageView(view) => {
                        if view != vk::ImageView::null() {
                            unsafe {
                                self.ctx.device.destroy_image_view(view, None);
                            }
                        }
                    }
                    DeferredResource::GpuImage(mut img) => {
                        img.destroy(&self.ctx.device);
                    }
                }
                stats.deferred_resources_reclaimed += 1;
            } else {
                remaining_deferred.push_back(entry);
            }
        }
        self.retired_deferred = remaining_deferred;

        let _ = (
            reclaimed_tex_slots.len(),
            reclaimed_cube_slots.len(),
            reclaimed_sampler_slots.len(),
            reclaimed_buf_slots.len(),
        );

        Ok(stats)
    }

    /// 上传 RGBA8 贴图并分配全局 [`BindlessTextureHandle`]（使用指定命令池同步提交上传）。
    pub fn upload_texture_rgba8(
        &mut self,
        command_pool: vk::CommandPool,
        tex: &TextureRgba8,
    ) -> RenderResult<BindlessTextureHandle> {
        let ctx = self.ctx.clone();
        self.upload_texture_rgba8_with_submit(tex, &mut |record| {
            submit_one_time(&ctx, command_pool, |cmd| {
                record(cmd);
                Ok(())
            })
        })
    }

    /// 通过外部一次性命令提交器上传 RGBA8 贴图并分配全局 [`BindlessTextureHandle`]。
    pub fn upload_texture_rgba8_with_submit<F>(
        &mut self,
        tex: &TextureRgba8,
        submit: &mut F,
    ) -> RenderResult<BindlessTextureHandle>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        let mip_slices = [tex.pixels.as_slice()];
        self.upload_texture_2d_with_submit(
            &BindlessTextureUploadDesc {
                width: tex.width,
                height: tex.height,
                format: vk::Format::R8G8B8A8_UNORM,
                mip_data: &mip_slices,
            },
            submit,
        )
    }

    /// 上传通用格式（支持 `R8G8B8A8_UNORM` / `R8G8B8A8_SRGB` / `R16G16_SFLOAT` / `R16G16B16A16_SFLOAT` 与多级 Mip）2D 贴图并分配全局 [`BindlessTextureHandle`]。
    pub fn upload_texture_2d(
        &mut self,
        command_pool: vk::CommandPool,
        desc: &BindlessTextureUploadDesc<'_>,
    ) -> RenderResult<BindlessTextureHandle> {
        let ctx = self.ctx.clone();
        self.upload_texture_2d_with_submit(desc, &mut |record| {
            submit_one_time(&ctx, command_pool, |cmd| {
                record(cmd);
                Ok(())
            })
        })
    }

    /// 通过外部一次性命令提交器上传通用格式/多级 Mip 2D 贴图并分配全局 [`BindlessTextureHandle`]。
    pub fn upload_texture_2d_with_submit<F>(
        &mut self,
        desc: &BindlessTextureUploadDesc<'_>,
        submit: &mut F,
    ) -> RenderResult<BindlessTextureHandle>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        self.ensure_not_destroyed()?;
        let Some(slot) = self.texture_slots.allocate() else {
            return Err(RenderError::InvalidInput(format!(
                "bindless texture pool exhausted (capacity={})",
                self.config.max_textures
            )));
        };

        let gpu_image = match upload_2d_image_for_bindless(&self.ctx, submit, desc) {
            Ok(img) => img,
            Err(err) => {
                // 上传失败时将刚刚分配的未暴露槽位立即退回空闲表。
                self.rollback_texture_slot(slot);
                return Err(err);
            }
        };

        self.write_texture_descriptor(slot, gpu_image.view);
        self.store_texture_slot(slot, TextureSlotEntry::Owned(gpu_image));
        Ok(BindlessTextureHandle::new(slot))
    }

    /// 以非拥有式注册外部 2D `vk::ImageView` 到 `binding = 0`（如 BRDF LUT、IBL 2D 缓存或 RenderGraph 画布视图）。
    ///
    /// 调用方负责外部图像底层内存生命周期；如需随帧世代安全销毁视图，可配合 [`Self::defer_destroy_image_view`] 或 [`Self::defer_destroy_image`]。
    pub fn register_external_texture_2d(
        &mut self,
        view: vk::ImageView,
    ) -> RenderResult<BindlessTextureHandle> {
        self.ensure_not_destroyed()?;
        if view == vk::ImageView::null() {
            return Err(RenderError::InvalidInput(
                "cannot register null vk::ImageView as external 2D texture".to_owned(),
            ));
        }
        let Some(slot) = self.texture_slots.allocate() else {
            return Err(RenderError::InvalidInput(format!(
                "bindless texture pool exhausted (capacity={})",
                self.config.max_textures
            )));
        };

        self.write_texture_descriptor(slot, view);
        self.store_texture_slot(slot, TextureSlotEntry::External);
        Ok(BindlessTextureHandle::new(slot))
    }

    /// 注销外部或自有 2D 贴图句柄并进入 `FrameGeneration` 槽位冷却（若是自有贴图同时延迟销毁显存）。
    pub fn unregister_texture_2d(&mut self, handle: BindlessTextureHandle) -> RenderResult<()> {
        self.destroy_texture(handle)
    }

    /// 安排指定贴图句柄按当前帧世代安全延迟销毁/注销（句柄立即逻辑失效）。
    pub fn destroy_texture(&mut self, handle: BindlessTextureHandle) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        if !handle.is_valid()
            || !self
                .texture_slots
                .retire(handle.raw(), self.current_generation)
        {
            return Err(RenderError::InvalidInput(format!(
                "cannot destroy invalid or already retired texture handle: {handle}"
            )));
        }
        let slot = handle.raw();
        if let Some(entry) = self.textures.get_mut(slot as usize).and_then(Option::take)
            && let TextureSlotEntry::Owned(image) = entry
        {
            self.retired_textures.push_back(RetiredTexture {
                retire_gen: self.current_generation,
                image,
            });
        }
        Ok(())
    }

    /// 以非拥有式注册外部立方体贴图 `vk::ImageView`（`TYPE_CUBE`）到独立 `binding = 4`（`TextureCube[]`）。
    pub fn register_external_cubemap(
        &mut self,
        view: vk::ImageView,
    ) -> RenderResult<BindlessCubemapHandle> {
        self.ensure_not_destroyed()?;
        if view == vk::ImageView::null() {
            return Err(RenderError::InvalidInput(
                "cannot register null vk::ImageView as external cubemap".to_owned(),
            ));
        }
        let Some(slot) = self.cubemap_slots.allocate() else {
            return Err(RenderError::InvalidInput(format!(
                "bindless cubemap pool exhausted (capacity={})",
                self.config.max_cubemaps
            )));
        };

        self.write_cubemap_descriptor(slot, view);
        self.store_cubemap_slot(slot, CubemapSlotEntry::External);
        Ok(BindlessCubemapHandle::new(slot))
    }

    /// 无竞争替换已注册立方体贴图句柄：分配全新槽位写入 `new_view`，并将旧句柄按当前帧世代退场冷却。
    ///
    /// 绝不原地覆写在途描述符槽位，确保 GPU 在途命令缓冲采样旧立方体贴图时零 VVL 竞争/悬空句柄报错。
    pub fn replace_cubemap(
        &mut self,
        old_handle: BindlessCubemapHandle,
        new_view: vk::ImageView,
    ) -> RenderResult<BindlessCubemapHandle> {
        self.ensure_not_destroyed()?;
        if new_view == vk::ImageView::null() {
            return Err(RenderError::InvalidInput(
                "cannot replace cubemap with null vk::ImageView".to_owned(),
            ));
        }
        if !self.is_cubemap_valid(old_handle) {
            return Err(RenderError::InvalidInput(format!(
                "cannot replace invalid or already retired cubemap handle: {old_handle}"
            )));
        }
        let new_handle = self.register_external_cubemap(new_view)?;
        self.unregister_cubemap(old_handle)?;
        Ok(new_handle)
    }

    /// 注销立方体贴图句柄并进入 `FrameGeneration` 双段延迟回收（句柄立即失效，槽位待 GPU 世代完成后复用）。
    pub fn unregister_cubemap(&mut self, handle: BindlessCubemapHandle) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        if !handle.is_valid()
            || !self
                .cubemap_slots
                .retire(handle.raw(), self.current_generation)
        {
            return Err(RenderError::InvalidInput(format!(
                "cannot unregister invalid or already retired cubemap handle: {handle}"
            )));
        }
        let slot = handle.raw();
        if let Some(entry) = self.cubemaps.get_mut(slot as usize) {
            *entry = None;
        }
        Ok(())
    }

    /// 将外部 `vk::ImageView` 挂接到当前帧世代的延迟销毁队列，与槽位冷却同步在 `reclaim` 时销毁。
    pub fn defer_destroy_image_view(&mut self, view: vk::ImageView) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        if view == vk::ImageView::null() {
            return Ok(());
        }
        self.retired_deferred.push_back(RetiredDeferredResource {
            retire_gen: self.current_generation,
            resource: DeferredResource::ImageView(view),
        });
        Ok(())
    }

    /// 将外部 [`GpuImage`] 挂接到当前帧世代的延迟销毁队列，与槽位冷却同步在 `reclaim` 时销毁。
    pub fn defer_destroy_image(&mut self, image: GpuImage) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        self.retired_deferred.push_back(RetiredDeferredResource {
            retire_gen: self.current_generation,
            resource: DeferredResource::GpuImage(image),
        });
        Ok(())
    }

    /// 创建采样器并分配全局 [`BindlessSamplerHandle`]（自动按设备能力钳位或降级各向异性过滤）。
    pub fn create_sampler(
        &mut self,
        desc: BindlessSamplerDesc,
    ) -> RenderResult<BindlessSamplerHandle> {
        self.ensure_not_destroyed()?;
        let Some(slot) = self.sampler_slots.allocate() else {
            return Err(RenderError::InvalidInput(format!(
                "bindless sampler pool exhausted (capacity={})",
                self.config.max_samplers
            )));
        };

        let min_lod = if desc.min_lod.is_finite() && desc.min_lod >= 0.0 {
            desc.min_lod
        } else {
            0.0
        };
        let max_lod = if desc.max_lod.is_finite() && desc.max_lod >= min_lod {
            desc.max_lod
        } else {
            vk::LOD_CLAMP_NONE.max(min_lod)
        };

        let (anisotropy_enable, max_anisotropy) = match desc.max_anisotropy {
            Some(requested) if requested.is_finite() && requested > 1.0 => {
                let device_limit = self.ctx.device_properties.limits.max_sampler_anisotropy;
                if self.ctx.sampler_anisotropy_enabled
                    && self.ctx.device_features.sampler_anisotropy == vk::TRUE
                    && device_limit > 1.0
                {
                    let clamped = requested.clamp(1.0, device_limit);
                    if clamped < requested {
                        self.diagnostics.push(format!(
                            "clamped sampler max_anisotropy from {requested} to device limit {device_limit}"
                        ));
                    }
                    (true, clamped)
                } else {
                    self.diagnostics.push(format!(
                        "samplerAnisotropy unsupported on device; downgraded requested anisotropy {requested} to disabled"
                    ));
                    (false, 1.0)
                }
            }
            _ => (false, 1.0),
        };

        let create_info = vk::SamplerCreateInfo::default()
            .mag_filter(desc.mag_filter)
            .min_filter(desc.min_filter)
            .mipmap_mode(desc.mipmap_mode)
            .address_mode_u(desc.address_mode_u)
            .address_mode_v(desc.address_mode_v)
            .address_mode_w(desc.address_mode_w)
            .min_lod(min_lod)
            .max_lod(max_lod)
            .anisotropy_enable(anisotropy_enable)
            .max_anisotropy(max_anisotropy);
        let sampler = match unsafe { self.ctx.device.create_sampler(&create_info, None) } {
            Ok(s) => s,
            Err(err) => {
                self.rollback_sampler_slot(slot);
                return Err(err.into());
            }
        };

        self.write_sampler_descriptor(slot, sampler);
        self.store_sampler_slot(slot, sampler);
        Ok(BindlessSamplerHandle::new(slot))
    }

    /// 安排指定采样器句柄按当前帧世代安全延迟销毁（句柄立即逻辑失效）。
    pub fn destroy_sampler(&mut self, handle: BindlessSamplerHandle) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        if !handle.is_valid()
            || !self
                .sampler_slots
                .retire(handle.raw(), self.current_generation)
        {
            return Err(RenderError::InvalidInput(format!(
                "cannot destroy invalid or already retired sampler handle: {handle}"
            )));
        }
        let slot = handle.raw();
        if let Some(sampler) = self.samplers.get_mut(slot as usize).and_then(Option::take) {
            self.retired_samplers.push_back(RetiredSampler {
                retire_gen: self.current_generation,
                sampler,
            });
        }
        Ok(())
    }

    /// 创建主机可见的自定义 SSBO（可带初始字节载荷）并分配全局 [`BindlessBufferHandle`]。
    pub fn create_storage_buffer(
        &mut self,
        byte_size: u64,
        initial_data: Option<&[u8]>,
    ) -> RenderResult<BindlessBufferHandle> {
        self.ensure_not_destroyed()?;
        if byte_size == 0 {
            return Err(RenderError::InvalidInput(
                "storage buffer byte_size must be non-zero".to_owned(),
            ));
        }
        if let Some(data) = initial_data
            && (data.len() as u64) > byte_size
        {
            return Err(RenderError::InvalidInput(format!(
                "initial storage buffer data ({}) exceeds byte_size ({byte_size})",
                data.len()
            )));
        }

        let Some(slot) = self.buffer_slots.allocate() else {
            return Err(RenderError::InvalidInput(format!(
                "bindless storage buffer pool exhausted (capacity={})",
                self.config.max_storage_buffers
            )));
        };

        let mut buffer = match GpuBuffer::new(
            &self.ctx,
            byte_size,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        ) {
            Ok(buf) => buf,
            Err(err) => {
                self.rollback_buffer_slot(slot);
                return Err(err);
            }
        };

        if let Some(data) = initial_data
            && let Err(err) = buffer.write_bytes(&self.ctx.device, data)
        {
            buffer.destroy(&self.ctx.device);
            self.rollback_buffer_slot(slot);
            return Err(err);
        }

        self.write_storage_buffer_descriptor(slot, buffer.buffer, byte_size);
        self.store_buffer_slot(slot, buffer);
        Ok(BindlessBufferHandle::new(slot))
    }

    /// 使用强类型 `#[repr(C)] + Pod` 切片创建自定义 SSBO 并返回 [`BindlessBufferHandle`]。
    pub fn create_storage_buffer_from_slice<T: Pod>(
        &mut self,
        items: &[T],
    ) -> RenderResult<BindlessBufferHandle> {
        let bytes = bytemuck::cast_slice(items);
        if bytes.is_empty() {
            return Err(RenderError::InvalidInput(
                "storage buffer slice must be non-empty".to_owned(),
            ));
        }
        self.create_storage_buffer(bytes.len() as u64, Some(bytes))
    }

    /// 覆盖写入指定自定义 SSBO 的字节内容。
    ///
    /// 注意：原地覆写要求调用方保证无在途 GPU 命令缓冲同时读取该句柄；
    /// 若需跨帧无竞争替换，请分配新缓冲并调用 [`Self::destroy_storage_buffer`] 走延迟销毁。
    pub fn update_storage_buffer(
        &self,
        handle: BindlessBufferHandle,
        data: &[u8],
    ) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        let buf = self.live_storage_buffer(handle)?;
        buf.write_bytes(&self.ctx.device, data)
    }

    /// 从指定自定义 SSBO 读回字节内容（用于 GPU 计算结果回读与回归测试）。
    pub fn read_storage_buffer(
        &self,
        handle: BindlessBufferHandle,
        byte_len: usize,
    ) -> RenderResult<Vec<u8>> {
        self.ensure_not_destroyed()?;
        let buf = self.live_storage_buffer(handle)?;
        buf.read_bytes(&self.ctx.device, byte_len)
    }

    /// 安排指定自定义 SSBO 句柄按当前帧世代安全延迟销毁（句柄立即逻辑失效）。
    pub fn destroy_storage_buffer(&mut self, handle: BindlessBufferHandle) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        if !handle.is_valid()
            || !self
                .buffer_slots
                .retire(handle.raw(), self.current_generation)
        {
            return Err(RenderError::InvalidInput(format!(
                "cannot destroy invalid or already retired storage buffer handle: {handle}"
            )));
        }
        let slot = handle.raw();
        if let Some(buffer) = self.buffers.get_mut(slot as usize).and_then(Option::take) {
            self.retired_buffers.push_back(RetiredBuffer {
                retire_gen: self.current_generation,
                buffer,
            });
        }
        Ok(())
    }

    /// 上传任意 `#[repr(C)] + Pod` 材质载荷至全局材质 SSBO，返回通用 [`MaterialHandle`]。
    pub fn upload_material<T: Pod>(&mut self, payload: &T) -> RenderResult<MaterialHandle> {
        if size_of::<T>() == 0 {
            return Err(RenderError::InvalidInput(
                "material payload type must be non-zero sized".to_owned(),
            ));
        }
        self.upload_material_bytes(bytemuck::bytes_of(payload))
    }

    /// 上传原始字节材质载荷至全局材质 SSBO，返回通用 [`MaterialHandle`]。
    pub fn upload_material_bytes(&mut self, bytes: &[u8]) -> RenderResult<MaterialHandle> {
        self.ensure_not_destroyed()?;
        self.validate_material_payload_len(bytes.len())?;

        let Some(slot) = self.material_slots.allocate() else {
            return Err(RenderError::InvalidInput(format!(
                "bindless material pool exhausted (capacity={})",
                self.config.max_materials
            )));
        };

        if let Err(err) = self.write_material_slot_bytes(slot, bytes) {
            self.rollback_material_slot(slot);
            return Err(err);
        }
        Ok(MaterialHandle::new(slot))
    }

    /// 原地更新已存活 [`MaterialHandle`] 对应的材质载荷。
    ///
    /// 注意：原地覆写要求调用方保证无在途 GPU 命令缓冲同时读取该材质槽位；
    /// 若需跨帧无竞争替换，请分配新句柄并调用 [`Self::destroy_material`] 走延迟销毁。
    pub fn update_material<T: Pod>(
        &mut self,
        handle: MaterialHandle,
        payload: &T,
    ) -> RenderResult<()> {
        if size_of::<T>() == 0 {
            return Err(RenderError::InvalidInput(
                "material payload type must be non-zero sized".to_owned(),
            ));
        }
        self.update_material_bytes(handle, bytemuck::bytes_of(payload))
    }

    /// 原地更新已存活 [`MaterialHandle`] 对应的原始材质字节块。
    pub fn update_material_bytes(
        &mut self,
        handle: MaterialHandle,
        bytes: &[u8],
    ) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        if !self.is_material_valid(handle) {
            return Err(RenderError::InvalidInput(format!(
                "cannot update invalid or retired material handle: {handle}"
            )));
        }
        self.validate_material_payload_len(bytes.len())?;
        self.write_material_slot_bytes(handle.raw(), bytes)
    }

    /// 安排指定材质句柄按当前帧世代安全延迟释放（句柄立即逻辑失效，槽位待 GPU 完成后复用）。
    pub fn destroy_material(&mut self, handle: MaterialHandle) -> RenderResult<()> {
        self.ensure_not_destroyed()?;
        if !handle.is_valid()
            || !self
                .material_slots
                .retire(handle.raw(), self.current_generation)
        {
            return Err(RenderError::InvalidInput(format!(
                "cannot destroy invalid or already retired material handle: {handle}"
            )));
        }
        Ok(())
    }

    /// 查询存活材质句柄在全局材质 SSBO 中的字节偏移量。
    pub fn material_byte_offset(&self, handle: MaterialHandle) -> RenderResult<u64> {
        if !self.is_material_valid(handle) {
            return Err(RenderError::InvalidInput(format!(
                "invalid or retired material handle: {handle}"
            )));
        }
        Ok(u64::from(handle.raw()) * u64::from(self.config.material_slot_bytes))
    }

    /// 返回资源池当前存活/待回收计数与总显存占用快照。
    #[must_use]
    pub fn stats(&self) -> BindlessPoolStats {
        let live_tex_bytes: u64 = self
            .textures
            .iter()
            .flatten()
            .map(|entry| match entry {
                TextureSlotEntry::Owned(img) => img.size,
                TextureSlotEntry::External => 0,
            })
            .sum();
        let retired_tex_bytes: u64 = self
            .retired_textures
            .iter()
            .map(|entry| entry.image.size)
            .sum();
        let deferred_img_bytes: u64 = self
            .retired_deferred
            .iter()
            .map(|entry| match &entry.resource {
                DeferredResource::ImageView(_) => 0,
                DeferredResource::GpuImage(img) => img.size,
            })
            .sum();
        let live_buf_bytes: u64 = self.buffers.iter().flatten().map(|buf| buf.size).sum();
        let retired_buf_bytes: u64 = self
            .retired_buffers
            .iter()
            .map(|entry| entry.buffer.size)
            .sum();

        BindlessPoolStats {
            current_generation: self.current_generation,
            completed_generation: self.completed_generation,
            live_textures: self.texture_slots.live_count(),
            live_cubemaps: self.cubemap_slots.live_count(),
            live_samplers: self.sampler_slots.live_count(),
            live_storage_buffers: self.buffer_slots.live_count(),
            live_materials: self.material_slots.live_count(),
            pending_retire_textures: self.texture_slots.pending_retire_count(),
            pending_retire_cubemaps: self.cubemap_slots.pending_retire_count(),
            pending_retire_samplers: self.sampler_slots.pending_retire_count(),
            pending_retire_storage_buffers: self.buffer_slots.pending_retire_count(),
            pending_retire_materials: self.material_slots.pending_retire_count(),
            pending_deferred_resources: self.retired_deferred.len(),
            vram_bytes: live_tex_bytes
                + retired_tex_bytes
                + deferred_img_bytes
                + live_buf_bytes
                + retired_buf_bytes
                + self.material_buffer.size,
        }
    }

    /// 显式释放全部活跃与待回收 GPU 资源、描述符池与描述符集布局（调用前需保证 GPU 空闲）。
    pub fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;

        for entry in self.textures.iter_mut().flatten() {
            if let TextureSlotEntry::Owned(img) = entry {
                img.destroy(&self.ctx.device);
            }
        }
        self.textures.clear();
        while let Some(mut entry) = self.retired_textures.pop_front() {
            entry.image.destroy(&self.ctx.device);
        }
        self.texture_slots.clear();

        self.cubemaps.clear();
        self.cubemap_slots.clear();

        while let Some(entry) = self.retired_deferred.pop_front() {
            match entry.resource {
                DeferredResource::ImageView(view) => {
                    if view != vk::ImageView::null() {
                        unsafe {
                            self.ctx.device.destroy_image_view(view, None);
                        }
                    }
                }
                DeferredResource::GpuImage(mut img) => {
                    img.destroy(&self.ctx.device);
                }
            }
        }

        for sampler in self.samplers.iter_mut().flatten() {
            if *sampler != vk::Sampler::null() {
                unsafe {
                    self.ctx.device.destroy_sampler(*sampler, None);
                }
                *sampler = vk::Sampler::null();
            }
        }
        self.samplers.clear();
        while let Some(entry) = self.retired_samplers.pop_front() {
            if entry.sampler != vk::Sampler::null() {
                unsafe {
                    self.ctx.device.destroy_sampler(entry.sampler, None);
                }
            }
        }
        self.sampler_slots.clear();

        for buf in self.buffers.iter_mut().flatten() {
            buf.destroy(&self.ctx.device);
        }
        self.buffers.clear();
        while let Some(mut entry) = self.retired_buffers.pop_front() {
            entry.buffer.destroy(&self.ctx.device);
        }
        self.buffer_slots.clear();

        self.material_slots.clear();
        self.material_buffer.destroy(&self.ctx.device);

        unsafe {
            if self.descriptor_pool != vk::DescriptorPool::null() {
                self.ctx
                    .device
                    .destroy_descriptor_pool(self.descriptor_pool, None);
                self.descriptor_pool = vk::DescriptorPool::null();
                self.descriptor_set = vk::DescriptorSet::null();
            }
            if self.descriptor_set_layout != vk::DescriptorSetLayout::null() {
                self.ctx
                    .device
                    .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
                self.descriptor_set_layout = vk::DescriptorSetLayout::null();
            }
        }
    }

    fn ensure_not_destroyed(&self) -> RenderResult<()> {
        if self.destroyed {
            return Err(RenderError::InvalidInput(
                "bindless resource pool has already been destroyed".to_owned(),
            ));
        }
        Ok(())
    }

    fn validate_material_payload_len(&self, byte_len: usize) -> RenderResult<()> {
        if byte_len == 0 {
            return Err(RenderError::InvalidInput(
                "material payload bytes must be non-empty".to_owned(),
            ));
        }
        if byte_len > self.config.material_slot_bytes as usize {
            return Err(RenderError::InvalidInput(format!(
                "material payload size ({byte_len} bytes) exceeds slot stride ({} bytes)",
                self.config.material_slot_bytes
            )));
        }
        Ok(())
    }

    fn write_material_slot_bytes(&self, slot: u32, bytes: &[u8]) -> RenderResult<()> {
        let stride = self.config.material_slot_bytes as usize;
        let offset = (slot as u64) * (stride as u64);
        let mut padded = vec![0_u8; stride];
        padded[..bytes.len()].copy_from_slice(bytes);
        self.material_buffer
            .write_bytes_at(&self.ctx.device, offset, &padded)
    }

    fn live_storage_buffer(&self, handle: BindlessBufferHandle) -> RenderResult<&GpuBuffer> {
        if !self.is_buffer_valid(handle) {
            return Err(RenderError::InvalidInput(format!(
                "invalid or retired storage buffer handle: {handle}"
            )));
        }
        self.buffers
            .get(handle.raw() as usize)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                RenderError::InvalidInput(format!("storage buffer slot missing for {handle}"))
            })
    }

    fn write_texture_descriptor(&self, slot: u32, view: vk::ImageView) {
        let image_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_TEXTURES_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&image_info));
        unsafe {
            self.ctx
                .device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }
    }

    fn write_sampler_descriptor(&self, slot: u32, sampler: vk::Sampler) {
        let image_info = vk::DescriptorImageInfo::default().sampler(sampler);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_SAMPLERS_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&image_info));
        unsafe {
            self.ctx
                .device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }
    }

    fn write_storage_buffer_descriptor(&self, slot: u32, buffer: vk::Buffer, range: u64) {
        let buf_info = vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(range);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_STORAGE_BUFFERS_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&buf_info));
        unsafe {
            self.ctx
                .device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }
    }

    fn write_cubemap_descriptor(&self, slot: u32, view: vk::ImageView) {
        let image_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDLESS_CUBEMAPS_BINDING)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&image_info));
        unsafe {
            self.ctx
                .device
                .update_descriptor_sets(std::slice::from_ref(&write), &[]);
        }
    }

    fn store_texture_slot(&mut self, slot: u32, entry: TextureSlotEntry) {
        let idx = slot as usize;
        if idx >= self.textures.len() {
            self.textures.resize_with(idx + 1, || None);
        }
        self.textures[idx] = Some(entry);
    }

    fn store_cubemap_slot(&mut self, slot: u32, entry: CubemapSlotEntry) {
        let idx = slot as usize;
        if idx >= self.cubemaps.len() {
            self.cubemaps.resize_with(idx + 1, || None);
        }
        self.cubemaps[idx] = Some(entry);
    }

    fn store_sampler_slot(&mut self, slot: u32, sampler: vk::Sampler) {
        let idx = slot as usize;
        if idx >= self.samplers.len() {
            self.samplers.resize_with(idx + 1, || None);
        }
        self.samplers[idx] = Some(sampler);
    }

    fn store_buffer_slot(&mut self, slot: u32, buffer: GpuBuffer) {
        let idx = slot as usize;
        if idx >= self.buffers.len() {
            self.buffers.resize_with(idx + 1, || None);
        }
        self.buffers[idx] = Some(buffer);
    }

    fn rollback_texture_slot(&mut self, slot: u32) {
        self.texture_slots.live[slot as usize] = false;
        self.texture_slots.live_count -= 1;
        self.texture_slots.free_list.push(slot);
    }

    fn rollback_sampler_slot(&mut self, slot: u32) {
        self.sampler_slots.live[slot as usize] = false;
        self.sampler_slots.live_count -= 1;
        self.sampler_slots.free_list.push(slot);
    }

    fn rollback_buffer_slot(&mut self, slot: u32) {
        self.buffer_slots.live[slot as usize] = false;
        self.buffer_slots.live_count -= 1;
        self.buffer_slots.free_list.push(slot);
    }

    fn rollback_material_slot(&mut self, slot: u32) {
        self.material_slots.live[slot as usize] = false;
        self.material_slots.live_count -= 1;
        self.material_slots.free_list.push(slot);
    }
}

impl Drop for VulkanBindlessPool {
    fn drop(&mut self) {
        self.destroy();
    }
}

impl BindlessResourcePool for VulkanBindlessPool {
    fn current_generation(&self) -> FrameGeneration {
        self.current_generation
    }

    fn is_texture_valid(&self, handle: BindlessTextureHandle) -> bool {
        !self.destroyed && handle.is_valid() && self.texture_slots.is_live(handle.raw())
    }

    fn is_buffer_valid(&self, handle: BindlessBufferHandle) -> bool {
        !self.destroyed && handle.is_valid() && self.buffer_slots.is_live(handle.raw())
    }

    fn is_sampler_valid(&self, handle: BindlessSamplerHandle) -> bool {
        !self.destroyed && handle.is_valid() && self.sampler_slots.is_live(handle.raw())
    }

    fn is_material_valid(&self, handle: MaterialHandle) -> bool {
        !self.destroyed && handle.is_valid() && self.material_slots.is_live(handle.raw())
    }

    fn is_cubemap_valid(&self, handle: BindlessCubemapHandle) -> bool {
        !self.destroyed && handle.is_valid() && self.cubemap_slots.is_live(handle.raw())
    }
}

/// 返回 Bindless 2D 贴图上传所支持格式的每像素字节数。
fn bindless_upload_format_bpp(format: vk::Format) -> RenderResult<usize> {
    match format {
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB | vk::Format::R16G16_SFLOAT => Ok(4),
        vk::Format::R16G16B16A16_SFLOAT => Ok(8),
        other => Err(RenderError::InvalidInput(format!(
            "unsupported bindless 2D texture upload format: {other:?}"
        ))),
    }
}

/// 将通用 2D 贴图（支持多级 Mip 与 HDR 半精度浮点格式）上传至设备本地显存并转换至 `SHADER_READ_ONLY_OPTIMAL`。
fn upload_2d_image_for_bindless<F>(
    ctx: &DeviceContext,
    submit: &mut F,
    desc: &BindlessTextureUploadDesc<'_>,
) -> RenderResult<GpuImage>
where
    F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
{
    if desc.width == 0 || desc.height == 0 {
        return Err(RenderError::InvalidInput(format!(
            "bindless 2D texture dimensions must be non-zero, got {}x{}",
            desc.width, desc.height
        )));
    }
    if desc.mip_data.is_empty() {
        return Err(RenderError::InvalidInput(
            "bindless 2D texture mip_data must contain at least mip level 0".to_owned(),
        ));
    }
    let bpp = bindless_upload_format_bpp(desc.format)?;
    let max_mips = 32_u32 - desc.width.max(desc.height).leading_zeros();
    let mip_levels = u32::try_from(desc.mip_data.len()).map_err(|_| {
        RenderError::InvalidInput("bindless 2D texture mip_data length overflow".to_owned())
    })?;
    if mip_levels > max_mips {
        return Err(RenderError::InvalidInput(format!(
            "bindless 2D texture mip count ({mip_levels}) exceeds full pyramid ({max_mips}) for {}x{}",
            desc.width, desc.height
        )));
    }

    let mut total_bytes: usize = 0;
    let mut regions = Vec::with_capacity(desc.mip_data.len());
    for (mip, bytes) in desc.mip_data.iter().enumerate() {
        let mip_u32 = mip as u32;
        let mip_w = (desc.width >> mip_u32).max(1);
        let mip_h = (desc.height >> mip_u32).max(1);
        let expected_len = (mip_w as usize)
            .checked_mul(mip_h as usize)
            .and_then(|px| px.checked_mul(bpp))
            .ok_or_else(|| {
                RenderError::InvalidInput("bindless 2D texture mip byte size overflow".to_owned())
            })?;
        if bytes.len() != expected_len {
            return Err(RenderError::InvalidInput(format!(
                "bindless 2D texture mip {mip_u32} ({mip_w}x{mip_h}, {:?}) expected {expected_len} bytes, got {}",
                desc.format,
                bytes.len()
            )));
        }
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(total_bytes as vk::DeviceSize)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: mip_u32,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: mip_w,
                    height: mip_h,
                    depth: 1,
                }),
        );
        total_bytes = total_bytes.checked_add(expected_len).ok_or_else(|| {
            RenderError::InvalidInput("bindless 2D texture total staging bytes overflow".to_owned())
        })?;
    }

    let mut image = GpuImage::new(
        ctx,
        ImageDesc {
            width: desc.width,
            height: desc.height,
            mip_levels,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: desc.format,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;

    let mut staging = match GpuBuffer::new(
        ctx,
        total_bytes as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    ) {
        Ok(buf) => buf,
        Err(err) => {
            image.destroy(&ctx.device);
            return Err(err);
        }
    };

    let mut write_offset: u64 = 0;
    for bytes in desc.mip_data {
        if let Err(err) = staging.write_bytes_at(&ctx.device, write_offset, bytes) {
            staging.destroy(&ctx.device);
            image.destroy(&ctx.device);
            return Err(err);
        }
        write_offset += bytes.len() as u64;
    }

    let upload_res = submit(&mut |cmd| {
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                mip_levels,
                array_layers: 1,
            },
        );
        unsafe {
            ctx.device.cmd_copy_buffer_to_image(
                cmd,
                staging.buffer,
                image.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
        }
        cmd_transition_image(
            &ctx.device,
            cmd,
            ImageBarrierDesc {
                image: image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                mip_levels,
                array_layers: 1,
            },
        );
    });

    staging.destroy(&ctx.device);
    if let Err(err) = upload_res {
        image.destroy(&ctx.device);
        return Err(err);
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::{
        BindlessDeviceCapabilities, BindlessPoolConfig, GenerationalSlotAllocator,
        required_bindless_vulkan12_features, validate_bindless_vulkan12_features,
    };
    use crate::contract::FrameGeneration;

    fn mock_caps(max_tex: u32, max_ssbo: u32, max_samp: u32) -> BindlessDeviceCapabilities {
        BindlessDeviceCapabilities {
            supported: true,
            max_update_after_bind_sampled_images: max_tex,
            max_update_after_bind_storage_buffers: max_ssbo,
            max_update_after_bind_samplers: max_samp,
            max_per_stage_update_after_bind_sampled_images: max_tex,
            max_per_stage_update_after_bind_storage_buffers: max_ssbo,
            max_per_stage_update_after_bind_samplers: max_samp,
        }
    }

    #[test]
    fn required_vulkan12_features_pass_validation_and_missing_feature_fails_fast() {
        let required = required_bindless_vulkan12_features();
        assert!(validate_bindless_vulkan12_features(&required).is_ok());

        let mut incomplete = required;
        incomplete.runtime_descriptor_array = vk::FALSE;
        incomplete.descriptor_binding_partially_bound = vk::FALSE;
        let missing = validate_bindless_vulkan12_features(&incomplete)
            .expect_err("incomplete bindless features must be rejected");
        assert!(missing.contains(&"runtimeDescriptorArray"));
        assert!(missing.contains(&"descriptorBindingPartiallyBound"));
    }

    #[test]
    fn config_validation_rejects_zero_misaligned_or_over_limit_values() {
        let caps = mock_caps(4352, 1025, 256);
        assert!(caps.meets_recommended_sampled_image_budget());
        assert!(BindlessPoolConfig::standard().validate(&caps).is_ok());

        let mut unsupported = caps;
        unsupported.supported = false;
        assert!(
            BindlessPoolConfig::standard()
                .validate(&unsupported)
                .is_err()
        );

        let mut bad_align = BindlessPoolConfig::standard();
        bad_align.material_slot_bytes = 24;
        assert!(bad_align.validate(&caps).is_err());

        let mut over_tex = BindlessPoolConfig::standard();
        over_tex.max_textures = 4097;
        assert!(over_tex.validate(&caps).is_err());

        let mut zero_cube = BindlessPoolConfig::standard();
        zero_cube.max_cubemaps = 0;
        assert!(zero_cube.validate(&caps).is_err());

        let mut zero_cap = BindlessPoolConfig::standard();
        zero_cap.max_materials = 0;
        assert!(zero_cap.validate(&caps).is_err());
    }

    #[test]
    fn clamp_to_capabilities_safely_downgrades_low_limit_lavapipe_with_diagnostics() {
        let low_caps = mock_caps(1024, 513, 64);
        assert!(!low_caps.meets_recommended_sampled_image_budget());
        let (clamped, diagnostics) = BindlessPoolConfig::standard()
            .clamp_to_capabilities(&low_caps)
            .expect("low-limit device should clamp safely rather than crash");
        assert!(clamped.max_textures + clamped.max_cubemaps <= 1024);
        assert!(clamped.max_cubemaps >= 1);
        assert_eq!(clamped.max_samplers, 64);
        assert_eq!(clamped.max_storage_buffers, 512);
        assert!(clamped.validate(&low_caps).is_ok());
        assert!(
            !diagnostics.is_empty(),
            "clamping must emit diagnostic entries"
        );
    }

    #[test]
    fn generational_slot_allocator_defers_reuse_until_completed_generation() {
        let mut alloc = GenerationalSlotAllocator::new(2);
        let s0 = alloc.allocate().expect("allocate slot 0");
        let s1 = alloc.allocate().expect("allocate slot 1");
        assert_eq!(s0, 0);
        assert_eq!(s1, 1);
        assert!(alloc.allocate().is_none());

        // 在第 3 帧退场槽位 0：句柄立刻逻辑失效，但未 reclaim 前不可复用。
        assert!(alloc.retire(s0, FrameGeneration::new(3)));
        assert!(!alloc.is_live(s0));
        assert!(alloc.is_live(s1));
        assert_eq!(alloc.live_count(), 1);
        assert_eq!(alloc.pending_retire_count(), 1);
        assert!(alloc.allocate().is_none());

        // 重复 retire 同一槽位必须返回 false。
        assert!(!alloc.retire(s0, FrameGeneration::new(3)));

        // 完成世代 2 时，第 3 帧退场的槽位仍受保护，不可回收。
        assert!(alloc.reclaim(FrameGeneration::new(2)).is_empty());
        assert!(alloc.allocate().is_none());

        // 完成世代 3 后，槽位 0 安全回收并可供复用。
        let reclaimed = alloc.reclaim(FrameGeneration::new(3));
        assert_eq!(reclaimed, vec![0]);
        assert_eq!(alloc.pending_retire_count(), 0);
        assert_eq!(alloc.allocate(), Some(0));
        assert!(alloc.is_live(0));
        assert_eq!(alloc.live_count(), 2);
    }
}
