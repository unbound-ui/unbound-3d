//! GPU Compute IBL 预过滤烘焙管线与运行时双槽位动态切换器。
//!
//! 完整实现四阶段纯 Vulkan 1.3 Compute 烘焙流程（零 `ash::` 私有后门，严格复用
//! `unbound-3d-render` 公开契约与 [`VulkanBindlessPool`]）：
//! - **Compute 0**：全局单例 Split-Sum BRDF LUT（`256^2 R16G16_SFLOAT`，1024 采样），注册入
//!   Bindless `binding = 0`，运行时切换 HDRI 永不重建；
//! - **Compute 1**：Equirectangular HDRI -> `512^2x6 RGBA16F` 环境 Cubemap（附带
//!   `max_radiance` 防尖峰钳制）并经线性 `vkCmdBlitImage` 生成完整 Mip 链；
//! - **Compute 2**：环境 Cubemap -> L2 球谐漫反射（SH9）并行归约，输出 112 字节
//!   [`GpuSh9Probe`] SSBO 并注册入 Bindless `binding = 2`；
//! - **Compute 3**：环境 Cubemap -> GGX 预滤波镜面反射 Cubemap（`256^2x6 RGBA16F`，6 级 Mip，
//!   `MAX_PREFILTER_LOD = 5.0`），经 `GENERAL -> SHADER_READ_ONLY_OPTIMAL` 屏障后注册入
//!   Bindless `binding = 4`。
//!
//! 烘焙提交后，源等距柱状 HDR 贴图与中间 `512^2x6` 环境 Cubemap 均走 `FrameGeneration`
//! 延迟销毁；运行时切换 HDRI 支持双槽位（`current` / `pending`）平滑过渡与安全零泄漏回收。

use ash::vk;
use bytemuck::{Pod, Zeroable};

use unbound_3d_render::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, ImageSubresourceBarrierDesc,
    cmd_transition_image, cmd_transition_image_subresource, create_shader_module, submit_one_time,
};
use unbound_3d_render::{
    BindlessBufferHandle, BindlessCubemapHandle, BindlessSamplerDesc, BindlessSamplerHandle,
    BindlessTextureHandle, RenderError, RenderResult, VulkanBindlessPool,
};

use crate::hdri::{HdriImage, decode_hdri_bytes};
use crate::ibl::SkyIblParams;
use crate::sh9::GpuSh9Probe;

const IBL_BRDF_LUT_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ibl_brdf_lut.comp.spv"));
const IBL_EQUIRECT_TO_CUBE_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ibl_equirect_to_cube.comp.spv"));
const IBL_SH9_REDUCE_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ibl_sh9_reduce.comp.spv"));
const IBL_PREFILTER_SPECULAR_COMP_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/ibl_prefilter_specular.comp.spv"));

/// 默认预滤波镜面反射最大 LOD（6 级 Mip：`0..=5`）。
pub const DEFAULT_MAX_PREFILTER_LOD: f32 = 5.0;

/// GPU Compute IBL 烘焙管线配置参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IblBakeConfig {
    /// 全局单例 BRDF LUT 分辨率（默认 `256`）。
    pub brdf_lut_size: u32,
    /// BRDF LUT 重要性采样次数（默认 `1024`）。
    pub brdf_sample_count: u32,
    /// 中间环境 Cubemap 单面分辨率（默认 `512`）。
    pub env_cube_size: u32,
    /// 预滤波镜面反射 Cubemap 基础面分辨率（默认 `256`）。
    pub prefilter_cube_size: u32,
    /// 预滤波镜面反射 Cubemap Mip 级数（默认 `6`，对应 `MAX_PREFILTER_LOD = 5.0`）。
    pub prefilter_mip_levels: u32,
    /// 预滤波镜面反射 GGX 重要性采样次数（默认 `256`）。
    pub prefilter_sample_count: u32,
    /// SH9 归约采样面分辨率（默认 `64`，从 `env_cube` 对应 Mip 采样以兼顾精度与速度）。
    pub sh9_sample_face_size: u32,
    /// 最大辐射度钳制阈值（防太阳/高亮尖峰 firefly，默认 `64.0`；`<= 0.0` 关闭钳制）。
    pub max_radiance: f32,
}

impl Default for IblBakeConfig {
    fn default() -> Self {
        Self {
            brdf_lut_size: 256,
            brdf_sample_count: 1024,
            env_cube_size: 512,
            prefilter_cube_size: 256,
            prefilter_mip_levels: 6,
            prefilter_sample_count: 256,
            sh9_sample_face_size: 64,
            max_radiance: 64.0,
        }
    }
}

impl IblBakeConfig {
    /// 校验配置参数，防止零尺寸或非法采样数进入 Vulkan 管线。
    pub fn validate(&self) -> RenderResult<()> {
        if self.brdf_lut_size == 0 || !self.brdf_lut_size.is_power_of_two() {
            return Err(RenderError::InvalidInput(format!(
                "brdf_lut_size must be a non-zero power of two, got {}",
                self.brdf_lut_size
            )));
        }
        if self.env_cube_size < 16 || !self.env_cube_size.is_power_of_two() {
            return Err(RenderError::InvalidInput(format!(
                "env_cube_size must be a power of two >= 16, got {}",
                self.env_cube_size
            )));
        }
        if self.prefilter_cube_size < 16 || !self.prefilter_cube_size.is_power_of_two() {
            return Err(RenderError::InvalidInput(format!(
                "prefilter_cube_size must be a power of two >= 16, got {}",
                self.prefilter_cube_size
            )));
        }
        let max_mips = self.prefilter_cube_size.ilog2() + 1;
        if self.prefilter_mip_levels == 0 || self.prefilter_mip_levels > max_mips {
            return Err(RenderError::InvalidInput(format!(
                "prefilter_mip_levels ({}) must be in 1..={max_mips}",
                self.prefilter_mip_levels
            )));
        }
        if self.brdf_sample_count == 0 || self.prefilter_sample_count == 0 {
            return Err(RenderError::InvalidInput(
                "IBL sample counts must be non-zero".to_owned(),
            ));
        }
        if self.sh9_sample_face_size < 8
            || !self.sh9_sample_face_size.is_power_of_two()
            || self.sh9_sample_face_size > self.env_cube_size
        {
            return Err(RenderError::InvalidInput(format!(
                "sh9_sample_face_size ({}) must be a power of two in 8..={}",
                self.sh9_sample_face_size, self.env_cube_size
            )));
        }
        if !self.max_radiance.is_finite() || self.max_radiance < 0.0 {
            return Err(RenderError::InvalidInput(format!(
                "max_radiance must be finite and >= 0.0, got {}",
                self.max_radiance
            )));
        }
        Ok(())
    }
}

/// 48 字节运行时环境光 Bindless 句柄与双槽位混合常量（与 Slang `unbound.gi::EnvironmentConstants` 严格一致）。
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct EnvironmentConstants {
    /// 主环境槽位 A 的 Bindless Cubemap 句柄（`binding = 4`）。
    pub env_id_a: u32,
    /// 过渡环境槽位 B 的 Bindless Cubemap 句柄（无过渡时为 `u32::MAX`）。
    pub env_id_b: u32,
    /// 主环境槽位 A 的 Bindless SH9 SSBO 句柄（`binding = 2`）。
    pub sh9_id_a: u32,
    /// 过渡环境槽位 B 的 Bindless SH9 SSBO 句柄（无过渡时为 `u32::MAX`）。
    pub sh9_id_b: u32,
    /// 全局单例 BRDF LUT 的 Bindless 2D 纹理句柄（`binding = 0`）。
    pub brdf_lut_id: u32,
    /// BRDF LUT 专用 Clamp-to-Edge 采样器句柄（`binding = 1`）。
    pub brdf_sampler_id: u32,
    /// 预滤波 Cubemap 专用三线性采样器句柄（`binding = 1`）。
    pub env_sampler_id: u32,
    /// 预留环境标志位（当前固定 `0`）。
    pub flags: u32,
    /// 双槽位平滑过渡权重（`0.0` = 全量槽位 A，`1.0` = 全量槽位 B）。
    pub env_blend: f32,
    /// 预滤波镜面反射最大 LOD（默认 `5.0`，对应 6 级 Mip）。
    pub max_prefilter_lod: f32,
    /// 16 字节对齐填充。
    pub _pad0: f32,
    /// 16 字节对齐填充。
    pub _pad1: f32,
}

const _: () = {
    assert!(core::mem::size_of::<EnvironmentConstants>() == 48);
};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BrdfLutPushConstants {
    width: u32,
    height: u32,
    sample_count: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EquirectToCubePushConstants {
    face_size: u32,
    max_radiance: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Sh9ReducePushConstants {
    sample_face_size: u32,
    sample_mip: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrefilterPushConstants {
    mip_size: u32,
    roughness: f32,
    sample_count: u32,
    src_face_size: f32,
}

/// 单套已烘焙完成的环境光 GPU 资源（预滤波镜面 Cubemap + L2 SH9 探针）。
pub struct BakedIblEnvironment {
    prefilter_image: GpuImage,
    prefilter_handle: BindlessCubemapHandle,
    sh9_handle: BindlessBufferHandle,
    sh9_probe: GpuSh9Probe,
    max_prefilter_lod: f32,
    vram_bytes: u64,
}

impl BakedIblEnvironment {
    /// 返回预滤波镜面反射 Cubemap 的 Bindless 句柄（`binding = 4`）。
    #[must_use]
    pub const fn prefilter_handle(&self) -> BindlessCubemapHandle {
        self.prefilter_handle
    }

    /// 返回 L2 SH9 辐照度探针 SSBO 的 Bindless 句柄（`binding = 2`）。
    #[must_use]
    pub const fn sh9_handle(&self) -> BindlessBufferHandle {
        self.sh9_handle
    }

    /// 返回 CPU 侧镜像的 112 字节 [`GpuSh9Probe`]（便于诊断与白炉/球谐精度断言）。
    #[must_use]
    pub const fn sh9_probe(&self) -> GpuSh9Probe {
        self.sh9_probe
    }

    /// 返回最大预滤波 Mip LOD（`mip_levels - 1`）。
    #[must_use]
    pub const fn max_prefilter_lod(&self) -> f32 {
        self.max_prefilter_lod
    }

    /// 返回该环境光常驻显存占用估算（字节）。
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// 将本环境光所占 Bindless 句柄与底层图像全部安排进入 `FrameGeneration` 安全延迟销毁队列。
    fn retire(self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        pool.unregister_cubemap(self.prefilter_handle)?;
        pool.defer_destroy_image(self.prefilter_image)?;
        pool.destroy_storage_buffer(self.sh9_handle)?;
        Ok(())
    }
}

struct IblBakePipelines {
    brdf_set_layout: vk::DescriptorSetLayout,
    brdf_pipeline_layout: vk::PipelineLayout,
    brdf_pipeline: vk::Pipeline,

    equirect_set_layout: vk::DescriptorSetLayout,
    equirect_pipeline_layout: vk::PipelineLayout,
    equirect_pipeline: vk::Pipeline,

    sh9_set_layout: vk::DescriptorSetLayout,
    sh9_pipeline_layout: vk::PipelineLayout,
    sh9_pipeline: vk::Pipeline,

    prefilter_set_layout: vk::DescriptorSetLayout,
    prefilter_pipeline_layout: vk::PipelineLayout,
    prefilter_pipeline: vk::Pipeline,

    bake_descriptor_pool: vk::DescriptorPool,
    equirect_sampler: vk::Sampler,
    cube_sampler: vk::Sampler,
}

impl IblBakePipelines {
    fn new(ctx: &DeviceContext) -> RenderResult<Self> {
        let device = &ctx.device;

        // Compute 0: binding 0 = RWTexture2D (STORAGE_IMAGE)
        let brdf_bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let brdf_set_layout = create_desc_set_layout(device, &brdf_bindings)?;
        let (brdf_pipeline_layout, brdf_pipeline) = create_compute_pipeline(
            device,
            brdf_set_layout,
            core::mem::size_of::<BrdfLutPushConstants>() as u32,
            IBL_BRDF_LUT_COMP_SPV,
        )?;

        // Compute 1: binding 0 = Texture2D (SAMPLED_IMAGE), binding 1 = Sampler, binding 2 = RWTexture2DArray (STORAGE_IMAGE)
        let equirect_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let equirect_set_layout = create_desc_set_layout(device, &equirect_bindings)?;
        let (equirect_pipeline_layout, equirect_pipeline) = create_compute_pipeline(
            device,
            equirect_set_layout,
            core::mem::size_of::<EquirectToCubePushConstants>() as u32,
            IBL_EQUIRECT_TO_CUBE_COMP_SPV,
        )?;

        // Compute 2: binding 0 = TextureCube (SAMPLED_IMAGE), binding 1 = Sampler, binding 2 = RWStructuredBuffer (STORAGE_BUFFER)
        let sh9_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let sh9_set_layout = create_desc_set_layout(device, &sh9_bindings)?;
        let (sh9_pipeline_layout, sh9_pipeline) = create_compute_pipeline(
            device,
            sh9_set_layout,
            core::mem::size_of::<Sh9ReducePushConstants>() as u32,
            IBL_SH9_REDUCE_COMP_SPV,
        )?;

        // Compute 3: binding 0 = TextureCube (SAMPLED_IMAGE), binding 1 = Sampler, binding 2 = RWTexture2DArray (STORAGE_IMAGE)
        let prefilter_set_layout = create_desc_set_layout(device, &equirect_bindings)?;
        let (prefilter_pipeline_layout, prefilter_pipeline) = create_compute_pipeline(
            device,
            prefilter_set_layout,
            core::mem::size_of::<PrefilterPushConstants>() as u32,
            IBL_PREFILTER_SPECULAR_COMP_SPV,
        )?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(8),
        ];
        let bake_descriptor_pool = unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(24)
                    .pool_sizes(&pool_sizes),
                None,
            )?
        };

        let equirect_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(1.0),
                None,
            )?
        };

        let cube_sampler = unsafe {
            device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .max_lod(12.0),
                None,
            )?
        };

        Ok(Self {
            brdf_set_layout,
            brdf_pipeline_layout,
            brdf_pipeline,
            equirect_set_layout,
            equirect_pipeline_layout,
            equirect_pipeline,
            sh9_set_layout,
            sh9_pipeline_layout,
            sh9_pipeline,
            prefilter_set_layout,
            prefilter_pipeline_layout,
            prefilter_pipeline,
            bake_descriptor_pool,
            equirect_sampler,
            cube_sampler,
        })
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_sampler(self.cube_sampler, None);
            device.destroy_sampler(self.equirect_sampler, None);
            device.destroy_descriptor_pool(self.bake_descriptor_pool, None);

            device.destroy_pipeline(self.prefilter_pipeline, None);
            device.destroy_pipeline_layout(self.prefilter_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.prefilter_set_layout, None);

            device.destroy_pipeline(self.sh9_pipeline, None);
            device.destroy_pipeline_layout(self.sh9_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.sh9_set_layout, None);

            device.destroy_pipeline(self.equirect_pipeline, None);
            device.destroy_pipeline_layout(self.equirect_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.equirect_set_layout, None);

            device.destroy_pipeline(self.brdf_pipeline, None);
            device.destroy_pipeline_layout(self.brdf_pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.brdf_set_layout, None);
        }
    }
}

/// 运行时 GPU Compute IBL 管理器：持有全局单例 BRDF LUT、4 阶段 Compute 烘焙管线与双槽位环境光。
pub struct IblRuntime {
    ctx: DeviceContext,
    upload_pool: vk::CommandPool,
    config: IblBakeConfig,
    pipelines: IblBakePipelines,
    brdf_lut_image: GpuImage,
    brdf_lut_handle: BindlessTextureHandle,
    brdf_sampler_handle: BindlessSamplerHandle,
    env_sampler_handle: BindlessSamplerHandle,
    brdf_bake_count: u32,
    current: BakedIblEnvironment,
    pending: Option<BakedIblEnvironment>,
    env_blend: f32,
    destroyed: bool,
}

impl IblRuntime {
    /// 初始化 GPU Compute IBL 管线，执行一次全局单例 BRDF LUT 烘焙，并烘焙默认程序化棚拍环境光。
    pub fn new(
        ctx: DeviceContext,
        upload_pool: vk::CommandPool,
        pool: &mut VulkanBindlessPool,
        config: IblBakeConfig,
    ) -> RenderResult<Self> {
        let ctx_submit = ctx.clone();
        Self::new_with_submit(ctx, upload_pool, pool, config, &mut |record| {
            submit_one_time(&ctx_submit, upload_pool, |cmd| {
                record(cmd);
                Ok(())
            })
        })
    }

    /// 通过外部一次性命令提交器初始化 GPU Compute IBL 管线（供宿主集成零队列冲突调用）。
    pub fn new_with_submit<F>(
        ctx: DeviceContext,
        upload_pool: vk::CommandPool,
        pool: &mut VulkanBindlessPool,
        config: IblBakeConfig,
        submit: &mut F,
    ) -> RenderResult<Self>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        config.validate()?;
        let pipelines = IblBakePipelines::new(&ctx)?;

        let brdf_lut_image = bake_brdf_lut(&ctx, &pipelines, config, submit)?;
        let brdf_lut_handle = pool.register_external_texture_2d(brdf_lut_image.view)?;
        let brdf_sampler_handle = pool.create_sampler(BindlessSamplerDesc {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            max_anisotropy: None,
            min_lod: 0.0,
            max_lod: 0.0,
        })?;
        let env_sampler_handle = pool.create_sampler(BindlessSamplerDesc {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            max_anisotropy: None,
            min_lod: 0.0,
            max_lod: 12.0,
        })?;

        let default_hdri = synthesize_studio_hdri(256, 128);
        let current =
            bake_environment_from_hdri(&ctx, &pipelines, pool, config, &default_hdri, submit)?;

        Ok(Self {
            ctx,
            upload_pool,
            config,
            pipelines,
            brdf_lut_image,
            brdf_lut_handle,
            brdf_sampler_handle,
            env_sampler_handle,
            brdf_bake_count: 1,
            current,
            pending: None,
            env_blend: 0.0,
            destroyed: false,
        })
    }

    /// 返回当前生效的烘焙配置。
    #[must_use]
    pub const fn config(&self) -> IblBakeConfig {
        self.config
    }

    /// 返回全局单例 BRDF LUT 的 Bindless 纹理句柄（`binding = 0`）。
    #[must_use]
    pub const fn brdf_lut_handle(&self) -> BindlessTextureHandle {
        self.brdf_lut_handle
    }

    /// 返回 BRDF LUT 的累计烘焙次数（正常生命周期内恒为 `1`，用于单测验证永不重建）。
    #[must_use]
    pub const fn brdf_bake_count(&self) -> u32 {
        self.brdf_bake_count
    }

    /// 返回当前主环境槽位的 CPU 侧 SH9 探针镜像。
    #[must_use]
    pub const fn current_sh9_probe(&self) -> GpuSh9Probe {
        self.current.sh9_probe()
    }

    /// 返回当前主环境槽位的预滤波 Cubemap Bindless 句柄（`binding = 4`）。
    #[must_use]
    pub const fn current_env_handle(&self) -> BindlessCubemapHandle {
        self.current.prefilter_handle()
    }

    /// 返回双槽位过渡权重。
    #[must_use]
    pub const fn env_blend(&self) -> f32 {
        self.env_blend
    }

    /// 生成供 `pbr.frag.slang`（`binding = 8`）直接消费的 48 字节 [`EnvironmentConstants`]。
    #[must_use]
    pub fn environment_constants(&self) -> EnvironmentConstants {
        let (env_id_b, sh9_id_b, env_blend) = match &self.pending {
            Some(p) => (
                p.prefilter_handle().raw(),
                p.sh9_handle().raw(),
                self.env_blend.clamp(0.0, 1.0),
            ),
            None => (u32::MAX, u32::MAX, 0.0),
        };
        EnvironmentConstants {
            env_id_a: self.current.prefilter_handle().raw(),
            env_id_b,
            sh9_id_a: self.current.sh9_handle().raw(),
            sh9_id_b,
            brdf_lut_id: self.brdf_lut_handle.raw(),
            brdf_sampler_id: self.brdf_sampler_handle.raw(),
            env_sampler_id: self.env_sampler_handle.raw(),
            flags: 0,
            env_blend,
            max_prefilter_lod: self.current.max_prefilter_lod(),
            _pad0: 0.0,
            _pad1: 0.0,
        }
    }

    /// 从线性 [`HdriImage`] 执行 Compute 1/2/3 烘焙（源图与中间环境图自动走 `FrameGeneration` 延迟释放）。
    pub fn bake_from_hdri(
        &mut self,
        pool: &mut VulkanBindlessPool,
        hdri: &HdriImage,
    ) -> RenderResult<BakedIblEnvironment> {
        if self.upload_pool == vk::CommandPool::null() {
            return Err(RenderError::InvalidInput(
                "IblRuntime requires an active upload command pool for standalone bake_from_hdri"
                    .to_owned(),
            ));
        }
        let ctx_submit = self.ctx.clone();
        let upload_pool = self.upload_pool;
        bake_environment_from_hdri(
            &self.ctx,
            &self.pipelines,
            pool,
            self.config,
            hdri,
            &mut |record| {
                submit_one_time(&ctx_submit, upload_pool, |cmd| {
                    record(cmd);
                    Ok(())
                })
            },
        )
    }

    /// 通过外部命令提交器从线性 [`HdriImage`] 执行 Compute 1/2/3 烘焙。
    pub fn bake_from_hdri_with_submit<F>(
        &mut self,
        pool: &mut VulkanBindlessPool,
        hdri: &HdriImage,
        submit: &mut F,
    ) -> RenderResult<BakedIblEnvironment>
    where
        F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
    {
        bake_environment_from_hdri(&self.ctx, &self.pipelines, pool, self.config, hdri, submit)
    }

    /// 立即切换主环境槽位，并将被替换的旧环境与挂起槽位排入 `FrameGeneration` 延迟销毁队列。
    pub fn switch_environment_immediate(
        &mut self,
        pool: &mut VulkanBindlessPool,
        new_env: BakedIblEnvironment,
    ) -> RenderResult<()> {
        if let Some(old_pending) = self.pending.take() {
            old_pending.retire(pool)?;
        }
        let old_current = core::mem::replace(&mut self.current, new_env);
        old_current.retire(pool)?;
        self.env_blend = 0.0;
        Ok(())
    }

    /// 将新烘焙环境放入过渡槽位 B（`pending`），以双槽位平滑过渡至新环境。
    pub fn stage_pending_environment(
        &mut self,
        pool: &mut VulkanBindlessPool,
        new_env: BakedIblEnvironment,
        initial_blend: f32,
    ) -> RenderResult<()> {
        if let Some(old_pending) = self.pending.take() {
            old_pending.retire(pool)?;
        }
        self.pending = Some(new_env);
        self.env_blend = initial_blend.clamp(0.0, 1.0);
        Ok(())
    }

    /// 更新双槽位平滑过渡权重（`0.0..=1.0`）。
    pub fn set_blend(&mut self, blend: f32) {
        self.env_blend = if blend.is_finite() {
            blend.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    /// 将过渡槽位 B 正式晋升为主槽位 A，并将旧主槽位安全排入 `FrameGeneration` 延迟销毁队列。
    pub fn commit_pending(&mut self, pool: &mut VulkanBindlessPool) -> RenderResult<()> {
        if let Some(next_env) = self.pending.take() {
            let old_current = core::mem::replace(&mut self.current, next_env);
            old_current.retire(pool)?;
        }
        self.env_blend = 0.0;
        Ok(())
    }

    /// 解码 `.hdr` / `.exr` 字节流、执行 Compute 烘焙并立即切换运行时环境光。
    pub fn bake_and_switch_hdri_bytes(
        &mut self,
        pool: &mut VulkanBindlessPool,
        bytes: &[u8],
    ) -> RenderResult<HdriImage> {
        let hdri = decode_hdri_bytes(bytes)?;
        self.bake_and_switch_hdri(pool, &hdri)?;
        Ok(hdri)
    }

    /// 从线性 [`HdriImage`] 执行 Compute 烘焙并立即切换运行时环境光。
    pub fn bake_and_switch_hdri(
        &mut self,
        pool: &mut VulkanBindlessPool,
        hdri: &HdriImage,
    ) -> RenderResult<()> {
        let baked = self.bake_from_hdri(pool, hdri)?;
        self.switch_environment_immediate(pool, baked)
    }

    /// 根据程序化天空参数生成等距柱状 HDRI 并经由同一套 GPU Compute 管线烘焙切换。
    pub fn bake_and_switch_sky(
        &mut self,
        pool: &mut VulkanBindlessPool,
        sky: &SkyIblParams,
    ) -> RenderResult<()> {
        sky.validate()?;
        let hdri = synthesize_sky_hdri(sky, 256, 128);
        self.bake_and_switch_hdri(pool, &hdri)
    }

    /// 返回当前常驻 IBL 显存占用估算（字节）。
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        let pending_bytes = self
            .pending
            .as_ref()
            .map_or(0, BakedIblEnvironment::vram_bytes);
        self.brdf_lut_image.size + self.current.vram_bytes() + pending_bytes
    }

    /// 显式销毁所有 IBL GPU 资源（需在 `VulkanBindlessPool::destroy` 之前调用）。
    pub fn destroy(&mut self, pool: &mut VulkanBindlessPool) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        if let Some(pending) = self.pending.take() {
            let _ = pending.retire(pool);
        }
        let _ = pool.unregister_cubemap(self.current.prefilter_handle);
        self.current.prefilter_image.destroy(&self.ctx.device);
        let _ = pool.destroy_storage_buffer(self.current.sh9_handle);

        let _ = pool.unregister_texture_2d(self.brdf_lut_handle);
        self.brdf_lut_image.destroy(&self.ctx.device);
        let _ = pool.destroy_sampler(self.brdf_sampler_handle);
        let _ = pool.destroy_sampler(self.env_sampler_handle);
        self.pipelines.destroy(&self.ctx.device);
    }
}

/// 执行 Compute 0：烘焙全局单例 `256^2 R16G16_SFLOAT` BRDF LUT。
fn bake_brdf_lut<F>(
    ctx: &DeviceContext,
    pipelines: &IblBakePipelines,
    config: IblBakeConfig,
    submit: &mut F,
) -> RenderResult<GpuImage>
where
    F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
{
    let brdf_image = GpuImage::new(
        ctx,
        ImageDesc {
            width: config.brdf_lut_size,
            height: config.brdf_lut_size,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16_SFLOAT,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;

    unsafe {
        ctx.device.reset_descriptor_pool(
            pipelines.bake_descriptor_pool,
            vk::DescriptorPoolResetFlags::empty(),
        )?;
    }
    let set = unsafe {
        ctx.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pipelines.bake_descriptor_pool)
                .set_layouts(std::slice::from_ref(&pipelines.brdf_set_layout)),
        )?
    }[0];

    let img_info = vk::DescriptorImageInfo::default()
        .image_view(brdf_image.view)
        .image_layout(vk::ImageLayout::GENERAL);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
        .image_info(std::slice::from_ref(&img_info));
    unsafe { ctx.device.update_descriptor_sets(&[write], &[]) };

    let pc = BrdfLutPushConstants {
        width: config.brdf_lut_size,
        height: config.brdf_lut_size,
        sample_count: config.brdf_sample_count,
        _pad: 0,
    };
    let groups = config.brdf_lut_size.div_ceil(8);
    let device = &ctx.device;

    submit(&mut |cmd| {
        cmd_transition_image(
            device,
            cmd,
            ImageBarrierDesc {
                image: brdf_image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: 1,
                array_layers: 1,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::GENERAL,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
            },
        );
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.brdf_pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.brdf_pipeline_layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                pipelines.brdf_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&pc),
            );
            device.cmd_dispatch(cmd, groups, groups, 1);
        }
        cmd_transition_image(
            device,
            cmd,
            ImageBarrierDesc {
                image: brdf_image.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: 1,
                array_layers: 1,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            },
        );
    })?;

    Ok(brdf_image)
}

/// 执行 Compute 1（Equirect -> Env Cubemap + Mip 链）、Compute 2（SH9 归约）与 Compute 3（GGX Prefilter）。
fn bake_environment_from_hdri<F>(
    ctx: &DeviceContext,
    pipelines: &IblBakePipelines,
    pool: &mut VulkanBindlessPool,
    config: IblBakeConfig,
    hdri: &HdriImage,
    submit: &mut F,
) -> RenderResult<BakedIblEnvironment>
where
    F: FnMut(&mut dyn FnMut(vk::CommandBuffer)) -> RenderResult<()>,
{
    let device = &ctx.device;

    // 1. 准备源等距柱状 RGBA16F 纹理与 Staging 缓冲。
    let rgba16f_bytes = hdri.to_rgba16f_bytes();
    let mut staging_buf = GpuBuffer::new(
        ctx,
        rgba16f_bytes.len() as vk::DeviceSize,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    staging_buf.write_bytes(device, &rgba16f_bytes)?;

    let src_equirect = GpuImage::new(
        ctx,
        ImageDesc {
            width: hdri.width,
            height: hdri.height,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            view_type: vk::ImageViewType::TYPE_2D,
            flags: vk::ImageCreateFlags::empty(),
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;

    // 2. 创建中间环境 Cubemap（512^2x6 RGBA16F，带完整 Mip 链）及 Mip 0 Storage 视图。
    let env_mip_levels = config.env_cube_size.ilog2() + 1;
    let env_cube = GpuImage::new(
        ctx,
        ImageDesc {
            width: config.env_cube_size,
            height: config.env_cube_size,
            mip_levels: env_mip_levels,
            array_layers: 6,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            view_type: vk::ImageViewType::CUBE,
            flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;
    let env_mip0_storage_view = create_cube_mip_storage_view(device, env_cube.image, 0)?;

    // 3. 创建输出预滤波镜面反射 Cubemap（256^2x6 RGBA16F，6 级 Mip）及逐 Mip Storage 视图。
    let prefilter_cube = GpuImage::new(
        ctx,
        ImageDesc {
            width: config.prefilter_cube_size,
            height: config.prefilter_cube_size,
            mip_levels: config.prefilter_mip_levels,
            array_layers: 6,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::R16G16B16A16_SFLOAT,
            usage: vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC,
            view_type: vk::ImageViewType::CUBE,
            flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
            aspect: vk::ImageAspectFlags::COLOR,
        },
    )?;
    let mut prefilter_mip_views = Vec::with_capacity(config.prefilter_mip_levels as usize);
    for mip in 0..config.prefilter_mip_levels {
        prefilter_mip_views.push(create_cube_mip_storage_view(
            device,
            prefilter_cube.image,
            mip,
        )?);
    }

    // 4. 创建 Compute 2 SH9 输出临时 SSBO（112 字节 HOST_VISIBLE | HOST_COHERENT）。
    let mut sh9_scratch_buf = GpuBuffer::new(
        ctx,
        core::mem::size_of::<GpuSh9Probe>() as vk::DeviceSize,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;

    // 5. 分配并写入本次烘焙所需的临时描述符集。
    unsafe {
        device.reset_descriptor_pool(
            pipelines.bake_descriptor_pool,
            vk::DescriptorPoolResetFlags::empty(),
        )?;
    }
    let mut layouts = Vec::with_capacity(2 + config.prefilter_mip_levels as usize);
    layouts.push(pipelines.equirect_set_layout);
    layouts.push(pipelines.sh9_set_layout);
    for _ in 0..config.prefilter_mip_levels {
        layouts.push(pipelines.prefilter_set_layout);
    }
    let sets = unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pipelines.bake_descriptor_pool)
                .set_layouts(&layouts),
        )?
    };
    let equirect_set = sets[0];
    let sh9_set = sets[1];
    let prefilter_sets = &sets[2..];

    // 写入 Compute 1 描述符集。
    let eq_src_info = vk::DescriptorImageInfo::default()
        .image_view(src_equirect.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let eq_sampler_info = vk::DescriptorImageInfo::default().sampler(pipelines.equirect_sampler);
    let eq_dst_info = vk::DescriptorImageInfo::default()
        .image_view(env_mip0_storage_view)
        .image_layout(vk::ImageLayout::GENERAL);
    let eq_writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(equirect_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&eq_src_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(equirect_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&eq_sampler_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(equirect_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(std::slice::from_ref(&eq_dst_info)),
    ];
    unsafe { device.update_descriptor_sets(&eq_writes, &[]) };

    // 写入 Compute 2 描述符集。
    let cube_src_info = vk::DescriptorImageInfo::default()
        .image_view(env_cube.view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let cube_sampler_info = vk::DescriptorImageInfo::default().sampler(pipelines.cube_sampler);
    let sh9_buf_info = vk::DescriptorBufferInfo::default()
        .buffer(sh9_scratch_buf.buffer)
        .offset(0)
        .range(core::mem::size_of::<GpuSh9Probe>() as vk::DeviceSize);
    let sh9_writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(sh9_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(&cube_src_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(sh9_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(std::slice::from_ref(&cube_sampler_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(sh9_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&sh9_buf_info)),
    ];
    unsafe { device.update_descriptor_sets(&sh9_writes, &[]) };

    // 写入 Compute 3 逐 Mip 描述符集。
    for (mip, &p_set) in prefilter_sets.iter().enumerate() {
        let p_dst_info = vk::DescriptorImageInfo::default()
            .image_view(prefilter_mip_views[mip])
            .image_layout(vk::ImageLayout::GENERAL);
        let p_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(p_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&cube_src_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(p_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&cube_sampler_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(p_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&p_dst_info)),
        ];
        unsafe { device.update_descriptor_sets(&p_writes, &[]) };
    }

    // 6. 单次命令缓冲串联：上传源图 -> Compute 1 -> Blit Mip 链 -> Compute 2 -> Compute 3 -> 布局屏障。
    let sh9_sample_mip = (config.env_cube_size / config.sh9_sample_face_size)
        .max(1)
        .ilog2() as f32;
    let max_prefilter_lod = (config.prefilter_mip_levels.saturating_sub(1)) as f32;

    let dev = &ctx.device;
    submit(&mut |cmd| {
        // 6.1 上传等距柱状源图。
        cmd_transition_image(
            dev,
            cmd,
            ImageBarrierDesc {
                image: src_equirect.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: 1,
                array_layers: 1,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COPY,
                dst_access: vk::AccessFlags2::TRANSFER_WRITE,
            },
        );
        let copy_region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: hdri.width,
                height: hdri.height,
                depth: 1,
            });
        unsafe {
            dev.cmd_copy_buffer_to_image(
                cmd,
                staging_buf.buffer,
                src_equirect.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy_region],
            );
        }
        cmd_transition_image(
            dev,
            cmd,
            ImageBarrierDesc {
                image: src_equirect.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: 1,
                array_layers: 1,
                old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::COPY,
                src_access: vk::AccessFlags2::TRANSFER_WRITE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            },
        );

        // 6.2 Compute 1：Equirect -> env_cube Mip 0。
        cmd_transition_image_subresource(
            dev,
            cmd,
            ImageSubresourceBarrierDesc {
                image: env_cube.image,
                aspect: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 6,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::GENERAL,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
            },
        );
        let eq_pc = EquirectToCubePushConstants {
            face_size: config.env_cube_size,
            max_radiance: config.max_radiance,
            _pad0: 0,
            _pad1: 0,
        };
        let eq_groups = config.env_cube_size.div_ceil(8);
        unsafe {
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.equirect_pipeline,
            );
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.equirect_pipeline_layout,
                0,
                &[equirect_set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                pipelines.equirect_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&eq_pc),
            );
            dev.cmd_dispatch(cmd, eq_groups, eq_groups, 6);
        }

        // 6.3 为 env_cube 生成完整 Mip 链（逐级线性 Blit）。
        cmd_transition_image_subresource(
            dev,
            cmd,
            ImageSubresourceBarrierDesc {
                image: env_cube.image,
                aspect: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 6,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::BLIT,
                dst_access: vk::AccessFlags2::TRANSFER_READ,
            },
        );
        if env_mip_levels > 1 {
            cmd_transition_image_subresource(
                dev,
                cmd,
                ImageSubresourceBarrierDesc {
                    image: env_cube.image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 1,
                    level_count: env_mip_levels - 1,
                    base_array_layer: 0,
                    layer_count: 6,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::BLIT,
                    dst_access: vk::AccessFlags2::TRANSFER_WRITE,
                },
            );
            let mut mip_w = config.env_cube_size as i32;
            let mut mip_h = config.env_cube_size as i32;
            for mip in 1..env_mip_levels {
                let next_w = (mip_w / 2).max(1);
                let next_h = (mip_h / 2).max(1);
                let blit = vk::ImageBlit::default()
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip - 1,
                        base_array_layer: 0,
                        layer_count: 6,
                    })
                    .src_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: mip_w,
                            y: mip_h,
                            z: 1,
                        },
                    ])
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: mip,
                        base_array_layer: 0,
                        layer_count: 6,
                    })
                    .dst_offsets([
                        vk::Offset3D { x: 0, y: 0, z: 0 },
                        vk::Offset3D {
                            x: next_w,
                            y: next_h,
                            z: 1,
                        },
                    ]);
                unsafe {
                    dev.cmd_blit_image(
                        cmd,
                        env_cube.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        env_cube.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[blit],
                        vk::Filter::LINEAR,
                    );
                }
                cmd_transition_image_subresource(
                    dev,
                    cmd,
                    ImageSubresourceBarrierDesc {
                        image: env_cube.image,
                        aspect: vk::ImageAspectFlags::COLOR,
                        base_mip_level: mip,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 6,
                        old_layout: vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        src_stage: vk::PipelineStageFlags2::BLIT,
                        src_access: vk::AccessFlags2::TRANSFER_WRITE,
                        dst_stage: vk::PipelineStageFlags2::BLIT,
                        dst_access: vk::AccessFlags2::TRANSFER_READ,
                    },
                );
                mip_w = next_w;
                mip_h = next_h;
            }
        }
        cmd_transition_image(
            dev,
            cmd,
            ImageBarrierDesc {
                image: env_cube.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: env_mip_levels,
                array_layers: 6,
                old_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::BLIT,
                src_access: vk::AccessFlags2::TRANSFER_READ,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            },
        );

        // 6.4 Compute 2：Env Cubemap -> 112B SH9 探针归约。
        let sh9_pc = Sh9ReducePushConstants {
            sample_face_size: config.sh9_sample_face_size,
            sample_mip: sh9_sample_mip,
            _pad0: 0,
            _pad1: 0,
        };
        unsafe {
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipelines.sh9_pipeline);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.sh9_pipeline_layout,
                0,
                &[sh9_set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                pipelines.sh9_pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(&sh9_pc),
            );
            dev.cmd_dispatch(cmd, 1, 1, 1);
        }

        // 6.5 Compute 3：Env Cubemap -> GGX 预滤波镜面反射 Cubemap（6 级 Mip）。
        cmd_transition_image(
            dev,
            cmd,
            ImageBarrierDesc {
                image: prefilter_cube.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: config.prefilter_mip_levels,
                array_layers: 6,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::GENERAL,
                src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                src_access: vk::AccessFlags2::NONE,
                dst_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                dst_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
            },
        );
        unsafe {
            dev.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipelines.prefilter_pipeline,
            );
        }
        for (mip, &p_set) in prefilter_sets.iter().enumerate() {
            let mip_size = (config.prefilter_cube_size >> mip).max(1);
            let roughness = if max_prefilter_lod > 0.0 {
                (mip as f32) / max_prefilter_lod
            } else {
                0.0
            };
            let p_pc = PrefilterPushConstants {
                mip_size,
                roughness,
                sample_count: config.prefilter_sample_count,
                src_face_size: config.env_cube_size as f32,
            };
            let groups = mip_size.div_ceil(8);
            unsafe {
                dev.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    pipelines.prefilter_pipeline_layout,
                    0,
                    &[p_set],
                    &[],
                );
                dev.cmd_push_constants(
                    cmd,
                    pipelines.prefilter_pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::bytes_of(&p_pc),
                );
                dev.cmd_dispatch(cmd, groups, groups, 6);
            }
        }

        // 6.6 屏障：prefilter_cube `GENERAL -> SHADER_READ_ONLY_OPTIMAL`（供 PBR 片元着色器 Bindless 采样）。
        cmd_transition_image(
            dev,
            cmd,
            ImageBarrierDesc {
                image: prefilter_cube.image,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_levels: config.prefilter_mip_levels,
                array_layers: 6,
                old_layout: vk::ImageLayout::GENERAL,
                new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                src_stage: vk::PipelineStageFlags2::COMPUTE_SHADER,
                src_access: vk::AccessFlags2::SHADER_STORAGE_WRITE,
                dst_stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
                dst_access: vk::AccessFlags2::SHADER_SAMPLED_READ,
            },
        );
    })?;

    // 7. 读回 112 字节 SH9 探针并释放即时 Staging / Scratch 缓冲。
    let sh9_bytes = sh9_scratch_buf.read_bytes(device, core::mem::size_of::<GpuSh9Probe>())?;
    let sh9_probe: GpuSh9Probe = *bytemuck::from_bytes(&sh9_bytes);
    sh9_scratch_buf.destroy(device);
    staging_buf.destroy(device);

    // 8. 注册结果至 Bindless Pool，并将源等距柱状图、中间环境 Cubemap 与临时视图全部走 `FrameGeneration` 延迟释放。
    let sh9_handle = pool.create_storage_buffer_from_slice(&[sh9_probe])?;
    let prefilter_handle = pool.register_external_cubemap(prefilter_cube.view)?;
    pool.defer_destroy_image(src_equirect)?;
    pool.defer_destroy_image(env_cube)?;
    pool.defer_destroy_image_view(env_mip0_storage_view)?;
    for view in prefilter_mip_views {
        pool.defer_destroy_image_view(view)?;
    }

    let vram_bytes = prefilter_cube.size + core::mem::size_of::<GpuSh9Probe>() as u64;
    Ok(BakedIblEnvironment {
        prefilter_image: prefilter_cube,
        prefilter_handle,
        sh9_handle,
        sh9_probe,
        max_prefilter_lod,
        vram_bytes,
    })
}

/// 生成默认棚拍三点柔光箱等距柱状 HDRI（用于 `IblRuntime::new` 初始环境光）。
#[must_use]
pub fn synthesize_studio_hdri(width: u32, height: u32) -> HdriImage {
    let w = width.max(16) as usize;
    let h = height.max(8) as usize;
    let mut pixels = vec![[0.0_f32; 4]; w * h];
    for y in 0..h {
        let theta = ((y as f32) + 0.5) / (h as f32) * core::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for x in 0..w {
            let phi = (((x as f32) + 0.5) / (w as f32) - 0.5) * core::f32::consts::TAU;
            let dir = [sin_t * phi.cos(), cos_t, sin_t * phi.sin()];
            let rgb = eval_studio_radiance(dir);
            pixels[y * w + x] = [rgb[0], rgb[1], rgb[2], 1.0];
        }
    }
    HdriImage {
        width: w as u32,
        height: h as u32,
        source_width: w as u32,
        source_height: h as u32,
        was_clamped: false,
        rgba_f32: pixels,
    }
}

/// 根据程序化天空参数合成等距柱状 HDRI，供 GPU Compute IBL 管线烘焙。
#[must_use]
pub fn synthesize_sky_hdri(sky: &SkyIblParams, width: u32, height: u32) -> HdriImage {
    let w = width.max(16) as usize;
    let h = height.max(8) as usize;
    let sun_len = (sky.sun_direction[0] * sky.sun_direction[0]
        + sky.sun_direction[1] * sky.sun_direction[1]
        + sky.sun_direction[2] * sky.sun_direction[2])
        .sqrt();
    let sun_dir = if sun_len > 1e-6 {
        [
            sky.sun_direction[0] / sun_len,
            sky.sun_direction[1] / sun_len,
            sky.sun_direction[2] / sun_len,
        ]
    } else {
        [0.0, 1.0, 0.0]
    };

    let mut pixels = vec![[0.0_f32; 4]; w * h];
    for y in 0..h {
        let theta = ((y as f32) + 0.5) / (h as f32) * core::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for x in 0..w {
            let phi = (((x as f32) + 0.5) / (w as f32) - 0.5) * core::f32::consts::TAU;
            let dir = [sin_t * phi.cos(), cos_t, sin_t * phi.sin()];

            let base = if dir[1] >= 0.0 {
                let t = dir[1].clamp(0.0, 1.0).powf(0.55);
                [
                    sky.horizon_color[0] + (sky.zenith_color[0] - sky.horizon_color[0]) * t,
                    sky.horizon_color[1] + (sky.zenith_color[1] - sky.horizon_color[1]) * t,
                    sky.horizon_color[2] + (sky.zenith_color[2] - sky.horizon_color[2]) * t,
                ]
            } else {
                let t = (-dir[1]).clamp(0.0, 1.0).powf(0.5);
                [
                    sky.horizon_color[0] * 0.5
                        + (sky.ground_color[0] - sky.horizon_color[0] * 0.5) * t,
                    sky.horizon_color[1] * 0.5
                        + (sky.ground_color[1] - sky.horizon_color[1] * 0.5) * t,
                    sky.horizon_color[2] * 0.5
                        + (sky.ground_color[2] - sky.horizon_color[2] * 0.5) * t,
                ]
            };

            let cos_sun =
                (dir[0] * sun_dir[0] + dir[1] * sun_dir[1] + dir[2] * sun_dir[2]).clamp(0.0, 1.0);
            let sun_lobe = cos_sun.powf(48.0) * sky.sun_intensity;
            let s = sky.ambient_scale.max(0.0);
            pixels[y * w + x] = [
                ((base[0] + sky.sun_color[0] * sun_lobe) * s).max(0.0),
                ((base[1] + sky.sun_color[1] * sun_lobe) * s).max(0.0),
                ((base[2] + sky.sun_color[2] * sun_lobe) * s).max(0.0),
                1.0,
            ];
        }
    }
    HdriImage {
        width: w as u32,
        height: h as u32,
        source_width: w as u32,
        source_height: h as u32,
        was_clamped: false,
        rgba_f32: pixels,
    }
}

fn eval_studio_radiance(dir: [f32; 3]) -> [f32; 3] {
    let up = dir[1].clamp(-1.0, 1.0);
    let base = if up >= 0.0 {
        let t = up.powf(0.5);
        [0.42 + 0.10 * t, 0.46 + 0.14 * t, 0.52 + 0.22 * t]
    } else {
        let t = (-up).powf(0.6);
        [0.24 - 0.10 * t, 0.23 - 0.10 * t, 0.24 - 0.10 * t]
    };

    let key_dir = [0.55_f32, 0.72, 0.42];
    let key_len =
        (key_dir[0] * key_dir[0] + key_dir[1] * key_dir[1] + key_dir[2] * key_dir[2]).sqrt();
    let k = [
        key_dir[0] / key_len,
        key_dir[1] / key_len,
        key_dir[2] / key_len,
    ];
    let key_dot = (dir[0] * k[0] + dir[1] * k[1] + dir[2] * k[2]).clamp(0.0, 1.0);
    let key = key_dot.powf(18.0) * 2.4;

    let fill_dir = [-0.68_f32, 0.35, -0.64];
    let fill_len =
        (fill_dir[0] * fill_dir[0] + fill_dir[1] * fill_dir[1] + fill_dir[2] * fill_dir[2]).sqrt();
    let f = [
        fill_dir[0] / fill_len,
        fill_dir[1] / fill_len,
        fill_dir[2] / fill_len,
    ];
    let fill_dot = (dir[0] * f[0] + dir[1] * f[1] + dir[2] * f[2]).clamp(0.0, 1.0);
    let fill = fill_dot.powf(8.0) * 0.9;

    [
        base[0] + key * 1.05 + fill * 0.75,
        base[1] + key * 0.98 + fill * 0.88,
        base[2] + key * 0.88 + fill * 1.10,
    ]
}

fn create_desc_set_layout(
    device: &ash::Device,
    bindings: &[vk::DescriptorSetLayoutBinding<'_>],
) -> RenderResult<vk::DescriptorSetLayout> {
    let layout = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings),
            None,
        )?
    };
    Ok(layout)
}

fn create_compute_pipeline(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_constant_size: u32,
    spv_bytes: &[u8],
) -> RenderResult<(vk::PipelineLayout, vk::Pipeline)> {
    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_range));
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };

    let module = match create_shader_module(device, spv_bytes) {
        Ok(m) => m,
        Err(err) => {
            unsafe { device.destroy_pipeline_layout(pipeline_layout, None) };
            return Err(err);
        }
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let create_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout);
    let pipeline = match unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[create_info], None)
    } {
        Ok(pipes) => pipes[0],
        Err((_, err)) => {
            unsafe {
                device.destroy_shader_module(module, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
            }
            return Err(err.into());
        }
    };
    unsafe { device.destroy_shader_module(module, None) };
    Ok((pipeline_layout, pipeline))
}

fn create_cube_mip_storage_view(
    device: &ash::Device,
    image: vk::Image,
    mip_level: u32,
) -> RenderResult<vk::ImageView> {
    let view = unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                .format(vk::Format::R16G16B16A16_SFLOAT)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: mip_level,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 6,
                }),
            None,
        )?
    };
    Ok(view)
}
