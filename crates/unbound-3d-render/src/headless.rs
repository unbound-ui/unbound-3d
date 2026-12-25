//! 独立无头 Vulkan 1.3 离屏渲染器（[`HeadlessRenderer`]），
//! 遵循 `UNBOUND_TEST_GPU=cpu` 自动选择 Mesa Lavapipe 软件光栅器并支持 RGBA8 像素回读。

use std::ffi::CStr;

use ash::vk;
use unbound_3d_core::{FrameVertexUpdate, Mat3x4, MeshData};

use crate::bindless::{required_bindless_vulkan12_features, validate_bindless_vulkan12_features};
use crate::diagnostics::RenderDiagnosticsSnapshot;
use crate::error::{RenderError, RenderResult};
use crate::instancing::{MeshId, SceneInstance};
use crate::renderer::{PbrRenderer, RenderPassInput};
use crate::texture::TextureRgba8;
use crate::vk_helpers::{
    DeviceContext, GpuBuffer, GpuImage, ImageBarrierDesc, ImageDesc, cmd_transition_image,
    submit_one_time,
};

struct OffscreenTarget {
    image: GpuImage,
    readback: GpuBuffer,
}

impl OffscreenTarget {
    fn create(ctx: &DeviceContext, width: u32, height: u32) -> RenderResult<Self> {
        let max_dim = ctx.device_properties.limits.max_image_dimension2_d.max(1);
        if width == 0 || height == 0 || width > max_dim || height > max_dim {
            return Err(RenderError::InvalidInput(format!(
                "offscreen target dimensions {width}x{height} out of valid range 1..={max_dim}"
            )));
        }
        let byte_len = (width as vk::DeviceSize)
            .checked_mul(height as vk::DeviceSize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                RenderError::InvalidInput("offscreen readback buffer size overflow".to_owned())
            })?;
        let image = GpuImage::new(
            ctx,
            ImageDesc {
                width,
                height,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                format: vk::Format::R8G8B8A8_UNORM,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                view_type: vk::ImageViewType::TYPE_2D,
                flags: vk::ImageCreateFlags::empty(),
                aspect: vk::ImageAspectFlags::COLOR,
            },
        )?;
        let readback = GpuBuffer::new(
            ctx,
            byte_len,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        Ok(Self { image, readback })
    }

    fn destroy(&mut self, device: &ash::Device) {
        self.image.destroy(device);
        self.readback.destroy(device);
    }
}

/// 独立无头 Vulkan 1.3 离屏 PBR 渲染器。
pub struct HeadlessRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    ctx: DeviceContext,
    command_pool: vk::CommandPool,
    renderer: PbrRenderer,
    offscreen: Option<OffscreenTarget>,
    device_name: String,
}

impl HeadlessRenderer {
    /// 创建独立无头 Vulkan 1.3 设备与 PBR 渲染器。
    ///
    /// 当环境变量 `UNBOUND_TEST_GPU=cpu` 时优先选择 CPU 光栅化设备（如 Mesa Lavapipe）。
    pub fn new() -> RenderResult<Self> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|err| RenderError::VulkanLoad(err.to_string()))?;

        let app_info = vk::ApplicationInfo::default()
            .application_name(c"unbound-3d-headless")
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(c"unbound-3d")
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);
        let instance_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&instance_info, None)? };

        let force_cpu = std::env::var("UNBOUND_TEST_GPU")
            .map(|v| v.eq_ignore_ascii_case("cpu"))
            .unwrap_or(false);

        let (physical_device, queue_family, device_name) =
            match select_physical_device(&instance, force_cpu) {
                Ok(found) => found,
                Err(err) => {
                    unsafe { instance.destroy_instance(None) };
                    return Err(err);
                }
            };

        let priorities = [1.0_f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities);

        let supported_features = unsafe { instance.get_physical_device_features(physical_device) };
        let enabled_features = vk::PhysicalDeviceFeatures::default()
            .fill_mode_non_solid(supported_features.fill_mode_non_solid == vk::TRUE)
            .large_points(supported_features.large_points == vk::TRUE);

        let mut vk12_features = required_bindless_vulkan12_features();
        let mut vk13_features = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);
        let device_info = vk::DeviceCreateInfo::default()
            .push_next(&mut vk12_features)
            .push_next(&mut vk13_features)
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_features(&enabled_features);

        let device = match unsafe { instance.create_device(physical_device, &device_info, None) } {
            Ok(dev) => dev,
            Err(err) => {
                unsafe { instance.destroy_instance(None) };
                return Err(err.into());
            }
        };

        let graphics_queue = unsafe { device.get_device_queue(queue_family, 0) };
        let ctx = unsafe {
            DeviceContext::from_vulkan(
                &instance,
                physical_device,
                device,
                graphics_queue,
                queue_family,
            )
        };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            );
        let command_pool = unsafe { ctx.device.create_command_pool(&pool_info, None)? };

        let renderer = PbrRenderer::new(ctx.clone(), vk::Format::R8G8B8A8_UNORM)?;

        Ok(Self {
            _entry: entry,
            instance,
            ctx,
            command_pool,
            renderer,
            offscreen: None,
            device_name,
        })
    }

    /// 返回当前选中的 Vulkan 物理设备名称。
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// 返回已启用 Vulkan 1.3 与 Bindless 能力集的设备上下文只读引用。
    #[must_use]
    pub const fn device_context(&self) -> &DeviceContext {
        &self.ctx
    }

    /// 返回无头渲染器内部的一次性提交命令池句柄。
    #[must_use]
    pub const fn command_pool(&self) -> vk::CommandPool {
        self.command_pool
    }

    /// 在无头设备上同步录制并提交单次命令缓冲（等待队列完成后返回）。
    pub fn submit_one_time<F>(&self, record: F) -> RenderResult<()>
    where
        F: FnOnce(vk::CommandBuffer) -> RenderResult<()>,
    {
        submit_one_time(&self.ctx, self.command_pool, record)
    }
    /// 返回内部 [`PbrRenderer`] 只读引用。
    #[must_use]
    pub const fn renderer(&self) -> &PbrRenderer {
        &self.renderer
    }

    /// 返回最近一帧的纯数据渲染诊断快照（含 Render Graph Pass 列表、DrawCall、三角形与显存统计）。
    #[must_use]
    pub const fn diagnostics_snapshot(&self) -> &RenderDiagnosticsSnapshot {
        self.renderer.diagnostics_snapshot()
    }

    /// 上传或替换 RGBA8 纹理。
    pub fn upload_texture(&mut self, texture_id: u32, tex: &TextureRgba8) -> RenderResult<()> {
        self.renderer.upload_texture(texture_id, tex)
    }

    /// 上传网格数据（初始化持久化 IBO 与 `vbo_ring`）。
    pub fn upload_mesh(&mut self, mesh: MeshData) -> RenderResult<()> {
        self.renderer.upload_mesh(mesh)
    }

    /// 帧间动画顶点热更新（零重建 IBO）。
    pub fn update_frame_vertices(&mut self, update: &FrameVertexUpdate) -> RenderResult<usize> {
        self.renderer.update_frame_vertices(update)
    }

    /// 向多网格资源池上传或替换指定 [`MeshId`] 的网格数据。
    pub fn upload_pool_mesh(&mut self, mesh_id: MeshId, mesh: MeshData) -> RenderResult<()> {
        self.renderer.upload_pool_mesh(mesh_id, mesh)
    }

    /// 从多网格资源池移除指定 [`MeshId`] 的网格资源。
    pub fn remove_pool_mesh(&mut self, mesh_id: MeshId) -> bool {
        self.renderer.remove_pool_mesh(mesh_id)
    }

    /// 清空多网格资源池中的全部网格。
    pub fn clear_pool_meshes(&mut self) {
        self.renderer.clear_pool_meshes();
    }

    /// 对资源池中指定 [`MeshId`] 执行帧间动画顶点热更新。
    pub fn update_pool_mesh_vertices(
        &mut self,
        mesh_id: MeshId,
        update: &FrameVertexUpdate,
    ) -> RenderResult<usize> {
        self.renderer.update_pool_mesh_vertices(mesh_id, update)
    }

    /// 设置本帧起生效的多物体场景实例列表（启用 GPU Instancing 与 Per-View/Per-Shadow BVH 剔除）。
    pub fn set_instances(&mut self, instances: &[SceneInstance]) {
        self.renderer.set_instances(instances);
    }

    /// 清空多物体场景实例列表（回退至单物体兼容路径或空场景）。
    pub fn clear_instances(&mut self) {
        self.renderer.clear_instances();
    }

    /// 设置本帧全局 SSBO 48B [`Mat3x4`] 骨骼矩阵池内容（通过每实例 `skin_palette_offset` 索引）。
    pub fn set_skin_matrices(&mut self, matrices: &[Mat3x4]) {
        self.renderer.set_skin_matrices(matrices);
    }

    /// 清空全局骨骼矩阵池（回退至单槽单位矩阵占位）。
    pub fn clear_skin_matrices(&mut self) {
        self.renderer.clear_skin_matrices();
    }

    /// 执行完整 PBR + 阴影 + 调试/辅助几何 + ACES Tonemap 离屏渲染并回读 `R8G8B8A8_UNORM` 像素数组。
    pub fn render_rgba8(&mut self, input: &RenderPassInput) -> RenderResult<Vec<u8>> {
        let w = input.target_width;
        let h = input.target_height;
        if w == 0 || h == 0 {
            return Err(RenderError::InvalidInput(
                "offscreen target dimensions must be non-zero".to_owned(),
            ));
        }

        let byte_len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| {
                RenderError::InvalidInput("offscreen readback byte length overflow".to_owned())
            })?;

        let needs_rebuild = match &self.offscreen {
            Some(t) => t.image.width != w || t.image.height != h,
            None => true,
        };
        if needs_rebuild {
            let new_target = OffscreenTarget::create(&self.ctx, w, h)?;
            if let Some(mut old) = self.offscreen.replace(new_target) {
                old.destroy(&self.ctx.device);
            }
        }

        let target = self.offscreen.as_ref().ok_or_else(|| {
            RenderError::InvalidInput("offscreen target failed to initialize".to_owned())
        })?;
        let target_image = target.image.image;
        let target_view = target.image.view;
        let readback_buf = target.readback.buffer;
        let extent = vk::Extent2D {
            width: w,
            height: h,
        };

        let ctx = self.ctx.clone();
        let command_pool = self.command_pool;
        let renderer = &mut self.renderer;

        submit_one_time(&ctx, command_pool, |cmd| {
            renderer.pre_render(cmd, input)?;

            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: target_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
                    src_access: vk::AccessFlags2::NONE,
                    dst_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    dst_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );

            renderer.record_tonemap_pass(cmd, target_view, extent, input.lighting.exposure)?;

            cmd_transition_image(
                &ctx.device,
                cmd,
                ImageBarrierDesc {
                    image: target_image,
                    aspect: vk::ImageAspectFlags::COLOR,
                    src_stage: vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                    src_access: vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    dst_stage: vk::PipelineStageFlags2::COPY,
                    dst_access: vk::AccessFlags2::TRANSFER_READ,
                    old_layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    mip_levels: 1,
                    array_layers: 1,
                },
            );

            let region = vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: 1,
                });
            unsafe {
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    target_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    readback_buf,
                    std::slice::from_ref(&region),
                );
            }
            Ok(())
        })?;

        self.offscreen
            .as_ref()
            .ok_or_else(|| {
                RenderError::InvalidInput("offscreen target missing during readback".to_owned())
            })?
            .readback
            .read_bytes(&self.ctx.device, byte_len)
    }
}

impl Drop for HeadlessRenderer {
    fn drop(&mut self) {
        unsafe {
            let _ = self.ctx.device.device_wait_idle();
        }
        if let Some(mut offscreen) = self.offscreen.take() {
            offscreen.destroy(&self.ctx.device);
        }
        self.renderer.destroy();
        unsafe {
            self.ctx
                .device
                .destroy_command_pool(self.command_pool, None);
            self.ctx.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn select_physical_device(
    instance: &ash::Instance,
    force_cpu: bool,
) -> RenderResult<(vk::PhysicalDevice, u32, String)> {
    let devices = unsafe { instance.enumerate_physical_devices()? };
    if devices.is_empty() {
        return Err(RenderError::NoSuitableDevice(
            "no Vulkan physical devices found".to_owned(),
        ));
    }

    let mut best: Option<(i32, vk::PhysicalDevice, u32, String)> = None;
    for pd in devices {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let mut vk12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut vk13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut vk12)
            .push_next(&mut vk13);
        unsafe { instance.get_physical_device_features2(pd, &mut features2) };
        if vk13.dynamic_rendering == vk::FALSE
            || vk13.synchronization2 == vk::FALSE
            || validate_bindless_vulkan12_features(&vk12).is_err()
        {
            continue;
        }

        let queues = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let Some(family_idx) = queues
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        else {
            continue;
        };

        if force_cpu && props.device_type != vk::PhysicalDeviceType::CPU {
            continue;
        }

        let score = match props.device_type {
            vk::PhysicalDeviceType::CPU if force_cpu => 100,
            vk::PhysicalDeviceType::DISCRETE_GPU => 90,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 70,
            vk::PhysicalDeviceType::CPU => 50,
            _ => 20,
        };
        let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        if best.as_ref().is_none_or(|(s, ..)| score > *s) {
            best = Some((score, pd, family_idx as u32, name));
        }
    }

    best.map(|(_, pd, q, name)| (pd, q, name)).ok_or_else(|| {
        RenderError::NoSuitableDevice(if force_cpu {
            "no Vulkan 1.3 Bindless CPU device (Lavapipe) available for UNBOUND_TEST_GPU=cpu"
                .to_owned()
        } else {
            "no Vulkan 1.3 device with dynamic_rendering, synchronization2, and Bindless Descriptor Indexing"
                .to_owned()
        })
    })
}
